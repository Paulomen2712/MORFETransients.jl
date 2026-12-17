# The two rules of the thesis's Chapter 8 identifications that the package did not have: the bound on the masters'
# damping inside the trained amplitudes, and the number of masters chosen on the validation records. Both are separate calls,
# used by no default route: an identification without them is unchanged. They follow the scripts that made the thesis's thirty
# draws of the beam under a hammer (the damping bound of b1_bound.jl; the choice of id_tables.jl).

@doc raw"""
    master_amplitudes(m::IdentifiedModel, records) -> (ρ, blew)

The trained amplitudes of the masters: for each master ``j`` the largest ``|z_j|`` of a free run of `m` ([`simulate`](@ref)) on
any of `records` (each with a `path`). `blew` lists the indices of the records whose run left the model's range; their samples
before the blow-up still count.
"""
function master_amplitudes(m::IdentifiedModel, records)
    nm = length(m.λ)
    ρ = zeros(nm)
    blew = Int[]
    for (i, r) in enumerate(records)
        zs = fill(complex(NaN, NaN), nm, size(r.path, 2) + 1)
        simulate(m, r.path; zout = zs) === nothing && push!(blew, i)
        for k in axes(zs, 2), j in 1:nm
            isfinite(zs[j, k]) && (ρ[j] = max(ρ[j], abs(zs[j, k])))
        end
    end
    return ρ, blew
end

@doc raw"""
    bound_master_damping(m::IdentifiedModel, records; fraction = 0.5) -> (model, rows)
    bound_master_damping(m::IdentifiedModel, ρ::AbstractVector; fraction = 0.5) -> (model, rows)

The damping bound of the thesis's identifications (Section 8.1): inside the trained amplitudes ``\rho_q`` (from `records` by
[`master_amplitudes`](@ref), or given), each master's decay rate with its cubic terms at their least damping,

```math
\operatorname{Re}\lambda_j + \sum_q \max(\operatorname{Re} G_{jq}, 0)\, \rho_q^2 ,
```

stays at most `fraction` times ``\operatorname{Re}\lambda_j`` (with ``\operatorname{Re}\lambda_j < 0``: the damping stays above
`fraction` of its linear value). Where it would not, the positive real parts of that master's row of ``G`` are scaled by the
one factor that puts it at the bound; the imaginary parts (the backbone) and every other coefficient are kept. The bound is applied
to an identified model, after the identification, as the thesis's runs applied it; the model is not identified again.

`rows` has one named tuple per master: `j`, the factor `f` (1 where unchanged), `changed`, the linear rate `re`, the sum `S` of
the positive cubic terms, and the decay rate before and after.
"""
function bound_master_damping(m::IdentifiedModel, ρ::AbstractVector{<:Real}; fraction::Real = 0.5)
    nm = length(m.λ)
    length(ρ) == nm || throw(DimensionMismatch("$(length(ρ)) amplitudes for $nm masters"))
    0 < fraction < 1 || throw(ArgumentError("fraction must lie in (0, 1); got $fraction"))
    G = copy(m.G)
    rows = []
    for j in 1:nm
        re = real(m.λ[j])
        S = sum(max(real(m.G[j, q]), 0.0) * ρ[q]^2 for q in 1:nm)
        before = re + S
        changed = re < 0 && before > fraction * re
        f = changed ? -(1 - fraction) * re / S : 1.0
        if changed
            for q in 1:nm
                real(G[j, q]) > 0 && (G[j, q] = complex(f * real(G[j, q]), imag(G[j, q])))
            end
        end
        after = re + sum(max(real(G[j, q]), 0.0) * ρ[q]^2 for q in 1:nm)
        push!(rows, (; j, f, changed, re, S, before, after))
    end
    return _with(m; G), rows
end

function bound_master_damping(m::IdentifiedModel, records; fraction::Real = 0.5)
    ρ, _ = master_amplitudes(m, records)
    return bound_master_damping(m, ρ; fraction)
end

@doc raw"""
    choose_on_validation(models, validation; sensor_weights) -> (index, losses)

The choice of the thesis's identifications (Section 8.1): among identified models of the same records with different numbers of
masters (for example three to six), the one whose free-run loss ([`simulation_loss`](@ref)) on the `validation` records is
least. A model that leaves its range on a validation record has the loss `Inf`; `nothing` in `models` (an identification that
did not finish) is skipped. Returns the index into `models` (`nothing` when none has a finite loss) and every loss.
"""
function choose_on_validation(models, validation; sensor_weights)
    losses = [m === nothing ? Inf : simulation_loss(m, validation; sensor_weights) for m in models]
    losses = [isnan(l) ? Inf : l for l in losses]
    best = argmin(losses)
    return (isfinite(losses[best]) ? best : nothing), losses
end
