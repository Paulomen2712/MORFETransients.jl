"""
Module `BaseExcitation` — support excitation in absolute coordinates (Rixen, Numerical Methods in Structural Dynamics, §4.3,
eqs. 4.3.1–4.3.2).

The full assembled matrices are partitioned into free (1) and base (2) DOFs; with u₂ the unit vector on the base DOFs in the
shaking direction and φ(t) the ground displacement,

    M₁₁ q̈₁ + C₁₁ q̇₁ + K₁₁ q₁ − g(q₁) = g_K φ + g_C φ̇ + g_M φ̈,   g_K = −K₁₂u₂, g_C = −C₁₂u₂, g_M = −M₁₂u₂      (4.3.2)

(g the SVK force on the right-hand side, evaluated with the base at zero — what 4.3.2 drops). No quasi-static
decomposition of any kind.

* `base_partition(K_full, M_full, prescribed, shaking; α, β)` — the partition, u₂, the three patterns on the free DOFs
  (Rayleigh C = αM + βK ⇒ g_C = α g_M + β g_K) and their norms.
* `base_adjacent_dofs(dh, base_dofs)` / `purity(g, adjacent, free)` — the free DOFs of the cells that touch a base DOF, and the
  share of a pattern outside them (zero when the partition is right).
* `MovingBaseFOM` / `moving_base_run(mb, x0, v0, φ, h, nsteps; …)` — the 4.3.1 full order with the base nodes actually moving
  (x₂ = u₂ φ(t)), by implicit midpoint on (q₁, q̇₁) with a fixed point on the SVK force evaluated on the whole DOF vector
  (base included). The linear base coupling is the stiffness one only (`lumped = true`: M₁₂ = 0, and C₁₂ = 0), the same as the
  4.3.2 model it is compared with, so that their difference is the dropped nonlinear base coupling and nothing else.
  `drop_base_in_fnl = true` evaluates the SVK force with the base at zero: then the run is 4.3.2 itself (the integrator's check).
  `max_substeps` splits a step whose fixed point fails into equal sub-steps (the ground motion is linear inside a step).
"""
module BaseExcitation

using LinearAlgebra
using SparseArrays
using Ferrite

export base_partition, base_adjacent_dofs, purity, MovingBaseFOM, moving_base_run

function base_partition(K_full::AbstractMatrix, M_full::AbstractMatrix,
        prescribed::AbstractVector{<:Integer},
        shaking::AbstractVector{<:Integer}; α::Real = 0.0, β::Real = 0.0)
    n = size(K_full, 1)
    base = sort(collect(prescribed))
    free = sort(setdiff(1:n, base))
    issubset(shaking, base) || error("base_partition: shaking DOFs must be prescribed DOFs")
    u2 = zeros(length(base))
    pos = Dict(d => i for (i, d) in enumerate(base))
    for d in shaking
        u2[pos[d]] = 1.0
    end
    K12 = K_full[free, base]
    M12 = M_full[free, base]
    gK = -(K12 * u2)
    gM = -(M12 * u2)
    gC = α .* gM .+ β .* gK
    return (; free, base, u2, gK, gC, gM, K12, M12,
        norms = (gK = norm(gK), gC = norm(gC), gM = norm(gM)))
end

"""the global DOFs of every cell that has at least one DOF in `base_dofs`"""
function base_adjacent_dofs(dh, base_dofs)
    bs = Set(base_dofs)
    out = Set{Int}()
    for cell in CellIterator(dh)
        d = celldofs(cell)
        any(x -> x in bs, d) && union!(out, d)
    end
    return out
end
"""‖g outside the adjacent free DOFs‖ / ‖g‖ (g on the free DOFs `free`, in order)"""
function purity(g::AbstractVector, adjacent, free::AbstractVector{<:Integer})
    out = [i for (i, d) in enumerate(free) if !(d in adjacent)]
    return norm(g[out]) / max(norm(g), eps())
end

"""
    MovingBaseFOM(K11, C11, M11, K12, u2, free, base, fnl!)

`fnl!(f, x_full)` the SVK force on the whole DOF vector (right-hand-side sign), `free`/`base` the partition of `x_full`.
"""
struct MovingBaseFOM
    K11::SparseMatrixCSC{Float64, Int}
    C11::SparseMatrixCSC{Float64, Int}
    M11::SparseMatrixCSC{Float64, Int}
    K12::SparseMatrixCSC{Float64, Int}
    u2::Vector{Float64}
    free::Vector{Int}
    base::Vector{Int}
    fnl!::Any
end

"""
    moving_base_run(mb, x0, v0, φ::AbstractVector, h, nsteps; cols, drop_base_in_fnl = false, tol = 1e-10, maxit = 32,
        max_substeps = 1) -> (; x, v, seconds, iterations, substeps)

`φ` the ground displacement on the step grid (length nsteps + 1, piecewise linear). Implicit midpoint:
(M/h + C/2 + hK/4) v' = (M/h − C/2 − hK/4) v − K x − K₁₂u₂ (φₙ + φₙ₊₁)/2 + g(x_mid), x' = x + h(v + v')/2, x_mid the full
vector [(x + x')/2 on the free DOFs; u₂(φₙ + φₙ₊₁)/2 on the base] (the base half zeroed when `drop_base_in_fnl`).
A step whose fixed point does not converge is split into 2, 4, … ≤ `max_substeps` equal sub-steps (φ linear inside the step, so
the realisation is unchanged); `substeps` lists (step, sub-steps) of every split step. `fext(k)` (optional) adds a further force on the
free DOFs, the average over step k (the other base couplings, g_M ü₂ + g_C u̇₂; held over the sub-steps of a split step).
"""
function moving_base_run(mb::MovingBaseFOM, x0, v0, φ::AbstractVector,
        h::Real, nsteps::Integer; cols = 1:(nsteps + 1),
        drop_base_in_fnl::Bool = false, tol::Real = 1e-10, maxit::Integer = 32, max_substeps::Integer = 1, fext = nothing)
    n1 = length(mb.free)
    ntot = n1 + length(mb.base)
    facts = Dict{Int, Any}()
    function ops(s)                       # the midpoint operators at the sub-step h/s
        get!(facts, s) do
            hs = h / s
            (lu(mb.M11 ./ hs .+ mb.C11 ./ 2 .+ (hs / 4) .* mb.K11),
                mb.M11 ./ hs .- mb.C11 ./ 2 .- (hs / 4) .* mb.K11)
        end
    end
    gk = mb.K12 * mb.u2
    x = Vector{Float64}(x0)
    v = Vector{Float64}(v0)
    colset = Dict(c => k for (k, c) in enumerate(cols))
    xs = zeros(n1, length(cols))
    vs = zeros(n1, length(cols))
    haskey(colset, 1) && (xs[:, colset[1]] .= x; vs[:, colset[1]] .= v)
    xf = zeros(ntot)
    fn = zeros(ntot)
    its = 0
    split = Tuple{Int, Int}[]
    # one midpoint step of length h/s from (x, v) with the ground moving from φa to φb; nothing when the fixed point fails
    function substep(x, v, φa, φb, s, k)
        A, Bv = ops(s)
        hs = h / s
        φm = (φa + φb) / 2
        b = Bv * v .- mb.K11 * x .- gk .* φm
        fext === nothing || (b .+= fext(k))
        v1 = copy(v)
        for it in 1:maxit
            xm = x .+ (hs / 4) .* (v .+ v1)
            fill!(xf, 0)
            xf[mb.free] .= xm
            drop_base_in_fnl || (xf[mb.base] .= mb.u2 .* φm)
            fill!(fn, 0)
            mb.fnl!(fn, xf)
            vn = A \ (b .+ fn[mb.free])
            all(isfinite, vn) || return nothing
            δ = norm(vn .- v1) / max(norm(vn), eps())
            v1 = vn
            its += 1
            δ <= tol && return (x .+ (hs / 2) .* (v .+ v1), v1)
        end
        return nothing
    end
    t = @elapsed for k in 1:nsteps
        s = 1
        done = false
        while !done
            xa, va = x, v
            ok = true
            for j in 1:s
                φa = φ[k] + (j - 1) / s * (φ[k + 1] - φ[k])
                φb = φ[k] + j / s * (φ[k + 1] - φ[k])
                r = substep(xa, va, φa, φb, s, k)
                r === nothing && (ok = false; break)
                xa, va = r
            end
            if ok
                x, v = xa, va
                done = true
                s > 1 && push!(split, (k, s))
            elseif 2s <= max_substeps
                s *= 2
            else
                error("moving_base_run: the midpoint fixed point did not converge at step $k (tolerance $tol, $maxit iterations, $s sub-steps)")
            end
        end
        haskey(colset, k + 1) && (xs[:, colset[k + 1]] .= x; vs[:, colset[k + 1]] .= v)
    end
    return (; x = xs, v = vs, seconds = t, iterations = its, substeps = split)
end

end # module
