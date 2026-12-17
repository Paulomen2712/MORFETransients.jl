# =============================================================================
# `deep_r = :memory_in_chart` — Roberts's Principle 5 as a rule of the solve
# =============================================================================
#
# Roberts (2008), §3.2 case 1: when the resonant right-hand side of a master monomial is a fast
# convolution `c = e^{νt}⋆C` (Re ν < 0), integration by parts, `c dt = (C/ν)(dZ − dX^ℓ)` with
# `dZ = νZ dt + dX^ℓ`, puts `a = C/|ν|` into the reduced dynamics against the increment `dX^ℓ` and
# `b = c/ν` into the coordinate transform, so that no fast memory integral is left in the slow
# drift. In words the convolution is a drift ladder: the master content of `R` at the words
# `H·0^{k+1}` (`H` ending in a noise letter `ℓ`) is `C ν^k`, and the identity is exact for every
# finite ladder,
#
#     Σ_{k=0}^{K-1} C ν^k J_{H 0^{k+1}} = (C/ν) (Σ_{k=0}^{K} ν^k J_{H 0^k} − J_H),
#
# so the rule is: at the head slot `(γ, H)` write `−C/ν` into `R` (the increment term `C/|ν|`)
# and `C/ν` along the master mode into `W`; at the ladder slots `(γ, H·0^{k+1})` do not border,
# the master content stays in `W` (`= C ν^k`, the transform's `(C/ν) Z`). What is left in `R` at
# a word with a drift letter after a noise letter is the irreducible part: ladders that are not a
# single geometric kernel (products of kernel processes, double poles), which Roberts keeps.
#
# The ladder `(C, ν)` of a slot is known only after the slots of its longer words are solved, and
# the traversal visits words in degree order, so the rule is applied by re-solving: pass 1 is the
# ordinary solve (`deep_r = :off`), pass `n + 1` applies the plan read off pass `n`; the plan
# changes only through lower-order feedback, so the driver allows at most the largest monomial degree plus
# `max_word_degree` plus 2 passes (the sum of the two depths; `CohomologicalDriver.jl`). Only exactly resonant slots (`s_γ = λ_t`, the case `μ = 0` of Roberts (45))
# are eligible: elsewhere the transport term `(s_γ − λ_t) W` breaks the telescoping identity.

"""
    MemoryPlan

`heads[(monomial, word)]` lists `(master row, C/ν)`; `free` holds the ladder slots
`(monomial, word, master row)` that do not border; `observed` records, during the solve that
applies the plan, the master content a free slot would have written into `R` (the next plan
reads its ladders from there).
"""
struct MemoryPlan{T}
    heads::Dict{Tuple{Int, Int}, Vector{Tuple{Int, T}}}
    free::Set{NTuple{3, Int}}
    observed::Dict{NTuple{3, Int}, T}
end

function _apply_memory_plan!(W_coefficient, R_coefficient, monomial_id::Int, word_id::Int,
        cache, plan::MemoryPlan)
    modes = cache.border.master_state_modes
    for t in axes(modes, 3)
        key = (monomial_id, word_id, t)
        key in plan.free || continue
        plan.observed[key] = R_coefficient[t]
        W_coefficient .+= R_coefficient[t] .* @view(modes[:, :, t])
        R_coefficient[t] = zero(eltype(R_coefficient))
    end
    for (t, shift) in get(plan.heads, (monomial_id, word_id), ())
        R_coefficient[t] -= shift
        W_coefficient .+= shift .* @view(modes[:, :, t])
    end
    return nothing
end

"""
    _memory_plan(W, R, previous; conjugate_permutation, rtol = 1e-8, memory_resonance_rtol = 1e-10,
                 memory_roundoff = 1e-12, memory_rate_window = (1e-6, 1e6)) -> MemoryPlan

The plan read off a solved `(W, R)`: every exactly resonant master slot `(γ, H)`, `H` ending in
a noise letter, whose drift ladder `H·0^{k+1}` (at least two words in the set) is one geometric
kernel `C ν^k` with `Re ν < 0`. Under a previous plan the ladder slots it freed are read from its
`observed` record (a conjugate-filled monomial from its partner's).
"""
function _memory_plan(W::StochasticParametrisation, R::StochasticReducedDynamics{ROM},
        previous; conjugate_permutation = nothing, rtol::Real = 1.0e-8,
        memory_resonance_rtol::Real = 1.0e-10, memory_roundoff::Real = 1.0e-12,
        memory_rate_window::Tuple{Real, Real} = (1.0e-6, 1.0e6)) where {ROM}
    C = coefficients(R)
    T = eltype(C)
    mset = W.poly.multiindex_set
    words = W.poly.word_set
    nvar = length(first(mset.exponents))
    dt_id = Words.find_in_set(words, Words.time_word())::Int
    λ = [begin
             unit = SVector{nvar, Int}(ntuple(i -> i == v ? 1 : 0, Val(nvar)))
             C[v, Multiindices.find_in_set(mset, unit)::Int, dt_id]
         end
         for v in 1:nvar]
    conjugacy = _conjugate_monomial_map(mset, conjugate_permutation, ROM)
    function raw(m, w, t)
        previous === nothing && return C[t, m, w]
        key = (m, w, t)
        key in previous.free || return C[t, m, w]
        haskey(previous.observed, key) && return previous.observed[key]
        conjugacy === nothing && return C[t, m, w]
        partner = conjugacy[2][m]
        tp = conjugacy[1][t]
        return conj(get(previous.observed, (partner, w, tp), conj(C[tp, partner, w])))
    end
    plan = MemoryPlan{T}(
        Dict{Tuple{Int, Int}, Vector{Tuple{Int, T}}}(), Set{NTuple{3, Int}}(),
        Dict{NTuple{3, Int}, T}())
    scale = max(1.0, maximum(abs, λ[1:ROM]))
    # the spectrum's rate scale, for the plausibility of a ladder's ν: the largest |λ| among the masters and the slaves
    # reachable through W's linear monomials is not known here; the masters' and the externals' (≥ 1) bound it from below
    rates = max(1.0, maximum(abs, λ))
    # a ladder at round-off is not a kernel: below `1e-12 ×` the largest master coefficient it is left alone
    # (otherwise a 1e-20 "ladder" flickers in and out of the plan from pass to pass)
    floor_r = memory_roundoff * maximum(abs, @view C[1:ROM, :, :])
    for (m, e) in enumerate(mset.exponents)
        s = sum(e[v] * λ[v] for v in 1:nvar)
        for t in 1:ROM
            abs(s - λ[t]) <= memory_resonance_rtol * scale || continue
            for (h, H) in enumerate(words.words)
                letters = H.letters
                (isempty(letters) || iszero(last(letters))) && continue
                ladder = Int[]
                while true
                    id = Words.find_in_set(words, vcat(collect(Int, letters), zeros(Int, length(ladder) +
                                                                                         1)))
                    id === nothing && break
                    push!(ladder, id)
                end
                length(ladder) >= 2 || continue
                r = [raw(m, id, t) for id in ladder]
                maximum(abs, r) > floor_r || continue
                kernel = _ladder_kernel(r; rtol, rate_scale = rates, memory_rate_window)
                kernel === nothing && continue
                push!(get!(plan.heads, (m, h), Tuple{Int, T}[]), (t, kernel.shift))
                for id in ladder
                    push!(plan.free, (m, id, t))
                end
            end
        end
    end
    return plan
end

"""
    _ladder_kernel(r; rtol, rate_scale = 1.0, memory_rate_window = (1e-6, 1e6)) -> Union{Nothing, NamedTuple}

The drift ladder `r_k` (the master content at `H·0^{k+1}`, i.e. the coefficient of `J_{H 0^k} dt`)
as one kernel `r_k = ν^k (b₀ + b₁ k)`, `Re ν < 0`: a simple pole (`b₁ = 0`, Roberts's single
integration by parts) or a double pole (`e^{νt}⋆(e^{νt}⋆ dX dt)`, the separation applied twice).
The drift kernel is `f(s) = Σ r_k s^k/k! = e^{νs}(b₀ + b₁ νs)`; the transform must make
`K(τ) = w₀ + ∫₀^τ f` vanish at `τ → ∞`, so the head's master content is
`w₀ = −∫₀^∞ f = (b₀ − b₁)/ν`. `nothing` when no such kernel fits every term (the ladder then stays
in `R`: the irreducible memory). A double pole needs five terms to be confirmed; a rate outside
`[1e-6, 1e6] × rate_scale` (the spectrum's; `memory_rate_window`) is rejected as a fit to round-off or to the truncation's edge.
"""
function _ladder_kernel(r::AbstractVector; rtol::Real = 1.0e-8, rate_scale::Real = 1.0,
        memory_rate_window::Tuple{Real, Real} = (1.0e-6, 1.0e6))
    n = length(r)
    n >= 2 || return nothing
    scale = maximum(abs, r)
    scale > 0 || return nothing
    fits(ν, b0, b1) = all(
        k -> abs(r[k + 1] - ν^k * (b0 + b1 * k)) <= rtol * scale * max(1.0, abs(ν)^k),
        0:(n - 1))
    # a rate far outside the spectrum's is a fit to round-off or to the truncation's edge, not a kernel
    plausible(ν) = real(ν) < 0 && memory_rate_window[1] * rate_scale <= abs(ν) <=
                                  memory_rate_window[2] * rate_scale
    if !iszero(r[1])                                   # simple pole
        ν = r[2] / r[1]
        plausible(ν) && fits(ν, r[1], zero(ν)) && return (; ν, shift = r[1] / ν, poles = 1)
    end
    n >= 5 || return nothing                          # double pole (three free numbers: two terms beyond them to confirm): r₀ν² − 2r₁ν + r₂ = 0
    candidates = if iszero(r[1])
        iszero(r[2]) ? eltype(r)[] : [r[3] / (2r[2])]
    else
        d = sqrt(complex(r[2]^2 - r[1] * r[3]))
        [(r[2] + d) / r[1], (r[2] - d) / r[1]]
    end
    for ν in candidates
        plausible(ν) || continue
        b0 = r[1]
        b1 = r[2] / ν - r[1]
        fits(ν, b0, b1) &&
            return (; ν = oftype(r[1], ν), shift = oftype(r[1], (b0 - b1) / ν), poles = 2)
    end
    return nothing
end

"""the two plans name the same slots and their shifts agree to `rtol`"""
function _same_memory_plan(a::MemoryPlan, b::MemoryPlan; rtol::Real = 1.0e-12)
    a.free == b.free && keys(a.heads) == keys(b.heads) || return false
    for (k, v) in a.heads
        w = b.heads[k]
        length(v) == length(w) || return false
        for ((t, x), (u, y)) in zip(sort(v; by = first), sort(w; by = first))
            t == u && abs(x - y) <= rtol * max(abs(x), abs(y), floatmin(Float64)) ||
                return false
        end
    end
    return true
end
