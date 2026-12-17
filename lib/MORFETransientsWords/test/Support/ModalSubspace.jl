# =============================================================================
# The modal subspace and the through-slave coefficient — test oracles
# =============================================================================
#
# `k` resolved companion pairs `(λ_j, Y_j, X_j)`, biorthonormalised under `B`, and the projector
# `X_sᴴ B`: the data the test-only `propagate_modal` (`ModalControl.jl`) runs on. And the letter's
# modal matrix `X_sᴴ B⁻¹ G_ℓ Y_s` with the through-slave Stratonovich coefficient read from it, the
# comparator of the `(z, q)` chart's linear letter block. Both left the package source for the test
# support, where their only users are.

@doc raw"""
    ModalSubspace(values, right, left, base_model)

The `k` resolved companion pairs the off-graph content is propagated on: `values[j] = λ_j`,
`right[:, j] = Y_j`, `left[:, j] = X_j` in the vec layout of an `(n, ORD)` block (column
`o` of the block is rows `(o-1)n+1 : on` of the vector), biorthonormalised here against the
measured gram `Xᴴ B Y` so that `Xᴴ B Y = I` to `1e-8` whatever the eigensolver's scaling was.
`projector` is `Xᴴ B`, formed once.
"""
struct ModalSubspace{T}
    values::Vector{ComplexF64}
    right::Matrix{T}
    projector::Matrix{T}
end

function ModalSubspace(values, right::AbstractMatrix, left::AbstractMatrix, base)
    n_state, n_modes = size(right)
    length(values) == n_modes || throw(DimensionMismatch(
        "`values` has $(length(values)) entries; `right` has $n_modes columns."))
    size(left) == size(right) || throw(DimensionMismatch(
        "`left` is $(size(left)); `right` is $(size(right))."))
    n = model_dimension(base)
    ord = model_order(base)
    n_state == n * ord || throw(DimensionMismatch(
        "the modes have $n_state rows; the model's companion state has $(n * ord)."))
    T = promote_type(eltype(right), eltype(left), ComplexF64)
    # `B` applied column by column through the model's own kernel, so this file never
    # assembles a companion mass matrix.
    B_right = Matrix{T}(undef, n_state, n_modes)
    block = Matrix{T}(undef, n, ord)
    for j in 1:n_modes
        stochastic_B!(block, reshape(@view(right[:, j]), n, ord), base)
        B_right[:, j] .= vec(block)
    end
    gram = Matrix{T}(left)' * B_right
    off = maximum(abs, gram - Diagonal(diag(gram)); init = 0.0)
    off <= 1e-8 * maximum(abs, diag(gram)) || throw(ArgumentError(
        "the modes are not biorthogonal under B: off-diagonal $off against a diagonal " *
        "of $(maximum(abs, diag(gram))). Pass one representative per companion slot, from " *
        "one eigensolve."))
    normalised_left = Matrix{T}(left) * Diagonal(1 ./ conj.(diag(gram)))
    # `Xᴴ B` as a matrix: `(B_right)`'s construction shows `B` is what `stochastic_B!`
    # applies; `Xᴴ B v = (Bᴴ X)ᴴ v`, and for the companion `B = blockdiag(I, …, B_p)` with a
    # symmetric mass this is `(B X)ᴴ`. It is formed by applying `B` to the left modes.
    B_left = Matrix{T}(undef, n_state, n_modes)
    for j in 1:n_modes
        stochastic_B!(block, reshape(@view(normalised_left[:, j]), n, ord), base)
        B_left[:, j] .= vec(block)
    end
    return ModalSubspace{T}(collect(ComplexF64, values), Matrix{T}(right), Matrix(B_left'))
end

Base.length(m::ModalSubspace) = length(m.values)

# `P_top = projector[:, top] B_p⁻¹` as a dense `(2k, n)` matrix: the projection of a force on the top
# slice, `X_sᴴ B [0; B_p⁻¹ f] = P_top f`.
function _top_projection(modes::ModalSubspace{T}, base, n::Int, ord::Int) where {T}
    Bp = _stochastic_mass_matrix(base)
    top = ((ord - 1) * n + 1):(ord * n)
    right_hand_side = Matrix{T}(transpose(modes.projector[:, top]))     # (n, 2k)
    solved = lu(T.(transpose(Bp))) \ right_hand_side                     # B_pᵀ⁻¹ projectorᵀ
    return Matrix{T}(transpose(solved))                                  # (2k, n)
end

# The slot rows of one derivative order in the vec layout of an `(n, ORD)` block.
_order_rows(order::Int, n::Int) = ((order - 1) * n + 1):(order * n)

@doc raw"""
    through_slave_coefficient(model, modes, letter; master = 1, partner = nothing,
                              resolved = nothing) -> NamedTuple

The **through-slave Stratonovich coefficient** of a linear letter (G5),
offline, no time integration. With `M = X_sᴴ B⁻¹ G_ℓ Y_s`
the letter's modal matrix on `modes` (`G_ℓ` the letter's linear blocks), the Stratonovich-to-Itô drift of the
master coordinate `q₁` is `½ (M²)₁₁ = ½ Σ_j M_{1j} M_{j1}`, split by who carries it:

    c_master  = ½ M₁₁²                                   (the master mode alone)
    c_partner = ½ M₁ₚ Mₚ₁                                (its conjugate partner p)
    c_slave   = ½ Σ_{j ∈ resolved} M₁ⱼ Mⱼ₁               (the transverse pairs)

`c_master` is what projected forcing on the master mode carries; `c_slave` is the
slave-mediated part no master-only reduction contains. For a scalar oscillator under white
parametric stiffness noise `c_partner = −c_master = f²ω²/8` at `ζ = 0` — the known
Lyapunov shift — so the averaged top Lyapunov exponent of the master is, to `O(ε²)`,

    λ₁ ≈ Re λ_master + Re(c_partner + c_slave)                                   (1)

(the `M₁₁²` part of the Itô drift cancels against the quadratic variation of `log q₁`; the
cross terms rotate and average out). `per_pair` is `½ M₁ⱼ Mⱼ₁` for every `j` in `resolved`
order and `cumulative` its running sum, for the response-ranked choice of `k`.

`partner` defaults to the mode whose eigenvalue is closest to `conj(λ_master)`; `resolved` to every
other mode of `modes`. `ratio = |c_slave| / |c_master|` is the number printed on the beam and blade.

# Measured (`test/Propagation/test_through_slave.jl`): `c_slave ≡ 0` for a stiffness letter

A letter that maps the **displacement** block to a force (a parametric stiffness `K_p x ∘ dZ`) has
`(B⁻¹G)² = 0` in companion form, so `Σ_j M₁ⱼMⱼ₁ = 0` over all modes — and it vanishes **pair by
pair**: `GY_j` does not depend on `λ_j` while the left velocity blocks of a conjugate pair are
opposite, so `c_partner = −c_master` and each slave pair's two terms cancel (chain: per-mode
`1.401e-3, −1.401e-3, −2.956e-4, 2.956e-4`, pair sums `2e-18`). The *instantaneous* (Itô-correction)
through-slave coefficient is therefore zero on every proportionally damped structure with a
stiffness letter, and `ratio` reads ≈ 0 by construction. A Monte-Carlo excess
(0.00351 against (1)'s 0.00228) was the estimator's 40-s burn-in, not the slaves: it reproduces
to every digit, and 300 s of burn-in remove it (0.00235 ± 0.00010 over 1 000 s). The
slaves' effect on the exponent is second order and bounded by the back-coupling number `χ` — see
[`slave_mediated_shift`](@ref), which replaces this function as G5's decision number. A
velocity-dependent letter (`(B⁻¹G)² ≠ 0`) is not covered by the identity.
"""
function through_slave_coefficient(
        model::StochasticFullOrderModel, modes::ModalSubspace{T},
        letter::Integer; master::Integer = 1, partner = nothing, resolved = nothing) where {T}
    base = deterministic_model(model)
    n = model_dimension(model)
    ord = model_order(model)
    1 <= letter <= load_count(model) || throw(ArgumentError(
        "letter $letter is not a letter of the model (1:$(load_count(model)))."))
    noise = load_contribution(model, letter)
    all(term -> sum(term.multiindex) == 0, noise.nonlinear_terms) || throw(ArgumentError(
        "through_slave_coefficient is defined for a linear (affine) letter; letter $letter carries a " *
        "nonlinear state-dependent term."))
    Ptop = _top_projection(modes, base, n, ord)
    right = modes.right
    k2 = length(modes)
    M = zeros(T, k2, k2)
    for (o, L) in enumerate(noise.linear_terms)
        _has_nonzero(L) || continue
        M .+= Ptop * (L * right[_order_rows(o, n), :])
    end
    m = Int(master)
    p = partner === nothing ?
        argmin(j -> j == m ? Inf : abs(modes.values[j] - conj(modes.values[m])), 1:k2) :
        Int(partner)
    others = resolved === nothing ? [j for j in 1:k2 if j != m && j != p] :
             collect(Int, resolved)
    per_pair = [M[m, j] * M[j, m] / 2 for j in others]
    c_master = M[m, m]^2 / 2
    c_partner = M[m, p] * M[p, m] / 2
    c_slave = sum(per_pair; init = zero(T))
    return (; c_master, c_partner, c_slave,
        ratio = abs(c_slave) / max(abs(c_master), floatmin(Float64)),
        per_pair, cumulative = cumsum(per_pair), resolved = others, partner = p, modal_matrix = M,
        lyapunov_prediction = real(modes.values[m]) + real(c_partner + c_slave),
        lyapunov_master_only = real(modes.values[m]) + real(c_partner))
end
