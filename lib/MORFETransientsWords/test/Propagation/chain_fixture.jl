# The mass chain in example 25's form, shared by the modal-propagation test and its probes.
# ── the chain ────────────────────────────────────────────────────────────────
# `localised = true` makes the parametric stiffness the ground spring of mass 1 (example 28's
# channel, slave share ≈ 0.7 on the three-mass chain) instead of the global `K` (master-
# aligned, share ~1e-15); `gust = false` drops the additive letter so the model carries the
# parametric letter alone (the parametric tests).
# `kappa2` adds example 28's quadratic on mass 1 (the linearisation gap of a
# quadratic term is O(|q|²), a pure cubic's O(|W||q|²)); the default keeps every older
# fixture bit-identical.
function chain_model(; n = 3, kappa = 0.35, masses = [1.0, 1.1, 0.9], k_ground = 4.0,
        k_couple = 18.0, alpha = 0.04, beta = 0.002, amplitude = 1.0,
        multiplicative = 0.0, localised = false, gust = true, kappa2 = 0.0)
    M = diagm(masses[1:n])
    K = zeros(n, n)
    for i in 1:n
        K[i, i] += k_ground
        if i < n
            K[i, i] += k_couple
            K[i + 1, i + 1] += k_couple
            K[i, i + 1] -= k_couple
            K[i + 1, i] -= k_couple
        end
    end
    C = alpha * M + beta * K
    B1 = ComplexF64[I(n) zeros(n, n); zeros(n, n) M]
    A = ComplexF64[zeros(n, n) I(n); -K -C]
    cubic = MLM.MultilinearMap(
        (r, a, b, c) -> (r[n + 1] -= kappa * a[1] * b[1] * c[1]), (3,);
        fully_asymmetric = false)
    quadratic = MLM.MultilinearMap(
        (r, a, b) -> (r[n + 1] -= kappa2 * a[1] * b[1]), (2,);
        fully_asymmetric = false)
    terms = kappa2 == 0 ? (kappa == 0 ? () : (cubic,)) :
            (kappa == 0 ? (quadratic,) : (quadratic, cubic))
    base = isempty(terms) ? linear_model((-A, B1), LOAD_SCALE_SYSTEM) :
           NthOrderModel((-A, B1), terms, LOAD_SCALE_SYSTEM)
    G = ComplexF64[i == n + 1 ? amplitude : 0 for i in 1:(2n)]
    channels = Any[]
    gust &&
        push!(channels, LoadContribution(base; nonlinear_terms = (load_scale_channel(G),)))
    if multiplicative != 0
        # `−ε K_p U ∘ dX` on the velocity rows: a parametric stiffness channel, linear in U.
        K_p = localised ? (Kl = zeros(n, n); Kl[1, 1] = k_ground; Kl) : K
        Kp = zeros(ComplexF64, 2n, 2n)
        Kp[(n + 1):end, 1:n] .= -multiplicative .* K_p
        push!(channels, LoadContribution(base; linear_terms = (Kp,)))
    end
    isempty(channels) &&
        error("chain_model: no channel (gust = false and multiplicative = 0)")
    model = StochasticFullOrderModel(base, Tuple(channels))
    values, right = eigen(Matrix{ComplexF64}(A), Matrix{ComplexF64}(B1))
    left = inv(Matrix{ComplexF64}(B1) * right)'
    order = sortperm(abs.(values))
    return (; model, base, A, B1, K, n, values = values[order], right = right[:, order],
        left = left[:, order])
end

function chain_solution(chain; order = 3, word_degree = 8, rom = 2)
    nvar = rom + 1
    mset = all_multiindices_up_to(nvar, order; min_degree = 1)
    resonance = resonance_set_from_complex_normal_form_style(
        mset, Vector{ComplexF64}(chain.values[1:rom]), 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    sigma_id = monomial_id(mset, SVector{nvar, Int}(ntuple(i -> i == nvar ? 1 : 0, nvar)))
    for target in 1:rom
        RES.set_resonance!(resonance, target, sigma_id, true)     # the projected gauge
    end
    W, R = solve_cohomological_problem(chain.model, mset,
        Vector{ComplexF64}(chain.values[1:rom]), chain.right[:, 1:rom], chain.left[:, 1:rom],
        # No `conjugate_permutation`: `eigen` on a complex pencil returns the conjugate
        # pair with independent phases, so `modes[:, 2] ≠ conj(modes[:, 1])` and the
        # conjugate fill would write coefficients that do not satisfy the invariance
        # (measured: `Continuous` drifts 67 % at [0,3,0] with no noise). Example 25 passes none.
        resonance; max_word_degree = word_degree, show_progress = false)
    return (; W, R, mset, rom, nvar)
end

function relative_gap(a, b)
    maximum(norm(a[:, :, k] - b[:, :, k]) / max(norm(b[:, :, k]), eps())
    for k in axes(b, 3))
end
