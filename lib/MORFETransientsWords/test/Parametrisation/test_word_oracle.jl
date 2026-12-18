module WordOracleTests

# Every deep word coefficient of the solver against the independent
# oracle of `test/Parametrisation/word_oracle.jl` (the full-order flow's Chen–Fliess expansion
# restricted to the graph, matched slot by slot — the derivation "The deep-word oracle"),
# on example 20's cable–deck model: a cubic deck mode, a cable mode, one BV
# parametric letter `g` (the tension-modulated cable stiffness) and, in the second half, one
# additive letter `a` on the frozen noise-scale coordinate σ. `p = 3`, words to weighted degree 6
# (every word of ≤ 3 letters at weight 2), `word_rule = :all`, the CNF rule; the σ slot flagged (the projected gauge) on the additive half.
#
# **Pre-registered: agreement to 1e-10 at every slot** (relative to the largest coefficient of the
# same word; a word both sides put below 1e-12 of the chart's largest coefficient is zero on both —
# a clause written after the first run showed drift-first words at 1e-14 against an exact 0, and one
# that cannot hide a disagreement since both sides must vanish). `W` is compared at every word slot;
# `R` at every word slot too — the solve borders at every word, so `R` is deep, and the
# oracle splits every slot by the same gauge. The deterministic sector (`W_∅`, `R_0`) is taken from the solver — it agrees with
# MORFE main's own solve to 1e-12 — and the oracle's drift-word residual checks that its own
# arithmetic reproduces the deterministic invariance to round-off.

using LinearAlgebra
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector
using Printf

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "word_oracle.jl"))
using .WordOracle
const WO = WordOracle

# ── example 20's model (test_example_20.jl's construction, one more letter when asked) ──
const N = 2
const M_X, M_Y, K_X = 1.0, 0.2, 1.0
const K_Y = M_Y * 2.7^2
const K_C = 0.1 * K_Y
const KAPPA3, ALPHA, BETA, EPSILON = 0.35, 0.04, 0.002, 0.3
M = diagm([M_X, M_Y])
K = [K_X + K_C -K_C; -K_C K_Y + K_C]
C = ALPHA * M + BETA * K
const B1 = ComplexF64[I(N) zeros(N, N); zeros(N, N) M]
const A = ComplexF64[zeros(N, N) I(N); -K -C]
const K_P = [0.0 0.0; 0.0 K_Y]
const L_G = ComplexF64[zeros(N, N) zeros(N, N); -EPSILON .* K_P zeros(N, N)]
const G_ADD = ComplexF64[0, 0, 0.7, 0.4]          # an additive load with content on both DOFs' velocity rows
cubic = MLM.MultilinearMap((r, a, b, c) -> (r[N + 1] -= KAPPA3 * a[1] * b[1] * c[1]),
    (3,); fully_asymmetric = false)
values_all, right_all = eigen(Matrix{ComplexF64}(A), Matrix{ComplexF64}(B1))
order = sortperm(abs.(values_all))
values_all, right_all = values_all[order], right_all[:, order]
for j in axes(right_all, 2)
    y = right_all[:, j]
    right_all[:, j] = y * (conj(y[1]) / abs(y[1]))
end
left_all = inv(Matrix{ComplexF64}(B1) * right_all)'
const LAMBDA = Vector{ComplexF64}(values_all[1:2])
const Y_M, X_M = right_all[:, 1:2], left_all[:, 1:2]
const ROM = 2
const P = 3
const Q = 6

function build(; additive::Bool)
    base = additive ? NthOrderModel((-A, B1), (cubic,), LOAD_SCALE_SYSTEM) :
           NthOrderModel((-A, B1), (cubic,))
    channels = Any[LoadContribution(base; linear_terms = (L_G,))]
    additive &&
        push!(channels, LoadContribution(base; nonlinear_terms = (load_scale_channel(G_ADD),)))
    model = StochasticFullOrderModel(base, Tuple(channels))
    nvar = additive ? 3 : 2
    mset = all_multiindices_up_to(nvar, P; min_degree = 1)
    rs = resonance_set_from_complex_normal_form_style(mset, LAMBDA, 1.0e-10;
        external_eigenvalues = additive ? ComplexF64[0] : ComplexF64[])
    if additive
        sigma_id = monomial_id(mset, SVector{nvar, Int}(0, 0, 1))
        for target in 1:ROM
            RES.set_resonance!(rs, target, sigma_id, true)
        end
    end
    weights = additive ? [2, 2, 2] : [2, 2]
    W, R = solve_cohomological_problem(model, mset, LAMBDA, Y_M, X_M, rs;
        max_word_degree = Q, letter_weights = weights, word_rule = :all,
        show_progress = false)
    return (; model, W, R, mset, nvar, weights, rs)
end

# The oracle's inputs from a solve: the fields in the state (U, [σ]), W₀ and R₀ as polynomials.
function oracle_inputs(run; additive::Bool)
    nvar = run.nvar
    NU = 2N + (additive ? 1 : 0)
    Binv = inv(B1)
    # V_0(U) = B⁻¹(A U + N(U)), N(U) = (0, 0, −κ U₁³, 0) on the velocity row of x
    V0 = [WO.Poly{NU}() for _ in 1:NU]
    for i in 1:2N, j in 1:2N

        c = (Binv * A)[i, j]
        iszero(c) && continue
        e = ntuple(k -> k == j ? 1 : 0, NU)
        V0[i][e] = get(V0[i], e, 0.0im) + c
    end
    nl = Binv * ComplexF64[0, 0, -KAPPA3, 0]
    for i in 1:2N
        iszero(nl[i]) && continue
        e = ntuple(k -> k == 1 ? 3 : 0, NU)
        V0[i][e] = get(V0[i], e, 0.0im) + nl[i]
    end
    Vg = [WO.Poly{NU}() for _ in 1:NU]
    for i in 1:2N, j in 1:2N

        c = (Binv * L_G)[i, j]
        iszero(c) && continue
        e = ntuple(k -> k == j ? 1 : 0, NU)
        Vg[i][e] = get(Vg[i], e, 0.0im) + c
    end
    fields = [V0, Vg]
    if additive
        Va = [WO.Poly{NU}() for _ in 1:NU]
        g = Binv * G_ADD
        for i in 1:2N
            iszero(g[i]) && continue
            Va[i][ntuple(k -> k == NU ? 1 : 0, NU)] = g[i]          # B⁻¹ G · σ
        end
        push!(fields, Va)
    end
    # W₀ and R₀ from the solver's empty word and drift word
    ws = word_set(run.W)
    empty = WD.EMPTY_WORD_ID
    drift = Int(WD.child_id(ws, empty, 0))
    cw, cr = coefficients(run.W), coefficients(run.R)
    W0 = [WO.Poly{nvar}() for _ in 1:NU]
    R0 = [WO.Poly{nvar}() for _ in 1:nvar]
    for (m, e) in enumerate(run.mset.exponents)
        ee = Tuple(e)
        for j in 1:2N
            v = cw[j, 1, m, empty]
            iszero(v) || (W0[j][ee] = v)
        end
        for i in 1:nvar
            v = cr[i, m, drift]
            iszero(v) || (R0[i][ee] = v)
        end
    end
    additive && (W0[NU][ntuple(k -> k == nvar ? 1 : 0, nvar)] = 1.0 + 0im)      # the external row: σ itself
    # the gauge: X_jᴴ B rows and Y_j columns (extended by a zero external row), the resonant slots
    left_B = [vcat(vec(transpose(X_M[:, j]' * B1)), zeros(ComplexF64, NU - 2N))
              for j in 1:ROM]
    right = [vcat(Y_M[:, j], zeros(ComplexF64, NU - 2N)) for j in 1:ROM]
    # the resonant slots from the solver's own resonance set (`inner_resonances[j, m]`), at every word
    # (the solve borders at every word, whatever its last letter — the drift letter's included)
    resonant = Dict{Tuple{NTuple{nvar, Int}, Int, Int}, Bool}()
    n_letters = additive ? 2 : 1
    for (m, e) in enumerate(run.mset.exponents), j in 1:ROM, l in 0:n_letters
        run.rs.inner_resonances[j, m] && (resonant[(Tuple(e), j, l)] = true)
    end
    # every word of the solve
    words = [Tuple(Int.(w.letters)) for w in ws.words]
    return (; fields, W0, R0, left_B, right, resonant, words, ws, nvar, NU)
end

function compare(run, out, inp; tolerance = 1e-10, verbose = true)
    ws, nvar, NU = inp.ws, inp.nvar, inp.NU
    cw, cr = coefficients(run.W), coefficients(run.R)
    worst_W, worst_R, worst_slot = 0.0, 0.0, ""
    n_checked = 0
    # the scale of a word is the larger of the two sides' largest coefficient at that word; a word that
    # both sides put below 1e-12 of the chart's largest word coefficient is a zero word on both sides
    # (the solver leaves it exactly zero, the oracle's arithmetic at 1e-14 — the drift-first words here)
    global_scale = max(maximum(abs, cw), maximum((maximum(abs, v) for (_, v) in out.W); init = 0.0))
    global_R = max(maximum(abs, cr), maximum((maximum(abs, v) for (_, v) in out.R); init = 0.0))
    for (wid, word) in enumerate(ws.words)
        letters = Tuple(Int.(word.letters))
        isempty(letters) && continue
        solver_max = maximum(abs, @view cw[:, 1, :, wid])
        mine_max = maximum((maximum(abs, v[1:2N]) for ((g, I), v) in out.W if I == letters); init = 0.0)
        zero_word = max(solver_max, mine_max) <= 1e-12 * global_scale
        scale_W = max(solver_max, mine_max, 1e-300)
        word_dev = 0.0
        for (m, e) in enumerate(run.mset.exponents)
            ee = Tuple(e)
            solver = cw[1:2N, 1, m, wid]
            mine = get(out.W, (ee, letters), zeros(ComplexF64, NU))[1:2N]
            dev = zero_word ? 0.0 : maximum(abs, solver .- mine) / scale_W
            n_checked += 1
            word_dev = max(word_dev, dev)
            if dev > worst_W
                worst_W = dev
                worst_slot = "W γ=$(ee) I=$(letters)"
            end
        end
        verbose &&
            @printf("    word %-12s solver max %.3e  oracle max %.3e  relative deviation %.2e%s\n",
                string(letters), solver_max, mine_max,
                word_dev, zero_word ? "  (zero word on both sides)" : "")
        if letters != (0,)                                   # the drift word's R is the oracle's input
            # the same zero-word clause as W's, on R's own scale (a deep word both sides put below
            # 1e-12 of the largest reduced coefficient — the leading-drift words — is zero on both)
            solver_R = maximum(abs, @view cr[:, :, wid])
            mine_R = maximum((maximum(abs, v) for ((g, I), v) in out.R if I == letters); init = 0.0)
            zero_R = max(solver_R, mine_R) <= 1e-12 * global_R
            scale_R = max(solver_R, mine_R, 1e-300)
            for (m, e) in enumerate(run.mset.exponents)
                ee = Tuple(e)
                solver = cr[:, m, wid]
                mine = get(out.R, (ee, letters), zeros(ComplexF64, nvar))
                dev = zero_R ? 0.0 : maximum(abs, solver .- mine) / scale_R
                dev > worst_R && (worst_R = dev; worst_slot = "R γ=$(ee) I=$(letters)")
            end
        end
    end
    return (; worst_W, worst_R, worst_slot, n_checked)
end

for additive in (false, true)
    @testset "W-1 oracle: example 20, additive letter $additive" begin
        run = build(; additive)
        inp = oracle_inputs(run; additive)
        weights = run.weights
        out = WO.oracle(; fields = inp.fields, W0 = inp.W0, R0 = inp.R0,
            left_B = inp.left_B, right = inp.right,
            resonant = inp.resonant, maxdeg = P, maxweight = Q, weights = vcat(2, weights), words = inp.words)
        # the oracle's own deterministic check: the drift word's residual is the deterministic invariance
        drift_dev = maximum((maximum(abs, v) for (g, v) in out.drift_residual); init = 0.0) /
                    maximum(abs, coefficients(run.W)[:, 1, :, WD.EMPTY_WORD_ID])
        @printf("  deterministic invariance in the oracle's arithmetic: %.2e\n", drift_dev)
        @test drift_dev < 1e-12
        c = compare(run, out, inp)
        @printf("  %d (γ, I) slots over %d words: worst W deviation %.2e, worst R deviation %.2e (%s)\n",
            c.n_checked, length(inp.ws.words), c.worst_W, c.worst_R, c.worst_slot)
        @test c.worst_W < 1e-10
        @test c.worst_R < 1e-10
        # the words actually present, for the record
        deep = count(w -> length(w) >= 2, inp.words)
        println("  words of length ≥ 2 compared: ", deep, " (",
            join(string.(filter(w -> length(w) >= 2, inp.words)[1:min(8, deep)]), " "),
            " …)")
    end
end

end # module
