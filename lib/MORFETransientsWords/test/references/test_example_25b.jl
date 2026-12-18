module Example25bReferences

# Skipped by test/runtests.jl while example 28's recorded signal (examples/28_multiplicative_chain/data/record_bv_2026-09-15.csv) is
# missing: it is in neither this repository nor the data bundle, and its maker script cannot run any more (it needs
# examples/common/Common.jl and StableRNGs). The test runs again, unchanged, once the file is put back at that path.

# The capped word ladder of `examples/25b_chain_words_rom`.
#
# Example 25b's set B — the four-mass chain, one master pair, the frozen noise scale σ, one input letter carrying the
# parametric spring 1–2 and the load on the last mass — solved on the CAPPED word set: every word over {dt, dX} of length
# ≤ 11 with at most two driver letters (298 words; the full set has 4 095). The capped set is closed under subsequences,
# so the solver's own steps take it unchanged (`solve_on_words` below; the route reproduces example 25b's L = 4 chart
# bit for bit).
#
# Pinned (from the stored record): the Frobenius norm of W and of R over the words of each length, and the
# four inputs' total errors of the reduced run against the full order (rms over the window ÷ the full order's rms).
# A re-solve or an evaluator change that moves them fails here by name.
#
# No `examples/` code is imported (anti-cheat rule 1): the chain, the inputs (Gaussian and rectangular pulses, example 28's
# recorded BV signal read from its CSV, the Brownian segment) and the error definition are written out below.

using LinearAlgebra
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using Random: MersenneTwister

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const RECORD_CSV = normpath(joinpath(@__DIR__, "..", "..", "..", "..", "examples",
    "28_multiplicative_chain", "data", "record_bv_2026-09-15.csv"))

# ── example 25b's set B ─────────────────────────────────────────────────────────
const N = 4
const MASSES = [1.0, 1.1, 0.9, 1.2]
const K_GROUND, K_COUPLE, ALPHA, BETA, KAPPA, EPS, LOAD, A0, WT = 1.0,
0.6, 0.01, 0.005, 0.5, 0.25, 0.05, 0.05, 3.0
const M = diagm(MASSES)
const K = let K = zeros(N, N)
    for i in 1:N
        K[i, i] += K_GROUND
        if i < N
            K[i, i] += K_COUPLE
            K[i + 1, i + 1] += K_COUPLE
            K[i, i + 1] -= K_COUPLE
            K[i + 1, i] -= K_COUPLE
        end
    end
    K
end
const C = ALPHA .* M .+ BETA .* K
const B1 = ComplexF64[I(N) zeros(N, N); zeros(N, N) M]
const A = ComplexF64[zeros(N, N) I(N); -K -C]
const KP = let e = zeros(N)
    e[1] = 1
    e[2] = -1
    K_COUPLE .* (e * e')
end
const LPAR = ComplexF64[zeros(N, N) zeros(N, N); -EPS .* KP zeros(N, N)]
const G = ComplexF64[i == 2N ? 1.0 : 0.0 for i in 1:(2N)]
const CUBIC = MLM.MultilinearMap((r, a, b, c) -> (r[N + 1] -= KAPPA * a[1] * b[1] * c[1]),
    (3,); fully_asymmetric = false)
const BASE = NthOrderModel((-A, B1), (CUBIC,), LOAD_SCALE_SYSTEM)
const MODEL = StochasticFullOrderModel(BASE,
    (LoadContribution(BASE; linear_terms = (LPAR,), nonlinear_terms = (load_scale_channel(G),)),))

# the master pair with the partner set to the exact conjugate (example 25b's "aligned" modes)
const VALUES, RIGHT = let (vals, right) = eigen(Matrix(A), Matrix(B1))
    o = sortperm(abs.(vals))
    vals = vals[o]
    right = right[:, o]
    for j in axes(right, 2)
        y = right[:, j]
        right[:, j] = y * (conj(y[1]) / abs(y[1]))
    end
    mp = imag(vals[1]) > 0 ? [1, 2] : [2, 1]
    vals[mp[2]] = conj(vals[mp[1]])
    right[:, mp[2]] = conj.(right[:, mp[1]])
    (Vector{ComplexF64}(vals[vcat(mp, setdiff(1:(2N), mp))]),
        Matrix{ComplexF64}(right[:, vcat(mp, setdiff(1:(2N), mp))]))
end
const LEFT = Matrix{ComplexF64}(inv(Matrix(B1) * RIGHT)')
const LAM = VALUES[1:2]
const YM = RIGHT[:, 1:2]
const XM = LEFT[:, 1:2]
const MSET = MI.all_multiindices_up_to(3, 3; min_degree = 1)
const RESSET = resonance_set_from_graph_style(MSET, LAM, ComplexF64[0], ComplexF64[], 1e-10)

# ── the capped word set and the solve ────────────────────────────────────────
function capped_words(L, r)
    out = Word[Word(())]
    function grow(v, ones)
        length(v) == L && return
        for ℓ in (0, 1)
            (ℓ == 1 && ones >= r) && continue
            u = vcat(v, ℓ)
            push!(out, Word(Tuple(u)))
            grow(u, ones + ℓ)
        end
    end
    grow(Int[], 0)
    return out
end
function solve_on_words(words)
    ws = WordSet(words; noise_count = 1, letter_weights = [2, 2])
    max_degree = maximum(sum(2 for _ in w.letters; init = 0) for w in ws.words)
    W0, R0 = SPM._deterministic_seed(MODEL, MSET, LAM, YM, XM, RESSET;
        conjugate_permutation = [2, 1, 3], show_progress = false)
    W, R = SPM.create_parametrisation_method_objects(W0, R0, ws; external_diffusion = external_diffusion(MODEL))
    caps = SPM._monomial_word_degree_caps(W.poly.multiindex_set, max_degree, nothing)
    cache = SPM._build_stochastic_solve_cache(
        MODEL, W, R, XM, nothing, RESSET; word_degree_caps = nothing,
        max_word_degree = max_degree, resolved_word_degree_caps = caps)
    W, R = SPM.solve_stochastic_coefficients!(
        W, R, MODEL, cache; max_word_degree = max_degree, conjugate_permutation = [2, 1, 3],
        show_progress = false, truncation_report = false)
    return SPM._with_band(W, MODEL, cache, nothing), R
end

# ── the inputs (example 25b's gallery, its seeds) ───────────────────────────────
const OMEGA_MAX = maximum(abs, VALUES)
const TW = WT / OMEGA_MAX
const H = TW / 200
const NW = 200
const SUB = 32
const HF = H / SUB
const NF = 8NW * SUB
const REFINE = 8
const XAMP = 0.25
function rate_driver_gaussian(Amp, T; centre = 0.4, width = 0.08)
    grid = range(0, T; length = 20001)
    vals = [exp(-(t - centre * T)^2 / (2 * (width * T)^2)) for t in grid]
    Xg = vcat(0.0, cumsum((vals[1:(end - 1)] .+ vals[2:end]) ./ 2 .* step(grid)))
    scale = Amp / maximum(abs, Xg)
    return t -> (i = clamp(searchsortedlast(grid, t), 1, length(grid) - 1);
        θ = (t - grid[i]) / step(grid); scale * ((1 - θ) * Xg[i] + θ * Xg[i + 1]))
end
function rect_driver(Amp, T; start = 0.2, stop = 0.5)
    t -> Amp * (clamp(t, start * T, stop * T) - start * T) / ((stop - start) * T)
end
function record_driver(Amp, Ttot)
    rows = [split(l, ",")
            for l in readlines(RECORD_CSV) if !startswith(l, "#") && !startswith(l, "t")]
    rt = [parse(Float64, r[1]) for r in rows]
    ru = [parse(Float64, r[2]) for r in rows]
    s = rt[end] / Ttot
    grid = range(0, Ttot; length = 20001)
    uu(t) = (τ = t * s; i = clamp(searchsortedlast(rt, τ), 1, length(rt) - 1);
        θ = (τ - rt[i]) / (rt[i + 1] - rt[i]); (1 - θ) * ru[i] + θ * ru[i + 1])
    v = uu.(grid)
    Xg = vcat(0.0, cumsum((v[1:(end - 1)] .+ v[2:end]) ./ 2 .* step(grid)))
    return t -> (i = clamp(searchsortedlast(grid, t), 1, length(grid) - 1);
        θ = (t - grid[i]) / step(grid); Amp * ((1 - θ) * Xg[i] + θ * Xg[i + 1]))
end
increments_of(X, hf, n) = vcat(fill(hf, 1, n), [X(k * hf) - X((k - 1) * hf) for k in 1:n]')
brownian_fine(rng, σ, hf, n) = vcat(fill(hf, 1, n), σ .* sqrt(hf) .* randn(rng, 1, n))
function coarse_path(path, fine)
    reduce(hcat,
        [vec(sum(path[:, ((k - 1) * fine + 1):(k * fine)]; dims = 2))
         for k in 1:(size(path, 2) ÷ fine)])
end
const INPUTS = let rng = MersenneTwister(2026_1003)
    gauss = rate_driver_gaussian(XAMP, TW)
    rect = rect_driver(XAMP, TW)
    rec = record_driver(1.0, 8TW)
    [("Gaussian pulse", increments_of(t -> t <= TW ? gauss(t) : gauss(TW), HF, NF)),
        ("rectangular pulse", increments_of(t -> t <= TW ? rect(t) : rect(TW), HF, NF)),
        ("recorded BV signal", increments_of(rec, HF, NF)),
        ("Brownian segment", brownian_fine(rng, XAMP / sqrt(TW), HF, NF))]
end
slave_part(Y) = Y .- real.(YM * (XM' * (B1 * Y)))
const WTS = let w = fill(H, NW + 1)
    w[1] = w[end] = H / 2
    w
end
function total_error(Yr, Yf)
    sqrt(sum(WTS .* [sum(abs2, view(Yr, :, k) .- view(Yf, :, k)) for k in axes(Yf, 2)]) /
         sum(WTS)) /
    sqrt(sum(WTS .* [sum(abs2, view(Yf, :, k)) for k in axes(Yf, 2)]) / sum(WTS))
end

# ── pinned: the norms of the chart cap_B_r2_L11 and the errors of its stored run ─────
const PINNED_WORDS = 298
const PINNED_W_NORMS = [2.4702771535e+00, 8.0579982314e-01, 8.3175426857e-01,
    1.3022083682e+00, 1.5401031061e+00, 3.6548302440e+00,
    7.5068024165e+00, 2.4512000262e+01, 8.5460293398e+01,
    3.3869686642e+02, 1.4051575282e+03, 6.0510441573e+03]
const PINNED_R_NORMS = [0.0, 1.4186161305e+00, 3.2877579936e-04, 5.4879662545e-02,
    2.8202710369e-03, 8.7042587898e-02, 2.0893251577e-02,
    2.9582574683e-01, 1.9906296388e-01, 1.5347690546e+00, 2.2460947030e+00, 1.3686443020e+01, 0.0]
const PINNED_ERRORS = Dict(
    "Gaussian pulse" => 1.3954e-06, "rectangular pulse" => 1.9262e-06,
    "recorded BV signal" => 9.6625e-06,
    "Brownian segment" => 2.2055e-05)

@testset "25b: the capped word ladder (≤ 2 driver letters, L = 11), set B" begin
    words = capped_words(11, 2)
    @test length(words) == PINNED_WORDS
    W, R = solve_on_words(words)
    ws = word_set(W)
    lens = [length(WD.letters(w)) for w in ws.words]
    nW = [sqrt(sum(abs2, coefficients(W)[:, :, :, findall(==(l), lens)]; init = 0.0))
          for l in 0:11]
    wsR = word_set(R)
    lensR = [length(WD.letters(w)) for w in wsR.words]
    nR = [sqrt(sum(abs2, coefficients(R)[:, :, findall(==(l), lensR)]; init = 0.0))
          for l in 0:12]
    @testset "the coefficients: Frobenius norm per word length" begin
        for l in 0:11
            @test nW[l + 1] ≈ PINNED_W_NORMS[l + 1] rtol=1e-8 atol=1e-14
        end
        for l in 0:12
            @test nR[l + 1] ≈ PINNED_R_NORMS[l + 1] rtol=1e-8 atol=1e-14
        end
    end
    @testset "the four inputs' total error (the reduced run against the full order, rms over the window)" begin
        # the deterministic shadow's physical start W_∅(z₀) (example 25b's `start_state`): the L = 1 chart's empty word
        W1, R1 = solve_on_words(capped_words(1, 1))
        D1 = deterministic_shadow(W1, R1; noise_column = :full)
        Z0 = ComplexF64[A0, A0, LOAD]
        Y0 = real.(vec(reconstruct_trajectory(D1[1], reshape(Z0, :, 1),
            reshape(unit_signature(ComplexF64, word_set(D1[1])), :, 1),
            IntegrationCache(D1[1], D1[2]))[:, 1, 1]))
        for (name, inc) in INPUTS
            incw = inc[:, 1:(NW * SUB)]
            Yf = real.(integrate_full_order(MODEL, ComplexF64.(Y0), incw; external_state = [LOAD])[:, 1:SUB:end])
            Y3 = predict(W, R, Z0, coarse_path(incw, SUB ÷ REFINE))[:, 1:REFINE:end]
            @test total_error(Y3, Yf) ≈ PINNED_ERRORS[name] rtol = 1e-3
        end
    end
end

# The memory-safe evaluator. `stream_trajectory` steps the propagation keeping only the current
# signature and reconstructs every n-th step; on set B it must equal the full-history evaluator (`integrate_reduced` +
# `reconstruct_trajectory`) to 1e-14 in Float64 over one window (the restarted case went with the
# restart option), and run in Complex{BigFloat} (the generic
# matrix exponential) to the Float64 run's round-off.
@testset "solve_cohomological_problem(…; word_set) = the internal sequence, bit for bit (set B, capped L = 6)" begin
    words = capped_words(6, 2)
    Wq, Rq = solve_on_words(words)
    Wk, Rk = solve_cohomological_problem(MODEL, MSET, LAM, YM, XM, RESSET;
        word_set = WordSet(words; noise_count = 1, letter_weights = [2, 2]), conjugate_permutation = [
            2, 1, 3],
        show_progress = false)
    @test word_set(Wk).words == word_set(Wq).words
    @test coefficients(Wk) == coefficients(Wq)
    @test coefficients(Rk) == coefficients(Rq)
    @test SPM.master_modes(Wk).right == SPM.master_modes(Wq).right &&
          SPM.master_modes(Wk).left == SPM.master_modes(Wq).left
    @test_throws ArgumentError solve_cohomological_problem(
        MODEL, MSET, LAM, YM, XM, RESSET;
        word_set = WordSet(words; noise_count = 1, letter_weights = [2, 2]), max_word_degree = 4)
end

@testset "stream_trajectory = the full-history evaluator (set B, capped L = 6)" begin
    W, R = solve_on_words(capped_words(6, 2))
    Z0 = ComplexF64[A0, A0, LOAD]
    inc = coarse_path(INPUTS[1][2][:, 1:(NW * SUB)], SUB ÷ REFINE)
    for every in (1, 7)
        cache = IntegrationCache(W, R)
        traj, sigs = integrate_reduced(R, Z0, inc, cache)
        full = reconstruct_trajectory(W, traj, sigs, IntegrationCache(W, R))
        streamed = stream_trajectory(W, R, Z0, inc, IntegrationCache(W, R); every)
        @test streamed.steps == collect(1:every:(size(inc, 2) + 1))
        @test maximum(abs, streamed.states .- full[:, :, streamed.steps]) <=
              1e-14 * maximum(abs, full)
    end
    big_poly(p) = SP.DenseStratonovichPolynomial(
        Complex{BigFloat}.(coefficients(p)), p.multiindex_set, p.word_set)
    setprecision(BigFloat, 128) do
        Wb = StochasticParametrisation(big_poly(W.poly), W.external_system_size, master_modes(W))
        Rb = StochasticReducedDynamics(big_poly(R.poly), R.external_system_size)
        short = inc[:, 1:60]
        y64 = stream_trajectory(W, R, Z0, short, IntegrationCache(W, R); every = 6).states
        ybig = stream_trajectory(Wb, Rb, Complex{BigFloat}.(Z0), Complex{BigFloat}.(short),
            IntegrationCache(Complex{BigFloat}, Wb, Rb); every = 6, gc_every = 20).states
        @test eltype(ybig) == Complex{BigFloat}
        @test maximum(abs, ComplexF64.(ybig) .- y64) <= 1e-12 * maximum(abs, y64)
    end
end

# The output-only evaluator. `rows` and `every` return the declared rows at the declared samples,
# bit-identical to the full-state run's entries (the same monomials and signatures; the row-restricted coefficient block).
@testset "output-only: stream_trajectory rows/every and evaluate_trajectory every = the full state's entries" begin
    W, R = solve_on_words(capped_words(6, 2))
    Z0 = ComplexF64[A0, A0, LOAD]
    inc = coarse_path(INPUTS[1][2][:, 1:(NW * SUB)], SUB ÷ REFINE)
    n = size(inc, 2)
    full = stream_trajectory(W, R, Z0, inc, IntegrationCache(W, R))
    for (rows, every) in (([1], 1), ([2, 5, 8], 1), ([7, 3], 8), (nothing, 8))
        out = stream_trajectory(W, R, Z0, inc, IntegrationCache(W, R); rows, every)
        r = rows === nothing ? axes(full.states, 1) : rows
        @test out.steps == collect(1:every:(n + 1))
        @test size(out.states) == (length(r), size(full.states, 2), length(out.steps))
        @test out.states == full.states[r, :, out.steps]
    end
    @test_throws ArgumentError stream_trajectory(
        W, R, Z0, inc, IntegrationCache(W, R); rows = [0])
    dt = real(inc[1, 1])
    for strategy in (Windowed(), Windowed(; rows = [2, 6]))
        ref = evaluate_trajectory(W, R, inc, Z0; strategy, dt)
        for every in (1, 8, 7)
            tr = evaluate_trajectory(W, R, inc, Z0; strategy, dt, every)
            cols = collect(1:every:(n + 1))
            @test tr.times == ref.times[cols]
            @test tr.z == ref.z[:, cols]
            @test tr.states == ref.states[:, :, cols]
            @test tr.signatures == ref.signatures[:, cols]
        end
    end
    @test_throws ArgumentError evaluate_trajectory(
        W, R, inc, Z0; strategy = Windowed(), dt, every = 0)
end

# The opt-in arity cache. With MORFETRANSIENTS_ARITY_CACHE pointing at a directory, the solve
# writes its plans there, a second solve (memo cleared: as a new process) reads them, and both are bitwise the uncached solve.
@testset "arity cache on disk (opt-in) leaves the solve bitwise unchanged" begin
    SPMod = MORFETransientsWords.WordParametrisationMethod
    words = capped_words(6, 2)
    W0, R0 = solve_on_words(words)
    dir = mktempdir()
    withenv(SPMod.ARITY_CACHE_ENV => dir) do
        empty!(SPMod._ARITY_MEMO)
        W1, R1 = solve_on_words(words)
        files = readdir(only(readdir(dir; join = true)))
        @test any(startswith("shuffle_"), files) &&
              any(startswith("factorisations_"), files)
        empty!(SPMod._ARITY_MEMO)
        W2, R2 = solve_on_words(words)
        @test W1.poly.coefficients == W0.poly.coefficients &&
              R1.poly.coefficients == R0.poly.coefficients
        @test W2.poly.coefficients == W0.poly.coefficients &&
              R2.poly.coefficients == R0.poly.coefficients
    end
    empty!(SPMod._ARITY_MEMO)
    rm(dir; recursive = true)
end

end # module
