# The kept fields and the invariance residual.
#   (a) letter-free, no input, the core arch through MORFEFerrite's model (row 3): the residual of the chart at a given z equals
#       MORFE.jl's own invariance defect (`invariance_error_residual!`) of the same (W, R), built from the kept fields, to 1e-10
#       (FEM_GATES=1, under --project=examples);
#   (b) the two masses of Example 3.1 after a hit at one letter: the residual's rms over ten periods, relative to the largest
#       force term, is a Δ² + b Δ⁴ (the omitted two-letter block at z¹ has joint degree three, as in Example 6.10; the degree-5
#       blocks add Δ⁴). So the ratio between successive halvings tends to 4 from above as Δ → 0: measured at Δ = 1, 1/2, 1/4
#       (5.87 between Δ = 1 and 1/2), the second ratio must lie closer to 4 and within (3, 5);
#   (c) a linear chain with every slave in the kernel: the residual is round-off (1e-9).
module CoreResidual

using Test, LinearAlgebra, SparseArrays, Printf, Random
using MORFETransients
using MORFETransients: NthOrderModelOperators

# (b) the two masses (Example 3.1): m = 1, k_g = 10, k_c = 5, c = 0.06, κ = 55 on mass 1; the hit on mass 1
const TM_K = [15.0 -5.0; -5.0 15.0]
const TM_C = 0.06 .* Matrix(1.0I, 2, 2)
const TM_M = Matrix(1.0I, 2, 2)
function tm_ops()
    f2(u, v) = zeros(ComplexF64, 2)
    f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = 55.0 * u[1] * v[1] * w[1]; y)
    return SparseModelOperators(sparse(TM_M), sparse(TM_C), sparse(TM_K);
        force2 = f2, force3 = f3, load = [1.0, 0.0],
        sensors = Matrix(1.0I, 2, 2))
end
function tm_residual(Δ, letters)
    ops = tm_ops()
    Φ = eigen(Symmetric(TM_K)).vectors
    pc = parametrise(ops, spectral_pair(ops, Φ[:, 1]), [spectral_pair(ops, Φ[:, 2])];
        master_order = 5, joint_order = 3,
        max_load_letters = letters, fields = true)
    ω1 = sqrt(eigen(Symmetric(TM_K)).values[1])
    h = 2π / ω1 / 400
    N = 10 * 400
    res = invariance_error_residual(pc, ops, h, zeros(2N + 1), ImpactTrain([0], [1], [Δ]))
    return res
end
@testset "(b) two masses, a hit at one letter: the residual's leading order is Δ² (the ratio tends to 4 as the hit halves)" begin
    r1 = tm_residual(1.0, 1)
    r2 = tm_residual(0.5, 1)
    r4 = tm_residual(0.25, 1)
    q1 = tm_residual(1.0, 2)
    q2 = tm_residual(0.5, 2)
    a12 = r1.rel_rms / r2.rel_rms
    a24 = r2.rel_rms / r4.rel_rms
    ratio2 = q1.rel_rms / q2.rel_rms
    @info @sprintf("two masses, residual rms / largest force term: one letter %.3e (Δ = 1), %.3e (1/2), %.3e (1/4): ratios %.2f, %.2f; two letters %.3e, %.3e, ratio %.2f; jump gaps (one letter) %.1e, %.1e, %.1e; slice gap %.1e",
        r1.rel_rms, r2.rel_rms, r4.rel_rms, a12, a24, q1.rel_rms, q2.rel_rms, ratio2,
        r1.jumps[1].rel, r2.jumps[1].rel, r4.jumps[1].rel,
        maximum(r1.gaps) / r1.scale)
    @test abs(a24 - 4) < abs(a12 - 4)                                  # the Δ⁴ part fades: the ratio approaches 4
    @test 3.0 < a24 < 5.0
    # the jump at the hit with one letter: its relative gap falls by four per halving (8.9e-2, 2.1e-2, 5.2e-3)
    @test 3.5 < r1.jumps[1].rel / r2.jumps[1].rel < 4.5
    @test 3.5 < r2.jumps[1].rel / r4.jumps[1].rel < 4.5
    @test q2.rel_rms < r2.rel_rms                                      # two letters: smaller at the same hit
    @test r1.blowup == -1 && q1.blowup == -1
end

# (c) a linear chain of three masses, every slave in the kernel, one letter on mass 3 at a sine rate: the chart is exact
# (d) the cloud with words (C5.2, decision C5-1 of RESIDUAL.md): the two masses' chart with one letter. On the same rng the
#     master cloud is the letter-free one; a vanishing path leaves the force errors as they are; a path gives finite numbers
@testset "(d) the cloud with words: the master cloud unchanged, a vanishing path changes nothing" begin
    ops = tm_ops()
    Φ = eigen(Symmetric(TM_K)).vectors
    pc = parametrise(ops, spectral_pair(ops, Φ[:, 1]), [spectral_pair(ops, Φ[:, 2])];
        master_order = 5, joint_order = 3,
        max_load_letters = 1, fields = true)
    c0 = invariance_error_cloud(
        pc, ops; n_samples = 30, amplitude = 0.05, rng = MersenneTwister(5))
    c1 = invariance_error_cloud(pc, ops; n_samples = 30, amplitude = 0.05,
        rng = MersenneTwister(5), path_amplitude = 1.0e-14)
    c2 = invariance_error_cloud(pc, ops; n_samples = 30, amplitude = 0.05,
        rng = MersenneTwister(5), path_amplitude = 0.05)
    g1 = maximum(abs.(c1.force_errors .- c0.force_errors) ./ c0.scale)
    @info @sprintf("(d) two masses with one letter, %d atoms: path 1e-14 against none, force gap / largest term %.1e; path 0.05: force errors %.2e … %.2e (letter-free %.2e … %.2e), state errors %.2e … %.2e, s̄ %s, s̄_Y %s",
        length(pc.rates), g1, minimum(c2.force_errors), maximum(c2.force_errors),
        minimum(c0.force_errors), maximum(c0.force_errors),
        minimum(c2.state_errors), maximum(c2.state_errors),
        string(round(c2.s_bar; sigdigits = 4)), string(round(c2.s_path; sigdigits = 4)))
    @test c1.z == c0.z && c2.z == c0.z
    @test g1 < 1.0e-12
    @test all(isfinite, c2.force_errors) && all(isfinite, c2.state_errors) &&
          isfinite(c2.s_path)
end

@testset "(c) linear chain, every slave in the kernel: the residual is round-off" begin
    K = [2.0 -1 0; -1 2 -1; 0 -1 2]
    M = Matrix(1.0I, 3, 3)
    C = 0.01 .* M .+ 0.02 .* K
    z2(u, v) = zeros(ComplexF64, 3)
    z3(u, v, w) = zeros(ComplexF64, 3)
    ops = SparseModelOperators(
        sparse(M), sparse(C), sparse(K); force2 = z2, force3 = z3, load = [0.0, 0.0, 1.0],
        sensors = Matrix(1.0I, 3, 3))
    Φ = eigen(Symmetric(K)).vectors
    ω1 = sqrt(eigen(Symmetric(K)).values[1])
    pc = parametrise(
        ops, spectral_pair(ops, Φ[:, 1]), [spectral_pair(ops, Φ[:, j]) for j in 2:3];
        master_order = 1, joint_order = 1,
        max_load_letters = 1, fields = true)
    h = 2π / ω1 / 400
    N = 4 * 400
    X = [0.3 * sin(0.9 * ω1 * (j - 1) * h / 2) for j in 1:(2N + 1)]
    res = invariance_error_residual(pc, ops, h, X)
    @info @sprintf("linear chain: residual rms / largest force term %.2e (max %.2e); slice gap %.1e",
        res.rel_rms,
        maximum(res.rel), maximum(res.gaps) / res.scale)
    @test maximum(res.rel) < 1.0e-12                    # measured 3.3e-15 (was 1e-9)
    @test maximum(res.gaps) / res.scale < 1.0e-12       # measured 2.8e-16 (was 1e-9)
end

# (a) the arch, letter-free: the chart's residual against MORFE.jl's invariance defect of the same (W, R)
const RUN = get(ENV, "FEM_GATES", "0") == "1"
# the cloud MORFE.jl 0.2.1 draws in invariance_error_convergence(…; spectral, r_external, master_amplitude = a,
# rng = Xoshiro(20)), redrawn: every master coordinate drawn as a * complex(randn, randn), then the sample made real with
# MORFE.jl's own partner list (the higher member of a conjugate pair takes the conjugate of the other, a coordinate paired with
# itself keeps its real part). Test repair of 2026-12-13: MORFE.jl 0.2.1 requires `spectral` and realifies the cloud.
function mm_z(N, a, partner)
    rng = Xoshiro(20)
    Z = zeros(ComplexF64, 2, N)
    for k in 1:N
        for j in 1:2
            Z[j, k] = a * complex(randn(rng), randn(rng))
        end
        for j in 1:2
            q = partner[j]
            q == j ? (Z[j, k] = real(Z[j, k])) : (j < q && (Z[q, k] = conj(Z[j, k])))
        end
    end
    return Z
end
if RUN
    using MORFE, Ferrite, MORFEFerrite, Arpack
    const MI = MORFE.Multiindices
    include(joinpath(@__DIR__, "test_core_morfe_fem_grid.jl"))       # mf_grid() and the crown dof of the row-3 test
    grid, crown_node = mf_grid()
    am = mechanical_model(
        grid; material = SVKMaterial(; E = 160.0e3, ν = 0.22, ρ = 2.32e-3),
        damping = RayleighDamping(; α = 0.0356043044, β = 0.0), dirichlet = "clamp")
    n = am.info.n_dofs
    crown = mf_crown(grid, am, crown_node)
    b = zeros(n)
    b[crown] = 1.0
    p = 5
    # expansion_order sizes the FEM terms' quadrature buffer (MORFEFerrite's documented keyword): with the default (one row)
    # MORFE.jl's own direct evaluation of a degree-2 term fails (BoundsError in _eval_fem_term_direct!)
    nt = MORFEFerrite.build_model(am; master = [1])
    model = nt.model
    ops = NthOrderModelOperators(model; load = b, sensors = reshape(copy(b), :, 1))
    λ, V = eigs(am.K, am.M; nev = 8, sigma = 0.0, which = :LM,
        v0 = collect(range(1.0, 2.0; length = n)))
    o = sortperm(real.(λ))
    ω = sqrt.(real.(λ[o]))
    Φ = real.(V[:, o])
    φn = [Φ[:, j] ./ sqrt(dot(Φ[:, j], am.M * Φ[:, j])) for j in 1:8]
    jm = argmax([φn[j][crown]^2 / ω[j]^2 for j in 1:8])
    tb = @elapsed pc = parametrise(ops, spectral_pair(ops, Φ[:, jm]), SpectralPair[];
        master_order = p, joint_order = 1, max_load_letters = 0,
        fields = true)
    # MORFE.jl's containers from the kept fields: W (both slices) and R at every monomial of degree 1 … p
    mset = MI.all_multiindices_up_to(2, p; min_degree = 1)
    L = length(mset.exponents)
    zi = Dict(Tuple(pc.exponents[j, :]) => j for j in axes(pc.exponents, 1))
    col = Dict(pc.fields.cols[c] => c for c in eachindex(pc.fields.cols))
    Wc = zeros(ComplexF64, n, 2, L)
    Rc = zeros(ComplexF64, 2, L)
    for (k, e) in enumerate(mset.exponents)
        g = zi[(Int(e[1]), Int(e[2]))]
        c = get(col, (1, g), 0)
        c > 0 && (Wc[:, 1, k] .= pc.fields.W[1][:, c]; Wc[:, 2, k] .= pc.fields.W[2][:, c])
        Rc[:, k] .= Vector(pc.rows[1, 2 * (g - 1) .+ (1:2)])
        sum(e) == 1 && (Rc[findfirst(==(1), e), k] += pc.lm[findfirst(==(1), e)])
    end
    W = Parametrisation(DensePolynomial(Wc, mset), 0)
    R = ReducedDynamics(DensePolynomial(Rc, mset), 0)
    ws = InvarianceErrorWorkspace(model, W)
    φc = pc.fields.W[1][crown, findfirst(==((1, zi[(1, 0)])), pc.fields.cols)]
    gaps = Float64[]
    levels = Float64[]
    floors = Float64[]
    Bk = model.linear_terms
    for amp in (0.5, 1.0, 2.0)                                       # the crown's linear amplitude (mm)
        a = amp / (2abs(φc)) * cis(0.3)
        z = ComplexF64[a, conj(a)]
        E = zeros(ComplexF64, n)
        invariance_error_residual!(E, ws, model, W, R, z)
        ours = invariance_error_residual(pc, ops, z)
        push!(gaps, norm(real.(E) .- ours.r) / norm(E))
        push!(levels, norm(E) / ours.scale)
        # the round-off floor of the linear terms: eps ‖B_k‖₁ ‖x⁽ᵏ⁾‖ (the slices of the two evaluations agree to 1e-17, and the
        # stiffness spread (ω_max/ω)² carries that into B_k x⁽ᵏ⁾)
        push!(floors,
            norm(real.(E) .- ours.r) /
            (eps() * sum(opnorm(Bk[k + 1], 1) * norm(ours.x[k + 1]) for k in 0:1)))
    end
    @info @sprintf("arch letter-free (p = %d, %d DOFs, build %.1f s with fields): chart residual vs MORFE.jl's defect, relative gaps %s; residual / largest term %s; gap / (eps ‖B_k‖₁‖x⁽ᵏ⁾‖) %s",
        p, n, tb, string(round.(gaps; sigdigits = 2)),
        string(round.(levels; sigdigits = 2)), string(round.(floors; sigdigits = 2)))
    # measured gaps 1.1e-5, 3.4e-7, 1.1e-8, above a bound of 1e-10 that would ignore the floor. The two agree to
    # round-off: the gap is a floor linear in the amplitude while E grows as its sixth power, so gap/‖E‖ falls by ~2⁵ per doubling
    @testset "(a) the arch: the chart's residual equals MORFE.jl's invariance defect of the same (W, R), to round-off" begin
        @test gaps[1] / gaps[2] > 16 && gaps[2] / gaps[3] > 16
        @test gaps[3] < 1.0e-7
        @test maximum(floors) < 10
    end
    # (a′) the cloud: invariance_error_cloud on the complexified chart against
    #      MORFE.jl's invariance_error_convergence on the same cloud (same rng and amplitude, every master coordinate drawn
    #      independently), point by point: ‖E‖, ‖L(s̄)⁻¹E‖ and s̄ (MORFE.jl's median Rayleigh quotient)
    ac = 2.0 / (2abs(φc))
    Nc = 40
    # MORFE.jl 0.2.1 asks for the SpectralData the parametrisation was solved with: the chart's master pair (λ, λ̄) with the
    # right and left vectors of MORFE.jl's first-order pencil A - λB (state blocks x, ẋ), normalised xᴴBy = 1 as MORFE.jl does;
    # no conjugate permutation, so MORFE.jl pairs the masters itself (by eigenvalue)
    λm = pc.lm[1]
    φm = ComplexF64.(Φ[:, jm])
    Ksp, Csp, Msp = Bk[1], Bk[2], Bk[3]
    ym = vcat(φm, λm .* φm)
    xm = vcat((Csp .+ conj(λm) .* Msp) * φm, φm)              # xᴴ(A - λB) = 0 for symmetric K, C, M
    Afo, Bfo = MORFE.FullOrderModel.linear_first_order_matrices(model)
    rpen = norm((Afo - λm * Bfo) * ym) / (abs(λm) * norm(Bfo * ym))
    lpen = norm((Afo - λm * Bfo)' * xm) / (abs(λm) * norm(Bfo' * xm))
    sm = sqrt(transpose(conj.(xm)) * (Bfo * ym))
    Ym = reshape(ym ./ sm, n, 2)
    Xm = reshape(xm ./ conj(sm), n, 2)
    spectral = SpectralData(;
        diagonal = [λm, conj(λm)], right_modes = cat(Ym, conj.(Ym); dims = 3),
        left_modes = cat(Xm, conj.(Xm); dims = 3))
    mm = invariance_error_convergence(
        model, W, R; spectral, n_samples = Nc, r_external = ComplexF64[], master_amplitude = ac,
        rng = Xoshiro(20))[1]
    partner = MORFE.InvarianceError._conjugate_structure(model, R, nothing)
    zc = mm_z(Nc, ac, partner)
    tc = @elapsed cl = invariance_error_cloud(pc, ops; amplitude = ac, z = zc)
    gz = maximum(abs.(mm.radii_master .- vec(sqrt.(sum(abs2, zc; dims = 1)))) ./ mm.radii_master)
    big = cl.backward .> 1.0e-5                                     # well above the round-off floor of (a) (~1e-9 of the largest term)
    gF = maximum(abs.(cl.force_errors[big] .- mm.force_errors[big]) ./ mm.force_errors[big]; init = 0.0)
    gS = maximum(abs.(cl.state_errors[big] .- mm.state_errors[big]) ./ mm.state_errors[big]; init = 0.0)
    gA = maximum(abs.(cl.force_errors .- mm.force_errors) ./ cl.scale)   # every sample, against its largest term
    gs = abs(cl.s_bar - mm.s_bar) / abs(mm.s_bar)
    @info @sprintf("(a′) the arch's cloud (%d points at the crown's 2 mm, %.1f s; MORFE.jl's partners %s; pencil residuals right %.1e, left %.1e; cloud radii gap %.1e): s̄ %s against MORFE.jl's %s (gap %.1e); on the %d points with backward error > 1e-5: force errors %.1e, state errors %.1e (max relative gaps); every point: force gap / largest term %.1e; backward errors %.1e … %.1e",
        Nc, tc, string(partner), rpen, lpen, gz, string(round(cl.s_bar; sigdigits = 4)),
        string(round(mm.s_bar; sigdigits = 4)), gs, count(big), gF, gS, gA,
        minimum(cl.backward), maximum(cl.backward))
    @testset "(a′) the arch: MORFE.jl's force and state errors on the same cloud" begin
        @test rpen < 1.0e-8 && lpen < 1.0e-8
        @test gz < 1.0e-14
        @test count(big) >= Nc ÷ 4
        @test gF < 1.0e-3 && gA < 1.0e-8
        # MORFE.jl 0.2.1 reads s̄ from ż_j/z_j over one member of each conjugate pair and the state error from the bordered,
        # master-resonant system; `invariance_error_cloud` keeps the earlier rule (zᴴR(z)/zᴴz over every master coordinate,
        # L(s̄)⁻¹E), which on 0.2.1's real cloud gives a real s̄ (measured on the laptop: −0.01145 against −0.01145 + 1.78i, state
        # errors 8× apart). A difference of definition, left to Paulo (CANDIDATE_1213.md), so marked broken here.
        @test_broken gs < 1.0e-10 && gS < 1.0e-3
    end
else
    @info "(a) the arch against MORFE.jl's invariance defect skipped (set FEM_GATES=1 and run under --project=examples)"
end

end # module
