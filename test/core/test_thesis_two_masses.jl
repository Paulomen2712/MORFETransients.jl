# The two masses of the thesis (Chapters 3 and 4; examples/two_masses): m = 1, ground springs k_g = 1, coupling
# k_c = 1, dampers c_g = 0.02, c_c = 0.04, a cubic spring κ x₁³ (κ = 1) on mass 1. Load 1 is a force on mass 1, load 2 multiplies
# the ground spring of mass 1. The in-phase pair is the master, the out-of-phase pair the kept slave.
#   (1) every stored coefficient solves its equation, to round-off;
#   (2) the jump under an impact: the masters' part plus the convolutions' is the full model's;
#   (3) the rates of the convolutions are λ₂ − λ_γ, with the eigenvalues worked by hand in Chapter 4;
#   (4) the product of two convolutions obeys the product rule;
#   (5) the mirrored half of the parametrisation is the conjugate of the computed half;
#   (6) the invariance residual falls with the load at the order P + 1 for the joint orders P = 1, 2, 3;
#   (7) the two numbers of the walkthrough: the slave's modal load −0.2042 i, the relative error 0.0021.
module ThesisTwoMasses

using Test, LinearAlgebra, SparseArrays, Printf
using MORFETransients

const kg, kc, cg, cc, κ = 1.0, 1.0, 0.02, 0.04, 1.0
const C = [cg + cc -cc; -cc cg + cc]
const K = [kg + kc -kc; -kc kg + kc]
const G1 = [-kg 0.0; 0.0 0.0]                                      # load 2: the force −k_g x₁ on mass 1
cubic(u, v, w) = ComplexF64[κ * u[1] * v[1] * w[1], 0]
const ops = SparseModelOperators(sparse(1.0I, 2, 2), sparse(C), sparse(K);
    force2 = (u, v) -> zeros(ComplexF64, 2), force3 = cubic,
    load = [Load([1.0, 0.0]), Load([0.0, 0.0]; G1 = sparse(G1))], sensors = Matrix(1.0I, 2, 2))
const master = spectral_pair(ops, [1.0, 1.0] ./ sqrt(2))
const slave = spectral_pair(ops, [1.0, -1.0] ./ sqrt(2))
# the eigenvalues by hand: the in-phase mode has stiffness k_g and damping c_g, the out-of-phase mode k_g + 2k_c and c_g + 2c_c
const λ1 = complex(-cg / 2, sqrt(kg - (cg / 2)^2))
const λ2 = complex(-(cg + 2cc) / 2, sqrt(kg + 2kc - ((cg + 2cc) / 2)^2))
function build(; master_order, joint_order, max_load_letters)
    parametrise(
        ops, master, [slave]; master_order, joint_order, max_load_letters, fields = true)
end
const pc = build(master_order = 5, joint_order = 3, max_load_letters = 2)

# the two pulses of examples/two_masses/loads.jl, over three master periods
const T = 3 * 2π / imag(λ1)
const h = 0.01
const N = round(Int, T / h)
pulse1(t) = t < 2.0 ? 0.2 * sin(π * t / 2)^2 * (1 + cos(3.1t)) : 0.0
pulse2(t) = 0.5 < t < 4.5 ? 0.4 * sin(π * (t - 0.5) / 4)^2 * (0.6 + cos(2.3t)) : 0.0
loads(ε) = [ε * p((j - 1) * h / 2) for j in 1:(2N + 1), p in (pulse1, pulse2)]

# ---- (1) --------------------------------------------------------------------------------------------------------------------
# Polynomials in the masters z, the convolutions Y and the loads' rates ẋ: a Dict from the exponents to the coefficient. The state
# and its velocity are such polynomials, with the stored coefficients. Their time derivative follows from ż and Ẏ of the reduced
# model. Put into the equations of motion, every monomial that the truncation keeps must have the coefficient zero.
const na = length(pc.rates)
const nv = 2 + na + 2
unit(i) = ntuple(j -> Int(j == i), nv)
padd!(a, b, s = 1) = (for (k, v) in b
        a[k] = get(a, k, zero(ComplexF64)) + s * v
    end; a)
function pmul(a, b)
    (c = Dict{NTuple{nv, Int}, ComplexF64}();
        for (k, v) in a, (l, w) in b
            c[k .+ l] = get(c, k .+ l, 0.0im) + v * w
        end; c)
end
letters_of(k) = sum(k[2 + a] * pc.atom_letters[a] for a in 1:na) + k[nv - 1] + k[nv]
masters_of(k) = k[1] + k[2]
function kept(k)
    letters_of(k) == 0 ? masters_of(k) <= 5 :
    letters_of(k) <= 2 && masters_of(k) + letters_of(k) <= 3
end
zmono(g) = ntuple(j -> j <= 2 ? pc.exponents[g, j] : 0, nv)
function ymono(P)
    k = ntuple(_ -> 0, nv)
    while P != 1
        k = k .+ unit(2 + pc.mono_atom[P])
        P = pc.mono_parent[P]
    end
    return k
end
function ring_residuals()
    x = [Dict{NTuple{nv, Int}, ComplexF64}() for _ in 1:2, _ in 1:2]                    # x[i, 1] the displacement, x[i, 2] the velocity
    for (c, (P, g)) in enumerate(pc.fields.cols), k in 1:2, i in 1:2
        padd!(x[i, k], Dict(zmono(g) .+ ymono(P) => pc.fields.W[k][i, c]))
    end
    dvar = [Dict{NTuple{nv, Int}, ComplexF64}() for _ in 1:(2 + na)]                    # ż_1, ż_2, Ẏ_a
    for v in 1:2
        dvar[v][unit(v)] = pc.lm[v]
        for l in 1:2
            padd!(dvar[v], Dict(unit(2 + na + l) => pc.gM[v, l]))
        end
        for (A, rate) in ((pc.rows, ntuple(_ -> 0, nv)), (pc.grows[1], unit(nv - 1)), (
            pc.grows[2], unit(nv)))
            nnz(A) == 0 && continue
            for (P, col, val) in zip(findnz(A)...)
                (col - 1) % 2 + 1 == v &&
                    padd!(dvar[v], Dict(zmono((col - 1) ÷ 2 + 1) .+ ymono(P) .+ rate =>
                        val))
            end
        end
    end
    for a in 1:na
        dvar[2 + a][unit(2 + a)] = pc.rates[a]
        for l in 1:2, (P, val) in zip(findnz(pc.drive[l][:, a])...)

            padd!(dvar[2 + a], Dict(ymono(P) .+ unit(2 + na + l) => val))
        end
    end
    ddt(p) = (q = Dict{NTuple{nv, Int}, ComplexF64}();
        for (k, v) in p, i in 1:(2 + na)
            k[i] == 0 && continue
            padd!(q, pmul(Dict(k .- unit(i) => k[i] * v), dvar[i]))
        end; q)
    kin = [padd!(ddt(x[i, 1]), x[i, 2], -1) for i in 1:2]                               # ẋ − v
    dyn = map(1:2) do i                                                               # v̇ + C v + K x + f(x) − Σ G_l(x) ẋ_l
        r = ddt(x[i, 2])
        for j in 1:2
            padd!(r, x[j, 2], C[i, j])
            padd!(r, x[j, 1], K[i, j])
        end
        i == 1 && padd!(r, pmul(x[1, 1], pmul(x[1, 1], x[1, 1])), κ)
        i == 1 && padd!(r, Dict(unit(nv - 1) => 1.0 + 0im), -1)
        i == 1 && padd!(r, pmul(x[1, 1], Dict(unit(nv) => complex(kg))))
        r
    end
    return kin, dyn
end
@testset "(1) every stored coefficient solves its equation" begin
    kin, dyn = ring_residuals()
    all_k = union(keys.(kin)..., keys.(dyn)...)
    keep = filter(kept, collect(all_k))
    out = filter(!kept, collect(all_k))
    worst(ks) = maximum(maximum(abs(get(p, k, 0.0im)) for k in ks)
    for p in (kin..., dyn...))
    largest = maximum(maximum(abs, W) for W in pc.fields.W)
    @info @sprintf("two masses of the thesis: %d equations kept, the largest residual %.1e (largest coefficient %.2f); outside the truncation %.1e",
        2 * length(keep), worst(keep), largest, worst(out))
    @test length(keep) > 100
    @test worst(keep) < 1.0e-12 * largest
    @test worst(out) > 1.0e-3                                          # the check sees what is not solved
end

# ---- (2) --------------------------------------------------------------------------------------------------------------------
modal_load(p) = p.φ[1] / (2im * imag(p.λ))                            # the force on mass 1 on a mode: ψᴴe₁, ψᴴ = yᵀ/(2i Im λ)
@testset "(2) the jump under an impact" begin
    masters = 2 .* real.(master.φ .* (master.λ * modal_load(master)))
    convolutions = 2 .* real.(slave.φ .* (slave.λ * modal_load(slave)))
    @test masters ≈ [0.5, 0.5] atol = 1.0e-14                           # Chapter 4: the velocity jumps by the half in phase (masters)
    @test convolutions ≈ [0.5, -0.5] atol = 1.0e-14                     # and the half out of phase (convolutions),
    @test masters .+ convolutions ≈ [1.0, 0.0] atol = 1.0e-14           # together the full model's M⁻¹g
    # the same on the built model with the cubic spring, from rest: the gap to the full model's jump, relative to the jump
    one_letter = build(master_order = 5, joint_order = 3, max_load_letters = 1)
    j = [invariance_error_residual(one_letter, ops, h, zeros(21, 2), ImpactTrain([0], [1], [Δ])).jumps[1].rel
         for Δ in (1.0, 0.5, 0.25)]
    @info @sprintf("jump gap over the jump, one load letter: %.2e, %.2e, %.2e (impulse 1, 1/2, 1/4), ratios %.2f, %.2f",
        j..., j[1] / j[2], j[2] / j[3])
    @test j[1] < 0.2
    @test 3.5 < j[2] / j[3] < 4.5                                      # one letter: the gap falls by four when the hit is halved
end

# ---- (3) --------------------------------------------------------------------------------------------------------------------
@testset "(3) the rates of the convolutions" begin
    @test master.λ ≈ λ1 atol = 1.0e-14
    @test slave.λ ≈ λ2 atol = 1.0e-14
    @test real(λ1) == -0.01 && real(λ2) ≈ -0.05
    for a in 1:na
        (_, γ1, γ2) = pc.atom_element[a]
        s = γ1 * λ1 + γ2 * conj(λ1)
        @test minimum(abs.(pc.rates[a] .- ((λ2, conj(λ2)) .- s))) < 1.0e-13
        @test real(pc.rates[a]) ≈ -0.05 + 0.01 * (γ1 + γ2) atol = 1.0e-13
    end
end

# ---- (4) --------------------------------------------------------------------------------------------------------------------
@testset "(4) the product of two convolutions obeys the product rule" begin
    # d(Z_a Z_b) = (μ_a + μ_b) Z_a Z_b dt + D_a Z_b dX + D_b Z_a dX. So the product is the sum of the two words "a then b" and "b then a",
    # here integrated on their own (RK4, step h) beside the products that the reduced model evaluates along the run.
    RP = MORFETransients.OnlineIntegration
    n0 = round(Int, 4 / h)
    P = Vector{Vector{ComplexF64}}()
    RP._pc_run!(zeros(2, n0 + 1), zeros(ComplexF64, 2, n0 + 1), pc,
        RP.ProductIntegrationCache(pc), h, loads(1.0)[1:(2n0 + 1), :], nothing, nothing;
        onstep = (k, z, p) -> push!(P, copy(p)))                # P[k + 1] at the time k h: the first call is the start
    single = Dict(pc.mono_atom[i] => i
    for i in 2:length(pc.mono_parent) if pc.mono_parent[i] == 1)
    D(a, l) = (A = pc.drive[l]; A[1, a])                                # the constant drive of a one-letter convolution
    pairs_ab = [(i, pc.mono_atom[pc.mono_parent[i]], pc.mono_atom[i])
                for i in 2:length(pc.mono_parent)
                if pc.mono_letters[i] == 2 && pc.mono_parent[i] != 1]
    @test !isempty(pairs_ab)
    worst = 0.0
    half = Inf
    for (i, a, b) in pairs_ab
        μa, μb = pc.rates[a], pc.rates[b]
        dr(c, t) = D(c, 1) * pulse1(t) + D(c, 2) * pulse2(t)
        f(t, y) = ComplexF64[μa * y[1] + dr(a, t), μb * y[2] + dr(b, t),
            (μa + μb) * y[3] + y[1] * dr(b, t), (μa + μb) * y[4] + y[2] * dr(a, t)]
        y = zeros(ComplexF64, 4)
        err = 0.0
        top = 0.0
        one = 0.0
        for k in 1:n0
            t = (k - 1) * h
            k1 = f(t, y)
            k2 = f(t + h / 2, y .+ h / 2 .* k1)
            k3 = f(t + h / 2, y .+ h / 2 .* k2)
            k4 = f(t + h, y .+ h .* k3)
            y = y .+ h / 6 .* (k1 .+ 2k2 .+ 2k3 .+ k4)
            p = P[k + 1][i]
            err = max(err, abs(p - y[3] - y[4]))
            one = max(one, abs(p - y[3]))
            top = max(top, abs(p))
        end
        top > 0 || continue
        worst = max(worst, err / top)
        half = min(half, one / top)
    end
    @info @sprintf("product rule on %d products of two convolutions: largest gap %.1e; with one of the two words only %.1e",
        length(pairs_ab), worst, half)
    @test worst < 1.0e-6
    @test half > 1.0e-2                                                 # one word alone is not the product
end

# ---- (5) --------------------------------------------------------------------------------------------------------------------
@testset "(5) the mirrored half is the conjugate" begin
    swap(k) = (k[2], k[1])
    g_of = Dict(Tuple(pc.exponents[g, :]) => g for g in axes(pc.exponents, 1))
    mirror_g = [g_of[swap(Tuple(pc.exponents[g, :]))] for g in axes(pc.exponents, 1)]
    mirror_a = map(1:na) do a
        (r, γ1, γ2) = pc.atom_element[a]
        only(findall(
            b -> pc.atom_element[b] == (r, γ2, γ1) &&
                 abs(pc.rates[b] - conj(pc.rates[a])) < 1.0e-12,
            1:na))
    end
    P_of = Dict(ymono(P) => P for P in eachindex(pc.mono_parent))
    mirror_P = map(eachindex(pc.mono_parent)) do P
        k = ymono(P)
        P_of[ntuple(j -> 2 < j <= 2 + na ? k[2 + mirror_a[j - 2]] : k[j], nv)]
    end
    @test conj(pc.lm[1]) == pc.lm[2]
    @test conj.(pc.gM[1, :]) ≈ pc.gM[2, :] atol = 1.0e-15
    col = Dict(c => i for (i, c) in enumerate(pc.fields.cols))
    gap = 0.0
    for (i, (P, g)) in enumerate(pc.fields.cols), W in pc.fields.W

        gap = max(gap, maximum(abs, W[:, col[(mirror_P[P], mirror_g[g])]] .-
                                    conj.(W[:, i])))
    end
    @test gap < 1.0e-14
    rows = Matrix(pc.rows)
    drive = Matrix.(pc.drive)
    @test maximum(abs(rows[mirror_P[P], 2 * (mirror_g[g] - 1) + 3 - v] -
                      conj(rows[P, 2 * (g - 1) + v]))
    for P in axes(rows, 1), g in axes(pc.exponents, 1), v in 1:2) < 1.0e-14
    @test maximum(abs(d[mirror_P[P], mirror_a[a]] - conj(d[P, a]))
    for d in drive, P in axes(rows, 1), a in 1:na) < 1.0e-14
end

# ---- (6) --------------------------------------------------------------------------------------------------------------------
@testset "(6) the order of the invariance residual at the joint orders 1, 2, 3" begin
    for P in 1:3
        p = build(master_order = P, joint_order = P, max_load_letters = P)
        r = [invariance_error_residual(p, ops, h, loads(ε); every = 10).rms for ε in (0.1, 0.05)]
        slope = log2(r[1] / r[2])
        @info @sprintf("joint order %d: residual %.2e at a tenth of the load, %.2e at a twentieth, slope %.2f",
            P, r..., slope)
        @test abs(slope - (P + 1)) < 0.15
    end
end

# ---- (7) --------------------------------------------------------------------------------------------------------------------
function full_model(ε, m)                                              # the equations of motion by RK4 at the step h/m
    rhs(t, y) = [y[3],
        y[4],
        -C[1, 1] * y[3] - C[1, 2] * y[4] - K[1, 1] * y[1] - K[1, 2] * y[2] - κ * y[1]^3 +
        ε * pulse1(t) - kg * y[1] * ε * pulse2(t),
        -C[2, 1] * y[3] - C[2, 2] * y[4] - K[2, 1] * y[1] - K[2, 2] * y[2]]
    hh = h / m
    y = zeros(4)
    out = zeros(2, N + 1)
    for k in 1:(N * m)
        t = (k - 1) * hh
        a = rhs(t, y)
        b = rhs(t + hh / 2, y .+ hh / 2 .* a)
        c = rhs(t + hh / 2, y .+ hh / 2 .* b)
        e = rhs(t + hh, y .+ hh .* c)
        y = y .+ hh / 6 .* (a .+ 2b .+ 2c .+ e)
        k % m == 0 && (out[:, k ÷ m + 1] .= y[1:2])
    end
    return out
end
@testset "(7) the two numbers of the walkthrough" begin
    g21 = modal_load(slave)
    run = integrate_product(pc, h, loads(1.0))
    full = full_model(1.0, 4)
    err = norm(run.obs .- full) / norm(full)
    @info @sprintf("the slave's modal load %.5f i, relative error of the words %.5f",
        imag(g21), err)
    @test abs(real(g21)) < 1.0e-15 && round(imag(g21); digits = 4) == -0.2042
    @test round(err; digits = 4) == 0.0021
end

end # module
