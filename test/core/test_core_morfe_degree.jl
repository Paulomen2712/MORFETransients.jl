# Multilinear terms of any degree on the non-mesh path. A MORFE.jl
# NthOrderModel of three masses (unit masses and springs between walls, Rayleigh damping) with quadratic, cubic, quartic and
# quintic springs as MultilinearMaps (the quartic one between masses 1 and 2, so its slots read different items), and a second
# model that adds a velocity-reading quartic term (multiindex (3, 1)). The product chart through NthOrderModelOperators at letter
# order 0 (the letter-free chart W(z), R(z), graph style, master order 5), its sensors every displacement and every velocity,
# against MORFE.jl's own solve_parametrisation in graph style with the same master pair: W (both slices) and R equal to
# round-off at every monomial of degree 2 to 5.
#   D1  springs of degree 2 to 5;
#   D2  the same plus c₄ x₁³ẋ₁ (slots of two kinds: the mean over the 4! slot orders).
module CoreMorfeDegree

using Test, LinearAlgebra, SparseArrays
using MORFE
using MORFETransients
using MORFETransients: NthOrderModelOperators
const MI = MORFE.Multiindices

const DG_N = 3
function dg_linear()
    E = zeros(DG_N + 1, DG_N)
    for s in 0:DG_N
        s > 0 && (E[s + 1, s] -= 1.0)
        s < DG_N && (E[s + 1, s + 1] += 1.0)
    end
    K = E' * E
    M = Matrix(1.0I, DG_N, DG_N)
    C = 0.01 .* M .+ 0.005 .* K
    return K, C, M                                  # dense: MORFE.jl's DefaultEigensolver (`spectrum`) needs dense matrices
end

# MORFE.jl's sign: the terms are on the right-hand side, K x + C ẋ + M ẍ = F(x, ẋ)
function dg_terms(; velocity::Bool = false)
    κ2, κ3, κ4, κ5, c4 = 0.3, 0.5, 0.4, 0.2, 0.1
    t2 = MultilinearMap((r, a, b) -> (r[1] -= κ2 * a[1] * b[1]; r), (2, 0))
    t3 = MultilinearMap((r, a, b, c) -> (r[1] -= κ3 * a[1] * b[1] * c[1]; r), (3, 0))
    t4 = MultilinearMap(
        (r, a, b, c, d) -> begin
            e = (a[1] - a[2]) * (b[1] - b[2]) * (c[1] - c[2]) * (d[1] - d[2])
            r[1] -= κ4 * e
            r[2] += κ4 * e
            r
        end,
        (4, 0))
    t5 = MultilinearMap(
        (r, a, b, c, d, f) -> (
            r[3] -= κ5 * a[3] * b[3] * c[3] * d[3] * f[3]; r), (5, 0))
    tv = MultilinearMap((r, a, b, c, v) -> (r[1] -= c4 * a[1] * b[1] * c[1] * v[1]; r), (
        3, 1))
    return velocity ? (t2, t3, t4, t5, tv) : (t2, t3, t4, t5)
end

function dg_compare(; velocity::Bool = false, p::Int = 5)
    K, C, M = dg_linear()
    n = DG_N
    model = NthOrderModel((K, C, M), dg_terms(; velocity))
    # MORFE.jl: its spectrum, the slowest pair as the master pair, graph style, no conjugate symmetry
    sp = spectrum(model)
    i = findfirst(λ -> imag(λ) > 0, sp.eigenvalues)
    λ = sp.eigenvalues[i]
    Y = sp.eigenmodes[:, :, i]
    X = sp.left_eigenmodes_orders[:, :, i]
    spectral = SpectralData(;
        diagonal = [λ, conj(λ)], right_modes = cat(Y, conj.(Y); dims = 3),
        left_modes = cat(X, conj.(X); dims = 3))
    mset = MI.all_multiindices_up_to(2, p; min_degree = 1)
    res = resonance_set_from_graph_style(
        mset, [λ, conj(λ)], ComplexF64[], ComplexF64[], 1.0e-10)
    Wm, Rm = solve_parametrisation(
        model, mset, spectral, res; conjugate_permutation = nothing,
        options = ParametrisationOptions(; show_progress = false))
    # the product chart of the same model object, the same right mode, letter order 0
    S = hcat(Matrix(1.0I, n, n), Matrix(1.0I, n, n))
    ops = NthOrderModelOperators(model; load = reshape([0.0, 0.0, 1.0], n, 1), sensors = S,
        sensor_kinds = vcat(fill(:displacement, n), fill(:velocity, n)))
    pc = parametrise(ops, spectral_pair(ops, λ, Y[:, 1]), SpectralPair[];
        master_order = p, joint_order = 1, max_load_letters = 0)
    zi = Dict(Tuple(pc.exponents[j, :]) => j for j in axes(pc.exponents, 1))
    np = 2n
    gaps = Dict{Int, NTuple{3, Float64}}()
    for (k, e) in enumerate(mset.exponents)
        d = sum(e)
        d >= 2 || continue
        j = zi[(Int(e[1]), Int(e[2]))]
        u = Vector(pc.obs[1, np * (j - 1) .+ (1:n)])
        v = Vector(pc.obs[1, np * (j - 1) .+ ((n + 1):(2n))])
        r = Vector(pc.rows[1, 2 * (j - 1) .+ (1:2)])
        um = Wm.poly.coefficients[:, 1, k]
        vm = Wm.poly.coefficients[:, 2, k]
        rm = Rm.poly.coefficients[:, k]
        g = (norm(u .- um) / norm(um), norm(v .- vm) / norm(vm),
            norm(r .- rm) / max(norm(rm), eps()))
        gaps[d] = haskey(gaps, d) ? max.(gaps[d], g) : g
    end
    return (;
        gaps, fhigh = pc.counts.fhigh, vel = norm(Y[:, 2] .- λ .* Y[:, 1]) / norm(Y[:, 2]))
end

for (tag, velocity) in (("D1 springs of degree 2 to 5", false),
    ("D2 and a velocity-reading quartic term", true))
    @testset "$tag: the letter-free chart equals MORFE.jl's graph-style parametrisation" begin
        c = dg_compare(; velocity)
        @info "$tag: degree => (W displacement, W velocity, R) relative gaps $(sort(collect(c.gaps))); degree ≥ 4 evaluations $(c.fhigh)"
        @test c.vel < 1.0e-12                                 # MORFE's second block is λφ: the velocity slice
        @test c.fhigh > 0
        @test sort(collect(keys(c.gaps))) == 2:5
        @test maximum(maximum(g) for g in values(c.gaps)) < 1.0e-10
    end
end

end # module
