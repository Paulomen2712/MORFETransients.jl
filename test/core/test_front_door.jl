# The front door: a MORFE.jl user's own calls, NthOrderModel, spectrum and SpectralData, with the loads as the fourth argument of
# `parametrise`, and runs under loads given as a function of time or on a time grid. The model is the two masses of
# examples/two_masses (a force on mass 1, a load that softens its ground spring, the two pulses of loads.jl).
module CoreFrontDoor

using Test, LinearAlgebra, SparseArrays
using MORFE
using MORFETransients

const M = Matrix(1.0I, 2, 2)
const C = [0.06 -0.04; -0.04 0.06]
const K = [2.0 -1.0; -1.0 2.0]
const G1 = [-1.0 0.0; 0.0 0.0]
const h = 0.01
const N = 1885                                                          # three periods of the first mode, as loads.jl
pulse1(t) = t < 2.0 ? sin(π * t / 2)^2 * (1 + cos(3.1t)) : 0.0
pulse2(t) = 0.5 < t < 4.5 ? sin(π * (t - 0.5) / 4)^2 * (0.6 + cos(2.3t)) : 0.0
histories(t) = (0.2 * pulse1(t), 0.4 * pulse2(t))
loads() = [Load([1.0, 0.0]), Load([0.0, 0.0]; G1)]
matrix() = reduce(vcat, [collect(histories((j - 1) * h / 2))' for j in 1:(2N + 1)])

morfe_model(; C = C, K = K) = NthOrderModel((K, C, M), (MultilinearMap((r, u, v, w) -> (r[1] -= u[1] * v[1] * w[1]; r), (3, 0); fully_asymmetric = false),))
function morfe_data(model = morfe_model(); kw...)
    SpectralData(model, spectrum(model); master = master_by_sorting(2), kw...)
end

# the old route: the operators on the left-hand side, the modes of (K, M)
function old_build(; load = loads())
    ops = SparseModelOperators(sparse(M), sparse(C), sparse(K); force2 = (u, v) -> zeros(ComplexF64, 2),
        force3 = (u, v, w) -> ComplexF64[u[1] * v[1] * w[1], 0], load, sensors = Matrix(1.0I, 2, 2))
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    return parametrise(ops, spectral_pair(ops, Φ[:, 1]), [spectral_pair(ops, Φ[:, 2])];
        master_order = 5, joint_order = 3, max_load_letters = 2)
end

# the full model of examples/two_masses/full_model.jl: the classical Runge-Kutta rule at h/16
function full(m = 16)
    s = h / m
    function rhs(t, y)
        f, k = histories(t)
        a1 = -(C[1, 1] * y[3] + C[1, 2] * y[4]) - (K[1, 1] * y[1] + K[1, 2] * y[2]) - y[1]^3 + f - k * y[1]
        a2 = -(C[2, 1] * y[3] + C[2, 2] * y[4]) - (K[2, 1] * y[1] + K[2, 2] * y[2])
        return [y[3], y[4], a1, a2]
    end
    y = zeros(4)
    out = zeros(2, N + 1)
    t = 0.0
    for k in 1:(N * m)
        a = rhs(t, y)
        b = rhs(t + s / 2, y .+ s / 2 .* a)
        c = rhs(t + s / 2, y .+ s / 2 .* b)
        e = rhs(t + s, y .+ s .* c)
        y = y .+ s / 6 .* (a .+ 2b .+ 2c .+ e)
        t += s
        k % m == 0 && (out[:, k ÷ m + 1] .= y[1:2])
    end
    return out
end
relative(y, r) = norm(y .- r) / norm(r)
# the same build with the load on the masters only (load_projected of examples/common/ModelVariants.jl)
function projected(c)
    ProductParametrisation((f === :drive ? [spzeros(ComplexF64, size(D)...) for D in c.drive] : getfield(c, f)
    for f in fieldnames(ProductParametrisation))...)
end

@testset "a MORFE.jl model with loads: the two masses" begin
    reduced = parametrise(morfe_model(), morfe_data(), 5, loads(); joint_order = 3, max_load_letters = 2)
    old = old_build()
    X = matrix()
    @test length(reduced.rates) == length(old.rates) == 18
    @test reduced.truncation.kept_slaves == [3] || reduced.truncation.kept_slaves == [4]
    run = integrate_product(reduced, histories, (0.0, N * h); dt = h)
    reference = full()
    # the walkthrough's two errors, to every digit it prints
    @test round(relative(run.obs, reference); sigdigits = 4) == 0.002098
    @test round(relative(integrate_product(projected(reduced), h, X).obs, reference); sigdigits = 4) == 0.3614
    # the old route
    @test relative(run.obs, integrate_product(old, h, X).obs) < 1.0e-10
    # the kept slave named by its position in the spectrum, by either member of the pair, or given as a pair
    for kept in ([3], [4], [3, 4])
        named = parametrise(morfe_model(), morfe_data(), 5, loads(); joint_order = 3, kept_slaves = kept)
        @test relative(integrate_product(named, h, X).obs, run.obs) < 1.0e-12
    end
    # the outer modes kept by MORFE.jl, or computed here from their eigenvalues
    kept = parametrise(morfe_model(), morfe_data(; keep_outer_modes = true), 5, loads(); joint_order = 3)
    @test relative(integrate_product(kept, h, X).obs, run.obs) < 1.0e-12
end

@testset "matrices that are not symmetric" begin
    Cn = [0.06 -0.01; -0.07 0.06]
    Kn = [2.0 -1.0; -0.8 2.0]
    model = morfe_model(; C = Cn, K = Kn)
    ops = NthOrderModelOperators(model; load = loads(), sensors = Matrix(1.0I, 2, 2))
    sp = spectrum(model)
    up = [i for i in 1:4 if imag(sp.eigenvalues[i]) > 0]
    pairs = [spectral_pair(ops, sp.eigenvalues[i], sp.eigenmodes[:, 1, i]) for i in up]
    old = parametrise(ops, pairs[1], [pairs[2]]; master_order = 5, joint_order = 3)
    for keep_outer_modes in (false, true)
        new = parametrise(model, morfe_data(model; keep_outer_modes), 5, loads(); joint_order = 3)
        @test relative(integrate_product(new, h, matrix()).obs, integrate_product(old, h, matrix()).obs) < 1.0e-10
    end
end

@testset "loads as a function of time and on a time grid" begin
    reduced = parametrise(morfe_model(), morfe_data(), 5, loads(); joint_order = 3)
    X = matrix()
    byhand = integrate_product(reduced, h, X)
    run = integrate_product(reduced, histories, (0.0, N * h); dt = h)
    @test run.obs == byhand.obs && run.Z == byhand.Z && run.blowup == -1
    @test run.t ≈ (0:N) .* h && length(run.t) == size(run.obs, 2)
    # a grid: the middles of the steps are linear
    grid = integrate_product(reduced, (0:N) .* h, X[1:2:end, :])
    Xl = copy(X)
    Xl[2:2:end, :] .= (X[1:2:(end - 2), :] .+ X[3:2:end, :]) ./ 2
    @test relative(grid.obs, integrate_product(reduced, h, Xl).obs) < 1.0e-12
    @test relative(grid.obs, byhand.obs) < 1.0e-4                       # the interpolation's own error on this pulse
    # a step that does not divide the interval becomes the next smaller one that does
    short = integrate_product(reduced, histories, (0.0, 1.0); dt = 0.3)
    @test length(short.t) == 5 && short.t[end] ≈ 1.0
    # one load: a number per time, a vector on the grid
    one = parametrise(morfe_model(), morfe_data(), 5, [Load([1.0, 0.0])]; joint_order = 3)
    a = integrate_product(one, t -> 0.2 * pulse1(t), (0.0, N * h); dt = h).obs
    @test a == integrate_product(one, h, 0.2 .* pulse1.((0:(2N)) .* h ./ 2)).obs
    @test size(integrate_product(one, (0:N) .* h, 0.2 .* pulse1.((0:N) .* h)).obs) == (2, N + 1)
end

# Every coefficient of every degree 1 … 5: the same model, the same modes, and MORFE.jl's own call with its defaults (the graph
# style). Compared by MORFE.jl's own compare_rom_coefficients.
@testset "Without loads the package gives MORFE.jl's W and R" begin
    p = 5
    model = morfe_model()
    sp = spectrum(model)
    for master in ([1, 2], [2, 1])                                      # either member of the pair may come first in MORFE.jl's data
        data = SpectralData(model, sp; master)
        Wm, Rm = parametrise(model, data, p; options = ParametrisationOptions(; show_progress = false))
        mset = Rm.poly.multiindex_set
        for loads_here in (Load[], loads())                             # without loads, and the same part of a build with loads
            reduced = parametrise(model, data, p, loads_here; joint_order = 3, fields = true)
            W, R = parametrisation(reduced, data), reduced_dynamics(reduced, data)
            exponents = permutedims(reduce(hcat, mset.exponents))
            same(a, b) = compare_rom_coefficients((exponents, permutedims(a)), (exponents, permutedims(b)); mode = :exact, rtol = 1.0e-12)
            okR, worstR, messageR = same(R.poly.coefficients, Rm.poly.coefficients)
            okW, worstW, messageW = same(W.poly.coefficients[:, 1, :], Wm.poly.coefficients[:, 1, :])
            @info "without loads, against MORFE.jl: R $worstR, W $worstW" messageR messageW
            @test okR && okW
            biggest(a, b) = maximum(abs, a .- b) / maximum(abs, b)
            @test biggest(R.poly.coefficients, Rm.poly.coefficients) < 1.0e-12
            @test biggest(W.poly.coefficients, Wm.poly.coefficients) < 1.0e-12     # both slices, displacement and velocity
            z = ComplexF64[0.1 + 0.05im, 0.1 - 0.05im]
            @test MORFE.evaluate(R.poly, z) ≈ MORFE.evaluate(Rm.poly, z) rtol = 1.0e-12
            # in the order of a run, z₁ is the coordinate with Im λ > 0
            own = reduced_dynamics(reduced)
            @test own.poly.coefficients[1, 1] ≈ reduced.lm[1] && imag(reduced.lm[1]) > 0
            zrun = imag(data.master.eigenvalues[1]) > 0 ? z : reverse(z)
            @test sort(abs.(MORFE.evaluate(own.poly, zrun))) ≈ sort(abs.(MORFE.evaluate(R.poly, z))) rtol = 1.0e-12
        end
    end
    # spectral data with other masters are refused
    reduced = parametrise(model, SpectralData(model, sp; master = [1, 2]), p, Load[])
    @test_throws ArgumentError reduced_dynamics(reduced, SpectralData(model, sp; master = [3, 4]))
end

@testset "the terms that carry the loads, and how a reduced model prints" begin
    reduced = parametrise(morfe_model(), morfe_data(), 5, loads(); joint_order = 3)
    terms = load_terms(reduced)
    @test Set(t.drives for t in terms) == Set((:master, :convolution)) && Set(t.load for t in terms) == Set((1, 2))
    @test Set(t.number for t in terms if t.drives === :convolution) == Set(eachindex(reduced.rates))
    @test Set(t.slave for t in terms if t.drives === :convolution) == Set(1)                       # one kept pair, both its members
    # the linear response from the table alone: the masters and the convolutions driven by load 1 without any other term in them
    t1 = filter(t -> t.load == 1 && t.drives === :convolution && isempty(t.with) && iszero(t.masters), terms)
    @test length(t1) == 2 && sort(imag.([t.rate for t in t1])) ≈ [-sqrt(3 - 0.05^2), sqrt(3 - 0.05^2)]
    @test all(t -> t.rate == (t.drives === :master ? reduced.lm : reduced.rates)[t.number], terms)
    text = sprint(show, MIME"text/plain"(), reduced)
    for part in ("1 master pair", "1 kept slave pair", "2 loads", "p = 5", "q = 3", "18 convolutions",
        "reduced_dynamics", "parametrisation", "load_terms")
        @test occursin(part, text)
    end
    @test_throws "fields = true" parametrisation(reduced)
end

@testset "what the front door refuses, and what it warns about" begin
    model, data = morfe_model(), morfe_data()
    @test_throws "load 1 has 3 entries, the model has 2 unknowns" parametrise(model, data, 5, [Load([1.0, 0.0, 0.0])])
    n = 101                                                             # a chain, above the size where every unknown is read
    Kc = spdiagm(0 => fill(2.0, n), 1 => fill(-1.0, n - 1), -1 => fill(-1.0, n - 1))
    chain = NthOrderModel((Matrix(Kc), 0.01 .* Matrix(Kc), Matrix(1.0I, n, n)),
        (MultilinearMap((r, u, v, w) -> (r[1] -= u[1] * v[1] * w[1]; r), (3, 0); fully_asymmetric = false),))
    cdata = SpectralData(chain, spectrum(chain); master = master_by_sorting(2))
    @test_throws "sensors = S" parametrise(chain, cdata, 3, [Load([1.0; zeros(n - 1)])])
    reduced = parametrise(model, data, 5, loads(); joint_order = 3)
    @test_throws "returns 1 values" integrate_product(reduced, t -> 0.1, (0.0, 1.0); dt = 0.1)
    @test_throws "equal steps" integrate_product(reduced, [0.0, 0.1, 0.3], zeros(3, 2))
    @test_throws "is a master" parametrise(model, data, 5, loads(); joint_order = 3, kept_slaves = [1])
    @test_throws "no position 9" parametrise(model, data, 5, loads(); joint_order = 3, kept_slaves = [9])
    # modes of another model
    other = morfe_model(; K = [3.0 -1.0; -1.0 2.0])
    @test_throws "not a mode of this model" parametrise(other, data, 5, loads(); joint_order = 3)
    # every mode a master: nothing to keep, no warning about missing modes
    all4 = SpectralData(model, spectrum(model); master = master_by_sorting(4))
    @test isempty(parametrise(model, all4, 3, loads(); joint_order = 3).rates)
end

end # module
