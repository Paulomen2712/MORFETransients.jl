# The blade (8 910 free DOFs, quadratic prisms, SVK, C = αM with α = 0.0725864) as product-chart operators, from the frozen
# blade the full-model records use (blade_common.jl: `blade_frozen`), with
# the SVK forces through the gradient operator on its own DOF handler and 11-point prism rule. No new mesh record. Checks in
# the log: K, M against the exported matrices the Python builder read; the pressure pattern against the one it read
# (g_julia.f64); the tip row; the gradient forces against the package's prism terms; ω against the Python modes table.
using LinearAlgebra, SparseArrays, Printf, Random
using Ferrite, MORFE, MORFEFerrite, Arpack
using MORFETransients
isdefined(Main, :PCDev) ||
    (get(ENV, "PCDEV", "0") == "1" && include(joinpath(@__DIR__, "pcdev.jl")))
const SPM = isdefined(Main, :PCDev) ? PCDev.StochasticParametrisationMethod :
            MORFETransients.StochasticParametrisationMethod
include(joinpath(@__DIR__, "..", "..", "common", "MeshOperators.jl"))
using .MeshOperators
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "..", "common", "ThesisData.jl"))
const L4S = joinpath(
    get(ENV, "MORFE_DATA", thesis_data("blade", "fixtures", "investigations")),
    "integrated_stochastic_dpim_2026-11-07", "l4", "scripts")   # read for ../data/export only
include(joinpath(@__DIR__, "blade_common.jl"))                 # blade_frozen, real_modes, say; the blade's setup files
const PORT = joinpath(
    get(ENV, "MORFE_DATA", thesis_data("blade", "fixtures", "investigations")),
    "mesh_chart_port_2026-11-13")
const BROM = joinpath(
    get(ENV, "MORFE_DATA", thesis_data("blade", "fixtures", "investigations")),
    "afternoon_2026-11-13", "blade_rom")
const BLADE_ALPHA = 0.0725864                              # ζ₁ = 0.05 %: the full-model records and the Python builder
const BLADE_T1 = 0.08656143989425645                       # the Python plans' T1 (data/loaded/plan_bin/word_l2/meta.csv)
const BLADE_P0 = 7447.8                                    # Pa: the linear tip peak 4 % of the span (data/loaded/prep.csv)
const BLADE_KERNEL = [2, 3, 5, 6, 7, 8, 23, 26]            # the Python builder's kernel pairs (1-based modes)
sayt(a...) = say(Libc.strftime("%H:%M:%S", time()), " ", a...)

function read_export_csc(name, n)
    EX = normpath(joinpath(L4S, "..", "data", "export"))               # normpath: the folder `scripts` itself is not stored
    rd(f, T) = reinterpret(T, read(joinpath(EX, "$(name)_$f")))
    return SparseMatrixCSC(n, n, Vector{Int}(rd("colptr.i64", Int64)) .+ 1,
        Vector{Int}(rd("rowval.i64", Int64)) .+ 1,
        Vector{Float64}(rd("nzval.f64", Float64)))
end

function blade_chart_case(; nev = 26)
    t = @elapsed B = blade_frozen(; neig = 1)
    case = B.case
    n = B.N
    sayt(@sprintf("frozen blade: %d free DOFs, setup %.1f s; config Rayleigh α/10 = %.7g (used %.7g)",
        n, t,
        B.cfg.rayleigh_α / 10, BLADE_ALPHA))
    Ke = read_export_csc("K", n)
    Me = read_export_csc("M", n)
    gK = maximum(abs, B.K .- Ke) / maximum(abs, Ke)
    gM = maximum(abs, B.M .- Me) / maximum(abs, Me)
    g = Vector{Float64}(reinterpret(Float64, read(joinpath(BROM, "data", "loaded", "g_julia.f64"))))
    gg = norm(B.g .- g) / norm(g)
    tip = B.sensors[4].row
    sayt(@sprintf("gate: K vs the exported K %.2e, M %.2e; pressure pattern vs g_julia.f64 %.2e; tip row %d (export: 8877 + 1)",
        gK, gM, gg, tip))
    Fg = GradientForces(
        case.dh, case.cv, case.free_to_local, n, case.material.λ, case.material.μ)
    f2(u, v) = MeshOperators.gradient_force2(Fg, u, v)
    f3(u, v, w) = MeshOperators.gradient_force3(Fg, u, v, w)
    quad, cub = blade_nonlinear_terms(case, 3)
    rng = MersenneTwister(20261114)
    U = [randn(rng, ComplexF64, n) .* 1e-3 for _ in 1:3]
    d2 = maximum(abs, f2(U[1], U[2]) .+ fem_force(quad, U[1], U[2])) /
         maximum(abs, fem_force(quad, U[1], U[2]))
    d3 = maximum(abs, f3(U...) .+ fem_force(cub, U...)) / maximum(abs, fem_force(cub, U...))
    sayt(@sprintf("gate: gradient forces vs the package's prism terms (left-hand sign) f2 %.2e, f3 %.2e",
        d2, d3))
    C = BLADE_ALPHA .* B.M
    sensor = zeros(n)
    sensor[tip] = 1.0
    ts = isdefined(SPM, :threadsafe_operators) ? (; threadsafe = true) : (;)   # gradient forces; the frozen copy predates the flag
    ops = SparseModelOperators(
        B.M, C, B.K; force2 = f2, force3 = f3, load = g, sensors = sensor, ts...)
    t = @elapsed λ, V = eigs(
        B.K, B.M; nev, sigma = 0.0, which = :LM, v0 = collect(range(1.0, 2.0; length = n)))
    o = sortperm(real.(λ))
    ω = sqrt.(real.(λ[o]))
    Φ = real.(V[:, o])
    for j in 1:nev
        Φ[:, j] ./= sqrt(dot(Φ[:, j], B.M * Φ[:, j]))
    end
    mt = [parse(Float64, split(l, ",")[2])
          for l in readlines(joinpath(BROM, "data", "loaded", "modes.csv"))[2:end]]
    sayt(@sprintf("eigen-solve %d modes in %.1f s; ω₁ = %.10g (Python 72.5864232); ω/ω₁ vs the Python modes table: max rel. %.1e",
        nev, t,
        ω[1], maximum(abs.(ω[1:nev] ./ ω[1] .- mt[1:nev]) ./ mt[1:nev])))
    return (; B, ops, ω, Φ, tip, g, gK, gM, n)
end

function blade_modes(C)
    (spectral_pair(C.ops, C.Φ[:, 1]),
        [spectral_pair(C.ops, C.Φ[:, j]) for j in BLADE_KERNEL])
end

# the one-period 1 − cos pulse at `scale` × P0, 16 periods at T1/400, three samples per step
function blade_pulse(scale; periods = 16, div = 400)
    h = BLADE_T1 / div
    N = periods * div
    X = [(t = (j - 1) * h / 2;
             0.0 <= t <= BLADE_T1 ? BLADE_P0 * scale * 0.5 * (1 - cos(2pi * t / BLADE_T1)) :
             0.0) for j in 1:(2N + 1)]
    return h, X
end

# the stored Python-built tip history (data/roms/pulse_npt400[_s0p5]/<key>.csv, column 4)
function blade_stored(scale; key = "word_l2")
    [parse(Float64, split(l, ",")[4])
     for l in readlines(joinpath(BROM,
        "data",
        "roms",
        scale == 1 ? "pulse_npt400" : "pulse_npt400_s" * replace(string(scale), "." => "p"),
        key * ".csv"))[2:end]]
end
