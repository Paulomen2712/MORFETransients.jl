# export_online_model.jl: the reduced model of the two masses, as the arrays its online step needs, written to JSON for
# `online_model.js`, and the reference runs that the JavaScript is checked against.
#
#   julia --project=examples website/tools/export_online_model.jl [OUTDIR]
#
# The environment variable MORFETRANSIENTS names the package's folder if this site is not inside it. Nothing is computed by hand:
# the model, the loads and the build are those of examples/two_masses/.
const REPO = get(ENV, "MORFETRANSIENTS", normpath(joinpath(@__DIR__, "..", "..")))
const OUT = isempty(ARGS) ? joinpath(@__DIR__, "specs", "two_masses") : abspath(ARGS[1])
mkpath(OUT)
using MORFETransients, SparseArrays, LinearAlgebra, Printf
include(joinpath(REPO, "examples", "two_masses", "model.jl"))      # M, C, K, κ, letters, ops, master, slave
include(joinpath(REPO, "examples", "two_masses", "loads.jl"))      # the two pulses, T, h, N
include(joinpath(REPO, "examples", "two_masses", "full_model.jl")) # fom
include(joinpath(REPO, "examples", "common", "ModelVariants.jl"))  # load_projected

# ---- JSON by hand: full precision, complex numbers as re, im one after the other, indices from 0
num(x::Real) = isfinite(x) ? repr(Float64(x)) : "null"
js(x::Integer) = string(x)
js(x::Bool) = string(x)
js(x::AbstractString) = "\"" * x * "\""
js(x::AbstractFloat) = num(x)
js(x::AbstractVector{<:Complex}) = "[" * join((num(real(z)) * "," * num(imag(z)) for z in x), ",") * "]"
js(x::AbstractVector) = "[" * join(map(js, x), ",") * "]"
js(x::AbstractMatrix{<:Complex}) = js(vec(Matrix(x)))              # column after column
js(x::NamedTuple) = "{" * join((js(string(k)) * ":" * js(v) for (k, v) in pairs(x)), ",\n") * "}"
js(A::SparseMatrixCSC) = js((; n = size(A, 2), ptr = A.colptr .- 1, row = rowvals(A) .- 1, val = collect(ComplexF64, nonzeros(A))))
writejs(name, x) = (f = joinpath(OUT, name); write(f, js(x)); println("written ", f, "  ", filesize(f) ÷ 1024, " KB"))

model(c) = (; d = length(c.lm), L = length(c.drive), p = c.p, na = length(c.rates), nm = length(c.mono_parent),
    nz = size(c.exponents, 1), lm = c.lm, gM = ComplexF64.(c.gM), rates = c.rates, levels = [l .- 1 for l in c.levels],
    drive = c.drive, mono_parent = c.mono_parent .- 1, mono_atom = c.mono_atom .- 1,
    mono_levels = [l .- 1 for l in c.mono_levels], zmono_parent = c.zmono_parent .- 1, zmono_var = c.zmono_var .- 1,
    rows = c.rows, obs = c.obs, grows = c.grows)

reduced = parametrise(ops, master, [slave]; master_order = 5, joint_order = 3, max_load_letters = 2)   # the walkthrough's build
isempty(reduced.feed0) || error("acceleration sensors are not exported")
projected = load_projected(reduced)
writejs("online_model.json", (; h, T1 = 2π / abs(imag(master.λ)), M = collect(vec(M)), C = collect(vec(C)), K = collect(vec(K)), kappa = κ, kg,
    reduced = model(reduced), projected = model(projected)))

# ---- the runs of the check. Loads as functions of time, so that both languages sample the same numbers
readme(t) = t < 2 ? 0.2 * sin(π * t / 2)^2 : 0.0                   # the README's pulse
none(t) = 0.0
spring(t) = 0.5 < t < 4.5 ? 0.4 * sin(π * (t - 0.5) / 4)^2 : 0.0   # the second load: a pulse on the ground spring
sample(f1, f2, n) = hcat([f1(k * h / 2) for k in 0:2n], [f2(k * h / 2) for k in 0:2n])

# the full model by RK4 at h/m, a hit on mass 1 as a jump of its velocity
function full(f1, f2, n, m; hit = nothing)
    hh = h / m
    rhs(t, y) = (x = y[1:2]; v = y[3:4];
        vcat(v, -(C * v) .- K * x .- [κ * x[1]^3, 0.0] .+ [f1(t) - kg * x[1] * f2(t), 0.0]))
    y = zeros(4); out = zeros(2, n + 1)
    hit !== nothing && hit[1] == 0 && (y[3] += hit[2])
    for k in 0:(n * m - 1)
        t = k * hh
        a = rhs(t, y); b = rhs(t + hh / 2, y .+ hh / 2 .* a); c = rhs(t + hh / 2, y .+ hh / 2 .* b); e = rhs(t + hh, y .+ hh .* c)
        y = y .+ hh / 6 .* (a .+ 2b .+ 2c .+ e)
        if (k + 1) % m == 0
            s = (k + 1) ÷ m
            hit !== nothing && hit[1] == s && (y[3] += hit[2])
            out[:, s + 1] .= y[1:2]
        end
    end
    return out
end
# the package's own full-order integrator (implicit midpoint) on the same equations, at the steps h/k and h/2k, extrapolated
using MORFE
using MORFE.FullOrderModel: NthOrderModel
const MLM = MORFE.MultilinearMaps
function package_reference(f1, f2, n, k; hit = nothing)
    cubic = MLM.MultilinearMap((r, a, b, c) -> (r[1] -= κ * a[1] * b[1] * c[1]), (3, 0); fully_asymmetric = false)
    base = NthOrderModel((ComplexF64.(K), ComplexF64.(C), ComplexF64.(M)), (cubic,), LOAD_SCALE_SYSTEM)
    push1 = LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64[1, 0]; order = 2),))
    push2 = LoadContribution(base; linear_terms = (ComplexF64.(Matrix(G1)), zeros(ComplexF64, 2, 2)))
    model = StochasticFullOrderModel(base, (push1, push2))
    function run(m)
        hh = h / m
        simpson(f, t) = hh / 6 * (f(t) + 4f(t + hh / 2) + f(t + hh))
        part(s0, s1, y) = integrate_full_order(model, y, vcat(fill(hh, 1, (s1 - s0) * m),
                [simpson(f1, j * hh) for j in (s0 * m):(s1 * m - 1)]', [simpson(f2, j * hh) for j in (s0 * m):(s1 * m - 1)]');
            external_state = ComplexF64[1], fixed_point_tol = 1e-13, max_iterations = 50)
        y = zeros(ComplexF64, 2, 2)
        hit === nothing && return real.(part(0, n, y)[:, 1, 1:m:end])
        hit[1] == 0 && (y[1, 2] += hit[2]; return real.(part(0, n, y)[:, 1, 1:m:end]))
        a = part(0, hit[1], y); y = a[:, :, end]; y[1, 2] += hit[2]
        hcat(real.(a[:, 1, 1:m:end]), real.(part(hit[1], n, y)[:, 1, (1 + m):m:end]))
    end
    return (4 .* run(2k) .- run(k)) ./ 3
end
rel(a, b) = norm(a .- b) / norm(b)

n = 2000
cases = [("readme pulse", readme, none, nothing), ("pulse, second load and an impact", readme, spring, (600, 0.15)),
    ("impact at the start", none, none, (0, 0.3))]
runs = map(cases) do (name, f1, f2, hit)
    X = sample(f1, f2, n)
    run(c) = hit === nothing ? integrate_product(c, h, X) : integrate_product(c, h, X, ImpactTrain([hit[1]], [1], [hit[2]]))
    r = run(reduced); p = run(projected); F = package_reference(f1, f2, n, 8; hit)
    @printf("%-34s reduced model %.4e, load projected %.4e; Runge-Kutta against the package's integrator %.1e\n",
        name, rel(r.obs, F), rel(p.obs, F), rel(full(f1, f2, n, 16; hit), F))
    (; name, n, hit = hit === nothing ? Float64[] : Float64[hit...], X = vec(X), reduced = vec(r.obs), projected = vec(p.obs), full = vec(F))
end
# the walkthrough's own run, whose two errors the page prints
let X = rates(1.0), F = fom(1.0, 16)
    @printf("the walkthrough's pulses              reduced model %.4e, load projected %.4e\n",
        rel(integrate_product(reduced, h, X).obs, F), rel(integrate_product(projected, h, X).obs, F))
end
writejs("online_check.json", (; h, runs))
