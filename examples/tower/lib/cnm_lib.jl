# cnm_lib.jl (tower): one step of the implicit midpoint rule (Section 2.2) of a tower-family cantilever, solved by modified
# Newton on the assembled Total-Lagrangian SVK tangent (the hessian of the strain energy), with the residual on the package's
# force (MORFE's evaluate_nonlinear_terms! on the NthOrderModel, the internal force of Section 2.2) and a rule for rebuilding the
# tangent. The same step as the blade's (examples/blade/model.jl), with the blade's setup replaced by the tower's (tw_model.jl).
using Printf, LinearAlgebra, SparseArrays, TOML, Dates, Serialization, Random
using Arpack: eigs
using Ferrite
using Ferrite: Tensors
using FerriteGmsh: togrid
using MORFE
using MORFE.FullOrderModel: NthOrderModel, evaluate_nonlinear_terms!
using MORFEFerrite
using MORFEFerrite.StructuralSVK: SVKMaterial, svk_assemble_KM!, svk_nonlinearity
include(joinpath(@__DIR__, "tw_model.jl"))
include(joinpath(@__DIR__, "backbone.jl"))                 # csv_write
const CHERE = normpath(joinpath(@__DIR__, ".."))
const TBASE = normpath(joinpath(CHERE, "..", "..", "tower_base_2026-10-26"))
const CMAT = SVKMaterial(E = 160.0e3, ν = 0.22, ρ = 2.32e-3)
say_t(args...) = (println(Dates.format(now(), "HH:MM:SS"), " ", args...); flush(stdout))

"""the cantilever `name` (tower family), master = bending-x mode `n`; damping C = αM with ζ = `zeta` at the master"""
function cnm_setup(name::AbstractString, n::Int; neig = 24, zeta = 5e-4)
    t = @elapsed begin
        mesh = joinpath(TBASE, "meshes", name * ".msh")
        bands = TOML.parsefile(mesh * ".bands.toml")
        m = tower_model(mesh; material = CMAT, bands)
        K = (m.K + m.K') / 2
        M = (m.M + m.M') / 2
        N = m.n_free
        vals, vecs = eigs(
            K, M; nev = neig, sigma = 0.0, which = :LM, tol = 1e-12, maxiter = 5000)
        p = sortperm(real.(vals))
        ωs = sqrt.(real.(vals[p]))
        Φ = real.(vecs[:, p])
        for j in 1:neig
            Φ[:, j] ./= sqrt(dot(Φ[:, j], M * Φ[:, j]))
            Φ[argmax(abs.(Φ[:, j])), j] < 0 && (Φ[:, j] .*= -1)
        end
        kinds = [mode_kind(Φ[:, j], m, M)[1] for j in 1:neig]
        jm = findall(==("bending x"), kinds)[n]
        fr = m.free
        Xf = m.Xd[:, fr]
        cf = m.comp[fr]
        zmax = maximum(Xf[3, :])
        cand = findall(i -> cf[i] == 1 && Xf[3, i] > zmax - 1e-6, eachindex(cf))
        tip = cand[argmin([hypot(Xf[1, i], Xf[2, i]) for i in cand])]
        φ = Φ[:, jm]
        φ[tip] < 0 && (φ .*= -1; Φ[:, jm] .*= -1)
        ω = sqrt(dot(φ, K * φ))
        α = 2zeta * ω
        C = α .* M
        quad = m.factory(2, 16)
        cub = m.factory(3, 16)
        model = NthOrderModel((K, C, M), (quad, cub))
        Ktfull = allocate_matrix(m.dh)
    end
    return (; name, n, m, dh = m.dh, cv = m.cv, free = m.free, mat = CMAT,
        K, M, C, N, Φ, ωs, kinds, jm, φ, ω, T1 = 2π / ω, tip,
        φtip = φ[tip], α, zeta, quad, cub, model, Ktfull, H = bands["H"], bands, tsetup = t,
        ufull = zeros(ndofs(m.dh)), ffull = zeros(ndofs(m.dh)), ZN = zeros(N))
end

"the package's right-hand-side force F(x) (quadratic + cubic SVK), exactly as the integrator evaluates it"
function Fnl!(r, S, x, v)
    fill!(r, 0.0)
    for degree in 1:3
        evaluate_nonlinear_terms!(r, S.model, degree, (x, v), nothing)
    end
    return r
end
Fnl(S, x) = Fnl!(zeros(S.N), S, x, S.ZN)
function Fpart(S, term, x)
    r = zeros(S.N)
    MORFE.MultilinearMaps.evaluate_term!(r, term, (x, S.ZN), nothing)
    r
end
function energy(S, x, v)
    (0.5 * dot(v, S.M * v) + 0.5 * dot(x, S.K * x),
        -dot(x, Fpart(S, S.quad, x)) / 3 - dot(x, Fpart(S, S.cub, x)) / 4)
end

svk_psi(F, λ, μ) = (E = symmetric(0.5 * (tdot(F) - one(F))); λ / 2 * tr(E)^2 + μ * (E ⊡ E))
"""tangent K_T(x) (free DOFs, sparse, symmetric) and TL internal force fint(x); `want_K = false` gives the force only"""
function tl_tangent(S, x; want_K = true)
    dh, cv = S.dh, S.cv
    λ, μ = S.mat.λ, S.mat.μ
    fill!(S.ufull, 0.0)
    S.ufull[S.free] .= x
    n = ndofs_per_cell(dh)
    ke = zeros(n, n)
    fe = zeros(n)
    fill!(S.ffull, 0.0)
    asm = want_K ? start_assemble(S.Ktfull, S.ffull) : nothing
    for cell in CellIterator(dh)
        reinit!(cv, cell)
        cd = celldofs(cell)
        ue = S.ufull[cd]
        fill!(ke, 0.0)
        fill!(fe, 0.0)
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            F = one(Tensor{2, 3}) + function_gradient(cv, q, ue)
            A, P = Tensors.hessian(G -> svk_psi(G, λ, μ), F, :all)
            for i in 1:n
                gi = shape_gradient(cv, q, i)
                fe[i] += (gi ⊡ P) * dΩ
                if want_K
                    giA = gi ⊡ A
                    for j in i:n
                        ke[i, j] += (giA ⊡ shape_gradient(cv, q, j)) * dΩ
                    end
                end
            end
        end
        if want_K
            for j in 1:n, i in (j + 1):n

                ke[i, j] = ke[j, i]
            end
            assemble!(asm, cd, ke, fe)
        else
            @inbounds for (a, d) in enumerate(cd)
                S.ffull[d] += fe[a]
            end
        end
    end
    fint = S.ffull[S.free]
    return want_K ? (S.Ktfull[S.free, S.free], fint) : (nothing, fint)
end

mutable struct NM
    h::Float64
    A::SparseMatrixCSC{Float64, Int}
    fac::Any
    rebuild_next::Bool
    nbuild::Int
    tbuild::Float64
    tforce::Float64
    nforce::Int
    tol::Float64
    maxit::Int
    linesearch::Bool
    dv1::Vector{Float64}
    dv2::Vector{Float64}
    nprev::Int
    refactor::Bool          # reuse the symbolic Cholesky analysis when the tangent is rebuilt (CHOLMOD only)
end
function NM(S, h; tol = 1e-10, maxit = 40, linesearch = false, refactor = true)
    A = S.M .+ (h / 2) .* S.C .+ (h^2 / 4) .* S.K
    NM(h, A, nothing, true, 0, 0.0, 0.0, 0, tol, maxit,
        linesearch, zeros(S.N), zeros(S.N), 0, refactor)
end
function nm_build!(W::NM, S, xm)
    t = @elapsed begin
        KT, _ = tl_tangent(S, xm)
        J = S.M .+ (W.h / 2) .* S.C .+ (W.h^2 / 4) .* KT
        refac = W.refactor && W.fac isa SparseArrays.CHOLMOD.Factor
        # a tangent that is not positive definite (large motion, poor iterate) falls back to LU in both branches; a
        # singular one becomes a StepFailure (the record script's retry with the line search applies), never an uncaught error
        W.fac = try
            refac ? cholesky!(W.fac, Symmetric(J)) : cholesky(Symmetric(J))
        catch
            try
                cholesky(Symmetric(J))
            catch
                try
                    lu(J)
                catch err
                    throw(StepFailure("tangent factorisation failed: " *
                                      sprint(showerror, err)[1:min(end, 200)]))
                end
            end
        end
    end
    W.nbuild += 1
    W.tbuild += t
    W.rebuild_next = false
    return t
end
struct StepFailure <: Exception
    msg::String
end
function Base.showerror(io::IO, e::StepFailure)
    print(io, "Newton midpoint did not converge: ", e.msg)
end

"""one implicit-midpoint step in place (x, v); returns (iterations, rebuilds in this step, final deviation).
`fm` = external force at the step's midpoint time (right-hand side, free DOFs) or nothing (an impact)"""
function nm_step!(x, v, W::NM, S; fm = nothing)
    h = W.h
    lin = -h .* (S.K * x) .- h .* (S.C * v) .- (h^2 / 2) .* (S.K * v)
    fm === nothing || (lin = lin .+ h .* fm)
    Δv = W.nprev >= 2 ? 2 .* W.dv1 .- W.dv2 : (W.nprev == 1 ? copy(W.dv1) : zeros(S.N))
    vm = similar(x)
    xm = similar(x)
    f = zeros(S.N)
    @. vm = v + Δv / 2
    @. xm = x + (h / 2) * vm
    reb = 0
    if W.fac === nothing || W.rebuild_next
        nm_build!(W, S, xm)
        reb += 1
    end
    prevdev = Inf
    dev = Inf
    it = 0
    resid(Δ) = (vv = v .+ Δ ./ 2; xx = x .+ (h / 2) .* vv;
        tf = @elapsed(Fnl!(f, S, xx, vv)); W.tforce += tf; W.nforce += 1;
        W.A * Δ .- lin .- h .* f)
    r = resid(Δv)
    while true
        it += 1
        δ = -(W.fac \ r)
        step = 1.0
        if W.linesearch
            r0 = norm(r)
            rn = resid(Δv .+ δ)
            while norm(rn) > r0 && step > 1 / 64
                step /= 2
                rn = resid(Δv .+ step .* δ)
            end
            Δv .+= step .* δ
            r = rn
        else
            Δv .+= δ
        end
        dev = step * max(maximum(abs, δ) / 2, (h / 4) * maximum(abs, δ))
        @. vm = v + Δv / 2
        @. xm = x + (h / 2) * vm
        scale = max(maximum(abs, vm), maximum(abs, xm), 1.0)
        dev <= W.tol * scale && break
        (all(isfinite, Δv) && dev < 1e6 * scale) ||
            throw(StepFailure(@sprintf("iterate not finite or runaway (deviation %.3e)",
                dev)))
        it >= W.maxit &&
            throw(StepFailure(@sprintf("%d iterations, deviation %.3e (tolerance %.1e)",
                it, dev, W.tol * scale)))
        ratio = dev / prevdev
        if ratio > 0.25
            reb >= 6 &&
                throw(StepFailure(@sprintf("%d rebuilds in one step, deviation %.3e", reb,
                    dev)))
            nm_build!(W, S, xm)
            reb += 1
        end
        prevdev = dev
        W.linesearch || (r = resid(Δv))
    end
    it > 4 && (W.rebuild_next = true)
    copyto!(W.dv2, W.dv1)
    copyto!(W.dv1, Δv)
    W.nprev += 1
    @. x = x + h * (v + Δv / 2)
    @. v = v + Δv
    return it, reb, dev
end

"initial state: x = 0, v = v0 φ, v0 = A H ω/|φ_tip| (A = linear tip amplitude over H)"
v0_of(S, ATIP) = ATIP * S.H * S.ω / abs(S.φtip)
"the scheme's exact linear damped frequency of the master (midpoint on ẍ + αẋ + ω²x = 0)"
function ωnum_damped(S, h)
    (λ = complex(-S.α / 2, sqrt(S.ω^2 - S.α^2 / 4));
        angle((1 + h * λ / 2) / (1 - h * λ / 2)) / h)
end

"""tangent check (as nm_gates.jl, at the static-condensation slice where the tip is at `A` of H): returns NamedTuple, pass"""
function tangent_check(S, A; log = say_t)
    f2φ = -Fpart(S, S.quad, S.φ)
    Mφ = S.M * S.φ
    vs = lu(S.K) \ (-(f2φ .- Mφ .* dot(S.φ, f2φ)))
    a = A * S.H / abs(S.φtip)
    u = a .* S.φ .+ a^2 .* vs
    KT, fTL = tl_tangent(S, u)
    fpk = S.K * u .- Fnl(S, u)
    r1 = norm(fTL .- fpk) / norm(fpk)
    KT0, _ = tl_tangent(S, zeros(S.N))
    r2 = norm(KT0 .- S.K) / norm(S.K)
    fint_pk(y) = S.K * y .- Fnl(S, y)
    worst = 0.0
    rows = Any[("rel_fint_TL_vs_package", r1, "pass <= 1e-10"), (
        "rel_KT0_vs_K", r2, "pass <= 1e-12")]
    for seed in 1:3
        Random.seed!(seed)
        w = randn(S.N)
        w .*= norm(u) / norm(w)
        ε = 1e-4
        d = (fint_pk(u .+ ε .* w) .- fint_pk(u .- ε .* w)) ./ (2ε)
        rel = norm(KT * w .- d) / norm(d)
        worst = max(worst, rel)
        push!(rows, ("rel_tangent_vs_fd_seed$(seed)", rel, "pass <= 1e-5"))
    end
    let w = S.φ .* norm(u) / norm(S.φ), ε = 1e-4
        d = (fint_pk(u .+ ε .* w) .- fint_pk(u .- ε .* w)) ./ (2ε)
        push!(rows, ("rel_tangent_vs_fd_master_direction",
            norm(KT * w .- d) / norm(d), "beside the gate"))
    end
    pass = r1 <= 1e-10 && r2 <= 1e-12 && worst <= 1e-5
    for r in rows
        log(@sprintf("  tangent check %-36s %.3e  (%s)", r[1], r[2], r[3]))
    end
    log("  tangent check ", pass ? "PASS" : "FAIL")
    push!(rows, ("PASS", pass, ""))
    return rows, pass
end
