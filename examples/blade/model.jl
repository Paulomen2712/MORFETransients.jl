# model.jl (blade): the turbine blade of Section 6.4 (Turbine blade under pressure loads) as a full mesh model, and one step of its
# implicit midpoint rule (Section 2.2) solved by modified Newton on the assembled Total-Lagrangian SVK tangent (the hessian of the
# strain energy). The step's residual uses the package's force (MORFE's evaluate_nonlinear_terms! on the NthOrderModel, the internal
# force of Section 2.2), so a converged step is the midpoint step of the model; only the iteration that finds it is this file's. The
# blade's mesh, material and load pattern come from blade_common.jl (lib/).
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
using MORFETransients
using MORFE
using MORFE.FullOrderModel: NthOrderModel, evaluate_nonlinear_terms!
using Ferrite: Tensors
using Serialization, Random, SparseArrays, LinearAlgebra, Printf
const L4S = joinpath(@__DIR__, "lib")
isdefined(Main, :FigureMetrics) || @eval Main module FigureMetrics end   # blade_common.jl loads a logging file that reads a module the package does not contain, unless this (unused) module exists
include(joinpath(L4S, "blade_common.jl"))
include(joinpath(L4S, "backbone.jl"))          # csv_write
include(joinpath(L4S, "free_analysis.jl"))     # crossings, frequency fit

# ── the blade: frozen mesh, K and M, the first modes, mass damping C = αM, the quadratic and cubic terms ──
function nm_setup(; neig = 4)
    B = blade_frozen(; neig)
    case, K, M, N = B.case, B.K, B.M, B.N
    Φ, _ = real_modes(B, neig)
    φ = Φ[:, 1]
    ω = sqrt(dot(φ, K * φ))
    tip = B.sensors[4].row
    α = B.cfg.rayleigh_α / 10              # the config holds ten times the thesis's α (Q = 100 there): 0.0725864 s⁻¹, ζ₁ = 5.0e-4
    C = α .* M
    quad, cub = blade_nonlinear_terms(case, 16)
    model = NthOrderModel((K, C, M), (quad, cub))
    Ktfull = allocate_matrix(case.dh)
    return (; B, case, K, M, C, N, Φ, φ, ω, T1 = 2π / ω, tip,
        φtip = φ[tip], α, quad, cub, model, Ktfull,
        ufull = zeros(ndofs(case.dh)), ffull = zeros(ndofs(case.dh)), ZN = zeros(N), work = zeros(N))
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
"energy (½v'Mv + ½x'Kx, V(x) = −x'Q(x)/3 − x'C(x)/4)"
function energy(S, x, v)
    (0.5 * dot(v, S.M * v) + 0.5 * dot(x, S.K * x),
        -dot(x, Fpart(S, S.quad, x)) / 3 - dot(x, Fpart(S, S.cub, x)) / 4)
end

# ── Total-Lagrangian SVK internal force and tangent, ψ(E) = λ/2 (tr E)² + μ E:E ──
svk_psi(F, λ, μ) = (E = symmetric(0.5 * (tdot(F) - one(F))); λ / 2 * tr(E)^2 + μ * (E ⊡ E))
"""tangent K_T(x) (free DOFs, sparse, symmetric) and TL internal force fint(x); `want_K = false` gives the force only"""
function tl_tangent(S, x; want_K = true)
    case = S.case
    dh, cv = case.dh, case.cv
    λ, μ = case.material.λ, case.material.μ
    fill!(S.ufull, 0.0)
    S.ufull[case.free] .= x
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
    fint = S.ffull[case.free]
    return want_K ? (S.Ktfull[case.free, case.free], fint) : (nothing, fint)
end

# ── Newton midpoint ──
mutable struct NM
    h::Float64
    A::SparseMatrixCSC{Float64, Int}          # M + h/2 C + h²/4 K
    fac::Any                                  # factorisation of M + h/2 C + h²/4 K_T(x_build)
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
    nprev::Int   # previous Δv for the first guess
    refactor::Bool                            # reuse the symbolic Cholesky analysis when the tangent is rebuilt
end
function NM(S, h; tol = 1e-10, maxit = 40, linesearch = false, refactor = true)
    A = S.M .+ (h / 2) .* S.C .+ (h^2 / 4) .* S.K
    NM(h, A, nothing, true, 0, 0.0, 0.0, 0, tol, maxit,
        linesearch, zeros(S.N), zeros(S.N), 0, refactor)
end
function nm_build!(W::NM, S, xm)
    t = @elapsed begin
        KT, _ = tl_tangent(S, xm)
        J = S.M .+ (W.h / 2) .* S.C .+ (W.h^2 / 4) .* KT     # Symmetric() reads the upper triangle (K_T is assembled symmetric)
        # numeric refactorisation on the stored symbolic analysis (same sparsity pattern at every rebuild); any
        # failure falls back to a fresh factorisation. Speed only: the factor is the same matrix's Cholesky factor.
        refac = W.refactor && W.fac isa SparseArrays.CHOLMOD.Factor
        W.fac = if refac
            try
                cholesky!(W.fac, Symmetric(J))
            catch
                cholesky(Symmetric(J))
            end
        else
            try
                cholesky(Symmetric(J))
            catch
                lu(J)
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

"""one implicit-midpoint step in place (x, v); returns (iterations, rebuilds in this step, final deviation)"""
function nm_step!(x, v, W::NM, S; fext = nothing)
    h = W.h
    lin = -h .* (S.K * x) .- h .* (S.C * v) .- (h^2 / 2) .* (S.K * v)
    fext === nothing || (lin .+= h .* fext)          # the external force at the step's midpoint time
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
            # slow (or diverging): rebuild the tangent at the current midpoint (full Newton from here)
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

"initial state of a free vibration: x = 0, v = v0 φ, v0 = A L ω/|φ_tip|"
v0_of(S, ATIP) = ATIP * S.B.L * S.ω / abs(S.φtip)
say_t(args...) = say(Libc.strftime("%H:%M:%S", floor(Int, time())), " ", args...)
