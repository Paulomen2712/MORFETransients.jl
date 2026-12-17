# Galerkin.jl: the Galerkin baselines of the examples on a mesh (shared by the tower and the axial beam): plain Galerkin and static condensation on the mesh's eigenmodes, for the package's SparseModelOperators (K, C, M = B[1], B[2], B[3]).
# Galerkin baselines on the mesh's eigenmodes (example code, not package code):
# k kept modes = the first k load-excited bending modes
# (master included), the SVK forces projected on them (plain Galerkin), and the same with static condensation of the
# complement: x = Φq + w(q), K w = −P f₂(Φq, Φq), P = I − MΦΦᵀ, which adds the cubic −2Φᵀf₂(φ_l, K⁻¹P f₂(φ_i, φ_j)) q_l q_i q_j
# to the reduced force and −cᵀK⁻¹P f₂(φ_i, φ_j) q_i q_j to the output. The load is projected (Φᵀb), as in the probe.
# Reduced model: q̈ + d q̇ + ω² q + Q (q⊗q) + T (q⊗q⊗q) = β Ẋ,  y = cᵀq + C₂ (q⊗q); stepped by RK4 on the chart's three
# samples per step.
using LinearAlgebra, SparseArrays

struct GalerkinModel
    ω2::Vector{Float64}
    d::Vector{Float64}
    β::Vector{Float64}
    Q::Matrix{Float64}            # k × k²
    T::Matrix{Float64}            # k × k³
    c::Vector{Float64}            # k
    C2::Vector{Float64}           # k²
    seconds::NamedTuple
    counts::NamedTuple
end

# the load-excited modes of the pool whose x (axial) kinetic share is below one half, in increasing frequency
function excited_bending(C)
    b = vec(SPM.model_load(C.ops))
    Φ = C.Φ
    β = Φ' * b
    exc = findall(abs.(β) .> 1e-8 * maximum(abs, β))
    xdof = [(C.perm[f] - 1) % 3 == 0 for f in eachindex(C.perm)]
    MΦ = C.ops.B[3] * Φ
    share = [sum(Φ[xdof, j] .* MΦ[xdof, j]) for j in axes(Φ, 2)]
    return [j for j in exc if share[j] < 0.5], exc, share
end

function galerkin_build(C, kept::AbstractVector{Int}; condensed::Bool)
    ops = C.ops
    Φ = C.Φ[:, kept]
    k = length(kept)
    f2r(u, v) = real.(SPM.force2(ops, u, v))
    f3r(u, v, w) = real.(SPM.force3(ops, u, v, w))
    F2 = Dict{Tuple{Int, Int}, Vector{Float64}}()
    Q3 = zeros(k, k, k)
    T4 = zeros(k, k, k, k)
    t2 = @elapsed for i in 1:k, j in i:k

        f = f2r(Φ[:, i], Φ[:, j])
        F2[(i, j)] = f
        p = Φ' * f
        Q3[:, i, j] .= p
        Q3[:, j, i] .= p
    end
    t3 = @elapsed for i in 1:k, j in i:k, l in j:k
        p = Φ' * f3r(Φ[:, i], Φ[:, j], Φ[:, l])
        for (a, bb, cc) in ((i, j, l), (i, l, j), (j, i, l), (j, l, i), (l, i, j), (
            l, j, i))
            T4[:, a, bb, cc] .= p
        end
    end
    S = vec(SPM.model_sensors(ops))
    C2 = zeros(k * k)
    tlu = 0.0
    tsol = 0.0
    tcf = 0.0
    ncf = 0
    if condensed
        tlu = @elapsed Fk = lu(ops.B[1])
        MΦ = ops.B[3] * Φ
        A = zeros(k, k, k, k)
        for i in 1:k, j in i:k

            f = F2[(i, j)]
            tsol += @elapsed W = Fk \ (f .- MΦ * (Φ' * f))
            cw = dot(S, W)
            C2[(i - 1) * k + j] -= cw
            i != j && (C2[(j - 1) * k + i] -= cw)
            tcf += @elapsed for l in 1:k
                p = -2 .* (Φ' * f2r(Φ[:, l], W))
                ncf += 1
                A[:, l, i, j] .+= p
                i != j && (A[:, l, j, i] .+= p)
            end
        end
        T4 .+= A
    end
    ω2 = [dot(Φ[:, i], ops.B[1] * Φ[:, i]) for i in 1:k]
    d = [dot(Φ[:, i], ops.B[2] * Φ[:, i]) for i in 1:k]
    β = Φ' * vec(SPM.model_load(ops))
    c = Φ' * S
    seconds = (;
        forces2 = t2, forces3 = t3, lu_K = tlu, solves = tsol, condensed_forces = tcf)
    counts = (; k, f2 = k * (k + 1) ÷ 2 + ncf, f3 = k * (k + 1) * (k + 2) ÷ 6,
        solves = condensed ? k * (k + 1) ÷ 2 : 0,
        factorisations = condensed ? 1 : 0, states = 2k)
    return GalerkinModel(
        ω2, d, β, reshape(Q3, k, k * k), reshape(T4, k, k^3), c, C2, seconds, counts)
end

# RK4 on (q, q̇) with the letter's rate at t_k, t_k + h/2, t_{k+1} (X[2k−1], X[2k], X[2k+1]); y[k+1] at t_k
function galerkin_run(G::GalerkinModel, h::Real, X::AbstractVecOrMat{<:Real})
    x = X isa AbstractMatrix ? view(X, :, 1) : X
    N = (length(x) - 1) ÷ 2
    k = length(G.ω2)
    q = zeros(k)
    p = zeros(k)
    y = zeros(N + 1)
    kq = zeros(k * k)
    kqq = zeros(k^3)
    f = zeros(k)
    k1q = zeros(k)
    k1p = zeros(k)
    k2q = zeros(k)
    k2p = zeros(k)
    k3q = zeros(k)
    k3p = zeros(k)
    k4q = zeros(k)
    k4p = zeros(k)
    qt = zeros(k)
    pt = zeros(k)
    function rhs!(dq, dp, q, p, xv)
        kron!(kq, q, q)
        kron!(kqq, q, kq)
        mul!(f, G.Q, kq)
        mul!(f, G.T, kqq, 1.0, 1.0)
        @inbounds for i in 1:k
            dq[i] = p[i]
            dp[i] = G.β[i] * xv - G.d[i] * p[i] - G.ω2[i] * q[i] - f[i]
        end
    end
    out(q) = (kron!(kq, q, q); dot(G.c, q) + dot(G.C2, kq))
    y[1] = out(q)
    for s in 1:N
        x0 = x[2s - 1]
        xm = x[2s]
        x1 = x[2s + 1]
        rhs!(k1q, k1p, q, p, x0)
        @. qt = q + h / 2 * k1q
        @. pt = p + h / 2 * k1p
        rhs!(k2q, k2p, qt, pt, xm)
        @. qt = q + h / 2 * k2q
        @. pt = p + h / 2 * k2p
        rhs!(k3q, k3p, qt, pt, xm)
        @. qt = q + h * k3q
        @. pt = p + h * k3p
        rhs!(k4q, k4p, qt, pt, x1)
        @. q += h / 6 * (k1q + 2k2q + 2k3q + k4q)
        @. p += h / 6 * (k1p + 2k2p + 2k3p + k4p)
        y[s + 1] = out(q)
    end
    return y
end
