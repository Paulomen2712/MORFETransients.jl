# =============================================================================
# The bordered pencil solve on the dynamic stiffness
# =============================================================================
#
# The MasterSet solve's mesh solve — the `q`-linear empty-word slots
# (`_solve_master_set_empty_word!`) — is the system
#
#     [ A − sB    σ B Y ] [ w ]   [ f ]
#     [ Xᴴ B        0   ] [ μ ] = [ g ],
#
# on the first-order pencil `A = [0 I; −K −C]`, `B = [I 0; 0 M]` of a second-order model
# (`_first_order_pencil`), bordered on `m` modes `(Y, X)` (state-lifted, `2N × m`). With
# `w = [x; v]`, `f = [f₁; f₂]`, `Y = [Y₁; Y₂]`, `X = [X₁; X₂]`, the first block row reads
# `v = f₁ + s x − σ Y₁ μ`; eliminating `v` leaves the N-dimensional dynamic stiffness
# `D(s) = K + sC + s²M` under the same border:
#
#     [ −D(s)               σ G(s)      ] [ x ]   [ f₂ + (C + sM) f₁ ]
#     [ X₁ᴴ + s X₂ᴴM      −σ X₂ᴴ M Y₁   ] [ μ ] = [ g − X₂ᴴ M f₁     ],   G(s) = (C + sM) Y₁ + M Y₂.
#
# An exact elimination: the same solution to round-off, at the factorisation of an `N + m`
# matrix with the FEM pattern instead of the `2N + m` companion. First-order models (and any
# other order) keep the companion form — `_pencil_border` returns `nothing` for them.

struct _PencilBorder{T, S <: AbstractSparseMatrix{T}}
    K::S
    C::S
    M::S
    Y1::Matrix{T}
    X1H::Matrix{T}           # X₁ᴴ
    X2HM::Matrix{T}          # X₂ᴴ M
    CY1::Matrix{T}           # C Y₁
    MY1::Matrix{T}           # M Y₁
    MY2::Matrix{T}           # M Y₂
    H::Matrix{T}             # −σ X₂ᴴ M Y₁
    sigma::Int
end

# `nothing` unless the model is second order: the reduction is written for `A = [0 I; −K −C]`.
_pencil_border(::NthOrderModel, Y, X, sigma) = nothing
function _pencil_border(base::NthOrderModel{2}, Y::AbstractMatrix{T}, X::AbstractMatrix{T},
        sigma::Integer) where {T}
    K, C, M = (SparseMatrixCSC{T, Int}(sparse(term)) for term in base.linear_terms)
    n = size(K, 1)
    size(Y, 1) == 2n && size(X, 1) == 2n || throw(DimensionMismatch(
        "the border modes have $(size(Y, 1)) rows; the companion state has $(2n)."))
    Y1, Y2 = Matrix{T}(Y[1:n, :]), Matrix{T}(Y[(n + 1):end, :])
    X1, X2 = Matrix{T}(X[1:n, :]), Matrix{T}(X[(n + 1):end, :])
    X2HM = Matrix{T}(X2' * M)
    return _PencilBorder{T, typeof(K)}(
        K, C, M, Y1, Matrix{T}(X1'), X2HM, Matrix{T}(C * Y1),
        Matrix{T}(M * Y1), Matrix{T}(M * Y2), -sigma .* (X2HM * Y1), Int(sigma))
end

function _pencil_factor(p::_PencilBorder{T}, s) where {T}
    D = p.K + s * p.C + (s * s) * p.M
    G = p.sigma .* (p.CY1 .+ s .* p.MY1 .+ p.MY2)
    E = p.X1H .+ s .* p.X2HM
    return lu([-D sparse(G); sparse(E) sparse(p.H)])
end

# `(w, μ)` of the bordered companion system, `w = [x; v]` in the column-major flattening.
function _pencil_solve(
        p::_PencilBorder{T}, F, s, f::AbstractVector, g::AbstractVector) where {T}
    n = size(p.K, 1)
    f1, f2 = view(f, 1:n), view(f, (n + 1):(2n))
    rhs = vcat(f2 .+ p.C * f1 .+ s .* (p.M * f1), g .- p.X2HM * f1)
    solution = F \ rhs
    x = solution[1:n]
    μ = solution[(n + 1):end]
    return vcat(x, f1 .+ s .* x .- p.sigma .* (p.Y1 * μ)), μ
end
