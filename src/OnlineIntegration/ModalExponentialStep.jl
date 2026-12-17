# An integrator with the exact linear part for a modal polynomial model: the
# Galerkin models (plain and with static condensation) of the comparisons were stepped by explicit RK4 (tower, arch) or by the
# implicit midpoint with Newton (blade), while the word parametrisation integrates its factors exactly. This gives the Galerkin
# rows an integrator of the same class.

@doc raw"""
    integrate_modal_exponential(ω2, d, β, Q, T, c, C2, h, X) -> y
    integrate_modal_exponential(model, h, X) -> y

The modal polynomial model
```math
\ddot q_i + d_i \dot q_i + \omega_i^2 q_i + [Q (q\otimes q)]_i + [T (q\otimes q\otimes q)]_i = [\beta\, \dot X(t)]_i, \qquad
y = c^{\mathsf T} q + C_2^{\mathsf T} (q\otimes q),
```
(`Q` is `k × k²`, `T` is `k × k³`, flattened as `kron(q, q)` and `kron(q, kron(q, q))`; `β` is `k` or `k × L`), stepped from rest
over `N = (size(X, 1) − 1) ÷ 2` steps of `h`. `X` holds three samples per step (`X[2s − 1]`, `X[2s]`, `X[2s + 1]` at `t_s`,
`t_s + h/2`, `t_{s+1}`, as [`integrate_product`](@ref) reads them); this step reads only the two end samples and takes the input
linear over the step (the midpoint sample is not used). Returns the output at the step ends, `y[s + 1]` at `t_s`.

The scheme: each pair's linear flow ``\dot y = A_i y``, ``A_i = \begin{pmatrix} 0 & 1 \\ -\omega_i^2 & -d_i\end{pmatrix}``, by its
exact exponential, so that a fast or stiff pair costs nothing in stability; the input ``\beta\dot X`` linear in the step through
its end samples, integrated exactly; the nonlinear force by the exponential Heun rule (ETD2RK) on the variation-of-constants form,
```math
\hat y = e^{hA}y_s + h\varphi_1(hA)\,e_2\,(u_s - f(q_s)) + h\varphi_2(hA)\,e_2\,(u_{s+1} - u_s), \qquad
y_{s+1} = \hat y + h\varphi_2(hA)\,e_2\,(f(q_s) - f(\hat q)),
```
second order, exact for the linear model. ``e^{hA}``, ``h\varphi_1 e_2`` and ``h\varphi_2 e_2`` come from one ``4\times4``
exponential per pair (the augmented matrix ``\begin{pmatrix} hA & h e_2 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 0\end{pmatrix}``), valid for
under-, over- and critically damped pairs alike.

The second method reads the fields `ω2, d, β, Q, T, c, C2` of any model object that has them (the run scripts'
`GalerkinModel`).
"""
function integrate_modal_exponential(
        ω2::AbstractVector{<:Real}, d::AbstractVector{<:Real}, β::AbstractVecOrMat{<:Real},
        Q::AbstractMatrix{<:Real}, T::AbstractMatrix{<:Real}, c::AbstractVector{<:Real}, C2::AbstractVector{<:Real},
        h::Real, X::AbstractVecOrMat{<:Real})
    k = length(ω2)
    xs = X isa AbstractVector ? reshape(X, :, 1) : X
    B = β isa AbstractVector ? reshape(β, :, 1) : β
    size(B) == (k, size(xs, 2)) ||
        throw(DimensionMismatch("β is $(size(B)); the model has $k modes and X $(size(xs, 2)) letters"))
    size(Q) == (k, k^2) && size(T) == (k, k^3) ||
        throw(DimensionMismatch("Q must be k × k², T k × k³"))
    isodd(size(xs, 1)) || throw(ArgumentError(
        "X needs 2N + 1 rows (the letters' rates at t_k and t_k + h/2, k = 0 … N); got $(size(xs, 1))"))
    h > 0 || throw(ArgumentError("h must be positive; got $h"))
    N = (size(xs, 1) - 1) ÷ 2
    # per pair: E (2 × 2), a = hφ₁(hA)e₂, b = hφ₂(hA)e₂
    E = zeros(2, 2, k)
    a = zeros(2, k)
    b = zeros(2, k)
    for i in 1:k
        M = zeros(4, 4)
        M[1, 2] = h
        M[2, 1] = -ω2[i] * h
        M[2, 2] = -d[i] * h
        M[2, 3] = h
        M[3, 4] = 1.0
        F = exp(M)
        E[:, :, i] .= F[1:2, 1:2]
        a[:, i] .= F[1:2, 3]
        b[:, i] .= F[1:2, 4]
    end
    q = zeros(k)
    p = zeros(k)
    qh = zeros(k)
    ph = zeros(k)
    kq = zeros(k^2)
    kqq = zeros(k^3)
    f0 = zeros(k)
    f1 = zeros(k)
    u0 = zeros(k)
    u1 = zeros(k)
    force!(f, q) = (
        kron!(kq, q, q); kron!(kqq, q, kq); mul!(f, Q, kq); mul!(f, T, kqq, 1.0, 1.0); f)
    out(q) = (kron!(kq, q, q); dot(c, q) + dot(C2, kq))
    y = zeros(N + 1)
    y[1] = out(q)
    mul!(u0, B, view(xs, 1, :))
    for s in 1:N
        mul!(u1, B, view(xs, 2s + 1, :))
        force!(f0, q)
        @inbounds for i in 1:k
            g0 = u0[i] - f0[i]
            du = u1[i] - u0[i]
            qh[i] = E[1, 1, i] * q[i] + E[1, 2, i] * p[i] + a[1, i] * g0 + b[1, i] * du
            ph[i] = E[2, 1, i] * q[i] + E[2, 2, i] * p[i] + a[2, i] * g0 + b[2, i] * du
        end
        force!(f1, qh)
        @inbounds for i in 1:k
            df = f0[i] - f1[i]
            q[i] = qh[i] + b[1, i] * df
            p[i] = ph[i] + b[2, i] * df
        end
        u0, u1 = u1, u0
        y[s + 1] = out(q)
        all(isfinite, q) || (fill!(view(y, (s + 2):(N + 1)), NaN); break)
    end
    return y
end

function integrate_modal_exponential(G, h::Real, X::AbstractVecOrMat{<:Real})
    integrate_modal_exponential(G.ω2, G.d, G.β, G.Q, G.T, G.c, G.C2, h, X)
end
