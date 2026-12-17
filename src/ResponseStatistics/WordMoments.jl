# WordMoments.jl — the mean and variance of the response under one Brownian load letter, from the words of up to three letters,
# without sampling (thesis Appendix D.6 "Moments without sampling", its Itô isometry, and Example D.1 "Mean and
# variance of a chain without sampling"): a transcription of the computation of the script that made the example's curves, with the
# example's nonlinearity on one coordinate written as general quadratic and cubic tensors.

# the tensor X symmetrised in its last `k` indices (2 or 3), the mean over their permutations; X itself when it is symmetric
function _symmetric_last(X::Array{Float64}, k::Int)
    perms = k == 2 ? ((1, 3, 2),) : ((1, 2, 4, 3), (1, 3, 2, 4), (1, 3, 4, 2), (1, 4, 2, 3), (1, 4, 3, 2))
    all(p -> permutedims(X, p) == X, perms) && return X
    S = copy(X)
    for p in perms
        S .+= permutedims(X, p)
    end
    return S ./ (length(perms) + 1)
end

"""
    word_moments(A, g, G, x0, σ, tend, nsteps; H = nothing, T = nothing, readouts) -> NamedTuple

The mean and variance of readouts of the response of

    dx = f(x) dt + (g + G x) ∘ σ dB,        f(x) = A x + ½ H[x, x] + ⅙ T[x, x, x],        x(0) = x0,

one Brownian load letter of strength `σ` (Stratonovich), from the deterministic start `x0`, without a sampled path.
- `g` is the constant load vector gₗ of Section 2.2 (Finite element method).
- `G` is the part of the load that multiplies the state, Gₗ¹ x + Gₗ¹ᵛ ẋ in first-order form.
- `H[i, a, b]` and `T[i, a, b, c]` are the second and third derivatives of the drift (`nothing` = 0), symmetric in their last
  indices; a tensor that is not is symmetrised on entry (the drift it gives is the same).

The response is expanded in the strength of the letter about the deterministic path x⁰, x = x⁰ + σ x¹ + σ² x² + σ³ x³ + …,
where xᵏ is the part carried by the words of k load letters:

    dx¹ = J x¹ dt + ĝ dB
    dx² = [J x² + ½ f''[x¹, x¹] + ½ G ĝ] dt + G x¹ dB
    dx³ = [J x³ + f''[x¹, x²] + ⅙ f'''[x¹, x¹, x¹] + ½ G G x¹] dt + G x² dB

with J = Df(x⁰) and ĝ = g + G x⁰ along the path; the ½ terms are the Stratonovich letter's Itô corrections. The moments close as
ordinary differential equations in t, the fourth Gaussian moments of x¹ taken by Isserlis' rule:
- the covariance of the words of one letter, P = Cov x¹ (for constant coefficients this is the Itô isometry of Appendix D.6);
- the mean of the words of two letters, m² = E x²;
- U = E[x² ⊗ x¹ x¹ᵀ], Rm = E[x² x²ᵀ] and S = E[x¹ x³ᵀ].
One classical RK4 integrates them, `nsteps` steps over [0, tend].

The mean is E[x] = x⁰ + σ² m² (second order), and the variance is

    Var[x] = σ² P + σ⁴ (Rm − m² m²ᵀ) + σ⁴ (S + Sᵀ)   (fourth order)

with one, two and three load letters in turn.

`readouts` is a matrix whose rows c give y = c⋅x. Returns `(; t, mean0, mean_shift, variance_one_letter, variance_two_letters,
variance_three_letters, variance)`: readouts × (nsteps + 1) arrays, where `mean0` is the deterministic path c⋅x⁰, `mean_shift` is
σ² c⋅m², and `variance` is the sum of the three parts.
"""
function word_moments(A::AbstractMatrix, g::AbstractVector, G::AbstractMatrix,
        x0::AbstractVector, σ::Real, tend::Real, nsteps::Integer;
        H = nothing, T = nothing, readouts::AbstractMatrix)
    N = length(x0)
    size(A) == (N, N) && size(G) == (N, N) && length(g) == N ||
        throw(DimensionMismatch("A, G must be N × N and g of length N"))
    H === nothing || size(H) == (N, N, N) || throw(DimensionMismatch("H must be N × N × N"))
    T === nothing || size(T) == (N, N, N, N) ||
        throw(DimensionMismatch("T must be N × N × N × N"))
    size(readouts, 2) == N || throw(DimensionMismatch("readouts must have N columns"))
    A = Matrix{Float64}(A)
    G = Matrix{Float64}(G)
    g = Vector{Float64}(g)
    # the Jacobian and Isserlis' step read H and T as symmetric in their last indices; a tensor
    # that is not is symmetrised here (one that is stays as it was, to the bit)
    H0 = H === nothing ? zeros(N, N, N) : _symmetric_last(Array{Float64}(H), 2)
    T0 = T === nothing ? zeros(N, N, N, N) : _symmetric_last(Array{Float64}(T), 3)
    GG = G * G
    function hx(x)                                                                        # f''(x) = H + T[x]
        Hx = copy(H0)
        if T !== nothing
            for i in 1:N, a in 1:N, b in 1:N
                Hx[i, a, b] += sum(T0[i, a, b, c] * x[c] for c in 1:N)
            end
        end
        return Hx
    end
    drift(x) = A * x .+ [0.5 * sum(H0[i, a, b] * x[a] * x[b] for a in 1:N, b in 1:N) +
                sum(T0[i, a, b, c] * x[a] * x[b] * x[c] for a in 1:N, b in 1:N, c in 1:N) /
                6 for i in 1:N]
    function jac(x)
        J = copy(A)
        for i in 1:N, a in 1:N

            J[i, a] += sum(H0[i, a, b] * x[b] for b in 1:N) +
                       0.5 * sum(T0[i, a, b, c] * x[b] * x[c] for b in 1:N, c in 1:N)
        end
        return J
    end
    function rhs(Y)
        x, P, m2, U, Rm, S = Y
        J = jac(x)
        gh = g .+ G * x
        Hx = hx(x)
        Ggh = G * gh
        GP = G * P
        HP = [sum(Hx[i, a, b] * P[a, b] for a in 1:N, b in 1:N) for i in 1:N]           # f''[x¹, x¹] in the mean: Σ H_iab P_ab
        dx = drift(x)
        dP = J * P + P * J' + gh * gh'
        dm2 = J * m2 .+ 0.5 .* HP .+ 0.5 .* Ggh
        dU = zeros(N, N, N)
        for i in 1:N
            PHP = P * Hx[i, :, :] * P                                                     # ½E[f''[x¹,x¹]_i x¹_a x¹_b] = ½(HP_i P + 2 P H_i P)
            for a in 1:N, b in 1:N

                s = 0.0
                for k in 1:N
                    s += J[i, k] * U[k, a, b] + J[a, k] * U[i, k, b] + J[b, k] * U[i, a, k]
                end
                dU[i, a, b] = s + 0.5 * (HP[i] * P[a, b] + 2PHP[a, b]) +
                              0.5 * Ggh[i] * P[a, b] + gh[a] * gh[b] * m2[i] +
                              GP[i, a] * gh[b] + gh[a] * GP[i, b]
            end
        end
        Hu = [sum(Hx[i, c, d] * U[j, c, d] for c in 1:N, d in 1:N) for i in 1:N, j in 1:N]   # E[f''[x¹,x¹]_i x²_j]
        dRm = J * Rm + Rm * J' + 0.5 .* (Hu + Hu') + 0.5 .* (Ggh * m2' + m2 * Ggh') +
              GP * G'
        W = [sum(Hx[j, c, d] * U[d, i, c] for c in 1:N, d in 1:N) for i in 1:N, j in 1:N]     # E[x¹_i f''[x¹, x²]_j]
        TPP = zeros(N, N)                                                                     # ⅙E[x¹_i f'''[x¹,x¹,x¹]_j] = ½ Σ T_jcde P_ic P_de
        if T !== nothing
            TP = [sum(T0[j, c, d, e] * P[d, e] for d in 1:N, e in 1:N)
                  for j in 1:N, c in 1:N]
            TPP = P * TP'
        end
        dS = J * S + S * J' + W + 0.5 .* TPP + 0.5 .* (P * GG') + gh * (G * m2)'
        return (dx, dP, dm2, dU, dRm, dS)
    end
    axpy(Y, d, h) = map((y, dy) -> y .+ h .* dy, Y, d)
    Y = (Vector{Float64}(x0), zeros(N, N), zeros(N),
        zeros(N, N, N), zeros(N, N), zeros(N, N))
    C = Matrix{Float64}(readouts)
    nr = size(C, 1)
    dt = tend / nsteps
    out = [zeros(nr, nsteps + 1) for _ in 1:6]
    function store!(k, Y)
        x, P, m2, U, Rm, S = Y
        V2 = Rm - m2 * m2'
        V3 = S + S'
        for r in 1:nr
            c = C[r, :]
            out[1][r, k] = dot(c, x)
            out[2][r, k] = σ^2 * dot(c, m2)
            out[3][r, k] = σ^2 * dot(c, P * c)
            out[4][r, k] = σ^4 * dot(c, V2 * c)
            out[5][r, k] = σ^4 * dot(c, V3 * c)
        end
    end
    store!(1, Y)
    for k in 1:nsteps
        k1 = rhs(Y)
        k2 = rhs(axpy(Y, k1, dt / 2))
        k3 = rhs(axpy(Y, k2, dt / 2))
        k4 = rhs(axpy(Y, k3, dt))
        Y = map((y, a, b, c, d) -> y .+ (dt / 6) .* (a .+ 2 .* b .+ 2 .* c .+ d),
            Y, k1, k2, k3, k4)
        store!(k + 1, Y)
    end
    variance = out[3] .+ out[4] .+ out[5]
    return (; t = collect(0:nsteps) .* dt, mean0 = out[1],
        mean_shift = out[2], variance_one_letter = out[3],
        variance_two_letters = out[4], variance_three_letters = out[5], variance)
end
