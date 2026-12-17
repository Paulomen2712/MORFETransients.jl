@doc raw"""
Module `ExampleModels` — small models of the thesis' examples whose equations lived elsewhere, as operators of the package.

| Function | Model |
|:---------|:------|
| [`swimmer_model`](@ref) | Purcell's three-link swimmer with elastic joints, two torques: its polynomial system to second order |
| [`swimmer_full_rhs`](@ref) | the swimmer's full (non-polynomial) equations, for checks |
"""
module ExampleModels

using LinearAlgebra
using SparseArrays: sparse, spzeros
using ..StochasticParametrisationMethod: SparseModelOperators, Load, SpectralPair

export swimmer_model, swimmer_full_rhs, swimmer_resistance

# ------------------------------------------------------------------ the swimmer's links and drag
const SW_L = (0.01966, 0.0316, 0.0316)
const SW_DRAG = 2.0

@doc raw"""
    swimmer_resistance(φ; L = (0.01966, 0.0316, 0.0316), drag = 2.0) -> (; M, N, P, A, S)

The resistive-force drag of Purcell's three-link swimmer at the joint angles `φ` (two), in the central link's frame: the
``5\times5`` resistance ``[[M, N], [N^{\mathsf T}, P]]`` of the body velocity ``\xi`` (3) and the joint rates ``\dot\varphi`` (2),
``A = -M^{-1}N`` (body balance: ``\xi = A(\varphi)\dot\varphi``) and ``S = P - N^{\mathsf T}M^{-1}N`` (the fluid's joint
resistance). A port of the simulator of the fitting chapter: links of lengths `L` (central, left, right), drag
ratio normal/tangential `drag`.
"""
function swimmer_resistance(φ::AbstractVector{<:Real}; L = SW_L, drag::Real = SW_DRAG)
    T = eltype(float(φ[1]))
    M = zeros(T, 3, 3)
    N = zeros(T, 3, 2)
    P = zeros(T, 2, 2)
    for (j, ℓ) in ((0, L[1]), (1, L[2]), (2, L[3]))
        if j == 0
            rr = zeros(T, 2)
            α = zero(T)
            dc = zeros(T, 2, 2)
            ω = zeros(T, 2)
        else
            α = φ[j]
            h = j == 1 ? -1.0 : 1.0
            rr = [h * (L[1] / 2 + ℓ / 2 * cos(α)), h * ℓ / 2 * sin(α)]
            dc = zeros(T, 2, 2)
            dc[:, j] = h * ℓ / 2 .* [-sin(α), cos(α)]
            ω = zeros(T, 2)
            ω[j] = 1
        end
        t = [cos(α), sin(α)]
        n = [-sin(α), cos(α)]
        D = ℓ .* (t * t' .+ drag .* (n * n'))
        rot = drag * ℓ^3 / 12
        B = [1 0 -rr[2]; 0 1 rr[1]]
        v = [0.0, 0.0, 1.0]
        M .+= B' * D * B .+ rot .* (v * v')
        N .+= B' * D * dc .+ rot .* (v * ω')
        P .+= dc' * D * dc .+ rot .* (ω * ω')
    end
    A = -(M \ N)
    return (; M, N, P, A, S = P .+ N' * A)
end

# the regime of the stored records (swimmer_sim.py): c = mean eigenvalue of S(0), k such that the slowest shape rate is 1/T
function _sw_regime(; L = SW_L, drag = SW_DRAG, T = 1.0)
    S0 = swimmer_resistance([0.0, 0.0]; L, drag).S
    c = sum(eigvals(Symmetric(S0))) / 2
    G0 = S0 + c * I
    k = maximum(eigvals(Symmetric(G0))) / T
    return (; S0, c, G0 = Matrix(G0), k)
end

@doc raw"""
    swimmer_full_rhs(s, τ; L = (0.01966, 0.0316, 0.0316), drag = 2.0, T = 1.0, c = nothing, k = nothing) -> ṡ

The swimmer's full equations (`swimmer_sim.py`'s `rhs`): state ``s = (x, y, \theta, \varphi_1, \varphi_2)``, torques ``\tau``;
``\dot\varphi = (S(\varphi) + cI)^{-1}(\tau - k\varphi)``, ``\xi = A(\varphi)\dot\varphi``, ``(\dot x, \dot y) = R(\theta)(\xi_1, \xi_2)``,
``\dot\theta = \xi_3``. For checks of [`swimmer_model`](@ref) (RK4 on the recorded torques reproduces the stored records).
`c` and `k` default to the regime of [`swimmer_model`](@ref) with the same `L`, `drag` and `T` (the slowest shape rate `1/T`):
give the `T` of the model the run is compared with, or its `c` and `k`.
"""
function swimmer_full_rhs(s::AbstractVector, τ::AbstractVector; L = SW_L,
        drag = SW_DRAG, T::Real = 1.0, c = nothing, k = nothing)
    # the regime was always that of T = 1, whatever the model compared with
    r = (c === nothing || k === nothing) ? _sw_regime(; L, drag, T) : (; c, k)
    φ = s[4:5]
    R = swimmer_resistance(φ; L, drag)
    pd = (R.S + r.c * I) \ (τ .- r.k .* φ)
    ξ = R.A * pd
    θ = s[3]
    return [
        cos(θ) * ξ[1] - sin(θ) * ξ[2], sin(θ) * ξ[1] + cos(θ) * ξ[2], ξ[3], pd[1], pd[2]]
end

@doc raw"""
    swimmer_model(; L = (0.01966, 0.0316, 0.0316), drag = 2.0, T = 1.0, idle = (ω = 2π, ζ = 0.05), δ = 1e-5)
        -> (; ops, master, kernel, Q, G0, c, k, rates, note)

Purcell's three-link swimmer with elastic joints (the identification example; its full equations exist in
`swimmer_full_rhs`) as a **first-order polynomial model of the package**, to second order in the joint angles, with its two
torques as two letters, so that its parametrisation with nested two-letter words can be built (`parametrise` with
`kernel`, `max_load_letters = 2`).

**The polynomial system.** Unknowns ``u = (\varphi_1, \varphi_2, x, q, v)``:
```math
G_0\dot\varphi + k\varphi = \tau, \qquad
\dot x + k\,\varphi^{\mathsf T}QG_0^{-1}\varphi = \varphi^{\mathsf T}QG_0^{-1}\tau ,
```
``G_0 = S(0) + cI`` the joint resistance at the straight shape (``S`` the fluid's, ``c`` the joints' dampers), ``k`` the joint
springs, ``\tau = (\tau_1, \tau_2)`` the letters' rates (the letters are ``U_i = \int\tau_i\,dt``), and
``Q = \partial_\varphi A_x(0) - A_\theta(0)^{\mathsf T}A_y(0)`` (``Q_{ji} = \partial A_{x,i}/\partial\varphi_j`` at the straight shape,
by central differences of step `δ`): the net displacement in the start frame, ``\dot x = \cos\theta\,\xi_1 - \sin\theta\,\xi_2``,
to second order, with ``\theta = A_\theta(0)\varphi`` from rest. The ``x`` row's letter part ``\varphi^{\mathsf T}QG_0^{-1}e_\ell\,\tau_\ell``
is a letter that multiplies the state (``G^1_\ell``); its quadratic part ``k\varphi^{\mathsf T}QG_0^{-1}\varphi`` is the force ``f_2``
(symmetrised). The swimmer is mirror-symmetric (``S(-\varphi) = S(\varphi)``, ``A_x`` odd): the shapes are exact to first
order with relative error ``O(\varphi^2)``, and ``x`` exact to second order with relative error ``O(\varphi^2)`` (about 6 % at the
records' 0.25 rad; less at smaller torques).

**The idle master.** The builder needs one oscillating master pair (a real eigenvalue enters the kernel only); the swimmer
has none: its pose is neutral and its shapes relax. Two unknowns ``(q, v)`` form a damped oscillator, ``-\omega^2\dot q +
\omega^2 v = 0``, ``\dot v + \omega^2 q + 2\zeta\omega v = 0`` (a symmetric first-order form, ``\lambda = -\zeta\omega \pm
i\omega\sqrt{1-\zeta^2}``), not loaded, not read and not coupled: along any record from rest its coordinates stay zero, and the
parametrisation is the words' expansion alone.

**The kernel.** The three real modes: the two shape relaxations (rates ``-k/g_i``, ``g_i`` the eigenvalues of ``G_0``; ``-1/T``
and ``-2.354/T`` in the stored regime) and the pose mode ``x`` (rate 0, neutral: its factors are the nested two-letter words
whose integrals are the net displacement). The static compliance at rate 0 is singular, so the kernel is given (the kernel
rule cannot run): pass `kernel` to `parametrise`. Sensors: ``x`` (row 1) and the two angles (rows 2, 3).

The regime is the stored records': ``c`` the mean eigenvalue of ``S(0)``, ``k`` such that the slowest shape rate is ``1/T``.
"""
function swimmer_model(; L = SW_L, drag::Real = SW_DRAG, T::Real = 1.0,
        idle = (ω = 2π, ζ = 0.05), δ::Real = 1.0e-5)
    r = _sw_regime(; L, drag, T)
    G0 = r.G0
    k = r.k
    c = r.c
    A0 = swimmer_resistance([0.0, 0.0]; L, drag).A
    dA = zeros(2, 2)                                       # dA[j, i] = ∂A_x,i / ∂φ_j at 0
    for j in 1:2
        e = zeros(2)
        e[j] = δ
        dA[j, :] = (swimmer_resistance(e; L, drag).A[1, :] .-
                    swimmer_resistance(-e; L, drag).A[1, :]) ./ (2δ)
    end
    Q = dA .- A0[3, :] * A0[2, :]'                          # ẋ = φᵀ Q φ̇ to second order
    H = Q / G0                                              # Q G0⁻¹: ẋ = φᵀH(τ − kφ)
    Hs = (H + H') / 2
    ω = Float64(idle.ω)
    ζ = Float64(idle.ζ)
    n = 5
    B1 = zeros(n, n)
    B0 = zeros(n, n)
    B1[1:2, 1:2] .= G0
    B0[1:2, 1:2] .= k .* Matrix(1.0I, 2, 2)
    B1[3, 3] = 1.0
    B1[4, 4] = -ω^2
    B0[4, 5] = ω^2
    B0[5, 4] = ω^2
    B1[5, 5] = 1.0
    B0[5, 5] = 2ζ * ω
    # the x row's quadratic force (left-hand side): k φᵤᵀ Hs φᵥ
    f2(u, v) = (y = zeros(ComplexF64, n); y[3] = k * (transpose(u[1:2]) * Hs * v[1:2]); y)
    f3(u, v, w) = zeros(ComplexF64, n)
    loads = Load[]
    for ℓ in 1:2
        g0 = zeros(n)
        g0[ℓ] = 1.0
        G1 = zeros(n, n)
        G1[3, 1:2] .= H[:, ℓ]            # x row: (φᵀ H e_ℓ) τ_ℓ
        push!(loads, Load(g0; G1 = sparse(G1)))
    end
    S = zeros(n, 3)
    S[3, 1] = 1.0
    S[1, 2] = 1.0
    S[2, 3] = 1.0
    ops = SparseModelOperators(
        [sparse(B0), sparse(B1)]; force2 = f2, force3 = f3, load = loads, sensors = S)
    # the modes: shapes (G0 v = g v, λ = −k/g), the pose (λ = 0), the idle pair
    eg = eigen(Symmetric(G0))
    kernel = SpectralPair[]
    for i in sortperm(eg.values; rev = true)                # slowest first
        φ = zeros(n)
        φ[1:2] .= eg.vectors[:, i]
        push!(kernel, SpectralPair(-k / eg.values[i], φ))
    end
    ex = zeros(n)
    ex[3] = 1.0
    push!(kernel, SpectralPair(0.0, ex))
    wd = ω * sqrt(1 - ζ^2)
    λm = complex(-ζ * ω, wd)
    φm = zeros(ComplexF64, n)
    φm[4] = 1.0
    φm[5] = λm          # v = q̇
    master = SpectralPair(λm, φm)
    note = "swimmer to second order in the joint angles (x exact to second order, relative error O(φ²)); idle master (ω = $ω, ζ = $ζ), not loaded or coupled; kernel = two shape relaxations + the neutral pose mode (given: the static compliance at rate 0 is singular)"
    return (; ops, master, kernel, Q, H, G0, c, k, rates = [M.λ for M in kernel], note)
end

end # module
