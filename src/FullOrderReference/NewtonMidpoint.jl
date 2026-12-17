# The implicit-midpoint step of a second-order mesh model solved by Newton's method on an assembled tangent, and the
# finite-difference check of that tangent.

@doc raw"""
    NewtonMidpoint(M, C, K; force!, tangent, h, tol = 1e-10, maxit = 40, runaway = 1e6, contraction = 0.25, max_rebuilds = 6,
                   slow_iterations = 4)

The implicit-midpoint step of ``M\ddot x + C\dot x + Kx = F(x) + f_{\rm ext}(t)`` with step ``h``, solved for the velocity
increment ``\Delta v`` by Newton's method on an assembled tangent. With ``v_m = v + \Delta v/2``, ``x_m = x + \tfrac h2 v_m``,
the step equation is

```math
A\,\Delta v = \ell + h\,F(x_m),\qquad A = M + \tfrac h2 C + \tfrac{h^2}4 K,\qquad
\ell = -hKx - hCv - \tfrac{h^2}2 Kv + h f_{\rm ext},
```

and the Newton matrix is ``J = M + \tfrac h2 C + \tfrac{h^2}4 K_T(x_m)`` with the tangent stiffness ``K_T = K - \partial F/\partial x``.
`force!(f, x)` writes ``F(x)`` (the nonlinear force on the right-hand side); `tangent(x)` returns ``K_T(x)`` (sparse,
symmetric). ``J`` is factorised by a sparse Cholesky (numeric refactorisation on the stored symbolic analysis, an LU if it
is not positive definite) and rebuilt at the current midpoint whenever an iteration contracts by less than a factor 4;
after a step that needed more than four iterations the next step starts with a rebuild. The first guess extrapolates the
last two increments. A step converges when ``\max(|\delta|/2, \tfrac h4|\delta|) \le`` `tol` ``\cdot\max(|v_m|, |x_m|, 1)``.
`runaway = 1e6`: the deviation, as a multiple of that scale, at which the iterate counts as run away; `contraction = 0.25`: the
ratio of consecutive deviations above which ``J`` is rebuilt; `max_rebuilds = 6`: the rebuilds allowed in one step;
`slow_iterations = 4`: the iterations above which the next step starts with a rebuild.

    newton_midpoint_step!(x, v, W; fext = nothing, kick = nothing) -> (iterations, rebuilds, deviation)

One step from ``t_k`` to ``t_k + h``. `fext` is the external force at the step's middle; the step reads it as the impulse
``h f_{\rm ext}``, and the midpoint rule places that impulse at the **middle** of the step: a sharp hit given as a force
``I/h`` over one step acts at ``t_k + h/2``. `kick` (a force impulse ``I``, e.g. ``I g``) is a hit at the step's **start**
``t_k``: the exact velocity jump ``v \leftarrow v + M^{-1}I`` before the step (an additive load), the instant at
which the reduced model's `ImpactTrain` at step ``k`` jumps. Use `kick` for hits and `fext` for smooth loads.
"""
mutable struct NewtonMidpoint{F, T}
    M::SparseMatrixCSC{Float64, Int}
    C::SparseMatrixCSC{Float64, Int}
    K::SparseMatrixCSC{Float64, Int}
    force!::F
    tangent::T
    h::Float64
    A::SparseMatrixCSC{Float64, Int}
    fac::Union{Nothing, Factorization{Float64}}
    cholesky_factor::Bool
    rebuild_next::Bool
    builds::Int
    forces::Int
    tol::Float64
    maxit::Int
    runaway::Float64
    contraction::Float64
    max_rebuilds::Int
    slow_iterations::Int
    dv1::Vector{Float64}
    dv2::Vector{Float64}
    previous::Int
end

function NewtonMidpoint(M::AbstractMatrix, C::AbstractMatrix, K::AbstractMatrix;
        force!, tangent, h::Real, tol::Real = 1.0e-10,
        maxit::Integer = 40, runaway::Real = 1.0e6, contraction::Real = 0.25,
        max_rebuilds::Integer = 6, slow_iterations::Integer = 4)
    n = size(K, 1)
    sp(X) = SparseMatrixCSC{Float64, Int}(X)
    A = sp(M) .+ (h / 2) .* sp(C) .+ (h^2 / 4) .* sp(K)
    return NewtonMidpoint(sp(M), sp(C), sp(K), force!, tangent, Float64(h), A,
        nothing, false, true, 0, 0, Float64(tol), Int(maxit),
        Float64(runaway), Float64(contraction), Int(max_rebuilds), Int(slow_iterations),
        zeros(n), zeros(n), 0)
end

function _nm_build!(W::NewtonMidpoint, xm)
    J = W.M .+ (W.h / 2) .* W.C .+ (W.h^2 / 4) .* W.tangent(xm)
    # a tangent that is not positive definite falls back to LU (code review #9: only that failure, not every exception)
    W.fac, W.cholesky_factor = if W.cholesky_factor
        try
            (cholesky!(W.fac, Symmetric(J)), true)
        catch err
            err isa PosDefException || rethrow()
            (lu(J), false)
        end
    else
        try
            (cholesky(Symmetric(J)), true)
        catch err
            err isa PosDefException || rethrow()
            (lu(J), false)
        end
    end
    W.builds += 1
    W.rebuild_next = false
    return W
end

"""
    newton_midpoint_step!(x, v, W::NewtonMidpoint; fext = nothing, kick = nothing) -> (iterations, rebuilds, deviation)

One step of [`NewtonMidpoint`](@ref) in place on the displacement `x` and velocity `v`; `fext` is the external force at
the step's midpoint time, `kick` a force impulse applied at the step's start (the exact velocity jump; a hit). Throws an
`ErrorException` when the iterate is not finite, runs away, needs more than `maxit` iterations or more than
`max_rebuilds` (default 6) rebuilds in one step.

```julia
W = MORFETransients.NewtonMidpoint(M, C, K; force!, tangent, h = 1e-3); MORFETransients.newton_midpoint_step!(x, v, W; fext = f)
```
"""
function newton_midpoint_step!(x::AbstractVector, v::AbstractVector,
        W::NewtonMidpoint; fext = nothing, kick = nothing)
    h = W.h
    n = length(x)
    kick === nothing || (v .+= W.M \ Vector{Float64}(kick))          # a hit at the step's start: the exact velocity jump
    lin = -h .* (W.K * x) .- h .* (W.C * v) .- (h^2 / 2) .* (W.K * v)
    fext === nothing || (lin .+= h .* fext)
    Δv = W.previous >= 2 ? 2 .* W.dv1 .- W.dv2 : (W.previous == 1 ? copy(W.dv1) : zeros(n))
    vm = similar(x, Float64)
    xm = similar(x, Float64)
    f = zeros(n)
    @. vm = v + Δv / 2
    @. xm = x + (h / 2) * vm
    rebuilds = 0
    if W.fac === nothing || W.rebuild_next
        _nm_build!(W, xm)
        rebuilds += 1
    end
    function residual(Δ)
        vv = v .+ Δ ./ 2
        xx = x .+ (h / 2) .* vv
        W.force!(f, xx)
        W.forces += 1
        return W.A * Δ .- lin .- h .* f
    end
    r = residual(Δv)
    previous = Inf
    deviation = Inf
    it = 0
    while true
        it += 1
        δ = -(W.fac \ r)
        Δv .+= δ
        deviation = max(maximum(abs, δ) / 2, (h / 4) * maximum(abs, δ))
        @. vm = v + Δv / 2
        @. xm = x + (h / 2) * vm
        scale = max(maximum(abs, vm), maximum(abs, xm), 1.0)
        deviation <= W.tol * scale && break
        (all(isfinite, Δv) && deviation < W.runaway * scale) ||
            error("Newton midpoint: iterate not finite or runaway (deviation $deviation)")
        it >= W.maxit &&
            error("Newton midpoint: $it iterations, deviation $deviation (tolerance $(W.tol * scale))")
        if deviation / previous > W.contraction
            rebuilds >= W.max_rebuilds &&
                error("Newton midpoint: $rebuilds rebuilds in one step, deviation $deviation")
            _nm_build!(W, xm)
            rebuilds += 1
        end
        previous = deviation
        r = residual(Δv)
    end
    it > W.slow_iterations && (W.rebuild_next = true)
    copyto!(W.dv2, W.dv1)
    copyto!(W.dv1, Δv)
    W.previous += 1
    @. x = x + h * (v + Δv / 2)
    @. v = v + Δv
    return it, rebuilds, deviation
end

"""
    tangent_check(force!, K, tangent, x; directions = 3, ε = 1e-6) -> Vector{Float64}

The relative difference between the assembled tangent ``K_T(x)d`` and the central difference of the internal force
``Kx - F(x)`` along `directions` deterministic unit directions ``d`` (and along ``x`` itself when it is non-zero):
``\\|K_T(x)d - [(K(x+εd) - F(x+εd)) - (K(x-εd) - F(x-εd))]/(2ε)\\| / \\|K_T(x)d\\|``, one entry per direction.
"""
function tangent_check(force!, K::AbstractMatrix, tangent, x::AbstractVector;
        directions::Integer = 3, ε::Real = 1.0e-6)
    n = length(x)
    f = zeros(n)
    KT = tangent(x)
    fint(y) = (force!(f, y); K * y .- f)
    dirs = [normalize!([sin(0.7k * j + 0.3j) for j in 1:n]) for k in 1:directions]
    norm(x) > 0 && push!(dirs, x ./ norm(x))
    return [norm(KT * d .- (fint(x .+ ε .* d) .- fint(x .- ε .* d)) ./ (2ε)) / norm(KT * d)
            for d in dirs]
end
