# Masters: the master coordinates from data, the delay coordinates and the least-squares start, which the identification
# of Chapter 7 reads.

"""
    svd_masters(Ys, d; delays = 0) -> (P, V)

`V` the `d` leading left singular vectors of the stacked states, each signed so its largest entry
is positive, and `P = Vᵀ` — fastSSM eq. 8–9. With `delays = q > 0` the states are the delay-embedded readings
`delay_hankel(Y, q)` (SSMLearn, Cenedese et al. 2022: a partial observation made a state by its own history), so `P`
acts on `[y_k; y_{k−1}; …; y_{k−q}]`.
"""
function svd_masters(Ys::AbstractVector, d::Integer; delays::Integer = 0)
    delays > 0 && return svd_masters([delay_hankel(Y, delays) for Y in Ys], d)
    V = Matrix(svd(reduce(hcat, Ys)).U[:, 1:d])
    for j in 1:d
        V[argmax(abs.(view(V, :, j))), j] < 0 && (V[:, j] .*= -1)
    end
    return Matrix(V'), V
end

"""
    delay_hankel(Y, q) -> H   (N(q + 1) × (n − q))

The delay embedding of the readings `Y` (`N × n`): column `k` is `[y_{k+q}; y_{k+q−1}; …; y_k]`, the current reading
first. `q = 0` is `Y`.
"""
function delay_hankel(Y::AbstractMatrix, q::Integer)
    q == 0 ? Matrix(Y) : reduce(vcat, [Y[:, (q + 1 - j):(end - j)] for j in 0:q])
end

"""
    least_squares_start(sim, z0, readings; weights = ones) -> z

The start state that fits the first `K` readings: minimises `Σ_k ‖weights ∘ (readings[:, k] − sim(z)[:, k])‖²`
over `z` by Gauss–Newton with Levenberg damping and a finite-difference Jacobian, from `z0`, at most
10 iterations. `sim(z)` returns the model's `N × K` readings, or `nothing` when its integration
fails (the step is then rejected). `z0` itself comes back, with no flag, when the run from `z0` fails or a Jacobian probe
fails: compare the result with `z0` to tell.
"""
function least_squares_start(sim, z0, readings; weights = ones(size(readings, 1)))
    iters = 10
    z = float.(collect(z0))
    d = length(z)
    resid(zz) = (S = sim(zz);
        S === nothing || size(S) != size(readings) ? nothing :
        vec((S .- readings) .* weights))
    r = resid(z)
    (r === nothing || !all(isfinite, r)) && return z
    c = sum(abs2, r)
    mu = 1e-6
    for _ in 1:iters
        J = zeros(eltype(r), length(r), d)
        for j in 1:d
            zp = copy(z)
            zp[j] += 1e-6 * max(abs(z[j]), 1e-2)
            rp = resid(zp)
            rp === nothing && return z
            J[:, j] = (rp .- r) ./ (zp[j] - z[j])
        end
        A = J' * J
        g = J' * r
        improved = false
        for _ in 1:8
            step = -((A + mu .* Diagonal(abs.(diag(A)) .+ 1e-300)) \ g)
            zn = z .+ step
            rn = resid(zn)
            if rn !== nothing && all(isfinite, rn) && sum(abs2, rn) < c
                z, r, c = zn, rn, sum(abs2, rn)
                mu = max(mu / 3, 1e-12)
                improved = true
                break
            end
            mu *= 10
        end
        improved || break
    end
    return z
end
