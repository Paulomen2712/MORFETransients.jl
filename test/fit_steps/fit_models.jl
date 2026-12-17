# fit_models.jl — the analytic models of the fit's tests and their records, simulated here (nothing of the package's model
# operators is read; the fit reads records only). Records in the fit's format `(; t, Y, path)`: `path` row 1 the time steps, row
# 1 + l the increment of letter l over [t_k, t_{k+1}].
#
# Two masses (unit masses, the thesis' two-mass example with its coupling damping lowered to 0.01 so that both pairs are well
# driven): springs kg to the ground and kc between the masses, dampers cg and cc likewise, a force letter on mass 1, and with
# κ ≠ 0 a CUBIC COUPLING SPRING κ (x1 − x2)³. That spring does not act on the in-phase coordinate q1 = (x1 + x2)/√2 (its forces on
# the two masses are opposite and the damping is modal), so the in-phase pair is exactly linear at every amplitude and only the
# out-of-phase pair's frequency moves with amplitude: ω2(σ) ≈ √3 + 12κσ²/(2√3) for an rms σ of q2 = (x1 − x2)/√2.
fs_tm_params() = (; kg = 1.0, kc = 1.0, cg = 0.02, cc = 0.01)
function fs_tm_KC(p = fs_tm_params())
    K = [p.kg+p.kc -p.kc; -p.kc p.kg+p.kc]
    C = [p.cg+p.cc -p.cc; -p.cc p.cg+p.cc]
    return K, C
end
function fs_tm_rhs(s, f, κ, K, C)
    x = s[1:2]
    v = s[3:4]
    d = x[1] - x[2]
    a = -(C * v) .- (K * x) .+ [f - κ * d^3, κ * d^3]
    return vcat(v, a)
end
# the record under a zero-order-hold force f_k on step k (an input sampled and held: its increment is f_k h), from rest, RK4 with
# `sub` steps per sample (the force is constant over a step: RK4's error is (h/sub)^4, below 1e-10 at sub = 16, h = 0.1)
function fs_tm_record(f::AbstractVector, h, κ; sub = 16, p = fs_tm_params())
    K, C = fs_tm_KC(p)
    n = length(f)
    s = zeros(4)
    Y = zeros(2, n + 1)
    hs = h / sub
    for k in 0:n
        Y[:, k + 1] .= s[1:2]
        k == n && break
        fk = f[k + 1]
        for _ in 1:sub
            k1 = fs_tm_rhs(s, fk, κ, K, C)
            k2 = fs_tm_rhs(s .+ hs / 2 .* k1, fk, κ, K, C)
            k3 = fs_tm_rhs(s .+ hs / 2 .* k2, fk, κ, K, C)
            k4 = fs_tm_rhs(s .+ hs .* k3, fk, κ, K, C)
            s = s .+ hs / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        end
    end
    return (; t = collect(0:n) .* h, Y, path = vcat(fill(h, 1, n), permutedims(f .* h)))
end
# the linear two masses exactly: the zero-order-hold discretisation by the matrix exponential of the augmented system
function fs_tm_linear_record(f::AbstractVector, h; p = fs_tm_params())
    K, C = fs_tm_KC(p)
    A = [zeros(2, 2) Matrix(1.0I, 2, 2); -K -C]
    b = [0.0, 0.0, 1.0, 0.0]
    E = exp(vcat(hcat(A, b), zeros(1, 5)) .* h)
    Ad = E[1:4, 1:4]
    Bd = E[1:4, 5]
    n = length(f)
    s = zeros(4)
    Y = zeros(2, n + 1)
    for k in 0:n
        Y[:, k + 1] .= s[1:2]
        k < n && (s = Ad * s .+ Bd .* f[k + 1])
    end
    return (; t = collect(0:n) .* h, Y, path = vcat(fill(h, 1, n), permutedims(f .* h)))
end
function fs_tm_eigs(p = fs_tm_params())
    K, C = fs_tm_KC(p)
    A = [zeros(2, 2) Matrix(1.0I, 2, 2); -K -C]
    return sort(filter(x -> imag(x) > 0, eigvals(A)); by = imag)
end

# The single cubic oscillator ẍ + 2ζω ẋ + ω² x + κ x³ = f(t) with hits: `hits = [(k, ΔB)]` a jump ΔB of the velocity at sample k
# (the fit's `sampling = :hit`: the increment of step k acts at its start; the reading at that sample is taken after the jump).
# RK4 with `sub` steps per sample between the hits (exact jumps, smooth flow in between: RK4's error (h/sub)^4).
function fs_duffing_record(hits, h, n; ω = 1.0, ζ = 0.01, κ = 1.0, sub = 32)
    rhs(s) = [s[2], -2ζ * ω * s[2] - ω^2 * s[1] - κ * s[1]^3]
    H = Dict{Int, Float64}()
    for (k, d) in hits
        H[k] = get(H, k, 0.0) + d
    end
    s = zeros(2)
    Y = zeros(1, n + 1)
    hs = h / sub
    path = zeros(2, n)
    path[1, :] .= h
    for (k, d) in H
        path[2, k + 1] += d
    end
    for k in 0:n
        haskey(H, k) && (s = s .+ [0.0, H[k]])
        Y[1, k + 1] = s[1]
        k == n && break
        for _ in 1:sub
            k1 = rhs(s)
            k2 = rhs(s .+ hs / 2 .* k1)
            k3 = rhs(s .+ hs / 2 .* k2)
            k4 = rhs(s .+ hs .* k3)
            s = s .+ hs / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        end
    end
    return (; t = collect(0:n) .* h, Y, path)
end

# sensor noise: each row plus `level` × its own rms × white noise
function fs_noisy(r, level, rng)
    (; t = r.t, path = r.path,
        Y = r.Y .+
            level .* sqrt.(sum(abs2, r.Y; dims = 2) ./ size(r.Y, 2)) .*
            randn(rng, size(r.Y)))
end
