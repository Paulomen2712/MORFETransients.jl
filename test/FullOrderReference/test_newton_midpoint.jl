# The implicit-midpoint step by Newton's method on an assembled tangent (`NewtonMidpoint`, `newton_midpoint_step!`) and the
# tangent's finite-difference check (`tangent_check`), on the theory note's three-mass chain in physical coordinates: unit
# masses between walls, springs with force k d + k₂ d² + k₃ d³ on their elongation d = E x (k₂ = (0.4, −0.3, 0.5, 0.2),
# k₃ = (0.3, 0.5, 0.2, 0.4)), light damping C = 0.02 M.
# * the analytic tangent passes the check;
# * the Newton step is the implicit-midpoint step: 200 steps equal the same step solved by a fixed point to round-off.
module NewtonMidpointTests

using Test
using LinearAlgebra
using SparseArrays
using MORFETransients
using MORFETransients: NewtonMidpoint, newton_midpoint_step!, tangent_check   # not exported
function nm_chain()
    n = 3
    E = zeros(n + 1, n)
    for s in 0:n
        s > 0 && (E[s + 1, s] -= 1.0)
        s < n && (E[s + 1, s + 1] += 1.0)
    end
    k2 = [0.4, -0.3, 0.5, 0.2]
    k3 = [0.3, 0.5, 0.2, 0.4]
    K = sparse(E' * E)
    M = sparse(1.0I, n, n)
    C = 0.02 .* M
    force!(f, x) = (d = E * x; f .= .-(E' * (k2 .* d .^ 2 .+ k3 .* d .^ 3)); f)
    tangent(x) = (
        d = E * x; sparse(E' * Diagonal(1 .+ 2 .* k2 .* d .+ 3 .* k3 .* d .^ 2) * E))
    return M, C, K, force!, tangent
end

@testset "Newton midpoint on an assembled tangent" begin
    M, C, K, force!, tangent = nm_chain()
    @test maximum(tangent_check(force!, K, tangent, [0.3, -0.2, 0.25])) < 1.0e-8
    h = 0.05
    W = NewtonMidpoint(M, C, K; force!, tangent, h, tol = 1.0e-13)
    xa = [0.4, 0.0, -0.3]
    va = [0.0, 0.5, 0.0]
    xb = copy(xa)
    vb = copy(va)
    A = Matrix(M .+ (h / 2) .* C .+ (h^2 / 4) .* K)
    f = zeros(3)
    for _ in 1:200
        newton_midpoint_step!(xa, va, W)
        lin = -h .* (K * xb) .- h .* (C * vb) .- (h^2 / 2) .* (K * vb)
        Δ = zeros(3)
        for _ in 1:500
            force!(f, xb .+ (h / 2) .* (vb .+ Δ ./ 2))
            Δn = A \ (lin .+ h .* f)
            done = maximum(abs, Δn .- Δ) < 1.0e-15
            Δ = Δn
            done && break
        end
        xb .+= h .* (vb .+ Δ ./ 2)
        vb .+= Δ
    end
    @test maximum(abs, xa .- xb) < 1.0e-10 && maximum(abs, va .- vb) < 1.0e-10
    @test W.builds >= 1
end

end # module
