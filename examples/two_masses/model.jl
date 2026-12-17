# model.jl (two masses): the two masses of the theory chapters (Chapters 3 and 4; the case of Figure 4.10, fig:6-orders, The two
# masses: residual and error against the load amplitude), a model of eq. (2.1): m = 1, ground springs k_g = 1, coupling k_c = 1,
# dampers c_g = 0.02, c_c = 0.04, a cubic spring kappa x1^3 (kappa = 1) on mass 1. Two load letters (Chapter 4): letter 1 a force on
# mass 1 (g = e1), letter 2 multiplies the ground spring of mass 1 (G1 = -k_g e1 e1^T). Both displacements are read out.
#   ops; master (the in-phase pair) and slave (the out-of-phase pair), the spectral pairs of Section 3.3
using MORFETransients, LinearAlgebra, SparseArrays, Printf
tsay(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout))

const kg, kc, cg, cc, κ = 1.0, 1.0, 0.02, 0.04, 1.0
M = Matrix(1.0I, 2, 2);
C = [cg+cc -cc; -cc cg+cc];
K = [kg+kc -kc; -kc kg+kc]
G1 = sparse([-kg 0.0; 0.0 0.0])
f2(u, v) = zeros(ComplexF64, 2)
f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = κ * u[1] * v[1] * w[1]; y)
letters = [Load([1.0, 0.0]), Load([0.0, 0.0]; G1 = G1)]
ops = SparseModelOperators(sparse(M), sparse(C), sparse(K); force2 = f2, force3 = f3,
    load = letters, sensors = Matrix(1.0I, 2, 2))
Φ = eigen(Symmetric(K), Symmetric(M)).vectors
for j in 1:2
    Φ[:, j] .*= sign(Φ[1, j])
end
master = spectral_pair(ops, Φ[:, 1]);
slave = spectral_pair(ops, Φ[:, 2])
