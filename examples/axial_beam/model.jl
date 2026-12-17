# model.jl (axial beam): the beam of an example not in the thesis (Section 7.5 of an earlier draft) under a pulsating axial force with
# a small lateral impact. The thesis's clamped-clamped beam (the MORFE examples' mesh, Saint Venant-Kirchhoff, E 160e3, nu 0.22, rho
# 2.32e-3, quadratic elements, quadrature order 3, C = alpha M with 1 % damping of mode 1), with one change: at x = L only the two
# transverse components are held (the face slides axially and its slope is free; x = 0 stays clamped), so an axial end force
# loads the beam. A model of eq. (2.1); the internal forces f2, f3 of Section 2.2 (unnumbered) are evaluated by the shared helper
# examples/common/MeshOperators.jl (left-hand sign). Loads: column 1 a lateral point force (y, the thin direction) at the
# midspan node nearest the box centre; column 2 a uniform axial traction on the face x = L, resultant 1 in -x (compression).
# Readout: that midspan y-DOF. Modes: the 40 lowest, mass-normalised (Section 3.3), read from fixtures/modes/; the buckling load
# from the geometric stiffness of the unit axial state on the 12 lowest modes.
#
# Defines (globals, as the scripts that use it read them): K, M, C, N, glat, gax, ROW, Φ, ω, OMEGA1, T1, ALPHA, PCR, THICK_Y,
# f2c, f3c, fnl (the internal force of the full model), axfrac.
const ROOT = @__DIR__   # the example folder
using Arpack, Ferrite, FerriteGmsh, LinearAlgebra, SparseArrays, Printf, Statistics,
      Serialization
using MORFEFerrite, MORFETransients
using MORFEFerrite.StructuralSVK: SVKMaterial, svk_assemble_KM!
include(joinpath(ROOT, "..", "common", "MeshOperators.jl"));
using .MeshOperators
include(joinpath(ROOT, "..", "common", "Errors.jl"))    # relative_l2_common
isdefined(Main, :say) ||
    (say(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout)))
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
const FIXTURES = thesis_data("axial_beam", "fixtures")
const BMESH = joinpath(FIXTURES, "meshes", "clamped_clamped_beam.msh")
const MAT = SVKMaterial(E = 160.0e3, ν = 0.22, ρ = 2.32e-3)
grid = FerriteGmsh.togrid(BMESH)
cell1 = Ferrite.getcells(grid, 1);
RS = MORFEFerrite.StructuralSVK._refshape(cell1)
ip = Lagrange{RS, 2}()^3;
qr = QuadratureRule{RS}(3);
gip = Ferrite.geometric_interpolation(typeof(cell1));
cv = CellValues(qr, ip, gip)
dh = DofHandler(grid);
add!(dh, :u, ip);
close!(dh)
X = reduce(hcat, [collect(n.x) for n in Ferrite.getnodes(grid)]);
lo = minimum(X; dims = 2)[:];
hi = maximum(X; dims = 2)[:]
const SPAN = hi[1] - lo[1];
const THICK_Y = hi[2] - lo[2];
const WIDTH_Z = hi[3] - lo[3]
function fx(fi)
    (c = Ferrite.getcells(grid, fi[1]); mean(X[1, n] for n in Ferrite.facets(c)[fi[2]]))
end
FD = getfacetset(grid, "Dirichlet")
F0 = Set(fi for fi in FD if abs(fx(fi) - lo[1]) < 1e-6 * SPAN);
FL = Set(fi for fi in FD if abs(fx(fi) - hi[1]) < 1e-6 * SPAN)
length(F0) + length(FL) == length(FD) ||
    error("the Dirichlet facets are not all at the two ends")
ch = ConstraintHandler(dh)
add!(ch, Dirichlet(:u, F0, (x, t) -> zeros(3), [1, 2, 3]))      # x = 0 clamped
add!(ch, Dirichlet(:u, FL, (x, t) -> zeros(2), [2, 3]))         # x = L: transverse held, axial free (sliding, slope free)
close!(ch);
update!(ch, 0.0)
Kf = allocate_matrix(dh);
Mf = allocate_matrix(dh);
svk_assemble_KM!(Kf, Mf, dh, cv, MAT)
const FREE = sort(setdiff(1:ndofs(dh), ch.prescribed_dofs));
const F2L = Dict(d => i for (i, d) in enumerate(FREE));
const N = length(FREE)
const K = Kf[FREE, FREE];
const M = Mf[FREE, FREE]
Fg = GradientForces(dh, cv, F2L, N, MAT.λ, MAT.μ)
f2c(u, v) = MeshOperators.gradient_force2(Fg, u, v);
f3c(u, v, w) = MeshOperators.gradient_force3(Fg, u, v, w)
# axial traction on x = L, resultant 1 in −x (consistent nodal forces)
gax = let fq = FacetQuadratureRule{RS}(3), fv = FacetValues(fq, ip, gip), g = zeros(N),
    area = 0.0

    for fc in FacetIterator(dh, FL)
        reinit!(fv, fc)
        ds = celldofs(fc)
        for q in 1:getnquadpoints(fv)
            dA = getdetJdV(fv, q)
            area += dA
            for i in 1:getnbasefunctions(fv)
                Ni = shape_value(fv, q, i)
                haskey(F2L, ds[i]) && (g[F2L[ds[i]]] += -Ni[1] * dA)
            end
        end
    end
    g ./ area
end
# midspan y-DOF nearest the box centre (as beam_forced_common.jl), the lateral load point and the sensor
const ROW = let ctr = (lo .+ hi) ./ 2, best = (Inf, 0)
    for cell in CellIterator(dh)
        ds = celldofs(cell)
        ns = Ferrite.getcells(grid, cellid(cell)).nodes
        for (i, n) in enumerate(ns)
            3i <= length(ds) || break
            haskey(F2L, ds[3i - 1]) || continue
            d = norm(X[:, n] .- ctr)
            d < best[1] && (best = (d, F2L[ds[3i - 1]]))
        end
    end
    best[2]
end
glat = zeros(N);
glat[ROW] = 1.0
const MFILE = joinpath(FIXTURES, "modes", "modes40.jls")
Φ, ω = if isfile(MFILE)
    deserialize(MFILE)
else
    vals, vecs = eigs(
        (K + K') / 2, M; nev = 40, sigma = 0.0, which = :LM, tol = 1e-11, maxiter = 5000)
    o = sortperm(real.(vals))
    P = real.(vecs[:, o])
    for j in 1:40
        P[:, j] ./= sqrt(dot(P[:, j], M * P[:, j]))
    end
    w = sqrt.(real.(vals[o]))
    serialize(MFILE, (P, w))
    (P, w)
end
const OMEGA1 = ω[1];
const T1 = 2π / OMEGA1;
const ALPHA = 2 * 0.01 * OMEGA1;
const C = ALPHA .* M
# which modes are axial: the share of the ux components in the mode's kinetic energy
uxrows = [F2L[d] for cell in CellIterator(dh)
          for (k, d) in enumerate(celldofs(cell)) if haskey(F2L, d) && mod(k - 1, 3) == 0] |>
         unique
axfrac(j) = (v = Φ[:, j]; Mv = M * v; sum(v[uxrows] .* Mv[uxrows]) / dot(v, Mv))
# buckling load of the unit compressive state on the 12 lowest modes: (K + P K1) φ = 0, K1 v = 2 f2(u_a, v)
ua = K \ gax
const PCR = let m = 12, K1 = zeros(m, m)
    cols = [real.(2 .* f2c(complex.(ua), complex.(Φ[:, j]))) for j in 1:m]
    for i in 1:m, j in 1:m

        K1[i, j] = dot(Φ[:, i], cols[j])
    end
    ev = eigvals(Matrix(Diagonal(ω[1:m] .^ 2)), Matrix(-(K1 + K1') / 2))
    minimum(real(x) for x in ev if real(x) > 0 && abs(imag(x)) < 1e-8 * abs(x))
end
fnl(x) = MeshOperators.gradient_internal_force(Fg, x)     # f2(x, x) + f3(x, x, x), left-hand sign, one real pass
