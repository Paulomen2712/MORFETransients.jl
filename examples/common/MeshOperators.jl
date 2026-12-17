# MeshOperators.jl: the package's model operators from a MORFEFerrite mechanical model (the package itself does not depend
# on Ferrite), shared by the examples on a finite element mesh.
#
#     include("../common/MeshOperators.jl"); using .MeshOperators
#     ops = ferrite_model_operators(model; load, sensors)      # model = MORFEFerrite.mechanical_model(...)
#
# M, C, K are the model's (free DOFs); f2, f3 are its Saint Venant-Kirchhoff internal forces (Section 2.2, unnumbered), evaluated on given
# complex vectors, with the sign turned to the left-hand side (the model reads M u'' + C u' + K u = f_nl(u), eq. (2.1); the
# operators carry the restoring force -f_nl). Two evaluations of the same forces: MORFE's `FEMMultilinearMap` element loop
# (`ferrite_forces`, any material) and a displacement-gradient operator assembled once (`GradientForces`, isotropic SVK).
module MeshOperators
using LinearAlgebra
using SparseArrays
using MORFE
using Ferrite: CellIterator, reinit!, celldofs, getnquadpoints, getnbasefunctions,
               shape_gradient, getdetJdV
using StaticArrays: SMatrix
import MORFEFerrite
import MORFETransients

export fem_force, ferrite_forces, GradientForces, gradient_forces, gradient_internal_force, ferrite_model_operators

"""
    fem_force(term, args...) -> Vector{ComplexF64}

The degree-d multilinear force of a `FEMMultilinearMap` term on the free DOFs, `d = length(args)` distinct arguments in
the slots, in the model's (right-hand-side) sign: the package's element loop over MORFE's FEM interface (`apply_term!`).
"""
function fem_force(term, args::AbstractVector...)
    return MORFETransients.apply_term!(
        zeros(ComplexF64, length(args[1])), term, args...)
end

"""
    ferrite_forces(model) -> (f2, f3)

The SVK quadratic and cubic terms of a MORFEFerrite `AssembledMechanicalModel` (built once from its factory, as many
argument slots as the degree) as left-hand-side forces `f2(u, v)`, `f3(u, v, w)` on the free DOFs.
"""
function ferrite_forces(model)
    t2 = model.term_factory(2)
    t3 = model.term_factory(3)
    f2(u, v) = -fem_force(t2, u, v)
    f3(u, v, w) = -fem_force(t3, u, v, w)
    return f2, f3
end

@doc raw"""
    GradientForces(model)

The SVK forces of a MORFEFerrite `AssembledMechanicalModel` with an isotropic `SVKMaterial`, through its displacement
gradients at the quadrature points: one sparse operator ``G`` (nine rows per quadrature point, ``(\nabla u)_{ik} =
\partial u_i/\partial x_k``, free DOFs only) and the weights ``w_q = \det J\,dV``, assembled once from the model's DOF
handler and cell values. With ``a = Gu``, ``b = Gv``, ``c = Gw`` per point, ``E(a, b) = \tfrac14(a^{\mathsf T}b +
b^{\mathsf T}a)``, ``\varepsilon(a) = \tfrac12(a + a^{\mathsf T})`` and ``\sigma(E) = \lambda\,\mathrm{tr}(E)\,I +
2\mu E``,

```math
f_2(u, v) = G^{\mathsf T}\big[w \odot \big(\sigma(E(a, b)) + \tfrac12\,(a\,\sigma(\varepsilon(b)) + b\,\sigma(\varepsilon(a)))\big)\big],
\qquad
f_3(u, v, w) = G^{\mathsf T}\big[w \odot \tfrac13\big(a\,\sigma(E(b, c)) + b\,\sigma(E(a, c)) + c\,\sigma(E(a, b))\big)\big],
```

the integrands of MORFEFerrite's `accumulate_qp!` with the left-hand-side sign (complex arguments, no conjugation): the
same forces as [`ferrite_forces`](@ref) without an element loop per evaluation.
"""
struct GradientForces
    G::SparseMatrixCSC{Float64, Int}
    Gt::SparseMatrixCSC{Float64, Int}
    w::Vector{Float64}
    λ::Float64
    μ::Float64
end

function GradientForces(model)
    mat = model.material
    mat isa MORFEFerrite.SVKMaterial ||
        throw(ArgumentError("GradientForces needs an isotropic SVKMaterial; got $(typeof(mat))"))
    return GradientForces(model.info.dof_handler, model.info.cell_values,
        model.info.dof_to_free, model.info.n_dofs, mat.λ, mat.μ)
end

"""
    GradientForces(dh, cv, free_to_local, n, λ, μ)

The same from a Ferrite DOF handler and cell values, the map from global to free DOFs (`n` of them) and the Lamé constants.
"""
function GradientForces(dh, cv, f2l::AbstractDict, n::Integer, λ::Real, μ::Real)
    nq = getnquadpoints(cv)
    nb = getnbasefunctions(cv)
    I = Int[]
    J = Int[]
    V = Float64[]
    w = Float64[]
    qp = 0
    for cell in CellIterator(dh)
        reinit!(cv, cell)
        dofs = celldofs(cell)
        for q in 1:nq
            qp += 1
            push!(w, getdetJdV(cv, q))
            base = 9 * (qp - 1)
            for r in 1:nb
                f = get(f2l, dofs[r], 0)
                f == 0 && continue
                g = shape_gradient(cv, q, r)
                for k in 1:3, i in 1:3

                    gik = g[i, k]
                    gik == 0 && continue
                    push!(I, base + i + 3 * (k - 1))
                    push!(J, f)
                    push!(V, gik)
                end
            end
        end
    end
    G = sparse(I, J, V, 9qp, n)
    return GradientForces(G, sparse(transpose(G)), w, Float64(λ), Float64(μ))
end

@inline _gf_sig(E, λ, μ) = λ * tr(E) * one(E) + 2μ * E
@inline _gf_E(a, b) = (transpose(a) * b + transpose(b) * a) / 4
@inline _gf_eps(a) = (a + transpose(a)) / 2
@inline _gf_at(A, r) = SMatrix{3, 3, ComplexF64, 9}(ntuple(l -> A[r + l], Val(9)))

function gradient_force2(F::GradientForces, u::AbstractVector, v::AbstractVector)
    A = F.G * u
    B = F.G * v
    T = zeros(ComplexF64, length(A))
    λ = F.λ
    μ = F.μ
    @inbounds for q in eachindex(F.w)
        r = 9 * (q - 1)
        a = _gf_at(A, r)
        b = _gf_at(B, r)
        t = _gf_sig(_gf_E(a, b), λ, μ) +
            (a * _gf_sig(_gf_eps(b), λ, μ) + b * _gf_sig(_gf_eps(a), λ, μ)) / 2
        for l in 1:9
            T[r + l] = F.w[q] * t[l]
        end
    end
    return F.Gt * T
end

function gradient_force3(F::GradientForces, u::AbstractVector, v::AbstractVector, x::AbstractVector)
    A = F.G * u
    B = F.G * v
    Cg = F.G * x
    T = zeros(ComplexF64, length(A))
    λ = F.λ
    μ = F.μ
    @inbounds for q in eachindex(F.w)
        r = 9 * (q - 1)
        a = _gf_at(A, r)
        b = _gf_at(B, r)
        c = _gf_at(Cg, r)
        t = (a * _gf_sig(_gf_E(b, c), λ, μ) + b * _gf_sig(_gf_E(a, c), λ, μ) +
             c * _gf_sig(_gf_E(a, b), λ, μ)) / 3
        for l in 1:9
            T[r + l] = F.w[q] * t[l]
        end
    end
    return F.Gt * T
end

@inline _gf_at_real(A, r) = SMatrix{3, 3, Float64, 9}(ntuple(l -> A[r + l], Val(9)))

"""
    gradient_internal_force(F, u) -> Vector{Float64}

The internal force `f2(u, u) + f3(u, u, u)` of the full model (left-hand-side sign) for a real displacement `u`, in one real
pass: one product `G u`, the quadratic and the cubic stress of each quadrature point together (with `a` the displacement
gradient there, `f2` gives σ(E(a, a)) + a σ(ε(a)) and `f3` gives a σ(E(a, a)), E(a, a) = aᵀa/2), and one product with `Gᵀ`.
The same as `real.(gradient_force2(F, c, c) .+ gradient_force3(F, c, c, c))` with `c = complex.(u)`, to rounding, without the
complex arithmetic and the five products of `G`.
"""
function gradient_internal_force(F::GradientForces, u::AbstractVector{<:Real})
    Au = F.G * u
    T = similar(Au, Float64)
    λ = F.λ
    μ = F.μ
    @inbounds for q in eachindex(F.w)
        r = 9 * (q - 1)
        a = _gf_at_real(Au, r)
        sE = _gf_sig(_gf_E(a, a), λ, μ)                    # σ(E(a, a))
        t = sE + a * _gf_sig(_gf_eps(a), λ, μ) + a * sE     # f2: σ(E(a, a)) + a σ(ε(a)); f3: a σ(E(a, a))
        for l in 1:9
            T[r + l] = F.w[q] * t[l]
        end
    end
    return F.Gt * T
end

"""
    gradient_forces(model) -> (f2, f3)

[`GradientForces`](@ref) of the model as the two callables `f2(u, v)`, `f3(u, v, w)` (left-hand-side sign).
"""
function gradient_forces(model)
    F = GradientForces(model)
    return (u, v) -> gradient_force2(F, u, v), (u, v, w) -> gradient_force3(F, u, v, w)
end

"""
    ferrite_model_operators(model; load, sensors, C = model.C) -> SparseModelOperators

The `SparseModelOperators` of a MORFEFerrite `AssembledMechanicalModel`: its K, M, the damping `C` (the model's Rayleigh
matrix unless given), the SVK forces ([`gradient_forces`](@ref) for an isotropic material, [`ferrite_forces`](@ref)
otherwise), the letter's `load` and the `sensors` rows on the free DOFs.
"""
function ferrite_model_operators(
        model; load::AbstractVector{<:Real}, sensors::AbstractVecOrMat{<:Real}, C = model.C)
    svk = model.material isa MORFEFerrite.SVKMaterial
    f2, f3 = svk ? gradient_forces(model) : ferrite_forces(model)
    # the gradient-operator forces allocate per call (thread-safe); the element loop shares its term buffers (not)
    return MORFETransients.SparseModelOperators(
        model.M, C, model.K; force2 = f2, force3 = f3, load, sensors, threadsafe = svk)
end

end # module
