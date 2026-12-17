# The product chart's operators from a MORFEFerrite mechanical model (example-side: the package does not depend on Ferrite).
#
#     include("common/MeshChartOperators.jl"); using .MeshChartOperators
#
# The forces are the examples' (examples/common/MeshOperators.jl, included below): f₂, f₃ the model's SVK terms on given
# complex vectors with the sign turned to the left-hand side, through MORFE's `FEMMultilinearMap` element loop
# (`ferrite_forces`, any material) or a displacement-gradient operator assembled once (`GradientForces`, isotropic SVK).
# This file adds GradientForces' field form for the chart builder and the chart operators that use it.
module MeshChartOperators

include(joinpath(@__DIR__, "..", "..", "examples", "common", "MeshOperators.jl"))
using .MeshOperators: fem_force, ferrite_forces, GradientForces, gradient_forces,
                      _gf_sig, _gf_E, _gf_eps, _gf_at
import MORFEFerrite
import MORFETransients

export fem_force, ferrite_forces, GradientForces, gradient_forces

# the same forces in the chart builder's field form (MORFETransients's `force_fields`): the gradients of a vector once, the
# weighted integrands of many products summed at the quadrature points, one Gᵀ per sum — f₂ costs one pointwise pass in
# place of two G products, a pointwise pass and a Gᵀ product
gradient_field(F::GradientForces, u::AbstractVector) = F.G * u
gradient_field_zeros(F::GradientForces) = zeros(ComplexF64, size(F.G, 1))
gradient_assemble(F::GradientForces, T::AbstractVector) = F.Gt * T

function gradient_force2_field!(T::Vector{ComplexF64}, F::GradientForces,
        A::AbstractVector, B::AbstractVector, coef::Real)
    λ = F.λ
    μ = F.μ
    @inbounds for q in eachindex(F.w)
        r = 9 * (q - 1)
        a = _gf_at(A, r)
        b = _gf_at(B, r)
        t = _gf_sig(_gf_E(a, b), λ, μ) +
            (a * _gf_sig(_gf_eps(b), λ, μ) + b * _gf_sig(_gf_eps(a), λ, μ)) / 2
        wq = coef * F.w[q]
        for l in 1:9
            T[r + l] += wq * t[l]
        end
    end
    return T
end

function gradient_force3_field!(T::Vector{ComplexF64}, F::GradientForces,
        A::AbstractVector, B::AbstractVector, Cg::AbstractVector,
        coef::Real)
    λ = F.λ
    μ = F.μ
    @inbounds for q in eachindex(F.w)
        r = 9 * (q - 1)
        a = _gf_at(A, r)
        b = _gf_at(B, r)
        c = _gf_at(Cg, r)
        t = (a * _gf_sig(_gf_E(b, c), λ, μ) + b * _gf_sig(_gf_E(a, c), λ, μ) +
             c * _gf_sig(_gf_E(a, b), λ, μ)) / 3
        wq = coef * F.w[q]
        for l in 1:9
            T[r + l] += wq * t[l]
        end
    end
    return T
end

const _SPM = MORFETransients.StochasticParametrisationMethod
_SPM.force_field(F::GradientForces, u) = gradient_field(F, u)
_SPM.field_zeros(F::GradientForces) = gradient_field_zeros(F)
_SPM.force_assemble(F::GradientForces, T) = gradient_assemble(F, T)
function _SPM.force2_field!(T, F::GradientForces, a, b, coef)
    gradient_force2_field!(T, F, a, b, coef)
end
function _SPM.force3_field!(T, F::GradientForces, a, b, c, coef)
    gradient_force3_field!(T, F, a, b, c, coef)
end

end # module
