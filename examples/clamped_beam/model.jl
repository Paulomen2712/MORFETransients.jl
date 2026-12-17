# model.jl (clamped beam): MORFE.jl's clamped beam, as its tutorial "From a mesh to a ROM" builds it, with more damping.
# The mesh clamped_clamped_beam.msh is a copy of MORFEExamples/from_a_mesh_to_a_rom/clamped_clamped_beam.msh.
# Units: micrometre, microsecond, micronewton. Silicon; the beam is 10 thick (y).
using MORFE, MORFEFerrite, Ferrite, MORFETransients
using MORFEFerrite.StructuralSVK: mechanical_model, SVKMaterial, RayleighDamping

beam = mechanical_model(joinpath(@__DIR__, "clamped_clamped_beam.msh");
    material = SVKMaterial(E = 160e3, ν = 0.22, ρ = 2.32e-3),
    damping = RayleighDamping(α = 0.01, β = 0.002), dirichlet = "Dirichlet")
const THICKNESS = 10.0
const MID = 289                                    # the node at midspan, on the surface, that MORFE.jl's tutorial reads
