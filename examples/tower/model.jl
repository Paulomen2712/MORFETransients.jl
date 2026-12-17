# model.jl (tower): the television tower with its ball of Section 6.3 (Television tower under an earthquake) (Figure 6.4,
# fig:E-tower-mesh), a model of eq. (2.1) on a finite element mesh (Saint Venant-Kirchhoff, E 160e3, nu 0.22, rho 2.32e-3; mm-g-ms
# units): the stored 3 x 3 mesh with the band's nodes moved onto a sphere, the ball's elements given one density so that the total
# mass equals the stored model's, Rayleigh damping by the stored rule (1.0819 % and 1.1263 % at the first two bending-x modes), the
# ground motion entering as a support excitation in absolute coordinates (examples/common/BaseExcitation.jl). Readouts: tip drift,
# ball drift, base shear, base moment. The pieces are in lib/: the assembly and mode classification (tw_model.jl), the Newton
# iteration of the full model's midpoint step on the assembled Total-Lagrangian tangent (cnm_lib.jl), the ball's setup
# (ball_common.jl).
#
#   ball_setup(; nev) -> (; N, K, M, C, Φ, ωs, T1, gH, gV, tip, ball, sV, sM, ...)
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
using Serialization, SparseArrays, LinearAlgebra, Printf
include(joinpath(@__DIR__, "lib", "cnm_lib.jl"))
include(joinpath(@__DIR__, "..", "common", "BaseExcitation.jl"));
const BEX = BaseExcitation
include(joinpath(@__DIR__, "lib", "ball_common.jl"))
const FIXTURES = thesis_data("tower", "fixtures")
const INV = joinpath(FIXTURES, "investigations")
tsay(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout))
