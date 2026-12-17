# model.jl (car): the quarter car of Section 6.2 (Car suspension on a rough road) (Figure 6.1, fig:E-car-sketch), Xu et al.'s
# parameters, as a model of eq. (2.1): two masses (sprung ms, unsprung mu), the suspension spring ks with the cubic k1 and damper cs,
# the tyre spring ku with the cubic k2 and damper cu. The road h(t) enters through the tyre, so it acts as four load letters
# (Chapter 4): h, its rate, and the products h x_u^2 and h^2 x_u of the cubic tyre force (road_letters). Units: kg, N/m, s.
#
#   car_operators()  -> ops (the package's sparse operators, both displacements as readouts)
#   car_pairs(ops)   -> (master, hop): the body mode (below 20 rad/s) and the wheel-hop mode (above), as spectral pairs (Section 3.3)
using MORFETransients, LinearAlgebra, SparseArrays, Printf, Random, Statistics
using MORFETransients.StochasticParametrisationMethod: product_parametrisation_count
say(x...) = (println(Libc.strftime("%H:%M:%S", time()), " ", x...); flush(stdout))

const ms, mu, cs, cu, ks, ku, k1, k2 = 229.0, 31.0, 120.0, 120.0, 60e3, 20e3, 250e3, 30e3
const Mm = [ms 0.0; 0.0 mu];
const Cm = [cs -cs; -cs cs+cu];
const Km = [ks -ks; -ks ks+ku];
const eu = [0.0, 1.0]
# the internal forces (Section 2.2, Finite element method; the split is unnumbered): no quadratic term; the cubic suspension spring on
# x_s - x_u and the cubic tyre on x_u
f2(a, b) = zeros(ComplexF64, 2)
function f3(a, b, c)
    (ρa = a[1] - a[2]; ρb = b[1] - b[2]; ρc = c[1] - c[2];
        ComplexF64[k1 * ρa * ρb * ρc, -k1 * ρa * ρb * ρc + k2 * a[2] * b[2] * c[2]])
end
# the four load letters of the road, in the order of the load columns h, dh/dt, h^2, h^3 (loads.jl's road_load)
function road_letters()
    [Load(ku .* eu; G2 = (a, b) -> ComplexF64[0, 3k2 * a[2] * b[2]]),
        Load(cu .* eu),
        Load(zeros(2); G1 = -3k2 .* (eu * eu')), Load(k2 .* eu)]
end

function car_operators()
    SparseModelOperators(sparse(Mm), sparse(Cm), sparse(Km); force2 = f2, force3 = f3,
        load = road_letters(), sensors = Matrix{Float64}(I, 2, 2))
end

function car_pairs(ops)
    A1 = [zeros(2, 2) Matrix(1.0I, 2, 2); -Mm\Km -Mm\Cm]
    E = eigen(A1)
    ib = findfirst(l -> imag(l) > 0 && imag(l) < 20, E.values)
    ih = findfirst(l -> imag(l) > 20, E.values)
    return spectral_pair(ops, E.values[ib], E.vectors[1:2, ib]),
    spectral_pair(ops, E.values[ih], E.vectors[1:2, ih])
end

include(joinpath(@__DIR__, "..", "common", "Errors.jl"))    # relative_l2
