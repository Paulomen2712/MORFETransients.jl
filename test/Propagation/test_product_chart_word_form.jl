# The product-form chart against the word form of a Python probe (its `WordChartBuilder` + `run_plan_exp`; fixture written
# once by the probe's export script, case `gate9`). Model: the probe's 9-DOF gate model (the 17-mode condensed arch on its 9 active
# modes, uniform modal damping, forces on the left), master = its master pair, kernel = the odd slave pairs (1st, 3rd, 5th,
# 7th by frequency), joint degree 3, letter orders 1–3, a half-sine hit over 10 master periods:
# * Gate 1b: the same chart — the product form's output equals the word form's to 1e-8 on the fine grid (T1/3200), where
#   both schemes are converged; the difference at T1/800 is reported beside it. The 3.6e-9 that remains is the probe's: it
#   rounds every letter's rate to 9 decimals (`rk`) and steps its filters at the rounded rates (and solves each element at
#   its rounded shift); at letter order 1, where every word is one atom, the product chart run at the rounded rates is
#   within 1e-9 of the fixture;
# * Gate 1c: atoms = elements (r ≥ 1) × kernel eigenvalues, beside the word form's filter count;
# * Gate 2: the builder's reductions (conjugate mirroring, the factor cache, the top degree through the adjoint basis) leave
#   the chart unchanged: the default build equals the build with the exact top (every top shift sampled) to 1e-9.
module ProductChartWordFormTests

using Test
using LinearAlgebra
using MORFETransients
using MORFETransients: ProductOptions   # not exported
include(joinpath(@__DIR__, "..", "modal_morfe_model.jl"))
const PW_FX = joinpath(@__DIR__, "fixtures", "product_chart_gate9")
relmax(a, b) = maximum(abs, a .- b) / maximum(abs, b)

function pw_model()
    M = read_convolution_fixture(joinpath(PW_FX, "model"))
    ops = modal_morfe_operators(vec(M["omega"]), vec(M["damping"]); quadratic = M["quad"],
        cubic = M["cubic"], forces = M["forces"], observable = vec(M["obs"]))
    n = length(M["omega"])
    e(j) = (v = zeros(n); v[j] = 1.0; v)
    master = spectral_pair(ops, e(Int(M["master"][1])))
    kernel = [spectral_pair(ops, e(Int(j))) for j in vec(M["kernel"])]
    T1 = M["T1"][1]
    A = M["peak"][1]
    Tend = M["Tend"][1]
    rate(t) = (s = (t - 0.5T1) / (0.1T1); 0.0 <= s <= 1.0 ? A * sin(pi * s) : 0.0)
    input(div) = (h = T1 / div; N = round(Int, Tend / h);
        (h, [rate((j - 1) * h / 2) for j in 1:(2N + 1)]))
    return (; ops, master, kernel, input)
end

const PW = pw_model()

@testset "Product form = the probe's word form (9-DOF gate model, kernel subset)" begin
    for q in (1, 2, 3)
        F = read_convolution_fixture(joinpath(PW_FX, "q$q"))
        pc = parametrise(PW.ops, PW.master, PW.kernel; joint_order = 3,
            master_order = 3, max_load_letters = q)
        nel = sum(d + 1 for r in 1:q for d in 0:(3 - r))
        @test pc.counts.atoms == nel * 2length(PW.kernel)                      # Gate 1c
        gaps = map((800, 3200)) do div
            h, X = PW.input(div)
            @test h ≈ F["h$div"][1] rtol = 1.0e-14
            r = integrate_product(pc, h, X)
            @test r.blowup == -1
            relmax(r.obs[1, :], vec(F["y$div"]))
        end
        @info "letter order $q: product vs word form $(gaps[1]) at T1/800, $(gaps[2]) at T1/3200; atoms $(pc.counts.atoms) " *
              "against $(Int(F["filters"][1])) word filters; factorisations $(pc.counts.factorisations) against $(Int(F["factorisations"][1]))"
        @test gaps[2] <= 1.0e-8                                                 # Gate 1b
        if q == 1
            pr = deepcopy(pc)
            pr.rates .= complex.(round.(real.(pc.rates); digits = 9), round.(imag.(pc.rates); digits = 9))
            h, X = PW.input(800)
            gr = relmax(integrate_product(pr, h, X).obs[1, :], vec(F["y800"]))
            @info "letter order 1 at the probe's rounded rates: $gr (exact rates $(gaps[1]))"
            @test gr <= 1.0e-9 && gr < gaps[1] / 5
        end
        # Gate 2: the reductions change nothing (exact top: every top shift sampled)
        ex = parametrise(PW.ops, PW.master, PW.kernel; joint_order = 3, master_order = 3,
            max_load_letters = q, options = ProductOptions(adjoint_tol = 0.0))
        h, X = PW.input(800)
        @test relmax(integrate_product(pc, h, X).obs, integrate_product(ex, h, X).obs) <=
              1.0e-9
        @test pc.counts.mirrored > 0
    end
end

end # module
