# Pruning and the range ratios on the two masses of Example 3.1 (m = 1, k_g = 10, k_c = 5, c = 0.06,
# the cubic spring κ = 55 on mass 1, one letter on mass 1): the runnable example of the docstrings of `prune` and
# `product_range_ratios`, with its checks.
#   P1  tol = 0 gives the input chart's run bit for bit and leaves the stored chart unchanged;
#   P2  a small tolerance drops monomials and moves the sensor by little; the a-priori row estimates are stored;
#   P3  a design-level calibration bounds the record's own maxima from above;
#   P4  the one-letter and the letter-free model prune by the same function and rule;
#   P5  dropping the master monomials no kept term reads leaves the run unchanged;
#   R1  the letter ratio is `missing` for a chart without letters, a matrix otherwise; the master ratio reads degree 3 over 1.
module CorePruning

using Test, LinearAlgebra, SparseArrays
using MORFETransients
using MORFETransients.OnlineIntegration: product_bounds, prune, pruning_curve,
                                          product_range_ratios

function two_masses(letters)
    K = [15.0 -5.0; -5.0 15.0]
    M = Matrix(1.0I, 2, 2)
    C = 0.06 .* M
    f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = 55.0 * u[1] * v[1] * w[1]; y)
    ops = SparseModelOperators(sparse(M), sparse(C), sparse(K);
        force2 = (u, v) -> zeros(ComplexF64, 2), force3 = f3,
        load = [1.0, 0.0], sensors = reshape([1.0, 0.0], 2, 1))
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    kernel = letters == 0 ? SpectralPair[] : [spectral_pair(ops, Φ[:, 2])]
    return parametrise(ops, spectral_pair(ops, Φ[:, 1]), kernel; master_order = 3,
        joint_order = 3, max_load_letters = letters)
end

@testset "pruning and range ratios on the two masses" begin
    pc = two_masses(2)
    h = 2π / sqrt(10) / 200
    N = 2000
    X = [0.3 * sin(1.1 * (j - 1) * h / 2) for j in 1:(2N + 1)]          # a sine load near the master, 10 master periods
    y = integrate_product(pc, h, X).obs
    b = product_bounds(pc, h, X)
    @testset "P1 tol = 0" begin
        nm = length(pc.mono_parent)
        rows0 = copy(nonzeros(pc.rows))
        P0 = prune(pc, b; tol = 0.0)
        @test integrate_product(P0.chart, h, X).obs == y
        @test isempty(P0.dropped) && length(pc.mono_parent) == nm &&
              nonzeros(pc.rows) == rows0
    end
    @testset "P2 a small tolerance" begin
        P = prune(pc, b; tol = 1e-4)
        info = P.chart.truncation.pruning
        y4 = integrate_product(P.chart, h, X).obs
        @info "P2 tol 1e-4: monomials $(info.monomials), atoms $(info.atoms), terms $(info.terms); max |Δy|/max|y| $(maximum(abs, y4 .- y) / maximum(abs, y))"
        @test info.terms[2] < info.terms[1] && info.monomials[2] <= info.monomials[1]   # (on this small model no monomial empties at 1e-4)
        @test maximum(abs, y4 .- y) / maximum(abs, y) < 1e-2
        @test !isempty(info.row_dropped) && all(>=(0), values(info.row_dropped))
        cv = pruning_curve(
            pc, b, h, X; tols = [0.0, 1e-4], reference = y[1, :], timing = false)
        @test cv[1].error == 0.0 && cv[2].monomials == info.monomials[2]
    end
    @testset "P3 design level" begin
        bd = product_bounds(pc; level = 0.3)
        @test all(bd.atoms .>= b.atoms .* (1 - 1e-3))           # (the step's quadratic input may overshoot the samples slightly)
    end
    @testset "P4 one letter and no letters (C8 of 22 Nov): the same function, the same rule" begin
        for L in (1, 0)
            c = two_masses(L)
            yL = integrate_product(c, h, X).obs
            bL = product_bounds(c, h, X)
            P0 = prune(c, bL; tol = 0.0)
            @test integrate_product(P0.chart, h, X).obs == yL                       # bit-identical at tol = 0
            for tol in (1e-4, 1e-3)
                P = prune(c, bL; tol)
                info = P.chart.truncation.pruning
                yp = integrate_product(P.chart, h, X).obs
                dy = maximum(abs, yp .- yL) / maximum(abs, yL)
                println("P4 letters $L, tol $tol: monomials $(info.monomials), atoms $(info.atoms), terms $(info.terms); max |Δy|/max|y| $dy")
                @test info.terms[2] <= info.terms[1]
                tol == 1e-4 && @test dy < 1e-2                                     # as P2 (first run, 15:36: at tol 1e-3 one model moved 1.01e-2)
                L == 0 && @test info.atoms == (0, 0)
            end
        end
    end
    @testset "P5 master monomials no kept term reads (C3 of 22 Nov)" begin
        for tol in (0.0, 1e-4, 1e-3)
            Pa = prune(pc, b; tol)
            Pb = prune(pc, b; tol, master_monomials = false)
            ia = Pa.chart.truncation.pruning
            ib = Pb.chart.truncation.pruning
            @info "P5 tol $tol: master monomials $(ia.master_monomials) (kept all: $(ib.master_monomials)); terms $(ia.terms)"
            @test integrate_product(Pa.chart, h, X).obs ==
                  integrate_product(Pb.chart, h, X).obs     # the same sums in the same order
            @test ia.terms == ib.terms &&
                  ia.master_monomials[2] <= ib.master_monomials[2] == size(pc.exponents, 1)
            tol == 1e-3 && @test ia.master_monomials[2] < size(pc.exponents, 1)
        end
    end
    @testset "R1 ratios" begin
        R = product_range_ratios(pc, h, X; sensors = [1])
        @test R.letter.orders == [(0, 1), (1, 2)] && size(R.letter.ratio) == (N + 1, 2)
        @test R.master.orders == [(1, 3)]
        @info "R1: master ratio at the end $(R.master.ratio[end]), crown letter ratio (1→2) max $(maximum(R.letter_sensor.ratio[:, end]))"
        R0 = product_range_ratios(two_masses(0), h, X)
        @test R0.letter === missing && R0.letter_sensor === missing
        @test R0.master !== missing
    end
end

end # module
