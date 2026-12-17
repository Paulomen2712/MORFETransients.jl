module StatisticsTests

# (Fixture names differ in more than case: the oracle is written on a case-insensitive file system.)
# MORFETransients.ResponseStatistics's transforms and estimator against the Python prototype they were transcribed from (oracle
# fixtures written by that prototype): every quantity to 1e-10 relative to its largest entry.

using Test
using LinearAlgebra
using MORFETransients
const ST = MORFETransients.ResponseStatistics
const ORACLE = joinpath(@__DIR__, "oracle")
fixture(name) = read_convolution_fixture(joinpath(ORACLE, name))
rel(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
const TOL = 1e-10

@testset "Statistics — the transforms and the estimator, against the Python oracle" begin
    @testset "transforms" begin
        F = fixture("transforms")
        cx(name) = vec(F[name * "_re"]) .+ im .* vec(F[name * "_im"])
        @test rel(ST.dft(cx("in37")), cx("out37")) < TOL                       # Bluestein
        @test rel(ST.dft(cx("in64")), cx("out64")) < TOL                       # radix 2
        @test rel(ST.idft(ST.dft(cx("in37"))), cx("in37")) < TOL
        @test rel(ST.convolve(vec(F["a"]), vec(F["b"])), vec(F["ab"])) < TOL
        @test rel(ST.rdft(vec(F["rin50"]), 50), cx("rout50")) < TOL
    end
    @testset "estimator and its expectation" begin
        F = fixture("estimator")
        dt = F["dt"][1]
        nseg = Int(F["nseg"][1])
        ω, S = ST.welch_density(vec(F["y"]), dt, nseg)
        @test rel(ω, vec(F["omega"])) < TOL
        @test rel(S, vec(F["S"])) < TOL
        E = ST.expected_welch(vec(F["w_lines"]), vec(F["masses"]), dt, nseg)
        @test rel(E, vec(F["expected"])) < TOL
        # the metric on a toy
        @test ST.band_error(1.1 .* S, S, ω, ω[end]) ≈ 0.1
    end
end

end # module
