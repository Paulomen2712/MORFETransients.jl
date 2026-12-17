# The FEM gates of MORFETransients — the tests that need MORFEFerrite and a real mesh.
#
#     FEM_GATES=1 julia --project=examples test/FEM/runtests.jl
#     FEM_GATES=1 GROUP=fem julia --project=examples test/runtests.jl
#
# They are skipped unless `FEM_GATES=1`, because the package test environment
# (`test/Project.toml`) does not carry the Ferrite stack and a gate that costs minutes of
# assembly does not belong in every `Pkg.test()`. Run them under the shared `examples/`
# environment, which does carry it. Included by `test/runtests.jl` (group `fem`) and by
# `test/examples/runtests.jl`. The gates: the T28 replay gate (element-major FEM replay ≡ dense assembly, scored against
# `golden/R_coefficients_ex01_stochastic_t28.csv`) and the full-order cost smoke
# (`stochastic_fom_smoke.jl`, a script, not a test).
using Test

@testset "FEM gates" begin
    if get(ENV, "FEM_GATES", "0") == "1"
        @testset "T28: element-major replay ≡ dense assembly, against the golden record" begin
            sandbox = Module(:T28Gate)
            Core.eval(sandbox, :(include(path) = Base.include($sandbox, path)))
            Base.include(sandbox, joinpath(@__DIR__, "t28_fem_replay_gate.jl"))
            @test Core.eval(sandbox, :T28_PASSED)
        end
    else
        @info "FEM gates skipped (set FEM_GATES=1 and run under --project=examples to run T28)"
    end
end
