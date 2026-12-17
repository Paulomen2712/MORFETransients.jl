# chain_blocks.jl (chains): the size of the coefficients on the chain of six masses (an example "The size of the coefficients on the
# chain" and Figure chain_blocks of an earlier draft, not in the thesis): the parametrisation of the heavy-master chain (masters the
# lowest pair, the five others kept with their convolutions; master order 5, joint degree 5, two load letters) and the package's
# block_sizes: per block (degree of the master monomial, load letters) the number of terms and the 2-norm of the coefficients in
# the normalised word basis, for the tip readout (sensor row 6) and the reduced dynamics (master row 1).
# The chain and the build are those of chain_six.jl (chain_matrices and the parametrise call, copied); the stored table
# beside the figure is thesis/figures/appD/src/chain_blocks.csv.
#
#   main(; out = joinpath(@__DIR__, "out", "blocks"))   writes <out>/chain_blocks.csv (the stored table's columns, every block)
#
# From Git Bash: julia --project="$EX" chain_blocks.jl          (under a minute)
using MORFETransients, LinearAlgebra, SparseArrays, Printf
using MORFETransients.OnlineIntegration: block_sizes

const CB = (n = 6, Mh = 5.0, m = 1.0, kc = 20.0, α = 0.005, β = 0.06)
function chain_matrices()                                       # chain_six.jl's, unchanged
    n = CB.n
    m = vcat(CB.Mh, fill(CB.m, n - 1))
    kg = vcat(1.5 * CB.Mh, zeros(n - 1))
    K = zeros(n, n)
    for i in 1:n
        K[i, i] += kg[i]
        i < n && (K[i, i] += CB.kc; K[i + 1, i + 1] += CB.kc;
            K[i, i + 1] -= CB.kc; K[i + 1, i] -= CB.kc)
    end
    M = diagm(m)
    C = CB.α .* M .+ CB.β .* K
    return M, C, K, 0.5 * kg[1]
end

function main(; out = joinpath(@__DIR__, "out", "blocks"))
    LinearAlgebra.BLAS.set_num_threads(1)
    M, C, K, κ3 = chain_matrices()
    n = CB.n
    g = zeros(n)
    g[n] = 1.0
    f2(u, v) = zeros(ComplexF64, n)
    f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = κ3 * u[1] * v[1] * w[1]; y)
    ops = SparseModelOperators(sparse(M), sparse(C), sparse(K); force2 = f2, force3 = f3,
        load = g, sensors = Matrix{Float64}(I, n, n))
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    master = spectral_pair(ops, Φ[:, 1])
    kernel = [spectral_pair(ops, Φ[:, j]) for j in 2:n]
    pc = parametrise(
        ops, master, kernel; master_order = 5, joint_order = 5, max_load_letters = 2)
    @printf("parametrisation p = q = 5, two load letters: %d convolutions, %d plan monomials, %d master monomials (stored 150, 506, 21)\n",
        length(pc.rates), length(pc.mono_parent), size(pc.exponents, 1))
    bs = block_sizes(pc)
    rows = [b
            for b in bs
            if (b.part == :sensor && b.row == n) || (b.part == :master && b.row == 1)]
    sort!(rows; by = b -> (b.part == :sensor ? 0 : 1, b.letters, b.degree))
    mkpath(out)
    open(joinpath(out, "chain_blocks.csv"), "w") do io
        @printf(io,
            "# six-mass chain, word parametrisation (master order 5, letter order 2, %d factors): per block (degree of the master monomial, letters) the number of terms and the 2-norm of its coefficients in the normalised word basis, for the tip readout (sensor row 6) and the reduced dynamics (master row 1); chain_blocks.jl (block_sizes of MORFETransients.jl)\n",
            length(pc.rates))
        println(io, "part,row,degree,letters,terms,coefficient_norm")
        for b in rows
            @printf(io,
                "%s,%d,%d,%d,%d,%.6g\n", b.part, b.row, b.degree, b.letters, b.terms,
                b.coefficient)
        end
    end
    for b in rows
        @printf("%-6s %d  degree %d  letters %d  %5d terms  %.6g\n",
            b.part, b.row, b.degree, b.letters, b.terms, b.coefficient)
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
