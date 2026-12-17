# reduced_model.jl (car): the words models of Section 6.2 (Car suspension on a rough road) (Figure 6.3, fig:E-car-letters),
# Chapter 4's parametrisation with the road's load letters, built by the package (Chapter 5): master the body pair, kernel the
# wheel-hop pair, master order p = 7, joint order q = 5, and 0 (the load projected) to 5 load letters per word.
#
#   SPECS: (name, kernel choice, letters);  build_models(ops, master, hop) -> Vector of the six built models, in SPECS' order
const P_ORDER = 7;
const Q_DEGREE = 5
SPECS = [("load projected", :none, 1), ("words, one letter", :hop, 1),
    ("words, two letters", :hop, 2), ("words, three letters", :hop, 3),
    ("words, four letters", :hop, 4), ("words, five letters", :hop, 5)]

function build_models(ops, master, hop)
    models = Any[]
    for (nm, k, L) in SPECS
        ker = k == :hop ? [hop] : SpectralPair[]
        tc = @elapsed c = product_parametrisation_count(
            ops, master, ker; joint_order = Q_DEGREE,
            master_order = P_ORDER, max_load_letters = L)
        say(@sprintf("%-22s dry count %.1f s: %d elements, %d particular, %d atoms",
            nm, tc, c.elements, c.particular, c.atoms))
        tb = @elapsed pc = parametrise(ops, master, ker; master_order = P_ORDER,
            joint_order = Q_DEGREE, max_load_letters = L)
        say(@sprintf("   build %.1f s, %d convolutions; max RSS %.2f GB",
            tb, length(pc.rates), Sys.maxrss() / 2^30))
        push!(models, pc)
    end
    return models
end
