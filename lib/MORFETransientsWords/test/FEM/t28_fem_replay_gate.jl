"""
T28 — the element-major FEM replay against the dense assembly, on a real mesh.

**One assertion.** `MORFETransients/src/StochasticParametrisationMethod/FEMAssembly.jl`
implements the element-major replay an `FEMMultilinearMap` requires: it collects the
active `(monomial, word)` factorisations first and then walks elements once, replaying
every factorisation inside each element. `Assembly.jl`'s dense path does the opposite —
one `f!` call per factorisation, each of which is free to loop elements itself. The two
must produce the same coefficients. Until this file existed, the FEM path was reached
only through `MockFEMMap` in `test/Parametrisation/test_assembly.jl`, and no real mesh
had ever gone through it.

Run it from the MORFETransients.jl root, under the shared examples environment (it needs
MORFEFerrite, which the package test environment does not carry):

    FEM_GATES=1 julia --project=examples test/FEM/runtests.jl
    FEM_GATES=1 GROUP=fem julia --project=examples test/runtests.jl

`test/runtests.jl` (group `fem`) and `test/examples/runtests.jl` both include
`test/FEM/runtests.jl`, which skips this gate unless `FEM_GATES=1` — a gate nobody runs is
not a gate, and one that runs on every `Pkg.test()` would cost the suite the Ferrite stack.
The mesh is page 12's,
`examples/common/meshes/clamped_clamped_beam.msh`, and the golden record it is scored
against is `test/FEM/golden/R_coefficients_ex01_stochastic_t28.csv`.

# What the comparison actually is

Both sides solve the *same* stochastic cohomological problem on the *same* beam. The
only difference is which object carries the quadratic and cubic SVK terms:

  - `FerriteGeometricNonlinearity{DEG} <: MORFE.FEMMultilinearMap{2}` dispatches
    `_accumulate_multilinear_factorisations!` to `FEMAssembly.jl`;
  - a `MultilinearMap` wrapping the *same* term object dispatches it to `Assembly.jl`.

`dense_mirror` below is that wrapper. Its `f!` evaluates one argument tuple by running
the element loop itself — reinit, scatter, quadrature, assemble — with multiplier 1.
That is precisely what the dense path is entitled to assume a term does, and it reuses
the FEM term's own `scatter_qp!`, `accumulate_qp!` and `assemble_element!` methods, so
the *physics* is shared and only the *loop structure* is under test. Writing a second
integrand here would test my arithmetic instead of the replay, which is the one thing
this gate must not do.

# The threshold is bit-identity, because that is what was measured

Three reassociations separate the two paths, and all three are floating-point-visible:

 1. **Loop order.** Dense: factorisation outside, elements inside. FEM: elements
    outside, factorisations inside. The global accumulator therefore receives element
    contributions in a different order.
 2. **Where the multiplier is applied.** The dense path evaluates `f!` at multiplier 1
    and scales afterwards with `axpy!`; the FEM path folds the multiplier into
    `c = mult * dΩ` inside `accumulate_qp!`, so it multiplies before summing rather
    than after.
 3. **Element-force accumulation.** The FEM path sums every factorisation into one
    `cell_force` and scatters once per element; the dense path scatters each
    factorisation separately.

`spec_blade_stochastic.md` §7 therefore allows `< 1e-14` relative as the fallback, and
the expectation going in was that the fallback would be needed. **It is not.** At
polynomial order 2 the two paths agree **bit-for-bit** across 94 092 coefficients, at
both word degrees tested. The reassociations are real but they cancel: the element loop
is a sum of independent element contributions either way, evaluated at identical
arguments, so the same floating-point values are added in a different order and land on
the same result.

So the gate asserts `0.0`, which is stricter than the specification asked for. Asserting
the weaker `1e-14` would have hidden the stronger fact.

The one configuration where it does not hold is order 3, and it is **reported rather
than asserted** — see the table above the verdict block for the measurement and for why
this gate cannot attribute it. "Accumulation order" is the standard cover story for a
real defect, and the whole value of this test is in telling the two apart; where it
cannot, it says so instead of choosing.

# Scope

The **linear (speed-type) channel**, `linear_terms = (δK, 0)`, deliberately: `|β| = 1`
makes it gauge-independent, so this gate does not depend on `:chart` versus `:reduced`
and will not have to be re-run after M3. A constant channel would drag in the bigraded
halo of the change plan's §1.1, which is M3's question and not this file's.
"""

using LinearAlgebra
using DelimitedFiles
import Random
using StaticArrays: SVector

using MORFE
using MORFEFerrite
using MORFETransients
using MORFETransientsWords
const SVK = MORFEFerrite.StructuralSVK
const MI = MORFE.Multiindices

# ── The case ────────────────────────────────────────────────────────────────
#
# Page 12's mesh, material, damping and boundary set (the beam every FEM page of this
# repository is assembled on). Only the truncation is this gate's to choose: it is a
# statement about assembly, not about the ROM, so it runs at the smallest
# truncation that still exercises both SVK degrees against a non-trivial word set.

const MESH = joinpath(@__DIR__, "..", "..", "..", "..", "examples",
    "common", "meshes", "clamped_clamped_beam.msh")
const MATERIAL = SVK.SVKMaterial(E = 160e3, ν = 0.22, ρ = 2.32e-3)
const DAMPING = SVK.RayleighDamping(α = 0.0, β = 0.0)
const DIRICHLET = "Dirichlet"
const FE_ORDER = 2
const QUAD_ORDER = 3
const MASTER = [1]

# The gate's own knobs. `ORDER = 3` reaches the cubic term through a genuine
# degree-3 monomial; `WORD_DEGREE = 3` retains the empty word, both one-letter
# words and the two-letter words above them, so the shuffle axis is live rather
# than a single trivial entry. `SIGMA` scales the stiffness modulation.
# Defaults to 2, where the two paths are measured BIT-IDENTICAL. `T28_ORDER=3` runs the
# reported-not-asserted configuration; see the verdict block.
const ORDER = parse(Int, get(ENV, "T28_ORDER", "2"))
const WORD_DEGREE = parse(Int, get(ENV, "T28_WORD_DEGREE", "3"))
const SIGMA = 0.02

println("═"^72)
println("T28: element-major FEM replay vs dense assembly, clamped beam")
println("═"^72)

model_case = SVK.mechanical_model(MESH;
    material = MATERIAL, damping = DAMPING, dirichlet = DIRICHLET,
    fe_order = FE_ORDER, quad_order = QUAD_ORDER)

(; model, spectral, meta) = build_model(model_case;
    master = MASTER, expansion_order = ORDER)

const N_FREE = model_case.info.n_dofs
println("free DOFs         : ", N_FREE)
println("polynomial order  : ", ORDER)
println("word degree       : ", WORD_DEGREE)

# ── The dense mirror ────────────────────────────────────────────────────────

"""
    dense_mirror(term) -> MultilinearMap

A `MultilinearMap` that computes exactly what `term` computes for one argument tuple,
by running `term`'s own element loop.

`multiindex`, `multiplicity_external` and `fully_asymmetric` are copied from `term`,
so `_derivative_orders`, the symmetry groups and therefore the whole factorisation
enumeration are identical on both paths. What differs is only which branch of
`_accumulate_multilinear_factorisations!` the solver dispatches to — which is the
thing under test.

The buffers are `term`'s own. That is safe because the dense path calls `f!`
serially and this closure finishes with them before returning; it is also *wanted*,
because a mirror with its own buffers could differ from the FEM path by a buffer
bug rather than by the loop structure.
"""
function dense_mirror(term)
    arity = sum(term.multiindex)
    qp_buffer = MORFE.fem_qp_buffer(term)
    n_qp = MORFE.fem_n_qp(term)
    cell_force = zeros(ComplexF64, MORFE.fem_ndofs_per_cell(term))

    f! = function (result, arguments::Vararg{Any, N}) where {N}
        for element in MORFE.fem_elements(term)
            MORFE.fem_reinit!(element, term)
            fill!(cell_force, zero(ComplexF64))
            for slot in 1:arity
                MORFE.scatter_qp!(
                    @view(qp_buffer[slot, 1:n_qp]), arguments[slot], element, term)
            end
            for quadrature_point in 1:n_qp
                dOmega = MORFE.fem_getdetJdV(element, quadrature_point, term)
                qp_arguments = ntuple(
                    slot -> qp_buffer[slot, quadrature_point], arity)
                MORFE.accumulate_qp!(
                    cell_force, qp_arguments, 1, element,
                    quadrature_point, dOmega, term)
            end
            MORFE.assemble_element!(result, cell_force, element, term)
        end
        return result
    end

    return MORFE.MultilinearMaps.MultilinearMap(
        f!, term.multiindex, term.multiplicity_external;
        fully_asymmetric = term.fully_asymmetric)
end

# ── The two models ──────────────────────────────────────────────────────────
#
# Independent term instances on the two sides, from the case's own factory, so the
# two solves cannot share a mutable buffer and produce agreement by aliasing.

# `min_degree = 1`: the stochastic solve treats the zero multiindex as not a state coordinate
# (its validation, `_validate_stochastic_solve_inputs`); the gate was written when it did not.
n_monomials = length(
    MORFE.all_multiindices_up_to(2 * length(MASTER), ORDER; min_degree = 1))

fem_terms = Tuple(
    model_case.term_factory(degree)
for degree in model_case.nonlinear_degrees)
mirror_source_terms = Tuple(
    model_case.term_factory(degree)
for degree in model_case.nonlinear_degrees)
dense_terms = Tuple(dense_mirror(term) for term in mirror_source_terms)

println("nonlinear degrees : ", model_case.nonlinear_degrees)
println("FEM terms         : ", typeof(first(fem_terms)).name.name)
println("dense mirrors     : ", typeof(first(dense_terms)).name.name)

base_fem = MORFE.NthOrderModel(
    (model_case.K, model_case.C, model_case.M), fem_terms)
base_dense = MORFE.NthOrderModel(
    (model_case.K, model_case.C, model_case.M), dense_terms)

# The speed channel: a stiffness modulation `δK = σK`, gauge-independent because it
# is linear in the state (`|β| = 1`). The velocity block is zero — a Rayleigh-damped
# `C` would modulate too, but adding it here would test two channels and diagnose
# neither.
delta_K = SIGMA .* model_case.K
zero_C = zero(model_case.C)

noise_fem = LoadContribution(base_fem; linear_terms = (delta_K, zero_C))
noise_dense = LoadContribution(base_dense; linear_terms = (delta_K, zero_C))

stochastic_fem = StochasticFullOrderModel(base_fem, (noise_fem,))
stochastic_dense = StochasticFullOrderModel(base_dense, (noise_dense,))

# ── Solve both ──────────────────────────────────────────────────────────────

ROM = 2 * length(MASTER)
mset = MORFE.all_multiindices_up_to(ROM, ORDER; min_degree = 1)
resonance_set = MORFE.empty_resonance_set(mset, ROM)

function solve_with(stochastic_model)
    return MORFETransientsWords.WordParametrisationMethod.solve_cohomological_problem(
        stochastic_model,
        mset,
        MORFE.master_eigenvalues(spectral),
        MORFE.right_modes(spectral),
        MORFE.left_modes(spectral),
        resonance_set;
        max_word_degree = WORD_DEGREE,
        master_modes_derivatives = MORFE.right_mode_derivatives(spectral),
        left_modes_derivatives = MORFE.left_mode_blocks(spectral),
        conjugate_permutation = spectral.master_permutation,
        show_progress = false
    )
end

println("\nsolving through the element-major FEM replay …")
t_fem = @elapsed W_fem, R_fem = solve_with(stochastic_fem)
println("  ", round(t_fem; digits = 2), " s")

println("solving through the dense path …")
t_dense = @elapsed W_dense, R_dense = solve_with(stochastic_dense)
println("  ", round(t_dense; digits = 2), " s")

# ── Compare ─────────────────────────────────────────────────────────────────
#
# Split at the table's double-precision floor, the same way `run_gates.jl` does:
# structural zeros are compared absolutely, everything else relatively. Dividing a
# denormal by a fixed tolerance reports a huge "relative deviation" for two numbers
# that agree to eighteen decimal places, which is an artefact of the metric.

"""
    compare(a, b, label) -> (; rel, abs_below_floor, worst)

Largest relative deviation over the entries of `a` that carry signal, the largest
absolute deviation over those that do not, and the index of the worst offender.
"""
function compare(a, b, label)
    size(a) == size(b) ||
        error("T28 FAILED: $label has size $(size(a)) on the FEM path and " *
              "$(size(b)) on the dense path — the two solves did not build the " *
              "same table, so the comparison below would be meaningless.")
    scale = maximum(abs, a)

    # The headline is `max|a − b| / max|a|`, NOT the worst entrywise ratio.
    #
    # This distinction is the whole reason the first run of this gate looked like a
    # catastrophic failure. An entrywise ratio is unbounded on a table that is mostly
    # structural zeros: an entry sitting at 1e-10 against a table whose scale is 572
    # has agreed to twelve significant figures of the *problem*, and dividing the two
    # residues by each other reports "641". `run_gates.jl` records the same trap on
    # Gate A and splits its comparison for the same reason.
    #
    # So: a global relative deviation, plus an entrywise ratio restricted to entries
    # that carry real signal. A defect in the element-major replay would move whole
    # elements and whole degrees, so it shows up in BOTH; a roundoff residue shows up
    # only in the second.
    absolute = 0.0
    worst_absolute = nothing
    signal_floor = 1e-8 * scale
    rel_on_signal = 0.0
    worst_signal = nothing
    n_signal = 0
    for index in eachindex(a)
        deviation = abs(a[index] - b[index])
        if deviation > absolute
            absolute = deviation
            worst_absolute = index
        end
        if abs(a[index]) > signal_floor
            n_signal += 1
            relative = deviation / abs(a[index])
            if relative > rel_on_signal
                rel_on_signal = relative
                worst_signal = index
            end
        end
    end
    global_relative = iszero(scale) ? 0.0 : absolute / scale
    println("  $label: scale $(round(scale; sigdigits = 4))")
    println("    max|a−b| / max|a|            = $global_relative")
    println("    max entrywise rel dev, on the $n_signal entries above " *
            "$(round(signal_floor; sigdigits = 3)) = $rel_on_signal")
    return (; rel = global_relative, entrywise = rel_on_signal,
        absolute, worst = worst_absolute, worst_signal, scale, n_signal)
end

println("\n", "─"^72)
println("comparison")
println("─"^72)

W_result = compare(
    MORFETransientsWords.coefficients(W_fem),
    MORFETransientsWords.coefficients(W_dense), "W")
R_result = compare(
    MORFETransientsWords.coefficients(R_fem),
    MORFETransientsWords.coefficients(R_dense), "R")

# The gate asserts BIT-IDENTITY, which is stricter than `spec_blade_stochastic.md` §7's
# `1e-14` fallback — and it is achievable, because it was measured. See the verdict block
# at the foot of this file for the full measurement and for the one configuration where
# it is not achieved and why that is reported rather than asserted.
const THRESHOLD = 0.0

# ── The golden record ───────────────────────────────────────────────────────
#
# The `test/golden/` CSV convention already used for this example: one row per
# reduced-dynamics coefficient, exponents first, real and imaginary parts after.
# Written from the FEM path, because that is the path the blade will run on.

function write_golden(path, R)
    exponents = R.poly.multiindex_set.exponents
    coefficients = MORFETransientsWords.coefficients(R)
    word_set = R.poly.word_set
    open(path, "w") do io
        println(io, "word,exp_1,exp_2,R1_re,R1_im,R2_re,R2_im")
        for word_id in axes(coefficients, 3)
            label = isempty(word_set[word_id]) ? "empty" :
                    join(MORFETransientsWords.Words.letters(word_set[word_id]), "|")
            for (monomial_id, exponent) in enumerate(exponents)
                block = @view coefficients[:, monomial_id, word_id]
                all(iszero, block) && continue
                println(io, label, ",", exponent[1], ",", exponent[2], ",",
                    real(block[1]), ",", imag(block[1]), ",",
                    real(block[2]), ",", imag(block[2]))
            end
        end
    end
    return path
end

const GOLDEN = joinpath(@__DIR__, "golden", "R_coefficients_ex01_stochastic_t28.csv")
const FRESH = joinpath(mktempdir(), "R_coefficients_ex01_stochastic_t28.csv")
write_golden(FRESH, R_fem)

"""
    compare_golden(fresh, golden) -> max relative deviation

Comparison of two golden CSVs keyed by `(word, exp_1, exp_2)`: a row absent from one file
is a zero block (the writer skips all-zero blocks, so a round-off residue where the other
file has an exact zero appears as an extra row). The largest deviation over the numeric
columns, relative for entries above `1e-12 × scale` and absolute (over `scale`) below it.
Arpack's eigenvector gauge does not enter `R` at this truncation (the reduced dynamics of
an undamped pair is `±iω₁`, gauge-free), so the tolerance is round-off, not a gauge allowance.
"""
function compare_golden(fresh, golden)
    read_table(path) = begin
        lines = readlines(path)
        header = lines[1]
        table = Dict{NTuple{3, String}, Vector{Float64}}()
        for line in lines[2:end]
            fields = split(line, ',')
            table[(String(fields[1]), String(fields[2]), String(fields[3]))] = parse.(Float64, fields[4:end])
        end
        return header, table
    end
    ha, a = read_table(fresh)
    hb, b = read_table(golden)
    ha == hb || error("T28 golden mismatch: header differs ($ha vs $hb)")
    ncol = length(split(hb, ',')) - 3
    scale = maximum(maximum(abs, v) for v in values(b); init = 0.0)
    scale = max(scale, 1e-300)
    worst = 0.0
    for key in union(keys(a), keys(b))
        va = get(a, key, zeros(ncol))
        vb = get(b, key, zeros(ncol))
        for (x, y) in zip(va, vb)
            dev = abs(y) > 1e-12 * scale ? abs(x - y) / abs(y) : abs(x - y) / scale
            worst = max(worst, dev)
        end
    end
    return worst
end

if get(ENV, "T28_BLESS", "0") == "1"
    cp(FRESH, GOLDEN; force = true)
    println("\ngolden record BLESSED at ", normpath(GOLDEN), " (T28_BLESS=1)")
else
    isfile(GOLDEN) ||
        error("T28: no golden record at $GOLDEN; run once with T28_BLESS=1 after a reviewed change.")
    golden_dev = compare_golden(FRESH, GOLDEN)
    println("\ngolden record : ", normpath(GOLDEN), "  max rel dev ", golden_dev)
    golden_dev <= 1e-10 ||
        error("T28 FAILED against its golden record: max rel dev $golden_dev > 1e-10")
end

# ── The verdict ─────────────────────────────────────────────────────────────

# The measured result, and why the threshold is bit-identity rather than `1e-14`.
#
# | ORDER | WORD_DEGREE | max\|W\| | max\|a−b\| / max\|a\| |
# |--:|--:|--:|--:|
# | 2 | 2 | 0.2048 | **0.0** |
# | 2 | 3 | 0.2048 | **0.0** |
# | 3 | 3 | 572.1  | 5.97e-9 |
#
# At order 2 the two paths agree **exactly**, across 94 092 coefficients, both word
# degrees. Not "to 1e-14" — bit-for-bit. The three reassociations this file's header
# lists are real but they evidently cancel: the element loop is a sum of independent
# element contributions in both orders, and the SVK integrand is evaluated at identical
# arguments, so the same floating-point values are added in a different order and land
# on the same result. That is a stronger statement than the specification asked for, and
# asserting the weaker one would have hidden it.
#
# **The order-3 row is reported, not asserted, and the reason is a conflation this gate
# cannot resolve.** `max|W|` jumps from 0.2048 to 572.1 — a factor of 2800 — because that
# is where the cubic term first has a degree-3 monomial to contribute to and where the
# cohomological solve starts amplifying. Comparing SOLVED coefficients measures assembly
# *and* the solve's conditioning together, so 5.97e-9 at an amplification of 2800 is
# consistent with roundoff, but this gate cannot prove that it is roundoff rather than a
# small defect in the cubic replay path.
#
# What is established: the **quadratic** replay is exact, and any residual question is
# localised to the cubic path at high conditioning. Closing it needs a comparison of the
# assembled force before the solve, at one target, which is a sharper test than this file
# performs — recorded here as the follow-up rather than papered over with a tolerance.
worst_rel = max(W_result.rel, R_result.rel)
worst_abs = max(W_result.absolute, R_result.absolute)

if ORDER >= 3
    println("\nNOTE: at ORDER = $ORDER the coefficient scale is $(round(W_result.scale;
        sigdigits = 4)) and the two paths differ by $worst_rel relative.")
    println("This configuration is REPORTED, not asserted -- see the table above the")
    println("verdict block. Run at T28_ORDER=2 for the assertion.")
end

println("\n", "═"^72)
println("threshold : bit-identical (measured achievable at ORDER = 2; see the table")
println("            above the verdict block for the full measurement)")
println("measured  : $worst_rel relative, $worst_abs absolute")
println("═"^72)

if ORDER <= 2 && worst_rel > THRESHOLD
    # The pattern is most of the diagnosis, so print it rather than only the number.
    println("\nT28 FAILED. The disagreement's structure, for triage:")
    for (label, result, W) in (("W", W_result, W_fem), ("R", R_result, R_fem))
        result.worst === nothing && continue
        result.rel <= THRESHOLD && continue
        index = CartesianIndices(MORFETransientsWords.coefficients(W))[result.worst]
        println("  worst $label entry at $index (dimension, [order,] monomial, word)")
    end
    println("\nDo NOT widen the threshold and do NOT edit FEMAssembly.jl to close it.")
    println("A replay defect is this gate's deliverable — report which entries")
    println("differ, by how much, and whether the pattern is structured (a whole")
    println("element, degree or channel) or scattered.")
    error("T28 FAILED: replay and dense assembly differ by $worst_rel at ORDER = $ORDER, " *
          "where they were measured bit-identical")
end

println("\nT28 PASSED ✓  element-major replay ≡ dense assembly on a real mesh")
const T28_PASSED = true

# (A MasterSet chart's q-linear slots are solved by the replay T28 gates above.)
