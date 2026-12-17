# Submodule aliases shared by every stochastic test file, and the two set lookups
# that were otherwise repeated verbatim in each of them.
#
# The aliases split across two packages: `MI`, `FOM`, `MLM`, `MLT` and `RES` name
# deterministic MORFE modules, the rest name this package's. A test that reaches for
# the wrong one gets an `UndefVarError` at the alias, not a confusing method error
# several frames in.

# MORFE's module aliases, `SFOM`, `brownian_matrix` and `scalar_term` are the core's test preamble.
include(joinpath(@__DIR__, "..", "..", "..", "test", "CorePreamble.jl"))

const WD = MORFETransientsWords.Words
const SP = MORFETransientsWords.StratonovichPolynomials
const DP = MORFETransients.Drivers
const SPM = MORFETransientsWords.WordParametrisationMethod
const SIE = MORFETransientsWords.WordValidation

# The package's internals the tests call by name: not exported (no page uses them), imported here.
using MORFETransientsWords: time_word, time_letter_count, foreach_child, word_ids_at_degree,
                            truncation_boundary, truncation_boundary_report,
                            iterated_stratonovich_integrals!, straight_segment_signature!,
                            window_signatures!, joint_truncation, master_set_gauge,
                            is_input_admissible, MasterModes, master_modes, unit_signature!,
                            linear_drift, integrate_reduced!, reconstruct_trajectory!,
                            stream_trajectory, stream_trajectory!,
                            integrate_reduced_trajectory, integrate_reduced_trajectory!,
                            restrict_rows, zero_cross_terms, EvaluationStrategy

# The word-aware lower-order coupling transport. It used to sit in MORFE's
# `LowerOrderCouplings` beside its deterministic counterpart; here it is one file of
# the solver module, so both names resolve to the same place.
const LOC = MORFETransientsWords.WordParametrisationMethod

# Set lookups, asserted non-`nothing`. Both were repeated verbatim across the
# stochastic test files; a test that asks for a word or monomial it did not put
# in the set is a broken test, so the `::Int` is the assertion.
word_id(word_set, word) = WD.find_in_set(word_set, word)::Int
monomial_id(mset, exponent) = MI.find_in_set(mset, exponent)::Int

# The two coefficient views. `W` is `(coordinate, order, monomial, word)` and `R` is
# `(coordinate, monomial, word)`; the views exist so a test says which slot it means
# rather than counting colons. They were defined verbatim in four files, once under a
# second pair of names, which is how the same slice acquired two spellings.
w_coefficient(W, monomial, word) = @view coefficients(W)[:, :, monomial, word]
r_coefficient(R, monomial, word) = @view coefficients(R)[:, monomial, word]

# A reproducible Brownian increment matrix in the `(channels, steps)` layout every entry
# point in the package uses: row 1 is `dt`, row 2 is noise letter 1. Three test files held
# this body verbatim under two names and two different defaults, so a call that named no
# seed meant seed 4 in two of them and seed 7 in the third. One definition, one default,
# and the file that used to inherit 7 now says so at the call site.

# A scalar multilinear term of the given arity, `res[1] += c * a[1] * ... `.
#
# Three test files held this verbatim, one of them under a second name. It is the smallest
# thing that gives a scalar model a genuine nonlinearity, which is why every fixture that
# needs one needed this.

"""
    coupled_solution(; lambda, sigma, quadratic, cubic, noise_quadratic,
                     max_word_degree, order) -> NamedTuple

A scalar model with a **genuine degree-2 → degree-3 coupling** and a quadratic noise
channel, solved.

This is the fixture the coupling hierarchy is actually exercised on: an additive model has
no degree coupling at all, so its forcing is constant, its step is exact in `dt`, and a
convergence order measured on it reports whatever the noise floor allows and means nothing.

**Three test files carried this, and the copies had drifted** — one defaulted
`max_word_degree` to 10 and another to 8, one named the term helper with a leading
underscore and another without, and the returned NamedTuples differed in which fields they
carried. None of that was deliberate and all of it was invisible until the three were read
side by side. Callers that want a different truncation pass one; the default is the deeper
of the two, because a fixture that silently truncates further than its caller expects is the
failure mode that was live here.
"""
function coupled_solution(;
        lambda = -0.7, sigma = 0.25, quadratic = 0.9, cubic = -0.4,
        noise_quadratic = 0.5, max_word_degree = 10, order = 4)
    B0 = fill(ComplexF64(-lambda), 1, 1)
    B1 = Matrix{ComplexF64}(reshape([1.0], 1, 1))
    base = NthOrderModel(
        (B0, B1), (scalar_term(quadratic, 2), scalar_term(cubic, 3)))
    noise = LoadContribution(base;
        linear_terms = (fill(ComplexF64(sigma), 1, 1),),
        nonlinear_terms = (scalar_term(noise_quadratic, 2),))
    model = StochasticFullOrderModel(base, (noise,))
    mset = all_multiindices_up_to(1, order; min_degree = 1)
    W, R = solve_cohomological_problem(
        model, mset, SVector{1, ComplexF64}(lambda),
        reshape(ComplexF64[1], 1, 1), reshape(ComplexF64[1], 1, 1),
        empty_resonance_set(mset, 1); max_word_degree, show_progress = false)
    return (; model, W, R, mset, lambda, sigma)
end

"""
    ou_solution(; lambda, sigma, multiplicative, flag_resonance, max_word_degree, order)
        -> NamedTuple

The scalar Ornstein–Uhlenbeck fixture, solved, in either of its two channel kinds.

`multiplicative = false` is the additive case, where the field is `σ` through the frozen
external coordinate and the model carries `LOAD_SCALE_SYSTEM`; `true` is the multiplicative
one, where the field is `σz` and there is no external system at all. **They differ in
`NVAR`** — 2 against 1 — so a caller building a `z0` must read it off the solution rather
than assume.

`flag_resonance` sets the flag on the channel's own monomial, which is what decides whether
the noise lands in `R` or in `W`. It is the smallest object on which that question can be
asked.

**Two test files carried this and one was a strict branch of the other**: the additive-only
copy was this function with `multiplicative` fixed at `false`, `flag_resonance` fixed at
`false` and `order` hard-coded. One definition, both callers.
"""
function ou_solution(;
        lambda = -0.5,
        sigma = 0.3,
        multiplicative = false,
        flag_resonance = false,
        max_word_degree = 8,
        order = 3
)
    B0 = fill(ComplexF64(-lambda), 1, 1)
    B1 = Matrix{ComplexF64}(reshape([1.0], 1, 1))
    base = multiplicative ? NthOrderModel((B0, B1)) :
           linear_model((B0, B1), LOAD_SCALE_SYSTEM)
    noise = multiplicative ?
            LoadContribution(base; linear_terms = (fill(ComplexF64(sigma), 1, 1),)) :
            LoadContribution(base; nonlinear_terms = (
        load_scale_channel(ComplexF64[sigma]),))
    model = StochasticFullOrderModel(base, (noise,))
    mset = all_multiindices_up_to(multiplicative ? 1 : 2, order; min_degree = 1)
    resonance_set = multiplicative ? empty_resonance_set(mset, 1) :
                    resonance_set_from_complex_normal_form_style(
        mset, ComplexF64[lambda], 1.0e-12;
        external_eigenvalues = ComplexF64[0])
    if flag_resonance
        exponent = multiplicative ? SVector(1) : SVector(0, 1)
        RES.set_resonance!(resonance_set, 1, monomial_id(mset, exponent), true)
    end
    W, R = solve_cohomological_problem(
        model, mset, SVector{1, ComplexF64}(lambda),
        reshape(ComplexF64[1], 1, 1), reshape(ComplexF64[1], 1, 1), resonance_set;
        max_word_degree, show_progress = false)
    return (; model, W, R, lambda, sigma, mset)
end

"""
    apply_gauge!(resonances, sigma_monomial, gauge) -> resonances

Set the noise-scale resonance flag according to `gauge`, and **reject anything that is
neither gauge**.

Four reference files each carried this, and each dispatched on `gauge === :projected` alone
— so a typo, or the retired `:reduced`, silently produced the *absorbed* solve. That is the
worst shape a defect can have: a correct answer to a question nobody asked, with nothing
downstream looking wrong.

The models those four files build stay duplicated **by decision** — a reference test sharing
its fixture with the page it checks costs the independence that makes it a check. The gauge
*mechanism* is not part of that: it is package semantics, it is identical in all four, and
drift in it is a wrong number rather than a different model.
"""
function apply_gauge!(resonances, sigma_monomial::Integer, gauge::Symbol)
    gauge in (:absorbed, :projected) || throw(ArgumentError(
        "`gauge` is $gauge; it must be `:absorbed` or `:projected`. Dispatching on " *
        "`=== :projected` alone would silently give the absorbed solve for anything " *
        "else, which is a correct answer to a different question."))
    gauge === :projected && (resonances.inner_resonances[:, sigma_monomial] .= true)
    return resonances
end

"""
    caps_from_anchors(mset, default_cap, anchors) -> Vector{Int}

The per-monomial cap vector `word_degree_caps` takes, from the sparse anchors keyed by
monomial degree the tests were written with (a non-increasing step function: degrees before
the first anchor use its cap, later degrees carry the preceding one). The solver has no
resolver of this form; the tests keep their fixtures by
resolving here. `nothing` and an empty dictionary are the uniform cap.
"""
function caps_from_anchors(mset, default_cap::Integer, anchors)
    degrees = Int[sum(exponent) for exponent in mset]
    (anchors === nothing || isempty(anchors)) &&
        return fill(Int(default_cap), length(degrees))
    sorted = sort!([(Int(k), Int(v)) for (k, v) in pairs(anchors)]; by = first)
    keys_ = first.(sorted)
    caps_ = last.(sorted)
    return [(i = searchsortedlast(keys_, d); i == 0 ? caps_[1] : caps_[i]) for d in degrees]
end

# The test-only evaluators: `Continuous` and the resummed coefficient engine,
# `propagate_modal` (rows A and A⁺) and the state-projected `LinearModalClosure` live in
# `Support/TestEvaluators.jl`. Loaded once into `Main`, its exports in every test file.
isdefined(Main, :TestEvaluators) ||
    Base.include(Main, joinpath(@__DIR__, "Support", "TestEvaluators.jl"))
using Main.TestEvaluators
# `CP.ModalSubspace`: the modal subspace the test oracles run on (it left the package's source for
# the test support).
const CP = Main.TestEvaluators

# The figure metrics (`relative_error`, `pathwise_error`, `modal_split`, the spectra, the amplitude map)
# live in the examples' Plots-free `common/FigureMetrics.jl`; the suite
# asserts them, from that file, loaded once into `Main` (the pages share the same module).
isdefined(Main, :FigureMetrics) ||
    Base.include(Main, joinpath(
        @__DIR__, "..", "..", "..", "examples", "common", "FigureMetrics.jl"))
using Main.FigureMetrics
