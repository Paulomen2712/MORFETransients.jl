# =============================================================================
# Input validation and the public solve_cohomological_problem entry points
# =============================================================================
#
# The entry point, as against `SolveTraversal.jl`'s the loop it hands off to. Everything
# a caller supplies is checked here, once, and the rest of the module then runs unchecked.
#
# The sequence a solve goes through:
#
#   1. validate the model, mset, spectrum and resonance set against each other
#   2. obtain the deterministic solution -- either supplied by the caller, or solved
#      here at the empty word
#   3. widen it to the word axis and build the solve cache
#   4. traverse words in increasing stochastic degree, solving each coefficient
#
# Three checks in step 1 exist because their failure is otherwise silent, which is the
# only thing that earns a guard here:
#
#   * a `mset` whose storage order is not graded would have the traversal read a
#     coefficient it has not solved yet as zero;
#   * a supplied deterministic solution whose bases disagree with `mset` would be
#     seeded into the wrong slots and produce plausible wrong numbers.
#
# Step 2 is why this file hands the deterministic base straight to MORFE's
# `solve_parametrisation` (which validates the multiindex set in its own ordinary way) and
# shortcuts only the linear order-1 case, whose chart is the master modes.

function _validate_stochastic_solve_inputs(
        model::StochasticFullOrderModel,
        mset::Multiindices.MultiindexSet{NVAR},
        master_eigenvalues,
        left_eigenmodes,
        left_modes_derivatives,
        resonance_set,
        truncation_value::Int
) where {NVAR}
    truncation_value >= 0 || throw(ArgumentError(
        "The stochastic word truncation must be non-negative; " *
        "got $truncation_value."))
    isempty(mset.exponents) && throw(ArgumentError("The multiindex set is empty."))
    sum(first(mset.exponents)) >= 1 || throw(ArgumentError(
        "The stochastic solve requires minimum total degree one; the zero " *
        "multiindex is not a state coordinate."))
    resonance_set.multiindices == mset || throw(ArgumentError(
        "The resonance set uses a different multiindex basis."))
    ROM = size(resonance_set.inner_resonances, 1)
    length(master_eigenvalues) == ROM || throw(DimensionMismatch(
        "There are $(length(master_eigenvalues)) master eigenvalues; expected $ROM."))
    expected_left_size = (model_dimension(model), ROM)
    size(left_eigenmodes) == expected_left_size || throw(DimensionMismatch(
        "left_eigenmodes has size $(size(left_eigenmodes)); " *
        "expected $expected_left_size."))
    ORD = model_order(model)
    if ORD > 1
        left_modes_derivatives === nothing && throw(ArgumentError(
            "left_modes_derivatives is required for model order $ORD."))
        expected_derivative_size = (model_dimension(model), ORD - 1, ROM)
        size(left_modes_derivatives) == expected_derivative_size ||
            throw(DimensionMismatch(
                "left_modes_derivatives has size " *
                "$(size(left_modes_derivatives)); expected " *
                "$expected_derivative_size."))
    elseif left_modes_derivatives !== nothing
        expected_derivative_size = (model_dimension(model), 0, ROM)
        size(left_modes_derivatives) == expected_derivative_size ||
            throw(DimensionMismatch(
                "left_modes_derivatives has size " *
                "$(size(left_modes_derivatives)); expected " *
                "$expected_derivative_size for a first-order model."))
    end
    # Storage order must be non-decreasing in total monomial degree. The stochastic
    # traversal fixes a word and then walks monomials in storage order, and at a
    # one-letter word `L = (ell)` the prefix is the empty word, whose only shuffle
    # factorisation is `(empty, empty)`, so every lower-order coupling term at that
    # slot reads `R[i, beta, L]` -- the same word at a strictly lower-degree monomial
    # `beta`. An ungraded order puts some such `beta` after the slot that consumes it,
    # and an unsolved coefficient reads as the zero it was allocated with: the solve
    # completes and the answer is wrong from that monomial onward.
    exponents = mset.exponents
    for monomial_id in 2:length(exponents)
        previous_degree = sum(exponents[monomial_id - 1])
        monomial_degree = sum(exponents[monomial_id])
        monomial_degree >= previous_degree || throw(ArgumentError(
            "The multiindex set must be stored in non-decreasing total degree; " *
            "monomial $(monomial_id - 1) has degree $previous_degree and " *
            "monomial $monomial_id has degree $monomial_degree. The stochastic " *
            "solve visits monomials in storage order and reads lower-degree " *
            "monomials at the same word, so this set would have it read an " *
            "unsolved coefficient as zero."))
    end
    return nothing
end

function _validate_deterministic_solution(
        model::StochasticFullOrderModel,
        mset,
        deterministic_W::Parametrisation,
        deterministic_R::ReducedDynamics,
        master_count::Int
)
    deterministic_W.poly.multiindex_set == mset || throw(ArgumentError(
        "The supplied deterministic W uses a different multiindex set."))
    deterministic_R.poly.multiindex_set == mset || throw(ArgumentError(
        "The supplied deterministic R uses a different multiindex set."))
    size(deterministic_W.poly.coefficients, 1) == model_dimension(model) ||
        throw(DimensionMismatch(
            "The supplied deterministic W has the wrong model dimension."))
    size(deterministic_W.poly.coefficients, 2) == model_order(model) ||
        throw(DimensionMismatch(
            "The supplied deterministic W has the wrong model order."))
    deterministic_W.external_system_size ==
    deterministic_R.external_system_size || throw(ArgumentError(
        "The supplied deterministic W and R have incompatible external systems."))
    size(deterministic_R) == master_count || throw(DimensionMismatch(
        "The supplied deterministic R has $(size(deterministic_R)) master rows; " *
        "expected $master_count."))

    if deterministic_W.external_system_size == 0 &&
       (any(term -> term.multiplicity_external > 0,
        deterministic_model(model).nonlinear_terms) ||
        any(
        noise -> any(term -> term.multiplicity_external > 0,
            noise.nonlinear_terms), model.diffusions))
        throw(ArgumentError(
            "A multilinear term expects external variables, but the " *
            "deterministic solution has no external system."))
    end
    return nothing
end

function _extend_deterministic_solution(
        model::StochasticFullOrderModel,
        deterministic_W,
        deterministic_R,
        left_eigenmodes,
        left_modes_derivatives,
        resonance_set;
        max_word_degree::Int,
        word_degree_caps::Union{Nothing, AbstractVector{<:Integer}} = nothing,
        letter_weights::Union{Nothing, Vector{Int}} = nothing,
        word_rule::Symbol = :all,
        conjugate_permutation,
        show_progress::Bool,
        truncation_report::Bool = show_progress,
        master_set = nothing,
        border_letters_on_masters::Bool = false,
        memory_plan = nothing,
        given_word_set = nothing
)
    # Word(0) stores deterministic reduced drift even when it lies above the
    # requested degree truncation.
    channels = load_count(model)
    weights = letter_weights === nothing ?
              Words.default_letter_weights(channels) : letter_weights
    word_set = given_word_set !== nothing ? given_word_set :
               Words.words_up_to_degree(
        channels, max_word_degree;
        include_dt = true, required_dt = true, letter_weights = weights,
        word_rule = word_rule)
    W, R = create_parametrisation_method_objects(
        deterministic_W, deterministic_R, word_set;
        external_diffusion = external_diffusion(model))
    # Resolved here, once, and above the early return, so that a malformed cap anchor is
    # rejected even when the word set holds nothing but the seeds. The vector is handed to
    # the cache builder rather than recomputed there.
    resolved_word_degree_caps = _monomial_word_degree_caps(
        W.poly.multiindex_set, max_word_degree, word_degree_caps)
    # Nothing but the deterministic seeds: the empty word and `Word(0)` are the
    # only slots and the traversal skips both. Counted off `_seeded_word_ids`
    # rather than written as a literal 2, so this follows the seeding rule.
    # A `MasterSet` chart still has its `q`-linear empty-word slots to solve, so
    # it builds the cache even when the word set holds nothing but the seeds.
    # (audit row 18) the band is built here too, from W's unit monomials and the left modes, as the cache would
    if master_set === nothing && length(word_set) == length(_seeded_word_ids(word_set))
        base = deterministic_model(model)
        model_order(base) > 1 && left_modes_derivatives === nothing && return W, R
        return _with_band(W, model, _master_state_modes(W, size(R)),
            _left_state_modes(base, left_eigenmodes, left_modes_derivatives, eltype(W.poly.coefficients)),
            master_set), R
    end

    cache = _build_stochastic_solve_cache(
        model, W, R, left_eigenmodes,
        left_modes_derivatives, resonance_set;
        word_degree_caps, max_word_degree, resolved_word_degree_caps,
        border_letters_on_masters)
    # The `q`-linear monomials `z^γ q_j` at the empty word, before any word slot reads them.
    master_set === nothing || _solve_master_set_empty_word!(W, R, model, cache, master_set)
    length(word_set) == length(_seeded_word_ids(word_set)) &&
        return _with_band(W, model, cache, master_set), R
    W, R = solve_stochastic_coefficients!(
        W,
        R,
        model,
        cache;
        max_word_degree,
        conjugate_permutation,
        show_progress,
        truncation_report,
        memory_plan
    )
    return _with_band(W, model, cache, master_set), R
end

# The solved chart carries its kept band (the masters' state-lifted modes, biorthonormal
# under `B`) and the number of `z` coordinates. Every chart carries it, a seeds-only one included.
function _with_band(W::StochasticParametrisation, model, cache, master_set)
    return _with_band(W, model, cache.border.master_state_modes, cache.border.left_state_modes, master_set)
end
function _with_band(W::StochasticParametrisation{ORD, NVAR, T}, model, master_state_modes::AbstractArray{<:Any, 3},
        left_state_modes::AbstractArray{<:Any, 3}, master_set) where {ORD, NVAR, T}
    dim = size(W) * ORD
    rom = size(master_state_modes, 3)
    Y = reshape(copy(master_state_modes), dim, rom)
    X = reshape(copy(left_state_modes), dim, rom)
    B = _first_order_pencil(deterministic_model(model))[2]
    X = X * inv(Matrix(Y' * (B' * X)))                     # biorthonormal: Xᴴ B Y = I
    n_z = master_set === nothing ? rom : z_count(master_set)
    return StochasticParametrisation(W.poly, W.external_system_size, MasterModes{T}(Y, X, n_z))
end

function _linear_first_order_deterministic_solution(
        model::NthOrderModel{1},
        mset::Multiindices.MultiindexSet{NVAR},
        master_eigenvalues,
        master_modes
) where {NVAR}
    ROM = length(master_eigenvalues)
    NVAR == ROM || throw(DimensionMismatch(
        "A first-order model without an external system has NVAR == ROM."))
    model_size = model_dimension(model)
    size(master_modes) == (model_size, ROM) || throw(DimensionMismatch(
        "master_modes must have size ($model_size, $ROM)."))
    T = promote_type(ComplexF64, eltype(master_eigenvalues), eltype(master_modes))
    W, R = create_parametrisation_method_objects(
        mset, 1, model_size, ROM, 0, T)
    for component in 1:ROM
        exponent = SVector{NVAR, Int}(
            ntuple(i -> i == component ? 1 : 0, Val(NVAR)))
        monomial_id = Multiindices.find_in_set(mset, exponent)
        monomial_id === nothing && throw(ArgumentError(
            "The multiindex set is missing master monomial e_$component."))
        @views W.poly.coefficients[:, 1, monomial_id] .= master_modes[:, component]
        R.poly.coefficients[component, monomial_id] = master_eigenvalues[component]
    end
    return W, R
end

# A linear first-order model without an external system needs no cohomological solve: its
# chart is the master modes and its reduced dynamics the master eigenvalues. This is the
# shortcut MORFE's retired `FirstOrderModel` took; on MORFE `main` an order-1 model is an
# `NthOrderModel{1}` (D-D), and the predicate below is the same one spelled on that type.
function _is_linear_first_order(base::NthOrderModel{1})
    isempty(base.nonlinear_terms) && base.external_system === nothing
end
_is_linear_first_order(::NthOrderModel) = false

# The deterministic seed at the empty word: the linear order-1 shortcut or MORFE `main`'s
# `solve_parametrisation`. Factored out of `solve_cohomological_problem` unchanged so the
# `MasterSet` entry point seeds its `z` block through the very same call.
function _deterministic_seed(model::StochasticFullOrderModel, mset, master_eigenvalues,
        master_modes, left_eigenmodes, resonance_set; master_modes_derivatives = nothing,
        left_modes_derivatives = nothing, conjugate_permutation = nothing,
        show_progress::Bool = true)
    ROM = length(master_eigenvalues)
    master_permutation = conjugate_permutation === nothing ? nothing :
                         collect(conjugate_permutation[1:ROM])
    spectral = SpectralData(;
        diagonal = master_eigenvalues,
        right_modes = master_modes,
        left_modes = left_eigenmodes,
        right_derivatives = master_modes_derivatives,
        left_blocks = left_modes_derivatives,
        conjugate_permutation = master_permutation
    )
    base = deterministic_model(model)
    if _is_linear_first_order(base)
        return _linear_first_order_deterministic_solution(
            base, mset, master_eigenvalues, master_modes)
    end
    # MORFE `main`'s deterministic solve. `show_progress` is an option there now;
    # everything else keeps its meaning (`conjugate_permutation` is used verbatim).
    return solve_parametrisation(
        base,
        mset,
        spectral,
        resonance_set;
        conjugate_permutation,
        options = ParametrisationOptions(; show_progress)
    )
end

"""
    joint_truncation(mset, joint_order; letter_weights = nothing) -> NamedTuple

The **one truncation rule**: the chart's terms
`W_{γ,I} y^γ J_I` are graded homogeneously — `y ~ ε` and a letter of weight `w` (as
`letter_weights` encodes: drift 2, a Wiener letter 1, a bounded-variation letter 2) has
`J ~ ε^w` — and every slot with `|γ| + degree(I) ≤ joint_order` is retained, nothing else.
The truncation error is then one order, `O(ε^{joint_order + 1})`, at every word, which no
rectangle `|γ| ≤ p, degree(I) ≤ Q` gives (its corner terms sit at `ε^{p + Q}` while the
words it omits at `|γ| = 1` are already `ε^{Q + 2}`).

Returns the derived quantities the solver consumes, `(; max_word_degree, word_degree_caps,
caps_by_degree, chart_degree, min_degree)`: the deterministic chart's degree `p` is the
multiindex set's largest degree (it must not exceed `joint_order`; `p = joint_order` is the
consistent choice), the largest word degree is `joint_order − min_degree` (a word at the
lowest monomial degree), and the cap is `joint_order − |γ|` — `word_degree_caps` holds it
per monomial (the solver's cap vector), `caps_by_degree` per degree (for the report). The multiindex set is the
caller's, as everywhere in MORFE; the retained slot set is closed under everything the
cohomological solve reads (transport lowers `|γ|` by at most the reduced word's own degree,
shuffles split `I`), so the set at `N` is a strict sub-series of the set at `N + 1`.

The rectangle a page requested with `max_word_degree = Q` on a degree-`p` set is
`joint_truncation(mset, p + Q)` intersected with `|γ| ≤ p` and `degree(I) ≤ Q` — a union
over `|γ| = d ≤ p` of the joint set's rows at `N = d + Q`, one `N` per monomial degree;
the old keyword is kept as that alias, and recorded pages run unchanged under it.
"""
function joint_truncation(mset::Multiindices.MultiindexSet, joint_order::Integer;
        letter_weights = nothing)
    joint_order = Int(joint_order)
    degrees = unique!(sort!(Int[sum(exponent) for exponent in mset]))
    chart_degree, min_degree = maximum(degrees), minimum(degrees)
    min_degree >= 1 || throw(ArgumentError(
        "joint_truncation needs a multiindex set of minimum total degree one; got $min_degree."))
    chart_degree <= joint_order || throw(ArgumentError(
        "joint_order = $joint_order is below the multiindex set's degree $chart_degree: the " *
        "empty word's own terms `W_{γ,∅} y^γ` at |γ| > $joint_order would be outside the joint " *
        "set. Use joint_order ≥ $chart_degree (the consistent choice is joint_order = p)."))
    max_word_degree = joint_order - min_degree
    word_degree_caps = Int[joint_order - sum(exponent) for exponent in mset]        # one cap per monomial
    caps_by_degree = Dict{Int, Int}(d => joint_order - d for d in degrees)
    return (; max_word_degree, word_degree_caps, caps_by_degree,
        chart_degree, min_degree, joint_order,
        letter_weights)
end

# One of `max_word_degree` (the rectangle, the pages' keyword) and `joint_order` (the joint
# grading) names the truncation; both, or neither, is an error, and `word_degree_caps` is
# the rectangle's own refinement and never combines with the joint rule.
function _resolve_truncation(mset, max_word_degree, joint_order, word_degree_caps)
    if joint_order === nothing
        max_word_degree === nothing && throw(ArgumentError(
            "solve_cohomological_problem needs the truncation: either `joint_order = N` " *
            "(every slot with |γ| + degree(I) ≤ N) or `max_word_degree = Q` (the rectangle " *
            "|γ| ≤ p, degree(I) ≤ Q on the given multiindex set)."))
        return (; max_word_degree = Int(max_word_degree), word_degree_caps, joint = nothing)
    end
    max_word_degree === nothing || throw(ArgumentError(
        "`joint_order` and `max_word_degree` both given; the joint rule derives " *
        "max_word_degree = joint_order − min |γ| itself. Pass one of the two."))
    (word_degree_caps === nothing || isempty(word_degree_caps)) || throw(ArgumentError(
        "`word_degree_caps` cannot be combined with `joint_order`: the joint rule is its " *
        "own cap, joint_order − |γ| at every monomial degree."))
    joint = joint_truncation(mset, joint_order)
    return (; joint.max_word_degree, joint.word_degree_caps, joint)
end

# A supplied word set is its own truncation: the solver's word degree is the set's largest under
# the set's own letter weights, and no other keyword may name a truncation beside it.
function _word_set_truncation(model, word_set::Words.WordSet, max_word_degree, joint_order,
        word_degree_caps, letter_weights, word_rule)
    max_word_degree === nothing && joint_order === nothing &&
    word_degree_caps === nothing ||
        throw(ArgumentError(
            "`word_set` is its own truncation; pass none of `max_word_degree`, `joint_order` " *
            "and `word_degree_caps` with it."))
    letter_weights === nothing || letter_weights == word_set.letter_weights ||
        throw(ArgumentError(
            "`letter_weights = $letter_weights` disagrees with the word set's own " *
            "$(word_set.letter_weights); pass the word set alone."))
    word_rule === :all || throw(ArgumentError(
        "`word_rule` selects the words of a built word set and does not apply to a supplied `word_set`."))
    word_set.noise_count == load_count(model) || throw(ArgumentError(
        "The word set has $(word_set.noise_count) noise letters; the model has $(load_count(model))."))
    # the shuffle factorisation reads every subsequence of a word; WordSet checks only prefixes,
    # and a missing factor was skipped without a word (a wrong coefficient). Every one-letter deletion must be in the set.
    for w in word_set.words, i in eachindex(w.letters)
        v = Words.Word(Tuple(w.letters[j] for j in eachindex(w.letters) if j != i))
        Words.find_in_set(word_set, v) === nothing && throw(ArgumentError(
            "the word set holds $(Tuple(Int.(w.letters))) but not its subsequence $(Tuple(Int.(v.letters))); a supplied " *
            "word set must be closed under subsequences (the product of two words reads both factors)"))
    end
    weights = word_set.letter_weights
    degree = maximum(w -> sum(weights[Int(l) + 1] for l in w.letters; init = 0), word_set.words)
    return (; max_word_degree = degree, word_degree_caps = nothing, joint = nothing)
end

function _report_joint_truncation(io::IO, joint, letter_weights)
    caps = join(
        ("|γ| = $d → degree(I) ≤ $c"
        for (d, c) in sort!(collect(joint.caps_by_degree))), ", ")
    println(io,
        "joint truncation at N = $(joint.joint_order): |γ| + degree(I) ≤ N with letter weights ",
        letter_weights, " (drift first); derived: chart degree p = $(joint.chart_degree), ",
        "max_word_degree = $(joint.max_word_degree), caps $caps")
    return nothing
end

@doc raw"""
    solve_cohomological_problem(model::StochasticFullOrderModel, mset, master_eigenvalues, master_modes,
        left_eigenmodes, resonance_set; max_word_degree, word_degree_caps = nothing, deterministic_solution = nothing, …)
    solve_cohomological_problem(model, mset, master_eigenvalues, master_modes, left_eigenmodes, resonance_set;
        joint_order, deterministic_solution = nothing, …)
    solve_cohomological_problem(model, mset, master_eigenvalues, master_modes, left_eigenmodes, resonance_set;
        word_set, deterministic_solution = nothing, …)

Solve the stochastic cohomological problem for

```math
B\,dU=F_0(U)\,dt+\sum_{\ell=1}^{m}F_\ell(U)\circ dB^\ell.
```

Diffusion fields have no constant term. Additive noise is represented as a
degree-one external forcing term, usually with `LOAD_SCALE_SYSTEM` on the base
model and `load_scale_channel(direction; order = ORD)` in a `LoadContribution`.
The absorption/projected modelling choice is made by the resonance set: leave
`e_sigma` unflagged to absorb the additive channel into `W`, or flag that
monomial on the desired master rows to project it into `R`.

`joint_order = N` is the one truncation rule: every slot with
`|γ| + degree(I) ≤ N` under `letter_weights`, and nothing else — `max_word_degree` and
the per-monomial cap vector are then derived ([`joint_truncation`](@ref)) and printed with
the truncation report. It excludes both old keywords. `max_word_degree = Q` remains as the
rectangle `|γ| ≤ p, degree(I) ≤ Q` (the alias the recorded pages use; unchanged);
`word_degree_caps` is a vector with one cap per monomial, non-increasing in the degree.

`word_set` solves on a given [`WordSet`](@ref MORFETransientsWords.Words.WordSet) instead of the one the truncation keywords
build — a set closed under subsequences, such as the capped family "at most `r` input letters"
or a box of driver and drift letters, holding the empty word and `(0)`. It is its own
truncation: it excludes `max_word_degree`, `joint_order` and `word_degree_caps`, its letter
weights are the solve's, and the solver's word degree is the set's largest.

MORFE's default truncation starts at total degree one, and caller-supplied sets
must do the same: the additive scale is an external state coordinate, not a constant
monomial.

# Arguments
- `model`: the full model with its loads ([`StochasticFullOrderModel`](@ref)).
- `mset`: the monomials of the chart (a `MultiindexSet` over the masters and the external coordinates), from total degree one.
- `master_eigenvalues`, `master_modes`, `left_eigenmodes`: the masters' eigenvalues and right and left modes.
- `resonance_set`: the monomials flagged resonant on each master row (their content goes to `R`).

# Keyword arguments
- `max_word_degree = nothing`, `joint_order = nothing`, `word_degree_caps = nothing`, `word_set = nothing`: the truncation,
  one of the three forms above.
- `letter_weights = nothing`: the grading of the letters, drift first (`nothing`: the default grading).
- `word_rule = :all`: the word set, below.
- `deterministic_solution = nothing`: a deterministic parametrisation to seed the empty word with (`nothing`: it is
  solved here).
- `master_modes_derivatives = nothing`, `left_modes_derivatives = nothing`: the modes' higher derivative blocks, required
  for a model of order above one.
- `conjugate_permutation = nothing`: the permutation pairing each master with its conjugate, used as given; it needs
  phase-aligned modes.
- `show_progress = false`: print the progress and the truncation report.
- `deep_r = :off` and the `memory_*` tolerances: below.

# `word_rule` — the two word sets

`word_rule` is threaded to [`words_up_to_degree`](@ref MORFETransientsWords.Words.words_up_to_degree) unchanged: `:all` (the default, every
word the degree cap admits) or `:input` (the empty word, `(0)`, and every drift-free word over
the input letters — the set of a chart with kept slaves, see [`is_input_admissible`](@ref MORFETransientsWords.Words.is_input_admissible)). Under `:input`
the drift letter is never expanded as a word. After the traversal the solver reports the
truncation boundary — the retained words whose child on some channel (drift included) is outside
the set, i.e. the invariance equations the chart does not satisfy — through [`truncation_boundary_report`](@ref MORFETransientsWords.Words.truncation_boundary_report) (printed with
`show_progress = true`; the default is `false`).

# `deep_r` — where a drift memory integral lives

`deep_r = :off` (default) is the solve described below. `deep_r = :memory_in_chart` applies Roberts's
Principle 5 (Physica A 387 (2008), §3.2): at every exactly resonant master slot whose drift ladder
`H·0^{k+1}` is one decaying kernel, the memory integral is moved out of `R` by integration by parts —
`R` keeps the increment term at `H`, the chart's master row keeps the kernel — so that what stays in
`R` behind a noise letter is a product of a kernel process and an increment (`MemoryInChart.jl`). On Xu &
Roberts's pitchfork it reproduces their reparametrised model (33) term by term (example 49).
Its tolerances are keywords: `memory_rtol = 1e-8` (a ladder's fit to one kernel), `memory_resonance_rtol = 1e-10` (an exactly
resonant slot), `memory_roundoff = 1e-12` (a ladder below this times the largest master coefficient is left alone),
`memory_rate_window = (1e-6, 1e6)` (a kernel rate's plausible range times the spectrum's rate scale) and
`memory_same_rtol = 1e-12` (two passes' plans agree).

# The reduced dynamics is deep

The solve borders at every word: a resonant monomial's master content
is written into `R` **at the word it was reached by**, so `R` acquires coefficients at word
level ≥ 2 whenever a resonant monomial is reached at a longer word. The evaluators read it as
follows:

| evaluator | what it reads of `R` |
|:--|:--|
| `evaluate_trajectory` with `Windowed` (`integrate_reduced` + `reconstruct_trajectory`, the full signature) | every word, through the signature |
| `integrate_reduced_trajectory` (the reduced state alone) | every word: a level-≤1 `R` takes the no-signature fast path, a deeper one carries the window signature of its support's prefix closure (bit-identical to `integrate_reduced`) |
| `Integrated` | every word, through `integrate_reduced_trajectory` over the whole record |

(For developers: the test oracles `Continuous` and `propagate_modal` of `test/Support/` read only the level-1 words,
`level_one_part`, for the reduced path as for the transport.)

The level-1 part of `R` is the same whatever the solve does at deeper words (a level-1 slot
reads only the empty word and itself), so the propagated evaluators return the numbers they
return on a level-≤1 chart. The signature evaluators do not: the
deep words carry content the level-1 chart had in `W` — even under additive letters, where the
complex-normal-form rule with a zero external eigenvalue makes `z σᵏ` resonant.
"""
function solve_cohomological_problem(
        model::StochasticFullOrderModel,
        mset::Multiindices.MultiindexSet,
        master_eigenvalues,
        master_modes,
        left_eigenmodes,
        resonance_set;
        max_word_degree::Union{Nothing, Int} = nothing,
        joint_order::Union{Nothing, Int} = nothing,
        word_degree_caps::Union{Nothing, AbstractVector{<:Integer}} = nothing,
        letter_weights::Union{Nothing, Vector{Int}} = nothing,
        word_rule::Symbol = :all,
        deterministic_solution = nothing,
        master_modes_derivatives = nothing,
        left_modes_derivatives = nothing,
        conjugate_permutation = nothing,
        show_progress::Bool = false,
        deep_r::Symbol = :off,
        word_set::Union{Nothing, Words.WordSet} = nothing,
        memory_rtol::Real = 1.0e-8,
        memory_resonance_rtol::Real = 1.0e-10,
        memory_roundoff::Real = 1.0e-12,
        memory_rate_window::Tuple{Real, Real} = (1.0e-6, 1.0e6),
        memory_same_rtol::Real = 1.0e-12
)
    # the truncation report is printed with the progress
    truncation_report = show_progress
    deep_r in (:off, :memory_in_chart) || throw(ArgumentError(
        "deep_r must be :off or :memory_in_chart; got :$deep_r."))
    truncation = word_set === nothing ?
                 _resolve_truncation(mset, max_word_degree, joint_order, word_degree_caps) :
                 _word_set_truncation(
        model, word_set, max_word_degree, joint_order, word_degree_caps,
        letter_weights, word_rule)
    max_word_degree, word_degree_caps = truncation.max_word_degree,
    truncation.word_degree_caps
    _validate_stochastic_solve_inputs(
        model, mset, master_eigenvalues, left_eigenmodes,
        left_modes_derivatives,
        resonance_set, max_word_degree)
    if truncation.joint !== nothing && truncation_report
        _report_joint_truncation(stdout, truncation.joint,
            letter_weights === nothing ? Words.default_letter_weights(load_count(model)) :
            letter_weights)
    end
    deterministic_W, deterministic_R = if deterministic_solution === nothing
        _deterministic_seed(model, mset, master_eigenvalues, master_modes, left_eigenmodes,
            resonance_set; master_modes_derivatives, left_modes_derivatives,
            conjugate_permutation, show_progress)
    else
        deterministic_solution isa Tuple &&
        length(deterministic_solution) == 2 || throw(ArgumentError(
            "deterministic_solution must be a tuple (W, R)."))
        supplied_W, supplied_R = deterministic_solution
        _validate_deterministic_solution(
            model,
            mset,
            supplied_W,
            supplied_R,
            length(master_eigenvalues)
        )
        supplied_W, supplied_R
    end
    extend(plan; report) = _extend_deterministic_solution(
        model,
        deterministic_W,
        deterministic_R,
        left_eigenmodes,
        left_modes_derivatives,
        resonance_set;
        max_word_degree,
        word_degree_caps,
        letter_weights,
        word_rule,
        conjugate_permutation,
        show_progress = show_progress && report,
        truncation_report = truncation_report && report,
        memory_plan = plan,
        given_word_set = word_set
    )
    solved_W, solved_R = extend(nothing; report = deep_r === :off)
    deep_r === :off && return solved_W, solved_R
    # `:memory_in_chart` (Principle5.jl): re-solve with the plan read off the previous pass until the
    # plan stops changing. A changed head feeds longer words (the transport of its master content)
    # and higher monomials (the nonlinearity), so the passes are bounded by the sum of the two depths.
    plan = _memory_plan(solved_W, solved_R, nothing; conjugate_permutation,
        rtol = memory_rtol, memory_resonance_rtol, memory_roundoff, memory_rate_window)
    isempty(plan.heads) && return solved_W, solved_R
    for pass in 2:(maximum(sum, mset.exponents) + max_word_degree + 2)
        solved_W, solved_R = extend(plan; report = false)
        next = _memory_plan(solved_W, solved_R, plan; conjugate_permutation,
            rtol = memory_rtol, memory_resonance_rtol, memory_roundoff, memory_rate_window)
        _same_memory_plan(plan, next; rtol = memory_same_rtol) && return solved_W, solved_R
        plan = next
    end
    throw(ErrorException("deep_r = :memory_in_chart: the plan did not settle within the monomial and word degrees' passes."))
end
