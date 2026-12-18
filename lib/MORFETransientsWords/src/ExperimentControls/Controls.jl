# =============================================================================
# Controls — every control is an ablation, never a method
# =============================================================================
#
# **The rule.** A control is a chart with part of the solved object deleted. It is not a
# valid invariant chart, it is never drawn as "the method", and it never carries the
# method's line style or legend name: it exists only to attribute a curve to a mechanism.
# Every function in this file (a) names what it deletes, (b) names the exact mathematical
# object that remains, and (c) names the page that uses it as a control. Nothing here — and
# nothing anywhere in `src` — modifies a chart to make a figure pass: a coefficient is
# zeroed, restricted or kept, never clipped, rescaled or replaced.
#
# | control | deletes | what remains | used as a control on |
# |:--|:--|:--|:--|
# | `restrict_rows(W, rows)` | every physical row but `rows` | the same chart on the output rows (`R` untouched) | every tip/probe reconstruction (30, 12, 29) |
# | `deterministic_shadow(W, R; noise_column)` | every non-empty word of `W`; in `R` every word of level ≥ 2 and, under `:additive`, the master-dependent entries of the one-letter words | deterministic MORFE (`W_∅`, `R_{(0)}`) with the projected forcing — Prop. 2.1 (`:additive`) or the full one-letter column (`:full`, control 1 / row A) | 11, 12, 25, 28, 29, 30 |
# | `zero_cross_terms(W, R)` | every `W_{γ,I}` with \|γ\| ≥ 1 and \|I\| ≥ 1 | the deterministic chart plus the pure input history, with the full `R` — row B of the three-row ablation | 28, 29, 12, 30 (`examples/common/Ablation.jl`) |

"""
    restrict_rows(W, rows) -> W′

**Control in the weak sense.** Deletes every physical row of `W` but `rows`; `R` is untouched,
so the reduced flow — and therefore every number that does not read the deleted rows — is the
method's. Used wherever a tip or a probe is reconstructed (examples 12, 29, 30): it changes what
is read, never what is solved.

The same chart carrying only the physical rows `rows`.

A tip reconstruction needs three rows of an 8 910-row manifold, and reconstructing all of
them to read three is the difference between a page that runs in seconds and one that does
not. The reduced dynamics is untouched: `R` acts on the reduced state, which restricting
the output rows does not change.
"""
restrict_rows(W, rows::AbstractVector{<:Integer}) = WordIntegration._restrict_rows(W, rows)

"""
    deterministic_shadow(W, R; noise_column = :additive) -> (; W, R)

**Control (row A of the three-row ablation; control 1 of examples 28/29).** Deletes every
non-empty word of `W`; in `R`, every word of level ≥ 2 and — under `:additive` — the
master-dependent entries of the one-letter words. What remains is exactly **deterministic
MORFE with projected forcing**: `W_∅(z)`, `R_{(0)}(z)` and `R_{0,(ℓ)} = X_Sᴴ G_ℓ`
(Proposition 2.1 of the theory chapter) under `:additive`, or the full one-letter
column under `:full` (the projected level-1 channel column, a parametric channel's master
projection included). Used as the control on examples 11, 12, 25, 28, 29 and the blade (figures
1, 1b, 4); labelled `deterministic` / `deterministic*` there, never "stochastic ROM".

The same solve with the word axis switched off: the deterministic manifold and the
deterministic flow, plus the forcing projected onto the reduced rows.

This is the **control** every page with a word axis is scored against — the model a MORFE
user obtains today from the same solve — so it must be one function. It was hand-copied
onto seven pages and two test files with four different notions of "the forcing", which is
the reason it lives here now.

# What is kept, and why exactly this

* `W` keeps the **empty word only**. That is the deterministic manifold `W_∅(z)`, curvature
  and all; every word-carried correction goes.
* `R` keeps the **drift word whole**, and at each one-letter noise word only the monomials
  of **degree zero in the master coordinates**. The drift word is the deterministic reduced
  flow. The surviving noise entries are the additive projected forcing — under the graph
  style on the noise-scale coordinate that coefficient *is* `XᴴG`, and `σ` is frozen, so it
  is deterministic once the scale is fixed. Dropping them entirely would leave a model that
  cannot be driven at all; keeping the master-dependent ones would keep a **multiplicative**
  term, which is stochastic, and would make the control equal to the full model on exactly
  the pages built to show the difference (example 27 measures a secular drift of `-0.0628 /s`
  that only the multiplicative channel produces; its deterministic rate is `-0.1257 /s`).

**The two slots are not the same word, and using one for both is the mistake this docstring
exists to prevent.** `W[∅]` carries the deterministic *map*; `R[Word(0)]` carries the
deterministic *flow*; `R[∅]` is structurally zero under the stochastic contract. Masking `R`
down to the empty word leaves a manifold with no dynamics, which integrates to a constant
once the forcing stops and draws as a flat line rather than as a wrong curve — a control
broken in a way that looks like a result.

Keeping *every* one-letter noise word rather than one hand-named column is what makes this
general. On an additively forced model the other columns are zero, so it agrees with the
narrower form exactly; on a multiplicative one they are not, and dropping them would be
silently scoring against a model that is not the deterministic ROM.

# `noise_column` — the multiplicative variant

`noise_column = :additive` (the default, the control described above) keeps at each
one-letter noise word only the master-degree-0 monomials, which is structurally blind to a
**parametric** channel: for `−ε K_p u ∘ dX` the level-1 reduced coefficient `R_{e₁,(g)} =
X₁ᴴ(−ε K_p φ₁)` — the parametric forcing projected on the master — sits at master degree
one and is dropped, so the control cannot respond to the parameter at all.
`noise_column = :full` keeps the **whole** one-letter column (every monomial at
every one-letter noise word): the deterministic chart `W_∅(z)` with the parametric forcing
projected on the reduced rows — what a MORFE user obtains today from a time-varying
stiffness projected on the master. On an additive model the two are the same arrays (the
one-letter column has master-degree-0 entries only), and the test suite asserts it; on a
multiplicative model they differ by
exactly the level-1 parametric projection. Words of level ≥ 2 are zeroed in both.
"""
function deterministic_shadow(W, R; noise_column::Symbol = :additive)
    noise_column in (:additive, :full) || throw(ArgumentError(
        "`noise_column` is $(repr(noise_column)); it is `:additive` (master-degree-0 entries " *
        "at the one-letter words, the additive control) or `:full` (the whole " *
        "one-letter column, the parametric control)."))
    Wd, Rd = deepcopy(W), deepcopy(R)
    cw, cr = coefficients(Wd), coefficients(Rd)
    words = word_set(Wd)
    empty_id = Words.find_in_set(words, Words.empty_word())
    for w in axes(cw, 4)
        w == empty_id || (cw[:, :, :, w] .= 0)
    end
    # The drift word survives whole: it is the deterministic reduced flow.
    drift = Words.find_in_set(words, Words.time_word())
    # At each one-letter NOISE word only the monomials of degree zero in the master
    # coordinates survive. Those are the **additive projected forcing** — under the graph
    # style on the noise-scale coordinate, `R[:, e_σ, (ℓ)]` is `XᴴG`, and `σ` is frozen, so
    # the term is deterministic once the scale is fixed. Anything of master degree ≥ 1 at a
    # noise word is a *multiplicative* term: it is part of the stochastic model, not of the
    # deterministic one a MORFE user has today, and keeping it makes the control equal to
    # the full model on exactly the pages built to show the difference.
    master = size(R)::Int
    exponents = Wd.poly.multiindex_set.exponents
    additive = [m for m in eachindex(exponents)
                if sum(@view exponents[m][1:master]) == 0]
    for w in axes(cr, 3)
        w == drift && continue
        if length(words.words[w]) == 1
            noise_column === :full && continue
            kept = cr[:, additive, w]
            cr[:, :, w] .= 0
            cr[:, additive, w] .= kept
        else
            cr[:, :, w] .= 0
        end
    end
    return (; W = Wd, R = Rd)
end

"""
    zero_cross_terms(W, R) -> (; W, R)

**Control row B of the three-row ablation.** The same chart with every
**cross term** deleted: `W_{γ,I} = 0` for all `|γ| ≥ 1, |I| ≥ 1`. What survives in `W` is the
deterministic manifold `W_{γ,∅}` and the pure input history `W_{0,I}`; `R` is returned
untouched (the full reduced flow, its one-letter column included).

# What it deletes, what remains, who uses it

* Deleted: the master–history interaction — the coefficients sourced by `F` acting on
  (master content) × (history content), which are the only coefficients an additive load
  populates that a linear closure has no slot for, and which a parametric channel populates
  at first order in the channel.
* Remains: on a **parametric** channel `W_{0,I} = 0` identically (no forcing at zero state),
  so B is the deterministic chart with the full `R` — the channel is seen through
  the masters only. On an **additive** load B is the deterministic chart plus the Volterra
  tower on the slaves (`restrict_rows` on the same object shows the `W_{0,I}` column intact).
* Used by: `examples/common/Ablation.jl` (`ablation_rows`, row `:B`) on examples 28, 29, 12, 30.

This is a control — a chart with part of the solved object deleted — and not a valid
invariant chart; it is never drawn as the method (see the module docstring of `Controls`).
The gap row C − row B is the cross terms' share of the error.
"""
function zero_cross_terms(W, R)
    Wb = deepcopy(W)
    cw = coefficients(Wb)
    words = word_set(Wb)
    empty_id = Words.find_in_set(words, Words.empty_word())
    master = size(R)::Int
    exponents = Wb.poly.multiindex_set.exponents
    # |γ| counts the MASTER exponents only: the frozen external coordinates (the noise
    # scale σ, a held parameter) are not master content, so `W_{e_σ,(g)}` — the additive
    # kick — is pure history and stays.
    master_degree = [sum(@view exponents[m][1:master]) for m in eachindex(exponents)]
    for w in axes(cw, 4)
        w == empty_id && continue
        for m in eachindex(master_degree)
            master_degree[m] >= 1 || continue
            cw[:, :, m, w] .= 0
        end
    end
    return (; W = Wb, R = deepcopy(R))
end
