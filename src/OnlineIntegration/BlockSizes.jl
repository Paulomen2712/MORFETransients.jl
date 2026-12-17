# The size of each block of a product parametrisation: per degree of the master monomial and
# number of letters, a norm of its coefficients, from the stored build (no run, no new build).

using ..StochasticParametrisationMethod: ProductParametrisation

# the weight of every plan monomial in the normalised word basis: a one-letter factor Y_a = Σ_ℓ D^ℓ_a · ⟨ℓ, μ_a⟩ (its word with
# a unit drive) weighs Σ_ℓ |D^ℓ_a|; a nested factor weighs Σ_ℓ Σ_Q |D^ℓ_a[Q]| ω(Q); a monomial the product of its factors'
function _bs_word_weights(c::ProductParametrisation)
    na = length(c.rates)
    nm = length(c.mono_parent)
    L = length(c.drive)
    wa = zeros(na)
    wm = zeros(nm)
    wm[1] = 1.0
    for Lv in eachindex(c.levels)
        for a in c.levels[Lv]
            s = 0.0
            for l in 1:L
                D = c.drive[l]
                for q in nzrange(D, a)
                    s += abs(nonzeros(D)[q]) * wm[rowvals(D)[q]]
                end
            end
            wa[a] = s
        end
        for i in c.mono_levels[Lv]
            wm[i] = wm[c.mono_parent[i]] * wa[c.mono_atom[i]]
        end
    end
    return wm
end

@doc raw"""
    block_sizes(chart; level = 1.0, master = 1.0) -> Vector of (; part, row, degree, letters, terms, coefficient, bound)

The size of every block of a stored product parametrisation, a block being the terms whose master monomial ``z^\gamma`` has
degree ``|\gamma|`` = `degree` and whose plan monomial ``P`` (a product of factors) carries `letters` letters. Per block and
output row, two norms (the 2-norm over the block's terms):

- `coefficient`: the coefficients in the **normalised word basis**, ``|c_{\gamma,P}|\,\omega(P)``: a one-letter factor
  ``Y_a = \sum_\ell D^\ell_a\langle\ell,\mu_a\rangle`` (``\langle\ell,\mu\rangle = \int e^{\mu(t-s)}dX_\ell(s)``, the word with a unit drive)
  weighs ``\omega(Y_a) = \sum_\ell|D^\ell_a|``, a nested factor ``\sum_\ell\sum_Q|D^\ell_a[Q]|\,\omega(Q)``, a monomial the product of its
  factors' weights. The stored coefficient of a term alone is not its size: the factors carry the load's projections in their
  drives, so two blocks with equal stored coefficients can differ in size.
- `bound`: the block's contribution bound at the letter rate `level` and the master amplitude `master`,
  ``|c_{\gamma,P}|\,\bar P\,\bar z^\gamma`` with the design-level bounds of [`product_bounds`](@ref) (a factor's bound includes
  its filter's gain ``1/|\operatorname{Re}\mu_a|``): what the block can add to the row at that level. A factor that does not
  decay (``\operatorname{Re}\mu_a = 0``, a neutral factor) has no such gain: its bound is divided by machine epsilon and is
  meaningless (about ``10^{17}`` on the two masses with two letters); read `coefficient` there.

`part` is `:sensor` (row = sensor, from the sensor rows), `:master` (row = master coordinate ``v``, the reduced dynamics; the
letters that multiply the state counted with one more letter and the rate `level`) and `:field` (row 0: the norm over the
state of the kept field ``W^{(0)}_{\gamma,P}``, only for a build with `fields = true`). `terms` counts the block's terms. The
linear terms ``\lambda_v z_v`` and the letters' direct load are not blocks of the build and are left out.

# Keyword arguments
- `level = 1.0`: the letter rate at which `bound` is read; `master = 1.0`: the master amplitude ``\bar z`` (no derivation
  stored: pass a record's own levels).
"""
function block_sizes(c::ProductParametrisation; level = 1.0, master = 1.0)
    d = length(c.lm)
    np = c.p
    nz = size(c.exponents, 1)
    deg = [sum(view(c.exponents, i, :)) for i in 1:nz]
    wm = _bs_word_weights(c)
    b = product_bounds(c; level, master)
    bp, bzm = _pp_monomial_bounds(c, b)
    acc = Dict{Tuple{Symbol, Int, Int, Int}, Vector{Float64}}()     # (part, row, degree, letters) => [terms, Σcoef², Σbound²]
    add!(part, row, i, m, coef, extra, plus = 0) = begin
        key = (part, row, deg[i], c.mono_letters[m] + plus)
        v = get!(acc, key, zeros(3))
        v[1] += 1
        v[2] += abs2(abs(coef) * wm[m])
        v[3] += abs2(abs(coef) * bp[m] * bzm[i] * extra)
    end
    for col in axes(c.obs, 2)
        i = (col - 1) ÷ np + 1
        s = col - (i - 1) * np
        for q in nzrange(c.obs, col)
            add!(:sensor, s, i, rowvals(c.obs)[q], nonzeros(c.obs)[q], 1.0)
        end
    end
    for col in axes(c.rows, 2)
        i = (col - 1) ÷ d + 1
        v = col - (i - 1) * d
        for q in nzrange(c.rows, col)
            add!(:master, v, i, rowvals(c.rows)[q], nonzeros(c.rows)[q], 1.0)
        end
    end
    for l in eachindex(c.grows), col in axes(c.grows[l], 2)

        i = (col - 1) ÷ d + 1
        v = col - (i - 1) * d
        lv = level isa Number ? Float64(level) : Float64(level[l])
        for q in nzrange(c.grows[l], col)
            add!(:master, v, i, rowvals(c.grows[l])[q], nonzeros(c.grows[l])[q], lv, 1)   # (one more letter)
        end
    end
    if c.fields !== nothing
        W0 = c.fields.W[1]
        for (j, (P, g)) in enumerate(c.fields.cols)
            nw = norm(view(W0, :, j))
            key = (:field, 0, deg[g], c.mono_letters[P])
            v = get!(acc, key, zeros(3))
            v[1] += 1
            v[2] += abs2(nw * wm[P])
            v[3] += abs2(nw * bp[P] * bzm[g])
        end
    end
    out = [(; part = k[1], row = k[2], degree = k[3], letters = k[4],
               terms = Int(v[1]), coefficient = sqrt(v[2]), bound = sqrt(v[3]))
           for (k, v) in acc]
    sort!(out; by = x -> (x.part, x.row, x.letters, x.degree))
    return out
end
