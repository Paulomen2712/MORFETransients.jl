
@doc raw"""
    resonance_screen(ops, master, kernel; master_order, joint_order, max_load_letters, kernel_levels = nothing, tol = 0.02, modes = SpectralPair[])
        -> (; ratios, growing, near_singular, decay, pass)

The pre-build screen of the product chart (thesis Statements 6.32 and 6.33), from the eigenvalues and a dry run, no solve:
- `ratios`: every kernel mode (and every extra mode of `modes`) whose frequency ratio ``|\lambda_j|/|\lambda_{\rm m}|`` to a master
  lies within `tol` (relative) of an integer ``k = 1, \dots, p`` (``p`` = `master_order`); ``k = 1`` is a twin of the master,
  ``k \ge 2`` an internal resonance of a letter-free block;
- `growing` (R3): the kept factors of blocks ``|\gamma| \ge 1`` whose rate ``\lambda_j - \lambda_\gamma`` has a non-negative real part
  (above ``-10^{-9}`` of the eigenvalues: growing or neutral)
  (they grow under any drive: the slave relaxes slower than ``|z|^{|\gamma|}`` decays);
- `near_singular` (R4): the source products whose shift ``s_Q = \lambda_\gamma + \mu_Q`` lies within `tol` of a master or kernel
  eigenvalue, short of an exact resonance (their solve is nearly singular); trivially resonant pairs (``s_Q - \lambda_j`` real, e.g.
  a ``(k, k)`` block on a slave's own factor) are not counted.
The dry run is an upper bound (it keeps every factor a drive could make). `decay` is the same condition on the whole master set ([`decay_condition`](@ref)), with the worst pair and monomial and the horizon in
master periods. `pass` is true when `ratios`, `growing` and `near_singular` are empty.
[`parametrise`](@ref) runs it before every build and warns when it fails.
"""
function resonance_screen(
        ops::ModelOperators, master, kernel::AbstractVector{SpectralPair};
        master_order::Integer, joint_order::Integer,
        max_load_letters::Integer, kernel_levels = nothing, tol::Real = 0.02,
        modes::AbstractVector{SpectralPair} = SpectralPair[],
        outer_tol::Real = 1.0e-8)
    c = product_parametrisation_count(ops, master, kernel; joint_order, master_order,
        max_load_letters, kernel_levels, screen_tol = tol, outer_tol)
    ratios = NamedTuple[]
    for (im, M) in enumerate(_masters(master)),
        (jj, K) in enumerate(vcat(collect(kernel), collect(modes)))

        r = abs(K.λ) / abs(M.λ)
        k = round(Int, r)
        (1 <= k <= master_order && abs(r - k) <= tol * k) &&
            push!(ratios, (; master = im, mode = jj, in_kernel = jj <= length(kernel),
                ratio = r, integer = k))
    end
    lv = kernel_levels === nothing ? nothing : [collect(Int, k) for k in kernel_levels]
    decay = decay_condition(
        _masters(master), kernel; joint_order, max_load_letters, levels = lv)
    return (; ratios, growing = c.growing,
        near_singular = c.near_singular, decay, outer = c.outer,
        pass = isempty(ratios) && isempty(c.growing) && isempty(c.near_singular) &&
               c.outer == 0)
end

function _screen_warn(sc)
    for x in sc.ratios
        @warn "pre-build screen: mode $(x.mode)$(x.in_kernel ? " (kernel)" : "") has frequency ratio $(round(x.ratio; sigdigits = 5)) to master " *
              "$(x.master), within the window of the integer $(x.integer)" *
              (x.integer == 1 ? " (a twin of the master)" : " (an internal resonance)")
    end
    if !isempty(sc.growing)                                     # (the worst rate and what it means)
        w = sc.growing[argmax([real(x.rate) for x in sc.growing])]
        @warn "pre-build screen (R3): $(length(sc.growing)) kept factor(s) do not decay, Re(λ_j − λ_γ) ≥ 0; the worst: rate $(w.rate) " *
              "(real part $(round(real(w.rate); sigdigits = 4))), slave pair of kernel entry $(w.kernel_entry), master monomial of element " *
              "$(w.element): valid while the master decays freely; a load that sustains the master makes this word grow" *
              (isfinite(sc.decay.horizon_periods) ?
               "; horizon $(round(sc.decay.horizon_periods; sigdigits = 3)) master periods (the set is not admissible)" :
               "")
    end
    if !isempty(sc.near_singular)
        w = sc.near_singular[argmin([x.relative for x in sc.near_singular])]
        @warn "pre-build screen (R4): $(length(sc.near_singular)) source shift(s) within the window of a $(w.of) eigenvalue; closest: " *
              "element $(w.element), shift $(w.shift) at $(round(100w.relative; sigdigits = 2)) % of $(w.eigenvalue)"
    end
    return nothing
end

# the free reduced dynamics of a letter-free chart cut at master order p, from z = (z0, z̄0), by RK4 at step h for N steps;
# returns the angular frequency of the first full turn of arg z₁ (linear interpolation of the crossing)
function _free_turn_frequency(pc::ProductParametrisation, p::Int, z0::Real, h::Real, N::Int)
    nz = size(pc.exponents, 1)
    R = [j <= 2nz && sum(pc.exponents[(j + 1) ÷ 2, :]) <= p ? pc.rows[1, j] :
         zero(ComplexF64) for j in 1:(2nz)]
    zm = zeros(ComplexF64, nz)
    function field(z)
        for i in 1:nz
            pa = pc.zmono_parent[i]
            zm[i] = pa == 0 ? one(ComplexF64) : zm[pa] * z[pc.zmono_var[i]]
        end
        f1 = pc.lm[1] * z[1]
        f2 = pc.lm[2] * z[2]
        for i in 1:nz
            f1 += zm[i] * R[2i - 1]
            f2 += zm[i] * R[2i]
        end
        return ComplexF64[f1, f2]
    end
    z = ComplexF64[z0, z0]
    θ0 = angle(z[1])
    θprev = 0.0
    for k in 1:N
        k1 = field(z)
        k2 = field(z .+ h / 2 .* k1)
        k3 = field(z .+ h / 2 .* k2)
        k4 = field(z .+ h .* k3)
        z = z .+ h / 6 .* (k1 .+ 2k2 .+ 2k3 .+ k4)
        Δ = angle(z[1] * cis(-θ0))
        θ = θprev + mod(Δ - θprev + π, 2π) - π        # unwrapped phase advance
        if θ >= 2π
            return 2π / (h * ((k - 1) + (2π - θprev) / (θ - θprev)))
        end
        θprev = θ
        # a cut that diverges has no turn to read; say so (NaN) instead of stepping on in NaN
        all(isfinite, z) || return NaN
    end
    return NaN                          # no full turn in N steps (the phase stalled or turned back): not readable either
end

@doc raw"""
    master_order_rule(ops, master; amplitude, tol = 0.01, cap = 9, steps = 400, cache_bytes = 0) -> NamedTuple

The default master-only order ``p``: the letter-free chart (deterministic MORFE) is built once to the order `cap`; for
``p = 3, 5, \dots`` the backbone's frequency shift ``\Delta\omega_p(a)`` is read from its free reduced dynamics cut at order
``p``, started at the sensor amplitude `amplitude` (first sensor row, leading order: ``|z| = a / (2|\lambda_{\rm m}|^k|c^{\mathsf T}\phi_{\rm m}|)``,
``k`` = 0, 1, 2 for a displacement, velocity or acceleration sensor),
as the frequency of the first full turn of the master coordinate (RK4, `steps` per linear period) minus
``\operatorname{Im}\lambda_{\rm m}``. The order is raised until ``|\Delta\omega_p - \Delta\omega_{p-2}| \le`` `tol`
``|\Delta\omega_p|``; returns that ``p``, the orders and shifts read, and the rule's inputs. When the rule does not converge below
`cap` (`converged = false`) the order returned is not the cap but the highest odd order whose last increment
``|\Delta\omega_p - \Delta\omega_{p-2}|`` (``|\Delta\omega_3|`` for ``p = 3``) still decreases: past it the series in the order is not seen
to converge, and a chart built at the cap can diverge in finite time whatever the step; [`parametrise`](@ref) then flags the
chart outside its range. An order whose free run diverges or makes no full turn ends the rule there (`divergent` names it;
`nothing` otherwise), and the fallback reads the orders before it; when the order 3 already does, the rule throws.
The turn is free, so the amplitude decays during it (``|z|^2`` by ``e^{-x}``, ``x = -4\pi\operatorname{Re}\lambda_{\rm m} /
\operatorname{Im}\lambda_{\rm m}``): each shift is the backbone's at the turn's mean ``|z|^2``, a factor ``(1 - e^{-x})/x`` below
the start's; every order is read from the same start, so the comparison between orders is unaffected. The letter-free
elements' shifts ``\gamma_1\lambda_{\rm m} + \gamma_2\bar\lambda_{\rm m}`` are all distinct (a conjugate element is mirrored, with no
solve), so no factorisation is reused: `cache_bytes = 0` keeps only the one in use (on a mesh each is a large sparse LU).
"""
function master_order_rule(@nospecialize(ops::ModelOperators), master::SpectralPair;
        amplitude::Real, tol::Real = 0.01, cap::Integer = 9,
        steps::Integer = 400, cache_bytes::Real = 0.0)
    cap >= 3 || throw(ArgumentError("cap must be at least 3"))
    B = _pc_builder(
        ops, master, SpectralPair[], 1, Int(cap), 0, nothing, 0.0, cache_bytes, false)
    pc = _pc_plan(B,
        (; master_order = Int(cap), joint_degree = 1,
            master_rule = "the rule's build", degree_rule = "none"))
    _release!(B.cache)
    c = abs(_tdot(view(model_sensors(ops), :, 1), master.φ))
    c *= abs(master.λ)^_kind_slice(model_sensor_kinds(ops)[1])   # a velocity sensor reads |λ| times the displacement, an
    # a first sensor that does not see the master gave z0 = Inf and a misleading message
    c > 0 || throw(ArgumentError(
        "master_order_rule: the first sensor does not see the master (its reading of the master mode is $c), so an amplitude " *
        "at it gives no master amplitude; put a sensor that the master moves first"))
    z0 = amplitude / (2c)                                        # acceleration sensor |λ|² (repair r1, 2026-12-13)
    ω0 = imag(master.λ)
    h = 2π / ω0 / steps
    orders = Int[]
    shifts = Float64[]
    reached = Int(cap)
    converged = false
    divergent = nothing
    for p in 3:2:Int(cap)
        f = _free_turn_frequency(pc, p, z0, h, 3steps)
        if !isfinite(f)                 # the order-p cut leaves the range within the turn: fall back on the orders read
            divergent = p
            isempty(orders) && throw(ArgumentError("master_order_rule: already the order-3 free reduced dynamics makes no " *
                "full turn at amplitude $amplitude (it diverges or stalls): the amplitude is outside the chart's range"))
            break
        end
        push!(orders, p)
        push!(shifts, f - ω0)
        if length(shifts) >= 2 &&
           abs(shifts[end] - shifts[end - 1]) <= tol * abs(shifts[end])
            reached = p
            converged = true
            break
        end
    end
    converged || (reached = _order_fallback(orders, shifts))
    return (; order = reached, converged, orders, shifts,
        amplitude = Float64(amplitude), tol = Float64(tol), cap = Int(cap), divergent)
end

# the order to build at when the rule does not converge below its cap: the highest odd order whose last increment
# |s_p - s_{p-2}| (|s_3| for p = 3) still decreases — beyond it the series in the order is no longer seen to converge
function _order_fallback(orders::AbstractVector{<:Integer}, shifts::AbstractVector{<:Real})
    inc = [k == 1 ? abs(shifts[1]) : abs(shifts[k] - shifts[k - 1])
           for k in eachindex(shifts)]
    best = 1
    for k in 2:length(shifts)
        inc[k] < inc[k - 1] || break
        best = k
    end
    return Int(orders[best])
end

@doc raw"""
    joint_order_rule(ops, master, kernel; max_load_letters, budget = 1800.0, master_order = nothing, kernel_levels = nothing,
                       cap = 7) -> NamedTuple

The default joint degree ``q`` of the word blocks: the largest ``q \ge 3`` (up to `cap`) whose build fits `budget` seconds,
counted before building ([`product_parametrisation_count`](@ref)) and priced with one measured factorisation of ``L(s)`` at
``s = 2\lambda_{\rm m}``, one back-substitution, one ``f_2`` and one ``f_3`` evaluation; the top degree's adjoint is
priced as ``\min(\text{top shifts}, 4(m + 1))`` factorisations for ``m`` kernel pairs; the letter-free blocks are counted to
``\max(p, q)`` (`master_order` ``= p``, or ``q`` when not given). At least 3 even when 3 exceeds the budget (said in the
report). Returns ``q``, the budget, the unit costs and one estimate per degree tried.
"""
function joint_order_rule(@nospecialize(ops::ModelOperators), master,
        kernel::AbstractVector{SpectralPair}; max_load_letters::Integer,
        budget::Real = 1800.0, master_order = nothing, kernel_levels = nothing, cap::Integer = 7)
    n = model_dofs(ops)
    u = ComplexF64[sin(0.37k) + im * cos(0.91k) for k in 1:n] .* 1.0e-3
    v = ComplexF64[cos(0.53k) - im * sin(0.17k) for k in 1:n] .* 1.0e-3
    w = ComplexF64[sin(0.11k) * cos(0.29k) + im * sin(0.41k) for k in 1:n] .* 1.0e-3
    s0 = 2_masters(master)[1].λ
    _free_factorisation!(ops, dynamic_stiffness(ops, s0))
    tf = @elapsed F = dynamic_stiffness(ops, s0)
    ts = @elapsed F \ u
    _free_factorisation!(ops, F)
    force2(ops, u, v)
    t2 = @elapsed force2(ops, u, v)
    force3(ops, u, v, w)
    t3 = @elapsed force3(ops, u, v, w)
    m = length(kernel)
    est = NamedTuple[]
    chosen = 3
    fits3 = false
    for q in 3:Int(cap)
        pm = master_order === nothing ? q : max(Int(master_order), q)
        c = product_parametrisation_count(ops, master, kernel; joint_order = q,
            master_order = pm, max_load_letters, kernel_levels)
        adj = min(c.top_shifts, 4(m + 1))
        sec = (c.factorisations + adj) * tf + (c.solves + adj) * ts + c.f2 * t2 + c.f3 * t3
        push!(est, merge((; joint_degree = q), c, (;
            adjoint_estimate = adj, seconds = sec)))
        q == 3 && (fits3 = sec <= budget)
        sec <= budget ? (chosen = q) : break
    end
    return (; degree = chosen, fits = fits3 || chosen > 3,
        budget = Float64(budget), cap = Int(cap),
        unit = (; factorisation = tf, solve = ts, f2 = t2, f3 = t3), estimates = est)
end

@doc raw"""
    ProductOptions(; order_tol = 0.01, order_cap = 9, budget = 1800.0, degree_cap = 7, kernel_threshold = 0.95,
                 adjoint_tol = 1e-3, kernel_levels = nothing, memory = :auto, bordered_tol = 1e-8, adjoint_cap = 400,
                 kernel_readout = nothing, screen_tol = 0.02, outer_tol = 1e-8, zero_share = 1e-6, cache_bytes = nothing,
                 fields_limit = 4e9, shift_digits = 10, order_master = 1)

The tolerances of the product chart's rules and its memory handling, with their defaults:
- `order_tol`, `order_cap`: the master-order rule ([`master_order_rule`](@ref)): the backbone shift's change between
  consecutive odd orders, and the highest order tried;
- `budget` (seconds), `degree_cap`: the joint-degree rule ([`joint_order_rule`](@ref));
- `kernel_threshold`: the kernel rule's share of each load pattern's non-master static compliance energy ([`kept_slaves`](@ref));
- `adjoint_tol`: the residual at which the top degree's adjoint basis stops growing (`0`: every top shift solved exactly);
- `kernel_levels`: `nothing` (every kernel pair at every letter level) or one vector of kernel-pair indices per letter level,
  nested ``K_1 \supseteq K_2 \supseteq \dots`` (an element with ``r`` letters keeps the pairs of ``K_r`` only);
- `memory`: `:auto` (the default route) or `:memory` (everything in RAM, a 2 GB factor cache: the fastest when it fits);
- `bordered_tol`: a monomial whose shift lies within this (relative) of a master eigenvalue is solved by the bordered system
  (`1e-8`: exact inner resonances only; a larger value takes the nearly inner resonant backbone monomials bordered too, the same
  solution in exact arithmetic, better conditioned);
- `adjoint_cap`: the most samples of the top degree's adjoint basis (a build that stops at the cap warns);
- `kernel_readout`: `nothing` (the default: the kernel rule alone) or `:all` / a vector of sensor indices: the kernel rule
  united with its readout rule (the pairs the readout sees, `kernel_threshold` of the readout's static slave response;
  [`kept_slaves`](@ref), R3); only the rule form of [`parametrise`](@ref) (with `candidates`) reads it;
- `screen_tol`: the window of the pre-build screen (`resonance_screen`), which only warns (`0.02`; no derivation
  stored: an option);
- `outer_tol`: a monomial whose shift lies within this (relative) of a kernel eigenvalue is an outer resonance: the build stops
  with an `ArgumentError` (the slave must join the masters; with `screen = false` its solve is skipped instead) (`1e-8`, the
  build's numerical zero since the product chart was written; no derivation stored: an option);
- `zero_share`: a letter pattern with less than this share of its non-master static compliance energy in the kernel span is warned as
  zero (`1e-6`, which only warns; no derivation stored: an option);
- `cache_bytes`: the factor cache's size in bytes (`nothing`: the memory route's, 2e9 for `:memory`, 0.3e9 for `:auto`);
- `fields_limit`: the estimated bytes of kept fields above which `fields = true` is refused (`4e9`);
- `shift_digits`: the significant digits of a shift's key (`10`): shifts with the same key share one factorisation;
- `order_master`: with several masters, which one the master-order rule reads: an index (`1`, the first, the default) or
  `:all` (the rule on every master, the largest order kept; outside range when any does not converge).
`kernel_threshold` is also the warning threshold of the given-kernel share check (`kernel_share`).
None of them changes the method; `memory` does not change the chart at all.

```julia
reduced = parametrise(structure, master, [slave]; master_order = 5, joint_order = 3, max_load_letters = 2, options = MORFETransients.ProductOptions(budget = 600.0))
```
"""
Base.@kwdef struct ProductOptions
    order_tol::Float64 = 0.01
    order_cap::Int = 9
    budget::Float64 = 1800.0
    degree_cap::Int = 7
    kernel_threshold::Float64 = 0.95
    adjoint_tol::Float64 = 1.0e-3
    kernel_levels::Any = nothing
    memory::Symbol = :auto
    bordered_tol::Float64 = 1.0e-8
    adjoint_cap::Int = 400
    kernel_readout::Any = nothing
    screen_tol::Float64 = 0.02
    outer_tol::Float64 = 1.0e-8
    zero_share::Float64 = 1.0e-6
    cache_bytes::Union{Nothing, Float64} = nothing
    fields_limit::Float64 = 4.0e9
    shift_digits::Int = 10
    order_master::Union{Int, Symbol} = 1
end

# the internal keywords a ProductOptions stands for (the memory route, filled in from measurements)
function _option_keywords(o::ProductOptions, ops)
    o.memory in (:auto, :memory) ||
        throw(ArgumentError("memory must be :auto or :memory; got :$(o.memory)"))
    mem = o.cache_bytes !== nothing ? (; cache_bytes = o.cache_bytes) :
          o.memory === :memory ? (; cache_bytes = 2.0e9) : (; cache_bytes = 0.3e9)
    return (; order_tol = o.order_tol, order_cap = o.order_cap,
        budget = o.budget, degree_cap = o.degree_cap,
        adjoint_tol = o.adjoint_tol, kernel_levels = o.kernel_levels,
        bordered_tol = o.bordered_tol, adjoint_cap = o.adjoint_cap,
        screen_tol = o.screen_tol, outer_tol = o.outer_tol, zero_share = o.zero_share,
        kernel_threshold = o.kernel_threshold, fields_limit = o.fields_limit,
        shift_digits = o.shift_digits, order_master = o.order_master, mem...)
end

@doc raw"""
    parametrise(ops, master; candidates, max_load_letters = 2, amplitude = nothing, master_order = nothing,
                  joint_order = nothing, options = ProductOptions(), fields = false) -> ProductParametrisation
    parametrise(ops, master, kernel; max_load_letters = 2, amplitude = nothing, master_order = nothing,
                  joint_order = nothing, options = ProductOptions(), fields = false) -> ProductParametrisation

Builds the reduced model: the masters' equations of motion, and the other modes as a function of the masters and of the loads. One build
serves every history of the loads.

```julia
master, slave = spectral_pair(structure, modes[:, 1]), spectral_pair(structure, modes[:, 2])
reduced = parametrise(structure, master, [slave]; master_order = 5, joint_order = 3, max_load_letters = 2)
reduced = parametrise(structure, master; candidates = [slave], master_order = 5, joint_order = 3)    # the package chooses the kept slaves
```

# Arguments
- `ops`: the operators ([`SparseModelOperators`](@ref), or [`NthOrderModelOperators`](@ref) of a MORFE.jl model).
- `master`: the master pair (a [`SpectralPair`](@ref)), or a vector of master pairs (any number); the master coordinate is then
  ``z = (z_1, \dots, z_m, \bar z_1, \dots, \bar z_m)`` (`z0` of the evaluator in that order) and the default rule for ``p`` reads the first
  (the options' `order_master` names another, or `:all`).
- `kernel`: the kernel pairs (each brings ``\lambda_j`` and ``\bar\lambda_j``) and real eigenvalues (a `SpectralPair` with real
  ``\lambda``: one factor, its own conjugate).

# Keyword arguments
- `candidates`: the candidate pairs of the kernel rule (the first form).
- `amplitude`: the master amplitude the default rule for ``p`` reads (`nothing`: then `master_order` is needed).
- `master_order`: ``p``, or `nothing` for the default rule (needs `amplitude`).
- `joint_order`: ``q``, or `nothing` for the default rule.
- `max_load_letters`: the largest number of letters of an element.
- `options`: a [`ProductOptions`](@ref) — the rules' tolerances, `kernel_levels`, the memory setting.
- `fields = false`: keep every element's slave vectors, which the invariance residual reads; refused when they would take more
  than the options' `fields_limit` (4 GB).

# Returns
A [`ProductParametrisation`](@ref).

# Extended help

With `candidates` the kernel is chosen by the method's rule, [`kept_slaves`](@ref) (pairs from every letter's load united
with the pairs most coupled to the master; a warning names a letter left with no share); with `kernel` it is given.

The word chart of the structural model `ops` (a [`ModelOperators`](@ref)) on the master pair `master` with the kernel
pairs `kernel` (both [`SpectralPair`](@ref)s), graph style, in product form: no modal model, no expansion into words.
Two truncations: the master-only blocks ``(0, \gamma)`` (deterministic MORFE) to the order ``p``, ``2 \le |\gamma| \le p``,
and the word blocks ``(r, \gamma)`` with ``1 \le r \le`` `max_load_letters` letters to the joint degree ``q``,
``r + |\gamma| \le q``. Neither is fixed: `master_order` and `joint_order` set them, and when one is `nothing` its default
rule chooses it — ``p`` by [`master_order_rule`](@ref) at the target `amplitude` (tolerance and cap from `options`;
`amplitude` is then required), ``q`` by [`joint_order_rule`](@ref) within the options' `budget` seconds. The word
blocks read the letter-free blocks to order ``q`` (a one-letter block of degree ``q - 1`` reads them through the master's jump),
so ``p \ge q``: when either order comes from its rule, ``p`` is raised to ``q`` if needed; two given orders with ``p < q`` are an
error. When the rule for ``p`` does not converge below
`order_cap`, the chart is built at its fallback order (see [`master_order_rule`](@ref)) and flagged `outside_range` in its
`truncation`: the target amplitude is outside the range where the chart's series converges, and
[`range_indicator`](@ref MORFETransients.OnlineIntegration.range_indicator) tells, on a record, where the chart leaves it. The chosen orders, the rules and the flag are
kept in the chart's `truncation` and shown with it.

Elements are built in the triangular order (joint degree, then ``r``); per element:

* the time-channel sources — products of lower items through ``f_2``, ``f_3`` and the transport terms
  ``-D_z\Psi\, f`` — collected by monomial ``P``; their master shares are the reduced dynamics ``f_{e,P}``, and each
  slave part is one solve ``L(s_P)U = \sigma_P + (s_P M + C)\tau_P``, ``V = s_PU - \tau_P``, ``s_P = \lambda_\gamma + \mu_P``;
* the atoms: per letter, the driving channel (the letter's load at ``(1, 0)``, the master's direct load acting through the chart),
  minus the dB parts of the particular monomials, projected on the kernel modes; the part outside the kernel modes is
  dropped — the kernel truncation, the only approximation.

Three reductions are internal (the first two exact, the third to `adjoint_tol`): an element ``(r, (\gamma_2, \gamma_1))`` is the conjugate of ``(r, (\gamma_1,
\gamma_2))`` (mirrored, and one of each conjugate pair of products assembled inside a self-conjugate element);
``L(s)`` is factorised once per distinct rounded shift (conjugate-aware, least recently used out beyond
`cache_bytes`); at the top joint degree ``q`` no vector is stored — master rows and kernel shares need no solve, and the
sensor rows come from the adjoint ``y(s) = L(s)^{-\mathsf T} S`` on a real basis grown greedily on the residual
``\|L(s)y_r(s) - S\|/\|S\|`` until every unsampled top shift is below `adjoint_tol` (`0` samples every shift: the exact
top). A monomial whose shift is within `bordered_tol` (relative; ``10^{-8}`` by default) of a master eigenvalue (an inner
resonance) is solved by the
bordered system (its master row takes the resonant part). One within `outer_tol` of a kernel eigenvalue only (an outer
resonance) stops the build with an `ArgumentError` before any solve: a slave driven at its own eigenvalue is no function of the
masters and the load, so it must join the masters (Chapters 4 and 5). Only with `screen = false`, which skips the pre-build
count, is such a monomial's solve skipped instead, with its master row kept.
"""
function parametrise(@nospecialize(ops::ModelOperators), master,
        kernel::AbstractVector{SpectralPair}; max_load_letters::Integer = 2,
        amplitude = nothing, master_order = nothing, joint_order = nothing,
        options::ProductOptions = ProductOptions(),
        fields::Bool = false)
    return _parametrise_product(
        ops, master, kernel; letter_order = max_load_letters, amplitude, master_order,
        joint_degree = joint_order, _option_keywords(options, ops)..., fields)
end

# the full builder (every keyword: the rules' tolerances, kernel_levels, the memory handling, the internal label, the check
# and the trace); the public forms pass what `ProductOptions` holds
function _parametrise_product(@nospecialize(ops::ModelOperators), master,
        kernel::AbstractVector{SpectralPair}; master_order = nothing,
        joint_degree = nothing, letter_order::Integer = 2, amplitude = nothing,
        order_tol::Real = 0.01, order_cap::Integer = 9,
        budget::Real = 1800.0, degree_cap::Integer = 7, kernel_levels = nothing, adjoint_tol::Real = 1.0e-3,
        cache_bytes::Real = 2.0e9, kernel_rule::AbstractString = "given",
        kernel_check::Bool = true, screen::Bool = true,
        trace::Bool = false, store::Symbol = :memory, store_dir::AbstractString = tempdir(),
        free_vectors::Bool = false,
        field_bytes::Real = Inf, fields::Bool = false, general::Bool = false,
        bordered_tol::Real = 1.0e-8, adjoint_cap::Integer = 400,
        screen_tol::Real = 0.02, outer_tol::Real = 1.0e-8, zero_share::Real = 1.0e-6,
        kernel_threshold::Real = 0.95, fields_limit::Real = 4.0e9, shift_digits::Integer = 10,
        order_master::Union{Integer, Symbol} = 1)
    lshare = kernel_check && letter_order > 0 && !isempty(kernel) ?
             kernel_share(ops, master, kernel; zero_share, threshold = kernel_threshold) : Float64[]   # no kernel: projected on purpose
    if master_order === nothing
        amplitude === nothing &&
            throw(ArgumentError("master_order not given: its default rule needs the target amplitude (amplitude = …)"))
        # which master the rule reads (`order_master`, the first by default)
        ms = _masters(master)
        picks = order_master === :all ? collect(eachindex(ms)) :
                order_master isa Integer && 1 <= order_master <= length(ms) ? [Int(order_master)] :
                throw(ArgumentError("order_master must be :all or a master's index in 1:$(length(ms)); got $(repr(order_master))"))
        rules = [master_order_rule(ops, ms[k]; amplitude, tol = order_tol, cap = order_cap) for k in picks]
        mr = rules[argmax([r.order for r in rules])]
        p = mr.order
        outside = any(r -> !r.converged, rules)
        mrule = "default rule: backbone shift at amplitude $(mr.amplitude) changes by ≤ $(mr.tol) between consecutive odd orders" *
                (mr.converged ? "" :
                 ", NOT reached below the cap $(mr.cap): built at the highest order whose last increment still " *
                 "decreases; outside range") *
                (mr.divergent === nothing ? "" : "; the free run at order $(mr.divergent) diverged") *
                "; shifts $(mr.shifts) at orders $(mr.orders)"
    else
        p = Int(master_order)
        mrule = "given"
        outside = false
    end
    if joint_degree === nothing
        dr = joint_order_rule(ops, master, kernel; max_load_letters = letter_order, budget,
            master_order = p, kernel_levels, cap = degree_cap)
        q = dr.degree
        drule = "default rule: largest q ≥ 3 within $(dr.budget) s, counted before building " *
                "(estimates $(join([string(e.joint_degree, ": ", round(e.seconds; digits = 1), " s") for e in dr.estimates], ", ")))" *
                (dr.fits ? "" : "; q = 3 EXCEEDS the budget")
        # say the order chosen, and that it depends on the machine (no default changed)
        @info "joint order q = $q chosen by the default rule (budget $(dr.budget) s, cap $(dr.cap))\n" *
              "this choice depends on the machine: the rule times one factorisation, one solve and one force evaluation " *
              "here, so another machine may choose another q; pass joint_order = $q to build the same chart anywhere"
    else
        q = Int(joint_degree)
        drule = "given"
    end
    if letter_order > 0 && p < q && (master_order === nothing || joint_degree === nothing)
        mrule *= "; raised from $p to q = $q, which the word blocks read"
        p = q
    end
    sc = nothing
    if screen                                                           # the screen only reads; it never stops a build
        try
            sc = resonance_screen(ops, master, kernel; master_order = p, joint_order = q,
                max_load_letters = letter_order, kernel_levels, tol = screen_tol, outer_tol)
            _screen_warn(sc)
        catch err
            err isa InterruptException && rethrow()
            @warn "pre-build screen failed ($(sprint(showerror, err))); building without it"
            sc = nothing
        end
    end
    if fields                                                           # the kept fields' memory, estimated before the build
        c = product_parametrisation_count(ops, master, kernel; joint_order = q,
            master_order = p, max_load_letters = letter_order, kernel_levels)
        est = 2.0 * (c.particular + c.atoms + 2length(_masters(master))) *
              model_order(ops) * model_dofs(ops) * 16
        @info "parametrise(fields = true): about $(round(est / 1e6; digits = 1)) MB of kept fields " *
              "($(c.particular) particular monomials, $(c.atoms) atoms, n = $(model_dofs(ops)); mirrored elements counted twice)"
        est > fields_limit &&
            throw(ArgumentError("fields = true would keep about $(round(est / 1e9; digits = 1)) GB (> 4 GB): refused"))
        store = :memory
        free_vectors = false
    end
    # an exact outer resonance stops the build: a slave driven at its own eigenvalue is not a function of
    # the masters and the load, so it must be a master (the master rule adds it); found by the pre-build count, before any solve
    sc === nothing || sc.outer == 0 ||
        throw(ArgumentError(_outer_message(sc.outer, outer_tol)))
    B = _pc_builder(ops, master, kernel, q, p, Int(letter_order),
        kernel_levels, adjoint_tol, cache_bytes, false; trace,
        store, store_dir, free_vectors, field_bytes, keep_fields = fields,
        general, bordered_tol, adjoint_cap, outer_tol, shift_digits)
    pc = _pc_plan(B,
        (; master_order = p, joint_degree = q, master_rule = mrule,
            degree_rule = drule, outside_range = outside,
            kernel_pairs = length(kernel), kernel_eigenvalues = ComplexF64[k.λ for k in kernel], kernel_rule, letter_kernel_share = lshare,
            screen = sc === nothing ? nothing :
                     (;
                pass = sc.pass, ratios = length(sc.ratios), growing = length(sc.growing),
                near_singular = length(sc.near_singular))))
    _release!(B.cache)
    B.store === nothing || (foreach(E -> empty!(E.item_s), B.E); _release_store!(B.store))
    nouter = B.nresonant - B.nbordered                                  # with the screen off: found by the build itself
    nouter > 0 && throw(ArgumentError(_outer_message(nouter, outer_tol)))
    return pc
end

function _outer_message(n, tol)
    "parametrise: $n source monomial(s) meet a kernel eigenvalue (an exact outer resonance, relative distance below " *
    "$(tol)): that slave is driven at its own eigenvalue and is not a function of the masters and the load. Add the slave pair to " *
    "the masters (master_rule adds it as an obligation, `added`). The build stops"
end

# the rule form: the kernel by kept_slaves over the candidates
function parametrise(@nospecialize(ops::ModelOperators), master;
        candidates::AbstractVector{SpectralPair}, max_load_letters::Integer = 2,
        amplitude = nothing, master_order = nothing, joint_order = nothing,
        options::ProductOptions = ProductOptions(), fields::Bool = false)
    kr = _kernel_modes(ops, master, candidates; threshold = options.kernel_threshold,
        readout = options.kernel_readout,
        zero_share = options.zero_share)
    rule = "default rule (kernel_modes): letters' g⁰ and G¹·master shape ∪ the master's quadratic coupling, " *
           "$(round(100options.kernel_threshold; digits = 1)) % of each pattern's non-master static compliance energy; candidates " *
           string(kr.index) * " of $(length(candidates))"
    haskey(kr, :rules) &&
        (rule *= "; united with the readout rule (sensors $(kr.rules.sensors)): compliance $(kr.rules.compliance), readout $(kr.rules.readout), added $(kr.rules.added)")
    pc = _parametrise_product(
        ops, master, kr.kernel; letter_order = max_load_letters, amplitude, master_order,
        joint_degree = joint_order, _option_keywords(options, ops)...,
        kernel_rule = rule, fields)
    return ProductParametrisation(
        (getfield(pc, f) for f in fieldnames(ProductParametrisation)[1:(end - 1)])...,
        haskey(kr, :rules) ?
        merge(pc.truncation,
            (; kernel_index = kr.index, kernel_patterns = kr.patterns,
                kernel_rules = kr.rules)) :
        merge(pc.truncation, (; kernel_index = kr.index, kernel_patterns = kr.patterns)))
end
