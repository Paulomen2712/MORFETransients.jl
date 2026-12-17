# =============================================================================
# (v) The stalled midpoint fixed point and its Newton–Krylov fallback
# =============================================================================
#
# The blade's white rotation letter multiplies the stiffness, and on a large increment the
# midpoint map `u ↦ Φ(u)` of a stiff mode stops contracting: its Jacobian through the letter
# is `(Δt/4) A⁻¹ f K ΔB`, `A = M + ½ΔtC + ¼Δt²K`, which for `Δt ω ≫ 1` tends to `f ΔB / Δt`
# and so grows when `substeps` shrinks the step. The fixture pencil's second mode (ω ≈ 5) at
# `Δt = 0.5` with `f ΔB = 1` puts that factor above one: the sweeps cannot converge at any
# count, and Newton–Krylov on the same map's residual must (Anderson
# acceleration, tried first, stalled on the blade where the sweeps' spectral radius reached 20).

# `M ẍ + C ẋ + K(1 + f Ḃ) x + κ x₁³ e₁ = 0`: the cubic of `two_dof_cubic` and the stiffness
# letter of `two_dof_multiplicative` on one model.
function two_dof_duffing_parametric(fraction::Real)
    stiffness, damping, mass = reference_pencil()
    base = NthOrderModel(reference_pencil(), (reference_cubic(),), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base;
        linear_terms = (-ComplexF64(fraction) * stiffness, zero(stiffness)))
    return StochasticFullOrderModel(base, (noise,))
end

# The package's sweeps alone, `sweeps` of them, on one step: the map of
# `_implicit_midpoint_step!` written out (the force impulse is the package's own), so the test
# can show the stall the fallback exists for.
function plain_sweeps(model, x, v, column, sweeps)
    FR = MORFETransients.FullOrderReference
    base = FR._reference_base(model)
    stiffness, damping, mass = base.linear_terms
    degrees = FR._reference_max_degree(model)
    dt = real(column[1])
    factor = lu(mass + (dt / 2) * damping + (dt^2 / 4) * stiffness)
    rhs = -dt * (stiffness * x) - dt * (damping * v) - (dt^2 / 2) * (stiffness * v)
    mx, mv = x + (dt / 2) * v, copy(v)
    force, work = zero(x), zero(x)
    deviation = Inf
    for _ in 1:sweeps
        FR._force_impulse!(force, work, model, base, (mx, mv), column, dt, [0.0], degrees)
        update = factor \ (rhs + force)
        nv = v + update / 2
        nx = x + (dt / 2) * nv
        deviation = max(maximum(abs, nv - mv), maximum(abs, nx - mx)) /
                    max(maximum(abs, nv), maximum(abs, nx), 1.0)
        mx, mv = nx, nv
        isfinite(deviation) || return Inf          # the sweeps diverge (the cubic makes it overflow)
    end
    return deviation
end

# The midpoint equations of one step, as residuals: `x⁺ − x − Δt v_mid` and
# `M(v⁺ − v) − (−K x_mid − C v_mid)Δt − ΔF(x_mid, v_mid)`, relative to the step's size.
function midpoint_residual(model, x, v, xp, vp, column)
    FR = MORFETransients.FullOrderReference
    base = FR._reference_base(model)
    stiffness, damping, mass = base.linear_terms
    dt = real(column[1])
    mx, mv = (x + xp) / 2, (v + vp) / 2
    force, work = zero(x), zero(x)
    FR._force_impulse!(force, work, model, base, (mx, mv), column, dt, [0.0],
        FR._reference_max_degree(model))
    r1 = xp - x - dt * mv
    r2 = mass * (vp - v) - (-(stiffness * mx) - damping * mv) * dt - force
    return max(maximum(abs, r1), maximum(abs, r2)) / max(maximum(abs, vp - v), 1.0)
end

@testset "(v) the stalled midpoint and its Newton–Krylov fallback" begin
    model = two_dof_duffing_parametric(0.5)
    x0 = ComplexF64[0.3, 0.2]
    v0 = ComplexF64[0.0, 0.1]
    y0 = hcat(x0, v0)

    # A stall: Δt = 0.5, ΔB = 2 (f ΔB = 1). 320 sweeps — the fallback's whole budget at the
    # default 32 — leave the sweeps far from converged; the package's step converges.
    stalled = reshape([0.5, 2.0], 2, 1)
    @test plain_sweeps(model, x0, v0, vec(stalled), 320) > 1.0e-3
    trajectory = integrate_full_order(model, y0, stalled;
        external_state = [0.0], max_iterations = 32, fixed_point_tol = 1.0e-12)
    xp, vp = trajectory[:, 1, end], trajectory[:, 2, end]
    @test all(isfinite, xp) && all(isfinite, vp)
    @test midpoint_residual(model, x0, v0, xp, vp, vec(stalled)) < 1.0e-9

    # Where the sweeps converge, the fallback reaches the same step: two sweeps hand an
    # unconverged iterate to the fallback, sixty converge alone; at a tolerance of 1e-14
    # the two steps agree to 1e-12.
    easy = reshape([0.05, 0.1], 2, 1)
    swept = integrate_full_order(model, y0, easy;
        external_state = [0.0], max_iterations = 60, fixed_point_tol = 1.0e-14)
    accelerated = integrate_full_order(model, y0, easy;
        external_state = [0.0], max_iterations = 2, fixed_point_tol = 1.0e-14)
    @test maximum(abs, swept[:, :, end] - accelerated[:, :, end]) <= 1.0e-12

    # A run whose sweeps converge never reaches the fallback: a budget of one more sweep
    # changes no bit.
    path = vcat(fill(0.01, 1, 200), 0.1 .* randn(MersenneTwister(5), 1, 200))
    a = integrate_full_order(model, y0, path; external_state = [0.0], max_iterations = 32)
    b = integrate_full_order(model, y0, path; external_state = [0.0], max_iterations = 33)
    @test a == b
end
