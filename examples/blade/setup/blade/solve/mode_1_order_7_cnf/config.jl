(
    label = "mode_1_order_7_cnf",
    check = true, # true → pause after Phase 1 (resonance check) and ask [y/N]
    neig = 3,
    phys_modes = [1],
    max_degree = 3,
    forces = [
    # (frequency_mode = 3, shape_mode = 3, amplitude = 3),
        (frequency_mode = 1, shape_mode = 1, amplitude = 3),
    ],
    # Q[omega] := 1/(rayleigh_α/omega + rayleigh_β*omega)
    # rayleigh_α = omega/Q[omega]
    # STALE for the thesis: 72.5864/100 = ω₁/Q with Q = 100, a damping ratio of 0.5 % on mode 1 from the setup
    # this file came with, ten times the thesis's α = 0.0726 s⁻¹ (ζ₁ = 5.0e-4, Table 6.3). Not other units. Nothing of the thesis uses
    # it as it is: model.jl divides it by 10 and lib/blade_case.jl uses its own BLADE_ALPHA = 0.0725864, which the walkthrough's build
    # and its stored records have. The value is left as it was.
    rayleigh_α = 72.5864/100,# C = rayleigh_α*M
    rayleigh_β = 0.0,# C = rayleigh_β*K
    resonance = (
        style = :cnf,   # :cnf | :rnf | :graph
        tolerance_rel = 0.05   # relative: resonant if |λⱼ - s| < tol_rel·|λⱼ|
    )
)
