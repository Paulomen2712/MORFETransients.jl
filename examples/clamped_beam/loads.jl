# loads.jl (clamped beam): the hammer's force in micronewtons, time in microseconds
const PERIOD = 11.7                                # the first mode's period, rounded
const STEP, DURATION = 0.02, 60.0                  # about five periods
const SUBSTEPS = 2                                 # the full model's steps in one step of the reduced model
hammer(t) = 0 < t < 2 ? 600.0 * sin(π * t / 2)^2 : 0.0
