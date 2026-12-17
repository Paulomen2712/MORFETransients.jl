# Errors.jl (examples/common): the relative error of a history against a reference, as every example scores it: the discrete
# L2 norm of the difference over the samples, divided by that of the reference (the error of Section 3.5, Invariance error, and Section
# 6.1, Models and error measures).
using LinearAlgebra: norm

"relative_l2(y, r): ‖y − r‖₂ / ‖r‖₂ of a history y against a reference r sampled at the same times (same length)."
relative_l2(y, r) = norm(y .- r) / norm(r)

"""relative_l2_common(y, r; nonfinite = NaN): the same over the first min(length(y), length(r)) samples (a history and a
reference of different lengths are compared on what both have); `nonfinite` when y is not finite there (a run that blew up)."""
function relative_l2_common(y, r; nonfinite = NaN)
    m = min(length(y), length(r))
    all(isfinite, view(y, 1:m)) || return nonfinite
    return norm(y[1:m] .- r[1:m]) / norm(r[1:m])
end
