"""
Module `ResponseStatistics`: the mean and variance of the response under a Brownian load without sample paths, and the one
spectral estimator with its exact expectation.

[`word_moments`](@ref) gives the mean and variance of readouts under one Brownian load letter, also one that multiplies the state,
from the words of up to three letters, without sampling (Appendix D.6 of the thesis, Moments without sampling; Example D.1).
[`welch_density`](@ref) is the one estimator (Welch with a periodic Hann window, half overlap, each segment's mean removed) and
[`expected_welch`](@ref) its exact mean for a line spectrum, so that a closed form and a sampled spectrum meet through the same
window; [`band_error`](@ref) and [`sampling_floor`](@ref) compare them. The example `examples/statistics/estimator.jl` shows the
estimator against its exact mean.

| File | Contents |
|:-----|:---------|
| `ResponseStatistics.jl` | this file |
| `Transforms.jl` | `dft`, `idft`, `rdft` of any length and `convolve`, without a package dependency |
| `Estimator.jl` | `periodic_hann`, `welch_density`, `expected_welch`, `band_error`, `sampling_floor` |
| `WordMoments.jl` | `word_moments` |

Units: angular frequency throughout; densities per (radian per unit time), one-sided.
"""
module ResponseStatistics

using LinearAlgebra

export dft, idft, rdft, convolve
export periodic_hann, welch_density, expected_welch, band_error, sampling_floor
export word_moments                     # Appendix D.6's moments under a load that multiplies the state

include("Transforms.jl")
include("Estimator.jl")
include("WordMoments.jl")

end # module
