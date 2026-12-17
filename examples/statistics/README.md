# The spectral estimator

`estimator.jl` shows the package's one spectral estimator, `welch_density`, against its exact mean, `expected_welch`, on a
stationary process with a line spectrum (three cosines with random phases), and the transforms the estimator rests on against a
direct sum. It needs no data and no full model.

```
julia --project=examples examples/statistics/estimator.jl
```

It prints the sampled and the exact variance, the band error of the mean density against the exact mean beside the sampling
floor of the records, the density at each line's bin, and the largest difference of `dft` from the direct sum. It takes a few
seconds once the package is compiled. It makes no number of the thesis: the estimator is the one through which a closed-form
spectrum and a sampled one are compared.
