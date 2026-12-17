# chains

Chains of masses small enough to compute everything exactly: the size of the coefficients per degree and number of load letters,
one step of the convolutions under a Brownian load against the package's sampler,
and the product form against the series written word by word. **The thesis does not show these**, except one number: Appendix D
(the equivalence of the product form and the word form) quotes the largest difference, 4e-14, that `word_form_two_loads.jl`
prints. `walkthrough.jl` computes the chain's mean and variance of Appendix D.6, Example D.1, from the words and
checks them against the two numbers the thesis's figure plots; the website's page "Mean and variance of a chain" is made from it.

| script | what it does | time (one thread) |
|:--|:--|--:|
| `walkthrough.jl` | the mean and the variance of the tip from the words (Example D.1), then 1 000 sampled paths of the reduced model against them | about a minute |
| `chain_blocks.jl` | the number and the size of the coefficients of the six-mass chain, per degree and number of load letters | under a minute |
| `word_form_two_loads.jl` | three masses, two loads of which one multiplies the state: the product form against the word form | under a minute |
| `brownian_step.jl` | the exact covariance of one step of the one-letter convolutions against `integrate_product_noise` | under a minute |

None reads stored data. Run from this folder:

    julia --project=.. walkthrough.jl
    julia --project=.. chain_blocks.jl
    julia --project=.. word_form_two_loads.jl out=out    # writes out/word_form_two_loads.csv; out= is required
    julia --project=.. brownian_step.jl out=out/brownian draws=100000
