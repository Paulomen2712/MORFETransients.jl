# What goes wrong and why

The messages a user meets, what each means, and what to do. The build prints most of them before it solves anything, from the
eigenvalues and a dry run of its plan (the *pre-build screen*).

## Warnings of the build

**`pre-build screen: mode j has frequency ratio r to master m, within the window of the integer k (an internal resonance)`.**
A mode's frequency is within 2 % of an integer multiple of a master's. The coefficients of that mode then come from a nearly
singular solve and grow as the ratio nears the integer. The arch prints it for its mode 2, at 2.97 times master 3, and still meets
its gate. If the error is large, make that mode a master.

**`pre-build screen (R3): N kept factor(s) do not decay, Re(λ_j − λ_γ) ≥ 0 … horizon T master periods`.** Some convolutions do not
meet the condition for bounded convolutions (see [the method](../method.md)): the kept slave decays more slowly than the monomial
beside it. Under a load that keeps the masters moving, these convolutions grow, and the model holds for about the horizon it
prints. Fix it with a lower `joint_order`, fewer fast masters, or other kept slaves. On the two masses without the coupling damper
the error stays near ``10^{-3}`` for about nine horizons.

**`pre-build screen (R4): N source shift(s) within the window of a kernel eigenvalue`.** A rate the build has to solve at lies within
2 % of an eigenvalue: a near resonance between a load term and a kept slave. The solve is nearly singular and its coefficient large.
The arch prints it and meets its gate.

**`kernel_modes: the n candidates carry … of the static compliance energy`** (printed by [`kept_slaves`](@ref)). The load lies
mostly outside the candidate modes. Pass more candidates, higher modes in particular.

**`letter l has zero share in the kernel`.** A load drives none of the kept slaves. Its effect on the slaves is then lost. Check its
`Load` and the candidate modes.

**`spectral_pair: the right mode of λ is not finite (or is zero); it is replaced by the null vector`.** The eigensolver returned a
mode that is not finite. The package replaces it by the null vector of the pencil at that eigenvalue. This happens on Windows with
some versions of the linear algebra library (test set N6 in `test/core/test_core_native_morfe.jl`).

## Results that are wrong without a message

**The error grows with the load.** The parametrisation is a series about the rest position. Every series has a range: the car's
reduced model follows the full car up to road level 5 (thesis Section 6.2.3); at level 8 its power in the wheel's band is a fifth too
large, and at level 10 an order of magnitude too large.
Raise `joint_order` and `max_load_letters` together, or accept a smaller range.

**The response folds.** The graph style ends where the manifold folds over the master subspace. At large amplitudes of the masters
the series diverges there, whatever its order.

**A long record drifts.** With equal decay rates for all modes (mass-proportional damping) some convolutions grow slowly. The
blade's model is for records short against 318 master periods.

**The load projected looks fine on the masters and wrong at the sensors.** The usual reduced model loses the slaves' own answer to
the load: the base shear of the tower (21 % error) or the band of the car's wheel. Keep the slaves the load drives.

## Runs

**"Failure artifact: morfetransients_data" appears, and then a second download.** Nothing is wrong: Julia asks its own package
server first, which does not have the data, and then downloads them from this package's release page.

**A walkthrough stops with one sentence about the stored data.** The download at its first run failed. The sentence gives the address:
download the file by hand and unpack it into `examples/data`, or anywhere and set `MORFE_THESIS_DATA` to its folder.
`examples/data_files.txt` lists the files each walkthrough reads.

**`no plots: could not start python3`.** The plots need Python with numpy and matplotlib. Set `PYTHON` to such a Python. The CSV
file and the numbers do not change.

**The first run is slow.** Julia compiles the package on its first use, about two minutes, and the examples' environment much longer
on its first instantiation.

**A build takes much memory.** The number of terms grows fast with `max_load_letters` and the number of kept slaves. The arch's build
peaks at 2.2 GB. Count first with [`product_parametrisation_count`](@ref).

**Numbers differ in the fourth digit on another machine.** An identification is a long chain of floating point operations, and
round-off takes another path on another machine or with another linear algebra library. The hammer beam's test errors differ in the
fourth or fifth digit between a Mac and Windows. The builds and the reduced models print the same digits on both.

## The identification

**The identified model fails at larger amplitudes.** It learns the masters' frequency and damping only up to the amplitude its training
records reach. Train on records as large as those you predict.

**The rejected terms.** The validation records accept or reject a set of terms as a whole. A rejected set means the terms did not lower
the error on the validation records.
