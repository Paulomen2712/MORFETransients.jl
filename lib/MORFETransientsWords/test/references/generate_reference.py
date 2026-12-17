#!/usr/bin/env python3
"""Generate the HDF5 oracle the example regressions compare against.

    python test/references/generate_reference.py

Writes ``examples/24_suspension_irregular_road_ou/data/reference.h5``.

What this generator may honestly claim
======================================

**A full nonlinear DPIM solve is not reproducible here, and an "oracle" that is a second
run of the same algorithm in another language is not an oracle.** So this file covers
only the sectors NumPy can compute *independently* of anything in ``src/``:

1. **Example 24's linear anchor family** — ``W_{0,(1,0^k)} = (B1^-1 A)^k B1^-1 G``. For a
   linear system with a constant diffusion this is closed form, so a matrix power and a
   solve reproduce it with no reference to the package's recurrence at all. This is the
   single strongest cross-implementation check available in the set.
2. **The analytic response** ``(i w B1 - A)^-1 G`` on a frequency grid, which is what the
   page's PSD figure is drawn from. Computed by a direct complex solve.
3. **Signature values by direct quadrature** for a stored deterministic increment matrix
   — an independent check on ``window_signatures``' Chen recurrence rather than on the
   solve.

Anything beyond those three stays as in-repo structural assertions, which is what
``test_example_21.jl`` and ``test_example_22.jl`` already do well.

File format
===========

The contract is fixed in ``examples/common/ReferenceIO.jl`` and repeated here so the two
cannot drift:

- one dataset per table, plus ``multiindices`` and ``words`` at the file root;
- every dataset carries an ``axis_order`` attribute naming its axes **as this writer sees
  them**, because HDF5.jl hands dimensions back reversed and without the attribute a
  transposed table compares as a numerical failure;
- labels are integer matrices, one **row** per label, ragged rows padded with ``-1``;
- the empty word is a legitimate label of width zero, i.e. an all-``-1`` row.

Datasets are written in the writer's own logical order — **not** transposed.
``load_reference`` applies the reversing permutation itself, so an array written here with
shape ``(word, coordinate)`` arrives in Julia as ``(coordinate, word)`` and is permuted
back to ``(word, coordinate)``. Transposing on the way out double-counts that and is
caught by ``_assert_axes_match_labels``, which is what the attribute exists for.

The one exception is ``quadrature_increments``: the natural NumPy layout is
``(channel, step)`` and the declared axis order is ``(step, channel)``, so *that* one is
transposed to match what it says about itself.
"""

from itertools import product
from pathlib import Path

import h5py
import numpy as np

# --------------------------------------------------------------------------------------
# Example 24's model, transcribed from `examples/24_suspension_irregular_road_ou/main.jl`.
# Kept as plain literals rather than parsed out of the Julia source: a generator that read
# the page would agree with it by construction and check nothing.
# --------------------------------------------------------------------------------------
M_S, M_U = 320.0, 40.0
K_S, K_T = 22_000.0, 200_000.0
C_S = 1_500.0
THETA, Q_ROAD = 25.0, 0.055

B1 = np.diag([1.0, 1.0, M_S, M_U, 1.0])
A = np.array([
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0],
    [-K_S, K_S, -C_S, C_S, 0.0],
    [K_S, -(K_S + K_T), C_S, -C_S, K_T],
    [0.0, 0.0, 0.0, 0.0, -THETA],
])
G = np.array([0.0, 0.0, 0.0, 0.0, Q_ROAD])

MAX_TAP = 5


def anchor_family():
    """`W_{0,(1,0^k)} = (B1^-1 A)^k B1^-1 G`, one row per k."""
    operator = np.linalg.solve(B1, A)
    current = np.linalg.solve(B1, G)
    rows = []
    for _ in range(MAX_TAP + 1):
        rows.append(current.copy())
        current = operator @ current
    return np.array(rows, dtype=np.complex128)


def analytic_response(omega):
    """`(i w B1 - A)^-1 G` — the exact resolvent the PSD figure is drawn from."""
    return np.array([
        np.linalg.solve(1j * w * B1 - A, G) for w in omega
    ], dtype=np.complex128)


# --------------------------------------------------------------------------------------
# Signatures by direct quadrature.
#
# Independent of `window_signatures` by construction: this is the definition
# `J_w = int_0^T J_{prefix(w)}(s) dx^{last(w)}(s)` evaluated by cumulative left-endpoint
# sums on the piecewise-linear path, not the Chen recurrence. The two agree to the
# quadrature order, which is what the regression asserts.
# --------------------------------------------------------------------------------------
def words_up_to_level(channels, level):
    """Every word over `{0, .., channels}` of length at most `level`, shortest first."""
    words = [()]
    frontier = [()]
    for _ in range(level):
        frontier = [w + (letter,) for w in frontier
                    for letter in range(channels + 1)]
        words.extend(frontier)
    return words


def iterated_integrals(increments, words):
    """`J_w` at the end of the path, by cumulative quadrature."""
    n_steps = increments.shape[1]
    # `values[w]` is the running J_w after each step; column 0 is the empty path.
    values = {(): np.ones(n_steps + 1)}
    for word in sorted(words, key=len):
        if not word:
            continue
        parent = values[word[:-1]]
        letter = word[-1]
        # Left-endpoint (Ito) plus half the increment (the trapezoidal correction) is the
        # Stratonovich midpoint reading, which is what the package integrates.
        contribution = increments[letter, :] * (parent[:-1] + parent[1:]) / 2.0
        values[word] = np.concatenate([[0.0], np.cumsum(contribution)])
    return values


def deterministic_increments(n_steps, dt):
    """A smooth two-channel increment matrix; row 0 is the drift channel."""
    times = (np.arange(n_steps) + 0.5) * dt
    increments = np.zeros((3, n_steps))
    increments[0, :] = dt
    increments[1, :] = np.sin(3.0 * times) * dt
    increments[2, :] = (0.4 + times) * dt
    return increments


def pad(rows, width, fill=-1):
    padded = np.full((len(rows), width), fill, dtype=np.int64)
    for index, row in enumerate(rows):
        padded[index, :len(row)] = row
    return padded


def main():
    here = Path(__file__).resolve().parents[2]
    target = here / "examples" / "24_suspension_irregular_road_ou" / "data"
    target.mkdir(parents=True, exist_ok=True)
    path = target / "reference.h5"

    anchors = anchor_family()
    omega = np.logspace(1.0, 4.0, 240)
    response = analytic_response(omega)

    n_steps, dt = 400, 0.0025
    increments = deterministic_increments(n_steps, dt)
    words = words_up_to_level(2, 3)
    integrals = iterated_integrals(increments, words)
    signature = np.array([integrals[w][-1] for w in words], dtype=np.complex128)

    # The anchor family is indexed by `(tap, coordinate)`; the *word* axis is the tap,
    # since tap `k` is the word `(1, 0^k)`. Labelling it that way is what lets
    # `reference_coefficient` address it by word.
    anchor_words = [(1,) + (0,) * k for k in range(MAX_TAP + 1)]

    with h5py.File(path, "w") as handle:
        # Written in this writer's own logical order. `load_reference` applies the
        # reversing permutation, so transposing here would double-count it — see the
        # module docstring, and `_assert_axes_match_labels`, which catches exactly that.
        dataset = handle.create_dataset("anchor_family", data=anchors)
        dataset.attrs["axis_order"] = ["word", "coordinate"]
        dataset.attrs["case"] = "24_suspension_irregular_road_ou"
        dataset.attrs["identity"] = "W_{0,(1,0^k)} = (B1^-1 A)^k B1^-1 G"

        dataset = handle.create_dataset("analytic_response", data=response)
        dataset.attrs["axis_order"] = ["frequency", "coordinate"]
        dataset.attrs["identity"] = "(i w B1 - A)^-1 G"

        dataset = handle.create_dataset("omega", data=omega)
        dataset.attrs["axis_order"] = ["frequency"]

        dataset = handle.create_dataset("quadrature_signature", data=signature)
        dataset.attrs["axis_order"] = ["word"]
        dataset.attrs["identity"] = "J_w by cumulative quadrature, not by Chen"

        dataset = handle.create_dataset("quadrature_increments", data=increments.T)
        dataset.attrs["axis_order"] = ["step", "channel"]

        # Labels: one row per label, ragged rows padded with -1. The empty word is a
        # legitimate label of width zero, hence an all -1 row.
        handle.create_dataset("words", data=pad(words, 3))
        handle.create_dataset("anchor_word_labels", data=pad(anchor_words, MAX_TAP + 1))
        # Example 24 has a two-variable master, so the multiindex labels are width 2.
        # Only the zero multiindex is needed — the anchor family lives there — but the
        # loader requires the dataset, and a set with one label is still a set.
        handle.create_dataset("multiindices", data=np.array([[0, 0]], dtype=np.int64))

    print(f"wrote {path}")
    print(f"  anchor_family        {anchors.shape}  taps 0..{MAX_TAP}")
    print(f"  analytic_response    {response.shape}")
    print(f"  quadrature_signature {signature.shape}  over {len(words)} words")


if __name__ == "__main__":
    main()
