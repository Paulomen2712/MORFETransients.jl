"""
Logging helpers for the turbine-blade drivers.

Provides TeeIO (stdout + file) and structured print functions so the
main driver can delegate all verbose output in one call per section.

**These helpers do not number their sections.** They used to print `§1`…`§5`, which
collided with whatever numbering the calling driver used for its own sections — the
stochastic page had two `§2`s and two `§3`s in one log. The driver owns the numbering;
these print a label and nothing else.
"""

using Printf
# the figure metrics (examples/common/FigureMetrics.jl)
isdefined(Main, :FigureMetrics) || Base.include(Main, joinpath(
    @__DIR__, "..", "..", "..", "..", "common", "FigureMetrics.jl"))
using Main.FigureMetrics

# -----------------------------------------------------------------------
# TeeIO
# -----------------------------------------------------------------------

struct TeeIO <: IO
    a::IO
    b::IO
end
function Base.unsafe_write(t::TeeIO, p::Ptr{UInt8}, n::UInt)
    (unsafe_write(t.a, p, n); unsafe_write(t.b, p, n); n)
end
Base.write(t::TeeIO, x::UInt8) = (write(t.a, x); write(t.b, x);)
Base.flush(t::TeeIO) = (flush(t.a); flush(t.b))

"""
	open_log(results_dir) -> (out::TeeIO, log::IOStream)

Open `results_dir/summary.log` for writing and return a TeeIO that mirrors
all output to both stdout and the log file.  Call `close_log(log)` at the end.
"""
function open_log(results_dir::String)
    mkpath(results_dir)
    log = open(joinpath(results_dir, "summary.log"), "w")
    return TeeIO(stdout, log), log
end

close_log(log::IO) = close(log)

# -----------------------------------------------------------------------
# Section helpers
# -----------------------------------------------------------------------

const _SEP = "=" ^ 70
const _DASH = "-" ^ 70

# An absolute path in a committed log is one machine's, and the one on record was
# `/home/...`. Print the path from the example directory down, which is the
# part a reader can act on.
function _relative_results(results_dir)
    marker = "30_turbine_blade"
    parts = splitpath(String(results_dir))
    index = findlast(isequal(marker), parts)
    return index === nothing ? String(results_dir) : joinpath(parts[index:end]...)
end

# The blade is titanium in SI: the mesh extent is 1.006 m, `E` is 1.04e11 Pa and `ρ` is
# 4400 kg/m³. The header used to read `isotropic polysilicon` in `mm·kg·s`, with `MPa` and
# `kg/mm³` labels on numbers that are neither — inherited from the arch example.
function _print_material(out, E, ν, ρ, λ, μ)
    println(out, "Material: titanium alloy (Ti-6Al-4V), SI units (m·kg·s)")
    @printf(out,
        "  E = %.4g Pa,  ν = %.2f,  ρ = %.4g kg/m³  →  λ = %.4g Pa,  μ = %.4g Pa\n",
        E, ν, ρ, λ, μ)
end

function print_header(out, cfg, ROM, N_EXT, NVAR, E, ν, ρ, λ, μ, results_dir)
    println(out)
    println(out, _SEP)
    println(out, "MORFE.jl — turbine blade  |  $(cfg.label)")
    println(out, _DASH)
    @printf(out, "  Phys. master modes : %s   ROM = %d,  N_EXT = %d,  NVAR = %d\n",
        cfg.phys_modes, ROM, N_EXT, NVAR)
    @printf(out, "  max_degree = %d,  neig = %d\n", cfg.max_degree, cfg.neig)
    @printf(out, "  Rayleigh:  α = %.4g,  β = %.4g\n", cfg.rayleigh_α, cfg.rayleigh_β)
    if isempty(cfg.forces)
        println(out, "  External forcing: none (autonomous)")
    else
        for f in cfg.forces
            @printf(out, "  Force: Ω from mode %d, shape from mode %d, amp = %.4g\n",
                f.frequency_mode, f.shape_mode, f.amplitude)
        end
    end
    @printf(out, "  Resonance: style = %s,  tol_rel = %g\n",
        cfg.resonance.style, cfg.resonance.tolerance_rel)
    println(out, "  Results → $(_relative_results(results_dir))")
    println(out, _SEP)
    println(out)
    _print_material(out, E, ν, ρ, λ, μ)
end

function print_header(out, E, ν, ρ, λ, μ, results_dir)
    println(out)
    println(out, _SEP)
    println(out, "MORFE.jl — turbine blade")
    println(out, _DASH)
    println(out, "  Results → $(_relative_results(results_dir))")
    println(out, _SEP)
    println(out)
    _print_material(out, E, ν, ρ, λ, μ)
end

function print_mesh_info(out, mesh_path, n_cells, n_nodes, n_dofs, n_constrained, n_free)
    println(out, "\nMesh: $(basename(mesh_path))")
    @printf(out, "     %d P18 cells,  %d nodes\n", n_cells, n_nodes)
    println(out, "\nFEM: P18 quadratic prism (54 DOFs/cell)")
    @printf(out, "     %d total DOFs,  %d constrained,  %d free\n", n_dofs, n_constrained,
        n_free)
end

function print_mode_table(out, eigenvalues, master_indices)
    n_phys = length(eigenvalues) ÷ 2
    println(out, "\nEigenproblem  ($n_phys physical mode pairs)")
    println(out, "     " * "-"^62)
    @printf(out, "     %3s  %8s  %-20s  %-14s  %s\n",
        "Phys", "EV idx", "σ (decay)", "f (Hz)", "ω (rad/s)")
    println(out, "     " * "-"^62)
    for n in 1:n_phys
        λ = eigenvalues[2n - 1]
        mark = (2n-1) ∈ master_indices ? "  ← MASTER ★" : ""
        @printf(out, "     %3d   %2d,%2d   %+.6e   %12.4f   %14.4f%s\n",
            n, 2n-1, 2n, real(λ), imag(λ)/(2π), imag(λ), mark)
    end
    println(out, "     " * "-"^62)
end

function print_mode_table(out, eigenvalues)
    n_phys = length(eigenvalues) ÷ 2
    println(out, "\nEigenproblem  ($n_phys physical mode pairs)")
    println(out, "     " * "-"^62)
    @printf(out, "     %3s  %8s  %-20s  %-14s  %s\n",
        "Phys", "EV idx", "σ (decay)", "f (Hz)", "ω (rad/s)")
    println(out, "     " * "-"^62)
    for n in 1:n_phys
        λ = eigenvalues[2n - 1]
        @printf(out, "     %3d   %2d,%2d   %+.6e   %12.4f   %14.4f\n",
            n, 2n-1, 2n, real(λ), imag(λ)/(2π), imag(λ))
    end
    println(out, "     " * "-"^62)
end

function print_resonance_summary(
        out, resonance_set, mset, master_eigs, ext_eigs, tol_rel, NVAR, max_degree)
    _n_int = n_internal(resonance_set)
    _n_out = resonance_set.outer_resonances === nothing ? 0 :
             size(resonance_set.outer_resonances, 1)
    n_targets = _n_int + _n_out
    n_mono = length(mset)
    n_total = count(resonance_set.inner_resonances) +
              (_n_out > 0 ? count(resonance_set.outer_resonances) : 0)
    println(out, "\nResonance set  (NVAR=$NVAR, max_degree=$max_degree, tol_rel=$tol_rel)")
    @printf(out, "     %d resonant / %d total  across %d targets\n",
        n_total, n_targets * n_mono, n_targets)
    for t in 1:n_targets
        cols = resonant_multiindices(resonance_set, t)
        λt = t ≤ _n_int ? master_eigs[t] : ext_eigs[t - _n_int]
        @printf(out, "     Target %d  (λ = %+.4e %+.4ei):  %d monomials\n",
            t, real(λt), imag(λt), length(cols))
        isempty(cols) ||
            println(out, "       ", join(["$(mset.exponents[k])" for k in cols], "  "))
    end
end

function print_R_coefficients(out, R)
    println(out, "\nReduced dynamics R — nonzero coefficients:")
    for m in 1:length(R.poly.multiindex_set.exponents)
        c = R.poly.coefficients[:, m]
        any(abs.(c) .> 1e-12) || continue
        println(out, "     ", R.poly.multiindex_set.exponents[m], "   ", c)
    end
end

function print_summary(
        out, cfg, n_free, eigenvalues, master_indices, max_degree, NVAR, n_mono,
        t_eig, t_solve, results_dir)
    to_gb(b) = round(b / 1024^3; digits = 2)
    master_freqs = join(
        [@sprintf("%.4f", abs(eigenvalues[master_indices[2i - 1]])/(2π))
         for i in 1:length(cfg.phys_modes)],
        ", ")
    println(out)
    println(out, _SEP)
    println(out, "MORFE.jl — turbine blade (Ti-6Al-4V, P18 prisms)")
    @printf(out, "  Config: %s   FOM: %d free DOFs\n", cfg.label, n_free)
    @printf(out, "  Master modes: phys. %s  →  %s Hz\n", cfg.phys_modes, master_freqs)
    @printf(out, "  max_degree = %d,  NVAR = %d,  monomials = %d\n", max_degree, NVAR,
        n_mono)
    println(out, _DASH)
    @printf(out, "  %-30s  %9.3f s  %6.2f GB\n", "Eigenproblem", t_eig.time,
        to_gb(t_eig.bytes))
    @printf(out, "  %-30s  %9.3f s  %6.2f GB\n", "Cohomological solve", t_solve.time,
        to_gb(t_solve.bytes))
    println(out, _SEP)
    println(out, "\nROM saved → $(_relative_results(results_dir))")
    println(out, "  W.jls,  R.jls,  summary.log")
end

# ── The chapter-2 page's three tables ─────────────────────────────────────────
#
# Printers, not measurements: each takes what `chapter2_measure.jl` returned and lays it out.
# They live here with the mesh and mode tables for the reason those do — a page's log lines
# and its figure legends must come from one place, and a printer defined inside a driver is
# a printer the draw stage cannot reach.

"""One row per amplitude of a residual scan, with the crossover and the word count."""
function print_residual_scan(out, label, scan, amplitudes, seconds)
    @printf(out, "  %-44s %2d words  a* = %-10s (%.0f s)\n", label, scan.n_words,
        isnan(scan.crossover) ? "NONE" : @sprintf("%.4g", scan.crossover), seconds)
    # `dynamic rel` is a figure's ordinate. It is printed here rather than derived in the builder
    # so that the figure's table twin carries it — `setup/figures.jl`: *"A figure builder that
    # computes a number is a defect."* A scan written before the column existed still prints,
    # with the column blank, so an older payload's log is not silently reformatted into a
    # claim it never made.
    has_rel = hasproperty(scan, :dynamic_relative)
    @printf(out, "      %9s %13s %13s %13s %13s\n", "a", "relative", "absolute",
        "dynamic row", "dynamic rel")
    for k in eachindex(amplitudes)
        @printf(out, "      %9.3g %13.5g %13.5g %13.5g %13s\n", amplitudes[k],
            scan.relative[k], scan.absolute[k],
            scan.dynamic[k],
            has_rel ? @sprintf("%.5g", scan.dynamic_relative[k]) : "—")
    end
    flush(out)
    return nothing
end

"""The ensemble spectra at each σ, and the sub-bin peak locus over the sweep."""
function print_spectra_table(out, rows, backbone, n_records)
    for r in rows
        @printf(out,
            "\n  %s = %.6g: peak tip %.4g of L; √2·rms %.4g (bin sum) vs %.4g (ensemble, time\n",
            r.name, r.sigma, r.peak_tip, r.rms, r.parseval)
        @printf(out,
            "    domain) — the Parseval check, ratio %.4g. %.4g bins across the peak, Δω = %.5g,\n",
            r.rms / r.parseval, r.psd_z.bins_across, r.psd_z.resolution)
        @printf(out,
            "    scatter %.4g decades, effective n = %.4g, over %d records of %d.\n",
            r.psd_z.scatter, r.psd_z.effective_averages, n_records, r.n_samples)
    end
    println(out, "\n  PSD peak, located sub-bin (three-point log-parabola, WP-11):")
    for (r, point) in zip(rows, backbone.points)
        @printf(out,
            "    %s: amplitude %.5g of L → peak %.6g rad/s (bin %d %+.3g bins), Δω %.5g\n",
            r.name, point.intensity_rms, point.peak_frequency, point.peak_bin,
            point.sub_bin_shift, point.resolution)
    end
    flush(out)
    return nothing
end

"""One row per replayed seed: both models' relative errors, and the denominator of each."""
function print_pathwise_table(out, pathwise)
    for p in pathwise
        @printf(out,
            "  seed %d: Eₘₐₓ %.5g, E₂ %.5g  (modal control %.5g / %.5g); denominator %.6g m; %.2f s\n",
            p.seed, p.err.emax, p.err.e2, p.err_modal.emax, p.err_modal.e2,
            p.err.denominator, p.seconds)
    end
    flush(out)
    return nothing
end

"""
    write_gates(directory, verdicts)

The stage's `true`/`false` lines, in the one shape `blade.jl` can read: `gates.txt`, one
`name<TAB>true|false` per line.

**Why a second copy of what `output.txt` already prints.** `blade.jl smoke` has to answer
"did every stage's gates pass" without parsing prose, and every stage prints its verdicts in
its own layout — a padded name here, a table there. Parsing those would make the smoke
contract depend on column widths. A stage that writes this file has said its gates in a
form a script can read; a stage that does not is reported as *not having run its gates*,
which is what `blade.jl` does with a missing file rather than assuming they passed.

`verdicts` is any iterable of `(name, ok)` pairs — the `VERDICTS` vector every stage on this
page already keeps.
"""
function write_gates(directory::AbstractString, verdicts)
    mkpath(directory)
    open(joinpath(directory, "gates.txt"), "w") do io
        for (name, ok) in verdicts
            println(io, replace(String(name), '\t' => ' '), '\t', ok ? "true" : "false")
        end
    end
    return nothing
end
