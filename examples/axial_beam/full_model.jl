# full_model.jl (axial beam): the reference of an example not in the thesis (Section 7.5 of an earlier draft), the full model of eq.
# (2.1) on one record of loads.jl, integrated by the implicit midpoint rule (Section 2.2, time integration of the full model) with chord
# iterations on one Cholesky factor of A = M + (h/2) C + (h^2/4) K, both loads, the internal forces of model.jl.
# Per step the velocity increment D solves A D = -h K x - h C v - (h^2/2) K v + h (F(t_m) - f_nl(x_m)), x_m = x + (h/2)(v + D/2),
# t_m = (n - 1/2) h, started from the extrapolation 2 D_{n-1} - D_{n-2}; the iteration stops when the change, scaled to the
# largest of |v_m|, |x_m| and 1, is below 1e-10 (at most 60 iterations). Then x <- x + h (v + D/2), v <- v + D.
#
#   main(; record = 1, npt = 400, latonly = false, steps = nothing, out = joinpath(@__DIR__, "out", "fom"))
#     record: 1 to 5 (loads.jl's RECORDS); npt: steps per T1; latonly: the lateral impact alone; steps: stop early (a gate)
#     writes out/fom/<name>[_lat]_npt<npt>/obs.csv (step, t, readout, q1, axial end), stored once (an existing run is not overwritten)
#
# From Git Bash: julia --project="$EX" full_model.jl record=1 npt=400
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))

function main(; record = 1, npt = 400, latonly = false,
        steps = nothing, out = joinpath(@__DIR__, "out", "fom"))
    BLAS.set_num_threads(1)
    _, pf, om, amp, ti = RECORDS[record]
    R = axial_record(pf, om, amp, ti)
    say(@sprintf("beam (x = 0 clamped, x = L sliding): N %d, span %.4g, thickness y %.4g, width z %.4g; ω1 %.6g (T1 %.6g), α %.4g; sensor row %d, φ1 there %.4e",
        N, SPAN, THICK_Y, WIDTH_Z, OMEGA1, T1, ALPHA, ROW, Φ[ROW, 1]))
    say(@sprintf("buckling load (unit compression, 12 modes) P_cr = %.6g", PCR))
    say(@sprintf("record %s: P0 = %.4g (%.3g P_cr), Ω = %.3g ω1; impact impulse %.4g (peak force %.4g over %.3g T1 at %.3g T1); length %.3g T1",
        R.name, R.P0, pf, om, R.impulse, R.peak, R.tw, ti, R.len))
    D = joinpath(out, R.name * (latonly ? "_lat" : "") * "_npt$npt")
    isdir(D) && error("stored once: $D exists")
    mkpath(D)
    h = T1 / npt
    nstep = steps === nothing ? round(Int, R.len * npt) : steps
    F(t) = R.lat(t) .* glat .+ (latonly ? 0.0 : R.axl(t)) .* gax
    A = M .+ (h / 2) .* C .+ (h^2 / 4) .* K
    Af = cholesky(Symmetric(A))
    x = zeros(N)
    v = zeros(N)
    d1 = zeros(N)
    d2 = zeros(N)
    its = 0
    t0 = time()
    mφ = M * Φ[:, 1]
    uend = gax ./ norm(gax)
    # the record is written to obs.csv.partial and becomes obs.csv only when every step converged;
    # a failed chord iteration stops the run with an error, so no score reads a truncated record as the full model
    partial = joinpath(D, "obs.csv.partial")
    io = open(partial, "w")
    println(io,
        "# b3 full model, $(R.name)$(latonly ? " lateral only" : ""), h = T1/$npt, implicit midpoint + chord; sensor = midspan y-DOF $ROW\nstep,t,sensor,q1,axial_end")
    println(io, "0,0,0,0,0")
    for n in 1:nstep
        lin = -h .* (K * x) .- h .* (C * v) .- (h^2 / 2) .* (K * v)
        Δ = n > 2 ? 2 .* d1 .- d2 : (n == 2 ? copy(d1) : zeros(N))
        conv = false
        tm = (n - 0.5) * h
        Fm = F(tm)
        for it in 1:60
            vm = v .+ Δ ./ 2
            xm = x .+ (h / 2) .* vm
            r = A * Δ .- lin .- h .* (Fm .- fnl(xm))
            δ = Af \ r
            Δ .-= δ
            its += 1
            dev = max(maximum(abs, δ) / 2, (h / 4) * maximum(abs, δ))
            sc = max(maximum(abs, vm), maximum(abs, xm), 1.0)
            if dev <= 1e-10 * sc
                conv = true
                break
            end
            isfinite(dev) || break
        end
        conv || (close(io); error("chord iterations failed at step $n of $nstep (t = $(n * h)): the record is not complete; " *
                                  "what was computed is in $partial, and no obs.csv is written"))
        x .+= h .* (v .+ Δ ./ 2)
        v .+= Δ
        copyto!(d2, d1)
        copyto!(d1, Δ)
        println(io, n, ",", n * h, ",", x[ROW], ",", dot(mφ, x), ",", dot(uend, x))
        n % npt == 0 && (flush(io);
            say(@sprintf("  step %d/%d, %.3f s/step, %.2f iterations/step, sensor %.4e, q1 %.4g",
                n, nstep, (time() - t0) / n, its / n, x[ROW], dot(mφ, x))))
    end
    close(io)
    mv(partial, joinpath(D, "obs.csv"); force = true)
    say(@sprintf("b3 fom done: %.1f s", time() - t0))
    return joinpath(D, "obs.csv")
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s in (:record, :npt, :steps) ? parse(Int, v) :
                s == :latonly ? parse(Bool, v) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
