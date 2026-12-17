# reduced_model.jl (tower): the words model of Section 6.3 (Television tower under an earthquake), Chapter 4's parametrisation with
# the two ground motions as load letters, built by the package (Chapter 5). Masters: FE modes 1 and 3 (Section 3.3); kernel (kept
# slaves): the stored rule, the first eight bending modes the horizontal load excites and the three the vertical load excites most
# (optionally plus the package's coupling rule at a given share, kthr); master order p = 7 as stored; joint order and letter order
# given. The operators carry the internal forces through the gradient operator of examples/common/MeshOperators.jl, checked against
# the full model's own force (relative 1e-8 or the build stops). Readouts: tip drift, ball drift, base shear, base moment, then the
# axis profile. The build is stored once: an existing file is never rebuilt.
#
#   main(; joint, letter, masters = [1, 3], kthr = "stored", out = joinpath(@__DIR__, "out", "builds"))
#     writes out/builds/ball_vh_prom1-3_wc_l<letter>_p7_q<joint>.jls (other masters add _m<masters>, a share kthr adds _k<kthr>)
#
# From Git Bash: julia --project="$EX" reduced_model.jl joint=1 letter=1
using MORFETransients
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "..", "common", "MeshOperators.jl"));
using .MeshOperators
const SPM = MORFETransients.StochasticParametrisationMethod
using MORFETransients.StochasticParametrisationMethod: SparseModelOperators, SpectralPair,
                                                       spectral_pair
using MORFETransients.OnlineIntegration: growing_factors

const NEV = 48;
const PP = 7;
const VH_BUILD = 0.6667

function main(; joint, letter, masters = [1, 3], kthr = "stored",
        out = joinpath(@__DIR__, "out", "builds"))
    LinearAlgebra.BLAS.set_num_threads(1)
    mkpath(out)
    JOINT = joint
    LETTER = letter
    MAST = masters
    KTHR = kthr
    VH = VH_BUILD
    S = ball_setup(; nev = NEV)
    N = S.N
    phi = S.Φ
    T1 = S.T1
    tsay(@sprintf("ball tower: N %d, f1 %.4f Hz, T1 %.6g ms; package MORFETransients.jl",
        N, 1000S.ω / 2π, T1))
    # the operators, checked against the full model's own force
    Fg = GradientForces(S.m.dh, S.m.cv, S.m.free_to_local, N, CMAT.λ, CMAT.μ)
    f2(u, v) = MeshOperators.gradient_force2(Fg, u, v)
    f3(u, v, w) = MeshOperators.gradient_force3(Fg, u, v, w)
    let rng = MersenneTwister(20261114), u = 1e-2 .* randn(rng, N)
        Fr = Fnl!(zeros(N), (; model = S.model, N), u, S.ZN)
        g = real.(f2(complex.(u), complex.(u)) .+ f3(complex.(u), complex.(u), complex.(u)))
        e = norm(g .+ Fr) / norm(Fr)
        tsay(@sprintf("gate: gradient forces against the full model's force: rel %.2e", e))
        e < 1e-8 || error("gate failed $e")
    end
    # readouts: tip, ball, base shear, base moment, then the axis profile
    fr = S.free
    Xf = S.m.Xd[:, fr]
    cf = S.m.comp[fr]
    zs = sort(unique(round.(Xf[3, :]; digits = 6)))
    axis = [let c = [i for i in eachindex(cf) if cf[i] == 1 && abs(Xf[3, i] - z) < 1e-6]
                c[argmin([hypot(Xf[1, k], Xf[2, k]) for k in c])]
            end
            for z in zs]
    NS4 = 4
    SEN = zeros(N, NS4 + length(axis))
    SEN[S.tip, 1] = 1
    SEN[S.ball, 2] = 1
    SEN[:, 3] .= S.sV
    SEN[:, 4] .= S.sM
    for (k, i) in enumerate(axis)
        SEN[i, NS4 + k] = 1
    end
    LOAD = VH > 0 ? hcat(S.gH, S.gV) : S.gH
    ops = SparseModelOperators(S.M, S.C, S.K; force2 = f2, force3 = f3,
        load = LOAD, sensors = SEN, threadsafe = true)
    # the kept slaves by the stored rule
    bl = transpose(phi) * S.gH
    exc = [j for j in S.xm if j != 1 && abs(bl[j]) > 1e-8 * maximum(abs, bl)]
    KERN = exc[1:min(8, length(exc))]
    KV = Int[]
    if VH > 0
        bv = transpose(phi) * S.gV
        KV = [j for j in sortperm(abs.(bv); rev = true) if j != 1 && !(j in KERN)][1:3]
    end
    KCH = vcat(KERN, KV)
    if KTHR != "stored"
        # the stored kernel plus every pair the package's coupling rule picks at this share
        master0 = spectral_pair(ops, phi[:, 1])
        cand = [spectral_pair(ops, phi[:, j]) for j in 2:NEV]
        sel = SPM._kernel_modes(ops, master0, cand; threshold = parse(Float64, KTHR))
        picks = [j + 1 for j in sel.index]
        KCH = vcat(KCH, [j for j in picks if !(j in KCH)])
        tsay("kernel: stored ", vcat(KERN, KV),
            " plus the package's rule at share ", KTHR, ": ", picks, " → ", KCH)
    end
    KCH = [j for j in KCH if !(j in MAST)]
    kernel = [spectral_pair(ops, phi[:, j]) for j in KCH]
    master = [spectral_pair(ops, phi[:, j]) for j in MAST]
    LETTER <= JOINT || error("letter order $LETTER > joint order $JOINT")
    tsay("masters FE ", MAST, ", kernel (kept slaves) ", KCH, "; joint order ",
        JOINT, ", letter order ", LETTER, ", master order ", PP)
    c3 = SPM.product_parametrisation_count(
        ops, master, kernel; joint_order = 3, master_order = PP, max_load_letters = 2)
    cJ = SPM.product_parametrisation_count(
        ops, master, kernel; joint_order = JOINT, master_order = PP, max_load_letters = LETTER)
    tsay("count, stored build (q 3, L 2): ", c3.solves, " solves, ", c3.elements,
        " elements; this build (q $JOINT, L $LETTER): ", cJ.solves, " solves, ",
        cJ.elements, " elements (", round(cJ.solves / c3.solves; digits = 2), "x)")
    # other masters or another kept-slave share are stored under a name of their own (the
    # default build keeps the name score.jl reads), so a stored build is never returned for another choice
    other = (MAST == [1, 3] ? "" : "_m" * join(MAST, "-")) * (KTHR == "stored" ? "" : "_k" * KTHR)
    f = joinpath(out, "ball_vh_prom1-3_wc_l$(LETTER)_p$(PP)_q$(JOINT)$(other).jls")
    if isfile(f)
        tsay("stored: ", f, " (not rebuilt)")
    else
        # store = :memory (the :disk store maps files with POSIX ftruncate/mmap, not on Windows; the same parametrisation)
        tb = @elapsed pc = SPM._parametrise_product(
            ops, master, kernel; letter_order = LETTER, master_order = PP,
            joint_degree = JOINT, cache_bytes = 0.25e9,
            store = :memory, free_vectors = true, trace = true)
        serialize(f * ".tmp", pc)
        mv(f * ".tmp", f)
        tsay(@sprintf("built in %.0f s, max rss %.2f GB; %d factors, %d non-decaying; written %s",
            tb, Sys.maxrss() / 1e9, length(pc.rates), count(growing_factors(pc)), f))
        tb > 1800 && tsay("TOO LONG: build above 30 minutes")
    end
    return f
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s in (:joint, :letter) ? parse(Int, v) :
                s == :masters ? parse.(Int, split(v, ",")) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
