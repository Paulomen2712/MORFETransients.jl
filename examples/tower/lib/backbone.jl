# backbone.jl (tower): the master's backbone coefficient (the cubic coefficient of its reduced dynamics) on any mesh.
# The master's backbone coefficient for plain Galerkin, Galerkin with static condensation (k pairs carried) and the
# invariant manifold at order 3, from one sparse LU of K and one of K − 4ω²M. No modal model: stored modes enter only the
# per-mode table and the k-pairs correction c_SC,k.
#
# Convention (DECLARE.md): MORFE's NthOrderModel is M x'' + C x' + K x = F(x); F2rhs(a), F3rhs(a) are the degree-2 and
# degree-3 parts of F at a. The order's f2(a,a) = −F2rhs(a), f3(a,a,a) = −F3rhs(a).
using LinearAlgebra, SparseArrays, Printf

Rfactor(ρ) = (ρ^2 - 8 / 3) / (ρ^2 - 4)

"tiny CSV writer (header vector, iterable of tuples)"
function csv_write(path, header, rows)
    mkpath(dirname(path))
    open(path * ".tmp", "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join(
                [x isa AbstractFloat ? @sprintf("%.10g", x) : string(x)
                 for x in r], ","))
        end
    end
    mv(path * ".tmp", path; force = true)
end

"""
    backbone(K, M, F2rhs, F3rhs, φ, ω, Φs, ωs, jm, tip, L; ks = (1, 4, 8), log = println)

`φ` mass-normalised master, `ω` its frequency; `Φs` stored mass-normalised modes (columns) with frequencies `ωs`, the
master is column `jm`; `tip` the readout row; `L` the length the tip is reported against. Returns a NamedTuple.
"""
function backbone(K, M, F2rhs, F3rhs, φ, ω, Φs, ωs, jm, tip, L;
        ks = (1, 4, 8), log = println, label = "",
        solve0 = nothing, solve2 = nothing)
    f2(a) = -F2rhs(a)
    f3(a) = -F3rhs(a)
    function f2ab(a, b)                      # symmetric bilinear part by polarisation, b scaled to ‖a‖∞ first
        s = maximum(abs, a) / maximum(abs, b)
        bb = s .* b
        return (f2(a .+ bb) .- f2(a .- bb)) ./ (4s)
    end
    Mφ = M * φ
    # checks: homogeneity of the two terms, polarisation of (φ, φ), mass normalisation
    e = 1e-2
    Fq = F2rhs(φ)
    Fc = F3rhs(φ)
    chk_q = norm(F2rhs(e .* φ) .- e^2 .* Fq) / norm(e^2 .* Fq)
    chk_c = norm(F3rhs(e .* φ) .- e^3 .* Fc) / norm(e^3 .* Fc)
    chk_pol = norm(f2ab(φ, φ) .- f2(φ)) / norm(f2(φ))
    chk_mass = abs(dot(φ, Mφ) - 1)
    chk_freq = abs(sqrt(dot(φ, K * φ)) / ω - 1)
    log(@sprintf("[%s] checks: homogeneity Q %.1e, C %.1e; polarisation %.1e; φ'Mφ−1 %.1e; freq %.1e",
        label, chk_q, chk_c, chk_pol, chk_mass, chk_freq))
    f2φ = -Fq
    g = dot(φ, f2φ)
    cG = dot(φ, -Fc)
    r = -(f2φ .- Mφ .* dot(φ, f2φ))
    A2 = K - (4 * ω^2) .* M
    t0 = @elapsed begin
        v0 = solve0 === nothing ? lu(K) \ r : solve0(r)
    end
    t2 = @elapsed begin
        v2 = solve2 === nothing ? lu(A2) \ r : solve2(r)
    end
    res0 = norm(K * v0 - r) / norm(r)
    res2 = norm(A2 * v2 - r) / norm(r)
    A2 = nothing
    GC.gc()
    orth0 = dot(Mφ, v0)
    orth2 = dot(Mφ, v2)
    p0 = dot(φ, f2ab(φ, v0))
    p2 = dot(φ, f2ab(φ, v2))
    # symmetry check of the potential force: φ'f2(φ,v0) = v0'f2(φ,φ)/1 (one slot moved)
    sym0 = abs(p0 - dot(v0, f2φ)) / abs(p0)
    cSC = cG + 2p0
    cM = cG + 2 * (2p0 + p2) / 3
    Gf(c) = 3c / (8ω^2) - 5g^2 / (12ω^4)
    log(@sprintf("[%s] solves: static %.1f s (res %.1e), 2ω %.1f s (res %.1e); M-orth %.1e %.1e; slot symmetry %.1e",
        label, t0, res0, t2, res2, orth0, orth2, sym0))
    # per stored mode
    order = sortperm(ωs)
    modes = Any[]
    for j in order
        j == jm && continue
        φj = Φs[:, j]
        gj = dot(φj, f2φ)
        ρ = ωs[j] / ω
        s = -2gj^2 / ωs[j]^2
        R = Rfactor(ρ)
        push!(modes, (j = j, rho = ρ, g = gj, s = s, R = R, dyn = s * (R - 1)))
    end
    function carried(k)
        lo = order[1:min(k, length(order))]
        jm in lo || (lo = vcat(order[1:(k - 1)], jm))
        return Set(lo)
    end
    cSCk = Dict{Any, Float64}()
    for k in ks
        S = carried(k)
        cSCk[k] = cSC + sum((m.dyn for m in modes if m.j in S); init = 0.0)
    end
    cSCk[:all] = cSC + sum((m.dyn for m in modes); init = 0.0)
    modal_static = sum((m.s for m in modes); init = 0.0)
    modal_dyn = sum((m.dyn for m in modes); init = 0.0)
    remainder = cM - cSCk[:all]
    φtip = abs(φ[tip])
    tipL(a) = a * φtip / L
    G = (plain = Gf(cG), sc = Gf(cSC), im = Gf(cM),
        sc4 = Gf(get(cSCk, 4, NaN)), sc8 = Gf(get(cSCk, 8, NaN)),
        scall = Gf(cSCk[:all]))
    a1(Gc) = sqrt(0.01 / abs(Gc))
    lw(Ga, Gb, ζ) = sqrt(2ζ / abs(Ga - Gb))
    out = (; label, ω, g, cG, cSC, cM, p0, p2, cSCk, modal_static,
        modal_dyn, remainder, φtip, L, G, modes,
        P = cSC / cG, gap1 = cM / cSC - 1, gap4 = cM / get(cSCk, 4, NaN) - 1,
        gap8 = cM / get(cSCk, 8, NaN) - 1,
        gapall = cM / cSCk[:all] - 1, remainder_share = remainder / cM,
        tip1pc = (plain = tipL(a1(G.plain)), sc = tipL(a1(G.sc)), im = tipL(a1(G.im))),
        lw1 = [tipL(lw(G.im, G.sc, ζ)) for ζ in (1e-2, 1e-3, 1e-4)],
        lw8 = [tipL(lw(G.im, G.sc8, ζ)) for ζ in (1e-2, 1e-3, 1e-4)],
        checks = (;
            chk_q, chk_c, chk_pol, chk_mass, chk_freq, res0, res2, orth0, orth2, sym0),
        seconds = (static = t0, dyn2w = t2), v0, v2, φ)
    log(@sprintf("[%s] ω = %.6g rad/s; g = %+.5e; c_G = %+.5e; c_SC = %+.5e; c_M = %+.5e; P = c_SC/c_G = %+.3e; c_M/c_SC = %.5f",
        label, ω, g, cG, cSC, cM, out.P, cM / cSC))
    log(@sprintf("[%s] c_SC,4 = %+.5e, c_SC,8 = %+.5e, c_SC,all(%d) = %+.5e; in-plane remainder %+.5e (%.3f of c_M); modal Σs_j %+.4e vs 2p0 %+.4e; Σ dyn %+.4e vs c_M−c_SC %+.4e",
        label, get(cSCk, 4, NaN), get(cSCk, 8, NaN), length(modes) + 1,
        cSCk[:all], remainder, out.remainder_share,
        modal_static, 2p0, modal_dyn, cM - cSC))
    log(@sprintf("[%s] G: plain %+.4e, SC %+.4e, IM %+.4e (self-quadratic part %+.3e); |φ_tip| = %.5g; tip/L at 1 %% shift: SC %.4f, IM %.4f; one linewidth SC vs IM at ζ = 1, 0.1, 0.01 %%: %.4f %.4f %.4f",
        label, G.plain, G.sc, G.im, -5g^2 / (12ω^4), φtip,
        out.tip1pc.sc, out.tip1pc.im, out.lw1...))
    return out
end

"gap class of the order: tie < 5 %, moderate 5–30 %, strong > 30 % or a sign change"
function gap_class(cM, cSCk)
    sign(cM) != sign(cSCk) && return "strong (sign change)"
    gap = abs(cM / cSCk - 1)
    gap < 0.05 ? "tie" : gap <= 0.30 ? "moderate" : "strong"
end

"write the per-structure summary rows (one row per model) and the per-mode table"
function write_backbone(dir, name, b; extra = Dict{String, Any}())
    G = b.G
    rows = [
        (name, "plain Galerkin (1 pair)", b.cG, G.plain, b.tip1pc.plain, NaN),
        (name, "Galerkin with static condensation (1 pair)",
            b.cSC, G.sc, b.tip1pc.sc, b.gap1),
        (name, "Galerkin with static condensation (4 pairs)", get(b.cSCk, 4, NaN),
            G.sc4, sqrt(0.01 / abs(G.sc4)) * b.φtip / b.L, b.gap4),
        (name, "Galerkin with static condensation (8 pairs)", get(b.cSCk, 8, NaN),
            G.sc8, sqrt(0.01 / abs(G.sc8)) * b.φtip / b.L, b.gap8),
        (name,
            "Galerkin with static condensation (all $(length(b.modes) + 1) stored pairs)",
            b.cSCk[:all], G.scall,
            sqrt(0.01 / abs(G.scall)) * b.φtip / b.L, b.gapall),
        (name, "deterministic MORFE (order 3), two-solve formula",
            b.cM, G.im, b.tip1pc.im, 0.0)]
    csv_write(joinpath(dir, "$(name)_models.csv"),
        ["structure", "model", "cubic_coefficient_c", "backbone_G_per_modal_amp2",
            "tip_over_L_at_1pc_shift", "gap_cM_over_c_minus_1"], rows)
    csv_write(joinpath(dir, "$(name)_modes.csv"),
        ["structure", "mode", "rho", "g_j", "s_j_static", "R_rho", "s_j_R_minus_1"],
        [(name, m.j, m.rho, m.g, m.s, m.R, m.dyn) for m in b.modes])
    summ = Any[("structure", name), ("omega_rad_s", b.ω), ("f_Hz", b.ω / 2π),
        ("g", b.g), ("c_G", b.cG), ("c_SC", b.cSC),
        ("c_M", b.cM), ("c_SC4", get(b.cSCk, 4, NaN)),
        ("c_SC8", get(b.cSCk, 8, NaN)), ("c_SCall", b.cSCk[:all]),
        ("n_stored_pairs", length(b.modes) + 1), ("P_cSC_over_cG", b.P), ("gap1", b.gap1), (
            "gap4", b.gap4), ("gap8", b.gap8),
        ("gapall", b.gapall), ("inplane_remainder", b.remainder),
        ("inplane_remainder_over_cM", b.remainder_share),
        ("class1", gap_class(b.cM, b.cSC)), (
            "class4", gap_class(b.cM, get(b.cSCk, 4, NaN))),
        ("class8", gap_class(b.cM, get(b.cSCk, 8, NaN))),
        ("G_plain", G.plain), ("G_SC", G.sc), ("G_SC8", G.sc8), ("G_IM", G.im),
        ("phi_tip_abs", b.φtip), ("L_m", b.L),
        ("tipL_1pc_SC", b.tip1pc.sc), ("tipL_1pc_IM", b.tip1pc.im), (
            "tipL_1pc_plain", b.tip1pc.plain),
        ("tipL_linewidth_SC1_IM_zeta1pc", b.lw1[1]), (
            "tipL_linewidth_SC1_IM_zeta0p1pc", b.lw1[2]),
        ("tipL_linewidth_SC1_IM_zeta0p01pc", b.lw1[3]),
        ("tipL_linewidth_SC8_IM_zeta1pc", b.lw8[1]), (
            "tipL_linewidth_SC8_IM_zeta0p1pc", b.lw8[2]),
        ("tipL_linewidth_SC8_IM_zeta0p01pc", b.lw8[3]),
        ("p0", b.p0), ("p2", b.p2), ("modal_sum_static", b.modal_static), (
            "modal_sum_dyn", b.modal_dyn),
        ("seconds_static_solve", b.seconds.static), ("seconds_2w_solve", b.seconds.dyn2w)]
    for (k, v) in pairs(b.checks)
        push!(summ, ("check_" * string(k), v))
    end
    for (k, v) in extra
        push!(summ, (k, v))
    end
    csv_write(joinpath(dir, "$(name)_summary.csv"), ["quantity", "value"], summ)
end
