# ball_common.jl (tower): the television tower with its ball (Section 6.3 (Television tower under an earthquake)). Included after
# cnm_lib.jl and BaseExcitation.jl (as BEX). One setup for the full model, the builds and the checks:
#   - the mesh: b1_mesh/mesh/<BALLTAG>.msh (the stored 3 × 3 mesh with the band's nodes moved onto a sphere; b1_mesh.py);
#   - no added density; the ball's elements (the band, layers 22–25) get one uniform density ρ_ball such that the ball's mass equals
#     the stored band's structural mass plus the stored added mass, so the total mass equals the stored model's;
#   - Rayleigh damping by the stored rule (ζ 1.0819 % / 1.1263 % at the first two bending-x modes), g_H as the stored records;
#   - readouts: tip drift (x-DOF at the top nearest the axis), ball drift (x-DOF at the ball's centre height z_c nearest the axis),
#     base shear and base moment = the elastic reactions of the linear stiffness at the clamped ground DOFs,
#     V = Σ_{ground x-DOFs} K_full[j, free]·x,   M = −Σ_{ground z-DOFs} x_j K_full[j, free]·x   (N and N·mm; mm–g–ms units).
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "..", "common", "ThesisData.jl"))
const BROOT = normpath(thesis_data("tower", "fixtures"))   # the meshes from the example's fixtures/
const BALLTAG = "fsturm_3x3_nz25_ball_R2.5_b1"
const BALLMESH = joinpath(BROOT, "investigations", "night_2026-11-22",
    "runs", "b1_mesh", "mesh", BALLTAG * ".msh")
const OLDMESH = joinpath(BROOT, "investigations", "towers_eq_2026-11-14",
    "data", "meshes", "fsturm_3x3_nz25.msh")
const BZETA12 = (0.010818562, 0.011262703)

"""the stored model's masses: structural, added, and the band's structural volume (the reference the ball's mass is set from)"""
function stored_masses()
    b = TOML.parsefile(OLDMESH * ".bands.toml")
    m = tower_model(OLDMESH; material = CMAT, bands = b)
    L = b["slab_layers"]
    return (; m_struct = m.m_struct, m_added = m.m_added, Vband = sum(m.layer_vol[L]),
        Vtot = m.Vtot, layers = L, model = m, bands = b)
end

"""the ball model: tower_model on the ball mesh with no added density, plus the uniform extra density ρ_ball − ρ on the band"""
function ball_tower_model(; mesh = BALLMESH, ref = stored_masses())
    b = TOML.parsefile(mesh * ".bands.toml")
    b["slab_ratio"] = 0.0
    b["roof_ratio"] = 0.0
    m = tower_model(mesh; material = CMAT, bands = b)
    L = ref.layers
    Vball = sum(m.layer_vol[L])
    mball = CMAT.ρ * ref.Vband + ref.m_added                       # the ball's mass = stored band structure + stored added mass
    ρball = mball / Vball
    ρx = ρball - CMAT.ρ
    dh, cv = m.dh, m.cv
    layer = Dict{Int, Int}()
    dz = b["dz"]
    nz = b["nz"]
    for cc in CellIterator(dh)
        xe = getcoordinates(cc)
        zc = sum(x[3] for x in xe) / length(xe)
        layer[cellid(cc)] = clamp(ceil(Int, zc / dz - 1e-9), 1, nz)
    end
    Madd = allocate_matrix(dh)
    asm = start_assemble(Madd)
    n = ndofs_per_cell(dh)
    Me = zeros(n, n)
    for cc in CellIterator(dh)
        layer[cellid(cc)] in L || continue
        reinit!(cv, cc)
        fill!(Me, 0)
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            for r in 1:n, s in 1:n

                Me[r, s] += ρx * (shape_value(cv, q, r) ⋅ shape_value(cv, q, s)) * dΩ
            end
        end
        assemble!(asm, celldofs(cc), Me)
    end
    M_full = m.M_full + Madd
    fr = m.free
    mm = merge(m, (; M_full, M = M_full[fr, fr], m_added = ρx * Vball))
    return (; m = mm, bands = b, ρball, ρx, mball, Vball, ref)
end

"""the setup as the stored records' generator (tower_fom.jl's tower_setup), on the ball model; nev modes; the four readouts"""
function ball_setup(; nev = 24, mesh = BALLMESH)
    t = @elapsed begin
        B = ball_tower_model(; mesh)
        m = B.m
        bands = B.bands
        K = (m.K + m.K') / 2
        M = (m.M + m.M') / 2
        N = m.n_free
        vals, vecs = eigs(K, M; nev, sigma = 0.0, which = :LM, tol = 1e-12, maxiter = 5000)
        p = sortperm(real.(vals))
        ωs = sqrt.(real.(vals[p]))
        Φ = real.(vecs[:, p])
        for j in 1:nev
            Φ[:, j] ./= sqrt(dot(Φ[:, j], M * Φ[:, j]))
            Φ[argmax(abs.(Φ[:, j])), j] < 0 && (Φ[:, j] .*= -1)
        end
        kinds = [mode_kind(Φ[:, j], m, M)[1] for j in 1:nev]
        xm = findall(==("bending x"), kinds)
        jm = xm[1]
        jm == 1 || error("mode 1 is not bending x: $(kinds[1])")
        w1, w2 = ωs[xm[1]], ωs[xm[2]]
        ab = [1 / (2w1) w1 / 2; 1 / (2w2) w2 / 2] \ collect(BZETA12)
        α, β = ab[1], ab[2]
        C = α .* M .+ β .* K
        fr = m.free
        Xf = m.Xd[:, fr]
        cf = m.comp[fr]
        zmax = maximum(Xf[3, :])
        cand = findall(i -> cf[i] == 1 && Xf[3, i] > zmax - 1e-6, eachindex(cf))
        tip = cand[argmin([hypot(Xf[1, i], Xf[2, i]) for i in cand])]
        φ = Φ[:, jm]
        φ[tip] < 0 && (φ .*= -1; Φ[:, jm] .*= -1)
        zb = Float64(bands["ball_zc"])
        xs = [i for i in eachindex(cf) if cf[i] == 1]
        dzb = minimum(abs(Xf[3, i] - zb) for i in xs)
        cb = [i for i in xs if abs(Xf[3, i] - zb) <= dzb + 1e-9 * zmax]
        ball = cb[argmin([hypot(Xf[1, i], Xf[2, i]) for i in cb])]
        pres = m.prescribed
        bp = BEX.base_partition(
            m.K_full, m.M_full, pres, [j for j in pres if m.comp[j] == 1]; α, β)
        gH = -(M * Float64[m.comp[j] == 1 for j in fr]) .+ bp.gM
        bpv = BEX.base_partition(
            m.K_full, m.M_full, pres, [j for j in pres if m.comp[j] == 3]; α, β)
        gV = -(M * Float64[m.comp[j] == 3 for j in fr]) .+ bpv.gM
        px = [j for j in pres if m.comp[j] == 1]
        pz = [j for j in pres if m.comp[j] == 3]
        sV = vec(sum(m.K_full[px, fr]; dims = 1))
        sM = -vec(sum(m.Xd[1, pz] .* m.K_full[pz, fr]; dims = 1))
        quad = m.factory(2, 16)
        cub = m.factory(3, 16)
        model = NthOrderModel((K, C, M), (quad, cub))
        Ktfull = allocate_matrix(m.dh)
    end
    ω = ωs[jm]
    return (; name = BALLTAG, ball, m, dh = m.dh, cv = m.cv, free = m.free,
        mat = CMAT, K, M, C, N, Φ, ωs, kinds, jm, xm, φ, ω, T1 = 2π / ω, tip,
        φtip = φ[tip], α, β, quad, cub, model, Ktfull, H = bands["H"], bands, tsetup = t, gH, gV, sV, sM,
        mass = m.m_struct + m.m_added, ball_mass = B.mball, ρball = B.ρball, Vball = B.Vball, ref = B.ref,
        ufull = zeros(ndofs(m.dh)), ffull = zeros(ndofs(m.dh)), ZN = zeros(N))
end
