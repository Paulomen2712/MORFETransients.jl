# The native order-p build on MORFE.jl models. The models of
# test_core_morfe_order.jl: O1 (three unknowns, first order) and O3 (two unknowns, third order, a term x₂ẍ₂ that reads slice 2).
#   N2  native against the second-order rewrite (`morfe_rewrite.jl`, kept as a check): the same
#       master and kernel (O3: the third-order oscillator's complex pair in the kernel), every coefficient to 1e-10;
#   N5  letter-free, native p = 1 and p = 3 against MORFE.jl's own graph-style parametrisation (solve_parametrisation):
#       p = 1 every slice of W and R at every monomial of degree 2 … 5, to 1e-12; p = 3 degree 2 below the top slice (MORFE.jl's
#       top slice of an order-3 model is not invariant), and every row of the invariance equation falls as ε⁶.
module CoreNativeMorfe

using Test, LinearAlgebra, SparseArrays, Printf
using MORFE
using MORFETransients
using MORFETransients: NthOrderModelOperators, left_mode, lift_mode   # not exported
const SPM = MORFETransients.StochasticParametrisationMethod
const MI = MORFE.Multiindices
include(joinpath(@__DIR__, "morfe_rewrite.jl"))

# O1: ẋ = A x + F(x) + e₂ X(t); MORFE.jl's (B₀, B₁) = (−A, I), dense (MORFE.jl's spectrum needs dense matrices)
function nm_o1()
    ω, c, b, α, κ2, κ3, κs = 1.0, 0.02, 0.3, 0.7, 0.3, 0.5, 0.4
    A = [0.0 1.0 0.0; -ω^2 -c b; 0.0 0.0 -α]
    t2 = MultilinearMap(
        (r, u, v) -> (
            r[2] -= κ2 * u[1] * v[1]; r[3] += κs * u[1] * v[1]; r), (2,))
    t3 = MultilinearMap((r, u, v, w) -> (r[2] -= κ3 * u[1] * v[1] * w[1]; r), (3,))
    model = NthOrderModel((-A, Matrix(1.0I, 3, 3)), (t2, t3))
    E = eigen(A)
    i = argmin([imag(x) > 0 ? abs(x) : Inf for x in E.values])
    return (;
        model, load = [0.0, 1.0, 0.0], n = 3, master = (E.values[i], E.vectors[:, i]),
        kernel = Tuple{ComplexF64, Vector{ComplexF64}}[])
end
# O3: τx⃛₁ + b₂ẍ₁ + b₁ẋ₁ + ω₁²x₁ = −κₐx₂² − κ_b x₂ẍ₂;  ẍ₂ + 2ζ₂ω₂ẋ₂ + ω₂²x₂ + c₂₁x₁ = −κ₃x₂³ + X(t)
function nm_o3()
    ω1, ζ1, τ, ω2, ζ2, c21, κa, κb, κ3 = 2.3, 0.03, 0.2, 1.0, 0.02, 0.4, 0.5, 0.3, 0.4
    b2, b1 = 1 + 2ζ1 * ω1 * τ, 2ζ1 * ω1 + ω1^2 * τ
    B0 = [ω1^2 0.0; c21 ω2^2]
    B1 = diagm([b1, 2ζ2 * ω2])
    B2 = diagm([b2, 1.0])
    B3 = diagm([τ, 0.0])
    t2 = MultilinearMap((r, u, v) -> (r[1] -= κa * u[2] * v[2]; r), (2, 0, 0))
    tv = MultilinearMap((r, u, w) -> (r[1] -= κb * u[2] * w[2]; r), (1, 0, 1))
    t3 = MultilinearMap((r, u, v, w) -> (r[2] -= κ3 * u[2] * v[2] * w[2]; r), (3, 0, 0))
    model = NthOrderModel((B0, B1, B2, B3), (t2, tv, t3))
    λm = complex(-ζ2 * ω2, ω2 * sqrt(1 - ζ2^2))
    φm = ComplexF64[0, 1]              # the second oscillator's pair: φ = e₂
    r = eigvals([0.0 1.0 0.0; 0.0 0.0 1.0; -ω1^2 / τ -b1 / τ -b2 / τ])
    λk = r[findfirst(x -> imag(x) > 0, r)]   # x₁'s complex pair
    φk = ComplexF64[1, -c21 / (λk ^ 2 + 2ζ2 * ω2 * λk + ω2 ^ 2)]
    return (; model, load = [0.0, 1.0], n = 2, master = (λm, φm), kernel = [(λk, φk)])
end

function nm_gap(a::AbstractVector{<:AbstractArray}, b::AbstractVector{<:AbstractArray})   # the drives: one matrix per letter
    length(a) != length(b) ? Inf :
    maximum((nm_gap(x, y) for (x, y) in zip(a, b)); init = 0.0)
end
function nm_gap(a, b)
    (s = maximum(abs, b; init = 0.0);
        d = maximum(abs, Array(a) .- Array(b); init = 0.0); s == 0 ? d : d / s)
end
const NM_FIELDS = (:lm, :gM, :rates, :drive, :rows, :obs)

function nm_n2(c)
    S = Matrix(1.0I, c.n, c.n)
    opsN = NthOrderModelOperators(c.model; load = c.load, sensors = S)
    opsR = morfe_rewrite_ops(c.model; load = c.load, sensors = S)
    mode(ops, (λ, φ)) = spectral_pair(ops, λ, lift_mode(ops, λ, φ))
    build(ops) = SPM._parametrise_product(ops, mode(ops, c.master),
        SpectralPair[mode(ops, k) for k in c.kernel]; master_order = 5,
        joint_degree = 3, letter_order = 2, adjoint_tol = 0.0)
    pN = build(opsN)
    pR = build(opsR)
    return (;
        gaps = Dict(f => nm_gap(getfield(pN, f), getfield(pR, f)) for f in NM_FIELDS),
        pN, pR,
        sizes = (SPM.model_dofs(opsN), SPM.model_dofs(opsR)), orders = (
            SPM.model_order(opsN), SPM.model_order(opsR.sp)))
end

for (tag, c) in (("O1 (p = 1)", nm_o1()), ("O3 (p = 3, one kernel pair)", nm_o3()))
    @testset "N2 $tag: native against the second-order rewrite" begin
        r = nm_n2(c)
        @info "N2 $tag: native (N = $(r.sizes[1]), p = $(r.orders[1])) vs rewrite (N = $(r.sizes[2]), p = 2): " *
              join(["$f $(@sprintf("%.1e", r.gaps[f]))" for f in NM_FIELDS], ", ") *
              "; atoms $(r.pN.counts.atoms) / $(r.pR.counts.atoms), monomials $(r.pN.counts.monomials) / $(r.pR.counts.monomials)"
        @test r.sizes[1] == c.n
        @test r.pN.counts.atoms == r.pR.counts.atoms &&
              r.pN.counts.monomials == r.pR.counts.monomials
        @test maximum(values(r.gaps)) < 1.0e-10
    end
end

# N5: letter-free, against MORFE.jl's graph-style parametrisation of the same model (row 2's construction, any order).
# On O3, MORFE.jl's stored top
# slice W⁽²⁾ violates its own kinematic row ∂W⁽¹⁾R = W⁽²⁾ from degree 2 on (that row's residual, and its model row's, falls as
# ε², not ε⁶), while its slices 0 and 1 and its R agree with the native chart at degree 2 to round-off. O3's term x₂ẍ₂ reads
# slice 2, so the error enters MORFE.jl's every degree ≥ 3. So for p ≥ 3 MORFE.jl is the oracle at degree 2, on the slices
# below the top and on R; the native chart's invariance is checked directly: every row of the invariance equation (the
# kinematic rows ∂W⁽ᵏ⁾R − W⁽ᵏ⁺¹⁾ and the model's row, its forces through MORFE.jl's own evaluate_nonlinear_terms!) must fall
# as ε⁶ on z = ε e^{iθ} (first omitted degree 6), and the package's invariance_error_residual must equal the model row.
function nm_rows(model, es, Ws, R, z)
    ORD = length(Ws)
    n = size(Ws[1], 1)
    zb = conj(z)
    Rz = zero(ComplexF64)
    Rzb = zero(ComplexF64)
    for (j, (a, b)) in enumerate(es)
        Rz += R[1, j] * z^a * zb^b
        Rzb += R[2, j] * z^a * zb^b
    end
    W = [zeros(ComplexF64, n) for _ in 1:ORD]
    DW = [zeros(ComplexF64, n) for _ in 1:ORD]
    for (j, (a, b)) in enumerate(es)
        m = z^a * zb^b
        d = (a == 0 ? zero(ComplexF64) : a * z^(a - 1) * zb^b) * Rz +
            (b == 0 ? zero(ComplexF64) : b * z^a * zb^(b - 1)) * Rzb
        for k in 1:ORD
            W[k] .+= Ws[k][:, j] .* m
            DW[k] .+= Ws[k][:, j] .* d
        end
    end
    F = zeros(ComplexF64, n)
    for deg in 1:maximum(t.deg for t in model.nonlinear_terms)
        MORFE.FullOrderModel.evaluate_nonlinear_terms!(F, model, deg, Tuple(W), nothing)
    end
    top = model.linear_terms[end] * DW[ORD] .- F
    for k in 0:(ORD - 1)
        top .+= model.linear_terms[k + 1] * W[k + 1]
    end
    return (; kin = [norm(DW[k] .- W[k + 1]) for k in 1:(ORD - 1)], top, x = norm(W[1]))
end
# the right and left modes of the first-order pencil (A, B) at an eigenvalue λ, from λ alone, scaled as MORFE.jl's spectrum scales
# them (xᴴBy = 1, split evenly), in MORFE.jl's blocks n × p
function nm_pencil_pair(model, λ)
    A, B = MORFE.FullOrderModel.linear_first_order_matrices(model)
    A = Matrix(A)
    B = Matrix(B)
    n = size(model.linear_terms[1], 1)
    ORD = length(model.linear_terms) - 1
    y = svd(A - λ * B).V[:, end]
    x = svd(Matrix((A - λ * B)')).V[:, end]
    s = sqrt(x' * B * y)
    return reshape(y ./ s, n, ORD), reshape(x ./ conj(s), n, ORD)
end

function nm_n5(c; p = 5)
    model = c.model
    n = c.n
    ORD = length(model.linear_terms) - 1
    sp = spectrum(model)                                             # O3: B₃ has a zero row, so one eigenvalue is infinite, Inf or NaN
    λ0 = c.master[1]
    i = argmin([isfinite(x) ? abs(x - λ0) : Inf for x in sp.eigenvalues])
    λ = sp.eigenvalues[i]
    Y = sp.eigenmodes[:, :, i]
    X = sp.left_eigenmodes_orders[:, :, i]
    # an eigensolver that returns the infinite eigenvalue as NaN (LAPACK on Windows) makes MORFE.jl pair λ with the left vector of
    # the infinite one, and both modes come out NaN: the pair of the first-order pencil at λ itself then, normalised as MORFE.jl does
    (all(isfinite, Y) && all(isfinite, X)) || ((Y, X) = nm_pencil_pair(model, λ))
    spectral = SpectralData(;
        diagonal = [λ, conj(λ)], right_modes = cat(Y, conj.(Y); dims = 3),
        left_modes = cat(X, conj.(X); dims = 3))
    mset = MI.all_multiindices_up_to(2, p; min_degree = 1)
    res = resonance_set_from_graph_style(
        mset, [λ, conj(λ)], ComplexF64[], ComplexF64[], 1.0e-10)
    Wm, Rm = solve_parametrisation(
        model, mset, spectral, res; conjugate_permutation = nothing,
        options = ParametrisationOptions(; show_progress = false))
    ops = NthOrderModelOperators(model; load = c.load, sensors = Matrix(1.0I, n, n))
    pc = parametrise(ops, spectral_pair(ops, λ, Y[:, 1]), SpectralPair[];
        master_order = p, joint_order = 1, max_load_letters = 0,
        fields = true)
    zi = Dict(Tuple(pc.exponents[j, :]) => j for j in axes(pc.exponents, 1))
    col = Dict(pc.fields.cols[k] => k for k in eachindex(pc.fields.cols))
    es = [(Int(e[1]), Int(e[2])) for e in mset.exponents]
    Wn = [zeros(ComplexF64, n, length(es)) for _ in 1:ORD]
    Rn = zeros(ComplexF64, 2, length(es))
    gw = 0.0
    gr = 0.0
    gw2 = 0.0
    gr2 = 0.0                       # every degree ≥ 2 / degree 2 below the top slice
    for (k, e) in enumerate(es)
        g = zi[e]
        cc = get(col, (1, g), 0)
        for s in 0:(ORD - 1)
            cc == 0 || (Wn[s + 1][:, k] .= pc.fields.W[s + 1][:, cc])
        end
        Rn[:, k] .= Vector(pc.rows[1, 2 * (g - 1) .+ (1:2)])
        sum(e) == 1 &&
            (Rn[findfirst(==(1), collect(e)), k] += pc.lm[findfirst(==(1), collect(e))])
        sum(e) >= 2 || continue
        for s in 0:(ORD - 1)
            wm = Wm.poly.coefficients[:, s + 1, k]
            x = norm(Wn[s + 1][:, k] .- wm) / max(norm(wm), 1.0e-300)
            gw = max(gw, x)
            (sum(e) == 2 && (ORD == 1 || s < ORD - 1)) && (gw2 = max(gw2, x))
        end
        x = norm(Rn[:, k] .- Rm.poly.coefficients[:, k]) /
            max(norm(Rm.poly.coefficients[:, k]), eps())
        gr = max(gr, x)
        sum(e) == 2 && (gr2 = max(gr2, x))
    end
    # the native chart's rows at z = ε e^{iθ}: the worst over three phases at ε and ε/2, and the package's residual there
    θs = (0.3, 1.7, 2.9)
    ε = 0.04
    rows(a) = [nm_rows(model, es, Wn, Rn, a * cis(θ)) for θ in θs]
    r1 = rows(ε)
    r2 = rows(ε / 2)
    kin = [(maximum(x.kin[k] for x in r1), maximum(x.kin[k] for x in r2))
           for k in 1:(ORD - 1)]
    top = (maximum(norm(x.top) for x in r1), maximum(norm(x.top) for x in r2))
    own = maximum(θs) do θ                                          # invariance_error_residual (real manifold) against the model row
        z = ε * cis(θ)
        o = invariance_error_residual(pc, ops, ComplexF64[z, conj(z)])
        norm(o.r .- real.(nm_rows(model, es, Wn, Rn, z).top)) / o.scale
    end
    mk = nm_rows(model, es, [Wm.poly.coefficients[:, s, :] for s in 1:ORD],
        Rm.poly.coefficients, ε * cis(0.3)).kin
    return (; gw, gr, gw2, gr2, ORD, kin, top, own, mk, x = maximum(x.x for x in r1))
end

for (tag, c) in (("p = 1 (O1)", nm_o1()), ("p = 3 (O3)", nm_o3()))
    @testset "N5 $tag letter-free: native = MORFE.jl's graph-style parametrisation, and invariant" begin
        r = nm_n5(c)
        @info @sprintf("N5 %s: W (every slice) %.1e, R %.1e (degrees 2 … 5); degree 2 below the top slice: W %.1e, R %.1e",
            tag,
            r.gw, r.gr, r.gw2, r.gr2)
        @info "N5 $tag native rows at ε, ε/2 (|x| ≈ $(round(r.x; sigdigits = 2))): kinematic " *
              join([@sprintf("%.2e, %.2e (ratio %.1f)", a, b, a / b) for (a, b) in r.kin], "; ") *
              @sprintf("; model row %.2e, %.2e (ratio %.1f); invariance_residual vs the model row %.1e of the largest term",
                  r.top..., r.top[1] / r.top[2], r.own) *
              "; MORFE.jl's own kinematic rows at ε: " *
              join([@sprintf("%.1e", x) for x in r.mk], ", ")
        if r.ORD == 1
            @test r.gw < 1.0e-12 && r.gr < 1.0e-12
        else
            @test r.gw2 < 1.0e-12 && r.gr2 < 1.0e-12
        end
        @test all(a / b > 45 for (a, b) in r.kin) && r.top[1] / r.top[2] > 45      # ε⁶ (64), with room for the ε⁷ part
        @test r.own < 1.0e-12
    end
end

# N6: the left mode when the eigensolver's result spoils MORFE.jl's pairing. O3's infinite eigenvalue (B₃ has a zero row) comes as
# Inf + NaN i; MORFE.jl's `sort_left_eigenmodes` takes argmin over distances that include NaN, so the first of the master's
# conjugate pair in its sorted order gets the infinite eigenvalue's left vector, xᴴBy = 0, and that right mode is divided by
# zero. Here the conjugate comes first (its |λ| is one ulp smaller); an eigensolver whose last bits or order differ (LAPACK on
# Windows) puts the master first, and N5 stopped in left_mode. Each variant runs MORFE.jl's sorter, pairing and normaliser as
# `spectrum` does; left_mode and spectral_pair must give the left mode of the clean result to round-off.
function nm_n6()
    c = nm_o3()
    model = c.model
    n = c.n
    ORD = length(model.linear_terms) - 1
    SD = MORFE.SpectralDecomposition
    A, B = MORFE.FullOrderModel.linear_first_order_matrices(model)
    A = Matrix(A)
    B = Matrix(B)
    E = eigen(A, B)
    EL = eigen(A', B')
    ops = NthOrderModelOperators(model; load = c.load, sensors = Matrix(1.0I, n, n))
    function master(v, w, first)
        vals = copy(E.values)
        vecs = copy(E.vectors)
        lv = copy(EL.values)
        lvecs = copy(EL.vectors)
        if first                                                  # the master first among equal moduli, as on Windows
            jm = argmin([isfinite(x) ? abs(x - c.master[1]) : Inf for x in vals])
            ic = argmin([isfinite(x) ? abs(x - conj(c.master[1])) : Inf for x in vals])
            vals[ic] = conj(vals[jm])
            vecs[:, ic] .= conj.(vecs[:, jm])
            if jm > ic
                vals[[ic, jm]] .= vals[[jm, ic]]
                vecs[:, [ic, jm]] .= vecs[:, [jm, ic]]
            end
        end
        v === nothing || for (a, b) in ((vals, vecs), (lv, lvecs)), j in eachindex(a)

            isfinite(a[j]) && continue
            a[j] = v
            w === nothing || (b[:, j] .= w)
        end
        Y = reshape(vecs, n, ORD, length(vals))
        SD.sort_by_magnitude!(vals, Y)
        _, X = SD.sort_left_eigenmodes(vals, conj.(lv), reshape(lvecs, n, ORD, length(lv)))
        SD.normalise_biorthogonal!(model, Y, X)
        i = argmin([isfinite(x) ? abs(x - c.master[1]) : Inf for x in vals])
        return vals[i], Y[:, 1, i]
    end
    dL(λ, φ) = sum(k * λ^(k - 1) .* (model.linear_terms[k + 1] * φ) for k in 1:ORD)
    proj(λ, φ, ψ) = (φ * transpose(ψ)) ./ (transpose(ψ) * dL(λ, φ))   # φψᵀ/(ψᵀL′(λ)φ): free of the modes' scale and phase
    λ0, φ0 = master(nothing, nothing, false)
    # the clean result's right mode is read as left_mode reads it: where the eigensolver puts the master first among equal moduli
    # (LAPACK on Windows), MORFE.jl's normaliser divides it by zero, and the null vector of L(λ0) takes its place
    SPM._usable_mode(φ0) || (φ0 = SPM._right_mode(ops, λ0))
    ψ0 = left_mode(ops, λ0, φ0)
    P0 = proj(λ0, φ0, ψ0)
    variants = ((nothing, nothing, false), (nothing, nothing, true),
        (NaN, NaN, true), (NaN, nothing, true), (Inf, Inf, true),
        (complex(Inf, 0.0), nothing, true), (NaN, NaN, false))
    return map(variants) do (v, w, first)
        λ, φ = master(v, w, first)
        ψ = left_mode(ops, λ, φ)
        pr = spectral_pair(ops, λ, φ)
        (; v, w, first, λ = abs(λ - λ0) <= 4 * eps(abs(λ0)), finite = all(isfinite, φ),
            left = abs(1 - abs(dot(ψ0, ψ))), pair = abs(1 - abs(dot(ψ0, pr.ψ))),
            proj = norm(proj(λ, pr.φ, pr.ψ) .- P0) / norm(P0))
    end
end

@testset "N6 O3: the left mode when the eigensolver returns the infinite eigenvalue as NaN or Inf" begin
    for r in nm_n6()
        @info @sprintf("N6 infinite eigenvalue %s, vectors %s, master first %s: right mode finite %s; left mode %.1e, pair's %.1e, projector %.1e",
            r.v === nothing ? "as computed" : string(r.v), r.w === nothing ? "as computed" :
                                                           string(r.w),
            r.first, r.finite, r.left, r.pair, r.proj)
        @test r.λ
        @test r.left < 1.0e-12 && r.pair < 1.0e-12
        @test r.proj < 1.0e-10
    end
end

end # module
