# The native order-p build. The two masses of Example 3.1
# (m = 1, k_g = 10, k_c = 5, c = 0.06, a cubic spring κ = 55 on mass 1, one letter on mass 1), master the slower pair, kernel
# the other, master order 3, joint degree 3, letter order 2.
#   G0  the general path (`general = true`, `_build_full_p!`) at p = 2 against the p = 2 path: every coefficient to 1e-12 (both
#       builds take the one path, so G0 reads 0; the guard's size is that of a round-off gap, 7.7e-15 (drive) and 2.9e-15 (obs));
#   N1  the same model in first-order form, p = 1 with N = 4 (state y = (x, ẋ); B_0 = [0 −I; K C], B_1 = diag(I, M)): the reduced
#       dynamics' rows and the sensor rows equal those of the p = 2 chart to 1e-10.
module CoreNative

using Test, LinearAlgebra, SparseArrays, Printf
using MORFETransients
const SPM = MORFETransients.StochasticParametrisationMethod

const NV_K = [15.0 -5.0; -5.0 15.0]
const NV_C = 0.06 .* Matrix(1.0I, 2, 2)
const NV_M = Matrix(1.0I, 2, 2)
const NV_κ = 55.0
nv_f2(n) = (u, v) -> zeros(ComplexF64, n)

function nv_ops2()
    f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = NV_κ * u[1] * v[1] * w[1]; y)
    return SparseModelOperators(sparse(NV_M), sparse(NV_C), sparse(NV_K);
        force2 = nv_f2(2), force3 = f3, load = [1.0, 0.0],
        sensors = reshape([1.0, 0.0], 2, 1))
end
# first-order form: rows 1–2 ẋ − v = 0, rows 3–4 M v̇ + C v + K x + f(x) = g Ẋ
function nv_ops1()
    Z = zeros(2, 2)
    B0 = [Z -Matrix(1.0I, 2, 2); NV_K NV_C]
    B1 = [Matrix(1.0I, 2, 2) Z; Z NV_M]
    f3(u, v, w) = (y = zeros(ComplexF64, 4); y[3] = NV_κ * u[1] * v[1] * w[1]; y)
    return SparseModelOperators([sparse(B0), sparse(B1)]; force2 = nv_f2(4),
        force3 = f3, load = [0.0, 0.0, 1.0, 0.0],
        sensors = reshape([1.0, 0.0, 0.0, 0.0], 4, 1))
end

function nv_gap(a::AbstractVector{<:AbstractArray}, b::AbstractVector{<:AbstractArray})   # the drives: one matrix per letter
    length(a) != length(b) ? Inf :
    maximum((nv_gap(x, y) for (x, y) in zip(a, b)); init = 0.0)
end
function nv_gap(a, b)
    (s = maximum(abs, b; init = 0.0);
        d = maximum(abs, Array(a) .- Array(b); init = 0.0); s == 0 ? d : d / s)
end
const NV_FIELDS = (:lm, :gM, :rates, :drive, :rows, :obs)

ops2 = nv_ops2()
Φ = eigen(Symmetric(NV_K)).vectors
m2 = spectral_pair(ops2, Φ[:, 1])
k2 = spectral_pair(ops2, Φ[:, 2])
function build(ops, master, kernel; general = false)
    SPM._parametrise_product(ops, master, [kernel]; master_order = 3, joint_degree = 3,
        letter_order = 2, general)
end
pc2 = build(ops2, m2, k2)

@testset "G0 the general path at p = 2 equals the p = 2 path" begin
    pg = build(ops2, m2, k2; general = true)
    gaps = Dict(f => nv_gap(getfield(pg, f), getfield(pc2, f)) for f in NV_FIELDS)
    @info "G0 general path vs p = 2 path (relative to each field's max): " *
          join(["$f $(@sprintf("%.1e", gaps[f]))" for f in NV_FIELDS], ", ")
    @test pg.counts.atoms == pc2.counts.atoms && pg.counts.monomials == pc2.counts.monomials
    @test maximum(values(gaps)) < 1.0e-12
end

@testset "N1 the two masses in first-order form (p = 1, N = 4) equal the p = 2 chart" begin
    ops1 = nv_ops1()
    @test SPM.model_order(ops1) == 1
    lift(m) = spectral_pair(ops1, m.λ, vcat(m.φ, m.λ .* m.φ))           # the same right mode: x = φ z + …, ẋ = λφ z + …
    pc1 = build(ops1, lift(m2), lift(k2))
    gaps = Dict(f => nv_gap(getfield(pc1, f), getfield(pc2, f)) for f in NV_FIELDS)
    @info "N1 p = 1 (N = 4) vs p = 2 (N = 2) (relative to each field's max): " *
          join(["$f $(@sprintf("%.1e", gaps[f]))" for f in NV_FIELDS], ", ") *
          "; atoms $(pc1.counts.atoms) / $(pc2.counts.atoms), monomials $(pc1.counts.monomials) / $(pc2.counts.monomials)"
    @test pc1.counts.atoms == pc2.counts.atoms &&
          pc1.counts.monomials == pc2.counts.monomials
    @test gaps[:rows] < 1.0e-10 && gaps[:obs] < 1.0e-10
    @test maximum(values(gaps)) < 1.0e-10
end

# N1d (step 2d): sensors on slices. The p = 2 chart reads x₁, ẋ₁, ẍ₁ (kinds :displacement, :velocity, :acceleration); the p = 1
# chart reads the state y = (x, ẋ): y₁ and y₃ on slice 0, and ẏ₃ = ẍ₁ on the top (kind :top, through B₁⁻ᵀ). Sensor rows and the
# acceleration's direct part (feed0) to 1e-10.
@testset "N1d sensors on slices: p = 1 (slice 0 and :top) against p = 2 (displacement, velocity, acceleration)" begin
    e1 = reshape([1.0, 0.0], 2, 1)
    f3a(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = NV_κ * u[1] * v[1] * w[1]; y)
    o2 = SparseModelOperators(sparse(NV_M), sparse(NV_C), sparse(NV_K);
        force2 = nv_f2(2), force3 = f3a, load = [1.0, 0.0],
        sensors = hcat(e1, e1, e1), sensor_kinds = [
            :displacement, :velocity, :acceleration])
    Z = zeros(2, 2)
    B0 = [Z -Matrix(1.0I, 2, 2); NV_K NV_C]
    B1 = [Matrix(1.0I, 2, 2) Z; Z NV_M]
    f3b(u, v, w) = (y = zeros(ComplexF64, 4); y[3] = NV_κ * u[1] * v[1] * w[1]; y)
    S1 = [1.0 0.0 0.0; 0.0 0.0 0.0; 0.0 1.0 1.0; 0.0 0.0 0.0]
    o1 = SparseModelOperators([sparse(B0), sparse(B1)]; force2 = nv_f2(4),
        force3 = f3b, load = [0.0, 0.0, 1.0, 0.0],
        sensors = S1, sensor_kinds = [0, 0, :top])
    m2s = spectral_pair(o2, Φ[:, 1])
    k2s = spectral_pair(o2, Φ[:, 2])
    lift(m) = spectral_pair(o1, m.λ, vcat(m.φ, m.λ .* m.φ))
    pa = build(o2, m2s, k2s)
    pb = build(o1, lift(m2s), lift(k2s))
    g = (obs = nv_gap(pb.obs, pa.obs), feed0 = nv_gap(pb.feed0, pa.feed0),
        rows = nv_gap(pb.rows, pa.rows))
    @info @sprintf("N1d sensors on slices, p = 1 vs p = 2: obs %.1e, feed0 %.1e, rows %.1e",
        g.obs, g.feed0, g.rows)
    @test size(pb.feed0) == size(pa.feed0)
    @test maximum(values(g)) < 1.0e-10
end

end # module
