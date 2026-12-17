# loads.jl (car): the road of Section 6.2 (Car suspension on a rough road). A random-phase sum over the frequencies k dw (dw = 2 pi /
# T, T = 60 s) with the spectrum of a road of roughness Av at speed vv (amplitude eps sqrt(2 Av bb vv / ((bb vv)^2 + w^2) dw)),
# sampled by a radix-2 transform on 2 nstep points (the half steps of the full model's RK4); its rate likewise. The road phases: the
# 50 roads of the thesis figures (fixtures/road_phases/, numpy's draws) or car.jl's own seeded road for the check.
#
#   road(th, eps, nstep) -> (H, Hd) on 2 nstep + 1 samples;  road_load(H, Hd) -> the load columns h, dh/dt, h^2, h^3
#   road_phases() -> 3819 x 50 matrix;  check_road_phases(nstep) -> car.jl's road 1 (seed 20261115 + 40001)
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
const Av, bb, vv = 3.5e-5, 0.4, 30.0
const T = 60.0

function fft_plus!(a::Vector{ComplexF64})       # car.jl's radix-2 transform
    n = length(a)
    j = 0
    for i in 0:(n - 1)
        i < j && ((a[i + 1], a[j + 1]) = (a[j + 1], a[i + 1]))
        m = n >> 1
        while m >= 1 && (j & m) != 0
            j ⊻= m
            m >>= 1
        end
        j |= m
    end
    len = 2
    while len <= n
        half = len >> 1
        tw = let len = len
            [cis(2π * k / len) for k in 0:(half - 1)]
        end   # let: len is not boxed
        for s in 1:len:n, k in 0:(half - 1)

            u = a[s + k]
            v = a[s + k + half] * tw[k + 1]
            a[s + k] = u + v
            a[s + k + half] = u - v
        end
        len <<= 1
    end
    return a
end

function road(th, eps, nstep)                    # car.jl's road() with the phases given and the grid 2 nstep
    n2 = 2nstep
    dw = 2π / T
    K = length(th)
    w = (1:K) .* dw
    amp = eps .* sqrt.(2 .* Av .* bb .* vv ./ ((bb * vv)^2 .+ w .^ 2) .* dw)
    a = zeros(ComplexF64, n2)
    a[2:(K + 1)] .= amp .* cis.(th)
    ad = zeros(ComplexF64, n2)
    ad[2:(K + 1)] .= im .* w .* amp .* cis.(th)
    H = real.(fft_plus!(a))
    Hd = real.(fft_plus!(ad))
    return vcat(H, H[1]), vcat(Hd, Hd[1])
end

road_load(H, Hd) = hcat(H, Hd, H .^ 2, H .^ 3)

function road_phases()
    reshape(
        collect(reinterpret(Float64,
            read(thesis_data("car", "fixtures", "road_phases", "i1_road_phases.bin")))),
        3819,
        50)
end

function check_road_phases(nstep)
    dw = 2π / T
    K = min(floor(Int, 400 / dw), nstep - 1)
    return 2π .* rand(MersenneTwister(20261115 + 1000 * 40 + 1), K)
end

# The seed of the 5 000 roads per level of the thesis's road statistics (its script is not in the release) with Julia's draws (MersenneTwister(CAR_ROADS_SEED + round(100 level)),
# phases 2 pi rand): the base number of qc_engine.seed_of, the generator Julia's (the original drew numpy's).
const CAR_ROADS_SEED = 20261109
