# The second-order rewrite of a MORFE.jl model of order p ≠ 2.
# It was the package's first construction of such models; it stays as an independent check of the native
# build (test N2). Order 1: K = B₀, C = B₁, M = 0; order p ≥ 3: the augmented coordinates (x, ẋ, …, x⁽ᵖ⁻²⁾), second order in
# them. The operators it returns have ord = p over second-order sparse operators, so the terms read the augmented blocks
# (`_slot_arg`) and the chart's modes are lifted (`lift_mode`).
using SparseArrays, LinearAlgebra
const _RW = MORFETransients.StochasticParametrisationMethod
function morfe_rewrite_ops(
        model; load, sensors, threadsafe = false, ordering = :amd, sensor_kinds = nothing)
    p = length(model.linear_terms) - 1
    p >= 1 || throw(ArgumentError("NthOrderModelOperators: a model of order $p"))
    Bk = model.linear_terms
    nx = size(Bk[1], 1)
    quad = Any[]
    cub = Any[]
    high = Any[]
    for t in model.nonlinear_terms
        t.multiplicity_external == 0 ||
            throw(ArgumentError("NthOrderModelOperators: a term with an external argument; give the load as a letter"))
        t.deg >= 2 ||
            throw(ArgumentError("NthOrderModelOperators: a nonlinear term of degree $(t.deg)"))
        t.deg == 2 ? push!(quad, t) : t.deg == 3 ? push!(cub, t) : push!(high, t)
    end
    vel = p >= 2 && any(t -> t.multiindex[p] > 0, Iterators.flatten((quad, cub, high)))   # a slot that reads x⁽ᵖ⁻¹⁾
    (load isa AbstractVecOrMat{<:Real}) ||
        throw(ArgumentError("NthOrderModelOperators of order $p: the load is a vector or a matrix of additive loads"))
    (sensor_kinds !== nothing &&
     any(==(:acceleration), sensor_kinds isa Symbol ? (sensor_kinds,) : sensor_kinds)) &&
        throw(ArgumentError("NthOrderModelOperators of order $p: no acceleration sensors (M is singular)"))
    N = p == 1 ? nx : (p - 1) * nx
    blocks = Dict(:K => (Int[], Int[], Float64[]), :C => (Int[], Int[], Float64[]),
        :M => (Int[], Int[], Float64[]))
    function add_block!(which, A, r0, c0)
        r, c, v = SparseArrays.findnz(sparse(A))
        X = blocks[which]
        append!(X[1], r .+ r0)
        append!(X[2], c .+ c0)
        append!(X[3], v)
    end
    if p == 1
        add_block!(:K, Bk[1], 0, 0)
        add_block!(:C, Bk[2], 0, 0)
    else
        for k in 0:(p - 2)
            add_block!(:K, Bk[k + 1], 0, k * nx)
        end
        add_block!(:C, Bk[p], 0, (p - 2) * nx)
        add_block!(:M, Bk[p + 1], 0, (p - 2) * nx)
        Id = sparse(1.0I, nx, nx)
        for j in 1:(p - 2)
            add_block!(:C, Id, j * nx, (j - 1) * nx)
            add_block!(:K, -Id, j * nx, j * nx)
        end
    end
    mk(which) = (X = blocks[which]; sparse(X[1], X[2], X[3], N, N))
    pad(A) = (
        A2 = A isa AbstractVector ? reshape(Vector{Float64}(A), :, 1) : Matrix{Float64}(A);
        size(A2, 1) == nx ||
            throw(DimensionMismatch("loads and sensors are given on the model's $nx rows"));
        vcat(A2, zeros(N - nx, size(A2, 2))))
    z = (u, v) -> zeros(ComplexF64, N)
    sp = _RW.SparseModelOperators(mk(:M), mk(:C), mk(:K); force2 = z,
        force3 = (u, v, w) -> zeros(ComplexF64, N), load = pad(load),
        sensors = pad(sensors), threadsafe, ordering, sensor_kinds)
    return _RW.NthOrderModelOperators(sp, Tuple(quad), Tuple(cub), vel, Tuple(high),
        maximum((t.deg for t in high); init = 3), p, nx)
end
