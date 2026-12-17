# ---- the factor cache: L(s) factorised once per distinct (rounded) shift, conjugate-aware, least recently used out first
mutable struct _FactorisationCache{O}
    ops::O
    budget::Float64
    keys::Vector{ComplexF64}
    factors::Dict{ComplexF64, Any}
    bytes::Dict{ComplexF64, Float64}
    total::Float64
    misses::Int
    hits::Int
    conj_hits::Int
    evicted::Int
    peak::Float64
    t_factorise::Float64
    t_solve::Float64          # seconds in factorisations and in back-substitutions
    shift_digits::Int         # the significant digits of a shift's key (`_pc_round`)
end
function _FactorisationCache(ops, budget; shift_digits::Integer = 10)
    _FactorisationCache{ModelOperators}(ops, Float64(budget), ComplexF64[],
        Dict{ComplexF64, Any}(), Dict{ComplexF64, Float64}(),
        0.0, 0, 0, 0, 0, 0.0, 0.0, 0.0, Int(shift_digits))
end

# a sparse LU (UMFPACK) keeps its factors outside Julia's heap; the GC does not count that memory, so a dropped
# factorisation is freed at once — by the operators, which know what of it is shared between shifts
_free_factorisation!(ops, F) = release_factorisation!(ops, F)

# every factorisation of a finished build freed (the plan holds none)
function _release!(c::_FactorisationCache)
    foreach(F -> _free_factorisation!(c.ops, F), values(c.factors))
    empty!(c.factors)
    empty!(c.bytes)
    empty!(c.keys)
    c.total = 0.0
    return c
end

function _factorisation_bytes(F)
    F isa Diagonal && return 16.0 * length(F.diag)
    return try
        20.0 * nnz(F)
    catch
        16.0 * size(F, 1)^2
    end
end

function _touch!(c::_FactorisationCache, k)
    i = findfirst(==(k), c.keys)
    i === nothing || deleteat!(c.keys, i)
    push!(c.keys, k)
end

# (factor, conjugated?) for the shift s
function _factorise!(c::_FactorisationCache, s::Number)
    k = _pc_round(s; shift_digits = c.shift_digits)
    kc = _pc_round(conj(s); shift_digits = c.shift_digits)
    if haskey(c.factors, k)
        c.hits += 1
        _touch!(c, k)
        return c.factors[k], false
    elseif haskey(c.factors, kc)
        c.conj_hits += 1
        _touch!(c, kc)
        return c.factors[kc], true
    end
    t = time_ns()
    F = dynamic_stiffness(c.ops, s)
    c.t_factorise += (time_ns() - t) / 1.0e9
    c.misses += 1
    b = _factorisation_bytes(F)
    c.factors[k] = F
    c.bytes[k] = b
    c.total += b
    push!(c.keys, k)
    while c.total > c.budget && length(c.keys) > 1
        old = popfirst!(c.keys)
        c.total -= c.bytes[old]
        _free_factorisation!(c.ops, c.factors[old])
        delete!(c.factors, old)
        delete!(c.bytes, old)
        c.evicted += 1
    end
    c.peak = max(c.peak, c.total)
    return F, false
end

# the shifts not yet in the cache (nor their conjugates), factorised on several threads when Julia has them and the
# operators allow it — as many at once as there are threads, so that no more than that many factors exceed the cache's
# budget — and stored in the given order, as one-at-a-time misses would store them
# A threaded region of the build runs one BLAS thread per Julia thread (code review #3): the build's threads factorise or
# evaluate forces in parallel, and BLAS's own threads on top of them would oversubscribe the cores. The caller's BLAS thread
# count is restored afterwards; with one Julia thread nothing changes.
function _one_blas_thread(f)
    n = BLAS.get_num_threads()
    n == 1 && return f()
    BLAS.set_num_threads(1)
    try
        return f()
    finally
        BLAS.set_num_threads(n)
    end
end

function _prefactorise!(c::_FactorisationCache, shifts::Vector{ComplexF64})
    new = ComplexF64[]
    seen = Set{ComplexF64}()
    for s in shifts
        k = _pc_round(s; shift_digits = c.shift_digits)
        kc = _pc_round(conj(s); shift_digits = c.shift_digits)
        (haskey(c.factors, k) || haskey(c.factors, kc) || k in seen || kc in seen) &&
            continue
        push!(new, s)
        push!(seen, k)
    end
    (Threads.nthreads() > 1 && threadsafe_operators(c.ops) && length(new) > 1) || return c
    for chunk in Iterators.partition(new, Threads.nthreads())
        Fs = Vector{Any}(undef, length(chunk))
        t = time_ns()
        _one_blas_thread() do
            Threads.@threads for i in eachindex(chunk)
                Fs[i] = dynamic_stiffness(c.ops, chunk[i])
            end
        end
        c.t_factorise += (time_ns() - t) / 1.0e9
        for (s, F) in zip(chunk, Fs)
            k = _pc_round(s; shift_digits = c.shift_digits)
            b = _factorisation_bytes(F)
            c.factors[k] = F
            c.bytes[k] = b
            c.total += b
            push!(c.keys, k)
            c.misses += 1
            while c.total > c.budget && length(c.keys) > 1
                old = popfirst!(c.keys)
                c.total -= c.bytes[old]
                _free_factorisation!(c.ops, c.factors[old])
                delete!(c.factors, old)
                delete!(c.bytes, old)
                c.evicted += 1
            end
            c.peak = max(c.peak, c.total)
        end
    end
    return c
end

function _solve!(c::_FactorisationCache, s::Number, R)
    F, cj = _factorise!(c, s)
    t = time_ns()
    X = cj ? conj.(F \ conj.(R)) : F \ R
    c.t_solve += (time_ns() - t) / 1.0e9
    return X
end

# L(s)ᵀX = R with the same cached factorisation (non-symmetric operators' top adjoint): L(s̄) = conj(L(s)) for real operators
function _solve_t!(c::_FactorisationCache, s::Number, R)
    F, cj = _factorise!(c, s)
    t = time_ns()
    X = cj ? conj.(transpose(F) \ conj.(R)) : transpose(F) \ R
    c.t_solve += (time_ns() - t) / 1.0e9
    return X
end

# ---- the adjoint basis of the top joint degree: V real orthonormal, y_r(s) = V (VᵀL(s)V)⁻¹ VᵀS ------------------------
#
# The greedy loop reads the residual ‖L(s) V X(s) − S‖ / ‖S‖ at every unsampled top shift after every new sample. On the
# mesh that is three n × r products per shift (r the basis size), and the sweep grows as samples² × shifts × n. Both are
# moved into the reduced space, exactly: W = [S, KV, CV, MV] is kept as Q T (thin, Q orthonormal, columns appended by
# classical Gram–Schmidt twice), so that L(s) V X − S = W c(s) with c = (−I; X; sX; s²X) and ‖W c‖ = ‖T c‖, at a cost
# independent of n. With Rayleigh damping (C = αM + βK, checked on the reduced matrices to round-off) the reduced pencil
# (1 + sβ) K_r + (sα + s²) M_r is diagonalised once per sample, so X(s) costs r² p per shift instead of an r³ solve.
# `_adjoint_x` (the sensor rows the chart keeps) is unchanged.
mutable struct _AdjointBasis
    S::Matrix{Float64}
    V::Matrix{Float64}
    KV::Matrix{Float64}
    CV::Matrix{Float64}
    MV::Matrix{Float64}
    CtV::Matrix{Float64}
    MtV::Matrix{Float64}    # non-symmetric operators: CᵀV, MᵀV (the top projects Vᵀ C u, Vᵀ M u)
    Kr::Matrix{Float64}
    Cr::Matrix{Float64}
    Mr::Matrix{Float64}
    VS::Matrix{Float64}
    samples::Vector{ComplexF64}
    Q::Matrix{Float64}                            # n × k: an orthonormal basis of the columns of W
    Tcols::Vector{Vector{Float64}}                # W's columns in that basis (length ≤ k, zero-padded on use)
    T::Matrix{Float64}                            # k × (columns of W)
    iK::Vector{Int}
    iC::Vector{Int}
    iM::Vector{Int}   # the columns of W holding KV, CV, MV (S is 1:p)
    rayleigh::Union{Nothing, NTuple{2, Float64}}
    Φ::Matrix{Float64}
    κ::Vector{Float64}
    Y0::Matrix{Float64}   # K_r Φ = M_r Φ diag(κ), ΦᵀM_rΦ = I, Y0 = Φᵀ VS
end

function _AdjointBasis(S, n)
    A = _AdjointBasis(S, zeros(n, 0), zeros(n, 0), zeros(n, 0), zeros(n, 0),
        zeros(n, 0), zeros(n, 0), zeros(0, 0), zeros(0, 0), zeros(0, 0),
        zeros(0, size(S, 2)), ComplexF64[], zeros(n, 0), Vector{Float64}[],
        zeros(0, 0), Int[], Int[], Int[], nothing,
        zeros(0, 0), Float64[], zeros(0, size(S, 2)))
    foreach(w -> _qr_append!(A, Vector{Float64}(w)), eachcol(S))
    return A
end

# one column w of W appended to Q T (classical Gram–Schmidt, twice); a column already in the span to round-off adds no q
function _qr_append!(A::_AdjointBasis, w::Vector{Float64})
    nw = norm(w)
    k = size(A.Q, 2)
    c = k > 0 ? transpose(A.Q) * w : Float64[]
    r = k > 0 ? w .- A.Q * c : copy(w)
    if k > 0
        c2 = transpose(A.Q) * r
        r .-= A.Q * c2
        c .+= c2
    end
    ν = norm(r)
    if ν > 1.0e-14 * nw
        A.Q = hcat(A.Q, r ./ ν)
        push!(c, ν)
    end
    push!(A.Tcols, c)
    return length(A.Tcols)
end

# C_r = αM_r + βK_r to round-off? Least squares on the scaled columns by pivoted QR (the normal equations square a
# conditioning that is already poor: K_r spans ω² over the basis); when K_r ∝ M_r (one direction) any solution with a
# round-off residual serves, since only αM_r + βK_r enters the pencil
function _rayleigh_fit(Kr, Cr, Mr)
    isempty(Cr) && return nothing
    scale = max(maximum(abs, Cr), floatmin())
    nm = max(norm(Mr), floatmin())
    nk = max(norm(Kr), floatmin())
    X = hcat(vec(Mr) ./ nm, vec(Kr) ./ nk)
    ab = qr(X, ColumnNorm()) \ vec(Cr)
    α = ab[1] / nm
    β = ab[2] / nk
    maximum(abs, Cr .- α .* Mr .- β .* Kr) <= 1.0e-12 * scale || return nothing
    return (α, β)
end

function _adjoint_add!(A::_AdjointBasis, ops, Y::AbstractMatrix, s; symmetric::Bool = true)
    push!(A.samples, s)
    for col in eachcol(Y), w in (real(col), imag(col))

        nw = norm(w)
        nw == 0 && continue
        v = w ./ nw
        for _ in 1:2
            size(A.V, 2) > 0 && (v .-= A.V * (transpose(A.V) * v))
        end
        nv = norm(v)
        nv < 1.0e-10 && continue
        v ./= nv
        kv = linear_mul(ops, 0, v)
        cv = linear_mul(ops, 1, v)
        mv = linear_mul(ops, 2, v)
        A.V = hcat(A.V, v)
        A.KV = hcat(A.KV, kv)
        A.CV = hcat(A.CV, cv)
        A.MV = hcat(A.MV, mv)
        symmetric || (A.CtV = hcat(A.CtV, real.(linear_tmul(ops, 1, v)));
            A.MtV = hcat(A.MtV, real.(linear_tmul(ops, 2, v))))
        push!(A.iK, _qr_append!(A, kv))
        push!(A.iC, _qr_append!(A, cv))
        push!(A.iM, _qr_append!(A, mv))
    end
    sym(X) = (X .+ transpose(X)) ./ 2
    if symmetric
        A.Kr = sym(transpose(A.V) * A.KV)
        A.Cr = sym(transpose(A.V) * A.CV)
        A.Mr = sym(transpose(A.V) * A.MV)
    else                                    # (VᵀKV)ᵀ = VᵀKᵀV: the reduced adjoint pencil of non-symmetric operators
        A.Kr = Matrix(transpose(transpose(A.V) * A.KV))
        A.Cr = Matrix(transpose(transpose(A.V) * A.CV))
        A.Mr = Matrix(transpose(transpose(A.V) * A.MV))
    end
    A.VS = transpose(A.V) * A.S
    k = size(A.Q, 2)
    A.T = zeros(k, length(A.Tcols))
    for (j, c) in enumerate(A.Tcols)
        A.T[1:length(c), j] .= c
    end
    A.rayleigh = symmetric ? _rayleigh_fit(A.Kr, A.Cr, A.Mr) : nothing
    if A.rayleigh !== nothing
        E = eigen(Symmetric(A.Kr), Symmetric(A.Mr))
        A.Φ = E.vectors
        A.κ = E.values
        A.Y0 = transpose(A.Φ) * A.VS
    end
    return A
end

_adjoint_x(A::_AdjointBasis, s) = (A.Kr .+ s .* A.Cr .+ s^2 .* A.Mr) \ ComplexF64.(A.VS)

# X(s) for the residual: through the diagonalised pencil under Rayleigh damping, else the reduced solve
function _adjoint_x_sweep(A::_AdjointBasis, s)
    A.rayleigh === nothing && return _adjoint_x(A, s)
    α, β = A.rayleigh
    d = (1 + s * β) .* A.κ .+ (s * α + s^2)
    return A.Φ * (A.Y0 ./ d)
end

function _adjoint_residual(A::_AdjointBasis, s)
    X = _adjoint_x_sweep(A, s)
    p = size(A.S, 2)
    c = zeros(ComplexF64, size(A.T, 2), p)
    for i in 1:p
        c[i, i] = -1
    end
    for (j, (ik, ic, im)) in enumerate(zip(A.iK, A.iC, A.iM)), i in 1:p

        x = X[j, i]
        c[ik, i] = x
        c[ic, i] = s * x
        c[im, i] = s^2 * x
    end
    R = A.T * c
    return maximum(norm(view(R, :, i)) / norm(view(A.S, :, i)) for i in 1:p)
end

