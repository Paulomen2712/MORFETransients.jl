# =============================================================================
# The operators a product-form chart is built from: M, C, K, the element forces, the load and the sensor rows
# =============================================================================
#
# The product-form builder (`ProductChartBuild.jl`) reads a structural model only through these operators: products
# with M, C, K, factorisations of the dynamic stiffness L(s) = K + sC + s²M, the symmetric bi- and trilinear element
# forces on given vectors, the letters' loads and the sensor rows. Two implementations: the operators of a MORFE.jl model
# (`NthOrderModelOperators`) and sparse matrices with the element forces as callables (`SparseModelOperators`).

@doc raw"""
    ModelOperators

A structural model driven by ``L`` letters, read through its operators only:

```math
M\ddot x + C\dot x + K x + f_2(x, x) + f_3(x, x, x) = \sum_{\ell=1}^{L} g_\ell\,\dot X_\ell(t), \qquad y = S^{\mathsf T} x ,
```

with real ``M, C, K`` (``n \times n``; or the ``B_0 \dots B_p`` of a model of order ``p``), symmetric or not (the build reads the
true left modes of non-symmetric operators), the symmetric bi- and trilinear element forces ``f_2, f_3`` on the
**left-hand side**, the letters' loads ``G = (g_1, \dots, g_L)`` (``n \times L``) and the sensor rows ``S`` (``n \times p``). A subtype provides
`model_dofs`, `model_order`, `linear_mul` (and `linear_tmul` when a ``B_k`` is not symmetric), `dynamic_stiffness` (a
factorisation of ``L(s) = K + sC + s^2M`` that solves by `\`), `stiffness_shift` (``K + \sigma M``, real), `force2`, `force3`,
`model_load`, `model_sensors` and `threadsafe_operators` (there is no default). `mass_mul`, `damping_mul` and `stiffness_mul`
forward to `linear_mul` and need no method of their own.
Implementations: [`NthOrderModelOperators`](@ref) (a MORFE.jl model) and [`SparseModelOperators`](@ref) (matrices and functions).
"""
abstract type ModelOperators end

"""
    model_dofs(ops) -> Int

The number of degrees of freedom ``n``.
"""
function model_dofs end

@doc raw"""
    model_order(ops) -> Int
    linear_mul(ops, k, x), linear_tmul(ops, k, x) -> Vector
    partial_sum_mul(ops, j, s, x), partial_sum_tmul(ops, j, s, x) -> Vector

The model as the operators hold it, MORFE.jl's ``\sum_{k=0}^{p} B_k x^{(k)} = F + \sum_\ell G_\ell\dot X_\ell`` (the native order): its order ``p``; the products ``B_k x`` and ``B_k^{\mathsf T}x`` (zero for ``k > p``); and the partial
sums of thesis (3.11), ``L_j^+(s)\,x = \sum_{k=j+1}^{p} B_k s^{k-1-j} x``, ``j = 0 \dots p-1`` (for ``p = 2``: ``L_0^+ = C + sM``,
``L_1^+ = M``), and their transposes. A subtype provides `model_order`, `linear_mul` and, when ``B_k`` may be non-symmetric,
`linear_tmul` (the default is `linear_mul`).
"""
function linear_mul end
@doc (@doc linear_mul) function linear_tmul end
@doc (@doc linear_mul) function partial_sum_mul end
@doc (@doc linear_mul) function partial_sum_tmul end
linear_tmul(o::ModelOperators, k::Integer, x) = linear_mul(o, k, x)
function partial_sum_mul(o::ModelOperators, j::Integer, s::Number, x)
    p = model_order(o)
    0 <= j < p || throw(ArgumentError("partial sum L_$j⁺ of a model of order $p"))
    acc = zeros(ComplexF64, size(x))
    for k in (j + 1):p
        acc .+= ComplexF64(s)^(k - 1 - j) .* linear_mul(o, k, x)
    end
    return acc
end
function partial_sum_tmul(o::ModelOperators, j::Integer, s::Number, x)
    p = model_order(o)
    0 <= j < p || throw(ArgumentError("partial sum L_$j⁺ of a model of order $p"))
    acc = zeros(ComplexF64, size(x))
    for k in (j + 1):p
        acc .+= ComplexF64(s)^(k - 1 - j) .* linear_tmul(o, k, x)
    end
    return acc
end

"""
    mass_mul(ops, x), damping_mul(ops, x), stiffness_mul(ops, x) -> Vector

``B_2x``, ``B_1x``, ``B_0x``: for a model of order 2 the names ``Mx``, ``Cx``, ``Kx`` (one-line names for `linear_mul`; new code
reads `linear_mul` and `partial_sum_mul`).
"""
mass_mul(o::ModelOperators, x) = linear_mul(o, 2, x)
"""
    damping_mul(ops, x) -> Vector

The damping times a vector, ``Cx`` (``B_1x`` for a model of any order).

Arguments: `ops`, operators of a model (a `ModelOperators`), and `x`, a vector of `model_dofs(ops)` entries. Returns the
product, a vector of the same length. The same as `linear_mul(ops, 1, x)`.

```julia
ops = SparseModelOperators(M, C, K; force2, force3, load, sensors)
y = damping_mul(ops, ones(size(K, 1)))
```
"""
damping_mul(o::ModelOperators, x) = linear_mul(o, 1, x)
"""
    stiffness_mul(ops, x) -> Vector

The stiffness times a vector, ``Kx`` (``B_0x`` for a model of any order).

Arguments: `ops`, operators of a model (a `ModelOperators`), and `x`, a vector of `model_dofs(ops)` entries. Returns the
product, a vector of the same length. The same as `linear_mul(ops, 0, x)`.

```julia
ops = SparseModelOperators(M, C, K; force2, force3, load, sensors)
y = stiffness_mul(ops, ones(size(K, 1)))
```
"""
stiffness_mul(o::ModelOperators, x) = linear_mul(o, 0, x)

"""
    dynamic_stiffness(ops, s) -> factorisation

A factorisation of ``L(s) = \\sum_{k=0}^{p} B_k s^k`` (``K + sC + s^2M`` for ``p = 2``) at the complex shift `s`; `F \\ r` solves ``L(s)x = r`` for a vector or a
matrix of right-hand sides.
"""
function dynamic_stiffness end

@doc raw"""
    stiffness_shift(ops, σ) -> factorisation

A factorisation of the real matrix ``K + \sigma M`` (``\sigma`` real; ``-4\omega^2`` for the backbone's second solve).
"""
function stiffness_shift end

"""
    force2(ops, u, v) -> Vector{ComplexF64}
    force3(ops, u, v, w) -> Vector{ComplexF64}

The symmetric bilinear and trilinear element forces ``f_2(u, v)``, ``f_3(u, v, w)`` on given (complex) vectors, with the
sign of the left-hand side: the nonlinear restoring force is ``f_2(x, x) + f_3(x, x, x)``.
"""
function force2 end
@doc (@doc force2) function force3 end

"""
    threadsafe_operators(ops) -> Bool

Whether `force2`, `force3` and `dynamic_stiffness` may be called from several threads at once (the builder then factorises an
element's new shifts and evaluates its products in parallel when Julia runs with more than one thread). For
[`SparseModelOperators`](@ref) it is what the constructor was told (`threadsafe = false` by default).
"""
function threadsafe_operators end

"""
    release_factorisation!(ops, F)

Free a factorisation from [`dynamic_stiffness`](@ref) that the caller drops (a sparse LU keeps its factors outside Julia's
heap, behind finalizers the GC does not see). The default frees every finalizable field; operators that share part of a
factorisation between shifts free only the rest.
"""
function release_factorisation!(::ModelOperators, F)
    for name in (:numeric, :symbolic)
        hasfield(typeof(F), name) && finalize(getfield(F, name))
    end
    return nothing
end

# The transposed products Mᵀx, Cᵀx, Kᵀx, which the left modes of non-symmetric operators read (the projectors onto the master
# and kernel coordinates). The default is the product itself: operators that can only be symmetric (the modal operators) need
# no method; the sparse and MORFE operators have their own (`linear_tmul`).
# The sensor kinds: :displacement (Sᵀu), :velocity (Sᵀv) or :acceleration (Sᵀa) per sensor column; the
# default reads displacements. An acceleration sensor reads the letters' direct load through M⁻ᵀS (`mass_tsolve`).
model_sensor_kinds(o::ModelOperators) = fill(:displacement, size(model_sensors(o), 2))
function mass_tsolve(o::ModelOperators, X)
    throw(ArgumentError("acceleration sensors need M⁻ᵀ: $(typeof(o)) has no mass_tsolve"))
end

@doc raw"""
    force_fields(ops) -> Bool

Whether the operators also evaluate their element forces in a **field form**, which the builder then uses: the field of a
vector once (`force_field(ops, u)`, a `Vector{ComplexF64}`, e.g. the displacement gradients at the quadrature points), the
integrands of many products summed at the field level (`force2_field!(T, ops, a, b, coef)` and
`force3_field!(T, ops, a, b, c, coef)` add ``\text{coef}`` times the integrand of ``f_2`` or ``f_3`` at the fields to `T`,
a zero accumulator from `field_zeros(ops)`), and one assembly per sum (`force_assemble(ops, T)`), with
``f_2(u, v) = `` `force_assemble(ops, force2_field!(field_zeros(ops), ops, force_field(ops, u), force_field(ops, v), 1))`.
`false` by default; [`SparseModelOperators`](@ref) given `fields` answer `true`.
"""
force_fields(::ModelOperators) = false
@doc (@doc force_fields) function force_field end
@doc (@doc force_fields) function force2_field! end
@doc (@doc force_fields) function force3_field! end
@doc (@doc force_fields) function force_assemble end
@doc (@doc force_fields) function field_zeros end

"""
    model_load(ops) -> Matrix{Float64}
    model_sensors(ops) -> Matrix{Float64}

The letters' loads (`n × L`, one column per letter) and the sensor rows ``S`` (`n × p`, one column per sensor).
"""
function model_load end
@doc (@doc model_load) function model_sensors end

# -----------------------------------------------------------------------------
# letters whose load depends on the state
# -----------------------------------------------------------------------------

@doc raw"""
    Load(g0; G1 = nothing, G1v = nothing, G2 = nothing, G3 = nothing)

One load on the structure: where it acts, and whether it also changes a stiffness or a damping. Its history in time is given later,
to [`integrate_product`](@ref MORFETransients.OnlineIntegration.integrate_product).

```julia
force = Load([1.0, 0.0])                                       # a force on the first of two masses
spring = Load([0.0, 0.0]; G1 = [1.0 0.0; 0.0 0.0])             # a load that softens the first mass's spring
both = Load([1.0, 0.0]; G1 = [1.0 0.0; 0.0 0.0])               # one load that does both
```

# Arguments
- `g0`: the force per unit of load, one entry per unknown (zeros for a load that only multiplies the state).

# Keyword arguments
- `G1`, `G1v`: matrices; the force per unit of load that is linear in the displacement and in the velocity;
- `G2`, `G3`: functions `G2(u, v)` and `G3(u, v, w)`; the parts quadratic and cubic in the displacement.

All parts stand on the right-hand side, as a load does.

# Extended help

The load operator of one letter (the package's name for one scalar load history), a polynomial in the state (Stratonovich reading of the letter):

```math
G_\ell(x, \dot x) = g^0_\ell + G^1_\ell x + G^{1v}_\ell \dot x + G^2_\ell(x, x) + G^3_\ell(x, x, x),
\qquad M\ddot x + C\dot x + Kx + f_2 + f_3 = \sum_\ell G_\ell(x, \dot x)\,\dot X_\ell ,
```

with the **right-hand-side** sign (a load). `g0` is the additive part (a vector of length ``n``; zeros for a purely
parametric letter); `G1`, `G1v` are ``n \times n`` matrices (stored sparse) acting on the displacement and on the
velocity; `G2(u, v)` and `G3(u, v, w)` are symmetric bi- and trilinear callables on complex vectors (the load's quadratic
and cubic parts in the displacement). `G1s = [A0, A1, A2, …]` gives the linear parts slice by slice (`A_k` on ``x^{(k)}``);
a model of order ``p`` reads the slices ``0 … p − 1`` and refuses a part on a higher one. An additive letter is `Load(g0)`. Powers of the input itself (``X^2``, ``V^2``)
are not a load operator: give them as letters of their own.
"""
struct Load
    g0::Vector{Float64}
    G1::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    G1v::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    G2::Any
    G3::Any
    G1h::Vector{Union{Nothing, SparseMatrixCSC{Float64, Int}}}   # the linear parts on slices 2, 3, … (native order, step 2c)
end
function Load(g0::AbstractVector{<:Real}; G1 = nothing, G1v = nothing,
        G2 = nothing, G3 = nothing, G1s = nothing)
    n = length(g0)
    sp(A) = A === nothing ? nothing :
            (size(A) == (n, n) ? SparseMatrixCSC{Float64, Int}(sparse(A)) :
             throw(DimensionMismatch("a letter's linear part must be $n × $n")))
    nz(S) = (S !== nothing && nnz(dropzeros(S)) == 0) ? nothing : S
    # G1s: one linear part per slice (G1s[k + 1] acts on x⁽ᵏ⁾); G1 and G1v are the names of slices 0 and 1
    hs = G1s === nothing ? Any[] : collect(Any, G1s)
    if !isempty(hs)
        (G1 === nothing && G1v === nothing) ||
            throw(ArgumentError("give the linear parts either as G1, G1v or as G1s"))
        G1 = hs[1]
        length(hs) >= 2 && (G1v = hs[2])
    end
    S1 = nz(sp(G1))
    S1v = nz(sp(G1v))
    Sh = Union{Nothing, SparseMatrixCSC{Float64, Int}}[nz(sp(A)) for A in hs[3:end]]
    while !isempty(Sh) && Sh[end] === nothing
        pop!(Sh)
    end
    return Load(Vector{Float64}(g0), S1, S1v, G2, G3, Sh)
end

function is_state_letter(L::Load)
    L.G1 !== nothing || L.G1v !== nothing || L.G2 !== nothing || L.G3 !== nothing ||
        !isempty(L.G1h)
end

@doc raw"""
    multiplies_state(ops) -> Vector{Bool}
    load_state_part(ops, l, u, v) -> Vector{ComplexF64}
    load_force2(ops, l, u, v), load_force3(ops, l, u, v, w) -> Vector{ComplexF64} or nothing

The state-dependent part of letter `l`'s load ([`Load`](@ref)): which letters have one; ``G^1_\ell u + G^{1v}_\ell v``
on a displacement `u` and a velocity `v`; its quadratic and cubic parts on displacements (`nothing` when the letter has
none). The defaults (every [`ModelOperators`](@ref) without them) are additive letters.
"""
multiplies_state(ops::ModelOperators) = falses(size(model_load(ops), 2))
load_state_part(ops::ModelOperators, l::Int, u, v) = zeros(ComplexF64, model_dofs(ops))
letter_linear(ops::ModelOperators, l::Int) = false
# a letter's linear part on an item given by its slices: Σ_k G¹ₖ x⁽ᵏ⁾ (native order, step 2c); the default reads slices 0 and 1
function letter_state_slices(ops::ModelOperators, l::Int, ws)
    load_state_part(ops, l, ws[1], length(ws) >= 2 ? ws[2] : ComplexF64[])
end
load_force2(ops::ModelOperators, l::Int, u, v) = nothing
load_force3(ops::ModelOperators, l::Int, u, v, w) = nothing
letter_poly(ops::ModelOperators, l::Int) = (false, false)
@doc (@doc multiplies_state) load_state_part
@doc (@doc multiplies_state) load_force2
@doc (@doc multiplies_state) load_force3

# -----------------------------------------------------------------------------
# sparse mesh operators
# -----------------------------------------------------------------------------

@doc raw"""
    SparseModelOperators(M, C, K; force2, force3, load, sensors, threadsafe = false, ordering = :amd, fields = nothing,
                         sensor_kinds = nothing)
    SparseModelOperators(Bk::AbstractVector; force2, force3, load, sensors, …)

The structure: its mass, damping and stiffness matrices, its nonlinear forces, the loads on it and the sensors to read.

**The three matrices are given in the order `(M, C, K)`. MORFE.jl takes them in the order `(K, C, M)`.**

```julia
quadratic(u, v) = zeros(ComplexF64, 2)                         # no quadratic force
cubic(u, v, w) = ComplexF64[u[1] * v[1] * w[1], 0]             # a cubic spring on mass 1
structure = SparseModelOperators(M, C, K; force2 = quadratic, force3 = cubic, load = [Load([1.0, 0.0])], sensors = Matrix(1.0I, 2, 2))
```

# Arguments
- `M`, `C`, `K`: the sparse mass, damping and stiffness matrices.

# Keyword arguments
- `force2(u, v)`, `force3(u, v, w)`: the quadratic and cubic parts of the restoring force, on the left-hand side of the equation of
  motion; linear in each argument, symmetric, and able to take complex vectors;
- `load`: a vector of [`Load`](@ref)s, one per load; or a vector (one force) or a matrix (one force per column);
- `sensors`: one column per output, the weights of the unknowns in it;
- `sensor_kinds`: what each sensor reads, `:displacement` (the default), `:velocity` or `:acceleration`.

# Extended help

The operators of a mesh: sparse real ``M, C, K`` (symmetric or not), the element forces as callables `force2(u, v)` and
`force3(u, v, w)` (symmetric multilinear, complex arguments, the **left-hand-side** sign: the nonlinear restoring
force), the letters' loads (a vector for one letter, or one column per letter) and the sensor rows (a vector, or one
column per sensor). `threadsafe = true` declares that the force callables (and so the operators) may run on several
threads at once. `fields`, when given, is an object with methods of `force_field`, `force2_field!`, `force3_field!`,
`force_assemble` and `field_zeros` (the same forces in field form, which the builder prefers).

``L(s)`` is factorised by a sparse LU (UMFPACK) at each complex shift. Every ``L(s)`` has the same pattern (the union of
those of ``K``, ``C``, ``M``), so the pattern is formed once, each shift only fills its values, and the symbolic analysis
(fill-reducing ordering and frontal structure) of the first factorisation is shared by all later ones: a later shift costs
the numeric factorisation only, and its result is the fresh factorisation's to the last bit. `ordering` is UMFPACK's
fill-reducing ordering of that one analysis: `:amd` (UMFPACK's own default, so the solves equal those of `lu`), `:metis`
(nested dissection, usually less fill on bulky 3-D meshes) or `:best` (UMFPACK tries both and keeps the less fill, paid
once); the last two change the solves at the level of their own round-off.

The second form takes the native-order matrices ``B_0 \dots B_p`` of ``\sum_k B_k x^{(k)} + f = \sum_\ell G_\ell\dot X_\ell``
(the first is ``p = 2`` with `Bk = [K, C, M]`); the keywords are the same.

`sensor_kinds` (default `nothing`: every sensor reads the displacement): one entry per sensor column, or one for all, naming
the derivative slice the sensor reads: `:displacement` (0), `:velocity` (1), `:acceleration` (2), `:sliceK` or an integer
``k`` (slice ``k``, ``0 \le k \le p``), or `:top` (``x^{(p)}``, read through ``B_p^{-\mathsf T}``; for ``p = 2`` the
acceleration).
"""
struct SparseModelOperators{F2, F3, FF} <: ModelOperators
    B::Vector{SparseMatrixCSC{Float64, Int}}        # B_0 … B_p (B_0 = K, B_1 = C, B_2 = M for p = 2)
    f2::F2
    f3::F3
    load::Matrix{Float64}
    sensors::Matrix{Float64}
    threadsafe::Bool
    pattern::SparseMatrixCSC{ComplexF64, Int}       # the union pattern of the B_k (values unused)
    bv::Vector{Vector{Float64}}                     # each B_k on that pattern (zero where it has no entry)
    control::Vector{Float64}                        # UMFPACK's control (the ordering)
    template::Base.RefValue{Any}                    # the first factorisation, whose symbolic analysis every later one reuses
    lock::ReentrantLock
    fields::FF
    letters::Vector{Load}                     # one per letter when any letter multiplies the state; empty: all additive
    sensor_kinds::Vector{Symbol}                    # per sensor column: :displacement, :velocity or :acceleration
end

# the values of A on the (sorted, wider) pattern U: zero where A has no entry
function _on_pattern(U::SparseMatrixCSC, A::SparseMatrixCSC)
    v = zeros(Float64, nnz(U))
    ru = rowvals(U)
    ra = rowvals(A)
    va = nonzeros(A)
    @inbounds for j in 1:size(U, 2)
        p = first(nzrange(U, j))
        for q in nzrange(A, j)
            while ru[p] != ra[q]
                p += 1
            end
            v[p] = va[q]
        end
    end
    return v
end

const _UMF_ORDERING = (; amd = SparseArrays.LibSuiteSparse.UMFPACK_ORDERING_AMD,
    metis = SparseArrays.LibSuiteSparse.UMFPACK_ORDERING_METIS, best = SparseArrays.LibSuiteSparse.UMFPACK_ORDERING_BEST)

function SparseModelOperators(M::AbstractMatrix, C::AbstractMatrix, K::AbstractMatrix; kw...)
    SparseModelOperators([K, C, M]; kw...)
end

# the operators of the model Σ_{k=0}^{p} B_k x⁽ᵏ⁾ + f = Σ G Ẋ from its matrices B_0 … B_p (native order; the (M, C, K)
# form above is p = 2 with B = [K, C, M])
function SparseModelOperators(Bk::AbstractVector{<:AbstractMatrix}; force2, force3,
        load, sensors::AbstractVecOrMat{<:Real}, threadsafe::Bool = false,
        ordering::Symbol = :amd, fields = nothing,
        sensor_kinds = nothing)
    length(Bk) >= 2 || throw(ArgumentError("a model needs B_0 and at least B_1"))
    n = size(Bk[1], 1)
    all(A -> size(A) == (n, n), Bk) || throw(DimensionMismatch("every B_k must be $n × $n"))
    letters = load isa Load ? [load] :
              load isa AbstractVector{Load} ? Vector{Load}(load) : Load[]
    if !isempty(letters)
        all(L -> length(L.g0) == n, letters) ||
            throw(DimensionMismatch("every letter's load must have $n rows"))
        G = reduce(hcat, [L.g0 for L in letters])
        # a model of order p reads its letters' linear parts on the slices 0 … p − 1 only;
        # a part on a higher slice (G1v when p = 1, an entry of G1s past the p-th) was stored and never read
        pm = length(Bk) - 1
        for (l, L) in enumerate(letters)
            top = !isempty(L.G1h) ? length(L.G1h) + 1 : L.G1v !== nothing ? 1 : 0
            top <= pm - 1 || throw(ArgumentError("letter $l has a linear part on the slice x⁽$(top)⁾, which a model of " *
                "order $pm never reads (it reads x⁽⁰⁾ … x⁽$(pm - 1)⁾): give it on those slices or as another model"))
        end
        any(is_state_letter, letters) || (letters = Load[])
    else
        load isa AbstractVecOrMat{<:Real} ||
            throw(ArgumentError("load must be a vector, a matrix or Load(s)"))
        G = load isa AbstractVector ? reshape(Vector{Float64}(load), n, 1) :
            Matrix{Float64}(load)
    end
    size(G, 1) == n || throw(DimensionMismatch("load must have $n rows"))
    S = sensors isa AbstractVector ? reshape(Vector{Float64}(sensors), n, 1) :
        Matrix{Float64}(sensors)
    size(S, 1) == n || throw(DimensionMismatch("sensors must have $n rows"))
    kinds = _sensor_kinds(sensor_kinds, size(S, 2), length(Bk) - 1)
    haskey(_UMF_ORDERING, ordering) ||
        throw(ArgumentError("ordering must be one of $(keys(_UMF_ORDERING)); got :$ordering"))
    sp(A) = SparseMatrixCSC{Float64, Int}(sparse(A))
    Bs = [sp(A) for A in Bk]                                        # B_0 … B_p (K, C, M for p = 2)
    ones_of(A) = SparseMatrixCSC(n, n, A.colptr, A.rowval, ones(nnz(A)))
    U = reduce(+, (ones_of(A) for A in Bs))                         # positive values: the union pattern, nothing cancels
    pattern = SparseMatrixCSC{ComplexF64, Int}(
        n, n, U.colptr, U.rowval, zeros(ComplexF64, nnz(U)))
    control = SparseArrays.UMFPACK.get_umfpack_control(ComplexF64, Int)
    control[SparseArrays.UMFPACK.JL_UMFPACK_ORDERING] = _UMF_ORDERING[ordering]
    return SparseModelOperators(
        Bs, force2, force3, G, S, threadsafe, pattern, [_on_pattern(U, A) for A in Bs],
        control, Base.RefValue{Any}(nothing), ReentrantLock(), fields, letters, kinds)
end

# the sensor kinds, checked: one per sensor column, each :displacement, :velocity or :acceleration (nothing: all displacement)
# a sensor kind is the slice it reads (native order, step 2d): :displacement 0, :velocity 1, :acceleration 2, :sliceK K, an
# integer k, or :top = the model's order p (x⁽ᵖ⁾, through B_p⁻ᵀ; for p = 2 that is :acceleration, the reading of before)
function _kind_slice(k::Symbol)
    k === :displacement ? 0 :
    k === :velocity ? 1 :
    k === :acceleration ? 2 :
    startswith(String(k), "slice") ? parse(Int, String(k)[6:end]) :
    throw(ArgumentError("unknown sensor kind :$k"))
end
function _slice_kind(i::Integer)
    i == 0 ? :displacement : i == 1 ? :velocity : i == 2 ? :acceleration : Symbol("slice$i")
end
function _sensor_kinds(kinds, np::Integer, p::Integer = 2)
    kinds === nothing && return fill(:displacement, np)
    raw = kinds isa Union{Symbol, Integer} ? fill(kinds, np) : collect(kinds)
    length(raw) == np ||
        throw(DimensionMismatch("sensor_kinds has $(length(raw)) entries for $np sensor columns"))
    k = Symbol[x === :top ? _slice_kind(p) : x isa Integer ? _slice_kind(x) : Symbol(x)
               for x in raw]
    all(x -> 0 <= _kind_slice(x) <= p, k) ||
        throw(ArgumentError("a sensor of a model of order $p reads a slice 0 … $p (:top = $p); got $(unique(k))"))
    return k
end

function multiplies_state(o::SparseModelOperators)
    isempty(o.letters) ? falses(size(o.load, 2)) : [is_state_letter(L) for L in o.letters]
end
function letter_linear(o::SparseModelOperators, l::Int)
    !isempty(o.letters) && (o.letters[l].G1 !== nothing || o.letters[l].G1v !== nothing ||
     !isempty(o.letters[l].G1h))
end
function letter_poly(o::SparseModelOperators, l::Int)
    isempty(o.letters) ? (false, false) :
    (o.letters[l].G2 !== nothing, o.letters[l].G3 !== nothing)
end
function load_state_part(o::SparseModelOperators, l::Int, u, v)
    out = zeros(ComplexF64, model_dofs(o))
    isempty(o.letters) && return out
    L = o.letters[l]
    L.G1 === nothing || mul!(out, L.G1, u, true, true)
    (L.G1v === nothing || isempty(v)) || mul!(out, L.G1v, v, true, true)
    return out
end
function letter_state_slices(o::SparseModelOperators, l::Int, ws)
    out = load_state_part(o, l, ws[1], length(ws) >= 2 ? ws[2] : ComplexF64[])
    isempty(o.letters) && return out
    for (k, A) in enumerate(o.letters[l].G1h)                       # slices 2, 3, …
        (A === nothing || length(ws) < k + 2) || mul!(out, A, ws[k + 2], true, true)
    end
    return out
end
function load_force2(o::SparseModelOperators, l::Int, u, v)
    (isempty(o.letters) || o.letters[l].G2 === nothing) ? nothing : o.letters[l].G2(u, v)
end
function load_force3(o::SparseModelOperators, l::Int, u, v, w)
    (isempty(o.letters) || o.letters[l].G3 === nothing) ? nothing : o.letters[l].G3(u, v, w)
end

model_dofs(o::SparseModelOperators) = size(o.B[1], 1)
model_order(o::SparseModelOperators) = length(o.B) - 1
function linear_mul(o::SparseModelOperators, k::Integer, x)
    k <= model_order(o) ? o.B[k + 1] * x : zeros(promote_type(Float64, eltype(x)), size(x))
end
function linear_tmul(o::SparseModelOperators, k::Integer, x)
    k <= model_order(o) ? transpose(o.B[k + 1]) * x :
    zeros(promote_type(Float64, eltype(x)), size(x))
end
# the values of L(s) = Σ_k B_k s^k on the union pattern; for p = 2 the second-order expression (K + sC + s²M), bit for bit
function _pencil_values(o::SparseModelOperators, sc::ComplexF64)
    model_order(o) == 2 && return o.bv[1] .+ sc .* o.bv[2] .+ sc^2 .* o.bv[3]
    acc = ComplexF64.(o.bv[1])
    for k in 1:model_order(o)
        acc .+= sc^k .* o.bv[k + 1]
    end
    return acc
end

function dynamic_stiffness(o::SparseModelOperators, s::Number)
    sc = ComplexF64(s)
    P = o.pattern
    A = SparseMatrixCSC{ComplexF64, Int}(P.m, P.n, P.colptr, P.rowval, similar(P.nzval))
    A.nzval .= _pencil_values(o, sc)
    lock(o.lock)
    try
        if o.template[] === nothing                                 # the first shift: the one symbolic analysis
            F = lu(A; control = o.control)
            o.template[] = F
            return F
        end
    finally
        unlock(o.lock)
    end
    U = SparseArrays.UMFPACK
    F = U.UmfpackLU(A; control = o.control)                         # own copies of the pattern and the values
    F.symbolic = o.template[].symbolic                              # shared, read-only in the numeric factorisation
    U.umfpack_numeric!(F)
    issuccess(F) || throw(LinearAlgebra.SingularException(0))
    return F
end

function stiffness_shift(o::SparseModelOperators, σ::Real)
    σ != 0 && model_order(o) < 2 && throw(ArgumentError(                       # σ would otherwise be ignored
        "stiffness_shift(ops, σ): an order-1 model has no mass; σ = $σ would be ignored"))
    model_order(o) >= 2 ? lu(o.B[1] .+ Float64(σ) .* o.B[3]) : lu(o.B[1])
end

# L(s) as a matrix (the bordered solve at an exact resonance assembles [L(s) b; cᵀ 0] from it)
function dynamic_stiffness_matrix(o::SparseModelOperators, s::Number)
    sc = ComplexF64(s)
    P = o.pattern
    return SparseMatrixCSC{ComplexF64, Int}(
        P.m, P.n, P.colptr, P.rowval, _pencil_values(o, sc))
end

# a factorisation dropped by the builder: UMFPACK's numeric factors live outside Julia's heap and are freed at once; the
# symbolic analysis is shared by every shift of these operators and stays
function release_factorisation!(::SparseModelOperators, F)
    (hasfield(typeof(F), :numeric) && finalize(F.numeric); nothing)
end
force2(o::SparseModelOperators, u, v) = o.f2(u, v)
force3(o::SparseModelOperators, u, v, w) = o.f3(u, v, w)
threadsafe_operators(o::SparseModelOperators) = o.threadsafe
force_fields(o::SparseModelOperators) = o.fields !== nothing
force_field(o::SparseModelOperators, u) = force_field(o.fields, u)
function force2_field!(T, o::SparseModelOperators, a, b, coef)
    force2_field!(T, o.fields, a, b, coef)
end
function force3_field!(T, o::SparseModelOperators, a, b, c, coef)
    force3_field!(T, o.fields, a, b, c, coef)
end
force_assemble(o::SparseModelOperators, T) = force_assemble(o.fields, T)
field_zeros(o::SparseModelOperators) = field_zeros(o.fields)
model_load(o::SparseModelOperators) = o.load
model_sensors(o::SparseModelOperators) = o.sensors
model_sensor_kinds(o::SparseModelOperators) = o.sensor_kinds
mass_tsolve(o::SparseModelOperators, X) = SparseMatrixCSC(transpose(o.B[end])) \ X

# -----------------------------------------------------------------------------
# eigenpairs
# -----------------------------------------------------------------------------

@doc raw"""
    SpectralPair(λ, φ[, ψ])

One eigenpair ``L(\lambda)\varphi = 0`` of the pencil, ``\operatorname{Im}\lambda > 0`` (its conjugate ``(\bar\lambda,
\bar\varphi)`` is implied), or a real eigenvalue (``|\operatorname{Im}\lambda| \le 10^{-12}|\lambda|``, step 2f): one kernel
factor that is its own conjugate, with ``\varphi`` (and ``\psi``) rotated to real vectors; a master is always a pair. ``\varphi`` may be complex (non-classical damping). ``\psi`` is its left mode,
``\psi^{\mathsf T}L(\lambda) = 0``, needed when ``M``, ``C`` or ``K`` is not symmetric; `nothing` (the default) means the
transposed right mode, which is the left mode of symmetric operators. On non-symmetric operators the build computes a missing
left mode itself ([`left_mode`](@ref)).
"""
struct SpectralPair
    λ::ComplexF64
    φ::Vector{ComplexF64}
    ψ::Union{Nothing, Vector{ComplexF64}}
    function SpectralPair(λ::Number, φ::AbstractVector, ψ = nothing)
        ψ === nothing || length(ψ) == length(φ) ||
            throw(DimensionMismatch("the left mode has $(length(ψ)) entries, the right mode $(length(φ))"))
        l = ComplexF64(λ)
        if abs(imag(l)) <= 1.0e-12 * abs(l)                         # a real eigenvalue (2f): its own conjugate
            return new(complex(real(l), 0.0), _real_mode_vector(φ, "right"),
                ψ === nothing ? nothing : _real_mode_vector(ψ, "left"))
        end
        imag(l) > 0 ||
            throw(ArgumentError("a chart mode needs Im λ > 0 (its conjugate is implied) or a real λ; got λ = $λ"))
        return new(l, Vector{ComplexF64}(φ), ψ === nothing ? nothing :
                                             Vector{ComplexF64}(ψ))
    end
end
# the real representative of a mode vector of a real eigenvalue: the phase of its largest entry removed (step 2f)
function _real_mode_vector(φ::AbstractVector, which::String)
    x = Vector{ComplexF64}(φ)
    i = argmax(abs.(x))
    x .*= abs(x[i]) / x[i]
    maximum(v -> abs(imag(v)), x) <= 1.0e-8 * maximum(abs, x) ||
        throw(ArgumentError("the $which mode of a real eigenvalue is not real up to a phase"))
    return ComplexF64.(real.(x))
end
_real_mode(M::SpectralPair) = imag(M.λ) == 0

@doc raw"""
    left_mode(ops, λ, φ) -> ψ

The left mode of the eigenpair ``(\lambda, \varphi)``: ``\psi^{\mathsf T}L(\lambda) = 0``, normalised to ``\|\psi\| = 1``.
For symmetric operators it is ``\varphi`` up to a factor. It is the solution of the bordered system (one sparse LU, exact to
round-off at a simple eigenvalue, for any order p)
```math
\begin{bmatrix} L(\lambda)^{\mathsf T} & \bar\varphi \\ (L'(\lambda)\varphi)^{\mathsf T} & 0 \end{bmatrix}
\begin{bmatrix} \psi \\ \mu \end{bmatrix} = \begin{bmatrix} 0 \\ 1 \end{bmatrix},
```
nonsingular because ``\varphi^{\mathsf T}\bar\varphi = \|\varphi\|^2 \neq 0`` puts ``\bar\varphi`` outside the range of
``L(\lambda)^{\mathsf T}`` (so ``\mu = 0``) and ``\psi^{\mathsf T}L'(\lambda)\varphi \neq 0`` at a simple eigenvalue. Operators
without `dynamic_stiffness_matrix` keep the former route: three steps of inverse iteration with
``L(\tilde\lambda)^{\mathsf T}``, ``\tilde\lambda = \lambda(1 + 10^{-8})``, whose error on a pencil of order ``p \ge 2`` is
of the size of the shift (2.5e-7 in the shares of test N2's third-order model).

Only ``\lambda`` has to be finite. A right mode that is not finite (or is zero) is replaced by the null vector of ``L(\lambda)``,
read from ``\lambda`` alone: an eigensolver may return the infinite eigenvalues of a model with a singular leading matrix as
`NaN` rather than `Inf`, and MORFE.jl's `spectrum` then pairs a finite eigenvalue with the left vector of an infinite one and
scales its right mode to `NaN`. The left mode is then that of the recomputed right mode.
"""
function left_mode(ops::ModelOperators, λ::Number, φ::AbstractVector)
    l = ComplexF64(λ)
    isfinite(l) ||
        throw(ArgumentError("left_mode needs a finite eigenpair; got λ = $λ (a model with a singular " *
                            "leading matrix has infinite eigenvalues, which an eigensolver may return as Inf or NaN: choose among the finite ones)"))
    f = _usable_mode(φ) ? Vector{ComplexF64}(φ) : _right_mode(ops, l)
    applicable(dynamic_stiffness_matrix, ops, λ) || return _left_mode_inverse(ops, λ, f)
    n = length(f)
    d = zeros(ComplexF64, n)
    for k in 1:model_order(ops)                                     # L′(λ)φ = Σ_k k λ^{k−1} B_k φ
        d .+= (k * l^(k - 1)) .* linear_mul(ops, k, f)
    end
    Lt = sparse(transpose(dynamic_stiffness_matrix(ops, l)))
    A = [Lt sparse(reshape(conj.(f), n, 1));
         sparse(reshape(d, 1, n)) spzeros(ComplexF64, 1, 1)]
    x = lu(A) \ vcat(zeros(ComplexF64, n), one(ComplexF64))
    ψ = x[1:n]
    return ψ ./ norm(ψ)
end
_usable_mode(φ::AbstractVector) = all(isfinite, φ) && any(!iszero, φ)

# The right mode of a finite eigenvalue λ read from λ alone: the null vector of L(λ) = Σ_k B_k λ^k, ‖φ‖ = 1, its largest entry
# real and positive. Up to 2000 unknowns the right singular vector of the smallest singular value of the dense L(λ); above, or for
# operators without the matrix L(λ), inverse iteration from a fixed vector. For a right mode that came non-finite from an eigensolver.
function _right_mode(ops::ModelOperators, λ::Number)
    l = ComplexF64(λ)
    isfinite(l) ||
        throw(ArgumentError("the right mode needs a finite eigenvalue; got λ = $λ"))
    if applicable(dynamic_stiffness_matrix, ops, l) && model_dofs(ops) <= 2000
        x = svd(Matrix(dynamic_stiffness_matrix(ops, l))).V[:, end]
    else
        F = dynamic_stiffness(ops, l * (1 + 1.0e-12))
        n = model_dofs(ops)
        x = ComplexF64[1 + 0.1 * sin(k) for k in 1:n]
        for _ in 1:3
            x = Vector{ComplexF64}(F \ x)
            x ./= norm(x)
        end
        release_factorisation!(ops, F)
    end
    i = argmax(abs.(x))
    x .*= abs(x[i]) / x[i]
    return x ./ norm(x)
end

function _left_mode_inverse(ops::ModelOperators, λ::Number, φ::AbstractVector)
    F = dynamic_stiffness(ops, ComplexF64(λ) * (1 + 1.0e-8))
    ψ = Vector{ComplexF64}(φ) ./ norm(φ)
    for _ in 1:3
        ψ = Vector{ComplexF64}(transpose(F) \ ψ)
        ψ ./= norm(ψ)
    end
    release_factorisation!(ops, F)
    return ψ
end

# whether M, C and K are symmetric (to `tol`, on two fixed probe vectors): the left modes are then the transposed right modes
function _operators_symmetric(ops::ModelOperators; tol::Real = 1.0e-9)
    n = model_dofs(ops)
    u = [sin(0.37k + 0.1) for k in 1:n]
    v = [cos(0.91k + 0.2) for k in 1:n]
    for k in 0:model_order(ops)                                     # every B_k (for p = 2: K, C, M)
        Xv = real.(linear_mul(ops, k, v))
        Xu = real.(linear_mul(ops, k, u))
        scale = norm(u) * norm(Xv) + norm(v) * norm(Xu)
        scale == 0 && continue
        abs(dot(u, Xv) - dot(v, Xu)) / scale <= tol || return false
    end
    return true
end

@doc raw"""
    spectral_pair(ops, φ) -> SpectralPair

One mode of the structure, from its shape: the package adds the frequency and the damping.

```julia
modes = eigen(Symmetric(Matrix(K)), Symmetric(Matrix(M))).vectors
master = spectral_pair(structure, modes[:, 1])
master.λ                                                       # real part: minus the decay rate; imaginary part: the frequency in rad/s
```

# Arguments
- `ops`: the structure ([`SparseModelOperators`](@ref));
- `φ`: the mode shape, an eigenvector of `(K, M)`; the damping must keep the modes apart, as Rayleigh damping does.

# Keyword arguments
- `tol = 1e-6`: how far `φ` may be from a mode, as a relative residual; beyond it the call stops.

# Extended help

The eigenpair of a classically damped real mode ``\varphi`` (an eigenvector of ``(K, M)`` that ``C`` keeps): ``\lambda``
from the Rayleigh quotients ``m = \varphi^{\mathsf T}M\varphi``, ``c = \varphi^{\mathsf T}C\varphi``,
``k = \varphi^{\mathsf T}K\varphi``, ``\lambda = (-c + i\sqrt{4mk - c^2})/(2m)``. Throws for an overdamped mode, and for a
``\varphi`` that is not such a mode: the residual ``\|(\lambda^2M + \lambda C + K)\varphi\| / \|K\varphi\|`` must not exceed
`tol` (a damping that is not proportional, or a loosely converged mode; give `(λ, φ)` from an eigensolver of the pencil then).
"""
function spectral_pair(ops::ModelOperators, φ::AbstractVector{<:Real}; tol::Real = 1.0e-6)
    model_order(ops) == 2 ||
        throw(ArgumentError("spectral_pair(ops, φ) reads a classical mode of M, C, K; for order $(model_order(ops)) give (λ, φ)"))
    m = dot(φ, mass_mul(ops, φ))
    c = dot(φ, damping_mul(ops, φ))
    k = dot(φ, stiffness_mul(ops, φ))
    disc = 4m * k - c^2
    disc > 0 || throw(ArgumentError("the mode is not underdamped (4mk − c² = $disc)"))
    λ = complex(-c, sqrt(disc)) / (2m)
    # the Rayleigh quotients give an eigenvalue only if φ is an eigenvector of (K, M) that C keeps
    Kφ = stiffness_mul(ops, φ)
    res = norm(λ^2 .* mass_mul(ops, φ) .+ λ .* damping_mul(ops, φ) .+ Kφ) / max(norm(Kφ), floatmin(Float64))
    res <= tol || throw(ArgumentError(
        "spectral_pair(ops, φ): φ is not a classically damped mode: the residual ‖(λ²M + λC + K)φ‖/‖Kφ‖ is $res " *
        "(tol = $tol); the damping may not be proportional. Give (λ, φ) of the pencil: spectral_pair(ops, λ, φ)"))
    return SpectralPair(λ, φ)
end

@doc raw"""
    spectral_pair(ops, λ, φ; left = nothing) -> SpectralPair

One mode of the structure from its eigenvalue and its complex shape, for a damping that couples the modes.

The eigenpair ``(\lambda, \varphi)`` of any operators, ``\varphi`` complex (an eigenvector of the quadratic pencil, from an
eigensolver). On non-symmetric operators the left mode is computed ([`left_mode`](@ref)) unless `left` gives it; on symmetric
ones it is the transposed right mode and none is stored.
"""
function spectral_pair(ops::ModelOperators, λ::Number, φ::AbstractVector; left = nothing)
    if isfinite(ComplexF64(λ)) && !_usable_mode(φ)
        @warn "spectral_pair: the right mode of λ = $λ is not finite (or is zero); it is replaced by the null vector of L(λ)"
        φ = _right_mode(ops, λ)
    end
    ψ = left !== nothing ? left :
        (_operators_symmetric(ops) ? nothing : left_mode(ops, λ, φ))
    return SpectralPair(λ, φ, ψ)
end

# -----------------------------------------------------------------------------
# the master's backbone from two solves
# -----------------------------------------------------------------------------

@doc raw"""
    backbone_coefficients(ops, φ, ω) -> NamedTuple

The master's cubic backbone coefficient from two sparse solves on the operators, for a real master mode ``\varphi`` of
undamped frequency ``\omega`` (forces on the left-hand side), mass-normalised first (``\varphi^{\mathsf T}M\varphi = 1``,
so the amplitude ``a`` below is the mass-normalised modal amplitude):

```math
g = \varphi^{\mathsf T}f_2(\varphi,\varphi),\quad c_G = \varphi^{\mathsf T}f_3(\varphi,\varphi,\varphi),\quad
r = -\bigl(f_2(\varphi,\varphi) - M\varphi\,g\bigr),\quad v_0 = K^{-1}r,\quad v_2 = (K - 4\omega^2M)^{-1}r,
```
```math
p_0 = \varphi^{\mathsf T}f_2(\varphi, v_0),\quad p_2 = \varphi^{\mathsf T}f_2(\varphi, v_2),\qquad
c_{SC} = c_G + 2p_0,\quad c_M = c_G + \tfrac23(2p_0 + p_2),\qquad
\Gamma(c) = \frac{3c}{8\omega^2} - \frac{5g^2}{12\omega^4}.
```

``c_G`` is plain Galerkin's cubic coefficient, ``c_{SC}`` static condensation's (the slaves follow ``f_2`` statically) and
``c_M`` the invariant manifold's at order 3 (the slaves' response at ``0`` and ``2\omega``); the backbone of each is
``\omega(a) = \omega(1 + \Gamma a^2)`` in the master's modal amplitude ``a``. Returns
`(; ω, g, c_G, p0, p2, c_SC, c_M, Γ_plain, Γ_SC, Γ_M)`.
"""
function backbone_coefficients(ops::ModelOperators, φ0::AbstractVector{<:Real}, ω::Real)
    model_order(ops) == 2 || throw(ArgumentError(                               # it reads M, C and K
        "backbone_coefficients needs an order-2 model (it reads M, C and K); got order $(model_order(ops))"))
    φ = Vector{Float64}(φ0) ./ sqrt(dot(φ0, mass_mul(ops, φ0)))
    Mφ = mass_mul(ops, φ)
    f2φ = real.(force2(ops, φ, φ))
    g = dot(φ, f2φ)
    cG = dot(φ, real.(force3(ops, φ, φ, φ)))
    r = -(f2φ .- Mφ .* g)
    v0 = stiffness_shift(ops, 0.0) \ r
    v2 = stiffness_shift(ops, -4ω^2) \ r
    p0 = dot(φ, real.(force2(ops, φ, v0)))
    p2 = dot(φ, real.(force2(ops, φ, v2)))
    cSC = cG + 2p0
    cM = cG + 2(2p0 + p2) / 3
    Γ(c) = 3c / (8ω^2) - 5g^2 / (12ω^4)
    return (; ω = Float64(ω), g, c_G = cG, p0, p2, c_SC = cSC,
        c_M = cM, Γ_plain = Γ(cG), Γ_SC = Γ(cSC), Γ_M = Γ(cM))
end

# -----------------------------------------------------------------------------
# element forces that read velocities, and operators built from a MORFE.jl model
# -----------------------------------------------------------------------------

@doc raw"""
    velocity_forces(ops) -> Bool
    force2_items(ops, ua, va, ub, vb), force3_items(ops, ua, va, ub, vb, uc, vc) -> Vector{ComplexF64}

Element forces whose multilinear terms read velocities as well as displacements: the symmetric bi- and trilinear forms
evaluated on chart items given as (displacement, velocity) pairs, left-hand-side sign. The builder calls these when
`velocity_forces(ops)` is `true` (for [`NthOrderModelOperators`](@ref) of a model with a velocity-dependent term); the defaults
read the displacements only (`force2(ops, ua, ub)`, `force3(ops, ua, ub, uc)`).
"""
velocity_forces(::ModelOperators) = false
force2_items(ops::ModelOperators, ua, va, ub, vb) = force2(ops, ua, ub)
force3_items(ops::ModelOperators, ua, va, ub, vb, uc, vc) = force3(ops, ua, ub, uc)
@doc (@doc velocity_forces) force2_items
@doc (@doc velocity_forces) force3_items

@doc raw"""
    force_degree(ops) -> Int
    force_n(ops, us), force_n_items(ops, us, vs) -> Vector{ComplexF64}

The highest degree ``D`` of the element forces (3 by default: ``f_2`` and ``f_3`` only), and the symmetric ``d``-linear form
``f_d(u_1, \dots, u_d)`` for ``4 \le d \le D``, ``d = `` `length(us)` (left-hand-side sign; `force_n_items` with the items'
velocities `vs` for terms that read them). The builder forms products of ``d`` items for ``d = 4, \dots, D`` and evaluates them
here; [`NthOrderModelOperators`](@ref) of a model with a `MultilinearMap` of degree ≥ 4 answers
its highest degree.
"""
force_degree(::ModelOperators) = 3

@doc raw"""
    force_slices(ops, ws) -> Vector{ComplexF64}

The element force of degree ``d`` = `length(ws)` on ``d`` items given by their slices (`ws[i][k + 1]` = slice ``k`` of item ``i``;
native order), left-hand-side sign. The default reads slices 0 and 1 through `force2_items`, `force3_items`,
`force_n_items` (the order-2 interface); MORFE.jl's operators of order ``p 
e 2`` read every slice a term's multiindex names.
"""
function force_slices(ops::ModelOperators, ws)
    d = length(ws)
    v(w) = length(w) >= 2 ? w[2] : zeros(ComplexF64, length(w[1]))
    d == 2 && return force2_items(ops, ws[1][1], v(ws[1]), ws[2][1], v(ws[2]))
    d == 3 &&
        return force3_items(ops, ws[1][1], v(ws[1]), ws[2][1], v(ws[2]), ws[3][1], v(ws[3]))
    return force_n_items(ops, [w[1] for w in ws], [v(w) for w in ws])
end
function force_n(ops::ModelOperators, us)
    throw(ArgumentError("$(typeof(ops)) has no element force of degree $(length(us))"))
end
force_n_items(ops::ModelOperators, us, vs) = force_n(ops, us)
@doc (@doc force_degree) force_n
@doc (@doc force_degree) force_n_items

@doc raw"""
    NthOrderModelOperators(model::NthOrderModel; load, sensors, threadsafe = false, ordering = :amd)

The chart operators of a MORFE.jl model ``\sum_k B_k x^{(k)} = F(x, \dot x, \dots)`` of second order (``K = B_0``,
``C = B_1``, ``M = B_2``): the nonlinear terms are the model's own `MultilinearMap`s of any degree ≥ 2, evaluated through
their `f!` on the chart's items (displacement and velocity slots as the term's `multiindex` says, symmetrised over the slots,
so a term that reads velocities is carried exactly), with the sign turned to the builder's left-hand side. The loads are
letters (`load` as for [`SparseModelOperators`](@ref): a matrix of additive loads or [`Load`](@ref)s); a model term
with an external argument is refused (give it as a letter). The linear algebra (factorisations of ``L(s) = \sum_k B_k s^k``)
is [`SparseModelOperators`](@ref)'s.
Terms of degree ≥ 4 enter through `force_n`. Finite-element terms
(`FEMMultilinearMap`, e.g. MORFEFerrite's SVK terms in the model its `build_model` returns) are evaluated through MORFE.jl's
element interface, one argument per slot (generality row 3): exact, one element loop per product (the examples' mesh
operators, which sum many products at the quadrature points, stay the fast path for large meshes).
Models of order 1 and of order p ≥ 3 (generality row 4): order 1 with ``K = B_0``, ``C = B_1``, ``M = 0``; order p ≥ 3 in the
augmented coordinates ``X = (x, \dot x, \dots, x^{(p-2)})``, second order in ``X`` (the model's row and the rows
``\dot X_{j-1} - X_j = 0``); their loads and sensors are given on the model's ``n`` rows (a vector or a matrix of additive loads;
no acceleration sensors), and [`lift_mode`](@ref) takes a mode of the model to the operators' coordinates.
"""
struct NthOrderModelOperators{S <: SparseModelOperators, Q, C3, H} <: ModelOperators
    sp::S
    quad::Q
    cub::C3
    vel::Bool
    high::H                                      # the terms of degree ≥ 4 (generality row 2)
    deg::Int                                     # the highest degree, ≥ 3
    ord::Int                                     # the model's order p (generality row 4: 1 or ≥ 3 in second-order form)
    nx::Int                                      # the model's unknowns n (the operators carry (p − 1)n for p ≥ 3)
end

function NthOrderModelOperators(
        model::NthOrderModel; load, sensors, threadsafe::Bool = false,
        ordering::Symbol = :amd, sensor_kinds = nothing)
    p = length(model.linear_terms) - 1
    p >= 1 || throw(ArgumentError("NthOrderModelOperators: a model of order $p"))
    quad = Any[]
    cub = Any[]
    high = Any[]
    for t in model.nonlinear_terms
        t.multiplicity_external == 0 ||
            throw(ArgumentError("NthOrderModelOperators: a term with an external argument; give the load as a Load"))
        t.deg >= 2 ||
            throw(ArgumentError("NthOrderModelOperators: a nonlinear term of degree $(t.deg)"))
        t.deg == 2 ? push!(quad, t) : t.deg == 3 ? push!(cub, t) : push!(high, t)
    end
    # a slot that reads a derivative x⁽ʲ⁾, j ≥ 1 (MORFE.jl's multiindex counts the slots per derivative order)
    vel = any(t -> sum(t.multiindex[2:end]; init = 0) > 0, Iterators.flatten((
        quad, cub, high)))
    n = size(model.linear_terms[1], 1)
    z = (u, v) -> zeros(ComplexF64, n)
    # the model's B_0 … B_p as they are (native order: no augmented unknowns; for p = 2 the (M, C, K) of before)
    sp = SparseModelOperators(collect(model.linear_terms); force2 = z,
        force3 = (u, v, w) -> zeros(ComplexF64, n), load, sensors,
        threadsafe, ordering, sensor_kinds)
    return NthOrderModelOperators(sp, Tuple(quad), Tuple(cub), vel, Tuple(high),
        maximum((t.deg for t in high); init = 3), p, n)
end

@doc raw"""
    lift_mode(ops::NthOrderModelOperators, λ, φ) -> Vector{ComplexF64}

A mode ``\varphi`` of the model in the operators' coordinates: ``\varphi`` itself for the native operators of every order. Only operators built by the second-order rewrite (kept in the tests as a check) live in augmented coordinates,
``(\varphi, \lambda\varphi, \dots, \lambda^{p-2}\varphi)``. Pass it to [`spectral_pair`](@ref) with ``\lambda``.
"""
lift_mode(o::NthOrderModelOperators, λ::Number, φ::AbstractVector) = (o.ord <= 2 ||
                                                                      o.ord ==
                                                                      model_order(o.sp)) ?
                                                                     Vector{ComplexF64}(φ) :
                                                                     reduce(
    vcat, [ComplexF64(λ)^j .* Vector{ComplexF64}(φ) for j in 0:(o.ord - 2)])

# a slot of an order-p model that reads x⁽ʲ⁾ on the item (u, v) of the second-order form: block j of u for j ≤ p − 2, the last
# block of v for j = p − 1 (order 1: u itself)
function _slot_arg(o::NthOrderModelOperators, j::Int, item)
    o.ord == 1 && return item[1]
    n = o.nx
    return j <= o.ord - 2 ? view(item[1], (j * n + 1):((j + 1) * n)) :
           view(item[2], ((o.ord - 2) * n + 1):((o.ord - 1) * n))
end
# the symmetric form of a term of an order-p model (p ≠ 2) on the items, added to the model's rows of `out`
function _term_form_p!(out, o::NthOrderModelOperators, t, items)
    d = length(items)
    js = Int[]
    for (j, c) in enumerate(t.multiindex), _ in 1:c

        push!(js, j - 1)
    end
    tmp = zeros(ComplexF64, o.nx)
    if all(==(js[1]), js) && t.fully_asymmetric !== true
        apply_term!(tmp, t, (_slot_arg(o, js[1], x) for x in items)...)
    else
        perms = _perms(d)
        for p in perms
            apply_term!(tmp, t, (_slot_arg(o, js[k], items[p[k]]) for k in 1:d)...)
        end
        tmp ./= length(perms)
    end
    view(out, 1:(o.nx)) .+= tmp
    return out
end
function _term_form!(out, o::NthOrderModelOperators, t, items)
    o.ord == model_order(o.sp) ? _term_form!(out, t, items) :
    _term_form_p!(out, o, t, items)
end

# a term on items given as their slices (native order p): slot k reads slice j_k of its item, j_k from the term's multiindex;
# the mean over the slot orders when the slots read different slices (or the term is not symmetric within its group)
function _term_form_native!(out, t, ws)
    d = length(ws)
    js = Int[]
    for (j, c) in enumerate(t.multiindex), _ in 1:c

        push!(js, j - 1)
    end
    if all(==(js[1]), js) && t.fully_asymmetric !== true
        apply_term!(out, t, (w[js[1] + 1] for w in ws)...)
        return out
    end
    tmp = zeros(ComplexF64, length(out))
    perms = _perms(d)
    for p in perms
        apply_term!(tmp, t, (ws[p[k]][js[k] + 1] for k in 1:d)...)
    end
    out .+= tmp ./ length(perms)
    return out
end

# the symmetric form of a term on items a_i = (u_i, v_i): (1/d!) Σ over the slot permutations, slot k reading the displacement
# for the first multiindex[1] slots and the velocity for the rest; one call when every slot reads the same derivative and
# the term is symmetric within its group (MORFE.jl's assumption unless fully_asymmetric)
const _PERMS2 = ((1, 2), (2, 1))
const _PERMS3 = ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))
@doc raw"""
    apply_term!(out, term, args...) -> out

Adds one nonlinear term of a MORFE.jl model, evaluated on given vectors, to `out`: ``\text{out} \mathrel{+}= F_d(a_1, \dots, a_d)``, in
MORFE.jl's sign (the term stands on the right-hand side of the equation of motion).

```julia
cubic = MultilinearMap((r, u, v, w) -> (r[1] -= u[1] * v[1] * w[1]; r), (3, 0))
apply_term!(zeros(ComplexF64, 2), cubic, [1.0, 0.0], [2.0, 0.0], [3.0, 0.0])      # [-6, 0]
```

# Arguments
- `out`: a complex vector, one entry per unknown, changed in place;
- `term`: a `MultilinearMap` (called through its function) or a `FEMMultilinearMap` (evaluated by one loop over the elements of the mesh);
- `args`: one vector per slot of the term; they may all be different.

# Extended help

MORFE.jl's own `evaluate_term!` reads one state in every slot. The build needs products of different vectors, hence this function; for
a finite element term it runs the same loop through the element interface MORFE.jl exports (`fem_elements`, `scatter_qp!`,
`accumulate_qp!`, `assemble_element!`, …), with one row of the quadrature-point buffer per slot.
"""
apply_term!(out, t, args...) = (getfield(t, :f!)(out, args...); out)
function apply_term!(out, t::FEMMultilinearMap, args...)
    nqp = fem_n_qp(t)
    d = length(args)
    # the term's own buffer holds as many rows as distinct columns it was built for (MORFEFerrite's build_model asks for one):
    # with one argument per slot, d rows are needed
    buf = fem_qp_buffer(t)
    buffer = size(buf, 1) >= d ? buf : similar(buf, d, size(buf, 2))
    Fe = zeros(ComplexF64, fem_ndofs_per_cell(t))
    for element in fem_elements(t)
        fem_reinit!(element, t)
        for (slot, a) in enumerate(args)
            scatter_qp!(view(buffer, slot, 1:nqp), a, element, t)
        end
        fill!(Fe, zero(ComplexF64))
        for q in 1:nqp
            accumulate_qp!(Fe, ntuple(k -> buffer[k, q], d), 1.0, element,
                q, fem_getdetJdV(element, q, t), t)
        end
        assemble_element!(out, Fe, element, t)
    end
    return out
end
function _perms(d::Int)
    d == 1 ? [(1,)] :
    [(p[1:(k - 1)]..., d, p[k:end]...) for p in _perms(d - 1) for k in 1:d]
end   # all d! orders
function _term_form!(out, t, items)
    d = length(items)
    i0 = t.multiindex[1]
    if (i0 == d || i0 == 0) && t.fully_asymmetric !== true
        apply_term!(out, t, (i0 == d ? (x[1] for x in items) : (x[2] for x in items))...)
        return out
    end
    tmp = zeros(ComplexF64, length(out))
    perms = d == 2 ? _PERMS2 : d == 3 ? _PERMS3 : _perms(d)
    for p in perms
        apply_term!(tmp, t, (k <= i0 ? items[p[k]][1] : items[p[k]][2] for k in 1:d)...)
    end
    out .+= tmp ./ length(perms)
    return out
end

function force2_items(o::NthOrderModelOperators, ua, va, ub, vb)
    out = zeros(ComplexF64, model_dofs(o))
    for t in o.quad
        _term_form!(out, o, t, ((ua, va), (ub, vb)))
    end
    return out .*= -1                                               # MORFE.jl's terms are on the right-hand side
end
function force3_items(o::NthOrderModelOperators, ua, va, ub, vb, uc, vc)
    out = zeros(ComplexF64, model_dofs(o))
    for t in o.cub
        _term_form!(out, o, t, ((ua, va), (ub, vb), (uc, vc)))
    end
    return out .*= -1
end
function force_n_items(o::NthOrderModelOperators, us, vs)
    d = length(us)
    out = zeros(ComplexF64, model_dofs(o))
    for t in o.high
        t.deg == d && _term_form!(out, o, t, Tuple(zip(us, vs)))
    end
    return out .*= -1
end
force_n(o::NthOrderModelOperators, us) = force_n_items(o, us, [_nov(o) for _ in us])
force_degree(o::NthOrderModelOperators) = o.deg
# native order p ≠ 2: each term reads the slices it names; p = 2 (and the rewrite's operators) the order-2 interface, as before
function force_slices(o::NthOrderModelOperators, ws)
    (o.ord == 2 || o.ord != model_order(o.sp)) &&
        return invoke(force_slices, Tuple{ModelOperators, Any}, o, ws)
    d = length(ws)
    out = zeros(ComplexF64, model_dofs(o))
    for t in (d == 2 ? o.quad : d == 3 ? o.cub : o.high)
        t.deg == d && _term_form_native!(out, t, ws)
    end
    return out .*= -1                                               # MORFE.jl's terms are on the right-hand side
end
_nov(o::NthOrderModelOperators) = zeros(ComplexF64, model_dofs(o))
force2(o::NthOrderModelOperators, u, v) = force2_items(o, u, _nov(o), v, _nov(o))
function force3(o::NthOrderModelOperators, u, v, w)
    force3_items(o, u, _nov(o), v, _nov(o), w, _nov(o))
end
velocity_forces(o::NthOrderModelOperators) = o.vel
model_dofs(o::NthOrderModelOperators) = model_dofs(o.sp)
model_order(o::NthOrderModelOperators) = model_order(o.sp)
linear_mul(o::NthOrderModelOperators, k::Integer, x) = linear_mul(o.sp, k, x)
linear_tmul(o::NthOrderModelOperators, k::Integer, x) = linear_tmul(o.sp, k, x)
dynamic_stiffness(o::NthOrderModelOperators, s::Number) = dynamic_stiffness(o.sp, s)
function dynamic_stiffness_matrix(o::NthOrderModelOperators, s::Number)
    dynamic_stiffness_matrix(o.sp, s)
end
stiffness_shift(o::NthOrderModelOperators, σ::Real) = stiffness_shift(o.sp, σ)
release_factorisation!(o::NthOrderModelOperators, F) = release_factorisation!(o.sp, F)
threadsafe_operators(o::NthOrderModelOperators) = false
model_load(o::NthOrderModelOperators) = model_load(o.sp)
model_sensors(o::NthOrderModelOperators) = model_sensors(o.sp)
model_sensor_kinds(o::NthOrderModelOperators) = model_sensor_kinds(o.sp)
mass_tsolve(o::NthOrderModelOperators, X) = mass_tsolve(o.sp, X)
multiplies_state(o::NthOrderModelOperators) = multiplies_state(o.sp)
letter_linear(o::NthOrderModelOperators, l::Int) = letter_linear(o.sp, l)
letter_poly(o::NthOrderModelOperators, l::Int) = letter_poly(o.sp, l)
function load_state_part(o::NthOrderModelOperators, l::Int, u, v)
    load_state_part(o.sp, l, u, v)
end
function letter_state_slices(o::NthOrderModelOperators, l::Int, ws)
    letter_state_slices(o.sp, l, ws)
end
load_force2(o::NthOrderModelOperators, l::Int, u, v) = load_force2(o.sp, l, u, v)
load_force3(o::NthOrderModelOperators, l::Int, u, v, w) = load_force3(o.sp, l, u, v, w)
