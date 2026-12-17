# =============================================================================
# The load's direct part in x⁽ᵖ⁻¹⁾ of a model whose leading matrix B_p is singular
# =============================================================================
#
# With P, Q bases of the kernels of B_p and B_pᵀ, the rows Qᵀ of the model hold no x⁽ᵖ⁾, so a load enters x⁽ᵖ⁻¹⁾ itself there:
#     x⁽ᵖ⁻¹⁾ = W⁽ᵖ⁻¹⁾ + Σ_ℓ E_ℓ Ẋ_ℓ,   E_ℓ = Z G_ℓ^eff,   Z = P (Qᵀ B_{p−1} P)⁻¹ Qᵀ,
#     G_ℓ^eff = G_ℓ(W) + D_{p−1}F(W) · E_ℓ:
# a force that reads x⁽ᵖ⁻¹⁾ gives the letter a load that multiplies the masters and the atoms. For an invertible B_p there is no
# such part: `_direct_part` returns nothing and the build is untouched. A row whose own highest derivative is below p − 1, and a
# force of degree two in the direct part (Ẋ_ℓ Ẋ_m), are refused.

struct _DirectPart{TP, TF, TQ}
    P::TP
    F::TF
    Qt::TQ                            # Z x = P (F \ (Qt x)), F the factorisation of Qᵀ B_{p−1} P
end
function _direct_mul(Z::_DirectPart, x::AbstractVector)
    Vector{ComplexF64}(Z.P * (Z.F \ Vector{ComplexF64}(Z.Qt * x)))
end

# an item whose slice p − 1 is e and whose other slices are zero
function _direct_item(p::Int, e)
    Vector{ComplexF64}[k == p - 1 ? Vector{ComplexF64}(e) : zeros(ComplexF64, length(e))
                       for k in 0:(p - 1)]
end
function _probe(n::Int, a::Real)
    ComplexF64[sin(a * k + 0.3) + im * cos(0.71a * k + 0.1) for k in 1:n]
end

# bases of the kernels of B_p and of its transpose (nothing: B_p is invertible). Up to 500 unknowns from a singular value
# decomposition of B_p with its rows and columns scaled to one; above, the zero rows and columns of B_p.
function _leading_kernels(ops::ModelOperators)
    n = model_dofs(ops)
    p = model_order(ops)
    if n <= 500
        B = Matrix{Float64}(real.(linear_mul(ops, p, Matrix(1.0I, n, n))))
        sc(x) = (a = maximum(abs, x); a == 0 ? 1.0 : 1 / a)
        dr = [sc(view(B, i, :)) for i in 1:n]
        B1 = dr .* B
        dc = [sc(view(B1, :, j)) for j in 1:n]
        S = svd(B1 .* transpose(dc))
        r = count(>(10n * eps() * max(S.S[1], floatmin())), S.S)
        r == n && return nothing
        return dc .* S.V[:, (r + 1):n], dr .* S.U[:, (r + 1):n]
    end
    x = real.(_probe(n, 0.37)) .+ 2.0
    ir = findall(iszero, real.(linear_mul(ops, p, x)))
    ic = findall(iszero, real.(linear_tmul(ops, p, x)))
    isempty(ir) && isempty(ic) && return nothing
    length(ir) == length(ic) ||
        throw(ArgumentError("the leading matrix B_$p has $(length(ir)) zero rows and $(length(ic)) zero columns: not supported"))
    unit(ix) = sparse(ix, 1:length(ix), ones(length(ix)), n, length(ix))
    return unit(ic), unit(ir)
end

# whether an element force reads the direction e in slice k of an item
function _force_reads(ops::ModelOperators, e, k::Int)
    n = model_dofs(ops)
    p = model_order(ops)
    it = Vector{ComplexF64}[j == k ? Vector{ComplexF64}(e) : zeros(ComplexF64, n)
                            for j in 0:(p - 1)]
    full(a) = Vector{ComplexF64}[_probe(n, a + 0.13j) for j in 0:(p - 1)]
    return any(
        d -> any(!iszero, force_slices(ops, [i == 1 ? it : full(0.2i) for i in 1:d])),
        2:force_degree(ops))
end

function _direct_part(ops::ModelOperators)
    n = model_dofs(ops)
    p = model_order(ops)
    b = model_load(ops)
    nl = size(b, 2)
    nl == 0 && return nothing
    slices = _kind_slice.(model_sensor_kinds(ops))
    S = model_sensors(ops)
    st = multiplies_state(ops)
    reading = [s for s in eachindex(slices) if slices[s] == p - 1]
    # x⁽ᵖ⁻¹⁾ is read by nothing: no direct part is needed (a structure without velocity forces stops here)
    (p == 1 || p >= 3 || velocity_forces(ops) || !isempty(reading) || any(st)) ||
        return nothing
    K = _leading_kernels(ops)
    K === nothing && return nothing
    P, Q = K
    Qt = transpose(Q)
    (any(st) || any(l -> norm(Qt * b[:, l]) > 1.0e-13 * norm(b[:, l]), 1:nl)) ||
        return nothing   # no load on these rows
    e = P * real.(_probe(size(P, 2), 0.53))
    f = P * real.(_probe(size(P, 2), 0.91))
    letter_reads(x) = any(1:nl) do l
        any(!iszero, letter_state_slices(ops, l, _direct_item(p, x))) && return true
        has2, has3 = letter_poly(ops, l)
        y = _probe(n, 0.4)
        return p == 1 &&
               ((has2 && any(!iszero, load_force2(ops, l, ComplexF64.(x), y))) ||
                (has3 && any(!iszero, load_force3(ops, l, ComplexF64.(x), y, y))))
    end
    A = Matrix{Float64}(Qt * real.(linear_mul(ops, p - 1, P)))
    s = svdvals(A)
    if s[end] <= 10n * eps() * max(s[1], floatmin())
        any(k -> _force_reads(ops, e, k), 0:(p - 1)) || return nothing
        throw(ArgumentError("a load acts on an equation whose highest derivative is below x^($(p - 1)), and a force reads that unknown: " *
                            "the load would enter two derivatives directly. Write the model with that equation solved"))
    end
    (_force_reads(ops, e, p - 1) || letter_reads(e) ||
     any(s -> norm(transpose(S[:, s]) * P) > 0, reading)) || return nothing
    letter_reads(e) &&
        throw(ArgumentError("a load multiplies x^($(p - 1)) of an equation that carries a load directly in x^($(p - 1)): a product of two load rates"))
    e2 = _direct_item(p, e)
    f2 = _direct_item(p, f)
    full(i) = Vector{ComplexF64}[_probe(n, 0.2i + 0.13j) for j in 0:(p - 1)]
    for d in 2:force_degree(ops)
        any(!iszero, force_slices(ops, [i == 1 ? e2 : i == 2 ? f2 : full(i) for i in 1:d])) &&
            throw(ArgumentError("a force of degree $d multiplies x^($(p - 1)) with itself on an equation that carries a load directly in x^($(p - 1)): a product of two load rates"))
    end
    return _DirectPart(P, lu(A), Qt)
end
