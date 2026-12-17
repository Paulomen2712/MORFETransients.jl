# Discrete Fourier transforms of any length and linear convolution, without a package dependency.
#
# A radix-2 Cooley–Tukey transform with exactly computed twiddles serves power-of-two lengths; every other length goes through
# Bluestein's chirp, whose convolution is again a power-of-two transform. Sign and scaling are those of numpy.fft:
# dft(x)[k+1] = Σ_j x[j+1] e^{−2πi jk/n}, idft without the 1/n is not offered (idft divides by n).

function _fft_pow2!(x::Vector{ComplexF64}, sgn::Int)
    n = length(x)
    ispow2(n) || throw(ArgumentError("_fft_pow2!: length $n is not a power of two"))
    j = 0
    for i in 0:(n - 2)
        if i < j
            x[i + 1], x[j + 1] = x[j + 1], x[i + 1]
        end
        m = n >> 1
        while m >= 1 && j & m != 0
            j ⊻= m
            m >>= 1
        end
        j |= m
    end
    len = 2
    while len <= n
        half = len >> 1
        tw = [cispi(sgn * 2 * k / len) for k in 0:(half - 1)]
        @inbounds for s in 1:len:n
            for k in 0:(half - 1)
                u = x[s + k]
                v = x[s + k + half] * tw[k + 1]
                x[s + k] = u + v
                x[s + k + half] = u - v
            end
        end
        len <<= 1
    end
    return x
end

function _dft(x::AbstractVector, sgn::Int)
    n = length(x)
    n == 0 && return ComplexF64[]
    if ispow2(n)
        return _fft_pow2!(ComplexF64.(x), sgn)
    end
    # Bluestein: jk = (j² + k² − (k − j)²)/2; the chirp is evaluated on j² mod 2n to keep its phase exact.
    chirp = [cispi(sgn * Float64(mod(widen(j)^2, 2n)) / n) for j in 0:(n - 1)]
    M = nextpow(2, 2n - 1)
    a = zeros(ComplexF64, M)
    b = zeros(ComplexF64, M)
    for j in 0:(n - 1)
        a[j + 1] = x[j + 1] * chirp[j + 1]
        b[j + 1] = conj(chirp[j + 1])
        j > 0 && (b[M - j + 1] = conj(chirp[j + 1]))
    end
    _fft_pow2!(a, -1)
    _fft_pow2!(b, -1)
    a .*= b
    _fft_pow2!(a, +1)
    return [a[k + 1] / M * chirp[k + 1] for k in 0:(n - 1)]
end

"""
    dft(x) -> Vector{ComplexF64}

The discrete Fourier transform of `x` (any length), numpy's sign: `X[k+1] = Σⱼ x[j+1] e^{−2πi jk/n}`.
"""
dft(x::AbstractVector) = _dft(x, -1)

"""
    idft(X) -> Vector{ComplexF64}

The inverse of [`dft`](@ref) (divides by the length).
"""
idft(X::AbstractVector) = _dft(X, +1) ./ length(X)

"""
    rdft(x, n = length(x)) -> Vector{ComplexF64}

The first `n ÷ 2 + 1` coefficients of the transform of the real `x`, zero-padded (or truncated) to length `n` (numpy's `rfft`).
"""
function rdft(x::AbstractVector{<:Real}, n::Integer = length(x))
    y = zeros(Float64, n)
    m = min(n, length(x))
    y[1:m] .= x[1:m]
    return dft(y)[1:(n ÷ 2 + 1)]
end

"""
    convolve(a, b) -> Vector

The full linear convolution `c[k] = Σ_j a[j] b[k − j]` (length `length(a) + length(b) − 1`), by power-of-two transforms.
Real inputs give a real result.
"""
function convolve(a::AbstractVector, b::AbstractVector)
    L = length(a) + length(b) - 1
    M = nextpow(2, L)
    A = zeros(ComplexF64, M)
    A[1:length(a)] .= a
    B = zeros(ComplexF64, M)
    B[1:length(b)] .= b
    _fft_pow2!(A, -1)
    _fft_pow2!(B, -1)
    A .*= B
    _fft_pow2!(A, +1)
    c = A[1:L] ./ M
    return (eltype(a) <: Real && eltype(b) <: Real) ? real.(c) : c
end
