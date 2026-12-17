# The pieces of the retired modal kernel chart that the product chart and the hit models use: the exponential step weights of a factor, the fixture reader, the hit train.

@doc raw"""
    convolution_step_weights(μ, h) -> (E, Eh, w, v)

The exact integral of ``\dot h = \mu h + f`` over one step for ``f`` the quadratic through ``(f_0, f_m, f_1)`` at
``(0, h/2, h)``: ``h(h) = E\,h_0 + w_1 f_0 + w_2 f_m + w_3 f_1`` and ``h(h/2) = E_h h_0 + v_1 f_0 + v_2 f_m + v_3 f_1``,
from ``\varphi_k(x) = \int_0^1 e^{x(1-\sigma)} \sigma^{k-1}/(k-1)!\,d\sigma`` (series below ``|x| = 1``, the recurrence
``\varphi_{k+1} = (\varphi_k - 1/k!)/x`` above): ``w = h(\varphi_1 - 3\varphi_2 + 4\varphi_3,\; 4\varphi_2 - 8\varphi_3,\;
4\varphi_3 - \varphi_2)(\mu h)``, ``v = \tfrac h2(\varphi_1 - \tfrac32\varphi_2 + \varphi_3,\; 2\varphi_2 - 2\varphi_3,\;
\varphi_3 - \tfrac12\varphi_2)(\mu h/2)``. A piecewise-quadratic input is integrated exactly.
"""
function convolution_step_weights(μ::Number, h::Real)
    φ(x) = begin
        if abs(x) < 1
            p1 = p2 = p3 = zero(x)
            t = one(x)
            f1, f2, f3 = 1.0, 2.0, 6.0
            for j in 0:24
                p1 += t / f1
                p2 += t / f2
                p3 += t / f3
                t *= x
                f1 *= (j + 2)
                f2 *= (j + 3)
                f3 *= (j + 4)
            end
            (p1, p2, p3)
        else
            e = exp(x)
            p1 = (e - 1) / x
            p2 = (p1 - 1) / x
            p3 = (p2 - 0.5) / x
            (p1, p2, p3)
        end
    end
    x = μ * h
    a1, a2, a3 = φ(x)
    b1, b2, b3 = φ(x / 2)
    w = (h * (a1 - 3a2 + 4a3), h * (4a2 - 8a3), h * (4a3 - a2))
    v = (h / 2 * (b1 - 1.5b2 + b3), h / 2 * (2b2 - 2b3), h / 2 * (b3 - 0.5b2))
    return exp(x), exp(x / 2), w, v
end
"""
    read_convolution_fixture(dir) -> Dict{String, Array}

A directory holding `index.txt` (`name dtype ndims d1 … dn`, dtype `f8 | c16 | i8`) and one little-endian, column-major
`<name>.bin` per array (the writer, a Python export of the thesis's runs, is not part of the package; the format is all it
needs). Index arrays in it are 1-based; `*offsets` are 0-based counts.
"""
function read_convolution_fixture(dir::AbstractString)
    out = Dict{String, Array}()
    for line in eachline(joinpath(dir, "index.txt"))
        p = split(line)
        isempty(p) && continue
        name, dt, nd = p[1], p[2], parse(Int, p[3])
        dims = Tuple(parse.(Int, p[4:(3 + nd)]))
        T = dt == "f8" ? Float64 :
            dt == "c16" ? ComplexF64 :
            dt == "i8" ? Int64 : error("unknown dtype $dt in $dir")
        A = Array{T}(undef, dims)
        open(io -> read!(io, A), joinpath(dir, name * ".bin"))
        out[name] = A
    end
    return out
end

@doc raw"""
    ImpactTrain(steps, letters, impulses)

A train of hits on the load letters of the reduced model (a `ProductParametrisation`): hit ``i`` is the impulse ``I_i\,\delta(t - k_i h)`` on letter
``\ell_i``, at the step boundary ``t = k_i h`` (`steps[i] = k_i`, ``0 \le k_i \le N``), so that ``X_{\ell_i}`` rises by
``I_i`` there. Hits at the same boundary are summed per letter and applied as one jump (the flow of the summed field, as
`impact_jump!` says), so their order does not matter.

# Fields
- `steps::Vector{Int}`: the step boundary ``k_i`` of each hit (``0 \le k_i \le N``);
- `letters::Vector{Int}`: the letter ``\ell_i`` it acts on;
- `impulses::Vector{Float64}`: its impulse ``I_i``.
"""
struct ImpactTrain
    steps::Vector{Int}
    letters::Vector{Int}
    impulses::Vector{Float64}
    function ImpactTrain(steps::AbstractVector{<:Integer}, letters::AbstractVector{<:Integer},
            impulses::AbstractVector{<:Real})
        length(steps) == length(letters) == length(impulses) ||
            throw(DimensionMismatch("steps, letters and impulses differ in length"))
        all(>=(0), steps) || throw(ArgumentError("a hit before t = 0"))
        o = sortperm(steps; alg = MergeSort)
        return new(Int.(steps[o]), Int.(letters[o]), Float64.(impulses[o]))
    end
end
