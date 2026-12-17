# LeastSquares: the least-squares solver of the identification's stages.

"""The `λ` grid GCV searches: `1e-12 … 1e2`, four points per decade."""
const GCV_GRID = 10.0 .^ range(-12, 2; step = 0.25)

# GCV of the Tikhonov filter over the thin SVD, n‖(I − A_λ)T‖² / tr(I − A_λ)², with `outside` the
# part of ‖T‖² outside the range of U and β = UᵀT.
function _gcv(S, β, outside, n, λ)
    residual, trace = outside, Float64(n)
    for i in eachindex(S)
        f = S[i]^2 / (S[i]^2 + λ)
        trace -= f
        residual += (1 - f)^2 * sum(abs2, view(β, i, :))
    end
    return trace > 0 ? n * residual / trace^2 : Inf
end

"""
    solve_least_squares(Θ, T; λ = 0.0) -> (C, report)

`min ‖Θ C − T‖² + λ‖D⁻¹C‖²`, one column of `T` per right-hand side, on the column-scaled `Θ D`:
pivoted QR for a number `λ` (0 = least squares, `> 0` = ridge by augmentation), the thin SVD with
Tikhonov filter factors and `λ` by generalised cross-validation for `λ = :gcv`. The report is
`(; λ, rank, cond, residual, relative_residual, parameters, samples, at_edge)` of the scaled system; `at_edge` is true
when GCV chose the first or last point of `GCV_GRID` (the minimum may lie outside the grid), false otherwise.
Optional `column_scales` freezes the preconditioner across alternating solves;
`diagnostics=false` skips the diagnostic SVD on the numeric-λ path (rank is `missing`).
`pivoted=false` factors a `λ > 0` system by blocked Householder QR without column pivoting:
faster on large designs, and safe because the ridge rows make the stacked system full rank.
With `λ = 0` the column-pivoted QR is always used; it is also the default.
"""
function solve_least_squares(Θ::AbstractMatrix, T::AbstractVecOrMat;
        λ::Union{Real, Symbol} = 0.0, column_scales = nothing,
        diagnostics = true, pivoted = true)
    targets = T isa AbstractVector ? reshape(T, :, 1) : T
    n, np = size(Θ)
    size(targets, 1) == n ||
        throw(DimensionMismatch("Θ has $n rows and the targets $(size(targets, 1))."))
    λ isa Symbol && λ !== :gcv && throw(ArgumentError("`λ` is a number or :gcv; got :$λ."))
    scales = column_scales === nothing ?
             [let s = norm(view(Θ, :, j))
                  s > 0 ? 1 / s : 1.0
              end
              for j in 1:np] : collect(column_scales)
    length(scales) == np && all(s -> isfinite(s) && s > 0, scales) ||
        throw(ArgumentError("Invalid column scales."))
    if λ isa Real
        λ >= 0 || throw(ArgumentError("λ must be non-negative; got $λ."))
        λused = Float64(λ)
        # One buffer holds the scaled design and, for λ > 0, its ridge rows; it is factored in place
        # (the same numbers the former scaled copy, stacked copy and factor copy held).
        A = Matrix{Float64}(undef, λused == 0 ? n : n + np, np)
        @views A[1:n, :] .= Θ .* scales'
        if λused > 0
            @views fill!(A[(n + 1):end, :], 0.0)
            for j in 1:np
                A[n + j, j] = sqrt(λused)
            end
        end
        σ = diagnostics ? svdvals(A[1:n, :]) : Float64[]
        factor = pivoted || λused == 0 ? qr!(A, ColumnNorm()) : qr!(A)
        Cs = factor \ (λused == 0 ? Matrix{Float64}(targets) :
              vcat(Matrix{Float64}(targets), zeros(np, size(targets, 2))))
    else
        Θs = Θ .* scales'
        F = svd(Θs)
        σ = F.S
        β = F.U' * targets
        outside = sum(abs2, targets .- F.U * β)
        λused = Float64(GCV_GRID[argmin([_gcv(σ, β, outside, n, l) for l in GCV_GRID])])
        Cs = F.V * ((σ ./ (σ .^ 2 .+ λused)) .* β)
    end
    C = Cs .* scales
    tol = max(n, np) * eps(Float64) * (isempty(σ) ? 0.0 : σ[1])
    residual, scale = norm(Θ * C - targets), norm(targets)
    return C,
    (; λ = λused, rank = diagnostics ? count(>(tol), σ) : missing,
        cond = isempty(σ) ? NaN : (σ[end] > 0 ? σ[1] / σ[end] : Inf),
        residual, relative_residual = scale > 0 ? residual / scale : residual,
        parameters = np, samples = n,
        at_edge = λ isa Symbol && (λused == GCV_GRID[1] || λused == GCV_GRID[end]))   # λ at an end of the grid
end
