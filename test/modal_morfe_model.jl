# modal_morfe_model.jl (tests): a structural model in mass-normalised modal coordinates as a MORFE.jl model,
#     q'' + diag(damping) q' + diag(omega^2) q = - Q(q, q) - T(q, q, q) + forces * loads,
# with the quadratic tensor Q (n x n x n) and the cubic tensor T (n x n x n x n) given on the left-hand side, as MultilinearMap terms
# (symmetrised over their arguments, as MORFE.jl asks of a term). Returns the package's operators of the model.
using MORFE: NthOrderModel, MultilinearMap

function modal_morfe_operators(omega, damping; quadratic, cubic, forces, observable)
    n = length(omega)
    Q = reshape((quadratic .+ permutedims(quadratic, (1, 3, 2))) ./ 2, n, n^2)
    T = zeros(n, n, n, n)
    for p in ((2, 3, 4), (2, 4, 3), (3, 2, 4), (3, 4, 2), (4, 2, 3), (4, 3, 2))
        T .+= permutedims(cubic, (1, p...)) ./ 6
    end
    T = reshape(T, n, n^3)
    terms = (MultilinearMap((r, u, v) -> (r .-= Q * kron(v, u); r), (2, 0)),
        MultilinearMap((r, u, v, w) -> (r .-= T * kron(w, kron(v, u)); r), (3, 0)))
    diagonal(d) = Matrix(Diagonal(Vector{Float64}(d)))
    model = NthOrderModel((diagonal(omega .^ 2), diagonal(damping), diagonal(ones(n))), terms)
    return NthOrderModelOperators(model; load = Matrix{Float64}(reshape(forces, n, :)), sensors = Matrix{Float64}(reshape(observable, n, :)))
end
