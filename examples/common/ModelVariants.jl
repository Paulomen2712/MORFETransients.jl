# ModelVariants.jl: two models made from one build of the words model without building again, shared by the walkthroughs, the tower,
# the blade, the arch and the axial beam (their comparison models, Section 6.1, Models and error measures; the axial beam is not in
# the thesis).
#   load_projected(pc): the same build with the drive of every convolution set to zero, so that the load acts on the masters only.
#   projection_of(pc): the load projected on the masters. The factors Y_a of the build obey dY/dt = mu_a Y + drive x from rest,
#     so drive = 0 gives Y_a = 0 and every monomial except the constant is 0: the rows and readouts are the letter-free master
#     rows R(z) and W(z) of order p, and the load's share on the masters' left modes (gM x) is untouched: dz/dt = R(z) + gM x,
#     y = S^T W(z). Requires no load that multiplies the state (`grows` empty).
#   one_letter_of(pc): the same build with every monomial of two or more letters removed from the rows and the readouts.
using SparseArrays
function _with(pc; kw...)
    T = typeof(pc)
    d = Dict(pairs(kw))
    T((haskey(d, f) ? d[f] : getfield(pc, f) for f in fieldnames(T))...)
end
load_projected(pc) = _with(pc; drive = [spzeros(ComplexF64, size(D)...) for D in pc.drive])
function projection_of(pc)
    all(g -> nnz(g) == 0, pc.grows) || error("grows not empty: a load multiplies the state")
    count(==(0), pc.mono_letters) == 1 && pc.mono_letters[1] == 0 ||
        error("monomial 1 is not the only letter-free one")
    load_projected(pc)
end
function one_letter_of(pc)
    keep = spdiagm(0 => ComplexF64.(pc.mono_letters .<= 1))
    _with(pc; rows = dropzeros(keep * pc.rows), obs = dropzeros(keep * pc.obs))
end
