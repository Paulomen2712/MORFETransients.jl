# reduced_model.jl (two masses): the words model of joint order P (Chapter 4; master order = joint order = letter order = P),
# master the in-phase pair, kernel the out-of-phase pair, built by the package with the fields kept for the invariance
# residual (Section 3.5).
#   build(P) -> the built model
function build(P)
    tb = @elapsed pc = parametrise(ops, master, [slave]; master_order = P,
        joint_order = P, max_load_letters = P, fields = true)
    tsay(@sprintf("joint order %d: build %.1f s, %d convolutions, %d plan monomials, %d field columns",
        P, tb, length(pc.rates),
        length(pc.mono_parent), length(pc.fields.cols)))
    return pc
end
