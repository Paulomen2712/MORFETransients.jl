# full_model.jl (car): the reference of Section 6.2 (Car suspension on a rough road), the quarter car of model.jl integrated by the
# classical Runge-Kutta rule (RK4) at step T / nstep, the road read at the step's start, middle and end (the half-step samples of
# loads.jl's road). The tyre force is written out in full: ku h + cu dh/dt + 3 k2 x_u^2 h - 3 k2 x_u h^2 + k2 h^3 (the four letters of
# model.jl).
#
#   car(H, Hd, nstep) -> 2 x (nstep + 1) matrix of (x_s, x_u) from rest
function car(H, Hd, nstep)
    hh = T / nstep
    rhs(S, h, hd) = (xs = S[1]; xu = S[2]; vs = S[3]; vu = S[4]; ρ = xs - xu; rd = vs - vu;
        g = ku * h + cu * hd + 3k2 * xu^2 * h - 3k2 * xu * h^2 + k2 * h^3;
        (vs, vu, (-ks * ρ - cs * rd - k1 * ρ^3) / ms,
            (ks * ρ + cs * rd + k1 * ρ^3 - ku * xu - cu * vu - k2 * xu^3 + g) / mu))
    S = (0.0, 0.0, 0.0, 0.0)
    out = zeros(2, nstep + 1)
    for n in 1:nstep
        i = 2(n - 1) + 1
        j = i + 1
        k = i + 2
        a = rhs(S, H[i], Hd[i])
        b = rhs(S .+ hh / 2 .* a, H[j], Hd[j])
        c = rhs(S .+ hh / 2 .* b, H[j], Hd[j])
        d = rhs(S .+ hh .* c, H[k], Hd[k])
        S = S .+ hh / 6 .* (a .+ 2 .* b .+ 2 .* c .+ d)
        out[1, n + 1] = S[1]
        out[2, n + 1] = S[2]
    end
    return out
end
