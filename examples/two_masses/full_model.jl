# full_model.jl (two masses): the reference, the model of model.jl under the loads of loads.jl integrated by the classical
# Runge-Kutta rule (RK4) at the step h/m, read every m steps (as the Python solver of Figure 4.10, fig:6-orders, tm_mult.py's
# fom_run).
#   fom(eps, m) -> 2 x (N + 1) matrix of the two displacements
function fom(ε, m)
    hh = h / m
    rhs(t, y) = (x = y[1:2]; v = y[3:4];
        vcat(v,
            -(C * v) .- K * x .- [κ * x[1]^3, 0.0] .+ [ε * A1 * pulse1(t), 0.0] .+
            (G1 * x) .* (ε * A2 * pulse2(t))))
    y = zeros(4)
    out = zeros(2, N + 1)
    t = 0.0
    for k in 1:(N * m)
        a = rhs(t, y)
        b = rhs(t + hh / 2, y .+ hh / 2 .* a)
        c = rhs(t + hh / 2, y .+ hh / 2 .* b)
        e = rhs(t + hh, y .+ hh .* c)
        y = y .+ hh / 6 .* (a .+ 2b .+ 2c .+ e)
        t += hh
        k % m == 0 && (out[:, k ÷ m + 1] .= y[1:2])
    end
    return out
end
