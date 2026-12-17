# loads.jl (two masses): the two smooth pulses of the case of Figure 4.10 (fig:6-orders), A1 pulse1(t) on letter 1 and A2 pulse2(t) on
# letter 2 (A1 = 0.2, A2 = 0.4), both scaled by the size eps; three master periods at the step h = 0.01.
#   rates(eps) -> the load at the step ends and midpoints (2N + 1 rows, two letters)
const A1, A2 = 0.2, 0.4
pulse1(t) = t < 2.0 ? sin(π * t / 2)^2 * (1 + cos(3.1t)) : 0.0
pulse2(t) = 0.5 < t < 4.5 ? sin(π * (t - 0.5) / 4)^2 * (0.6 + cos(2.3t)) : 0.0
T = 3 * 2π / abs(imag(master.λ));
h = 0.01;
N = round(Int, T / h)
function rates(ε)
    hcat([ε * A1 * pulse1((j - 1) * h / 2) for j in 1:(2N + 1)],
        [ε * A2 * pulse2((j - 1) * h / 2) for j in 1:(2N + 1)])
end
