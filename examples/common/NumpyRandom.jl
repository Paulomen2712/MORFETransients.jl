# NumpyRandom.jl: numpy's default random generator, so that Julia draws the same numbers as the thesis's Python scripts.
# numpy.random.default_rng(seed) is PCG64 seeded through SeedSequence:
#   SeedSequence: the seed as 32-bit words is hashed into a pool of four words (hashmix and mix, constants INIT_A, MULT_A,
#   MIX_MULT_L, MIX_MULT_R), and four 64-bit state words are drawn from the pool (INIT_B, MULT_B);
#   PCG64: a 128-bit linear congruential generator (state = state * MULT + inc) whose output is the XSL-RR permutation of the
#   new state; seeded with state from words 1-2, increment from words 3-4 (srandom: state 0, inc = 2 seq + 1, step, add, step);
#   uniform(low, high): low + (high - low) * (next >> 11) * 2^-53.
# Standard library only. Usage: g = numpy_rng(20261209); numpy_uniform!(g, 0.0, 2π, 3819)
module NumpyRandom
export numpy_rng, numpy_uniform, numpy_next_uint64, numpy_random

const INIT_A = 0x43b0d7e5
const MULT_A = 0x931e8875
const INIT_B = 0x8b51f9dd
const MULT_B = 0x58f38ded
const MIX_MULT_L = 0xca01f9dd
const MIX_MULT_R = 0x4973f715
const XSHIFT = 16
const POOL = 4
const PCG_MULT = (UInt128(0x2360ed051fc65da4) << 64) | UInt128(0x4385df649fccf645)

function seed_words(seed::Integer)              # numpy's _coerce_to_uint32_array for a non-negative integer
    seed >= 0 || error("negative seed")
    w = UInt32[]
    s = BigInt(seed)
    while true
        push!(w, UInt32(s & 0xffffffff))
        s >>= 32
        s == 0 && break
    end
    return w
end

function seed_pool(seed::Integer)
    ent = seed_words(seed)
    mixer = zeros(UInt32, POOL)
    hc = Ref(INIT_A)
    hashmix(v) = (v = v ⊻ hc[]; hc[] *= MULT_A; v *= hc[]; v ⊻ (v >> XSHIFT))
    mix(x, y) = (r = MIX_MULT_L * x - MIX_MULT_R * y; r ⊻ (r >> XSHIFT))
    for i in 1:POOL
        mixer[i] = hashmix(i <= length(ent) ? ent[i] : UInt32(0))
    end
    for s in 1:POOL, d in 1:POOL

        s == d && continue
        mixer[d] = mix(mixer[d], hashmix(mixer[s]))
    end
    for s in (POOL + 1):length(ent), d in 1:POOL

        mixer[d] = mix(mixer[d], hashmix(ent[s]))
    end
    return mixer
end

function generate_state(pool, n64)              # SeedSequence.generate_state(n64, uint64)
    hc = INIT_B
    out = zeros(UInt32, 2n64)
    for i in 1:2n64
        v = pool[mod1(i, POOL)] ⊻ hc
        hc *= MULT_B
        v *= hc
        out[i] = v ⊻ (v >> XSHIFT)
    end
    return [UInt64(out[2k - 1]) | (UInt64(out[2k]) << 32) for k in 1:n64]
end

mutable struct PCG64
    state::UInt128
    inc::UInt128
end

function numpy_rng(seed::Integer)
    v = generate_state(seed_pool(seed), 4)
    initstate = (UInt128(v[1]) << 64) | UInt128(v[2])
    initseq = (UInt128(v[3]) << 64) | UInt128(v[4])
    g = PCG64(UInt128(0), (initseq << 1) | UInt128(1))
    g.state = g.state * PCG_MULT + g.inc
    g.state += initstate
    g.state = g.state * PCG_MULT + g.inc
    return g
end

@inline function numpy_next_uint64(g::PCG64)
    g.state = g.state * PCG_MULT + g.inc
    s = g.state
    rot = (s >> 122) % Int
    x = UInt64(s >> 64) ⊻ (s % UInt64)
    return bitrotate(x, -rot)
end
@inline numpy_random(g::PCG64) = (numpy_next_uint64(g) >> 11) * (1.0 / 9007199254740992.0)
function numpy_uniform(g::PCG64, low, high, n)
    (r = high - low; [low + r * numpy_random(g) for _ in 1:n])
end

end
