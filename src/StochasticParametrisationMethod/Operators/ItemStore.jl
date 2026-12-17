# =============================================================================
# The builder's item vectors on disk: memory-mapped chunks of an unlinked temporary file (`parametrise(…; store = :disk)`)
# =============================================================================
#
# An item vector is written once (when its element is built) and read by the higher elements; a mapped file page is
# file-backed, so the operating system can write it out and drop it under memory pressure instead of compressing or
# swapping it, and it does not count as the process's own (anonymous) memory. POSIX mmap through ccall (no stdlib
# dependency); the file is unlinked at once, so it disappears with the mapping (or the process).

const _PROT_RW = Cint(3)                                   # PROT_READ | PROT_WRITE
const _MAP_SHARED = Cint(1)

mutable struct _ItemStore
    n::Int
    chunk::Int
    dir::String
    ptrs::Vector{Ptr{ComplexF64}}
    bytes::Vector{Int}
    used::Int
end

function _ItemStore(n::Int, dir::AbstractString; chunk::Int = 256)
    S = _ItemStore(n, chunk, String(dir), Ptr{ComplexF64}[], Int[], 0)
    finalizer(_release_store!, S)
    return S
end

function _new_chunk!(S::_ItemStore)
    nb = 16 * S.n * S.chunk
    path, io = mktemp(S.dir)
    try
        f = fd(io)
        fdn = f isa Integer ? Cint(f) : reinterpret(Cint, f)
        ccall(:ftruncate, Cint, (Cint, Int64), fdn, nb) == 0 ||
            error("ftruncate failed for the chart store in $(S.dir)")
        p = ccall(:mmap, Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t, Cint, Cint, Cint, Int64),
            C_NULL, nb, _PROT_RW, _MAP_SHARED, fdn, 0)
        (p == C_NULL || p == Ptr{Cvoid}(typemax(UInt))) &&
            error("mmap failed for the chart store in $(S.dir)")
        push!(S.ptrs, Ptr{ComplexF64}(p))
        push!(S.bytes, nb)
    finally
        close(io)
        rm(path; force = true)
    end
    return S
end

# a copy of x in the store, as a Vector that aliases the mapped memory (valid while the store lives)
function _store!(S::_ItemStore, x::AbstractVector)
    length(x) == S.n || return Vector{ComplexF64}(x)       # placeholders stay in memory
    j = S.used % S.chunk
    j == 0 && _new_chunk!(S)
    S.used += 1
    col = unsafe_wrap(Array, S.ptrs[end] + 16 * S.n * j, S.n; own = false)
    copyto!(col, x)
    return col
end

function _release_store!(S::_ItemStore)
    for (p, nb) in zip(S.ptrs, S.bytes)
        ccall(:munmap, Cint, (Ptr{Cvoid}, Csize_t), p, nb)
    end
    empty!(S.ptrs)
    empty!(S.bytes)
    return nothing
end
