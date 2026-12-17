# =============================================================================
# FEM-specific stochastic nonlinear assembly: workspaces and element-major replay
# =============================================================================
#
# `Assembly.jl`'s dense path visits one factorisation at a time and evaluates the term
# for each. An `FEMMultilinearMap` cannot: its cost is dominated by reinitialising an
# element, so the loops are inverted -- collect the active factorisations first, then
# walk elements once and replay every factorisation inside each. That inversion is the
# whole content of this file, and it is why the workspace holds a list rather than a
# single scratch vector.
#
# This is the MORFEFerrite integration surface. The assembly tests use a compact fixture,
# while the finite-element examples exercise the physical map through the sibling package.
# Keeping the backend here gives both callers the same element-major replay.

"""
Per-term scratch for the element-major FEM replay.

`cell_force` is one element's force vector, reused across elements.
`active_factorisations` collects the `(monomial, word, multiplier)` triples that
survive the activity mask, so the element loop can replay them without re-testing.
Both are owned by the term cache and refilled in place, never reallocated per element.

Both fields have exactly one concrete type each -- the element force is a `Vector{T}` and
the factorisation list is always `Vector{NTuple{3, Int}}` -- so the workspace carries one
parameter, not two.
"""
struct StochasticFEMWorkspace{T}
    cell_force::Vector{T}
    active_factorisations::Vector{Tuple{Int, Int, Float64}}
end

function _build_stochastic_term_workspace(
        term::FEMMultilinearMap,
        ::Type{T}
) where {T}
    return StochasticFEMWorkspace{T}(
        zeros(T, fem_ndofs_per_cell(term)),
        Tuple{Int, Int, Float64}[]
    )
end

function _accumulate_multilinear_factorisations!(
        force_result,
        term::FEMMultilinearMap,
        W::StochasticParametrisation,
        remaining_monomial_id::Int,
        prefix_word_id::Int,
        orders::NTuple{Q, Int},
        external_arguments::NTuple{E},
        external_multiplier::Int,
        term_cache,
        cache
) where {Q, E}
    arity_cache = term_cache.arity_cache
    multiindex_entries = arity_cache.multiindex_factorisations[remaining_monomial_id]
    word_entries = Words.entries_for(
        arity_cache.shuffle_plan, prefix_word_id)

    workspace = term_cache.workspace
    active_factorisations = workspace.active_factorisations
    empty!(active_factorisations)
    groups = term_cache.symmetry_groups
    for (multiindex_position, multiindex_entry) in enumerate(multiindex_entries)
        _multiindex_is_canonical(groups, multiindex_entry) || continue
        for (word_position, word_entry) in enumerate(word_entries)
            factorisation_is_active(
                cache.activity.active_coefficients,
                orders,
                multiindex_entry,
                word_entry
            ) || continue
            orbit_size = _joint_orbit_multiplicity(
                groups, multiindex_entry, word_entry)
            iszero(orbit_size) && continue
            # as the dense path (Assembly.jl), a count past Int goes on in Float64 instead of
            # stopping the mesh solve; below 2^53 the Float64 is the same number, and the force is floating anyway
            multiplier = Float64(_multiplicity(external_multiplier, word_entry.multiplier, orbit_size))
            push!(
                active_factorisations,
                (multiindex_position, word_position, multiplier)
            )
        end
    end
    isempty(active_factorisations) && return force_result

    qp_buffer = fem_qp_buffer(term)
    n_qp = fem_n_qp(term)
    cell_force = workspace.cell_force

    for element in fem_elements(term)
        fem_reinit!(element, term)
        fill!(cell_force, zero(eltype(cell_force)))

        for (multiindex_position, word_position, multiplier) in active_factorisations
            multiindex_entry = multiindex_entries[multiindex_position]
            word_entry = word_entries[word_position]
            arguments = factor_arguments(
                W, orders, multiindex_entry, word_entry)

            for slot in 1:Q
                scatter_qp!(
                    @view(qp_buffer[slot, 1:n_qp]),
                    arguments[slot],
                    element,
                    term
                )
            end
            for quadrature_point in 1:n_qp
                dOmega = fem_getdetJdV(
                    element, quadrature_point, term)
                internal_qp_arguments = ntuple(Val(Q)) do slot
                    qp_buffer[slot, quadrature_point]
                end
                qp_arguments = (internal_qp_arguments..., external_arguments...)
                accumulate_qp!(
                    cell_force,
                    qp_arguments,
                    multiplier,
                    element,
                    quadrature_point,
                    dOmega,
                    term
                )
            end
        end
        assemble_element!(force_result, cell_force, element, term)
    end
    return force_result
end

# A zero-internal-arity FEM term has no coefficient factorisation to replay. It still
# needs the FEM backend: evaluate its external arguments at every quadrature point and
# assemble element-major once, without routing through the dense-only `term.f!` API.
function _accumulate_pure_external_arguments!(
        force_result,
        term::FEMMultilinearMap,
        arguments,
        multiplier::Int,
        term_cache,
        cache
)
    cell_force = term_cache.workspace.cell_force
    n_qp = fem_n_qp(term)
    for element in fem_elements(term)
        fem_reinit!(element, term)
        fill!(cell_force, zero(eltype(cell_force)))
        for quadrature_point in 1:n_qp
            dOmega = fem_getdetJdV(element, quadrature_point, term)
            accumulate_qp!(
                cell_force, arguments, multiplier, element,
                quadrature_point, dOmega, term)
        end
        assemble_element!(force_result, cell_force, element, term)
    end
    return force_result
end
