# link_tutorials.jl
# Run it after documentation.html exists or has changed, from any folder:
#
#     julia website/link_tutorials.jl
#
# Turns every `<code>Name</code>` in the tutorials and on the method page into a link to that name's entry in
# documentation.html. The names come from the generated page itself, so every link written here points at an anchor that
# exists, and the script needs no packages. From MORFE.jl's website/link_tutorials.jl, for this site's one documentation page.
#
# It can be run again at any time: it first takes out the links of the run before. `<code class="nolink">` stays plain, for a
# name that the documentation does not cover or that is used in another sense. Code blocks and existing links are not touched.

const HERE = @__DIR__
const DOC_PAGE = joinpath(HERE, "documentation.html")
const TUT_DIR = joinpath(HERE, "tutorials")

# The pages to rewrite, each with the address of the documentation page as seen from it. `_template.html` is left out, and so
# is every other page whose name starts with an underscore.
pages() = vcat([(joinpath(HERE, "features.html"), "documentation.html")],
    [(joinpath(TUT_DIR, f), "../documentation.html")
     for f in sort(readdir(TUT_DIR)) if endswith(f, ".html") && !startswith(f, "_")])

# A name that means something else on one page: file => (name => anchor of documentation.html, or "" for no link).
const OVERRIDES = Dict{String, Dict{String, String}}()

# Modules whose entry gives way when a module of the main package documents the same name.
const SECONDARY = Set(["ExampleModels", "MORFETransientsWords", "Words", "StratonovichPolynomials",
    "WordParametrisationMethod", "WordIntegration", "WordValidation", "ExperimentControls", "Evaluation"])

# ── Names of the documentation page ───────────────────────────────────────────────────
const ENTRY_RE = r"<div class=\"doc doc-[a-z]+\" id=\"([A-Za-z][A-Za-z0-9]*)-([^\"]+)\""
const MODULE_RE = r"id=\"([A-Za-z][A-Za-z0-9]*)\" class=\"doc-module-h\""

"""
    anchors(doc_html) -> (map, clashes)

`name => anchor` for every documented name and every module heading. A name documented in several modules takes the entry of the
main package if there is exactly one. Otherwise it is returned in `clashes` and gets no link: decide it in `OVERRIDES`. An entry
can always be named with its module, as in `Identification.simulate`.
"""
function anchors(doc_html::AbstractString)
    owners = Dict{String, Vector{String}}()
    map = Dict{String, String}()
    for m in eachmatch(ENTRY_RE, doc_html)
        modlabel, name = String(m.captures[1]), String(m.captures[2])
        push!(get!(owners, name, String[]), modlabel)
        map["$(modlabel).$(name)"] = "$(modlabel)-$(name)"
    end
    clashes = String[]
    for (name, mods) in owners
        mods = unique(mods)
        main = filter(m -> !(m in SECONDARY), mods)
        chosen = length(main) == 1 ? main : mods
        length(chosen) == 1 ? (map[name] = "$(only(chosen))-$(name)") : push!(clashes, name)
    end
    for m in eachmatch(MODULE_RE, doc_html)
        map[m.captures[1]] = String(m.captures[1])
    end
    return map, sort(clashes)
end

# ── Rewriting ─────────────────────────────────────────────────────────────────────────
const WRAPPED_RE = r"<a class=\"doc-link\" href=\"[^\"]*\"><code>([^<]*)</code></a>"      # what an earlier run wrote
const PROTECTED_RE = r"<a\b[^>]*>.*?</a>|<pre\b[^>]*>.*?</pre>|<!--.*?-->|<script\b[^>]*>.*?</script>"s
const CODE_RE = r"<code>([^<]*)</code>"                                                  # no attribute: nolink stays out
const NAME_RE = r"^([\p{L}_][\p{L}\p{N}_!]*(?:\.[\p{L}_][\p{L}\p{N}_!]*)*)(?:\(.*\))?$"s  # a name, or a call of it

# The anchor of the text of a `<code>`: the name, the name of a call such as `Load([1.0, 0.0])`, or the last two parts of
# `MORFETransients.Identification.simulate`. `nothing` if the page does not document it.
function anchor_of(text::AbstractString, map, overrides)
    haskey(overrides, text) && return isempty(overrides[text]) ? nothing : overrides[text]
    m = match(NAME_RE, text)
    m === nothing && return nothing
    name = String(m.captures[1])
    haskey(map, name) && return map[name]
    parts = split(name, '.')
    length(parts) == 1 && return nothing
    qualified = join(parts[(end - 1):end], '.')
    return get(map, qualified, get(map, startswith(name, "MORFETransients.") ? String(last(parts)) : "", nothing))
end

"""
    rewrite(html, href, map, overrides) -> (html, links, unresolved)

Takes out the links of an earlier run, sets aside links, code blocks, comments and scripts, and wraps each remaining
`<code>` that the documentation page covers.
"""
function rewrite(html::AbstractString, href, map, overrides)
    html = replace(html, WRAPPED_RE => s"<code>\1</code>")
    links, unresolved = 0, String[]
    function link(whole)
        text = String(match(CODE_RE, whole).captures[1])
        anchor = anchor_of(text, map, overrides)
        if anchor === nothing
            occursin(NAME_RE, text) && push!(unresolved, text)
            return String(whole)
        end
        links += 1
        return "<a class=\"doc-link\" href=\"$(href)#$(anchor)\"><code>$(text)</code></a>"
    end
    out = IOBuffer()
    from = 1
    for m in eachmatch(PROTECTED_RE, html)
        print(out, replace(html[from:prevind(html, m.offset)], CODE_RE => link), m.match)
        from = m.offset + ncodeunits(m.match)
    end
    print(out, replace(html[from:end], CODE_RE => link))
    return String(take!(out)), links, unresolved
end

# ── Main ──────────────────────────────────────────────────────────────────────────────
function main()
    isfile(DOC_PAGE) ||
        error("$(DOC_PAGE) not found: run generate_morfetransients_documentation.jl first")
    map, clashes = anchors(read(DOC_PAGE, String))
    isempty(map) && error("no entries found in $(DOC_PAGE): has the generator's HTML changed?")
    println(length(map), " names in documentation.html")
    isempty(clashes) || println("documented in several modules, no link: ", join(clashes, ", "))

    total, unresolved = 0, String[]
    for (path, href) in pages()
        html = read(path, String)
        new, n, missed = rewrite(html, href, map, get(OVERRIDES, basename(path), Dict{String, String}()))
        new == html || write(path, new)
        total += n
        append!(unresolved, missed)
        println(rpad(basename(path), 28), lpad(n, 3), " links")
    end
    println(total, " links")
    isempty(unresolved) ||
        println("not on the documentation page, left plain: ", join(sort(unique(unresolved)), ", "))
    return nothing
end

main()
