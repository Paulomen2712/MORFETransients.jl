# check_tutorials.jl: runs the code of every tutorial page in order and compares the numbers it prints with those the page states.
#
#     julia --project=examples docs/check_tutorials.jl                    every page, each in a Julia process of its own
#     julia --project=examples docs/check_tutorials.jl two_masses car     the pages named (file names without .md)
#     julia --project=examples docs/check_tutorials.jl --inprocess car    each page in this process (one Julia process in all)
#     julia --project=examples docs/check_tutorials.jl --list             the pages and the file each one runs as
#
# Run it from the repository's top folder; the stored data comes as in the walkthroughs.
#
# On a page, every ```julia block runs, in order, as the page's walkthrough would run (its @__DIR__ and @__FILE__), with no ARGS:
# in Main of a Julia process of its own that runs nothing else, or with --inprocess in a module of its own in this process. A ```jl block is shown and not run. Every ```text block lists lines the run must print: each line
# must equal a printed line of its own, where … stands for any text (a time, a path). The table SETTINGS below gives, for each page, the file it
# runs as, the environment, and a relative tolerance for pages whose numbers differ between machines in their last digits.
#
# When a page runs as a walkthrough, the checker also says whether its code is the walkthrough's code, line for line (comments
# and blank lines aside): a page that drifts from its example is reported.
#
# The result: one line per page (PASS, or FAIL with the lines that were missing), and the exit code 1 if any page failed.

const DOCS = @__DIR__
const TOP = normpath(joinpath(DOCS, ".."))
const PAGES = joinpath(DOCS, "src", "tutorials")
# page => (the file it runs as, the environment, the relative tolerance of its numbers or nothing for digit for digit)
const SETTINGS = Dict(
    "getting_started" => ("docs/src/tutorials/getting_started.md", "examples", nothing),
    "model_with_loads" => ("docs/src/tutorials/model_with_loads.md", "examples", nothing),
    "clamped_beam" => ("examples/clamped_beam/walkthrough.jl", "examples", nothing),
    "two_masses" => ("examples/two_masses/walkthrough.jl", "examples", nothing),
    "car" => ("examples/car/walkthrough.jl", "examples", nothing),
    "arch" => ("examples/arch/walkthrough.jl", "examples", nothing),
    "tower" => ("examples/tower/walkthrough.jl", "examples", nothing),
    "blade" => ("examples/blade/walkthrough.jl", "examples", nothing),
    "swimmer" => ("examples/swimmer/walkthrough.jl", "examples", nothing),
    "hammer_beam" => ("examples/hammer_beam/walkthrough.jl", "examples", 1.0e-3),   # Mac and Windows differ in the 4th digit
    "tower_identification" => ("examples/tower/walkthrough_identification.jl", "examples", nothing),
    "chain_moments" => ("examples/chains/walkthrough.jl", "examples", 1.0e-3),   # sampled paths: the last digits may differ between machines
    "plain_words" => ("lib/MORFETransientsWords/examples/time_letters.jl", "test", nothing))
const ORDER = ["getting_started", "model_with_loads", "clamped_beam", "two_masses", "car", "arch", "tower", "blade", "swimmer", "hammer_beam",
    "tower_identification", "chain_moments", "plain_words"]

# the blocks of a page: (kind, lines) with kind :code (```julia), :skip (```jl) or :output (```text)
function blocks(text)
    out = Tuple{Symbol, Vector{String}}[]
    lines = split(text, '\n')
    i = 1
    while i <= length(lines)
        fence = match(r"^```(\w*)\s*$", lines[i])
        if fence !== nothing && !isempty(fence[1])
            j = i + 1
            body = String[]
            while j <= length(lines) && !startswith(lines[j], "```")
                push!(body, String(lines[j]))
                j += 1
            end
            kind = get(Dict("julia" => :code, "jl" => :skip, "text" => :output), fence[1], :none)
            kind == :none || push!(out, (kind, body))
            i = j + 1
            continue
        end
        i += 1
    end
    return out
end

code_lines(lines) = [rstrip(l) for l in lines if !isempty(strip(l)) && !startswith(lstrip(l), "#")]

const NUMBER = r"[-+−]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
parse_number(s) = parse(Float64, replace(s, "−" => "-"))

function line_matches(expected, printed, tolerance)
    expected = strip(expected)
    printed = strip(printed)
    pattern(s) = join([replace(p, r"[\\^$.|?*+()\[\]{}]" => s -> "\\" * s) for p in split(s, "…")], ".*")
    if tolerance === nothing
        return occursin(Regex("^" * pattern(expected) * "\$"), printed)
    end
    # numbers as wildcards, then each number within the tolerance
    skeleton = replace(expected, NUMBER => "\u0001")
    rx = Regex("^" * replace(pattern(skeleton), "\u0001" => "(" * NUMBER.pattern * ")") * "\$")
    m = match(rx, printed)
    m === nothing && return false
    want = [parse_number(x.match) for x in eachmatch(NUMBER, expected)]
    got = [parse_number(c) for c in m.captures]
    length(want) == length(got) || return false
    return all(isapprox(g, w; rtol = tolerance, atol = 0) for (g, w) in zip(got, want))
end

function page_info(name)
    file = joinpath(PAGES, name * ".md")
    runs_as, project, tolerance = get(SETTINGS, name, (joinpath("docs", "src", "tutorials", name * ".md"), "examples", nothing))
    return (; file, text = read(file, String), runs_as, project, tolerance, args = String[])
end

page_code(p) = join([join(b, '\n') for (k, b) in blocks(p.text) if k == :code], "\n\n")

# --inprocess: run the page's code here, in a fresh module that stands in the walkthrough's place. Some example files look for a
# module in Main (the blade's logging file looks for `Main.FigureMetrics`, which its own scripts define as an empty module when
# they run as Main): it is defined as they define it.
function run_page(name)
    p = page_info(name)
    empty!(ARGS)
    append!(ARGS, p.args)
    isdefined(Main, :FigureMetrics) || Core.eval(Main, :(module FigureMetrics end))
    m = Core.eval(Main, Expr(:module, true, Symbol("Tutorial_", name), Expr(:block)))
    include_string(m, page_code(p), joinpath(TOP, p.runs_as))
    return nothing
end

# the default: the page's code alone in a Julia process of its own, in Main, from the top folder, as its walkthrough runs
function run_child(p)
    code = tempname() * ".jl"
    write(code, page_code(p))
    script = "code, runs_as = ARGS; empty!(ARGS); include_string(Main, read(code, String), runs_as)"
    cmd = `$(Base.julia_cmd()) --project=$(joinpath(TOP, p.project)) -e $script $code $(joinpath(TOP, p.runs_as))`
    out = read(pipeline(Cmd(cmd; ignorestatus = true, dir = TOP); stderr = stdout), String)
    rm(code; force = true)
    return out
end

# the page's run in this process, its printout captured (each page in a module of its own)
function run_here(name)
    file = tempname()
    saved = copy(ARGS)
    open(file, "w") do io
        redirect_stdout(io) do
            redirect_stderr(io) do
                pushdisplay(TextDisplay(stdout))                        # what the page displays goes to the capture too
                try
                    cd(() -> run_page(name), TOP)
                catch e
                    println(sprint(showerror, e))
                finally
                    popdisplay()
                end
            end
        end
    end
    empty!(ARGS)
    append!(ARGS, saved)
    return read(file, String)
end

function check_page(name)
    p = page_info(name)
    bs = blocks(p.text)
    expected = reduce(vcat, [b for (k, b) in bs if k == :output]; init = String[])
    expected = [l for l in expected if !isempty(strip(l))]
    same_code = nothing
    walkthrough = joinpath(TOP, p.runs_as)
    if endswith(p.runs_as, ".jl") && isfile(walkthrough)
        mine = code_lines(reduce(vcat, [b for (k, b) in bs if k == :code]; init = String[]))
        theirs = code_lines(readlines(walkthrough))
        same_code = mine == theirs ? "" :
                    (k = findfirst(i -> i > length(mine) || i > length(theirs) || mine[i] != theirs[i],
                        1:max(length(mine), length(theirs)));
                     "first differing code line $k: page «$(get(mine, k, "(none)"))», walkthrough «$(get(theirs, k, "(none)"))»")
    end
    seconds = @elapsed output = INPROCESS ? run_here(name) : try
        run_child(p)
    catch e
        sprint(showerror, e)
    end
    printed = split(output, '\n')
    # a printed line serves once, so a number the page states twice must be printed twice (not in order: the plotting program's lines
    # reach the capture before Julia's)
    missing_lines = String[]
    unused = trues(length(printed))
    for e in expected
        at = findfirst(k -> unused[k] && line_matches(e, printed[k], p.tolerance), eachindex(printed))
        at === nothing ? push!(missing_lines, e) : (unused[at] = false)
    end
    log = joinpath(DOCS, "check_tutorials_logs")
    mkpath(log)
    write(joinpath(log, name * ".log"), output)
    pass = isempty(missing_lines) && !isempty(expected)
    println(rpad(name, 24), pass ? "PASS" : "FAIL", "  ", length(expected) - length(missing_lines), " of ",
        length(expected), " printed lines as the page states, ", round(seconds; digits = 0), " s",
        same_code === nothing ? "" : (isempty(same_code) ? "; code = the walkthrough's" : "; " * same_code))
    for l in missing_lines
        println("    missing: ", l)
    end
    return pass
end

if !isempty(ARGS) && ARGS[1] == "--list"
    for name in ORDER
        isfile(joinpath(PAGES, name * ".md")) || continue
        p = page_info(name)
        println(rpad(name, 24), p.runs_as, "  (project ", p.project, ")")
    end
else
    const INPROCESS = "--inprocess" in ARGS
    chosen = filter(!=("--inprocess"), ARGS)
    names = isempty(chosen) ? [n for n in ORDER if isfile(joinpath(PAGES, n * ".md"))] : chosen
    results = [check_page(n) for n in names]
    println(count(results), " of ", length(results), " pages PASS")
    all(results) || exit(1)
end
