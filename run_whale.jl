#!/usr/bin/env julia
#
# run_whale.jl — a small config-driven convenience wrapper around Whale.jl.
#
# This does NOT modify any of Whale's internals. It only wires together the
# public API (insertnode!, ConstantDLWGD, DLWGD, WhaleModel, read_ale) plus a
# Turing model, following the patterns in docs/src/wgd-turing.md.
#
# Usage:
#   julia --project=. run_whale.jl config.toml     # run inference from a config
#   julia --project=. run_whale.jl --init          # interactively build a config
#   julia --project=. run_whale.jl --init out.toml # ... and write it to out.toml
#
# Config (TOML) fields:
#   species_tree = "example/example-1/tree.nw"   # path to a Newick species tree
#   ale_dir      = "example/example-1/ale"        # dir of .ale files (or a single .ale)
#   wgd_nodes    = [["PPAT", "PPAT"], ["ATHA", "ATRI"]]  # each WGD = LCA of two leaves
#   model        = "constant" # "constant" (constant rates) or "branch" (branch-specific)
#   lambda       = 0.1        # initial duplication rate (reference model)
#   mu           = 0.2        # initial loss rate (reference model)
#   q            = [0.2, 0.1] # initial retention rates, one per WGD node
#   n_samples    = 200        # number of NUTS posterior samples
#   output_dir   = "whale_out"
#
# The `model` field selects the rates model:
#   "constant" -> ConstantDLWGD: a single duplication and loss rate for the
#                 whole tree (Exponential priors on λ, μ).
#   "branch"   -> DLWGD: branch-specific log-scale rates under an uncorrelated
#                 relaxed clock (MvNormal priors with a shared mean/variance).
# Both models put an independent Beta(1,1) prior on each WGD retention rate q.
# `model` is optional and defaults to "constant".
#
# Note: Whale's old `RatesModel` wrapper is obsolete and no longer defined in
# the package (see src/rmodels.jl); the params object (ConstantDLWGD or DLWGD)
# is passed straight into WhaleModel, exactly as in the current documentation.

using Whale, NewickTree, Distributions, Turing, DataFrames
using Random, Printf, Statistics
import TOML

# Discretization defaults for the branch-length slicing (see WhaleModel docs).
const ΔT   = 0.1
const MINN  = 10
const MAXN  = 20
const SEED  = 7137

# ----------------------------------------------------------------------------
# Config handling
# ----------------------------------------------------------------------------

const REQUIRED_FIELDS = [
    "species_tree", "ale_dir", "wgd_nodes",
    "lambda", "mu", "q", "n_samples", "output_dir",
]

"Read + validate a TOML config file, returning a Dict."
function load_config(path::AbstractString)
    isfile(path) || error("Config file not found: $path")
    cfg = TOML.parsefile(path)
    missing_fields = filter(f -> !haskey(cfg, f), REQUIRED_FIELDS)
    isempty(missing_fields) ||
        error("Config is missing required field(s): $(join(missing_fields, ", "))")

    # Normalise wgd_nodes into a Vector of (leaf, leaf) String pairs.
    wgd = Vector{Tuple{String,String}}()
    for (i, pair) in enumerate(cfg["wgd_nodes"])
        length(pair) == 2 ||
            error("wgd_nodes[$i] must be a pair of leaf names, got: $pair")
        push!(wgd, (string(pair[1]), string(pair[2])))
    end
    cfg["wgd_nodes"] = wgd

    # Use a concrete Vector{Float64} (an empty TOML `q = []` parses to Any[],
    # which would otherwise make the params type ConstantDLWGD{Any,...}).
    q = Vector{Float64}(cfg["q"])
    length(q) == length(wgd) || error(
        "Length mismatch: q has $(length(q)) value(s) but there " *
        "are $(length(wgd)) wgd_nodes")
    cfg["q"] = q

    # `model` is optional and defaults to constant rates.
    cfg["model"] = lowercase(string(get(cfg, "model", "constant")))
    cfg["model"] in ("constant", "branch") ||
        error("model must be \"constant\" or \"branch\", got: $(cfg["model"])")
    return cfg
end

# ----------------------------------------------------------------------------
# Model construction (public Whale API only)
# ----------------------------------------------------------------------------

"Read a Newick species tree from a file path."
read_species_tree(path) = readnw(String(strip(read(path, String))))

"""
Build a `WhaleModel` from a config Dict. Inserts one WGD node per entry in
`wgd_nodes` (at the LCA of the two named leaves) and parameterises it with
either a constant-rates (`ConstantDLWGD`) or branch-specific (`DLWGD`) model,
seeded from the supplied initial λ, μ and q.

Returns `(model, ccd, n)` where `n` is the number of non-WGD nodes in the tree
(needed to size the branch-specific rate vectors).
"""
function build_model(cfg)
    tree = read_species_tree(cfg["species_tree"])
    # Node count before WGD insertion == number of non-WGD nodes; the DLWGD
    # rate vectors are indexed by these node ids (root excluded when sampling).
    n = length(postwalk(tree))
    for (i, (a, b)) in enumerate(cfg["wgd_nodes"])
        node = getlca(tree, a, b)
        insertnode!(node, name="wgd_$i")
    end

    λ0 = Float64(cfg["lambda"])
    μ0 = Float64(cfg["mu"])
    θ = if cfg["model"] == "branch"
        # DLWGD rates are on a log scale; seed every branch with the config value.
        DLWGD(λ=fill(log(λ0), n), μ=fill(log(μ0), n), q=cfg["q"], η=0.66)
    else
        ConstantDLWGD(λ=λ0, μ=μ0, q=cfg["q"], η=0.66)
    end
    model = WhaleModel(θ, tree, ΔT, minn=MINN, maxn=MAXN)
    ccd = read_ale(cfg["ale_dir"], model)
    return model, ccd, n
end

# ----------------------------------------------------------------------------
# Turing model + inference
# ----------------------------------------------------------------------------

# Constant duplication/loss rates with `nwgd` WGD retention rates. Mirrors the
# `constantrates` model in docs/src/wgd-turing.md, generalised to any number of
# WGDs (q is a vector with an independent Beta(1,1) prior per WGD).
@model function constantrates(model, ccd, nwgd)
    λ ~ Exponential()
    μ ~ Exponential()
    η ~ Beta(3, 1)
    q ~ filldist(Beta(), nwgd)
    ccd ~ model((λ=λ, μ=μ, η=η, q=q))
end

# Special-case: no WGD nodes at all. The empty `q` must carry the same element
# type as λ (Whale's `updated` derives the numeric type from `eltype(q)`, so a
# plain Float64[] would break ForwardDiff's Dual numbers during sampling).
@model function constantrates_nowgd(model, ccd)
    λ ~ Exponential()
    μ ~ Exponential()
    η ~ Beta(3, 1)
    ccd ~ model((λ=λ, μ=μ, η=η, q=eltype(λ)[]))
end

# Branch-specific duplication/loss rates under an uncorrelated relaxed clock.
# Mirrors the `branchrates` model in docs/src/wgd-turing.md, generalised to any
# number of WGDs. `n` is the number of non-WGD nodes; there are `n-1` branch
# rates (the root has no branch), sampled on a log scale from a shared mean.
@model function branchrates(model, ccd, n, nwgd)
    η  ~ Beta(3, 1)
    λ̄  ~ Normal(log(0.15), 2)
    μ̄  ~ Normal(log(0.15), 2)
    τ  ~ Exponential(0.1)
    λ  ~ MvNormal(fill(λ̄, n - 1), τ)
    μ  ~ MvNormal(fill(μ̄, n - 1), τ)
    q  ~ filldist(Beta(), nwgd)
    ccd ~ model((λ=λ, μ=μ, η=η, q=q))
end

# Special-case: branch-specific rates with no WGD nodes.
@model function branchrates_nowgd(model, ccd, n)
    η  ~ Beta(3, 1)
    λ̄  ~ Normal(log(0.15), 2)
    μ̄  ~ Normal(log(0.15), 2)
    τ  ~ Exponential(0.1)
    λ  ~ MvNormal(fill(λ̄, n - 1), τ)
    μ  ~ MvNormal(fill(μ̄, n - 1), τ)
    # Empty q must share λ's element type (see constantrates_nowgd note).
    ccd ~ model((λ=λ, μ=μ, η=η, q=eltype(λ)[]))
end

function run_inference(model, ccd, nwgd, n, modeltype, n_samples)
    Random.seed!(SEED)
    tmodel = if modeltype == "branch"
        nwgd == 0 ? branchrates_nowgd(model, ccd, n) :
                    branchrates(model, ccd, n, nwgd)
    else
        nwgd == 0 ? constantrates_nowgd(model, ccd) :
                    constantrates(model, ccd, nwgd)
    end
    return sample(tmodel, NUTS(), n_samples)
end

# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------

function write_summaries(chain, cfg)
    outdir = cfg["output_dir"]
    mkpath(outdir)

    # Full posterior draws.
    posterior = DataFrame(chain)
    write_csv(joinpath(outdir, "posterior.csv"), posterior)

    # Per-parameter summary statistics (mean, std, ess, rhat, ...).
    stats = DataFrame(summarystats(chain))
    write_csv(joinpath(outdir, "summary.csv"), stats)

    # Posterior quantiles.
    quants = DataFrame(quantile(chain))
    write_csv(joinpath(outdir, "quantiles.csv"), quants)

    # Human-readable dump of the whole chain object.
    open(joinpath(outdir, "summary.txt"), "w") do io
        label = cfg["model"] == "branch" ? "branch-specific" : "constant"
        println(io, "Whale $label-rates DLWGD inference")
        println(io, "model        : ", cfg["model"])
        println(io, "species_tree : ", cfg["species_tree"])
        println(io, "ale_dir      : ", cfg["ale_dir"])
        println(io, "wgd_nodes    : ", cfg["wgd_nodes"])
        println(io, "n_samples    : ", cfg["n_samples"])
        println(io)
        show(io, MIME("text/plain"), chain)
        println(io)
    end

    return outdir
end

# Minimal dependency-free CSV writer (avoids pulling in CSV.jl).
function write_csv(path, df::DataFrame)
    open(path, "w") do io
        println(io, join(names(df), ","))
        for row in eachrow(df)
            println(io, join((csvcell(x) for x in row), ","))
        end
    end
end

function csvcell(x)
    s = string(x)
    return (occursin(',', s) || occursin('"', s) || occursin('\n', s)) ?
        '"' * replace(s, '"' => "\"\"") * '"' : s
end

# ----------------------------------------------------------------------------
# --init: interactively build a config file
# ----------------------------------------------------------------------------

function prompt(msg, default=nothing)
    suffix = default === nothing ? "" : " [$default]"
    print(msg, suffix, ": ")
    line = strip(readline())
    if isempty(line)
        default === nothing && return prompt(msg, default)  # required, ask again
        return string(default)
    end
    return line
end

function run_init(outpath)
    println("Interactive Whale config builder. Press Enter to accept [defaults].\n")
    species_tree = prompt("species_tree (path to Newick file)")
    ale_dir      = prompt("ale_dir (dir of .ale files or a single .ale)")

    model = lowercase(prompt("model (\"constant\" or \"branch\")", "constant"))
    while !(model in ("constant", "branch"))
        println("    ! please enter \"constant\" or \"branch\"")
        model = lowercase(prompt("model (\"constant\" or \"branch\")", "constant"))
    end

    println("\nWGD nodes: enter one per line as two leaf names, e.g. `PPAT PPAT`.")
    println("Each WGD is placed at the LCA of the two leaves. Blank line to finish.")
    wgd_nodes = Vector{Vector{String}}()
    while true
        print("  wgd_node #$(length(wgd_nodes) + 1) (blank to stop): ")
        line = strip(readline())
        isempty(line) && break
        parts = split(line)
        if length(parts) != 2
            println("    ! please give exactly two leaf names")
            continue
        end
        push!(wgd_nodes, String.(parts))
    end
    nwgd = length(wgd_nodes)

    lambda = parse(Float64, prompt("lambda (initial duplication rate)", 0.1))
    mu     = parse(Float64, prompt("mu (initial loss rate)", 0.2))

    q = Float64[]
    for i in 1:nwgd
        push!(q, parse(Float64, prompt("q[$i] (retention rate for wgd_$i)", 0.2)))
    end

    n_samples  = parse(Int, prompt("n_samples", 200))
    output_dir = prompt("output_dir", "whale_out")

    cfg = Dict(
        "species_tree" => species_tree,
        "ale_dir"      => ale_dir,
        "model"        => model,
        "wgd_nodes"    => wgd_nodes,
        "lambda"       => lambda,
        "mu"           => mu,
        "q"            => q,
        "n_samples"    => n_samples,
        "output_dir"   => output_dir,
    )

    open(outpath, "w") do io
        TOML.print(io, cfg)
    end
    println("\nWrote config to $outpath")
    println("Run it with:  julia --project=. run_whale.jl $outpath")
    return outpath
end

# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------

function main(args)
    if isempty(args)
        println("""
        Usage:
          julia --project=. run_whale.jl <config.toml>   run inference
          julia --project=. run_whale.jl --init [out.toml]   build a config
        """)
        return 1
    end

    if args[1] == "--init"
        outpath = length(args) >= 2 ? args[2] : "whale_config.toml"
        run_init(outpath)
        return 0
    end

    cfg = load_config(args[1])
    println("Building '$(cfg["model"])' model from $(args[1]) ...")
    model, ccd, n = build_model(cfg)
    nwgd = length(cfg["wgd_nodes"])
    println("  $(length(ccd)) gene family/families loaded, $nwgd WGD node(s).")

    println("Sampling $(cfg["n_samples"]) NUTS iteration(s) ...")
    chain = run_inference(model, ccd, nwgd, n, cfg["model"], Int(cfg["n_samples"]))

    outdir = write_summaries(chain, cfg)
    println("Done. Posterior summaries written to $(abspath(outdir))/")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
