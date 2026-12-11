"""
    ForecastSet()

A collection of [`ModelForecast`](@ref)s with at most one forecast per model and
target. Every target in a set must carry the same identifier names. Forecasts
are kept in the order they were registered. The `entries` field holds the
forecasts and `index` maps each model and target to its position there.

# Examples

```julia
fs = ForecastSet()
register!(fs, "model", ForecastTarget(location = "A"), MeanForecast(1.0))
```
"""
struct ForecastSet
    entries::Vector{ModelForecast}
    index::Dict{Tuple{String, ForecastTarget}, Int}
end

ForecastSet() = ForecastSet(ModelForecast[], Dict{Tuple{String, ForecastTarget}, Int}())

Base.length(fs::ForecastSet) = length(fs.entries)
Base.iterate(fs::ForecastSet, state...) = iterate(fs.entries, state...)
Base.eltype(::Type{ForecastSet}) = ModelForecast

"""
    models(fs::ForecastSet) -> Vector{String}

The distinct model names in `fs`, in order of first registration.

# Arguments

- `fs`: a [`ForecastSet`](@ref).

# Examples

```julia
models(fs)
```
"""
models(fs::ForecastSet) = unique(mf.model for mf in fs.entries)

"""
    targets(fs::ForecastSet) -> Vector{ForecastTarget}

The distinct targets in `fs`, in order of first registration.

# Arguments

- `fs`: a [`ForecastSet`](@ref).

# Examples

```julia
targets(fs)
```
"""
targets(fs::ForecastSet) = unique(mf.target for mf in fs.entries)

"""
    register!(fs::ForecastSet, mf::ModelForecast)
    register!(fs::ForecastSet, model, target, forecast)

Add a forecast to `fs` and return `fs`. Registering a second forecast for the
same model and target, or a target whose identifier names differ from those
already in the set, raises an `ArgumentError`.

# Arguments

- `fs`: the [`ForecastSet`](@ref) to add to.
- `mf`: a [`ModelForecast`](@ref); alternatively the `model` name, the
  [`ForecastTarget`](@ref) and the [`Forecast`](@ref).

# Examples

```julia
register!(ForecastSet(), "model", ForecastTarget(t = 1), MeanForecast(1.0))
```
"""
function register!(fs::ForecastSet, mf::ModelForecast)
    key = (mf.model, mf.target)
    haskey(fs.index, key) && throw(ArgumentError(
        "a forecast for model \"$(mf.model)\" and target $(mf.target.ids) is already registered"))
    if !isempty(fs.entries) && keys(fs.entries[1].target.ids) != keys(mf.target.ids)
        throw(ArgumentError(
            "target identifiers $(keys(mf.target.ids)) differ from those of the set, " *
            "$(keys(fs.entries[1].target.ids))"))
    end
    push!(fs.entries, mf)
    fs.index[key] = length(fs.entries)
    return fs
end

function register!(fs::ForecastSet, model, target::ForecastTarget, forecast::Forecast)
    register!(fs, ModelForecast(model, target, forecast))
end

"""
    merge(a::ForecastSet, b::ForecastSet) -> ForecastSet

A new set holding the forecasts of `a` followed by those of `b`. A model and
target present in both raise an `ArgumentError`.
"""
function Base.merge(a::ForecastSet, b::ForecastSet)
    out = ForecastSet()
    foreach(mf -> register!(out, mf), a.entries)
    foreach(mf -> register!(out, mf), b.entries)
    return out
end

function _filtered(fs::ForecastSet, keep)
    out = ForecastSet()
    foreach(mf -> keep(mf) && register!(out, mf), fs.entries)
    return out
end

"""
    filter_tasks(pred, fs::ForecastSet) -> ForecastSet

The forecasts of `fs` whose target identifiers (a `NamedTuple`) satisfy `pred`.

# Arguments

- `pred`: a function of the target identifiers returning a `Bool`.
- `fs`: a [`ForecastSet`](@ref).

# Examples

```julia
filter_tasks(ids -> ids.location == "A", fs)
```
"""
filter_tasks(pred, fs::ForecastSet) = _filtered(fs, mf -> pred(mf.target.ids))

"""
    filter_models(pred, fs::ForecastSet) -> ForecastSet

The forecasts of `fs` whose model name satisfies `pred`.

# Arguments

- `pred`: a function of the model name returning a `Bool`.
- `fs`: a [`ForecastSet`](@ref).

# Examples

```julia
filter_models(==("model"), fs)
```
"""
filter_models(pred, fs::ForecastSet) = _filtered(fs, mf -> pred(mf.model))
