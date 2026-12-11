# The only file of the forecast types that knows about DataFrames: conversion
# to and from the hubverse long format (`model_id`, task-id columns,
# `output_type`, `output_type_id`, `value`).

const _LONG_FORMAT_COLS = (:output_type, :output_type_id, :value)

# `output_type_id` of the point-forecast types, which have none.
_long_rows(f::MeanForecast) = (:mean, [missing], [f.value])
_long_rows(f::MedianForecast) = (:median, [missing], [f.value])
_long_rows(f::QuantileForecast) = (:quantile, f.levels, f.values)
_long_rows(f::CDFForecast) = (:cdf, f.thresholds, f.probs)
_long_rows(f::PMFForecast) = (:pmf, f.support, f.probs)

function _long_rows(f::SampleForecast)
    n_dims(f) == 1 || throw(ArgumentError(
        "a multivariate forecast ($(n_dims(f)) dimensions) cannot be written to long format"))
    return (:sample, collect(1:size(f.samples, 1)), vec(f.samples))
end

# Drops the `Missing` or `Any` element type a mixed-type column carries.
_narrow(x) = identity.(Vector{Any}(x))

function _forecast(output_type::Symbol, ids, values)
    if output_type in (:mean, :median)
        length(values) == 1 || throw(ArgumentError(
            "a $output_type forecast must have exactly one row per model and target"))
        return output_type === :mean ? MeanForecast(values[1]) : MedianForecast(values[1])
    end
    allunique(ids) || throw(ArgumentError(
        "output_type_id values must be unique within a $output_type forecast"))
    ord = sortperm(ids)
    output_type === :sample && return SampleForecast(values[ord])
    output_type === :quantile && return QuantileForecast(ids[ord], values[ord])
    output_type === :cdf && return CDFForecast(ids[ord], values[ord])
    output_type === :pmf && return PMFForecast(ids[ord], values[ord])
    throw(ArgumentError("unknown output_type :$output_type; allowed: $(KNOWN_OUTPUT_TYPES)"))
end

"""
    ForecastSet(df::AbstractDataFrame; task_id_cols = nothing, model_id_col = :model_id)

Build a set from a hubverse-style long-format table with the columns
`model_id_col`, `output_type`, `output_type_id`, `value` and the task-id
columns. `task_id_cols` defaults to every other column. Rows sharing a model,
target and output type form one forecast, ordered by `output_type_id`; sample
draws are renumbered from one on writing. Missing or non-finite values, and
repeated `output_type_id` values within a forecast, raise an `ArgumentError`.
"""
function ForecastSet(
        df::AbstractDataFrame;
        task_id_cols::Union{Nothing, AbstractVector{Symbol}} = nothing,
        model_id_col::Symbol = :model_id
)
    required = (model_id_col, _LONG_FORMAT_COLS...)
    absent = [c for c in required if !hasproperty(df, c)]
    isempty(absent) ||
        throw(ArgumentError("the table is missing required columns: $absent"))
    task_cols = task_id_cols === nothing ?
                setdiff(Symbol.(propertynames(df)), required) : collect(task_id_cols)
    isempty(task_cols) && throw(ArgumentError("at least one task-id column is needed"))
    all(c -> hasproperty(df, c), task_cols) ||
        throw(ArgumentError("task-id columns $task_cols are not all in the table"))
    any(ismissing, df.value) &&
        throw(ArgumentError("the value column contains missing entries"))

    groups = Dict{Any, Vector{Int}}()
    order = Any[]
    for i in 1:nrow(df)
        key = (string(df[i, model_id_col]),
            NamedTuple{Tuple(task_cols)}(Tuple(df[i, c] for c in task_cols)),
            Symbol(df[i, :output_type]))
        haskey(groups, key) || push!(order, key)
        push!(get!(groups, key, Int[]), i)
    end

    fs = ForecastSet()
    for key in order
        model, ids, output_type = key
        rows = groups[key]
        register!(fs, model, ForecastTarget(ids),
            _forecast(output_type, _narrow(df.output_type_id[rows]), _narrow(df.value[rows])))
    end
    return fs
end

"""
    DataFrame(fs::ForecastSet)

The long-format table of `fs`, with columns `model_id`, the task-id columns,
`output_type` (a `Symbol`), `output_type_id` and `value`. Writing a
multivariate [`SampleForecast`](@ref) raises an `ArgumentError`.
"""
function DataFrames.DataFrame(fs::ForecastSet)
    task_cols = isempty(fs) ? Symbol[] : collect(keys(fs.entries[1].target.ids))
    cols = Dict(c => Any[] for c in [:model_id, task_cols..., _LONG_FORMAT_COLS...])
    for mf in fs.entries
        output_type, ids, values = _long_rows(mf.forecast)
        n = length(values)
        append!(cols[:model_id], fill(mf.model, n))
        for c in task_cols
            append!(cols[c], fill(mf.target.ids[c], n))
        end
        append!(cols[:output_type], fill(output_type, n))
        append!(cols[:output_type_id], ids)
        append!(cols[:value], values)
    end
    names = [:model_id, task_cols..., _LONG_FORMAT_COLS...]
    return DataFrame([c => identity.(cols[c]) for c in names])
end
