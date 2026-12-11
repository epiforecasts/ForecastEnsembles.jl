"""
    Forecast

Abstract supertype of the array-backed forecast of one model for one target.
Each concrete type stores one output type of the hubverse vocabulary.
"""
abstract type Forecast end

function _check_finite(x, what)
    isempty(x) && throw(ArgumentError("$what must not be empty"))
    all(isfinite, x) || throw(ArgumentError("$what must be finite"))
    return nothing
end

function _check_probabilities(p, what)
    all(q -> 0 <= q <= 1, p) || throw(ArgumentError("$what must lie in [0, 1]"))
    return nothing
end

"""
    SampleForecast(samples)

Draws from a predictive distribution, stored as an `n_samples × n_dims` matrix.
A vector is taken as a single dimension. With `n_dims > 1` the forecast is
multivariate and cannot be written to long format.
"""
struct SampleForecast{T <: Real} <: Forecast
    samples::Matrix{T}
    function SampleForecast(samples::AbstractMatrix{T}) where {T <: Real}
        _check_finite(samples, "samples")
        return new{T}(Matrix(samples))
    end
end

SampleForecast(samples::AbstractVector{<:Real}) = SampleForecast(reshape(samples, :, 1))

"""
    QuantileForecast(levels, values)

Predictive quantiles `values` at the strictly increasing `levels` in `[0, 1]`.
"""
struct QuantileForecast{T <: Real} <: Forecast
    levels::Vector{Float64}
    values::Vector{T}
    function QuantileForecast(levels::AbstractVector{<:Real}, values::AbstractVector{T}) where {T <:
                                                                                                Real}
        length(levels) == length(values) ||
            throw(DimensionMismatch("levels and values must have the same length"))
        _check_finite(values, "values")
        _check_probabilities(levels, "levels")
        issorted(levels; lt = <=) ||
            throw(ArgumentError("levels must be strictly increasing"))
        return new{T}(Float64.(levels), Vector(values))
    end
end

"""
    CDFForecast(thresholds, probs)

Values `probs` of the predictive cumulative distribution function at the
strictly increasing `thresholds`. `probs` must be non-decreasing.
"""
struct CDFForecast{T <: Real} <: Forecast
    thresholds::Vector{T}
    probs::Vector{Float64}
    function CDFForecast(thresholds::AbstractVector{T}, probs::AbstractVector{<:Real}) where {T <:
                                                                                              Real}
        length(thresholds) == length(probs) ||
            throw(DimensionMismatch("thresholds and probs must have the same length"))
        _check_finite(thresholds, "thresholds")
        _check_probabilities(probs, "probs")
        issorted(thresholds; lt = <=) ||
            throw(ArgumentError("thresholds must be strictly increasing"))
        issorted(probs) || throw(ArgumentError("probs must be non-decreasing"))
        return new{T}(Vector(thresholds), Float64.(probs))
    end
end

"""
    PMFForecast(support, probs)

Probabilities `probs` of the distinct points `support`. `probs` must sum to one.
"""
struct PMFForecast{S} <: Forecast
    support::Vector{S}
    probs::Vector{Float64}
    function PMFForecast(support::AbstractVector{S}, probs::AbstractVector{<:Real}) where {S}
        length(support) == length(probs) ||
            throw(DimensionMismatch("support and probs must have the same length"))
        isempty(probs) && throw(ArgumentError("probs must not be empty"))
        length(unique(support)) == length(support) ||
            throw(ArgumentError("support must not contain duplicates"))
        _check_probabilities(probs, "probs")
        isapprox(sum(probs), 1; atol = 1e-8) ||
            throw(ArgumentError("probs must sum to one"))
        return new{S}(Vector(support), Float64.(probs))
    end
end

"""
    MeanForecast(value)

A point forecast of the predictive mean.
"""
struct MeanForecast{T <: Real} <: Forecast
    value::T
    function MeanForecast(value::T) where {T <: Real}
        _check_finite((value,), "value")
        return new{T}(value)
    end
end

"""
    MedianForecast(value)

A point forecast of the predictive median.
"""
struct MedianForecast{T <: Real} <: Forecast
    value::T
    function MedianForecast(value::T) where {T <: Real}
        _check_finite((value,), "value")
        return new{T}(value)
    end
end

"""
    ForecastTarget(ids::NamedTuple)
    ForecastTarget(; ids...)

The task identifiers (for example location, horizon and target date) that
define what is being forecast. Two targets are equal when their identifiers are.
"""
struct ForecastTarget
    ids::NamedTuple
end

ForecastTarget(; ids...) = ForecastTarget(NamedTuple(ids))

Base.:(==)(a::ForecastTarget, b::ForecastTarget) = a.ids == b.ids
Base.isequal(a::ForecastTarget, b::ForecastTarget) = isequal(a.ids, b.ids)
Base.hash(t::ForecastTarget, h::UInt) = hash(t.ids, hash(:ForecastTarget, h))

"""
    ModelForecast(model, target, forecast)

A [`Forecast`](@ref) for a [`ForecastTarget`](@ref) made by the model named
`model`.
"""
struct ModelForecast{F <: Forecast}
    model::String
    target::ForecastTarget
    forecast::F
end

function ModelForecast(model, target::ForecastTarget, forecast::Forecast)
    ModelForecast(String(string(model)), target, forecast)
end
