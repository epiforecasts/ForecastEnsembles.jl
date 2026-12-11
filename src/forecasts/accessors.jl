"""
    n_dims(f::Forecast) -> Int

The number of dimensions of the forecast: the sample matrix width for a
[`SampleForecast`](@ref), one for every other type.

# Arguments

- `f`: a [`Forecast`](@ref).

# Examples

```julia
n_dims(SampleForecast([1.0 2.0; 3.0 4.0]))  # 2
```
"""
n_dims(f::SampleForecast) = size(f.samples, 2)
n_dims(::Forecast) = 1

"""
    samples(f::SampleForecast) -> Matrix

The `n_samples × n_dims` draws of `f`.

# Arguments

- `f`: a [`SampleForecast`](@ref).

# Examples

```julia
samples(SampleForecast([1.0, 2.0]))  # 2×1 matrix
```
"""
samples(f::SampleForecast) = f.samples

"""
    distribution(f::Forecast) -> UnivariateDistribution

A discrete distribution carrying the mass of a univariate forecast: the draws
with equal weight, the quantile values weighted by the share of probability
between the midpoints of neighbouring levels, the CDF increments at the
thresholds, or the probabilities on the support. Point forecasts and
multivariate samples raise an `ArgumentError`.

# Arguments

- `f`: a univariate [`Forecast`](@ref).

# Examples

```julia
distribution(QuantileForecast([0.25, 0.75], [1.0, 3.0]))
```
"""
function distribution(f::SampleForecast)
    n_dims(f) == 1 ||
        throw(ArgumentError("a multivariate forecast has no univariate distribution"))
    n = size(f.samples, 1)
    return DiscreteNonParametric(vec(f.samples), fill(1 / n, n))
end

function distribution(f::QuantileForecast)
    p = f.levels
    edges = [0.0; (p[1:(end - 1)] .+ p[2:end]) ./ 2; 1.0]
    return DiscreteNonParametric(sort(f.values), diff(edges)[sortperm(f.values)])
end

function distribution(f::CDFForecast)
    isapprox(f.probs[end], 1; atol = 1e-8) ||
        throw(ArgumentError("the CDF must reach one at its last threshold to define a distribution"))
    return DiscreteNonParametric(f.thresholds, diff([0.0; f.probs]))
end

distribution(f::PMFForecast{<:Real}) = DiscreteNonParametric(f.support, f.probs)

function distribution(::Union{MeanForecast, MedianForecast})
    throw(ArgumentError("a point forecast has no distribution"))
end

function distribution(::PMFForecast)
    throw(ArgumentError("the support of the PMF must be numeric to define a distribution"))
end

"""
    quantiles(f::Forecast, levels) -> Vector or Matrix

The quantiles of `f` at `levels`: a vector for a univariate forecast, a
`length(levels) × n_dims` matrix for a multivariate one. A
[`QuantileForecast`](@ref) only holds its own levels, and `quantiles(f)` returns its
values.

# Arguments

- `f`: a [`Forecast`](@ref).
- `levels`: the quantile levels in `[0, 1]`.

# Examples

```julia
quantiles(SampleForecast([1.0, 2.0, 3.0]), [0.5])  # [2.0]
```
"""
quantiles(f::QuantileForecast) = f.values

function quantiles(f::QuantileForecast, levels)
    idx = map(levels) do l
        i = findfirst(==(l), f.levels)
        i === nothing && throw(ArgumentError("level $l is not held by the forecast"))
        return i
    end
    return f.values[idx]
end

function quantiles(f::SampleForecast, levels)
    out = [quantile(col, l) for l in levels, col in eachcol(f.samples)]
    return n_dims(f) == 1 ? vec(out) : out
end

quantiles(f::Forecast, levels) = quantile.(Ref(distribution(f)), levels)

"""
    cdf(f::Forecast, x)

The cumulative distribution function of `f` at `x`: the share of draws at or
below `x` for a [`SampleForecast`](@ref) (one value per dimension), and a step
function for the other types that carry a distribution.
"""
function cdf(f::SampleForecast, x::Real)
    n_dims(f) == 1 ? mean(<=(x), f.samples) :
    vec(mean(f.samples .<= x; dims = 1))
end

function cdf(f::CDFForecast, x::Real)
    i = searchsortedlast(f.thresholds, x)
    return i == 0 ? 0.0 : f.probs[i]
end

cdf(f::Forecast, x::Real) = cdf(distribution(f), x)

"""
    mean(f::Forecast)

The mean of `f`: the value of a [`MeanForecast`](@ref), otherwise the mean of its
samples or [`distribution`](@ref). Multivariate samples give one mean per dimension.
"""
Statistics.mean(f::MeanForecast) = f.value
function Statistics.mean(f::SampleForecast)
    n_dims(f) == 1 ? mean(f.samples) :
    vec(mean(f.samples; dims = 1))
end
Statistics.mean(f::Forecast) = mean(distribution(f))

"""
    median(f::Forecast)

The median of `f`: the value of a [`MedianForecast`](@ref), otherwise the median of
its samples or [`distribution`](@ref). Multivariate samples give one median per
dimension.
"""
Statistics.median(f::MedianForecast) = f.value
function Statistics.median(f::SampleForecast)
    n_dims(f) == 1 ? median(f.samples) :
    vec(median(f.samples; dims = 1))
end
Statistics.median(f::Forecast) = median(distribution(f))

"""
    var(f::Forecast)

The variance of `f`: the sample variance for a [`SampleForecast`](@ref) (one value
per dimension when multivariate), otherwise the variance of its
[`distribution`](@ref).
"""
function Statistics.var(f::SampleForecast)
    n_dims(f) == 1 ? Statistics.var(f.samples) :
    vec(Statistics.var(f.samples; dims = 1))
end
Statistics.var(f::Forecast) = Statistics.var(distribution(f))
