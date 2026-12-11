# Internal Documentation

Documentation for `ForecastEnsembles`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`DataFrames.DataFrame`](#DataFrames.DataFrame-Tuple{ForecastSet})
- [`ForecastEnsembles.QuantileDistribution`](#ForecastEnsembles.QuantileDistribution)
- [`Base.merge`](#Base.merge-Tuple{ForecastSet,%20ForecastSet})
- [`Base.rand`](#Base.rand)
- [`Distributions.cdf`](#Distributions.cdf-Tuple{ForecastEnsembles.QuantileDistribution,%20Real})
- [`Distributions.cdf`](#Distributions.cdf-Tuple{SampleForecast,%20Real})
- [`ForecastEnsembles.from_samples`](#ForecastEnsembles.from_samples)
- [`ForecastEnsembles.from_scoringutils`](#ForecastEnsembles.from_scoringutils)
- [`Statistics.mean`](#Statistics.mean-Tuple{MeanForecast})
- [`Statistics.median`](#Statistics.median-Tuple{MedianForecast})
- [`Statistics.quantile`](#Statistics.quantile-Tuple{ForecastEnsembles.QuantileDistribution,%20Real})

## Internal API

DataFrames.DataFrame

```julia
DataFrame(fs::ForecastSet)
```

The long-format table of `fs`, with columns `model_id`, the task-id columns, `output_type` (a `Symbol`), `output_type_id` and `value`. Writing a multivariate [`SampleForecast`](/lib/public#ForecastEnsembles.SampleForecast) raises an `ArgumentError`.

ForecastEnsembles.QuantileDistribution

```julia
QuantileDistribution(probs, vals)
```

A 1-D distribution reconstructed from the (probability, value) quantile pairs `probs` and `vals`. `probs` must be strictly increasing in (0,1); `vals` must be non-decreasing and the same length.

Distributions.cdf

```julia
cdf(d::QuantileDistribution, x)
```

Return P(X ≤ x).

Distributions.cdf

```julia
cdf(f::Forecast, x)
```

The cumulative distribution function of `f` at `x`: the share of draws at or below `x` for a [`SampleForecast`](/lib/public#ForecastEnsembles.SampleForecast) (one value per dimension), and a step function for the other types that have a distribution.

ForecastEnsembles.from_samples

```julia
from_samples(df; task_id_cols = nothing,
              model_col = :model, sample_col = :sample, value_col = :predicted)
-> ForecastTable
```

Convert a sample-shaped frame (one row per draw) to a `ForecastTable` with `output_type = :sample`. Mirrors the input expected by `lopensemble::mixture_from_samples`.

ForecastEnsembles.from_scoringutils

```julia
from_scoringutils(df; task_id_cols = nothing) -> ForecastTable
```

Convert a `scoringutils::forecast_quantile`-shaped frame (columns `model`, `quantile_level`, `predicted`, plus task vars) to a `ForecastTable` with `output_type = :quantile`.

Statistics.mean

```julia
mean(f::Forecast)
```

The mean of `f`: the value of a [`MeanForecast`](/lib/public#ForecastEnsembles.MeanForecast), otherwise the mean of its samples or [`distribution`](/lib/public#ForecastEnsembles.distribution). Multivariate samples give one mean per dimension.

Statistics.median

```julia
median(f::Forecast)
```

The median of `f`: the value of a [`MedianForecast`](/lib/public#ForecastEnsembles.MedianForecast), otherwise the median of its samples or [`distribution`](/lib/public#ForecastEnsembles.distribution). Multivariate samples give one median per dimension.

Base.merge

```julia
merge(a::ForecastSet, b::ForecastSet) -> ForecastSet
```

A new set holding the forecasts of `a` followed by those of `b`. A model and target present in both raise an `ArgumentError`.

Statistics.quantile

```julia
quantile(d::QuantileDistribution, u)
```

Return the value of `d` at probability `u ∈ (0,1)`.

Base.rand

```julia
rand([rng::AbstractRNG,] s::Sampleable)
```

Generate one sample for `s`.

```julia
rand([rng::AbstractRNG,] s::Sampleable, n::Int)
```

Generate `n` samples from `s`. The form of the returned object depends on the variate form of `s`:
- When `s` is univariate, it returns a vector of length `n`.

- When `s` is multivariate, it returns a matrix with `n` columns.

- When `s` is matrix-variate, it returns an array, where each element is a sample matrix.
    rand([rng::AbstractRNG,] s::Sampleable, dim1::Int, dim2::Int...)   rand([rng::AbstractRNG,] s::Sampleable, dims::Dims)

Generate an array of samples from `s` whose shape is determined by the given dimensions.

```julia
rand(rng::AbstractRNG, d::UnivariateDistribution)
```

Generate a scalar sample from `d`. The general fallback is `quantile(d, rand())`.

```julia
rand(::AbstractRNG, ::Distributions.AbstractMvNormal)
```

Sample a random vector from the provided multi-variate normal distribution.

```julia
rand(::AbstractRNG, ::Sampleable)
```

Samples from the sampler and returns the result.

```julia
rand(d::Union{UnivariateMixture, MultivariateMixture})
```

Draw a sample from the mixture model `d`.

```julia
rand(d::Union{UnivariateMixture, MultivariateMixture}, n)
```

Draw `n` samples from `d`.

```julia
rand(rng, d::QuantileDistribution, n)
```

Draw `n` samples from `d` by inverse-CDF sampling.

>
> Missing docstring for `ForecastEnsembles.var`. Check Documenter's build log for details.
>
