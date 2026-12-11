# Public API — ForecastEnsembles.jl

## `BLP`

    BLP(; weights = nothing)

Beta-transformed linear pool (Gneiting & Ranjan 2013): a recalibrated mixture
that corrects the linear opinion pool's underdispersion by passing the mixture
CDF through a fitted Beta CDF.

`fit(BLP(), training, observations)` fits the Beta to the linear pool's PIT
values on the training set (maximum likelihood); `combine(ft, fitted)` applies
it by evaluating the linear pool's quantile function at Beta-remapped levels.
`weights` are the underlying per-model pool weights (equal by default, or any
per-model [`EnsembleWeights`](@ref) / fitted method); the Beta parameters are
learned on top. Quantile forecasts only.

Because the fit is a Beta on PIT values rather than a full weight regression,
BLP is a *recalibration* of the pool: [`weights`](@ref) returns `nothing` (the
level remap is not expressible as model weights), so apply it with
`combine(ft, fitted)`.

# Fields

- `weights`: per-model pool weights, or `nothing` for equal weights.

## `CDFForecast`

    CDFForecast(thresholds, probs)

Values `probs` of the predictive cumulative distribution function at the
strictly increasing `thresholds`. `probs` must be non-decreasing.

## `CRPSStacking`

    CRPSStacking(; dirichlet_alpha = 1.001,
                   lambda = nothing, time_col = nothing,
                   task_weights = nothing)

CRPS-stacked mixture. Mirrors `lopensemble::crps_weights`, including its time
weighting.

CRPS is implemented here, so this needs no scoring library. Reach for the
general [`Stacking`](@ref) when the objective is a different score.

By default every training task contributes equally to the objective. Two
ways to change that:

- `task_weights`: a `DataFrame` with the training table's task-id columns
  plus a `:weight` column — one non-negative weight per task. The general
  mechanism; covers recency, per-region weighting (`lopensemble`'s
  `gamma`), down-weighting anomalous reporting weeks, and so on.
- `lambda` with `time_col`: convenience for recency weighting. `time_col`
  names the task column that orders tasks in time; `lambda` is one of
  - a scalar `φ ∈ (0, 1]`: exponential decay, weight `φ^(T − t)` for the
    t-th of T ordered unique time values (the common forecasting-
    literature choice; `φ = 1` recovers equal weights),
  - `:lopensemble`: the quadratic ramp `2 − (1 − t/T)²` that
    `lopensemble::crps_weights` uses by default (oldest ≈ 1, newest 2),
  - a `Vector{Float64}` with one weight per ordered unique time value
    (lopensemble's vector form),
  - a function of the normalised time rank `t/T ∈ (0, 1]` returning a
    weight.

`lambda` and `task_weights` are mutually exclusive. The Dirichlet prior
strength scales with the effective sample size `(Σλ)²/Σλ²` rather than
the raw task count, so heavy down-weighting of history does not quietly
strengthen the prior relative to the data.

## `EnsembleMethod`

    EnsembleMethod

Top of the method-type hierarchy. Subtypes split into

- [`UnfittedMethod`](@ref) — can be passed to [`combine`](@ref) directly.
- [`TrainedMethod`](@ref) — must be passed through [`fit`](@ref) first to
  obtain a fitted counterpart, which is itself an `UnfittedMethod` and can
  then be passed to `combine`.

## `EnsembleWeights`

    EnsembleWeights(data; shape = :auto)

A typed container for per-model or per-quantile ensemble weights. The
underlying `data::DataFrame` always has columns `:model_id` and `:weight`,
and optionally `:output_type_id`. Two shapes are supported:

- `:per_model` — columns `:model_id, :weight`. A single weight per model
  applied at every quantile/sample/etc.
- `:per_quantile` — columns `:model_id, :output_type_id, :weight`. Weights
  vary across quantile levels.

Construct from a DataFrame (shape inferred from columns by default) or by
calling `weights(m)` on a fitted method. `MixtureEnsemble` and
`QuantileEnsemble` accept any of: a raw DataFrame, an `EnsembleWeights`,
or any fitted method for which `weights(m)` returns one. The conversion
happens at construction
of the method, not at `combine` time, so invalid inputs fail fast.

## `FittedBLP`

    FittedBLP(alpha, beta, weights)

Output of `fit(::BLP, …)`. Stores the fitted Beta shape parameters `alpha` and
`beta` and the underlying pool `weights`. `alpha = beta = 1` means the linear
pool was already calibrated (no transform). Apply with `combine(ft, fitted)`;
[`weights`](@ref) returns `nothing`.

## `FittedCRPSStacking`

    FittedCRPSStacking(weights, models)

Output of `fit(::CRPSStacking, …)`. Stores the simplex-constrained ensemble
`weights` as a `DataFrame` with columns `model_id` and `weight`, the list of
`models` these weights refer to, and `crps`, the fitted objective value (the
mean CRPS achieved at the optimum). Plug into `combine(ft, fitted)` (sample
inputs) — internally a [`MixtureEnsemble`](@ref) with these weights.

## `FittedHedge`

    FittedHedge(weights, models, trajectory, time_col)

Output of `fit(::Hedge, …)`. Stores the final simplex `weights` (a `DataFrame`
with columns `model_id` and `weight`), the component `models` sorted by id and
matching the rows of `weights`, the `trajectory`, and `time_col`.

The `trajectory` is a long `DataFrame` (`time_col`, `model_id`, `weight`) holding
the weights after each update, for diagnosing weight stability over time.
`time_col` names its time column, carried over from the [`Hedge`](@ref) that
produced it so [`weight_stability`](@ref) can order the trajectory by it.

Plug into `combine(ft, fitted)`, internally a [`MixtureEnsemble`](@ref) with the final
weights.

## `FittedInverseScore`

    FittedInverseScore(weights, models, scores)

Output of `fit(::InverseScore, …)`. Stores the simplex `weights` (a `DataFrame`
with columns `model_id` and `weight`), the component `models` in weight order,
and the per-member mean `scores` they were derived from. Plug into
`combine(ft, fitted)` — internally a [`MixtureEnsemble`](@ref) with these weights.

## `FittedPartialPooling`

    FittedPartialPooling(weights, global_weights, strata, models, score_value)

Output of `fit(::PartialPooling, …)`. Stores the per-stratum `weights` (a
`DataFrame` with the `strata` columns plus `model_id` and `weight`), the pooled
`global_weights` (`model_id`, `weight`) used for strata not seen in training, the
`strata` columns, the component `models`, and the mean `score_value` at the
optimum. Plug into `combine(ft, fitted)` — it applies each stratum's weights,
falling back to `global_weights` for an unseen stratum. `weights(fitted)` returns
the pooled global vector as an [`EnsembleWeights`](@ref).

## `FittedQRA`

    FittedQRA(coefs, intercepts, models, levels, group_cols, per_quantile_weights, enforce_normalisation, has_intercept)

Output of `fit(::QRA, …)`. `coefs` is a `Dict{NamedTuple => Vector{Float64}}`
mapping a `(group..., quantile_level)` key to a vector of model coefficients
in the order `models`. When `per_quantile_weights` is `false`, all keys
sharing the same group share the same coefficients (and have the same key
under a sentinel `:any` quantile_level).

# Fields
- `coefs`: `Dict` mapping each `(group, quantile_level)` key to its vector of
  model coefficients (ordered as `models`).
- `intercepts`: `Dict` mapping each `(group, quantile_level)` key to its
  intercept; empty (all zero) when the fit has no intercept.
- `models`: component model ids, giving the order of the coefficient vectors.
- `levels`: the quantile levels the fit was trained on.
- `group_cols`: the grouping task columns used when fitting; may be empty.
- `per_quantile_weights`: `Bool`, whether coefficients vary across quantile
  levels.
- `enforce_normalisation`: `Bool`, whether the simplex constraint
  (non-negative coefficients summing to one) was imposed.
- `has_intercept`: `Bool`, whether an intercept was estimated.

## `FittedStacking`

    FittedStacking(weights, models, score_value)

Output of `fit(::Stacking, …)`. Stores the simplex ensemble `weights` (a
`DataFrame` with columns `model_id` and `weight`), the component `models` in
weight order, and the mean `score_value` achieved at the optimum. Plug into
`combine(ft, fitted)` — internally a [`MixtureEnsemble`](@ref) with these weights.

## `Forecast`

    Forecast

Abstract supertype of the array-backed forecast of one model for one target.

## `ForecastSet`

    ForecastSet()

A collection of [`ModelForecast`](@ref)s with at most one forecast per model and
target, kept in registration order. Every target must carry the same identifier
names.

# Fields

- `entries`: the forecasts, in registration order.
- `index`: maps each model name and target to its position in `entries`.

# Examples

```julia
fs = ForecastSet()
register!(fs, "model", ForecastTarget(location = "A"), MeanForecast(1.0))
```

    ForecastSet(df::AbstractDataFrame; task_id_cols = nothing, model_id_col = :model_id)

Build a set from a hubverse-style long-format table with the columns
`model_id_col`, `output_type`, `output_type_id`, `value` and the task-id
columns. `task_id_cols` defaults to every other column. Rows sharing a model,
target and output type form one forecast, ordered by `output_type_id`; sample
draws are renumbered from one on writing. Missing or non-finite values, and
repeated `output_type_id` values within a forecast, raise an `ArgumentError`.
The result fills the `entries` and `index` fields of [`ForecastSet`](@ref).

## `ForecastTable`

    ForecastTable

A long-format probabilistic-forecast table aligned with the hubverse
`model_out_tbl` schema.

Required columns
----------------

- the model identifier column (default `:model_id`)
- `:output_type`            — symbol, one of `ForecastEnsembles.KNOWN_OUTPUT_TYPES`
- `:output_type_id`         — quantile level, sample index, threshold, …
- `:value`                  — the forecast value
- one or more task-id columns (e.g. `:location`, `:horizon`, `:target_date`)

Construction
------------

```julia
ForecastTable(df; task_id_cols, model_id_col = :model_id)
```

`task_id_cols` may be omitted, in which case it is inferred as every column
that is not one of the required columns.

Getting the data out
--------------------

`DataFrame(ft)` returns a copy, safe to mutate, as does
`DataFrame(ft; copycols = true)`. Two routes share the backing store
instead, as the Tables.jl zero-copy contract expects: `Tables.columns(ft)`
and `DataFrame(ft; copycols = false)` both hand back columns aliasing
`ft.data`. Mutating those in place corrupts `ft` and bypasses the
constructor's validation, so pass `copycols = false` only when you know the
result is read-only.

Fields
------

- `data`: the underlying long-format `DataFrame` holding the forecasts.
- `task_id_cols`: the task-id columns identifying a forecast target.
- `model_id_col`: the column naming the model that produced each forecast.

## `ForecastTarget`

    ForecastTarget(ids::NamedTuple)
    ForecastTarget(; ids...)

The task identifiers (for example location, horizon and target date) that
define what is being forecast.

## `Hedge`

    Hedge(score; eta = nothing, time_col)

Adaptive, time-varying ensemble weights: a member forecasting poorly in one
period counts for less in the next. This is the forecast-combination use of
what the online-learning literature calls the Hedge or exponentiated-gradient
rule, and it is close in spirit to dynamic model averaging. Use it when member
skill changes over time; for weights fixed across the whole training period
use [`Stacking`](@ref) or [`CRPSStacking`](@ref).

`fit(Hedge(score; time_col), training, observations)` walks the distinct
`time_col` values in order and, at each step, multiplies every member's weight by
`exp(-eta · sₜ)` — where `sₜ` is that member's mean `score` on the current step
(the unweighted mean of its per-task scores, so every task counts equally;
negatively oriented, so a lower score keeps more weight) — then renormalises to
the simplex. A member absent at a step keeps its weight (a "sleeping expert").
The final weights plug into [`combine`](@ref); the full trajectory is kept for
weight-stability diagnostics.

Because the per-step loss weights every task equally, a scale-dependent rule like
CRPS lets a high-magnitude task (e.g. a location with values near 100 next to one
near 0) dominate the step — rescale or stratify such tasks if that is not wanted.

Unlike [`InverseScore`](@ref) (one pooled score per member) this adapts to *when*
members did well, so it tracks regime change; unlike [`Stacking`](@ref) it needs
no optimiser and updates incrementally. `score` is any callable
`score(samples, y; w)`;
[`ScoringRules`](https://github.com/EpiAware/ScoringRules.jl) is the natural
companion (`Hedge(ScoringRules.crps; time_col)`), not a dependency of this package.

# Fields

- `score`: the scoring-rule function (negatively oriented).
- `eta`: learning rate. Larger values adapt faster and concentrate weight more
  aggressively on recent winners; as it tends to `0` the weights stay uniform.
  Defaults to `nothing`, meaning it is chosen automatically at `fit` time from
  the score scale — the regret-style `√(8·ln M / T) / B`, where `M` is the model
  count, `T` the number of update steps and `B` the largest per-round score
  (which assumes the score is non-negative, as a negatively-oriented rule is). This
  keeps the update stable whatever the magnitude of the score (a raw `eta` tuned
  for CRPS in `[0, 1]` would collapse to one model in a single step on counts in
  the hundreds). `B` is estimated from the full training set, not online, so the
  auto-scaling is a batch fit — not directly transferable to a streaming setting
  where `B` must be bounded a priori. Pass a positive number to override.
- `time_col`: the task-id column defining the update order.

## `InverseScore`

    InverseScore(score; temperature = 1.0)

Performance-based weighting, the distributional descendant of Bates & Granger
(1969) inverse-error weights: score each member independently and weight the
better ones more heavily — `wᵢ ∝ exp(−temperature · sᵢ)`, where `sᵢ` is member `i`'s
mean `score` over the training set (negatively oriented, so a lower score earns
more weight). No optimisation, so it is fast and robust with few observations;
but — unlike [`Stacking`](@ref) — it scores each member in isolation and never
sees how they combine, so it is blind to redundancy between them.

`fit(InverseScore(score), training, observations)` returns a
[`FittedInverseScore`](@ref) that plugs into [`combine`](@ref) / [`weights`](@ref).
`score` is called as `score(memberᵢ_samples, y)` — each member is scored on its
own samples in isolation, so (unlike [`Stacking`](@ref)) the `w` keyword is not
used. [`ScoringRules`](https://github.com/EpiAware/ScoringRules.jl) is the natural
companion (`InverseScore(ScoringRules.crps)`, which accepts but does not require
`w`), not a dependency of this package.

# Fields

- `score`: the scoring-rule function (negatively oriented).
- `temperature`: sharpness of the softmax over member scores. As it tends to
  `0` the weights approach equal; large values approach winner-take-all. Must
  be positive.

## `LinearPool`

    MixtureEnsemble(; weights = nothing, n_samples = 10_000)

Mixture (linear-opinion-pool) ensemble: the ensemble distribution is the
(weighted) mixture of the component distributions, F = Σᵢ wᵢ Fᵢ. The
algorithm path depends on the forecast `output_type`:

- `:sample`   — weighted resample from per-model samples.
- `:cdf`      — pointwise weighted average of CDFs.
- `:quantile` — reconstruct each model's CDF from its quantiles, then invert
  the mixture CDF at each requested level by bisection. Deterministic, so
  `n_samples` has no effect on this path.

Mixture pooling is fundamentally a per-model operation; per-quantile
weights aren't meaningful here (use `QuantileEnsemble` for that).

## `LogarithmicPool`

    LogarithmicPool(; weights = nothing, ngrid = 2000)

Logarithmic (geometric) opinion pool of quantile forecasts: the ensemble is the
normalised weighted product of the member densities, `f_ens(x) ∝ Πᵢ fᵢ(x)^wᵢ`.

The geometric-mean counterpart of [`MixtureEnsemble`](@ref) (which averages the
densities): the log pool is a product of experts, so it concentrates where the
members agree and is typically sharper than the linear pool. `weights` are
per-model (equal by default, or any per-model [`EnsembleWeights`](@ref) / fitted
method) and act as the density exponents.

Each member's density is reconstructed from its quantiles (PCHIP interior,
Normal tails), the log-product is formed on a grid of `ngrid` points,
renormalised to integrate to one, and inverted at the requested levels. Quantile
forecasts only.

# Fields

- `weights`: per-model exponent weights, or `nothing` for equal weights.
- `ngrid`: number of grid points for the density product (higher is more
  accurate but slower).

## `MeanForecast`

    MeanForecast(value)

A point forecast of the predictive mean.

## `MedianForecast`

    MedianForecast(value)

A point forecast of the predictive median.

## `MixtureEnsemble`

    MixtureEnsemble(; weights = nothing, n_samples = 10_000)

Mixture (linear-opinion-pool) ensemble: the ensemble distribution is the
(weighted) mixture of the component distributions, F = Σᵢ wᵢ Fᵢ. The
algorithm path depends on the forecast `output_type`:

- `:sample`   — weighted resample from per-model samples.
- `:cdf`      — pointwise weighted average of CDFs.
- `:quantile` — reconstruct each model's CDF from its quantiles, then invert
  the mixture CDF at each requested level by bisection. Deterministic, so
  `n_samples` has no effect on this path.

Mixture pooling is fundamentally a per-model operation; per-quantile
weights aren't meaningful here (use `QuantileEnsemble` for that).

## `ModelForecast`

    ModelForecast(model, target, forecast)

A [`Forecast`](@ref) for a [`ForecastTarget`](@ref) made by the model named
`model`.

## `PMFForecast`

    PMFForecast(support, probs)

Probabilities `probs` of the distinct points `support`. `probs` must sum to one.

## `PartialPooling`

    PartialPooling(score; strata, lambda = 1.0, dirichlet_alpha = 1.0)

Hierarchical (partially pooled) stacking: learn a weight vector per stratum that
shrinks toward a shared global vector, so a data-sparse stratum borrows strength
from the rest.

`fit(PartialPooling(score; strata), training, observations)` jointly optimises,
in softmax space, one logit vector per distinct combination of the `strata`
columns plus a global logit vector, minimising the mean `score` of each
stratum's linearly-pooled forecast plus a shrinkage penalty pulling every
stratum toward the global vector. The [`FittedPartialPooling`](@ref) result
plugs into [`combine`](@ref), which applies each stratum's own weights (an unseen
stratum falls back to the global vector).

`score` is any callable `score(samples, y; w)`;
[`ScoringRules`](https://github.com/EpiAware/ScoringRules.jl) is the natural
companion, not a dependency of this package. Generalises [`Stacking`](@ref): a
single stratum, or `lambda → ∞`, recovers global stacking.

# Fields

- `score`: the scoring-rule function to minimise (negatively oriented).
- `strata`: task-id columns whose value combinations define the strata (e.g.
  `[:location]`, `[:location, :age_group]`).
- `lambda`: shrinkage strength toward the global vector. `0` fits each stratum
  independently; large values pool them toward one shared vector. Must be `≥ 0`.
  The objective weights `lambda` as a per-stratum-averaged penalty against a
  per-task-averaged data loss, so it is the trade-off between a stratum's typical
  squared logit distance from the global vector and the typical per-task score —
  a scale that does not drift with the number of strata. Tune it on held-out
  score (e.g. via [`backtest`](@ref)); there is no universally correct value.
- `dirichlet_alpha`: strength of a symmetric-Dirichlet prior on each stratum's
  weights, pulling them toward the simplex centre; `1.0` is the flat,
  uninformative prior.

## `QRA`

    QRA(; per_quantile_weights = false, intercept = false,
          enforce_normalisation = true, noncross = true,
          group = Symbol[])

Quantile Regression Averaging. `group` lists task dimensions over which a
separate regression is fitted. Mirrors `qrensemble::qra`.

The defaults fit a simplex-constrained, intercept-free combination
(`enforce_normalisation = true`, `intercept = false`), matching `qrensemble` and
guaranteeing non-crossing quantiles for the shared-weight fit. Set
`intercept = true` and/or `enforce_normalisation = false` for an unconstrained
regression, but note that combination can then produce weights outside `[0, 1]`
and crossing quantiles.

`noncross` only takes effect with `per_quantile_weights = true`; the
shared-weight fit is already monotone in τ, so the default configuration is
unaffected by it either way. It defaults to `true` so that turning on
per-quantile weights does not silently start producing crossing quantiles. Note
that the non-crossing fit is a joint LP across all τ and requires every τ to
carry the same set of models; set `noncross = false` for ragged per-quantile
submissions.

Defaults match the R wrapper `qra()` and `qrensemble::qra` exactly.

## `QuantileEnsemble`

    QuantileEnsemble(agg = :mean; weights = nothing)

Per-quantile weighted aggregation of quantile forecasts. At each task and
quantile level τ, take a weighted mean (`agg = :mean`, also called
Vincentization) or weighted median (`agg = :median`) of the per-model
quantile values. `weights` may be:

- `nothing` — equal weights (the "simple ensemble" of the hubverse).
- a per-model `EnsembleWeights` — same weights at every τ.
- a per-quantile `EnsembleWeights` — different weights per τ (e.g. from a
  per-`τ` QRA fit, or supplied externally).
- any fitted method whose `weights(m)` returns one of the above
  (`FittedCRPSStacking`, `FittedQRA` in the right configuration, etc.).

## `QuantileForecast`

    QuantileForecast(levels, values)

Predictive quantiles `values` at the strictly increasing `levels` in `[0, 1]`.

## `SampleForecast`

    SampleForecast(samples)

Draws from a predictive distribution, stored as an `n_samples × n_dims` matrix.
A vector is taken as a single dimension. With `n_dims > 1` the forecast is
multivariate and cannot be written to long format.

## `Stacking`

    Stacking(score; dirichlet_alpha = 1.0)

Score-optimal stacking against a proper scoring rule you supply.

Use this when the score is not CRPS, or is CRPS with options this package's
own implementation does not offer. For plain CRPS, [`CRPSStacking`](@ref)
computes the same kind of weights with CRPS built in, so it needs no scoring
library at all.

`fit(Stacking(score), training, observations)` learns simplex ensemble weights
that minimise the mean `score` of the linearly-pooled forecast, where `score` is
any negatively-oriented rule from
[`ScoringRules`](https://github.com/EpiAware/ScoringRules.jl) — e.g.
`ScoringRules.crps`. The `FittedStacking` result plugs into [`combine`](@ref),
or into [`MixtureEnsemble`](@ref)/[`QuantileEnsemble`](@ref) via [`weights`](@ref).

`score` is any callable `score(samples, y; w)`;
[`ScoringRules`](https://github.com/EpiAware/ScoringRules.jl) is the natural
companion for it (`using ScoringRules` then `Stacking(ScoringRules.crps)`), but
it is not a dependency of this package. [`CRPSStacking`](@ref) and [`QRA`](@ref)
remain the closed-form specialisations for CRPS and WIS respectively.

!!! note "The `w` in `score(samples, y; w)`"
    The stack is evaluated by pooling every member's samples for a task into one
    vector `samples` and passing per-sample weights `w` that encode the mixture:
    member `i` with weight `wᵢ` and `Kᵢ` samples contributes `wᵢ / Kᵢ` to each of
    its samples, so `w` sums to one over the whole pool. `score` must therefore
    treat `w` as a weighted-sample rule over the combined vector — which is
    exactly what `ScoringRules.crps(samples, y; w)` does. A scorer that ignores
    `w`, or that renormalises it per member, breaks the weighting silently.

# Fields

- `score`: the scoring-rule function to minimise (negatively oriented).
- `dirichlet_alpha`: strength of a symmetric-Dirichlet prior on the weights,
  pulling them toward the simplex centre; `1.0` applies no prior.

## `TrainedMethod`

    TrainedMethod

An ensemble method whose weights or coefficients are learned from past
performance before use, for example [`QRA`](@ref) or [`CRPSStacking`](@ref).
Passing one through [`fit`](@ref) returns a fitted object (itself an
[`UnfittedMethod`](@ref)) that can then be passed to [`combine`](@ref).

## `TrimmedMean`

    TrimmedMean(; fraction = 0.1, mode = :trim)

Robust ensemble mean. At each task and `output_type_id` (e.g. a quantile level
τ), order the per-model values and either **trim** — drop the lowest and highest
`fraction` of them, then average the rest — or **winsorise** — clamp those
extremes to the surviving boundary values, then average all of them.

`k = round(fraction · n)` models are trimmed/clamped from each end, capped so at
least one value always survives (so `fraction → 0.5` degenerates to the median,
`fraction = 0` to the plain mean). Because `k` is a rounded count, small
ensembles need a large enough `fraction` to trim anything: with the default
`fraction = 0.1`, `round(0.1 · n) = 0` for `n ≤ 5` and rises to 1 only at `n = 6`,
so a typical hub ensemble of a handful of models equals the plain mean until
`fraction` is raised. This is the robust cousin of
[`QuantileEnsemble`](@ref)`(:mean)`: cheaper than a full median ensemble to
reason about, and tunable in how much of the tail it discards. It aggregates
values that are comparable across models at a shared `output_type_id`, so it
supports `:quantile` and `:cdf` forecasts, not `:sample` (sample indices are not
aligned across models — use [`MixtureEnsemble`](@ref) there).

# Fields

- `fraction`: proportion trimmed/clamped from each end, in `[0, 0.5)`.
- `mode`: `:trim` (drop the extremes) or `:winsorise` (clamp them).

# Example

```jldoctest
using ForecastEnsembles, DataFrames
df = DataFrame(
    model_id = string.("m", 1:5),
    output_type = "quantile",
    output_type_id = 0.5,
    location = "A",
    value = [1.0, 2.0, 3.0, 4.0, 100.0]
)
ft = ForecastTable(df; task_id_cols = [:location])
ens = combine(ft, TrimmedMean(; fraction = 0.2))
DataFrame(ens).value

# output

1-element Vector{Float64}:
 3.0
```

## `UnfittedMethod`

    UnfittedMethod

An ensemble method applied directly to forecasts with no training, for example
[`QuantileEnsemble(:mean)`](@ref) or [`MixtureEnsemble()`](@ref). It carries any
fixed configuration (aggregation rule, supplied weights) and can be passed
straight to [`combine`](@ref) without a prior call to [`fit`](@ref).

## `Windowed`

    Windowed(method, window; time_col)

Wrap a [`TrainedMethod`](@ref) so it trains on only the most recent `window`
values of `time_col`.

`fit(Windowed(method, window; time_col), training, observations)` keeps the last
`window` distinct `time_col` values of `training` (and the matching
observations), fits `method` on that subset, and returns `method`'s own fitted
result — so it drops straight into [`combine`](@ref).

Useful for a rolling-window scheme in [`backtest`](@ref): compare an
expanding-window `CRPSStacking()` against a rolling
`Windowed(CRPSStacking(), 8; time_col = :date)`.

# Fields

- `method`: the inner `TrainedMethod` to fit on the window.
- `window`: number of most-recent `time_col` values to train on (must be `≥ 1`).
- `time_col`: the task-id column defining time order.

## `backtest`

    backtest(ft, observations, schemes; time_col, min_train, score_fn,
             rng = default_rng()) -> DataFrame

Expanding-window backtest of ensemble schemes. The unique values of `time_col`
are ordered; for each test time after the first `min_train`, every scheme is
trained on the earlier times and scored on the test time out-of-sample. Returns
one row per (scheme, test time) with columns `scheme`, the `time_col`, and
`:score` (mean over that time's tasks).

`schemes` maps names to `EnsembleMethod`s (a `Dict` or a vector of
`name => method` pairs):

- a `TrainedMethod` — `CRPSStacking()`, `QRA(...)` — is fitted on the training
  window each fold, then applied to the test time;
- an `UnfittedMethod` — `QuantileEnsemble(:mean)`, `MixtureEnsemble()` — is
  applied directly.

Each scheme must match the table's `output_type`: `CRPSStacking` and sample
combiners need `:sample` data, `QRA` and quantile combiners need `:quantile`.

Scoring is the caller's choice: pass
`score_fn(forecast::ForecastTable, observations) -> Real` (the mean score of one
fold). [`ScoringRules.jl`](https://github.com/EpiAware/ScoringRules.jl) is a
natural source — e.g. a CRPS-based scorer for sample forecasts — but any
function of that shape works.

Aggregate across folds yourself, e.g.

```julia
using DataFrames
res = backtest(ft, obs, schemes; time_col = :target_date, min_train = 8)
combine(groupby(res, :scheme), :score => mean => :mean_score)
```

# Arguments

- `ft`: a [`ForecastTable`](@ref).
- `observations`: a `DataFrame` with the table's task-id columns and an
  `:observed` column.
- `schemes`: a `Dict` or vector of `name => EnsembleMethod` pairs to compare.

# Keyword Arguments

- `time_col`: the column giving the time index to expand the window over.
- `min_train`: number of initial times used only for training. Required — there
  is no default, because too small a training window silently yields degenerate
  weights (a single training time over-determines every estimator). Choose a
  value large enough that the schemes you compare are well-determined.
- `rng`: RNG used by sample-based schemes (default `default_rng()`).
- `score_fn`: a scorer `(forecast, observations) -> Real`, returning the mean
  score over the fold's tasks. Required — there is no default.

# Examples

```jldoctest
using ForecastEnsembles, DataFrames, Random, Statistics
rng = MersenneTwister(1)
T = 12; K = 40
obs = DataFrame(t = 1:T, observed = randn(rng, T))
rows = DataFrame[]
for (mid, s) in (("m1", (y, r) -> y .+ randn(r, K)), ("m2", (y, r) -> 2 .* randn(r, K)))
    for t in 1:T
        push!(rows, DataFrame(model_id = mid, output_type = "sample",
            output_type_id = 1:K, t = t, value = s(obs.observed[t], rng)))
    end
end
ft = ForecastTable(reduce(vcat, rows); task_id_cols = [:t])
schemes = ["equal" => MixtureEnsemble(), "stack" => CRPSStacking()]

# Inject a scorer — here mean absolute error of the ensemble mean; with
# `using ScoringRules` you would instead pass a proper rule such as ScoringRules.crps.
function mae(ens, o)
    d = innerjoin(DataFrame(ens), o; on = :t)
    per = combine(groupby(d, :t),
        [:value, :observed] => ((v, y) -> abs(mean(v) - first(y))) => :e)
    return mean(per.e)
end

res = backtest(ft, obs, schemes; time_col = :t, min_train = 6, score_fn = mae)
size(res)

# output

(12, 3)
```

## `combine`

    combine(ft::ForecastTable, m::QuantileEnsemble) -> ForecastTable

Hub-style simple/weighted ensemble. Aggregates `value` across `model_id`
within each (task, output_type, output_type_id) group, using `m.agg`
(`:mean` or `:median`) and optional per-model weights.

Mirrors `hubEnsembles::simple_ensemble`. The output `model_id` is set to
`"hub-ensemble"`, matching the R package default.

    combine(ft::ForecastTable, m::MixtureEnsemble; rng = default_rng()) -> ForecastTable

Linear opinion pool. The kernel is dispatched on the table's `output_type`:

- `:sample`   → weighted resampling of per-model samples, with replacement, to
  give a single pooled sample set per task (the only path that uses `rng`).
- `:cdf`      → weighted pointwise average of CDFs.
- `:quantile` → reconstruct a continuous distribution per model via
  `QuantileDistribution`, then invert the mixture CDF Σᵢ wᵢ Fᵢ exactly by
  bisection at each input level. Deterministic — no Monte Carlo error,
  which matters for the extreme levels (τ = 0.01, 0.99) hubs request.

    combine(ft::ForecastTable, m::LogarithmicPool; rng = default_rng()) -> ForecastTable

Apply the logarithmic (geometric) opinion pool at each task. See
[`LogarithmicPool`](@ref). The output `model_id` is `"hub-ensemble"`.

    combine(ft::ForecastTable, m::TrimmedMean; rng = default_rng()) -> ForecastTable

Apply a trimmed or winsorised cross-model mean at each (task, `output_type_id`).
See [`TrimmedMean`](@ref). The output `model_id` is `"hub-ensemble"`.

    combine(ft::ForecastTable, m::FittedQRA) -> ForecastTable

Apply fitted QRA weights to a new set of forecasts. The output has
`output_type = :quantile` and one row per (task, quantile_level).

    combine(ft::ForecastTable, m::FittedCRPSStacking; rng = default_rng()) -> ForecastTable

Apply CRPS-stacked weights to a (sample-typed) forecast table. Equivalent to
`combine(ft, MixtureEnsemble(weights = m.weights))`.

# Arguments
- `ft`: a `ForecastTable` of sample forecasts.
- `m`: a `FittedCRPSStacking` holding the fitted ensemble weights.

# Keyword Arguments
- `rng`: random number generator used for resampling; defaults to `default_rng()`.

# Example
```jldoctest
using ForecastEnsembles, DataFrames, Random
rng = MersenneTwister(1)
T = 20; K = 50
obs = DataFrame(t = 1:T, observed = randn(rng, T))
rows = DataFrame[]
for (mid, s) in (("m1", (y, r) -> y .+ randn(r, K)), ("m2", (y, r) -> 3 .* randn(r, K)))
    for t in 1:T
        push!(rows, DataFrame(model_id = mid, output_type = "sample",
            output_type_id = 1:K, t = t, value = s(obs.observed[t], rng)))
    end
end
ft = ForecastTable(reduce(vcat, rows); task_id_cols = [:t])
fitted = fit(CRPSStacking(), ft, obs)
ens = combine(ft, fitted)
model_ids(ens)

# output

1-element Vector{String}:
 "hub-ensemble"
```

## `distribution`

    distribution(f::Forecast) -> UnivariateDistribution

A discrete distribution with the mass of a univariate forecast: the draws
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

## `effective_num_models`

    effective_num_models(m) -> Float64 or DataFrame

The effective number of models in a weight vector: the participation ratio
``1 / \sum_i p_i^2`` of the normalised weights `p`. It is `1` when all weight
sits on one model and equals the model count `M` when the weights are equal, so
it reads as "how many models is this ensemble really using".

`m` may be a fitted method exposing [`weights`](@ref) (e.g.
[`FittedCRPSStacking`](@ref), [`FittedStacking`](@ref), [`FittedHedge`](@ref);
[`FittedPartialPooling`](@ref) uses its pooled global vector), an
[`EnsembleWeights`](@ref), a weights `DataFrame`, or a raw weight vector. For
per-quantile weights it returns a `DataFrame` (`output_type_id`,
`effective_num_models`) — one value per quantile level; otherwise a scalar.

# Example

```jldoctest
using ForecastEnsembles
effective_num_models([0.6, 0.3, 0.1])

# output

2.1739130434782603
```

## `filter_models`

    filter_models(pred, fs::ForecastSet) -> ForecastSet

The forecasts of `fs` whose model name satisfies `pred`.

# Arguments

- `pred`: a function of the model name returning a `Bool`.
- `fs`: a [`ForecastSet`](@ref).

# Examples

```julia
filter_models(==("model"), fs)
```

## `filter_tasks`

    filter_tasks(pred, fs::ForecastSet) -> ForecastSet

The forecasts of `fs` whose target identifiers (a `NamedTuple`) satisfy `pred`.

# Arguments

- `pred`: a function of the target identifiers returning a `Bool`.
- `fs`: a [`ForecastSet`](@ref).

# Examples

```julia
filter_tasks(ids -> ids.location == "A", fs)
```

## `fit`

    fit(m::QRA, training::ForecastTable, observations::AbstractDataFrame) -> FittedQRA

Estimate quantile regression weights from a training set of forecasts paired
with observed values.

`observations` must contain the task-id columns of `training` plus a column
named `:observed` with the realised value.

Mirrors the core of `qrensemble::qra`: per group (and per quantile level if
`per_quantile_weights = true`), solve a quantile regression LP with the
component forecasts as predictors. `enforce_normalisation = true` constrains
the coefficients to lie on the simplex (non-negative, sum to one); `noncross`
adds across-quantile monotonicity constraints when `per_quantile_weights = true`.

# Arguments
- `m`: a `QRA` configuration specifying grouping, per-quantile weighting,
  intercept, normalisation and non-crossing options.
- `training`: a `ForecastTable` of quantile forecasts to fit weights from.
- `observations`: a `DataFrame` containing the task-id columns of `training`
  plus an `:observed` column with the realised value.

# Examples
```jldoctest
using ForecastEnsembles, DataFrames, Random, Distributions
rng = MersenneTwister(1)
n = 60; levels = [0.1, 0.5, 0.9]
y = randn(rng, n)
rows = DataFrame[]
for (mid, pred) in (("m1", y .+ 0.3 .* randn(rng, n)), ("m2", y .+ randn(rng, n)))
    for τ in levels
        push!(rows, DataFrame(model_id = mid, output_type = "quantile",
            output_type_id = τ, t = 1:n, value = pred .+ quantile(Normal(), τ)))
    end
end
train = ForecastTable(reduce(vcat, rows); task_id_cols = [:t])
obs = DataFrame(t = 1:n, observed = y)
fitted = fit(QRA(; enforce_normalisation = true, intercept = false), train, obs)
round.(DataFrame(weights(fitted)).weight; digits = 2)

# output

2-element Vector{Float64}:
 0.95
 0.05
```

    fit(m::CRPSStacking, training::ForecastTable, observations::AbstractDataFrame) -> FittedCRPSStacking

Estimate ensemble weights by minimising mean CRPS of the weighted mixture
distribution against `:observed` values in `observations`. Expects
`output_type = :sample` for `training`.

The optimisation is performed in softmax space (so weights are unconstrained
during search and projected to the simplex). The per-task CRPS for a mixture
F = Σᵢ wᵢ Fᵢ is computed in closed form from the empirical-sample formulation:

    CRPS_t(w) = Σᵢ wᵢ aᵢᵗ − ½ Σᵢⱼ wᵢ wⱼ Bᵢⱼᵗ

with `aᵢᵗ = mean(|Xᵢₖ − yₜ|)`, `Bᵢⱼᵗ = mean(|Xᵢₖ − Xⱼₗ|)` for i ≠ j, and the
within-model term `Bᵢᵢᵗ` averaged over distinct sample pairs k ≠ l only (the
k = l pairs are identically zero and would bias the diagonal downward by
O(1/K) otherwise).

The objective is a concave quadratic in w minimised over the simplex, so the
optimum can sit at a vertex (all weight on one model). A single L-BFGS run
from uniform weights can stall in nearly flat landscapes, so the optimiser is
restarted from each vertex-leaning start as well and the best minimum is kept.

`m.dirichlet_alpha` adds a Dirichlet(α, …, α) log-prior penalty,
`−((α−1)/T) Σᵢ log wᵢ`, matching the scale of the mean per-task CRPS. With
`α = 1` the penalty vanishes exactly; the default 1.001 is a weak
regularisation that keeps the optimum off the simplex boundary (and matches
`lopensemble`'s default).

Per-task weights (recency weighting via `lambda`/`time_col`, or arbitrary
weights via `task_weights`) reweight the task-mean objective; see
[`CRPSStacking`](@ref) for the options. The Dirichlet prior scale uses the
effective sample size of the weights.

## `model_ids`

    model_ids(ft::ForecastTable) -> Vector

The distinct model identifiers present in `ft`, taken from its model-id column.

# Arguments

- `ft`: a [`ForecastTable`](@ref).

# Example

```jldoctest
using ForecastEnsembles, DataFrames
df = DataFrame(
    location = "A", horizon = 1,
    model_id = repeat(["m1", "m2", "m3"], inner = 2),
    output_type = "quantile",
    output_type_id = repeat([0.25, 0.75], 3),
    value = [1.0, 3.0, 2.0, 4.0, 0.5, 2.5]
)
ft = ForecastTable(df; task_id_cols = [:location, :horizon])
model_ids(ft)

# output

3-element Vector{String}:
 "m1"
 "m2"
 "m3"
```

## `models`

    models(fs::ForecastSet) -> Vector{String}

The distinct model names in `fs`, in order of first registration.

# Arguments

- `fs`: a [`ForecastSet`](@ref).

# Examples

```julia
models(fs)
```

## `n_dims`

    n_dims(f::Forecast) -> Int

The number of dimensions of the forecast: the sample matrix width for a
[`SampleForecast`](@ref), one for every other type.

# Arguments

- `f`: a [`Forecast`](@ref).

# Examples

```julia
n_dims(SampleForecast([1.0 2.0; 3.0 4.0]))  # 2
```

## `output_type`

    output_type(ft::ForecastTable) -> Symbol

The single output_type present in `ft`. Throws if the table mixes output types,
since most ensemble methods are defined on a single type at a time.

# Arguments

- `ft`: a [`ForecastTable`](@ref).

# Examples

```jldoctest
using ForecastEnsembles, DataFrames
df = DataFrame(
    location = "A", horizon = 1,
    model_id = repeat(["m1", "m2", "m3"], inner = 2),
    output_type = "quantile",
    output_type_id = repeat([0.25, 0.75], 3),
    value = [1.0, 3.0, 2.0, 4.0, 0.5, 2.5]
)
ft = ForecastTable(df; task_id_cols = [:location, :horizon])
output_type(ft)

# output

:quantile
```

## `quantiles`

    quantiles(f::Forecast, levels) -> Vector or Matrix

The quantiles of `f` at `levels`: a vector for a univariate forecast, a
`length(levels) × n_dims` matrix for a multivariate one. A
[`QuantileForecast`](@ref) holds only its own levels; `quantiles(f)` returns its
values.

# Arguments

- `f`: a [`Forecast`](@ref).
- `levels`: the quantile levels in `[0, 1]`.

# Examples

```julia
quantiles(SampleForecast([1.0, 2.0, 3.0]), [0.5])  # [2.0]
```

## `register!`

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

## `samples`

    samples(f::SampleForecast) -> Matrix

The `n_samples × n_dims` draws of `f`.

# Arguments

- `f`: a [`SampleForecast`](@ref).

# Examples

```julia
samples(SampleForecast([1.0, 2.0]))  # 2×1 matrix
```

## `targets`

    targets(fs::ForecastSet) -> Vector{ForecastTarget}

The distinct targets in `fs`, in order of first registration.

# Arguments

- `fs`: a [`ForecastSet`](@ref).

# Examples

```julia
targets(fs)
```

## `task_id_cols`

    task_id_cols(ft::ForecastTable) -> Vector{Symbol}

The task-id columns of `ft`, i.e. the columns that together identify a forecast
target (e.g. `:location`, `:horizon`, `:target_date`).

# Arguments

- `ft`: a [`ForecastTable`](@ref).

# Example

```jldoctest
using ForecastEnsembles, DataFrames
df = DataFrame(
    location = "A", horizon = 1,
    model_id = repeat(["m1", "m2", "m3"], inner = 2),
    output_type = "quantile",
    output_type_id = repeat([0.25, 0.75], 3),
    value = [1.0, 3.0, 2.0, 4.0, 0.5, 2.5]
)
ft = ForecastTable(df; task_id_cols = [:location, :horizon])
task_id_cols(ft)

# output

2-element Vector{Symbol}:
 :location
 :horizon
```

## `weight_stability`

    weight_stability(m::FittedHedge) -> DataFrame

How much each model's [`Hedge`](@ref) weight moved over the training run: the
total variation ``\sum_t |w_{t+1} - w_t|`` of every model's weight along the
fitted `trajectory`. A large value flags a model whose weight swung across the
history (regime change or noise); a small one flags a stable contribution.
Returns a `DataFrame` with columns `model_id` and `total_variation`.

Orders each model's rows by the fitted `time_col`. The trajectory may carry
extra columns, but it must hold exactly one weight per model per time step:
grouping is on `model_id` alone, so a second key such as a location would
interleave unrelated weight series.

# Example

```jldoctest
using ForecastEnsembles, DataFrames
trajectory = DataFrame(
    model_id = repeat(["m1", "m2"], inner = 2),
    weight = [0.5, 0.7, 0.5, 0.3],
    t = [1, 2, 1, 2]
)
fitted = FittedHedge(
    DataFrame(model_id = ["m1", "m2"], weight = [0.7, 0.3]), ["m1", "m2"],
    trajectory, :t)
weight_stability(fitted)

# output

2×2 DataFrame
 Row │ model_id  total_variation
     │ String    Float64
─────┼───────────────────────────
   1 │ m1                    0.2
   2 │ m2                    0.2
```

## `weights`

    weights(m) -> Union{DataFrame, Nothing}

Per-model weights estimated by a fitted method, as a `DataFrame` with
columns `:model_id` and `:weight`. Returns `nothing` when the fit does not
correspond to a single weight vector on the simplex (e.g. unconstrained
QRA, per-quantile QRA, QRA with a non-zero intercept).

When `weights(m) !== nothing`, `m` can be passed in place of an explicit
weights frame to any method that accepts one — for example
`MixtureEnsemble(weights = m)` or `QuantileEnsemble(:mean; weights = m)`. This is
the composition path between trained and untrained methods.

# Arguments
- `m`: a fitted method (such as [`FittedCRPSStacking`](@ref) or
  [`FittedQRA`](@ref)) from which per-model weights are extracted.

# Examples
```jldoctest
using ForecastEnsembles, DataFrames, Random
rng = MersenneTwister(1)
T = 20; K = 50
obs = DataFrame(t = 1:T, observed = randn(rng, T))
rows = DataFrame[]
for (mid, s) in (("m1", (y, r) -> y .+ randn(r, K)), ("m2", (y, r) -> 3 .* randn(r, K)))
    for t in 1:T
        push!(rows, DataFrame(model_id = mid, output_type = "sample",
            output_type_id = 1:K, t = t, value = s(obs.observed[t], rng)))
    end
end
ft = ForecastTable(reduce(vcat, rows); task_id_cols = [:t])
w = weights(fit(CRPSStacking(), ft, obs))
round.(DataFrame(w).weight; digits = 2)

# output

2-element Vector{Float64}:
 1.0
 0.0
```

    weights(m::FittedQRA) -> Union{DataFrame, Nothing}

Return the fitted weights as a `DataFrame`, or `nothing` if the fit shape
isn't a clean weight vector. Two shapes are produced:

- *Per-model* (cols `:model_id, :weight`) — when the fit is joint
  (`per_quantile_weights = false`), simplex (`enforce_normalisation = true`),
  no intercept. The same weights apply at every quantile level.
- *Per-quantile* (cols `:model_id, :output_type_id, :weight`) — when the
  fit is per-τ (`per_quantile_weights = true`), simplex, no intercept.
  Weights vary across quantile levels.

Returns `nothing` when the fit has an intercept, isn't simplex-constrained,
or has more than one task group (different groups give different fits and
the user has to disambiguate).
