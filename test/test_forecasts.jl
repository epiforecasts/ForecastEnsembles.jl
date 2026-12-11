@testitem "Forecast accessors" begin
    using Distributions, Statistics

    s = SampleForecast([1.0, 2.0, 3.0, 4.0])
    @test n_dims(s) == 1
    @test samples(s) == reshape([1.0, 2.0, 3.0, 4.0], 4, 1)
    @test mean(s) == 2.5
    @test median(s) == 2.5
    @test var(s) ≈ var([1.0, 2.0, 3.0, 4.0])
    @test cdf(s, 2.0) == 0.5
    @test quantiles(s, [0.0, 1.0]) == [1.0, 4.0]
    @test distribution(s) isa UnivariateDistribution
    @test mean(distribution(s)) ≈ 2.5

    mv = SampleForecast([1.0 10.0; 2.0 20.0; 3.0 30.0])
    @test n_dims(mv) == 2
    @test mean(mv) == [2.0, 20.0]
    @test cdf(mv, 2.0) ≈ [2 / 3, 0.0]
    @test size(quantiles(mv, [0.5])) == (1, 2)
    @test_throws ArgumentError distribution(mv)

    q = QuantileForecast([0.25, 0.5, 0.75], [1.0, 2.0, 4.0])
    @test quantiles(q) == [1.0, 2.0, 4.0]
    @test quantiles(q, [0.75]) == [4.0]
    @test_throws ArgumentError quantiles(q, [0.1])
    @test sum(Distributions.probs(distribution(q))) ≈ 1
    @test cdf(q, 2.0) ≈ 0.625
    @test_throws ArgumentError QuantileForecast([0.5, 0.25], [1.0, 2.0])

    c = CDFForecast([0.0, 1.0, 2.0], [0.2, 0.5, 1.0])
    @test cdf(c, 1.5) == 0.5
    @test cdf(c, -1.0) == 0.0
    @test mean(c) ≈ 0.0 * 0.2 + 1.0 * 0.3 + 2.0 * 0.5
    @test_throws ArgumentError distribution(CDFForecast([0.0, 1.0], [0.2, 0.5]))

    p = PMFForecast([1, 2, 3], [0.2, 0.3, 0.5])
    @test mean(p) ≈ 2.3
    @test median(p) == 2
    @test_throws ArgumentError PMFForecast([1, 2], [0.5, 0.6])
    @test_throws ArgumentError distribution(PMFForecast(["a", "b"], [0.5, 0.5]))

    @test mean(MeanForecast(2.0)) == 2.0
    @test median(MedianForecast(3.0)) == 3.0
    @test n_dims(MeanForecast(2.0)) == 1
    @test_throws ArgumentError distribution(MeanForecast(2.0))
    @test_throws ArgumentError SampleForecast([1.0, NaN])
end

@testitem "ForecastSet" begin
    t1 = ForecastTarget(location = "A", horizon = 1)
    t2 = ForecastTarget(location = "B", horizon = 1)
    fs = ForecastSet()
    register!(fs, "m1", t1, MeanForecast(1.0))
    register!(fs, "m1", t2, MeanForecast(2.0))
    register!(fs, "m2", t1, MeanForecast(3.0))
    @test length(fs) == 3
    @test models(fs) == ["m1", "m2"]
    @test targets(fs) == [t1, t2]

    @test_throws ArgumentError register!(fs, "m1", t1, MeanForecast(9.0))
    @test_throws ArgumentError register!(
        fs, "m3", ForecastTarget(location = "A"), MeanForecast(1.0))

    @test length(filter_models(==("m1"), fs)) == 2
    @test length(filter_tasks(ids -> ids.location == "A", fs)) == 2
    @test length(filter_tasks(ids -> false, fs)) == 0

    a = filter_models(==("m1"), fs)
    b = filter_models(==("m2"), fs)
    merged = merge(a, b)
    @test length(merged) == 3
    @test models(merged) == ["m1", "m2"]
    @test length(a) == 2
    @test_throws ArgumentError merge(a, a)
end

@testitem "ForecastSet long-format round trip" begin
    using DataFrames, Random

    function random_table(rng, output_type)
        rows = DataFrame[]
        for m in ["m1", "m2", "m3"][1:rand(rng, 1:3)], loc in ["A", "B"][1:rand(rng, 1:2)],
            h in 1:rand(rng, 1:3)
            n = rand(rng, 1:6)
            if output_type == :quantile
                ids = sort(rand(rng, n))
                vals = sort(randn(rng, n))
            elseif output_type == :sample
                ids = collect(1:n)
                vals = randn(rng, n)
            elseif output_type == :cdf
                ids = sort(randn(rng, n))
                vals = sort(rand(rng, n))
            elseif output_type == :pmf
                ids = collect(1:n)
                vals = fill(1 / n, n)
            else
                ids = [missing]
                vals = randn(rng, 1)
            end
            push!(rows,
                DataFrame(model_id = m, location = loc, horizon = h,
                    output_type = output_type, output_type_id = ids, value = vals))
        end
        return reduce(vcat, rows)
    end

    rng = Xoshiro(1)
    for output_type in (:quantile, :sample, :cdf, :pmf, :mean, :median), _ in 1:20

        df = random_table(rng, output_type)
        out = DataFrame(ForecastSet(df))
        @test Set(names(out)) == Set(names(df))
        cols = sort(names(df))
        a = sort(select(df, cols), cols)
        b = sort(select(out, cols), cols)
        @test isequal(a, b)
    end

    # a table with several output types and shuffled rows
    parts = [random_table(rng, ot) for ot in (:quantile, :sample, :mean)]
    for p in parts
        p.model_id .= p.model_id .* string(p.output_type[1])
    end
    all_rows = reduce(vcat, parts)
    df = all_rows[shuffle(rng, 1:nrow(all_rows)), :]
    out = DataFrame(ForecastSet(df))
    cols = sort(names(df))
    @test isequal(sort(select(df, cols), cols), sort(select(out, cols), cols))

    # a multivariate forecast has no long format
    fs = ForecastSet()
    register!(fs, "m", ForecastTarget(t = 1), SampleForecast([1.0 2.0; 3.0 4.0]))
    @test_throws ArgumentError DataFrame(fs)

    # malformed tables
    good = DataFrame(model_id = "m", t = 1, output_type = :quantile,
        output_type_id = [0.25, 0.75], value = [1.0, 2.0])
    @test_throws ArgumentError ForecastSet(select(good, Not(:value)))
    @test_throws ArgumentError ForecastSet(vcat(good, good))
    @test_throws ArgumentError ForecastSet(transform(good, :output_type =>
        ByRow(_ -> "other") => :output_type))
    @test length(ForecastSet(transform(good, :output_type =>
        ByRow(string) => :output_type))) == 1
end
