"""
Monte Carlo ensemble utilities.
"""

"""
    monte_carlo_ensemble(solve_fn, n_ens::Int; seed=42)

Run `n_ens` independent realizations of `solve_fn(rng)` and collect results.
`solve_fn` should accept an AbstractRNG and return a solution vector/matrix.
"""
function monte_carlo_ensemble(solve_fn, n_ens::Int; seed::Int=42)
    results = Vector{Any}(undef, n_ens)
    for i in 1:n_ens
        rng = MersenneTwister(seed + i - 1)
        results[i] = solve_fn(rng)
    end
    return results
end

"""
    ensemble_statistics(ensemble::Vector)

Compute mean, variance, std, and selected quantiles across the ensemble.
Assumes each element is an AbstractArray of the same size.
"""
function ensemble_statistics(ensemble::Vector)
    n = length(ensemble)
    n >= 1 || error("Empty ensemble")
    # Stack
    sample = ensemble[1]
    dims = size(sample)
    stacked = zeros(dims..., n)
    for (k, sol) in enumerate(ensemble)
        stacked[ntuple(_->:, length(dims))..., k] .= sol
    end
    μ = mean(stacked; dims=length(dims)+1)
    μ = dropdims(μ; dims=length(dims)+1)
    σ2 = var(stacked; dims=length(dims)+1, corrected=true)
    σ2 = dropdims(σ2; dims=length(dims)+1)
    σ = sqrt.(σ2)
    # Simple quantiles via sorting (for moderate n)
    q05 = similar(μ)
    q95 = similar(μ)
    if length(dims) == 1
        for i in 1:dims[1]
            vals = sort([ensemble[k][i] for k in 1:n])
            q05[i] = vals[max(1, round(Int, 0.05*n))]
            q95[i] = vals[min(n, round(Int, 0.95*n))]
        end
    else
        # flatten for simplicity
        q05 .= μ .- 1.645 .* σ   # approx normal
        q95 .= μ .+ 1.645 .* σ
    end
    return (mean=μ, var=σ2, std=σ, q05=q05, q95=q95, n=n)
end
