"""
Uncertainty propagation helpers.
"""

"""
    uncertainty_metrics(stats)

Extract key scalar metrics from ensemble statistics.
"""
function uncertainty_metrics(stats)
    return (
        mean_of_mean = mean(stats.mean),
        max_std = maximum(stats.std),
        mean_std = mean(stats.std),
        integrated_variance = sum(stats.var)
    )
end
