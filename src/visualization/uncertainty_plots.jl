"""
Uncertainty visualization data preparation.
"""

function prepare_ensemble_band(grid::SpatialGrid1D, stats)
    return (x=grid.x, mean=stats.mean, q05=stats.q05, q95=stats.q95, std=stats.std)
end
