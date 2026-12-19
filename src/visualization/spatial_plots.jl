"""
Spatial plotting utilities.

Note: Actual figure generation requires CairoMakie to be available.
These functions return data suitable for plotting or call Makie when loaded.
"""

function prepare_1d_plot_data(grid::SpatialGrid1D, u::AbstractVector)
    return (x=grid.x, u=u)
end

function prepare_heatmap_data(grid::SpatialGrid2D, u::AbstractMatrix)
    return (x=grid.x, y=grid.y, u=u)
end
