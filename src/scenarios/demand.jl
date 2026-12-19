"""
Demand-related scenario inputs (synthetic).
"""

function constant_demand(grid::SpatialGrid1D, value::Real=0.0)
    return fill(Float64(value), grid.n)
end

function localized_demand(grid::SpatialGrid1D; peak=0.6, center=nothing, width=nothing)
    c = center === nothing ? grid.x_left + 0.7*grid.L : center
    w = width === nothing ? grid.L/5 : width
    return peak .* exp.(-((grid.x .- c).^2) ./ (2*w^2))
end

function demand_surge(base::AbstractVector, t::Real; t_event=0.3, magnitude=0.5, duration=0.3)
    if t < t_event
        return base
    elseif t < t_event + duration
        factor = 1.0 + magnitude * (t - t_event) / duration
        return factor .* base
    else
        return (1.0 + magnitude) .* base
    end
end
