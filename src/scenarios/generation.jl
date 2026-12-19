"""
Generation-related scenario inputs (synthetic).
"""

"""
    constant_generation(grid, value=0.0)

Spatially uniform constant generation contribution.
"""
function constant_generation(grid::SpatialGrid1D, value::Real=0.0)
    return fill(Float64(value), grid.n)
end

"""
    heterogeneous_generation(grid; peak=0.5, center=nothing, width=nothing)

Spatially localized generation availability (Gaussian bump).
"""
function heterogeneous_generation(grid::SpatialGrid1D; peak=0.5, center=nothing, width=nothing)
    c = center === nothing ? grid.x_left + 0.3*grid.L : center
    w = width === nothing ? grid.L/6 : width
    return peak .* exp.(-((grid.x .- c).^2) ./ (2*w^2))
end

"""
    generation_reduction(grid, t; t_event=0.5, magnitude=0.4, duration=0.2)

Time-dependent generation drop after an event time.
"""
function generation_reduction(base::AbstractVector, t::Real; t_event=0.5, magnitude=0.4, duration=0.2)
    if t < t_event
        return base
    elseif t < t_event + duration
        factor = 1.0 - magnitude * (t - t_event) / duration
        return factor .* base
    else
        return (1.0 - magnitude) .* base
    end
end
