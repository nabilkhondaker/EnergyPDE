"""
Pure diffusion models for the energy-system state field u(x,t).

Interpretation: u represents a normalized regional energy-system pressure
(or supply-demand imbalance deviation). Diffusion models spatial smoothing
and equalization of local imbalances across the corridor / surface.
"""

"""
    DiffusionModel

Deterministic diffusion:
    ∂u/∂t = D ∇²u + f(x,t)

where f is an optional source/sink.
"""
struct DiffusionModel
    D::Float64                          # diffusion coefficient
    source::Function                    # f(x, t, u) -> scalar or vector
    name::String
end

function DiffusionModel(D::Real; source=nothing, name="diffusion")
    src = source === nothing ? (x, t, u) -> 0.0 : source
    DiffusionModel(Float64(D), src, name)
end

"""
    analytical_diffusion_1d(x, t, D, L; modes=10, ic_amp=1.0)

Semi-analytical solution for 1D heat equation with homogeneous Dirichlet BCs
and initial condition u(x,0) = ic_amp * sin(π x / L).

Exact solution: u(x,t) = ic_amp * sin(π x / L) * exp(-D (π/L)² t)
"""
function analytical_diffusion_1d(x::AbstractVector, t::Real, D::Real, L::Real;
                                 ic_amp::Real=1.0)
    k = π / L
    return ic_amp .* sin.(k .* x) .* exp(-D * k^2 * t)
end

"""
    initial_condition_sine(grid::SpatialGrid1D; amp=1.0, mode=1)

Standard sine initial condition compatible with homogeneous Dirichlet.
"""
function initial_condition_sine(grid::SpatialGrid1D; amp=1.0, mode=1)
    k = mode * π / grid.L
    return amp .* sin.(k .* (grid.x .- grid.x_left))
end

function initial_condition_sine(grid::SpatialGrid2D; amp=1.0)
    kx = π / grid.Lx
    ky = π / grid.Ly
    return amp .* sin.(kx .* grid.X) .* sin.(ky .* grid.Y)
end

function initial_condition_gaussian(grid::SpatialGrid1D; amp=1.0, center=nothing, width=nothing)
    c = center === nothing ? (grid.x_left + grid.L/2) : center
    w = width === nothing ? grid.L/8 : width
    return amp .* exp.(-((grid.x .- c).^2) ./ (2*w^2))
end
