"""
Spatial grid infrastructure for EnergyPDE.

Supports 1D (regional corridor) and 2D (regional surface) domains.
"""

"""
    SpatialGrid1D

One-dimensional uniform spatial grid representing a simplified regional corridor.

# Fields
- `x::Vector{Float64}`: Cell-centered coordinates
- `dx::Float64`: Grid spacing
- `L::Float64`: Domain length
- `n::Int`: Number of interior points
- `x_left::Float64`: Left boundary coordinate
- `x_right::Float64`: Right boundary coordinate
"""
struct SpatialGrid1D
    x::Vector{Float64}
    dx::Float64
    L::Float64
    n::Int
    x_left::Float64
    x_right::Float64
end

"""
    create_grid_1d(L::Real, n::Int; x_left::Real=0.0)

Create a uniform 1D grid on [x_left, x_left+L] with `n` interior points.
"""
function create_grid_1d(L::Real, n::Int; x_left::Real=0.0)
    n >= 2 || throw(ArgumentError("n must be >= 2"))
    L > 0 || throw(ArgumentError("L must be positive"))
    dx = L / (n + 1)
    x = [x_left + i * dx for i in 1:n]
    SpatialGrid1D(x, dx, Float64(L), n, Float64(x_left), Float64(x_left + L))
end

"""
    SpatialGrid2D

Two-dimensional uniform spatial grid representing a simplified regional energy-system surface.

# Fields
- `x::Vector{Float64}`, `y::Vector{Float64}`: 1D coordinate vectors
- `X::Matrix{Float64}`, `Y::Matrix{Float64}`: Meshgrid matrices
- `dx::Float64`, `dy::Float64`: Grid spacings
- `Lx::Float64`, `Ly::Float64`: Domain lengths
- `nx::Int`, `ny::Int`: Number of interior points in each direction
"""
struct SpatialGrid2D
    x::Vector{Float64}
    y::Vector{Float64}
    X::Matrix{Float64}
    Y::Matrix{Float64}
    dx::Float64
    dy::Float64
    Lx::Float64
    Ly::Float64
    nx::Int
    ny::Int
end

"""
    create_grid_2d(Lx::Real, Ly::Real, nx::Int, ny::Int; x_left=0.0, y_left=0.0)

Create a uniform 2D grid.
"""
function create_grid_2d(Lx::Real, Ly::Real, nx::Int, ny::Int; x_left=0.0, y_left=0.0)
    nx >= 2 && ny >= 2 || throw(ArgumentError("nx, ny must be >= 2"))
    dx = Lx / (nx + 1)
    dy = Ly / (ny + 1)
    x = [x_left + i * dx for i in 1:nx]
    y = [y_left + j * dy for j in 1:ny]
    X = [xi for yi in y, xi in x]  # size (ny, nx)
    Y = [yi for yi in y, xi in x]
    SpatialGrid2D(x, y, X, Y, dx, dy, Float64(Lx), Float64(Ly), nx, ny)
end

"""
    ndofs(g::SpatialGrid1D) = g.n
    ndofs(g::SpatialGrid2D) = g.nx * g.ny
"""
ndofs(g::SpatialGrid1D) = g.n
ndofs(g::SpatialGrid2D) = g.nx * g.ny

Base.length(g::SpatialGrid1D) = g.n
Base.size(g::SpatialGrid2D) = (g.ny, g.nx)
