"""
Finite-volume discretization for conservation-oriented 1D problems.

Cell-centered states, numerical fluxes, conservative updates.
"""

struct FiniteVolume1D
    grid::SpatialGrid1D
    bc::BoundaryCondition
    faces::Vector{Float64}
end

function FiniteVolume1D(grid::SpatialGrid1D, bc::BoundaryCondition=NeumannBC(0.0))
    faces = [grid.x_left + i * grid.dx for i in 0:(grid.n+1)]
    FiniteVolume1D(grid, bc, faces)
end

"""
    diffusion_fluxes(u, D, dx, bc)

Compute numerical diffusion fluxes at cell faces.
For Dirichlet the boundary is at half-cell distance (dx/2) from the first/last center.
"""
function diffusion_fluxes(u::AbstractVector, D::Real, dx::Real, bc::BoundaryCondition)
    n = length(u)
    F = zeros(n + 1)
    # Interior faces (distance dx between centers)
    for i in 1:n-1
        F[i+1] = -D * (u[i+1] - u[i]) / dx
    end
    # Boundary faces
    if bc isa DirichletBC
        # Distance from cell center to boundary is dx/2
        F[1]   = -D * (u[1] - bc.left) / (dx/2)
        F[n+1] = -D * (bc.right - u[n]) / (dx/2)
    elseif bc isa NeumannBC
        F[1] = bc.left
        F[n+1] = bc.right
    elseif bc isa PeriodicBC
        F[1] = -D * (u[1] - u[n]) / dx
        F[n+1] = F[1]
    end
    return F
end

function apply_fv_diffusion!(out::AbstractVector, fv::FiniteVolume1D, u::AbstractVector, D::Real=1.0)
    F = diffusion_fluxes(u, D, fv.grid.dx, fv.bc)
    dx = fv.grid.dx
    n = length(u)
    for i in 1:n
        out[i] = -(F[i+1] - F[i]) / dx
    end
    return out
end

function apply_fv_diffusion(fv::FiniteVolume1D, u::AbstractVector, D::Real=1.0)
    out = similar(u)
    apply_fv_diffusion!(out, fv, u, D)
    return out
end
