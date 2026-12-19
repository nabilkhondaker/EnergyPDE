"""
Coupled PDE-ODE systems.

    ∂u/∂t = D ∇²u + R(u, z, s, d)
    dz/dt = G(z, ū, s, d)

where z is a global/regional aggregate state and ū is a spatial mean of u.
"""

struct CoupledPDEODEModel
    D::Float64
    γ::Float64          # recovery rate for u
    α::Float64          # coupling strength u -> z
    β::Float64          # coupling strength z -> u
    name::String
end

function CoupledPDEODEModel(D::Real; γ=0.1, α=0.5, β=0.2, name="coupled_pde_ode")
    CoupledPDEODEModel(Float64(D), Float64(γ), Float64(α), Float64(β), name)
end

"""
    spatial_mean(u, grid)

Compute spatial average (simple arithmetic mean on uniform grid).
"""
spatial_mean(u::AbstractVector, grid::SpatialGrid1D) = mean(u)
spatial_mean(u::AbstractMatrix, grid::SpatialGrid2D) = mean(u)

"""
    rhs_coupled_1d(du, dz, u, z, model, fd, s, d, t)

Right-hand side for the coupled system (1D).
"""
function rhs_coupled_1d!(du, u, z, model::CoupledPDEODEModel, fd::FiniteDifference1D,
                         s::AbstractVector, d::AbstractVector, t)
    # Diffusion + local recovery + coupling from global state
    apply_laplacian!(du, fd, u, model.D)
    @. du = du - model.γ * u + model.β * (z - u) + (s - d)
    return du
end

function global_rhs(z, u_mean, model::CoupledPDEODEModel, s_mean, d_mean)
    # Simple mean-reverting global state driven by average imbalance
    return -model.α * z + (s_mean - d_mean) + 0.1 * u_mean
end
