"""
Advection-diffusion models.

    ∂u/∂t + ∇·(v u) = ∇·(D ∇u) + f

The velocity field v is an abstract spatial transport / coupling field.
It is NOT interpreted as electrical power flow.
"""

struct AdvectionDiffusionModel
    D::Float64
    velocity::Function   # v(x, t) -> scalar (1D) or (vx,vy)
    source::Function
    name::String
end

function AdvectionDiffusionModel(D::Real; velocity=nothing, source=nothing, name="advection_diffusion")
    vel = velocity === nothing ? (x, t) -> 0.0 : velocity
    src = source === nothing ? (x, t, u) -> 0.0 : source
    AdvectionDiffusionModel(Float64(D), vel, src, name)
end

"""
    apply_advection_1d!(out, u, v, dx)

Upwind or central advection term -∂(v u)/∂x.
"""
function apply_advection_1d!(out::AbstractVector, u::AbstractVector, v::AbstractVector, dx::Real)
    n = length(u)
    # Central difference for smooth regimes
    for i in 2:n-1
        flux_right = 0.5 * (v[i] * u[i] + v[i+1] * u[i+1])
        flux_left  = 0.5 * (v[i-1] * u[i-1] + v[i] * u[i])
        out[i] = -(flux_right - flux_left) / dx
    end
    # Simple one-sided at ends
    out[1] = -(v[1]*u[1] - 0.0) / dx   # assume left boundary flux 0 for simplicity
    out[n] = -(0.0 - v[n]*u[n]) / dx
    return out
end
