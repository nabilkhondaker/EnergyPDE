"""
Boundary condition types for EnergyPDE.

Interpretations in the energy-system abstraction:
- Dirichlet: Fixed energy-state value at boundary (e.g., strong external coupling or fixed regional condition)
- Neumann: Specified flux of the state variable (e.g., controlled exchange with neighboring regions)
- Periodic: Domain wraps around (simplified closed regional loop)
"""

abstract type BoundaryCondition end

"""
    DirichletBC(left_value, right_value)
    DirichletBC(value)  # same value both sides
"""
struct DirichletBC <: BoundaryCondition
    left::Float64
    right::Float64
end
DirichletBC(v::Real) = DirichletBC(Float64(v), Float64(v))
DirichletBC(l::Real, r::Real) = DirichletBC(Float64(l), Float64(r))

"""
    NeumannBC(left_flux, right_flux)
"""
struct NeumannBC <: BoundaryCondition
    left::Float64
    right::Float64
end
NeumannBC(v::Real) = NeumannBC(Float64(v), Float64(v))
NeumannBC(l::Real, r::Real) = NeumannBC(Float64(l), Float64(r))

"""
    PeriodicBC()
"""
struct PeriodicBC <: BoundaryCondition end

# 2D variants (same on all sides for simplicity, or per-edge)
struct DirichletBC2D <: BoundaryCondition
    value::Float64
end
struct NeumannBC2D <: BoundaryCondition
    value::Float64
end
struct PeriodicBC2D <: BoundaryCondition end
