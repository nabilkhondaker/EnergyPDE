"""
    EnergyPDE

A scientific-computing framework for investigating stochastic partial differential
equations governing the spatial and temporal evolution of simplified energy-system
conditions under uncertain supply, demand, generation, and infrastructure constraints.

The central research question is:

> How can stochastic partial differential equations represent the spatial and temporal
> evolution of energy-market conditions under uncertain supply, demand, and
> infrastructure constraints?

Author: Nabil Khondaker
"""
module EnergyPDE

using LinearAlgebra
using SparseArrays
using Statistics
using Random

# Core spatial infrastructure
include("discretization/spatial_grids.jl")
include("discretization/boundary_conditions.jl")
include("discretization/finite_difference.jl")
include("discretization/finite_volume.jl")

# Mathematical models
include("models/diffusion.jl")
include("models/reaction_diffusion.jl")
include("models/advection_diffusion.jl")
include("models/coupled_systems.jl")
include("models/stochastic_pde.jl")

# Stochastic forcing
include("stochastic/forcing.jl")
include("stochastic/spatial_correlation.jl")
include("stochastic/monte_carlo.jl")
include("stochastic/uncertainty.jl")

# Scenarios
include("scenarios/generation.jl")
include("scenarios/demand.jl")
include("scenarios/scenario_definitions.jl")

# Solvers
include("solvers/solver_configuration.jl")
include("solvers/deterministic.jl")
include("solvers/stochastic.jl")

# Diagnostics
include("diagnostics/accuracy.jl")
include("diagnostics/convergence.jl")
include("diagnostics/stability.jl")
include("diagnostics/performance.jl")

# Visualization (optional, soft dependency on CairoMakie)
include("visualization/spatial_plots.jl")
include("visualization/uncertainty_plots.jl")
include("visualization/diagnostics_plots.jl")

# Experiments
include("experiments/validation.jl")
include("experiments/convergence.jl")
include("experiments/stochastic_analysis.jl")
include("experiments/scenario_comparison.jl")

# Public API
export
    # Grids
    SpatialGrid1D, SpatialGrid2D, create_grid_1d, create_grid_2d, ndofs,
    # Boundary conditions
    DirichletBC, NeumannBC, PeriodicBC, BoundaryCondition,
    DirichletBC2D, NeumannBC2D, PeriodicBC2D,
    # Discretization
    FiniteDifference1D, FiniteDifference2D, FiniteVolume1D,
    laplacian_1d, laplacian_2d, gradient_1d, apply_laplacian, apply_laplacian_2d,
    apply_fv_diffusion,
    # Models
    DiffusionModel, ReactionDiffusionModel, AdvectionDiffusionModel,
    CoupledPDEODEModel, StochasticDiffusionModel,
    analytical_diffusion_1d, initial_condition_sine, initial_condition_gaussian,
    reaction_term,
    # Forcing
    AdditiveNoise, MultiplicativeNoise, SpatiallyCorrelatedNoise,
    generate_noise_field, spatial_covariance_matrix,
    # Solvers
    solve_deterministic, solve_deterministic_fv, solve_stochastic, SolverConfig,
    # Monte Carlo
    monte_carlo_ensemble, ensemble_statistics,
    # Scenarios
    EnergyScenario, create_scenario, list_scenarios, run_scenario,
    # Diagnostics
    absolute_error, relative_error, l2_error, max_error, error_norms,
    observed_order, check_stability, is_stable, runtime_stats,
    # Experiments
    run_analytical_validation, run_spatial_convergence, run_temporal_convergence,
    run_fd_vs_fv, run_boundary_sensitivity, run_stochastic_comparison,
    run_monte_carlo_convergence, run_full_experiment_suite

end # module
