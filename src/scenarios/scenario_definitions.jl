"""
Predefined synthetic energy-system scenarios.
"""

struct EnergyScenario
    name::String
    description::String
    grid_kwargs::Dict{Symbol,Any}
    model_kwargs::Dict{Symbol,Any}
    bc::BoundaryCondition
    tspan::Tuple{Float64,Float64}
    ic_fn::Function
    generation_fn::Function
    demand_fn::Function
    σ::Float64
    seed::Int
end

function create_scenario(name::Symbol; seed=42)
    if name == :stable
        return EnergyScenario(
            "stable",
            "Stable supply and demand with mild diffusion",
            Dict(:L=>1.0, :n=>64),
            Dict(:D=>0.01),
            DirichletBC(0.0),
            (0.0, 1.0),
            g -> initial_condition_sine(g; amp=0.5),
            g -> constant_generation(g, 0.1),
            g -> constant_demand(g, 0.1),
            0.0, seed
        )
    elseif name == :demand_surge
        return EnergyScenario(
            "demand_surge",
            "Sudden demand increase in the middle of the domain",
            Dict(:L=>1.0, :n=>64),
            Dict(:D=>0.02),
            NeumannBC(0.0),
            (0.0, 2.0),
            g -> initial_condition_gaussian(g; amp=0.2),
            g -> constant_generation(g, 0.15),
            g -> localized_demand(g; peak=0.4),
            0.05, seed
        )
    elseif name == :generation_drop
        return EnergyScenario(
            "generation_drop",
            "Spatially heterogeneous generation with a sudden reduction",
            Dict(:L=>1.0, :n=>80),
            Dict(:D=>0.015),
            DirichletBC(0.0),
            (0.0, 1.5),
            g -> initial_condition_sine(g; amp=0.3),
            g -> heterogeneous_generation(g; peak=0.5),
            g -> constant_demand(g, 0.2),
            0.08, seed
        )
    elseif name == :correlated_noise
        return EnergyScenario(
            "correlated_noise",
            "Spatially correlated stochastic forcing",
            Dict(:L=>1.0, :n=>48),
            Dict(:D=>0.01),
            PeriodicBC(),
            (0.0, 1.0),
            g -> initial_condition_gaussian(g; amp=0.4),
            g -> constant_generation(g, 0.0),
            g -> constant_demand(g, 0.0),
            0.1, seed
        )
    elseif name == :combined
        return EnergyScenario(
            "combined",
            "Combined heterogeneous generation, localized demand, and stochastic forcing",
            Dict(:L=>1.0, :n=>64),
            Dict(:D=>0.02),
            NeumannBC(0.0),
            (0.0, 2.0),
            g -> initial_condition_sine(g; amp=0.25),
            g -> heterogeneous_generation(g; peak=0.4),
            g -> localized_demand(g; peak=0.35),
            0.07, seed
        )
    else
        error("Unknown scenario: $name. Available: :stable, :demand_surge, :generation_drop, :correlated_noise, :combined")
    end
end

function list_scenarios()
    return [:stable, :demand_surge, :generation_drop, :correlated_noise, :combined]
end
