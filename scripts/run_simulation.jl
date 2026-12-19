#!/usr/bin/env julia
"""
Run a single EnergyPDE simulation (deterministic or stochastic).

Usage:
    julia --project=. scripts/run_simulation.jl [--scenario=stable] [--stochastic] [--n=64]
"""

using EnergyPDE
using Printf

function main()
    scenario_name = :stable
    n = 64
    stochastic = false
    seed = 42

    for arg in ARGS
        if startswith(arg, "--scenario=")
            scenario_name = Symbol(split(arg, "=")[2])
        elseif startswith(arg, "--n=")
            n = parse(Int, split(arg, "=")[2])
        elseif arg == "--stochastic"
            stochastic = true
        elseif startswith(arg, "--seed=")
            seed = parse(Int, split(arg, "=")[2])
        end
    end

    println("EnergyPDE simulation")
    println("  scenario : $scenario_name")
    println("  n        : $n")
    println("  stochastic: $stochastic")

    sc = create_scenario(scenario_name; seed=seed)
    # override n
    sc = EnergyScenario(sc.name, sc.description, Dict(:L=>1.0, :n=>n),
                        sc.model_kwargs, sc.bc, sc.tspan, sc.ic_fn,
                        sc.generation_fn, sc.demand_fn,
                        stochastic ? max(sc.σ, 0.05) : 0.0, seed)

    config = SolverConfig(dt=5e-4, method=:rk4)
    res = run_scenario(sc; config=config)
    u = res.sol.final
    println(@sprintf("  final mean(u) = %.6f", mean(u)))
    println(@sprintf("  final max|u|  = %.6f", maximum(abs, u)))
    st = check_stability(u)
    println("  stability : $(st.stable) ($(st.reason))")
end

main()
