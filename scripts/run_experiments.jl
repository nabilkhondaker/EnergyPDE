#!/usr/bin/env julia
"""
Execute the core EnergyPDE experiment suite.
"""

using EnergyPDE

println("Starting EnergyPDE experiment suite...")
results = run_full_experiment_suite(verbose=true)
println("\nDone. Key validation L2 errors:")
for r in results.validation.results
    println("  n=$(r.n)  L2=$(r.L2)")
end
println("Observed orders: ", results.validation.orders)
