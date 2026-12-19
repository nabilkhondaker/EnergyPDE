"""
Scenario comparison and full experiment suite driver.
"""

function run_full_experiment_suite(; verbose=true)
    println("="^60)
    println("EnergyPDE — Full Experiment Suite")
    println("="^60)

    println("\n>>> Experiment 1/3: Analytical diffusion validation")
    val = run_analytical_validation(verbose=verbose)

    println("\n>>> Experiment 2/3: Finite-difference vs Finite-volume")
    fdfv = run_fd_vs_fv(verbose=verbose)

    println("\n>>> Experiment 3/3: Stochastic ensemble comparison")
    stoch = run_stochastic_comparison(n_ens=20, verbose=verbose)

    println("\n>>> Boundary-condition sensitivity")
    bcs = run_boundary_sensitivity(verbose=verbose)

    println("\n>>> Monte Carlo convergence")
    mc = run_monte_carlo_convergence(verbose=verbose)

    println("\n" * "="^60)
    println("Suite completed.")
    return (validation=val, fd_vs_fv=fdfv, stochastic=stoch, boundaries=bcs, montecarlo=mc)
end
