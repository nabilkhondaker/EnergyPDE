"""
Stochastic experiments: ensemble, correlation, Monte Carlo convergence.
"""

function run_stochastic_comparison(; n=48, D=0.02, σ=0.08, t_final=0.5, n_ens=30, seed=123, verbose=true)
    grid = create_grid_1d(1.0, n)
    u0 = initial_condition_gaussian(grid; amp=0.5)
    bc = NeumannBC(0.0)
    model_det = DiffusionModel(D)
    model_stoch = StochasticDiffusionModel(D, σ; noise_type=:additive)
    config = SolverConfig(method=:explicit_euler, dt=1e-3, save_every=10^9)

    # Deterministic
    sol_det = solve_deterministic(model_det, grid, bc, u0, (0.0, t_final); config=config)

    # Ensemble
    function one_run(rng)
        # re-seed internally via solve
        s = solve_stochastic(model_stoch, grid, bc, u0, (0.0, t_final);
                             config=config, seed=rand(rng, 1:10^9))
        return s.final
    end
    ens = monte_carlo_ensemble(one_run, n_ens; seed=seed)
    stats = ensemble_statistics(ens)

    if verbose
        println("Deterministic mean |u| = ", mean(abs, sol_det.final))
        println("Ensemble mean of mean(u) = ", mean(stats.mean))
        println("Max spatial std = ", maximum(stats.std))
    end
    return (det=sol_det.final, stats=stats, grid=grid)
end

function run_monte_carlo_convergence(; n_ens_list=[5,10,20,40], n=32, D=0.02, σ=0.1, t_final=0.4, seed=99, verbose=true)
    grid = create_grid_1d(1.0, n)
    u0 = initial_condition_sine(grid; amp=0.4)
    bc = DirichletBC(0.0)
    model = StochasticDiffusionModel(D, σ)
    config = SolverConfig(dt=2e-3, method=:explicit_euler)

    means = []
    for n_ens in n_ens_list
        function one_run(rng)
            s = solve_stochastic(model, grid, bc, u0, (0.0, t_final); config=config, seed=rand(rng,1:10^8))
            return s.final
        end
        ens = monte_carlo_ensemble(one_run, n_ens; seed=seed)
        stats = ensemble_statistics(ens)
        push!(means, mean(stats.mean))
        if verbose
            println("n_ens=$n_ens  mean_of_mean=$(mean(stats.mean))  max_std=$(maximum(stats.std))")
        end
    end
    return (n_ens_list=n_ens_list, means=means)
end

function run_boundary_sensitivity(; n=64, D=0.03, t_final=0.4, verbose=true)
    grid = create_grid_1d(1.0, n)
    u0 = initial_condition_gaussian(grid; amp=1.0)
    model = DiffusionModel(D)
    config = SolverConfig(dt=5e-4, method=:rk4)

    results = Dict()
    for (label, bc) in [("Dirichlet", DirichletBC(0.0)),
                        ("Neumann", NeumannBC(0.0)),
                        ("Periodic", PeriodicBC())]
        sol = solve_deterministic(model, grid, bc, u0, (0.0, t_final); config=config)
        results[label] = sol.final
        if verbose
            println("$label: mean=$(mean(sol.final))  max=$(maximum(abs, sol.final))")
        end
    end
    return results
end
