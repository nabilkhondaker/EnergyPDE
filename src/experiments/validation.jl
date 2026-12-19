"""
Experiment 1: Analytical diffusion validation.
"""

function run_analytical_validation(; ns=[16,32,64,128], D=0.05, t_final=0.2, verbose=true)
    results = []
    for n in ns
        grid = create_grid_1d(1.0, n)
        u0 = initial_condition_sine(grid; amp=1.0)
        model = DiffusionModel(D)
        bc = DirichletBC(0.0)
        # CFL-based dt that keeps temporal error well below spatial error
        # for second-order spatial scheme + RK4
        dt = 0.1 * (grid.dx^2) / D
        # Cap number of steps for speed on very fine grids, but keep accuracy
        nsteps = ceil(Int, t_final / dt)
        if nsteps > 20000
            nsteps = 20000
            dt = t_final / nsteps
        end
        config = SolverConfig(method=:rk4, dt=dt, save_every=10^9)
        sol = solve_deterministic(model, grid, bc, u0, (0.0, t_final); config=config)
        u_num = sol.final
        u_ex = analytical_diffusion_1d(grid.x, t_final, D, grid.L)
        err = error_norms(u_num, u_ex, grid.dx)
        push!(results, (n=n, dx=grid.dx, L2=err.L2, Linf=err.Linf, dt=dt, nsteps=nsteps))
        if verbose
            println("n=$n  dx=$(round(grid.dx,digits=5))  L2=$(err.L2)  Linf=$(err.Linf)  steps=$nsteps")
        end
    end
    L2s = [r.L2 for r in results]
    orders = spatial_convergence_study(L2s, ns)
    if verbose
        println("Observed L2 orders: ", orders)
    end
    return (results=results, orders=orders)
end
