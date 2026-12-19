"""
Spatial and temporal convergence experiments.
"""

function run_spatial_convergence(; ns=[20,40,80,160], D=0.02, t_final=0.5, verbose=true)
    return run_analytical_validation(ns=ns, D=D, t_final=t_final, verbose=verbose)
end

function run_temporal_convergence(; dts=[1e-2, 5e-3, 2.5e-3, 1.25e-3], n=64, D=0.05, t_final=0.2, verbose=true)
    grid = create_grid_1d(1.0, n)
    u0 = initial_condition_sine(grid)
    model = DiffusionModel(D)
    bc = DirichletBC(0.0)
    u_ex = analytical_diffusion_1d(grid.x, t_final, D, grid.L)
    results = []
    for dt in dts
        config = SolverConfig(method=:rk4, dt=dt, save_every=10^9)
        sol = solve_deterministic(model, grid, bc, u0, (0.0, t_final); config=config)
        err = error_norms(sol.final, u_ex, grid.dx)
        push!(results, (dt=dt, L2=err.L2, Linf=err.Linf))
        if verbose
            println("dt=$dt  L2=$(err.L2)")
        end
    end
    L2s = [r.L2 for r in results]
    orders = [observed_order(L2s[i], L2s[i+1]) for i in 1:length(L2s)-1]
    if verbose
        println("Observed temporal orders: ", orders)
    end
    return (results=results, orders=orders)
end

function run_fd_vs_fv(; n=64, D=0.05, t_final=0.3, verbose=true)
    grid = create_grid_1d(1.0, n)
    u0 = initial_condition_sine(grid)
    model = DiffusionModel(D)
    bc = DirichletBC(0.0)
    dt = t_final / 300
    config = SolverConfig(method=:rk4, dt=dt, save_every=10^9)

    sol_fd = solve_deterministic(model, grid, bc, u0, (0.0, t_final); config=config)
    sol_fv = solve_deterministic_fv(model, grid, bc, u0, (0.0, t_final); config=config)
    u_ex = analytical_diffusion_1d(grid.x, t_final, D, grid.L)

    err_fd = error_norms(sol_fd.final, u_ex, grid.dx)
    err_fv = error_norms(sol_fv.final, u_ex, grid.dx)

    # Conservation check under Neumann
    u_gauss = initial_condition_gaussian(grid; amp=1.0)
    fv_n = FiniteVolume1D(grid, NeumannBC(0.0))
    fd_n = laplacian_1d(grid, NeumannBC(0.0))
    mass_err_fv = abs(sum(apply_fv_diffusion(fv_n, u_gauss, D)) * grid.dx)
    mass_err_fd = abs(sum(apply_laplacian(fd_n, u_gauss, D)) * grid.dx)

    if verbose
        println("FD  L2=$(err_fd.L2)  Linf=$(err_fd.Linf)")
        println("FV  L2=$(err_fv.L2)  Linf=$(err_fv.Linf)")
        println("Mass leakage |∫Lu dx|  FD=$(mass_err_fd)  FV=$(mass_err_fv)")
        println("(FV is discretely conservative under Neumann; FD is not required to be.)")
    end
    return (fd=err_fd, fv=err_fv, mass_err_fd=mass_err_fd, mass_err_fv=mass_err_fv,
            u_fd=sol_fd.final, u_fv=sol_fv.final, u_ex=u_ex, grid=grid)
end
