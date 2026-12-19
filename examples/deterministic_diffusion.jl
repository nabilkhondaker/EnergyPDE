using EnergyPDE

grid = create_grid_1d(1.0, 64)
u0 = initial_condition_sine(grid; amp=1.0)
model = DiffusionModel(0.05)
bc = DirichletBC(0.0)
config = SolverConfig(method=:rk4, dt=1e-3)
sol = solve_deterministic(model, grid, bc, u0, (0.0, 0.5); config=config)
println("Final L2 norm: ", sqrt(sum(abs2, sol.final)*grid.dx))
u_ex = analytical_diffusion_1d(grid.x, 0.5, 0.05, 1.0)
println("Error vs analytical: ", l2_error(sol.final, u_ex, grid.dx))
