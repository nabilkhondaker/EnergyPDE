using Test
using EnergyPDE
using LinearAlgebra
using Statistics
using Random

@testset "EnergyPDE" begin

@testset "Spatial grids" begin
    g1 = create_grid_1d(1.0, 32)
    @test g1.n == 32
    @test length(g1.x) == 32
    @test g1.dx ≈ 1.0/33
    @test ndofs(g1) == 32

    g2 = create_grid_2d(1.0, 1.0, 16, 12)
    @test g2.nx == 16 && g2.ny == 12
    @test size(g2.X) == (12, 16)
end

@testset "Boundary conditions" begin
    @test DirichletBC(0.0) isa BoundaryCondition
    @test NeumannBC(1.0, -1.0) isa BoundaryCondition
    @test PeriodicBC() isa BoundaryCondition
end

@testset "Finite difference Laplacian" begin
    grid = create_grid_1d(1.0, 20)
    fd = laplacian_1d(grid, DirichletBC(0.0))
    @test size(fd.A) == (20, 20)
    # Constant field -> Laplacian ~ 0 (interior)
    u = ones(20)
    Lu = apply_laplacian(fd, u, 1.0)
    # With Dirichlet 0 the boundaries pull it down
    @test maximum(abs, Lu) > 0
end

@testset "Analytical diffusion accuracy" begin
    grid = create_grid_1d(1.0, 64)
    u0 = initial_condition_sine(grid)
    model = DiffusionModel(0.05)
    bc = DirichletBC(0.0)
    dt = 0.2 * grid.dx^2 / 0.05
    config = SolverConfig(method=:rk4, dt=dt)
    sol = solve_deterministic(model, grid, bc, u0, (0.0, 0.2); config=config)
    u_ex = analytical_diffusion_1d(grid.x, 0.2, 0.05, 1.0)
    err = l2_error(sol.final, u_ex, grid.dx)
    @test err < 1e-3   # should be quite accurate
end

@testset "Finite volume basic" begin
    grid = create_grid_1d(1.0, 32)
    fv = FiniteVolume1D(grid, DirichletBC(0.0))
    u = initial_condition_sine(grid)
    out = apply_fv_diffusion(fv, u, 0.1)
    @test length(out) == 32
    @test all(isfinite, out)
end

@testset "Reaction term" begin
    m = ReactionDiffusionModel(0.01; reaction_type=:linear_recovery, params=Dict(:γ=>0.2))
    r = reaction_term(m, 1.0, 0.1, 0.05)
    @test r ≈ -0.2*1.0 + 0.05
end

@testset "Stochastic solve reproducibility" begin
    grid = create_grid_1d(1.0, 24)
    u0 = initial_condition_gaussian(grid)
    model = StochasticDiffusionModel(0.02, 0.05)
    bc = NeumannBC(0.0)
    config = SolverConfig(dt=1e-3, method=:explicit_euler)
    s1 = solve_stochastic(model, grid, bc, u0, (0.0, 0.2); config=config, seed=42)
    s2 = solve_stochastic(model, grid, bc, u0, (0.0, 0.2); config=config, seed=42)
    @test s1.final ≈ s2.final
    s3 = solve_stochastic(model, grid, bc, u0, (0.0, 0.2); config=config, seed=43)
    @test !(s1.final ≈ s3.final)
end

@testset "Spatial covariance PD" begin
    grid = create_grid_1d(1.0, 16)
    C = spatial_covariance_matrix(grid, 0.2)
    @test all(isfinite, C)
    # eigenvalues should be non-negative
    ev = eigvals(Symmetric(C))
    @test minimum(real, ev) > -1e-8
end

@testset "Monte Carlo ensemble" begin
    grid = create_grid_1d(1.0, 16)
    u0 = ones(16) * 0.5
    model = StochasticDiffusionModel(0.01, 0.1)
    bc = PeriodicBC()
    config = SolverConfig(dt=2e-3)
    function one(rng)
        solve_stochastic(model, grid, bc, u0, (0.0, 0.1); config=config, seed=rand(rng,1:10^6)).final
    end
    ens = monte_carlo_ensemble(one, 8; seed=7)
    @test length(ens) == 8
    stats = ensemble_statistics(ens)
    @test size(stats.mean) == (16,)
    @test all(stats.std .>= 0)
end

@testset "Scenarios" begin
    for name in list_scenarios()
        sc = create_scenario(name)
        @test sc isa EnergyScenario
    end
    res = run_scenario(create_scenario(:stable); config=SolverConfig(dt=1e-3))
    @test haskey(res, :grid)
    @test is_stable(res.sol.final)
end

@testset "Diagnostics" begin
    a = [1.0, 2.0, 3.0]
    b = [1.1, 2.0, 2.9]
    @test max_error(a, b) ≈ 0.1
    @test observed_order(0.1, 0.025) ≈ 2.0 atol=0.01
    @test check_stability([1.0, 2.0]).stable
    @test !check_stability([1.0, NaN]).stable
end

@testset "Validation experiment" begin
    val = run_analytical_validation(ns=[16,32], verbose=false)
    @test length(val.results) == 2
    @test val.results[2].L2 < val.results[1].L2  # finer grid better
end


@testset "Finite-volume conservation" begin
    grid = create_grid_1d(1.0, 32)
    u = initial_condition_gaussian(grid; amp=1.0)
    fv = FiniteVolume1D(grid, NeumannBC(0.0))
    Lu = apply_fv_diffusion(fv, u, 0.1)
    # Discrete conservation: sum of fluxes should vanish
    @test abs(sum(Lu)) < 1e-12
end

end # top level
