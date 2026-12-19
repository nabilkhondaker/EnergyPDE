"""
Stochastic time integrators (Euler-Maruyama / Milstein style).
"""

"""
    solve_stochastic(model::StochasticDiffusionModel, grid, bc, u0, tspan;
                     config=SolverConfig(), noise=nothing, seed=42)

Euler-Maruyama integration of the SPDE under Itô interpretation.
"""
function solve_stochastic(model::StochasticDiffusionModel,
                          grid::SpatialGrid1D,
                          bc::BoundaryCondition,
                          u0::AbstractVector,
                          tspan::Tuple{<:Real,<:Real};
                          config::SolverConfig=SolverConfig(),
                          noise::Union{Nothing,NoiseModel}=nothing,
                          seed::Int=42,
                          s=nothing, d=nothing)
    fd = laplacian_1d(grid, bc)
    rng = MersenneTwister(seed)
    t0, tf = Float64(tspan[1]), Float64(tspan[2])
    dt = config.dt
    sqrt_dt = sqrt(dt)
    nsteps = ceil(Int, (tf - t0) / dt)

    u = copy(u0)
    du = similar(u)
    s_vec = s === nothing ? zeros(grid.n) : s
    d_vec = d === nothing ? zeros(grid.n) : d

    # Precompute correlation if needed
    if noise isa SpatiallyCorrelatedNoise && noise.cov_matrix === nothing
        C = spatial_covariance_matrix(grid, noise.correlation_length)
        noise = SpatiallyCorrelatedNoise(noise.σ, noise.correlation_length, C)
    end

    for step in 1:nsteps
        # Drift
        apply_laplacian!(du, fd, u, model.D)
        if model.reaction !== nothing
            du .+= reaction_term(model.reaction, u, s_vec, d_vec)
        end

        # Diffusion (noise)
        if noise !== nothing
            ξ = generate_noise_field(noise, grid, rng)
        else
            ξ = model.σ .* randn(rng, grid.n)
        end

        if model.noise_type == :multiplicative
            ξ .*= abs.(u)
        end

        @. u = u + dt * du + sqrt_dt * ξ
    end

    return (final=u, seed=seed)
end

"""
    run_scenario(scenario::EnergyScenario; config=SolverConfig())

High-level driver that builds the grid, IC, and runs either deterministic or stochastic solve.
"""
function run_scenario(scenario::EnergyScenario; config::SolverConfig=SolverConfig(dt=5e-4))
    gkw = scenario.grid_kwargs
    grid = create_grid_1d(gkw[:L], gkw[:n])
    u0 = scenario.ic_fn(grid)
    gen = scenario.generation_fn(grid)
    dem = scenario.demand_fn(grid)

    if scenario.σ > 0
        model = StochasticDiffusionModel(scenario.model_kwargs[:D], scenario.σ;
                                         noise_type=:additive)
        noise = SpatiallyCorrelatedNoise(scenario.σ, 0.15)
        sol = solve_stochastic(model, grid, scenario.bc, u0, scenario.tspan;
                               config=config, noise=noise, seed=scenario.seed,
                               s=gen, d=dem)
    else
        model = DiffusionModel(scenario.model_kwargs[:D])
        sol = solve_deterministic(model, grid, scenario.bc, u0, scenario.tspan;
                                  config=config, s=gen, d=dem)
    end
    return (grid=grid, sol=sol, scenario=scenario)
end
