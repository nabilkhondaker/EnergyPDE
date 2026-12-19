"""
Deterministic time integrators for the energy-system PDEs.
"""

"""
    solve_deterministic(model, grid, bc, u0, tspan; config=SolverConfig(), s=nothing, d=nothing)

Solve a deterministic diffusion / reaction-diffusion problem on a 1D grid.
Returns (t, U) where U is a matrix with columns = solution snapshots.

Supported methods in config.method:
- :explicit_euler
- :rk4
- :implicit_euler  (unconditionally stable for linear diffusion; uses sparse LU)
"""
function solve_deterministic(model::Union{DiffusionModel,ReactionDiffusionModel},
                             grid::SpatialGrid1D,
                             bc::BoundaryCondition,
                             u0::AbstractVector,
                             tspan::Tuple{<:Real,<:Real};
                             config::SolverConfig=SolverConfig(),
                             s=nothing, d=nothing)
    fd = laplacian_1d(grid, bc)
    t0, tf = Float64(tspan[1]), Float64(tspan[2])
    dt = config.dt
    nsteps = max(1, ceil(Int, (tf - t0) / dt))
    # Adjust dt to land exactly on tf
    dt = (tf - t0) / nsteps
    nsave = div(nsteps, max(1, config.save_every)) + 1

    U = zeros(grid.n, nsave)
    t_out = zeros(nsave)
    u = copy(Float64.(u0))
    U[:,1] = u
    t_out[1] = t0

    s_vec = s === nothing ? zeros(grid.n) : (s isa AbstractVector ? Float64.(s) : Float64.(s(grid)))
    d_vec = d === nothing ? zeros(grid.n) : (d isa AbstractVector ? Float64.(d) : Float64.(d(grid)))

    save_idx = 2
    t = t0
    du = similar(u)

    # Pre-factor for implicit Euler on pure linear diffusion
    use_implicit = (config.method == :implicit_euler) && (model isa DiffusionModel)
    if use_implicit
        # (I - dt * D * A) u^{n+1} = u^n + dt * boundary_contrib
        # A already includes the discrete Laplacian (negative definite)
        n = grid.n
        Imat = sparse(I, n, n)
        M = Imat - (dt * model.D) * fd.A
        # For Dirichlet we still need to account for boundary contribution on RHS each step
        F = lu(M)
    end

    for step in 1:nsteps
        if use_implicit
            # RHS = u + dt * boundary forcing from Dirichlet
            rhs = copy(u)
            if fd.bc isa DirichletBC
                dx2 = grid.dx^2
                rhs[1]   += dt * model.D * fd.bc.left  / dx2
                rhs[end] += dt * model.D * fd.bc.right / dx2
            elseif fd.bc isa NeumannBC
                dx = grid.dx
                rhs[1]   += dt * model.D * (2.0 * fd.bc.left / dx)
                rhs[end] += dt * model.D * (-2.0 * fd.bc.right / dx)
            end
            u = F \ rhs
        else
            # Explicit RHS
            apply_laplacian!(du, fd, u, model.D)
            if model isa ReactionDiffusionModel
                R = reaction_term(model, u, s_vec, d_vec)
                du .+= R
            elseif model isa DiffusionModel
                for i in eachindex(u)
                    du[i] += model.source(grid.x[i], t, u[i])
                end
            end

            if config.method == :explicit_euler
                @. u = u + dt * du
            elseif config.method == :rk4
                k1 = copy(du)
                u2 = u .+ 0.5*dt .* k1
                apply_laplacian!(du, fd, u2, model.D)
                if model isa ReactionDiffusionModel
                    du .+= reaction_term(model, u2, s_vec, d_vec)
                end
                k2 = copy(du)
                u3 = u .+ 0.5*dt .* k2
                apply_laplacian!(du, fd, u3, model.D)
                if model isa ReactionDiffusionModel
                    du .+= reaction_term(model, u3, s_vec, d_vec)
                end
                k3 = copy(du)
                u4 = u .+ dt .* k3
                apply_laplacian!(du, fd, u4, model.D)
                if model isa ReactionDiffusionModel
                    du .+= reaction_term(model, u4, s_vec, d_vec)
                end
                k4 = copy(du)
                @. u = u + (dt/6) * (k1 + 2k2 + 2k3 + k4)
            else
                @. u = u + dt * du
            end
        end

        t += dt
        if (step % config.save_every == 0 || step == nsteps) && save_idx <= nsave
            U[:, save_idx] = u
            t_out[save_idx] = t
            save_idx += 1
        end
    end

    final_u = u
    n_saved = save_idx - 1
    return (t=t_out[1:n_saved], U=U[:,1:n_saved], final=final_u)
end

"""
    solve_deterministic_fv(...)

Finite-volume spatial operator + explicit/RK time integration.
"""
function solve_deterministic_fv(model::DiffusionModel,
                                grid::SpatialGrid1D,
                                bc::BoundaryCondition,
                                u0::AbstractVector,
                                tspan::Tuple{<:Real,<:Real};
                                config::SolverConfig=SolverConfig())
    fv = FiniteVolume1D(grid, bc)
    t0, tf = Float64(tspan[1]), Float64(tspan[2])
    dt = config.dt
    nsteps = max(1, ceil(Int, (tf - t0) / dt))
    dt = (tf - t0) / nsteps
    u = copy(Float64.(u0))
    du = similar(u)

    for step in 1:nsteps
        apply_fv_diffusion!(du, fv, u, model.D)
        if config.method == :rk4
            k1 = copy(du)
            u2 = u .+ 0.5*dt .* k1
            apply_fv_diffusion!(du, fv, u2, model.D)
            k2 = copy(du)
            u3 = u .+ 0.5*dt .* k2
            apply_fv_diffusion!(du, fv, u3, model.D)
            k3 = copy(du)
            u4 = u .+ dt .* k3
            apply_fv_diffusion!(du, fv, u4, model.D)
            k4 = copy(du)
            @. u = u + (dt/6)*(k1 + 2k2 + 2k3 + k4)
        else
            @. u = u + dt * du
        end
    end
    return (final=u,)
end
