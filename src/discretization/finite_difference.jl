"""
Finite-difference spatial discretizations for 1D and 2D.

Central differences for second derivatives (Laplacian) and first derivatives.
"""

"""
    FiniteDifference1D

Holds the discrete Laplacian operator (sparse matrix) and related data for a 1D grid
under a given boundary condition.
"""
struct FiniteDifference1D
    grid::SpatialGrid1D
    bc::BoundaryCondition
    A::SparseMatrixCSC{Float64,Int}  # discrete Laplacian (or diffusion operator without D)
    # For Dirichlet, interior operator; ghost points handled via RHS
end

"""
    laplacian_1d(grid::SpatialGrid1D, bc::BoundaryCondition)

Construct the discrete Laplacian matrix (second derivative approximation)
using second-order central differences.

For Dirichlet: returns matrix acting on interior points; boundary contributions
go into the RHS vector.
For Neumann / Periodic: matrix includes boundary modifications.
"""
function laplacian_1d(grid::SpatialGrid1D, bc::BoundaryCondition)
    n = grid.n
    dx = grid.dx
    dx2 = dx * dx
    I = Int[]
    J = Int[]
    V = Float64[]

    if bc isa DirichletBC
        # Interior stencil only
        for i in 1:n
            # u_{i-1} - 2u_i + u_{i+1}
            push!(I, i); push!(J, i); push!(V, -2.0 / dx2)
            if i > 1
                push!(I, i); push!(J, i-1); push!(V, 1.0 / dx2)
            end
            if i < n
                push!(I, i); push!(J, i+1); push!(V, 1.0 / dx2)
            end
        end
    elseif bc isa NeumannBC
        # Ghost-point elimination for Neumann
        for i in 1:n
            push!(I, i); push!(J, i); push!(V, -2.0 / dx2)
            if i > 1
                push!(I, i); push!(J, i-1); push!(V, 1.0 / dx2)
            else
                # left Neumann: (u2 - u0)/(2dx) = flux => u0 = u2 - 2dx*flux
                # contributes to u2 and constant term (handled in RHS)
                push!(I, i); push!(J, i+1); push!(V, 1.0 / dx2)  # effectively 2/dx2 for i=1 from ghost
            end
            if i < n
                push!(I, i); push!(J, i+1); push!(V, 1.0 / dx2)
            else
                push!(I, i); push!(J, i-1); push!(V, 1.0 / dx2)
            end
        end
        # Correct left and right diagonal contributions already set; extra neighbor already added
    elseif bc isa PeriodicBC
        for i in 1:n
            push!(I, i); push!(J, i); push!(V, -2.0 / dx2)
            j_left = i == 1 ? n : i-1
            j_right = i == n ? 1 : i+1
            push!(I, i); push!(J, j_left); push!(V, 1.0 / dx2)
            push!(I, i); push!(J, j_right); push!(V, 1.0 / dx2)
        end
    else
        error("Unsupported BC type for 1D Laplacian")
    end

    A = sparse(I, J, V, n, n)
    return FiniteDifference1D(grid, bc, A)
end

"""
    apply_laplacian!(out, fd::FiniteDifference1D, u, D=1.0)

Compute out = D * A * u + boundary contributions (for Dirichlet).
"""
function apply_laplacian!(out::AbstractVector, fd::FiniteDifference1D, u::AbstractVector, D::Real=1.0)
    mul!(out, fd.A, u)
    out .*= D
    # Add Dirichlet boundary contributions
    if fd.bc isa DirichletBC
        dx2 = fd.grid.dx^2
        # left neighbor contribution to first point: D * u_left / dx2
        out[1] += D * fd.bc.left / dx2
        # right neighbor contribution to last point
        out[end] += D * fd.bc.right / dx2
    elseif fd.bc isa NeumannBC
        dx = fd.grid.dx
        dx2 = dx*dx
        # From ghost elimination: left ghost contributes - (2*dx*flux_left)/dx2 * D effectively
        # Standard: for Neumann du/dx = g, the second-derivative stencil adjustment
        # contributes  (2/dx)*g term appropriately.
        # Using common second-order Neumann treatment:
        out[1] += D * (2.0 * fd.bc.left / dx)   # approximate; sign convention for outward/inward
        out[end] += D * (-2.0 * fd.bc.right / dx)
    end
    return out
end

function apply_laplacian(fd::FiniteDifference1D, u::AbstractVector, D::Real=1.0)
    out = similar(u)
    apply_laplacian!(out, fd, u, D)
    return out
end

"""
    gradient_1d(u, dx; bc)

Central difference first derivative. Useful for advection terms.
"""
function gradient_1d(u::AbstractVector, dx::Real; bc::BoundaryCondition=NeumannBC(0.0))
    n = length(u)
    g = zeros(n)
    for i in 2:n-1
        g[i] = (u[i+1] - u[i-1]) / (2dx)
    end
    if bc isa PeriodicBC
        g[1] = (u[2] - u[n]) / (2dx)
        g[n] = (u[1] - u[n-1]) / (2dx)
    else
        # one-sided at boundaries
        g[1] = (u[2] - u[1]) / dx
        g[n] = (u[n] - u[n-1]) / dx
    end
    return g
end

# ---------------------------------------------------------------------------
# 2D Finite Difference
# ---------------------------------------------------------------------------

struct FiniteDifference2D
    grid::SpatialGrid2D
    bc::BoundaryCondition
end

FiniteDifference2D(grid::SpatialGrid2D; bc::BoundaryCondition=DirichletBC2D(0.0)) = FiniteDifference2D(grid, bc)

"""
    apply_laplacian_2d!(out, u, grid, D=1.0; bc)

Apply 5-point discrete Laplacian on a 2D field (ny × nx matrix).
Dirichlet homogeneous assumed for simplicity in matrix-free form;
non-zero Dirichlet can be added via boundary layers.
"""
function apply_laplacian_2d!(out::AbstractMatrix, u::AbstractMatrix, grid::SpatialGrid2D, D::Real=1.0;
                             bc::BoundaryCondition=DirichletBC2D(0.0))
    ny, nx = size(u)
    dx2 = grid.dx^2
    dy2 = grid.dy^2
    fill!(out, 0.0)
    # Interior
    for j in 1:nx
        for i in 1:ny
            # x-direction
            u_left  = j > 1  ? u[i, j-1] : (bc isa DirichletBC2D ? bc.value : u[i, j])
            u_right = j < nx ? u[i, j+1] : (bc isa DirichletBC2D ? bc.value : u[i, j])
            # y-direction
            u_down  = i > 1  ? u[i-1, j] : (bc isa DirichletBC2D ? bc.value : u[i, j])
            u_up    = i < ny ? u[i+1, j] : (bc isa DirichletBC2D ? bc.value : u[i, j])
            out[i, j] = D * ((u_left - 2u[i,j] + u_right)/dx2 + (u_down - 2u[i,j] + u_up)/dy2)
        end
    end
    return out
end

function apply_laplacian_2d(u::AbstractMatrix, grid::SpatialGrid2D, D::Real=1.0; bc=DirichletBC2D(0.0))
    out = similar(u)
    apply_laplacian_2d!(out, u, grid, D; bc=bc)
    return out
end
