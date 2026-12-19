"""
Spatial correlation / covariance constructions.
"""

"""
    spatial_covariance_matrix(grid::SpatialGrid1D, ℓ::Real; σ=1.0)

Build a dense covariance matrix with squared-exponential kernel:

    C_ij = σ² exp( -|x_i - x_j|² / (2 ℓ²) )

The matrix is positive definite for ℓ > 0 on a finite grid.
"""
function spatial_covariance_matrix(grid::SpatialGrid1D, ℓ::Real; σ::Real=1.0)
    n = grid.n
    C = zeros(n, n)
    ℓ2 = 2 * ℓ^2
    for i in 1:n
        for j in 1:n
            dist2 = (grid.x[i] - grid.x[j])^2
            C[i,j] = σ^2 * exp(-dist2 / ℓ2)
        end
    end
    return C
end

"""
    correlation_length_effect(ℓ, grid)

Return a diagnostic: effective rank or average correlation for the given length.
"""
function average_correlation(grid::SpatialGrid1D, ℓ::Real)
    C = spatial_covariance_matrix(grid, ℓ)
    n = size(C,1)
    # off-diagonal mean
    s = 0.0
    for i in 1:n, j in i+1:n
        s += C[i,j]
    end
    return s / (n*(n-1)/2)
end
