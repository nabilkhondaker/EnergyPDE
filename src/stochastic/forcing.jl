"""
Stochastic forcing generators.
"""

abstract type NoiseModel end

struct AdditiveNoise <: NoiseModel
    σ::Float64
end

struct MultiplicativeNoise <: NoiseModel
    σ::Float64
end

struct SpatiallyCorrelatedNoise <: NoiseModel
    σ::Float64
    correlation_length::Float64
    cov_matrix::Union{Nothing,Matrix{Float64}}
end

function SpatiallyCorrelatedNoise(σ, ℓ; cov=nothing)
    SpatiallyCorrelatedNoise(Float64(σ), Float64(ℓ), cov)
end

"""
    generate_noise_field(noise::NoiseModel, grid, rng)

Generate a single realization of the spatial noise field.
"""
function generate_noise_field(noise::AdditiveNoise, grid::SpatialGrid1D, rng::AbstractRNG)
    return noise.σ .* randn(rng, grid.n)
end

function generate_noise_field(noise::MultiplicativeNoise, grid::SpatialGrid1D, rng::AbstractRNG)
    # caller multiplies by state
    return noise.σ .* randn(rng, grid.n)
end

function generate_noise_field(noise::SpatiallyCorrelatedNoise, grid::SpatialGrid1D, rng::AbstractRNG)
    n = grid.n
    if noise.cov_matrix === nothing
        C = spatial_covariance_matrix(grid, noise.correlation_length)
    else
        C = noise.cov_matrix
    end
    # Cholesky (with jitter for numerical PD)
    Cjit = C + 1e-10 * I
    L = cholesky(Symmetric(Cjit)).L
    z = randn(rng, n)
    return noise.σ .* (L * z)
end
