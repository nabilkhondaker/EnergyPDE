"""
Stochastic partial differential equation models.

    du = [D ∇²u + R(u,s,d)] dt + σ(u,x,t) dW(x,t)

We adopt the Itô interpretation for numerical convenience with standard SDE solvers.
"""

struct StochasticDiffusionModel
    D::Float64
    σ::Float64                  # noise intensity (additive baseline)
    noise_type::Symbol          # :additive, :multiplicative
    reaction::Union{Nothing,ReactionDiffusionModel}
    name::String
end

function StochasticDiffusionModel(D::Real, σ::Real; noise_type=:additive,
                                  reaction=nothing, name="stochastic_diffusion")
    StochasticDiffusionModel(Float64(D), Float64(σ), noise_type, reaction, name)
end

"""
    diffusion_coefficient(model, u)

State-dependent diffusion coefficient for the noise term.
"""
function diffusion_coefficient(model::StochasticDiffusionModel, u::AbstractVector)
    if model.noise_type == :additive
        return fill(model.σ, length(u))
    elseif model.noise_type == :multiplicative
        return model.σ .* abs.(u)
    else
        error("Unknown noise type")
    end
end
