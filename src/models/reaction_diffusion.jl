"""
Reaction-diffusion models.

    ∂u/∂t = D ∇²u + R(u, s, d)

where R encodes local generation/demand interaction.
"""

"""
    ReactionDiffusionModel

# Reaction forms
- :linear_recovery  -> R = -γ u + (s - d)
- :logistic         -> R = r u (1 - u/K) + (s - d)
- :cubic            -> R = u - u^3 + (s - d)   (Allen-Cahn like)
"""
struct ReactionDiffusionModel
    D::Float64
    reaction_type::Symbol
    params::Dict{Symbol,Float64}
    name::String
end

function ReactionDiffusionModel(D::Real; reaction_type::Symbol=:linear_recovery,
                                params=Dict{Symbol,Float64}(), name="reaction_diffusion")
    defaults = Dict(
        :linear_recovery => Dict(:γ=>0.1, :s0=>0.0, :d0=>0.0),
        :logistic => Dict(:r=>0.5, :K=>1.0, :s0=>0.0, :d0=>0.0),
        :cubic => Dict(:s0=>0.0, :d0=>0.0)
    )
    p = merge(get(defaults, reaction_type, Dict{Symbol,Float64}()), params)
    ReactionDiffusionModel(Float64(D), reaction_type, p, name)
end

"""
    reaction_term(model::ReactionDiffusionModel, u, s, d)

Evaluate the local reaction R(u,s,d).
"""
function reaction_term(model::ReactionDiffusionModel, u::Real, s::Real, d::Real)
    p = model.params
    if model.reaction_type == :linear_recovery
        return -p[:γ] * u + (s - d)
    elseif model.reaction_type == :logistic
        return p[:r] * u * (1 - u / p[:K]) + (s - d)
    elseif model.reaction_type == :cubic
        return u - u^3 + (s - d)
    else
        error("Unknown reaction type $(model.reaction_type)")
    end
end

function reaction_term(model::ReactionDiffusionModel, u::AbstractVector, s::AbstractVector, d::AbstractVector)
    return [reaction_term(model, u[i], s[i], d[i]) for i in eachindex(u)]
end
