"""
Convergence order estimation.
"""

"""
    observed_order(E_h, E_h2)

Estimate observed order p = log(E_h / E_{h/2}) / log(2).
"""
function observed_order(E_coarse, E_fine)
    if E_fine <= 0 || E_coarse <= 0
        return NaN
    end
    return log(E_coarse / E_fine) / log(2)
end

"""
    spatial_convergence_study(solve_fn, ns::Vector{Int})

For each n in ns run solve_fn(n) -> (error, dx) and compute orders.
"""
function spatial_convergence_study(errors::Vector{<:Real}, ns::Vector{Int})
    orders = Float64[]
    for i in 1:length(errors)-1
        push!(orders, observed_order(errors[i], errors[i+1]))
    end
    return orders
end
