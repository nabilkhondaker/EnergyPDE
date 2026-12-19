"""
Accuracy metrics.
"""

absolute_error(num, ref) = abs.(num .- ref)
relative_error(num, ref; eps=1e-14) = abs.(num .- ref) ./ (abs.(ref) .+ eps)
l2_error(num, ref, dx=1.0) = sqrt(sum(abs2, num .- ref) * dx)
max_error(num, ref) = maximum(abs.(num .- ref))

function error_norms(num, ref, dx=1.0)
    e = num .- ref
    return (
        L2 = sqrt(sum(abs2, e) * dx),
        Linf = maximum(abs.(e)),
        L1 = sum(abs, e) * dx
    )
end
