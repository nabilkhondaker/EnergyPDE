"""
Stability diagnostics.
"""

function check_stability(u::AbstractArray; tol=1e10)
    if any(!isfinite, u)
        return (stable=false, reason="non-finite values detected")
    end
    if maximum(abs, u) > tol
        return (stable=false, reason="possible blow-up (max |u| = $(maximum(abs,u)))")
    end
    return (stable=true, reason="ok")
end

function is_stable(u) 
    s = check_stability(u)
    return s.stable
end
