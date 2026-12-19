"""
Solver configuration.
"""

struct SolverConfig
    method::Symbol          # :explicit_euler, :rk4, :implicit_euler, :crank_nicolson
    dt::Float64
    adaptive::Bool
    tol::Float64
    max_steps::Int
    save_every::Int
end

function SolverConfig(; method=:rk4, dt=1e-3, adaptive=false, tol=1e-6,
                      max_steps=1_000_000, save_every=1)
    SolverConfig(method, Float64(dt), adaptive, Float64(tol), max_steps, save_every)
end
