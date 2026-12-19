"""
Performance measurement helpers.
"""

function runtime_stats(f::Function; ntrials=3)
    times = zeros(ntrials)
    result = nothing
    for i in 1:ntrials
        t0 = time_ns()
        result = f()
        times[i] = (time_ns() - t0) / 1e9
    end
    return (mean_time=mean(times), min_time=minimum(times), result=result)
end
