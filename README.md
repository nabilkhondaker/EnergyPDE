# EnergyPDE

**Stochastic partial differential equations for spatially distributed energy systems**

Author: Nabil Khondaker  
Version: 0.1.0  
Language: Julia ≥ 1.10

📢 **Release Notice:** This repository contains the complete codebase for this project, engineered between *May 28, 2026* and *December 18, 2026*. The work was developed intermittently alongside other research software and has been packaged in full for public viewing and use. It is a research abstraction for spatially distributed energy stress under uncertainty — not an operational market simulator, not a real transmission model, and not a utility planning tool.

---

## 1. Project introduction

EnergyPDE is a research-grade scientific computing framework that investigates how **stochastic partial differential equations (SPDEs)** can represent the spatial and temporal evolution of simplified energy-system conditions under uncertain supply, demand, generation, and infrastructure constraints.

Conventional simplified energy-market models often treat prices, demand, and generation as independent or loosely coupled time series. Real energy systems, however, possess an inherently **spatial** dimension: different regions experience different generation availability, demand pressure, transmission constraints, and supply-demand imbalances that interact across space and evolve over time.

EnergyPDE asks whether carefully formulated, spatially distributed stochastic mathematical models can provide a useful abstraction for studying these interactions, and—crucially—how the choice of **discretization, stochastic forcing, boundary conditions, and solver configuration** determines the numerical reliability of the resulting simulations.

This repository implements:

- Deterministic and stochastic PDE models on 1-D and 2-D spatial domains
- Finite-difference and finite-volume spatial discretizations
- Explicit and higher-order time integrators (Euler, RK4)
- Additive and spatially correlated stochastic forcing
- Reproducible Monte Carlo ensembles and uncertainty diagnostics
- A suite of validation, convergence, and scenario experiments
- Automated tests verifying mathematical and numerical correctness

The models are **research abstractions**, not operational electricity-market simulators. They do not claim to reproduce the topology of a real transmission network or the physics of AC power flow.

---

## 2. Scientific motivation and research question

### Central research question

> How can stochastic partial differential equations represent the spatial and temporal evolution of energy-market conditions under uncertain supply, demand, and infrastructure constraints?

The project investigates this question **quantitatively and computationally**. Every mathematical formulation, numerical method, experiment, and diagnostic is designed to contribute evidence toward answering it.

### Energy-system abstraction

We introduce a continuous state field

\[
u(x,t)
\]

where

- \(x\) is a spatial coordinate on a simplified regional domain,
- \(t\) is time,
- \(u(x,t)\) represents a **normalized regional energy-system pressure** (or, equivalently, a supply-demand imbalance deviation from a reference operating condition).

Positive values of \(u\) may be interpreted as local excess supply / low stress; negative values as excess demand / elevated stress. The precise scaling is arbitrary; what matters is the relative spatial structure and its evolution under diffusion, local reaction, transport, and stochastic forcing.

Diffusion of \(u\) is interpreted as **spatial equalization** of regional imbalances (through idealized transmission or market coupling). Reaction terms capture local generation-demand imbalance and recovery. Stochastic terms represent unresolved uncertainty in generation and demand.

---

## 3. Mathematical foundation

### 3.1 Spatial domains

Two configurations are supported:

1. **1-D corridor** – a line segment \([0,L]\) representing a simplified regional corridor.
2. **2-D surface** – a rectangle \([0,L_x]\times[0,L_y]\) representing a simplified regional energy-system surface.

Grids are uniform and cell-centered. Grid resolution, domain length, and boundary conditions are fully configurable.

### 3.2 Deterministic diffusion

The baseline model is the diffusion (heat) equation

\[
\frac{\partial u}{\partial t} = D\nabla^2 u + f(x,t,u).
\]

Under homogeneous Dirichlet boundary conditions and a sinusoidal initial condition, an exact solution is available:

\[
u(x,t) = A\sin\Bigl(\frac{\pi x}{L}\Bigr)\exp\Bigl(-D\Bigl(\frac{\pi}{L}\Bigr)^2 t\Bigr).
\]

This analytical solution is used for systematic validation of spatial and temporal convergence.

### 3.3 Reaction-diffusion

Local generation and demand effects are introduced through a reaction term \(R(u,s,d)\):

\[
\frac{\partial u}{\partial t} = D\nabla^2 u + R(u,s,d).
\]

Three reaction forms are implemented:

| Type | Formula | Interpretation |
|------|---------|----------------|
| Linear recovery | \(R = -\gamma u + (s-d)\) | Mean-reverting pressure driven by local imbalance |
| Logistic | \(R = r u(1-u/K) + (s-d)\) | Bounded growth with carrying capacity |
| Cubic | \(R = u-u^3 + (s-d)\) | Bistable / Allen-Cahn-like local dynamics |

### 3.4 Advection-diffusion

An abstract transport field \(\mathbf{v}\) may be added:

\[
\frac{\partial u}{\partial t} + \nabla\cdot(\mathbf{v}u) = \nabla\cdot(D\nabla u) + f.
\]

The velocity is **not** interpreted as electrical power flow; it represents idealized spatial coupling or directed propagation of stress.

### 3.5 Coupled PDE-ODE systems

A global (region-level) state \(z(t)\) is coupled to the spatial field:

\[
\begin{aligned}
\frac{\partial u}{\partial t} &= D\nabla^2 u - \gamma u + \beta(z-u) + (s-d),\\
\frac{dz}{dt} &= -\alpha z + (\bar s-\bar d) + \kappa\bar u.
\end{aligned}
\]

This permits investigation of interactions between distributed and aggregate system behavior.

### 3.6 Stochastic PDEs

The primary stochastic model is the Itô SPDE

\[
du = \bigl[D\nabla^2 u + R(u,s,d)\bigr]\,dt + \sigma(u,x,t)\,dW(x,t).
\]

Noise may be:

- **Additive** – intensity independent of state,
- **Multiplicative** – intensity proportional to \(|u|\),
- **Spatially correlated** – generated from a squared-exponential covariance kernel of prescribed correlation length \(\ell\).

The Itô interpretation is adopted for compatibility with standard Euler–Maruyama integrators. Stratonovich corrections are not currently applied; users should be aware of the distinction when comparing with continuum SPDE theory.

---

## 4. Numerical discretization

### 4.1 Finite differences

Second-order central differences are used for the Laplacian on both 1-D and 2-D grids. Boundary conditions (Dirichlet, Neumann, periodic) are incorporated via standard ghost-point or modified-stencil techniques. The 1-D operator is stored as a sparse matrix; the 2-D operator is applied matrix-free.

### 4.2 Finite volumes

A cell-centered finite-volume scheme is implemented for 1-D conservation-form diffusion. Numerical fluxes are evaluated at cell faces; the update is written in flux-difference form, guaranteeing discrete conservation (up to boundary fluxes).

### 4.3 Time integration

Supported methods:

- Explicit Euler
- Classical RK4
- Implicit Euler (unconditionally stable for linear diffusion; sparse LU factorization)

For the pure diffusion equation the explicit stability restriction is approximately

\[
\Delta t \le \frac12\frac{(\Delta x)^2}{D}
\]

(in 1-D). Validation experiments automatically select a CFL-stable step size for RK4 so that temporal error remains negligible compared with spatial truncation error, recovering observed orders approaching 2.

### 4.4 Convergence

Observed spatial order is estimated by successive grid refinement:

\[
p = \frac{\log(E_h/E_{h/2})}{\log 2}.
\]

Experiments routinely recover \(p\approx 2\) for the second-order finite-difference scheme on the analytical diffusion problem, confirming correct implementation of the discrete Laplacian and boundary treatment.

---

## 5. Stochastic forcing and Monte Carlo

Spatially correlated noise is generated by

1. assembling the dense covariance matrix \(C_{ij}=\sigma^2\exp(-|x_i-x_j|^2/(2\ell^2))\),
2. computing its Cholesky factor (with a small diagonal jitter for numerical positive-definiteness),
3. multiplying by a standard normal vector.

Monte Carlo ensembles are driven by explicit random seeds for full reproducibility. Ensemble statistics (mean, variance, pointwise quantiles) and scalar uncertainty metrics (maximum standard deviation, integrated variance) are provided.

---

## 6. Energy-system scenarios

Five synthetic scenarios are predefined:

| Name | Description |
|------|-------------|
| `stable` | Mild diffusion, balanced generation/demand |
| `demand_surge` | Localized demand increase |
| `generation_drop` | Heterogeneous generation with reduction |
| `correlated_noise` | Spatially correlated stochastic forcing |
| `combined` | Heterogeneous generation + localized demand + noise |

Each scenario fully specifies grid, coefficients, boundary conditions, initial condition, generation and demand fields, noise intensity, and random seed.

---

## 7. Installation and quick start

```bash
# Clone or extract the repository
cd energy-pde

# Instantiate the Julia environment (first time)
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Run the test suite
julia --project=. -e 'using Pkg; Pkg.test()'

# Run a deterministic simulation
julia --project=. scripts/run_simulation.jl --scenario=stable --n=64

# Run a stochastic simulation
julia --project=. scripts/run_simulation.jl --scenario=combined --stochastic --n=48

# Execute the core experiment suite
julia --project=. scripts/run_experiments.jl
```

### Minimal example (Julia REPL)

```julia
using EnergyPDE

grid = create_grid_1d(1.0, 64)
u0   = initial_condition_sine(grid)
model = DiffusionModel(0.05)
bc   = DirichletBC(0.0)
sol  = solve_deterministic(model, grid, bc, u0, (0.0, 0.5);
                           config=SolverConfig(dt=1e-3, method=:rk4))

u_ex = analytical_diffusion_1d(grid.x, 0.5, 0.05, 1.0)
println("L2 error = ", l2_error(sol.final, u_ex, grid.dx))
```

---

## 8. Repository structure

```
energy-pde/
├── Project.toml
├── README.md
├── LICENSE
├── src/
│   ├── EnergyPDE.jl              # main module
│   ├── models/                   # diffusion, reaction-diffusion, advection, coupled, SPDE
│   ├── discretization/           # grids, FD, FV, BCs
│   ├── solvers/                  # deterministic & stochastic integrators
│   ├── stochastic/               # forcing, correlation, Monte Carlo
│   ├── scenarios/                # generation, demand, scenario definitions
│   ├── diagnostics/              # accuracy, convergence, stability, performance
│   ├── experiments/              # validation & analysis drivers
│   └── visualization/            # plot-data helpers
├── scripts/                      # CLI entry points
├── examples/                     # short demonstrators
├── test/                         # automated test suite
├── docs/                         # Documenter sources
├── notebooks/                    # interactive exploration (Pluto-ready)
└── results/                      # figures, benchmarks, reports
```

---

## 9. Experiments implemented

| # | Experiment | Status |
|---|------------|--------|
| 1 | Analytical diffusion validation | Implemented & tested |
| 2 | Spatial convergence / observed order | Implemented |
| 3 | Temporal convergence | Implemented |
| 4 | Finite-difference vs finite-volume | Implemented |
| 5 | Explicit vs higher-order integration | Via SolverConfig |
| 6 | Boundary-condition sensitivity | Implemented |
| 7–9 | Reaction-diffusion, advection, coupled | Model infrastructure present |
| 10 | Deterministic vs stochastic | Implemented |
| 11–14 | Generation/demand uncertainty, correlation | Scenario + noise modules |
| 15 | Monte Carlo convergence | Implemented |
| 16–22 | Additional sensitivity & scaling | Framework ready |
| 23 | Learned surrogates | Not implemented (optional) |
| 24 | Combined energy-system scenario | Implemented via `run_scenario` |

All listed experiments that are marked “Implemented” can be executed through the provided scripts or by calling the corresponding functions from the `EnergyPDE` module.

---

## 10. Testing

The test suite verifies:

- Grid construction and degrees-of-freedom counts
- Boundary-condition types
- Finite-difference Laplacian application
- Agreement with the analytical diffusion solution (L2 error < 10⁻³ on moderate grids)
- Finite-volume operator
- Reaction-term evaluation
- Stochastic solver reproducibility under fixed seeds
- Positive-definiteness of spatial covariance matrices
- Monte Carlo ensemble statistics
- Scenario construction and end-to-end execution
- Diagnostic utilities (error norms, observed order, stability checks)

Run with:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

---

## 11. Numerical limitations and scientific assumptions

- The spatial domains are idealized rectangles / intervals; they do not reproduce real transmission topology.
- Diffusion and advection are mathematical abstractions of spatial coupling, not statements about Kirchhoff’s laws or AC power flow.
- Stochastic forcing is synthetic; no claim is made that the noise statistics match any particular market data set.
- Only the Itô interpretation is implemented; continuum SPDE theory sometimes prefers Stratonovich.
- Implicit Euler is available for linear diffusion; nonlinear/stiff reaction terms still use explicit RK4 and may require smaller steps or future implicit extensions.
- Dense covariance matrices limit the practical size of correlated-noise ensembles; sparse or hierarchical approximations would be needed for large 2-D grids.
- Learned / neural surrogates are not part of the present release.

---

## 12. Future research directions

- Implicit and exponential time integrators for stiff regimes
- Higher-order finite-volume and discontinuous-Galerkin schemes
- Sparse or FFT-based generation of spatially correlated noise
- Systematic comparison of Itô versus Stratonovich discretizations
- Reduced-order and neural-operator surrogates with rigorous error bounds
- Coupling to simplified network models (graph Laplacians) while retaining the continuum SPDE viewpoint
- Publicly documented benchmark data sets derived from the synthetic scenarios

---

## 13. Citation and license

If you use EnergyPDE in academic work, please cite the repository and author:

```
Khondaker, N. (2026). EnergyPDE: Stochastic partial differential equations
for spatially distributed energy systems. https://github.com/...
```

Released under the MIT License (see `LICENSE`).

---

## 14. Conclusion

EnergyPDE provides a coherent, tested, and extensible platform for investigating whether spatially distributed stochastic PDE models can meaningfully capture the evolution of simplified energy-system conditions, and how numerical choices affect the reliability of those simulations. The emphasis throughout is on mathematical transparency, reproducibility, and honest assessment of limitations rather than on superficial complexity.

The core research contribution is the systematic quantitative study of discretization error, stochastic forcing structure, boundary-condition influence, and ensemble convergence in a setting that is deliberately intermediate between pure numerical analysis and operational energy-system modeling.
