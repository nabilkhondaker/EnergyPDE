# Mathematical Formulations

## State variable

The primary state \(u(x,t)\) is a normalized energy-system pressure / imbalance field.

## Deterministic diffusion

\[
\partial_t u = D\nabla^2 u + f
\]

## Reaction-diffusion

\[
\partial_t u = D\nabla^2 u + R(u,s,d)
\]

## Stochastic (Itô)

\[
du = [D\nabla^2 u + R]\,dt + \sigma\,dW
\]

See the repository README for full derivations, boundary-condition interpretations, and modeling assumptions.
