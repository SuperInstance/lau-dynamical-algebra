# Changelog

## 0.2.0

The package is now named `lau-dynamical-algebra` in this repository too (it said `math`).

Fixed
- Eigenvalues of non-symmetric matrices, complex ones included; before, deflated power iteration gave wrong real numbers.
- Parry measure and chain: left times right Perron vector, rows summing to one.
- Ruelle and thermodynamic equilibrium measures are left times right Perron vectors.
- Irreducibility means strong connectivity, so a two-cycle is irreducible.
- `zeta_function` returns 1/det(I - zA). `matrix_exp`, `is_positive`, `cstar_norm`, spectral radius and projection are computed properly.
- No panics or unbounded recursion on the bad input found; loading a malformed operator is an error.

Changed
- Many functions return `Option` or `Result`; see the docs.
- `power_iteration` is replaced by `dominant_eigenpair`.
- `invariant_measure`, `equilibrium_state`, `equilibrium_measure` take no iteration arguments; `correlation` takes no measure.
- `derivative_log_zeta` takes no step size.
- Removed `oseledets_splitting`, which returned coordinate vectors.
