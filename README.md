# lau-dynamical-algebra

**Operator algebras and ergodic theory for dynamical systems — in pure Rust.**

This crate provides a unified computational framework for the operator-theoretic study of dynamical systems. It brings together transfer operators (Perron-Frobenius), Koopman operators, C\*-algebra elements, spectral analysis, dynamical zeta functions, thermodynamic formalism, Ruelle operators, subshifts of finite type, entropy theory, and Lyapunov exponents — all on finite matrices.

---

## What This Does

| Module | Core Abstraction | What You Can Compute |
|---|---|---|
| `transfer` | Perron-Frobenius transfer operator | Invariant measures, finite-rank approximations |
| `koopman` | Koopman operator (composition operator) | Dynamic Mode Decomposition (DMD), finite approximations |
| `cstar` | C\*-algebra elements | Operator norms, positivity, adjoints, spectrum bounds |
| `spectral` | Spectral decomposition | Eigenvalues, power iteration, spectral radius |
| `zeta` | Dynamical zeta function ζ(z) = det(I − zT)⁻¹ | Poles, Taylor coefficients, radius of convergence |
| `thermo` | Thermodynamic formalism | Topological pressure, equilibrium states, free energy |
| `ruelle` | Ruelle operator with potential | Leading eigenvalue, pressure, equilibrium measure, correlations |
| `subshift` | Subshifts of finite type (SFT) | Topological entropy, Parry measure, word enumeration, zeta function |
| `entropy` | Entropy theory | Shannon, Kolmogorov-Sinai, conditional, KL divergence, information dimension |
| `lyapunov` | Finite-time Lyapunov exponents | QR-based exponents, Pesin entropy, Kaplan-Yorke dimension |

---

## Key Idea

In ergodic theory, a dynamical system *T : X → X* is studied not by tracking individual orbits, but through the **operators** those systems induce on function spaces:

- The **Perron-Frobenius (transfer) operator** pushes densities forward: it tells you how probability distributions evolve.
- The **Koopman operator** pulls observables back: it tells you how measurements transform.
- The **Ruelle operator** weights the transfer operator by a potential, connecting dynamics to statistical mechanics.

These operators live in **C\*-algebras** — Banach \*-algebras with a norm satisfying ‖a\*a‖ = ‖a‖². Their spectral properties encode everything: mixing rates, entropy, equilibrium states, and the distribution of periodic orbits (via zeta functions).

This crate makes all of that computational. You build matrices, compose operators, and extract spectral invariants — with invalid input reported as an error, `None` or NaN.

---

## Install

Add to your `Cargo.toml`:

```toml
[dependencies]
lau-dynamical-algebra = "0.2"
nalgebra = "0.33"
num-complex = "0.4"
```

Versions: see crates.io. Needs a recent stable Rust (2021 edition).

### Dependencies

| Crate | Why |
|---|---|
| `nalgebra` 0.33 | Dense linear algebra (matrices, vectors, eigenvalues) |
| `num-complex` 0.4 | Complex number arithmetic for zeta functions |
| `serde` 1 | Serialization of all data structures |
| `approx` 0.5 (dev) | Floating-point tolerance assertions in tests |

---

## Quick Start

### Transfer operator and invariant measure

```rust
use lau_dynamical_algebra::transfer::TransferOperator;
use nalgebra::DMatrix;

// A 2-state Markov chain, rows summing to 1
let t = DMatrix::from_row_slice(2, 2, &[0.7, 0.3, 0.4, 0.6]);
let op = TransferOperator::from_row_stochastic(t).unwrap();

// The unique stationary distribution
let mu = op.invariant_measure().unwrap();
println!("Invariant measure: {:.4}, {:.4}", mu[0], mu[1]);
// → 0.5714, 0.4286
```

### Dynamical zeta function

```rust
use lau_dynamical_algebra::zeta::DynamicalZeta;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

let t = DMatrix::from_diagonal(&DVector::from_vec(vec![0.5, 0.3]));
let zeta = DynamicalZeta::new(t);

// Evaluate ζ(z) at a point
let val = zeta.evaluate(Complex::new(0.5, 0.0));

// Poles are reciprocals of the eigenvalues of T, complex ones too
let poles = zeta.poles();

// Taylor coefficients: c_n = Tr(T^n) / n
let coeffs = zeta.taylor_coefficients(5).unwrap();
```

### Lyapunov exponents

```rust
use lau_dynamical_algebra::lyapunov::LyapunovSpectrum;
use nalgebra::{DMatrix, DVector};

// Diagonal map: one expanding, one contracting direction
let m = DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 0.25]));
let spectrum = LyapunovSpectrum::from_matrix(&m, 100).unwrap();

assert!(spectrum.is_chaotic()); // a positive exponent
assert!(spectrum.is_dissipative()); // sum < 0

let h = spectrum.pesin_entropy(); // Σ λ⁺
let d_ky = spectrum.kaplan_yorke_dimension();
```

### Subshift of finite type

```rust
use lau_dynamical_algebra::subshift::SubshiftFiniteType;

// Golden mean shift: no consecutive 1s
let sft = SubshiftFiniteType::golden_mean();

// Topological entropy = log(golden ratio)
let h = sft.topological_entropy();

// All allowed words of length 3
let words = sft.enumerate_words(3).unwrap();
// → [[0,0,0], [0,0,1], [0,1,0], [1,0,0], [1,0,1]]

// Parry measure (measure of maximal entropy)
let mu = sft.parry_measure().unwrap();
```

### Thermodynamic formalism

```rust
use lau_dynamical_algebra::thermo::{equilibrium_state, topological_pressure, ThermodynamicSystem};
use nalgebra::{DMatrix, DVector};

let t = DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 1.0, 0.0]);
let phi = DVector::from_vec(vec![0.0, 0.0]);
let sys = ThermodynamicSystem::new(t, phi).unwrap();

// Topological pressure = log(spectral radius of the RPF matrix)
let pressure = topological_pressure(&sys);

// Equilibrium (Gibbs) state
let eq = equilibrium_state(&sys).unwrap();
```

---

## API Reference

| Module | Items |
|---|---|
| `transfer::TransferOperator` | `from_stochastic_matrix`, `from_row_stochastic`, `from_map`, `apply`, `iterate`, `invariant_measure`, `is_irreducible`, `perron_frobenius_eigenvalue` |
| `koopman::KoopmanOperator` | `new`, `from_transfer_matrix`, `from_dmd`, `from_trajectories`, `apply`, `iterate`, `eigenvalues`, `spectral_radius`, `is_unitary` |
| `cstar` | `AlgebraElement` (norm, adjoint, trace, positivity), `EvolutionAlgebra` (powers, polynomials, spectral radius) |
| `spectral` | `spectral_decomposition`, `dominant_eigenpair`, `spectral_projection`, `functional_calculus` (symmetric only), `matrix_exp`, `resolvent`, `spectral_gap` |
| `zeta::DynamicalZeta` | `evaluate`, `determinant`, `log_zeta`, `poles`, `derivative_log_zeta`, `taylor_coefficients`, `radius_of_convergence` |
| `thermo` | `ThermodynamicSystem`, `ruelle_pf_matrix`, `topological_pressure`, `equilibrium_state`, `measure_entropy`, `potential_integral`, `free_energy`, `is_equilibrium` |
| `ruelle::RuelleOperator` | `new`, `with_constant_potential`, `apply`, `iterate`, `pressure`, `leading_eigenvalue`, `leading_eigenfunction`, `equilibrium_measure`, `correlation`, `dual` |
| `subshift::SubshiftFiniteType` | `new`, `full_shift`, `golden_mean`, `count_words`, `enumerate_words`, `topological_entropy`, `parry_measure`, `parry_measure_matrix`, `zeta_function`, `is_irreducible` |
| `entropy` | Shannon, joint, conditional, mutual information, Kolmogorov-Sinai, KL divergence, entropy from word counts, information dimension |
| `lyapunov` | `LyapunovSpectrum`, `finite_time_lyapunov` |

---

## How It Works

### Operator-theoretic pipeline

```
Dynamical System T: X → X
        │
        ├─→ Transfer Operator (Perron-Frobenius)  ──→ Invariant measures
        │                                            mixing rates
        │                                            ergodicity
        │
        ├─→ Koopman Operator (composition)      ──→ Eigenfunctions
        │                                            DMD modes
        │                                            Spectral decomposition
        │
        ├─→ Ruelle Operator (weighted transfer)  ──→ Pressure P(φ)
        │                                            Equilibrium states
        │                                            Correlation decay
        │
        └─→ Linearization (Jacobian)            ──→ Lyapunov exponents
                                                 Pesin entropy
                                                 Kaplan-Yorke dimension
```

Each operator is represented as a finite-dimensional matrix (Galerkin projection onto a basis). The spectral properties of these matrices approximate the infinite-dimensional truth to whatever resolution your basis provides.

### Numerical methods

- **Shifted QR** (complex) for eigenvalues
- **Power iteration with Collatz–Wielandt bounds** for Perron roots and vectors of non-negative matrices
- **QR decomposition** (Householder) for Lyapunov exponents — the standard Benettin algorithm
- **LU decomposition** for determinants (zeta function)
- **Linear regression** for entropy from word counts and information dimension

---

## The Math

### Perron-Frobenius operator

For a non-singular transformation *T* on a measure space *(X, μ)*, the **Perron-Frobenius operator** *P* acts on *L¹* functions by:

> (Pf)(y) = Σ_{T(x)=y} f(x) / |det DT(x)|

In matrix form: *P = T^⊤* (the transpose of the stochastic transition matrix). The **invariant measure** is the fixed point *Pμ = μ*, computed via power iteration.

### Koopman operator

The **Koopman operator** *K* is the adjoint of the transfer operator:

> (Kg)(x) = g(T(x))

It acts on observables (functions) rather than densities. **Dynamic Mode Decomposition (DMD)** approximates the eigenfunctions of *K* from data: given snapshot pairs *(X, Y = TX)*, compute *A = YX⁺* and find its eigen-decomposition.

### C\*-algebra

A **C\*-algebra** is a Banach \*-algebra *A* satisfying ‖a\*a‖ = ‖a‖² for all *a ∈ A*. In the matrix setting, elements are self-adjoint (Hermitian) operators with the operator norm. The **spectral radius** ρ(a) = sup|σ(a)| satisfies ρ(a) ≤ ‖a‖.

### Dynamical zeta function

For a transfer operator *T*:

> ζ(z) = det(I − zT)⁻¹ = exp(Σ_{n≥1} Tr(Tⁿ) zⁿ / n)

The **poles** of ζ are at *z = 1/λᵢ* where *λᵢ* are eigenvalues of *T*. The **radius of convergence** is *1/ρ(T)*. These encode the periodic orbit structure: the zeta function "knows" about every periodic point of the system.

### Thermodynamic formalism

Given a potential *φ: X → ℝ*:

- The **Ruelle operator** *L\_φ* weights the transfer operator by *exp(φ)*
- **Topological pressure**: P(φ) = log(λ\_max(L\_φ))
- **Equilibrium state**: the unique invariant measure *μ* maximizing *h(μ) + ∫φ dμ*
- **Variational principle**: P(φ) = sup\_μ {h(μ) + ∫φ dμ}

This bridges dynamics and statistical mechanics: pressure plays the role of free energy, entropy is the thermodynamic entropy, and the equilibrium state is the Gibbs measure.

### Subshifts of finite type

An SFT is defined by a 0-1 adjacency matrix *A*. The allowed sequences are *Σ\_A = {x : A[x\_i][x\_{i+1}] = 1 ∀i}*. Key invariants:

- **Topological entropy**: h\_top = log(ρ(A)) — exponential growth rate of allowed words
- **Parry measure**: the measure of maximal entropy, constructed from left/right Perron eigenvectors
- **Zeta function**: ζ\_A(z) = 1/det(I − zA)

The **golden mean shift** (forbidden word: "11") has h\_top = log(φ) where φ = (1+√5)/2.

### Entropy theory

| Concept | Formula |
|---|---|
| Shannon entropy | H(p) = −Σ pᵢ log pᵢ |
| Kolmogorov-Sinai entropy | h\_KS(μ) = −Σ μᵢ Pᵢⱼ log Pᵢⱼ |
| Conditional entropy | H(X\|Y) = −Σ p(x,y) log p(x\|y) |
| Mutual information | I(X;Y) = H(X) + H(Y) − H(X,Y) |
| KL divergence | D(P‖Q) = Σ pᵢ log(pᵢ/qᵢ) |
| Information dimension | D = lim\_{ε→0} H(ε)/log(1/ε) |

### Lyapunov exponents

By the **Oseledets multiplicative ergodic theorem**, for a.e. trajectory of a smooth dynamical system, the limit:

> λᵢ = lim\_{n→∞} (1/n) log σᵢ(DTⁿ)

exists and gives the **Lyapunov spectrum** *λ₁ ≥ λ₂ ≥ … ≥ λ\_d*. These measure exponential expansion/contraction rates:

- A positive λᵢ on a bounded orbit is the usual sign of chaos
- **Pesin's formula**: h = Σ λᵢ⁺ for SRB measures (in general an upper bound)
- **Kaplan-Yorke dimension**: D\_KY = j + (Σᵢ₌₁ʲ λᵢ)/|λ\_{j+1}| where j maximizes the partial sum ≥ 0

The QR-based algorithm decomposes the product *Jₙ · Jₙ₋₁ · … · J₁ = QₙRₙ · … · Q₁R₁* and reads the Lyapunov exponents from the diagonal of the accumulated *R* matrices.

---

## Tests

```bash
cargo test
```

---

## Project Structure

```
src/
├── lib.rs            # Module re-exports
├── linalg.rs         # Eigenvalues and Perron data (private)
├── transfer.rs       # Perron-Frobenius transfer operator
├── koopman.rs        # Koopman operator & DMD
├── cstar.rs          # C*-algebra elements
├── spectral.rs       # Spectral decomposition
├── zeta.rs           # Dynamical zeta function
├── thermo.rs         # Thermodynamic formalism
├── ruelle.rs         # Ruelle operator
├── subshift.rs       # Subshifts of finite type
├── entropy.rs        # Entropy theory
└── lyapunov.rs       # Lyapunov exponents
```

---

## License

MIT
