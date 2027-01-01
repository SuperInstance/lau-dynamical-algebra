//! Thermodynamic formalism (pressure, equilibrium states)
//!
//! Thermodynamic formalism connects statistical mechanics with dynamical systems.
//! Key concepts include topological pressure, equilibrium states, and variational principles.

use crate::linalg;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Thermodynamic formalism for a subshift or symbolic system.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "Raw")]
pub struct ThermodynamicSystem {
    /// Transition matrix (0-1 or weighted).
    transition: DMatrix<f64>,
    /// Potential function (weight per symbol/state).
    potential: DVector<f64>,
}

#[derive(Deserialize)]
struct Raw {
    transition: DMatrix<f64>,
    potential: DVector<f64>,
}

impl TryFrom<Raw> for ThermodynamicSystem {
    type Error = String;

    fn try_from(raw: Raw) -> Result<Self, String> {
        Self::new(raw.transition, raw.potential)
    }
}

impl ThermodynamicSystem {
    /// Create a new thermodynamic system.
    pub fn new(transition: DMatrix<f64>, potential: DVector<f64>) -> Result<Self, String> {
        if !linalg::nonnegative(&transition) || potential.iter().any(|x| !x.exp().is_finite()) {
            return Err("Need a square non-negative matrix and finite weights".into());
        }
        if transition.nrows() != potential.len() || potential.is_empty() {
            return Err("Transition matrix and potential dimension mismatch".into());
        }
        Ok(Self {
            transition,
            potential,
        })
    }

    /// Number of states.
    pub fn n_states(&self) -> usize {
        self.potential.len()
    }

    /// Get the potential.
    pub fn potential(&self) -> &DVector<f64> {
        &self.potential
    }

    /// Get the transition matrix.
    pub fn transition(&self) -> &DMatrix<f64> {
        &self.transition
    }
}

/// Compute the Ruelle-Perron-Frobenius (transfer) operator matrix with potential.
/// L_φ[i][j] = exp(φ(j)) * T[i][j] for transition matrix T.
pub fn ruelle_pf_matrix(system: &ThermodynamicSystem) -> DMatrix<f64> {
    let n = system.n_states();
    let mut matrix = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            matrix[(i, j)] = system.potential[j].exp() * system.transition[(i, j)];
        }
    }
    matrix
}

/// Topological pressure P(φ) = log(spectral radius of L_φ), NaN if not found.
pub fn topological_pressure(system: &ThermodynamicSystem) -> f64 {
    linalg::perron_root(&ruelle_pf_matrix(system)).ln()
}

/// The equilibrium state (Gibbs measure): left times right Perron eigenvector
/// of L_φ. `None` unless the transition matrix is irreducible.
pub fn equilibrium_state(system: &ThermodynamicSystem) -> Option<DVector<f64>> {
    Some(linalg::perron(&ruelle_pf_matrix(system))?.measure)
}

/// ∫φ dμ. NaN if the lengths differ.
pub fn potential_integral(potential: &DVector<f64>, measure: &DVector<f64>) -> f64 {
    if potential.len() != measure.len() {
        return f64::NAN;
    }
    potential.dot(measure)
}

/// Compute the measure-theoretic entropy of an invariant measure μ
/// for a Markov chain with transition matrix P.
/// h(μ) = -Σ_{i,j} μ[i] P[i][j] log(P[i][j]), with P row-stochastic.
pub fn measure_entropy(measure: &DVector<f64>, transition: &DMatrix<f64>) -> f64 {
    crate::entropy::kolmogorov_sinai_entropy(measure, transition)
}

/// P(φ) − ∫φ dμ for the equilibrium state μ. For a 0-1 transition matrix this
/// is the entropy of μ.
pub fn free_energy(system: &ThermodynamicSystem) -> Option<f64> {
    let state = equilibrium_state(system)?;
    let value = topological_pressure(system) - potential_integral(&system.potential, &state);
    value.is_finite().then_some(value)
}

/// Whether μ is within `tol` of the equilibrium state in every entry. False when
/// there is no unique equilibrium state to compare with.
pub fn is_equilibrium(measure: &DVector<f64>, system: &ThermodynamicSystem, tol: f64) -> bool {
    equilibrium_state(system).is_some_and(|state| {
        state.len() == measure.len() && state.iter().zip(measure).all(|(a, b)| (a - b).abs() <= tol)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_pressure_zero_potential() {
        let t = DMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5]);
        let phi = DVector::from_vec(vec![0.0, 0.0]);
        let sys = ThermodynamicSystem::new(t, phi).unwrap();
        let p = topological_pressure(&sys);
        // exp(0) * 0.5 matrix has spectral radius 0.5, log(0.5) ≈ -0.693
        assert!(p.is_finite());
    }

    #[test]
    fn test_equilibrium_state_sums_to_one() {
        let t = DMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5]);
        let phi = DVector::from_vec(vec![0.0, 0.0]);
        let sys = ThermodynamicSystem::new(t, phi).unwrap();
        let eq = equilibrium_state(&sys).unwrap();
        let sum: f64 = eq.iter().sum();
        assert_relative_eq!(sum, 1.0, epsilon = 1e-8);
    }

    #[test]
    fn test_ruelle_pf_matrix() {
        let t = DMatrix::identity(2, 2);
        let phi = DVector::from_vec(vec![1.0_f64.ln(), 2.0_f64.ln()]);
        let sys = ThermodynamicSystem::new(t, phi).unwrap();
        let rpf = ruelle_pf_matrix(&sys);
        assert_relative_eq!(rpf[(0, 0)], 1.0, epsilon = 1e-10);
        assert_relative_eq!(rpf[(1, 1)], 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_potential_integral() {
        let phi = DVector::from_vec(vec![1.0, 2.0]);
        let mu = DVector::from_vec(vec![0.5, 0.5]);
        assert_relative_eq!(potential_integral(&phi, &mu), 1.5, epsilon = 1e-10);
    }

    #[test]
    fn test_measure_entropy() {
        // Uniform on 2 states with fair coin: entropy = log(2)
        let t = DMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5]);
        let mu = DVector::from_vec(vec![0.5, 0.5]);
        let h = measure_entropy(&mu, &t);
        assert_relative_eq!(h, 2.0_f64.ln(), epsilon = 1e-10);
    }

    #[test]
    fn test_dimension_mismatch() {
        let t = DMatrix::identity(2, 2);
        let phi = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        assert!(ThermodynamicSystem::new(t, phi).is_err());
    }

    #[test]
    fn test_free_energy() {
        let t = DMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5]);
        let phi = DVector::from_vec(vec![0.0, 0.0]);
        let sys = ThermodynamicSystem::new(t, phi).unwrap();
        let fe = free_energy(&sys).unwrap();
        // Free energy should be approximately 0 for zero potential
        assert_relative_eq!(fe, 0.0, epsilon = 1e-10);
    }
}
