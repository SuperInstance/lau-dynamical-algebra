//! Ruelle operator
//!
//! The Ruelle operator (transfer operator with potential) acts on functions as:
//! (L_φ f)(y) = Σ_{T(x)=y} exp(φ(x)) f(x)
//!
//! This is the key operator in thermodynamic formalism, connecting
//! dynamical systems with statistical mechanics.

use crate::linalg;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Ruelle operator with potential.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "Raw")]
pub struct RuelleOperator {
    /// Transfer matrix with potential weights.
    matrix: DMatrix<f64>,
    /// The potential function values.
    potential: DVector<f64>,
}

#[derive(Deserialize)]
struct Raw {
    matrix: DMatrix<f64>,
    potential: DVector<f64>,
}

impl TryFrom<Raw> for RuelleOperator {
    type Error = String;

    fn try_from(raw: Raw) -> Result<Self, String> {
        if !linalg::nonnegative(&raw.matrix) || raw.matrix.nrows() != raw.potential.len() {
            return Err("Not a Ruelle operator".into());
        }
        Ok(Self {
            matrix: raw.matrix,
            potential: raw.potential,
        })
    }
}

impl RuelleOperator {
    /// Create a Ruelle operator, `L[i][j] = T[i][j] exp(φ(j))`, from a
    /// non-negative square matrix and a finite potential.
    pub fn new(transition: &DMatrix<f64>, potential: &DVector<f64>) -> Result<Self, String> {
        let n = potential.len();
        if transition.nrows() != n || transition.ncols() != n || n == 0 {
            return Err("Dimension mismatch".into());
        }
        let matrix = DMatrix::from_fn(n, n, |i, j| potential[j].exp() * transition[(i, j)]);
        if !linalg::nonnegative(transition) || !linalg::square_finite(&matrix) {
            return Err("Need non-negative entries and finite weights".into());
        }
        Ok(Self {
            matrix,
            potential: potential.clone(),
        })
    }

    /// Create with the same potential β on every state.
    pub fn with_constant_potential(transition: &DMatrix<f64>, beta: f64) -> Result<Self, String> {
        Self::new(transition, &DVector::from_element(transition.nrows(), beta))
    }

    /// Get the matrix.
    pub fn matrix(&self) -> &DMatrix<f64> {
        &self.matrix
    }

    /// Dimension.
    pub fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    /// Apply the Ruelle operator to a function. All NaN if the length does not
    /// match.
    pub fn apply(&self, f: &DVector<f64>) -> DVector<f64> {
        if f.len() != self.dim() {
            return DVector::from_element(self.dim(), f64::NAN);
        }
        &self.matrix * f
    }

    /// Iterate n times. Entries overflow to infinity for large n and λ > 1.
    pub fn iterate(&self, n: usize) -> RuelleOperator {
        RuelleOperator {
            matrix: linalg::power(&self.matrix, n),
            potential: self.potential.clone(),
        }
    }

    /// The leading eigenvalue (spectral radius), NaN if not found.
    pub fn leading_eigenvalue(&self) -> f64 {
        linalg::perron_root(&self.matrix)
    }

    /// Compute the pressure: P(φ) = log(leading eigenvalue of L_φ).
    pub fn pressure(&self) -> f64 {
        self.leading_eigenvalue().ln()
    }

    /// The positive eigenfunction of the leading eigenvalue, scaled to sum to
    /// one. `None` unless the matrix is irreducible.
    pub fn leading_eigenfunction(&self) -> Option<DVector<f64>> {
        Some(linalg::perron(&self.matrix)?.right)
    }

    /// Compute the dual (adjoint) operator.
    pub fn dual(&self) -> DMatrix<f64> {
        self.matrix.transpose()
    }

    /// The equilibrium measure (left times right Perron eigenvector). `None`
    /// unless the matrix is irreducible.
    pub fn equilibrium_measure(&self) -> Option<DVector<f64>> {
        Some(linalg::perron(&self.matrix)?.measure)
    }

    /// Correlation under the equilibrium measure μ: ∫f · (g after n steps) dμ
    /// − ∫f dμ ∫g dμ, using the Markov chain `P[i][j] = L[i][j] h[j] / (λ h[i])`.
    pub fn correlation(&self, f: &DVector<f64>, g: &DVector<f64>, n: usize) -> Option<f64> {
        if f.len() != self.dim() || g.len() != self.dim() {
            return None;
        }
        let p = linalg::perron(&self.matrix)?;
        let chain = DMatrix::from_fn(self.dim(), self.dim(), |i, j| {
            self.matrix[(i, j)] * p.right[j] / (p.root * p.right[i])
        });
        let later = linalg::power(&chain, n) * g;
        let joint = p.measure.dot(&f.component_mul(&later));
        let value = joint - p.measure.dot(f) * p.measure.dot(g);
        value.is_finite().then_some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_ruelle_identity() {
        let t = DMatrix::identity(2, 2);
        let phi = DVector::from_vec(vec![0.0, 0.0]);
        let r = RuelleOperator::new(&t, &phi).unwrap();
        let v = DVector::from_vec(vec![1.0, 2.0]);
        assert_relative_eq!(r.apply(&v), v, epsilon = 1e-10);
    }

    #[test]
    fn test_ruelle_with_potential() {
        let t = DMatrix::identity(2, 2);
        let phi = DVector::from_vec(vec![1.0_f64.ln(), 1.0_f64.ln()]);
        let r = RuelleOperator::new(&t, &phi).unwrap();
        let v = DVector::from_vec(vec![1.0, 1.0]);
        let result = r.apply(&v);
        // exp(ln(1)) * 1 = 1 for each
        assert_relative_eq!(result[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(result[1], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_leading_eigenvalue() {
        let t = DMatrix::identity(2, 2);
        let phi = DVector::from_vec(vec![0.0, 0.0]);
        let r = RuelleOperator::new(&t, &phi).unwrap();
        let lambda = r.leading_eigenvalue();
        assert_relative_eq!(lambda, 1.0, epsilon = 1e-4);
    }

    #[test]
    fn test_pressure_zero_potential() {
        let t = DMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5]);
        let phi = DVector::from_vec(vec![0.0, 0.0]);
        let r = RuelleOperator::new(&t, &phi).unwrap();
        let p = r.pressure();
        // P(0) = log(spectral radius of transition)
        assert!(p.abs() < 1.0);
    }

    #[test]
    fn test_equilibrium_measure_sums_to_one() {
        let t = DMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5]);
        let phi = DVector::from_vec(vec![0.0, 0.0]);
        let r = RuelleOperator::new(&t, &phi).unwrap();
        let mu = r.equilibrium_measure().unwrap();
        let sum: f64 = mu.iter().sum();
        assert_relative_eq!(sum, 1.0, epsilon = 1e-8);
    }

    #[test]
    fn test_correlation_decay() {
        let t = DMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5]);
        let phi = DVector::from_vec(vec![0.0, 0.0]);
        let r = RuelleOperator::new(&t, &phi).unwrap();
        let f = DVector::from_vec(vec![1.0, -1.0]);
        let g = DVector::from_vec(vec![1.0, 0.0]);
        let c0 = r.correlation(&f, &g, 0).unwrap();
        let c10 = r.correlation(&f, &g, 10).unwrap();
        // Independent steps: correlation 1/2 now, none later.
        assert_relative_eq!(c0, 0.5, epsilon = 1e-10);
        assert_relative_eq!(c10, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_constant_potential() {
        let t = DMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5]);
        let r = RuelleOperator::with_constant_potential(&t, 0.0).unwrap();
        let v = DVector::from_vec(vec![1.0, 1.0]);
        let result = r.apply(&v);
        // exp(0) * 0.5 * [1+1] = 1.0 for each
        assert_relative_eq!(result[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(result[1], 1.0, epsilon = 1e-10);
    }
}
