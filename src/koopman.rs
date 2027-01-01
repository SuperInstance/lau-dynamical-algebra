//! Koopman operator
//!
//! The Koopman operator K acts on observable functions by composition with
//! the dynamics: (Kf)(x) = f(T(x)). It is the adjoint of the transfer operator
//! and provides a linear framework for nonlinear dynamics.

use crate::linalg;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A Koopman operator represented as a matrix over a set of basis observables.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "Raw")]
pub struct KoopmanOperator {
    /// Matrix K where (Kf)_j = Σ_i K[j][i] * f_i
    /// K acts on observables by left-multiplication of the row vector.
    matrix: DMatrix<f64>,
}

#[derive(Deserialize)]
struct Raw {
    matrix: DMatrix<f64>,
}

impl TryFrom<Raw> for KoopmanOperator {
    type Error = String;

    fn try_from(raw: Raw) -> Result<Self, String> {
        Self::new(raw.matrix)
    }
}

impl KoopmanOperator {
    /// Create from a square matrix of finite entries.
    pub fn new(matrix: DMatrix<f64>) -> Result<Self, String> {
        if !linalg::square_finite(&matrix) {
            return Err("Need a square matrix of finite entries".into());
        }
        Ok(Self { matrix })
    }

    /// Create the Koopman operator as the transpose of a transfer operator matrix.
    /// If P is the transfer operator, K = P^T.
    pub fn from_transfer_matrix(transfer: &DMatrix<f64>) -> Result<Self, String> {
        Self::new(transfer.transpose())
    }

    /// Dynamic Mode Decomposition: K = Y X⁺ for snapshots X (time t) and Y
    /// (time t+1), one per column, with X⁺ the pseudoinverse. This is the least
    /// squares fit; it is exact only if a linear map fits the data.
    pub fn from_dmd(x: &DMatrix<f64>, y: &DMatrix<f64>) -> Result<Self, String> {
        if x.shape() != y.shape() || x.is_empty() {
            return Err("X and Y must have the same, non-empty, dimensions".into());
        }
        if x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
            return Err("Data must be finite".into());
        }
        let svd = x
            .clone()
            .try_svd(true, true, f64::EPSILON, 10_000)
            .ok_or("SVD did not settle")?;
        let cut = svd.singular_values.max() * 1e-10;
        let inverse = svd.pseudo_inverse(cut)?;
        Self::new(y * inverse)
    }

    /// Create from a list of trajectories.
    /// trajectories[t][i] = value of observable i at time t.
    pub fn from_trajectories(trajectories: &DMatrix<f64>) -> Result<Self, String> {
        if trajectories.ncols() < 2 {
            return Err("Need at least 2 time steps".into());
        }
        let x = trajectories
            .columns(0, trajectories.ncols() - 1)
            .into_owned();
        let y = trajectories
            .columns(1, trajectories.ncols() - 1)
            .into_owned();
        Self::from_dmd(&x, &y)
    }

    /// Get the underlying matrix.
    pub fn matrix(&self) -> &DMatrix<f64> {
        &self.matrix
    }

    /// Dimension.
    pub fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    /// Apply the Koopman operator to an observable vector. All NaN if the
    /// length does not match.
    pub fn apply(&self, observable: &DVector<f64>) -> DVector<f64> {
        if observable.len() != self.dim() {
            return DVector::from_element(self.dim(), f64::NAN);
        }
        &self.matrix * observable
    }

    /// Compute the n-th iterate K^n.
    pub fn iterate(&self, n: usize) -> KoopmanOperator {
        KoopmanOperator {
            matrix: linalg::power(&self.matrix, n),
        }
    }

    /// All eigenvalues, complex ones included. Empty if they cannot be found.
    pub fn eigenvalues(&self) -> Vec<num_complex::Complex<f64>> {
        linalg::eigenvalues(&linalg::complex(&self.matrix)).unwrap_or_default()
    }

    /// Compute the spectral radius, NaN if not known.
    pub fn spectral_radius(&self) -> f64 {
        linalg::spectral_radius(&linalg::complex(&self.matrix))
    }

    /// Check if the Koopman operator is unitary (measure-preserving dynamics).
    pub fn is_unitary(&self, tol: f64) -> bool {
        let kkt = &self.matrix * &self.matrix.transpose();
        let kk_t = &self.matrix.transpose() * &self.matrix;
        let n = self.dim();
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                if !((kkt[(i, j)] - expected).abs() <= tol
                    && (kk_t[(i, j)] - expected).abs() <= tol)
                {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_koopman_identity() {
        let k = KoopmanOperator::new(DMatrix::identity(3, 3)).unwrap();
        let v = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        assert_relative_eq!(k.apply(&v), v, epsilon = 1e-10);
    }

    #[test]
    fn test_koopman_from_transfer() {
        let p = DMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5]);
        let k = KoopmanOperator::from_transfer_matrix(&p).unwrap();
        // For doubly stochastic, K = P^T = P
        assert_relative_eq!(k.matrix()[(0, 0)], 0.5, epsilon = 1e-10);
        assert_relative_eq!(k.matrix()[(1, 0)], 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_koopman_iteration() {
        let k = KoopmanOperator::new(DMatrix::identity(2, 2)).unwrap();
        let k5 = k.iterate(5);
        assert_relative_eq!(k5.matrix()[(0, 0)], 1.0, epsilon = 1e-10);
        assert_relative_eq!(k5.matrix()[(1, 1)], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_unitary_check() {
        // Rotation by 90 degrees is unitary
        let k =
            KoopmanOperator::new(DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0])).unwrap();
        assert!(k.is_unitary(1e-10));
    }

    #[test]
    fn test_not_unitary() {
        let k = KoopmanOperator::new(DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 0.5])).unwrap();
        assert!(!k.is_unitary(1e-10));
    }

    #[test]
    fn test_spectral_radius() {
        let k = KoopmanOperator::new(DMatrix::from_row_slice(2, 2, &[0.9, 0.1, 0.1, 0.9])).unwrap();
        let sr = k.spectral_radius();
        assert_relative_eq!(sr, 1.0, epsilon = 0.1);
    }

    #[test]
    fn test_apply_preserves_constant_observable() {
        // For stochastic matrix, K applied to constant should give constant
        let p = DMatrix::from_row_slice(2, 2, &[0.6, 0.4, 0.4, 0.6]);
        let k = KoopmanOperator::from_transfer_matrix(&p).unwrap();
        let ones = DVector::from_element(2, 1.0);
        let result = k.apply(&ones);
        assert_relative_eq!(result[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(result[1], 1.0, epsilon = 1e-10);
    }
}
