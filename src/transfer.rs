//! Transfer operator (Perron-Frobenius operator)
//!
//! The transfer operator (also called the Perron-Frobenius operator) describes
//! how densities evolve under a dynamical system. For a map T: X → X, it acts
//! on density functions f as: (Pf)(y) = Σ_{T(x)=y} f(x) / |T'(x)|.

use crate::linalg;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A transfer operator represented as a stochastic matrix over a finite partition.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "Raw")]
pub struct TransferOperator {
    /// The stochastic matrix P where P[i][j] = Prob(transition from j to i)
    matrix: DMatrix<f64>,
}

#[derive(Deserialize)]
struct Raw {
    matrix: DMatrix<f64>,
}

impl TryFrom<Raw> for TransferOperator {
    type Error = String;

    fn try_from(raw: Raw) -> Result<Self, String> {
        // Powers of a stochastic matrix drift by rounding, so allow for that.
        Self::checked(raw.matrix, 1e-6)
    }
}

impl TransferOperator {
    fn checked(matrix: DMatrix<f64>, tol: f64) -> Result<Self, String> {
        if !linalg::nonnegative(&matrix) || matrix.nrows() == 0 {
            return Err("Need a square matrix of finite, non-negative entries".into());
        }
        for (j, column) in matrix.column_iter().enumerate() {
            let col_sum = column.sum();
            if (col_sum - 1.0).abs() > tol {
                return Err(format!("Column {} sums to {} (expected 1.0)", j, col_sum));
            }
        }
        Ok(Self { matrix })
    }

    /// Create a transfer operator from a stochastic matrix (columns sum to 1).
    pub fn from_stochastic_matrix(matrix: DMatrix<f64>) -> Result<Self, String> {
        Self::checked(matrix, 1e-10)
    }

    /// Create from a transition matrix (rows sum to 1, will transpose).
    pub fn from_row_stochastic(matrix: DMatrix<f64>) -> Result<Self, String> {
        Self::from_stochastic_matrix(matrix.transpose())
    }

    /// Create from a map on the set `0..n`: `map[i] = j` means i maps to j.
    pub fn from_map(map: &[usize], n: usize) -> Result<Self, String> {
        if map.len() != n || n == 0 || map.iter().any(|&j| j >= n) {
            return Err("The map must send each of 0..n into 0..n".into());
        }
        let mut matrix = DMatrix::zeros(n, n);
        for (i, &j) in map.iter().enumerate() {
            matrix[(j, i)] = 1.0;
        }
        Ok(Self { matrix })
    }

    /// Get the underlying matrix.
    pub fn matrix(&self) -> &DMatrix<f64> {
        &self.matrix
    }

    /// Dimension of the operator.
    pub fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    /// Apply the transfer operator to a density vector. All NaN if the length
    /// does not match.
    pub fn apply(&self, density: &DVector<f64>) -> DVector<f64> {
        if density.len() != self.dim() {
            return DVector::from_element(self.dim(), f64::NAN);
        }
        &self.matrix * density
    }

    /// Compute the n-th iterate P^n.
    pub fn iterate(&self, n: usize) -> TransferOperator {
        TransferOperator {
            matrix: linalg::power(&self.matrix, n),
        }
    }

    /// The stationary distribution. `None` when there is more than one (several
    /// closed classes) or it cannot be solved for accurately.
    pub fn invariant_measure(&self) -> Option<DVector<f64>> {
        let n = self.dim();
        // A closed class is one that no mass leaves: columns are sources.
        let closed = linalg::classes(&self.matrix.transpose())
            .into_iter()
            .filter(|class| {
                class.iter().all(|&from| {
                    (0..n).all(|to| self.matrix[(to, from)] == 0.0 || class.contains(&to))
                })
            })
            .count();
        if closed != 1 {
            return None;
        }
        let mut system = &self.matrix - DMatrix::identity(n, n);
        system.row_mut(n - 1).fill(1.0);
        let mut rhs = DVector::zeros(n);
        rhs[n - 1] = 1.0;
        let mut v = system.lu().solve(&rhs)?.map(|x| x.max(0.0));
        v /= v.sum();
        ((&self.matrix * &v - &v).norm() < 1e-9).then_some(v)
    }

    /// Whether every state can reach every other.
    pub fn is_irreducible(&self) -> bool {
        linalg::irreducible(&self.matrix)
    }

    /// Compute the Perron-Frobenius eigenvalue (spectral radius).
    pub fn perron_frobenius_eigenvalue(&self) -> f64 {
        linalg::perron_root(&self.matrix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_identity_transfer() {
        let p = TransferOperator::from_stochastic_matrix(DMatrix::identity(3, 3)).unwrap();
        let v = DVector::from_vec(vec![0.2, 0.3, 0.5]);
        let result = p.apply(&v);
        assert_relative_eq!(v, result, epsilon = 1e-10);
    }

    #[test]
    fn test_from_map() {
        // A 2-cycle on {0, 1}
        let p = TransferOperator::from_map(&[1, 0], 2).unwrap();
        assert_eq!(p.matrix()[(1, 0)], 1.0);
        assert_eq!(p.matrix()[(0, 1)], 1.0);
    }

    #[test]
    fn test_stochastic_columns() {
        let p = TransferOperator::from_map(&[1, 2, 0], 3).unwrap();
        let m = p.matrix();
        for j in 0..3 {
            let col_sum: f64 = (0..3).map(|i| m[(i, j)]).sum();
            assert_relative_eq!(col_sum, 1.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_invariant_measure_uniform() {
        // Fully connected with equal weights
        let m = DMatrix::from_element(3, 3, 1.0 / 3.0);
        let p = TransferOperator::from_stochastic_matrix(m).unwrap();
        let mu = p.invariant_measure().unwrap();
        for i in 0..3 {
            assert_relative_eq!(mu[i], 1.0 / 3.0, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_iteration() {
        let p = TransferOperator::from_map(&[1, 0], 2).unwrap();
        let p2 = p.iterate(2);
        // P^2 should be identity for a 2-cycle
        assert_relative_eq!(p2.matrix()[(0, 0)], 1.0, epsilon = 1e-10);
        assert_relative_eq!(p2.matrix()[(1, 1)], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_perron_frobenius_eigenvalue() {
        let m = DMatrix::from_row_slice(2, 2, &[0.7, 0.3, 0.3, 0.7]);
        let p = TransferOperator::from_row_stochastic(m).unwrap();
        let lambda = p.perron_frobenius_eigenvalue();
        assert_relative_eq!(lambda, 1.0, epsilon = 1e-4);
    }

    #[test]
    fn test_invalid_stochastic() {
        let m = DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 1.0, 0.0]);
        assert!(TransferOperator::from_stochastic_matrix(m).is_err());
    }

    #[test]
    fn test_apply_preserves_total() {
        let p = TransferOperator::from_map(&[1, 2, 0], 3).unwrap();
        let v = DVector::from_vec(vec![0.2, 0.3, 0.5]);
        let result = p.apply(&v);
        let total: f64 = result.iter().sum();
        assert_relative_eq!(total, 1.0, epsilon = 1e-10);
    }
}
