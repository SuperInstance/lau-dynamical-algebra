//! Lyapunov spectrum
//!
//! The Oseledets multiplicative ergodic theorem guarantees the existence of
//! Lyapunov exponents for almost every trajectory of a dynamical system.
//! This module computes finite-time Lyapunov exponents.

use crate::linalg;
use nalgebra::{DMatrix, DVector};

const ROUNDING: f64 = 1e-12;
use serde::{Deserialize, Serialize};

/// Lyapunov spectrum data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LyapunovSpectrum {
    /// Lyapunov exponents in decreasing order.
    pub exponents: Vec<f64>,
    /// Dimension of the phase space.
    pub dim: usize,
}

impl LyapunovSpectrum {
    /// Finite-time exponents from the Jacobians along a trajectory (QR method),
    /// largest first. A lost direction gives negative infinity. `None` for no
    /// Jacobians, unequal sizes or entries that are not finite.
    pub fn from_jacobians(jacobians: &[DMatrix<f64>]) -> Option<Self> {
        let dim = jacobians.first()?.nrows();
        Self::accumulate(dim, jacobians.len(), jacobians.iter())
    }

    /// The same for one matrix applied `n_iter` times (at most ten million).
    pub fn from_matrix(matrix: &DMatrix<f64>, n_iter: usize) -> Option<Self> {
        if n_iter > 10_000_000 {
            return None;
        }
        let repeated = std::iter::repeat_n(matrix, n_iter);
        Self::accumulate(matrix.nrows(), n_iter, repeated)
    }

    fn accumulate<'a>(
        dim: usize,
        count: usize,
        jacobians: impl Iterator<Item = &'a DMatrix<f64>>,
    ) -> Option<Self> {
        if dim == 0 || count == 0 {
            return None;
        }
        let mut q = DMatrix::identity(dim, dim);
        let mut sums = vec![0.0_f64; dim];
        for jacobian in jacobians {
            if jacobian.nrows() != dim || !linalg::square_finite(jacobian) {
                return None;
            }
            let (q_new, r) = (jacobian * &q).qr().unpack();
            q = q_new;
            for (i, sum) in sums.iter_mut().enumerate() {
                *sum += r[(i, i)].abs().ln();
            }
        }
        let mut exponents: Vec<f64> = sums.iter().map(|s| s / count as f64).collect();
        if exponents.iter().any(|x| x.is_nan()) {
            return None;
        }
        exponents.sort_by(|a, b| b.total_cmp(a));
        Some(Self { exponents, dim })
    }

    /// Sum of all positive Lyapunov exponents (related to entropy via Pesin's formula).
    pub fn positive_sum(&self) -> f64 {
        self.exponents.iter().filter(|&&l| l > 0.0).sum()
    }

    /// Sum of all negative Lyapunov exponents.
    pub fn negative_sum(&self) -> f64 {
        self.exponents.iter().filter(|&&l| l < 0.0).sum()
    }

    /// Largest Lyapunov exponent.
    pub fn max_exponent(&self) -> f64 {
        self.exponents
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Smallest Lyapunov exponent.
    pub fn min_exponent(&self) -> f64 {
        self.exponents.iter().cloned().fold(f64::INFINITY, f64::min)
    }

    /// Whether some exponent is positive beyond rounding. A sign of chaos only
    /// for bounded orbits, which this cannot check.
    pub fn is_chaotic(&self) -> bool {
        self.exponents.iter().any(|&l| l > ROUNDING)
    }

    /// Check if the system is dissipative (sum of exponents < 0).
    pub fn is_dissipative(&self) -> bool {
        self.exponents.iter().sum::<f64>() < -ROUNDING
    }

    /// Check if the system is conservative (sum of exponents ≈ 0).
    pub fn is_conservative(&self, tol: f64) -> bool {
        self.exponents.iter().sum::<f64>().abs() < tol
    }

    /// Σ λ_i⁺. This is the entropy for SRB measures (Pesin); in general it is
    /// only an upper bound (Ruelle).
    pub fn pesin_entropy(&self) -> f64 {
        self.positive_sum()
    }

    /// Kaplan-Yorke (Lyapunov) dimension.
    /// D_KY = j + (Σ_{i=1}^{j} λ_i) / |λ_{j+1}|
    /// where j is the largest index with Σ_{i=1}^{j} λ_i ≥ 0.
    pub fn kaplan_yorke_dimension(&self) -> f64 {
        if self.exponents.iter().any(|x| x.is_nan()) {
            return f64::NAN;
        }
        let mut sorted = self.exponents.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

        let mut sum = 0.0;
        let mut j = 0;
        for (i, &lambda) in sorted.iter().enumerate() {
            if sum + lambda >= -ROUNDING {
                sum += lambda;
                j = i + 1;
            } else {
                break;
            }
        }

        if j == 0 {
            return 0.0;
        }
        if j >= sorted.len() {
            return j as f64;
        }

        let next_lambda = sorted[j];
        if next_lambda.abs() < 1e-20 {
            j as f64
        } else {
            j as f64 + sum / next_lambda.abs()
        }
    }
}

/// Largest-exponent estimate from a time series: the mean log stretch over one
/// step between each point and its nearest neighbour closer than `epsilon`.
/// NaN when there is no such pair or the points differ in size.
pub fn finite_time_lyapunov(time_series: &[DVector<f64>], epsilon: f64) -> f64 {
    let n = time_series.len();
    if n < 2 || time_series.iter().any(|v| v.len() != time_series[0].len()) {
        return f64::NAN;
    }
    let mut total = 0.0;
    let mut count = 0;
    for i in 0..n - 1 {
        let nearest = (0..n - 1)
            .filter(|&j| i.abs_diff(j) > 1)
            .map(|j| ((&time_series[i] - &time_series[j]).norm(), j))
            .filter(|&(d, _)| d > 0.0 && d < epsilon)
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((d0, j)) = nearest {
            let d1 = (&time_series[i + 1] - &time_series[j + 1]).norm();
            if d1 > 0.0 {
                total += (d1 / d0).ln();
                count += 1;
            }
        }
    }
    if count > 0 {
        total / count as f64
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_identity_lyapunov() {
        let i = DMatrix::identity(2, 2);
        let spectrum = LyapunovSpectrum::from_matrix(&i, 100).unwrap();
        assert_relative_eq!(spectrum.max_exponent(), 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_expanding_map() {
        // Diagonal with entries > 1 → positive exponents
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![3.0, 2.0]));
        let spectrum = LyapunovSpectrum::from_matrix(&m, 100).unwrap();
        assert!(spectrum.is_chaotic());
        assert_relative_eq!(spectrum.max_exponent(), 3.0_f64.ln(), epsilon = 0.1);
    }

    #[test]
    fn test_contracting_map() {
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![0.5, 0.3]));
        let spectrum = LyapunovSpectrum::from_matrix(&m, 100).unwrap();
        assert!(!spectrum.is_chaotic());
        assert!(spectrum.is_dissipative());
    }

    #[test]
    fn test_conservative_rotation() {
        // Rotation preserves area: det = 1
        let m = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
        let spectrum = LyapunovSpectrum::from_matrix(&m, 100).unwrap();
        assert!(spectrum.is_conservative(0.1));
    }

    #[test]
    fn test_pesin_entropy() {
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 0.5]));
        let spectrum = LyapunovSpectrum::from_matrix(&m, 100).unwrap();
        let h = spectrum.pesin_entropy();
        assert_relative_eq!(h, 2.0_f64.ln(), epsilon = 0.1);
    }

    #[test]
    fn test_kaplan_yorke_dimension() {
        // For exponents with one positive, one negative
        let spectrum = LyapunovSpectrum {
            exponents: vec![1.0, -2.0],
            dim: 2,
        };
        let d_ky = spectrum.kaplan_yorke_dimension();
        // j=1: Σ = 1.0 ≥ 0 ✓, j=2: Σ = 1.0-2.0 = -1.0 < 0
        // D_KY = 1 + 1.0/|−2.0| = 1.5
        assert_relative_eq!(d_ky, 1.5, epsilon = 1e-10);
    }

    #[test]
    fn test_kaplan_yorke_all_positive() {
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 3.0]));
        let spectrum = LyapunovSpectrum::from_matrix(&m, 100).unwrap();
        let d_ky = spectrum.kaplan_yorke_dimension();
        assert_relative_eq!(d_ky, 2.0, epsilon = 0.1);
    }

    #[test]
    fn test_lyapunov_from_jacobians() {
        let jacobians = vec![
            DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 0.5])),
            DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 0.5])),
        ];
        let spectrum = LyapunovSpectrum::from_jacobians(&jacobians).unwrap();
        assert_eq!(spectrum.dim, 2);
        assert!(spectrum.is_chaotic());
    }

    #[test]
    fn test_empty_jacobians() {
        assert!(LyapunovSpectrum::from_jacobians(&[]).is_none());
    }

    #[test]
    fn test_positive_sum() {
        let spectrum = LyapunovSpectrum {
            exponents: vec![1.0, -0.5, 0.3],
            dim: 3,
        };
        assert_relative_eq!(spectrum.positive_sum(), 1.3, epsilon = 1e-10);
    }

    #[test]
    fn test_negative_sum() {
        let spectrum = LyapunovSpectrum {
            exponents: vec![1.0, -0.5, -0.3],
            dim: 3,
        };
        assert_relative_eq!(spectrum.negative_sum(), -0.8, epsilon = 1e-10);
    }
}
