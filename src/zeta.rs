//! Dynamical zeta function det(I − zT)⁻¹
//!
//! The dynamical zeta function encodes periodic orbit information of a dynamical
//! system. For a transfer operator T, ζ(z) = det(I − zT)⁻¹.

use crate::linalg;
use nalgebra::DMatrix;
use num_complex::Complex;
use serde::{Deserialize, Serialize};

/// Dynamical zeta function associated with an operator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicalZeta {
    /// The transfer operator matrix.
    operator: DMatrix<f64>,
}

impl DynamicalZeta {
    /// Create from a transfer operator matrix.
    pub fn new(operator: DMatrix<f64>) -> Self {
        Self { operator }
    }

    /// Evaluate ζ(z) = 1 / det(I − zT). Infinite at a pole, NaN if the
    /// operator is not square.
    pub fn evaluate(&self, z: Complex<f64>) -> Complex<f64> {
        let det = self.determinant(z);
        if det == Complex::new(0.0, 0.0) {
            Complex::new(f64::INFINITY, 0.0)
        } else {
            det.inv()
        }
    }

    /// Compute det(I − zT).
    pub fn determinant(&self, z: Complex<f64>) -> Complex<f64> {
        match self.i_minus(z) {
            Some(m) => m.determinant(),
            None => Complex::new(f64::NAN, f64::NAN),
        }
    }

    fn i_minus(&self, z: Complex<f64>) -> Option<DMatrix<Complex<f64>>> {
        linalg::square_finite(&self.operator).then(|| {
            let n = self.operator.nrows();
            DMatrix::identity(n, n) - self.operator.map(|x| z * Complex::new(x, 0.0))
        })
    }

    /// Compute log ζ(z).
    pub fn log_zeta(&self, z: Complex<f64>) -> Complex<f64> {
        self.evaluate(z).ln()
    }

    /// Poles of ζ: the reciprocals of the eigenvalues of T, complex ones
    /// included. Eigenvalues under 1e-10 of the matrix size count as zero; a
    /// defective zero eigenvalue can still show up as large spurious poles.
    pub fn poles(&self) -> Vec<Complex<f64>> {
        let all = linalg::eigenvalues(&linalg::complex(&self.operator)).unwrap_or_default();
        let cut = 1e-10 * self.operator.norm();
        all.into_iter()
            .filter(|z| z.norm() > cut)
            .map(|z| z.inv())
            .collect()
    }

    /// d/dz log ζ(z) = tr((I − zT)⁻¹ T). `None` at a pole or for unusable input.
    pub fn derivative_log_zeta(&self, z: Complex<f64>) -> Option<Complex<f64>> {
        let inverse = self.i_minus(z)?.try_inverse()?;
        Some((inverse * linalg::complex(&self.operator)).trace())
    }

    /// Taylor coefficients of log ζ at 0: c_n = Tr(T^n)/n for n up to `order`.
    /// `None` for a non-square operator or an order over 100 000.
    pub fn taylor_coefficients(&self, order: usize) -> Option<Vec<f64>> {
        if order > 100_000 || !linalg::square_finite(&self.operator) {
            return None;
        }
        let mut coeffs = Vec::new();
        let mut tn = self.operator.clone();
        for n in 1..=order {
            coeffs.push(tn.trace() / n as f64);
            tn = &self.operator * &tn;
        }
        Some(coeffs)
    }

    /// Reciprocal of the spectral radius of T, NaN if not known.
    pub fn radius_of_convergence(&self) -> f64 {
        1.0 / linalg::spectral_radius(&linalg::complex(&self.operator))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::DVector;

    #[test]
    fn test_zeta_at_zero() {
        let t = DMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5]);
        let zeta = DynamicalZeta::new(t);
        // ζ(0) = 1/det(I) = 1
        let val = zeta.evaluate(Complex::new(0.0, 0.0));
        assert_relative_eq!(val.re, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_determinant_at_zero() {
        let t = DMatrix::identity(2, 2);
        let zeta = DynamicalZeta::new(t);
        let det = zeta.determinant(Complex::new(0.0, 0.0));
        assert_relative_eq!(det.re, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_taylor_coefficients_identity() {
        let t = DMatrix::identity(2, 2);
        let zeta = DynamicalZeta::new(t);
        let coeffs = zeta.taylor_coefficients(3).unwrap();
        // Tr(I^n) = 2 for all n, so c_n = 2/n
        assert_relative_eq!(coeffs[0], 2.0, epsilon = 1e-10);
        assert_relative_eq!(coeffs[1], 1.0, epsilon = 1e-10);
        assert_relative_eq!(coeffs[2], 2.0 / 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_poles_identity() {
        let t = DMatrix::identity(2, 2);
        let zeta = DynamicalZeta::new(t);
        let poles = zeta.poles();
        // Eigenvalues of I are 1, so poles should be at z=1
        assert!(poles.iter().any(|p| (p.re - 1.0).abs() < 0.1));
    }

    #[test]
    fn test_radius_of_convergence() {
        let t = DMatrix::from_diagonal(&DVector::from_vec(vec![0.5, 0.3]));
        let zeta = DynamicalZeta::new(t);
        let r = zeta.radius_of_convergence();
        assert_relative_eq!(r, 2.0, epsilon = 1e-4);
    }

    #[test]
    fn test_evaluate_real_positive() {
        let t = DMatrix::from_diagonal(&DVector::from_vec(vec![0.5]));
        let zeta = DynamicalZeta::new(t);
        // ζ(z) = 1/(1 - 0.5z)
        let val = zeta.evaluate(Complex::new(1.0, 0.0));
        assert_relative_eq!(val.re, 2.0, epsilon = 1e-10);
    }
}
