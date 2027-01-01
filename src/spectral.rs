//! Spectral decomposition
//!
//! Spectral decomposition of operators arising in dynamical systems.
//! Includes eigenvalue computation (complex shifted QR), spectral projections, and functional calculus.

use crate::linalg;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use serde::{Deserialize, Serialize};

/// Spectral data for an operator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectralData {
    /// Approximate eigenvalues.
    pub eigenvalues: Vec<Complex<f64>>,
    /// Corresponding eigenvectors (columns).
    pub eigenvectors: Vec<DVector<Complex<f64>>>,
    /// Spectral radius.
    pub spectral_radius: f64,
}

/// All eigenvalues, largest modulus first, the first `max_eigenvalues` of them
/// with a unit eigenvector each. A defective matrix repeats a vector. For input
/// that is not square and finite, or if the iteration fails, the lists are
/// empty and the radius is NaN.
pub fn spectral_decomposition(matrix: &DMatrix<f64>, max_eigenvalues: usize) -> SpectralData {
    let Some(all) = sorted_eigenvalues(matrix) else {
        return SpectralData {
            eigenvalues: vec![],
            eigenvectors: vec![],
            spectral_radius: f64::NAN,
        };
    };
    let spectral_radius = all.first().map_or(0.0, |z| z.norm());
    let eigenvalues: Vec<_> = all.into_iter().take(max_eigenvalues).collect();
    let eigenvectors = eigenvalues
        .iter()
        .filter_map(|&z| eigenvector(matrix, z))
        .collect();
    SpectralData {
        eigenvalues,
        eigenvectors,
        spectral_radius,
    }
}

fn sorted_eigenvalues(matrix: &DMatrix<f64>) -> Option<Vec<Complex<f64>>> {
    let mut all = linalg::eigenvalues(&linalg::complex(matrix))?;
    all.sort_by(|a, b| {
        (b.norm(), b.re, b.im)
            .partial_cmp(&(a.norm(), a.re, a.im))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Some(all)
}

/// The right singular vector of `A - zI` with the smallest singular value.
fn eigenvector(matrix: &DMatrix<f64>, z: Complex<f64>) -> Option<DVector<Complex<f64>>> {
    let mut shifted = linalg::complex(matrix);
    for i in 0..shifted.nrows() {
        shifted[(i, i)] -= z;
    }
    let svd = shifted.try_svd(false, true, f64::EPSILON, 10_000)?;
    let (at, _) = svd.singular_values.argmin();
    Some(svd.v_t?.row(at).adjoint())
}

/// An eigenvalue of largest modulus (largest real part among equals) and a
/// unit eigenvector. `None` for unusable input.
pub fn dominant_eigenpair(matrix: &DMatrix<f64>) -> Option<(Complex<f64>, DVector<Complex<f64>>)> {
    let z = *sorted_eigenvalues(matrix)?.first()?;
    Some((z, eigenvector(matrix, z)?))
}

/// Spectral (Riesz) projection onto the eigenspace of the real eigenvalue λ.
/// Singular values of `A - λI` up to `tol` times the size of `A` count as zero.
/// `None` if λ is not an eigenvalue or is defective.
pub fn spectral_projection(
    matrix: &DMatrix<f64>,
    eigenvalue: f64,
    tol: f64,
) -> Option<DMatrix<f64>> {
    if !linalg::square_finite(matrix) || matrix.nrows() == 0 || !eigenvalue.is_finite() {
        return None;
    }
    let n = matrix.nrows();
    let shifted = matrix - DMatrix::identity(n, n) * eigenvalue;
    let svd = shifted.try_svd(true, true, f64::EPSILON, 10_000)?;
    let (u, vt) = (svd.u?, svd.v_t?);
    let cut = tol * matrix.norm().max(1.0);
    let zero: Vec<usize> = (0..n).filter(|&i| svd.singular_values[i] <= cut).collect();
    if zero.is_empty() {
        return None;
    }
    // Right and left null vectors.
    let right = DMatrix::from_fn(n, zero.len(), |i, k| vt[(zero[k], i)]);
    let left = DMatrix::from_fn(n, zero.len(), |i, k| u[(i, zero[k])]);
    let overlap = left.transpose() * &right;
    let smallest = overlap
        .clone()
        .try_svd(false, false, f64::EPSILON, 10_000)?;
    if smallest.singular_values.min() < 1e-8 {
        return None;
    }
    Some(right * overlap.try_inverse()? * left.transpose())
}

/// f(A) for a symmetric matrix. `None` if it is not symmetric: use
/// [`matrix_exp`] for the exponential of a general matrix.
pub fn functional_calculus<F>(matrix: &DMatrix<f64>, f: F) -> Option<DMatrix<f64>>
where
    F: Fn(f64) -> f64,
{
    if !linalg::square_finite(matrix) || matrix != &matrix.transpose() {
        return None;
    }
    if matrix.nrows() == 0 {
        return Some(matrix.clone());
    }
    let eigen = matrix.clone().try_symmetric_eigen(f64::EPSILON, 10_000)?;
    let mapped = DMatrix::from_diagonal(&eigen.eigenvalues.map(f));
    Some(&eigen.eigenvectors * mapped * eigen.eigenvectors.transpose())
}

/// exp(A) by scaling and squaring a Taylor series. `None` for input that is not
/// square and finite, or a result that overflows.
pub fn matrix_exp(matrix: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    if !linalg::square_finite(matrix) {
        return None;
    }
    let n = matrix.nrows();
    let norm = matrix.iter().map(|x| x.abs()).sum::<f64>();
    if !norm.is_finite() {
        return None;
    }
    let halvings = if norm > 0.5 {
        (norm / 0.5).log2().ceil() as i32
    } else {
        0
    };
    let small = matrix * 0.5_f64.powi(halvings);
    let mut term = DMatrix::identity(n, n);
    let mut sum = term.clone();
    for k in 1..=18 {
        term = &term * &small / k as f64;
        sum += &term;
    }
    for _ in 0..halvings {
        sum = &sum * &sum;
    }
    sum.iter().all(|x| x.is_finite()).then_some(sum)
}

/// Compute the resolvent (zI - A)⁻¹.
pub fn resolvent(matrix: &DMatrix<f64>, z: Complex<f64>) -> Option<DMatrix<Complex<f64>>> {
    if !linalg::square_finite(matrix) || !z.re.is_finite() || !z.im.is_finite() {
        return None;
    }
    let n = matrix.nrows();
    let z_matrix: DMatrix<Complex<f64>> =
        DMatrix::from_diagonal(&DVector::from_element(n, z)) - linalg::complex(matrix);
    z_matrix.try_inverse()
}

/// Difference between the two largest eigenvalue moduli (the modulus itself for
/// a 1x1 matrix). NaN if not known.
pub fn spectral_gap(matrix: &DMatrix<f64>) -> f64 {
    match sorted_eigenvalues(matrix).as_deref() {
        Some([a, b, ..]) => a.norm() - b.norm(),
        Some([a]) => a.norm(),
        _ => f64::NAN,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_power_iteration_diagonal() {
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![3.0, 1.0]));
        let (lambda, _) = dominant_eigenpair(&m).unwrap();
        assert_relative_eq!(lambda.re, 3.0, epsilon = 1e-4);
    }

    #[test]
    fn test_spectral_radius() {
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, -1.0, 0.5]));
        let data = spectral_decomposition(&m, 3);
        assert_relative_eq!(data.spectral_radius, 2.0, epsilon = 1e-4);
    }

    #[test]
    fn test_functional_calculus_exp() {
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![0.0, 0.0]));
        let exp_m = matrix_exp(&m).unwrap();
        assert_relative_eq!(exp_m[(0, 0)], 1.0, epsilon = 1e-10);
        assert_relative_eq!(exp_m[(1, 1)], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_resolvent() {
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![1.0, 2.0]));
        let r = resolvent(&m, Complex::new(0.0, 0.0)).unwrap();
        assert_relative_eq!(r[(0, 0)].re, -1.0, epsilon = 1e-10);
        assert_relative_eq!(r[(1, 1)].re, -0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_resolvent_singular() {
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![1.0, 2.0]));
        // z = 1 is an eigenvalue, resolvent should be singular
        assert!(resolvent(&m, Complex::new(1.0, 0.0)).is_none());
    }

    #[test]
    fn test_spectral_gap() {
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 1.0]));
        let gap = spectral_gap(&m);
        assert_relative_eq!(gap, 1.0, epsilon = 1e-4);
    }

    #[test]
    fn test_spectral_projection_idempotent() {
        let m = DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 1.0]));
        let p = spectral_projection(&m, 2.0, 1e-10).unwrap();
        let p2 = &p * &p;
        assert_relative_eq!(p[(0, 0)], p2[(0, 0)], epsilon = 1e-8);
    }
}
