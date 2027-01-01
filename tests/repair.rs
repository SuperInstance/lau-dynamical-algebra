//! Regression tests against plain, independent calculations.
use lau_dynamical_algebra::koopman::KoopmanOperator;
use lau_dynamical_algebra::spectral::{matrix_exp, spectral_decomposition};
use lau_dynamical_algebra::subshift::SubshiftFiniteType;
use nalgebra::{DMatrix, DVector};

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 33) % n
    }
    fn matrix(&mut self, n: usize) -> DMatrix<f64> {
        DMatrix::from_fn(n, n, |_, _| self.below(9) as f64 / 4.0 - 1.0)
    }
}

#[test]
fn eigenvalues_have_the_traces_of_the_powers() {
    let mut r = Rng(1);
    for _ in 0..300 {
        let n = 1 + r.below(5) as usize;
        let a = r.matrix(n);
        let e = spectral_decomposition(&a, n).eigenvalues;
        assert_eq!(e.len(), n);
        let mut power = a.clone();
        for k in 1..=3 {
            let sum: f64 = e.iter().map(|z| z.powu(k).re).sum();
            assert!((sum - power.trace()).abs() < 1e-6, "{a} {e:?}");
            power = &power * &a;
        }
    }
}

#[test]
fn a_rotation_has_complex_eigenvalues() {
    let k = KoopmanOperator::new(DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]));
    #[allow(clippy::unnecessary_fallible_conversions)]
    let e = k.unwrap().eigenvalues();
    assert!(e
        .iter()
        .all(|z| z.re.abs() < 1e-12 && (z.im.abs() - 1.0).abs() < 1e-12));
}

#[test]
fn exponential_of_a_nilpotent_matrix() {
    let a = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 0.0, 0.0]);
    let want = DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 0.0, 1.0]);
    assert!((matrix_exp(&a).unwrap() - want).norm() < 1e-12);
}

#[test]
fn parry_chain_is_stochastic_and_stationary() {
    let s = SubshiftFiniteType::golden_mean();
    let p = s.parry_measure_matrix().unwrap();
    let mu: DVector<f64> = s.parry_measure().unwrap();
    for row in p.row_iter() {
        assert!((row.sum() - 1.0).abs() < 1e-10);
    }
    assert!((p.transpose() * &mu - &mu).norm() < 1e-10);
    // phi^2 / (1 + phi^2)
    assert!((mu[0] - 0.723606797749979).abs() < 1e-10);
}

#[test]
fn a_two_cycle_is_irreducible() {
    let a = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
    assert!(SubshiftFiniteType::new(a).unwrap().is_irreducible());
}

#[test]
fn a_one_letter_word_outside_the_alphabet_is_not_allowed() {
    assert!(!SubshiftFiniteType::golden_mean().is_allowed_word(&[7]));
}

#[test]
fn zeta_is_the_reciprocal_determinant() {
    let z = SubshiftFiniteType::full_shift(2).zeta_function(0.25);
    assert!((z - 2.0).abs() < 1e-12);
}
