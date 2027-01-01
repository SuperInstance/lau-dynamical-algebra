//! Subshift of finite type
//!
//! A subshift of finite type (SFT) is defined by a transition matrix A:
//! Σ_A = {x ∈ {0,...,n-1}^ℕ : A[x_i][x_{i+1}] = 1 for all i}.
//! SFTs are fundamental objects in symbolic dynamics.

use crate::linalg;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A subshift of finite type.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "Raw")]
pub struct SubshiftFiniteType {
    /// Adjacency/transition matrix (0-1 entries).
    adjacency: DMatrix<f64>,
    /// Number of symbols.
    n_symbols: usize,
}

#[derive(Deserialize)]
struct Raw {
    adjacency: DMatrix<f64>,
    n_symbols: usize,
}

impl TryFrom<Raw> for SubshiftFiniteType {
    type Error = String;

    fn try_from(raw: Raw) -> Result<Self, String> {
        if raw.n_symbols != raw.adjacency.nrows() {
            return Err("Symbol count does not match the matrix".into());
        }
        Self::new(raw.adjacency)
    }
}

impl SubshiftFiniteType {
    /// Create an SFT from a 0-1 adjacency matrix.
    pub fn new(adjacency: DMatrix<f64>) -> Result<Self, String> {
        let n = adjacency.nrows();
        if adjacency.ncols() != n || n == 0 {
            return Err("Adjacency matrix must be square and not empty".into());
        }
        // Validate entries are 0 or 1
        for i in 0..n {
            for j in 0..n {
                let v = adjacency[(i, j)];
                if v != 0.0 && v != 1.0 {
                    return Err(format!("Entry [{},{}] = {} is not 0 or 1", i, j, v));
                }
            }
        }
        Ok(Self {
            adjacency,
            n_symbols: n,
        })
    }

    /// Create a full shift on n symbols (0 counts as 1).
    pub fn full_shift(n: usize) -> Self {
        let n = n.max(1);
        Self {
            adjacency: DMatrix::from_element(n, n, 1.0),
            n_symbols: n,
        }
    }

    /// Create a golden mean shift (no consecutive 1s on {0, 1}).
    pub fn golden_mean() -> Self {
        Self {
            adjacency: DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 1.0, 0.0]),
            n_symbols: 2,
        }
    }

    /// Get the adjacency matrix.
    pub fn adjacency(&self) -> &DMatrix<f64> {
        &self.adjacency
    }

    /// Number of symbols.
    pub fn n_symbols(&self) -> usize {
        self.n_symbols
    }

    /// Count the number of allowed transitions.
    pub fn n_transitions(&self) -> usize {
        self.adjacency.iter().filter(|&&x| x == 1.0).count()
    }

    /// Count the words of length n. Infinity when too large for `f64`.
    pub fn count_words(&self, n: usize) -> f64 {
        if n == 0 {
            return 1.0;
        }
        let mut counts = DVector::from_element(self.n_symbols, 1.0);
        if n <= 4096 {
            for _ in 1..n {
                counts = &self.adjacency * counts;
                if !counts.iter().all(|x| x.is_finite()) {
                    return f64::INFINITY;
                }
            }
        } else {
            counts = linalg::power(&self.adjacency, n - 1) * counts;
        }
        let total = counts.sum();
        // Infinity times a zero entry gives NaN, and only overflow can do that.
        if total.is_finite() {
            total
        } else {
            f64::INFINITY
        }
    }

    /// Topological entropy, the log of the spectral radius of the adjacency
    /// matrix. Negative infinity when the shift has no infinite sequence.
    pub fn topological_entropy(&self) -> f64 {
        linalg::perron_root(&self.adjacency).ln()
    }

    /// The Markov chain of maximal entropy, `P[i][j] = A[i][j] r[j] / (λ r[i])`,
    /// rows summing to one. `None` unless the shift is irreducible.
    pub fn parry_measure_matrix(&self) -> Option<DMatrix<f64>> {
        let p = linalg::perron(&self.adjacency)?;
        let n = self.n_symbols;
        Some(DMatrix::from_fn(n, n, |i, j| {
            self.adjacency[(i, j)] * p.right[j] / (p.root * p.right[i])
        }))
    }

    /// The stationary distribution of that chain (left times right Perron
    /// eigenvector). `None` unless the shift is irreducible.
    pub fn parry_measure(&self) -> Option<DVector<f64>> {
        Some(linalg::perron(&self.adjacency)?.measure)
    }

    /// Check if a word is allowed.
    pub fn is_allowed_word(&self, word: &[usize]) -> bool {
        word.iter().all(|&s| s < self.n_symbols)
            && word.windows(2).all(|w| self.adjacency[(w[0], w[1])] == 1.0)
    }

    /// All allowed words of a given length, in order. `None` when the list
    /// would be too large (length over 10 000, or over ten million symbols).
    pub fn enumerate_words(&self, length: usize) -> Option<Vec<Vec<usize>>> {
        if length == 0 {
            return Some(vec![vec![]]);
        }
        if length > 10_000 || self.count_words(length) * length as f64 > 1e7 {
            return None;
        }
        // live[k][s]: s can be followed by k more symbols.
        let n = self.n_symbols;
        let mut live = vec![vec![true; n]];
        for k in 1..length {
            let next = (0..n)
                .map(|s| (0..n).any(|t| self.adjacency[(s, t)] == 1.0 && live[k - 1][t]))
                .collect();
            live.push(next);
        }
        let mut result = Vec::new();
        let mut word: Vec<usize> = Vec::new();
        let mut symbol = 0;
        loop {
            let remaining = length - 1 - word.len();
            let next = (symbol..n).find(|&t| {
                live[remaining][t] && word.last().is_none_or(|&s| self.adjacency[(s, t)] == 1.0)
            });
            match next {
                Some(t) if remaining == 0 => {
                    let mut full = word.clone();
                    full.push(t);
                    result.push(full);
                    symbol = t + 1;
                }
                Some(t) => {
                    word.push(t);
                    symbol = 0;
                }
                None => match word.pop() {
                    Some(last) => symbol = last + 1,
                    None => return Some(result),
                },
            }
        }
    }

    /// The zeta function of the SFT, ζ(z) = 1/det(I − zA). Infinite at a pole.
    pub fn zeta_function(&self, z: f64) -> f64 {
        let n = self.n_symbols;
        let i_minus_za = DMatrix::identity(n, n) - self.adjacency.scale(z);
        1.0 / i_minus_za.determinant()
    }

    /// Check if irreducible (strongly connected).
    pub fn is_irreducible(&self) -> bool {
        linalg::irreducible(&self.adjacency)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_full_shift() {
        let sft = SubshiftFiniteType::full_shift(2);
        assert_eq!(sft.n_transitions(), 4);
    }

    #[test]
    fn test_golden_mean() {
        let sft = SubshiftFiniteType::golden_mean();
        assert_eq!(sft.n_transitions(), 3);
    }

    #[test]
    fn test_golden_mean_entropy() {
        let sft = SubshiftFiniteType::golden_mean();
        // h_top = log((1+√5)/2) = log(golden ratio)
        let golden_ratio = (1.0 + 5.0_f64.sqrt()) / 2.0;
        let h = sft.topological_entropy();
        assert_relative_eq!(h, golden_ratio.ln(), epsilon = 0.05);
    }

    #[test]
    fn test_count_words_full_shift() {
        let sft = SubshiftFiniteType::full_shift(2);
        assert_relative_eq!(sft.count_words(3), 8.0, epsilon = 1e-10);
    }

    #[test]
    fn test_count_words_golden_mean() {
        let sft = SubshiftFiniteType::golden_mean();
        // Words of length 3: 000, 001, 010, 100, 101 = 5
        assert_relative_eq!(sft.count_words(3), 5.0, epsilon = 1e-10);
    }

    #[test]
    fn test_allowed_word() {
        let sft = SubshiftFiniteType::golden_mean();
        assert!(sft.is_allowed_word(&[0, 0]));
        assert!(sft.is_allowed_word(&[0, 1]));
        assert!(sft.is_allowed_word(&[1, 0]));
        assert!(!sft.is_allowed_word(&[1, 1]));
    }

    #[test]
    fn test_enumerate_words() {
        let sft = SubshiftFiniteType::golden_mean();
        let words = sft.enumerate_words(2).unwrap();
        assert_eq!(words.len(), 3); // 00, 01, 10
    }

    #[test]
    fn test_parry_measure_sums_to_one() {
        let sft = SubshiftFiniteType::golden_mean();
        let mu = sft.parry_measure().unwrap();
        let sum: f64 = mu.iter().sum();
        assert_relative_eq!(sum, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_zeta_at_zero() {
        let sft = SubshiftFiniteType::golden_mean();
        // det(I - 0*A) = det(I) = 1
        assert_relative_eq!(sft.zeta_function(0.0), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_full_shift_irreducible() {
        let sft = SubshiftFiniteType::full_shift(2);
        assert!(sft.is_irreducible());
    }

    #[test]
    fn test_invalid_adjacency() {
        let m = DMatrix::from_row_slice(2, 2, &[1.0, 0.5, 0.0, 1.0]);
        assert!(SubshiftFiniteType::new(m).is_err());
    }
}
