//! Shared numerics: eigenvalues of any square matrix, and Perron-Frobenius
//! data of non-negative matrices.

use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

type C = Complex<f64>;

pub(crate) fn square_finite(m: &DMatrix<f64>) -> bool {
    m.nrows() == m.ncols() && m.iter().all(|x| x.is_finite())
}

pub(crate) fn nonnegative(m: &DMatrix<f64>) -> bool {
    square_finite(m) && m.iter().all(|&x| x >= 0.0)
}

/// `base^n` by repeated squaring.
pub(crate) fn power<T: nalgebra::ComplexField>(base: &DMatrix<T>, mut n: usize) -> DMatrix<T> {
    let mut result = DMatrix::identity(base.nrows(), base.ncols());
    let mut square = base.clone();
    while n > 0 {
        if n & 1 == 1 {
            result = &result * &square;
        }
        n >>= 1;
        if n > 0 {
            square = &square * &square;
        }
    }
    result
}

/// All eigenvalues, by shifted QR on the Hessenberg form. `None` for a matrix
/// that is not square and finite, or if the iteration does not settle.
pub(crate) fn eigenvalues(m: &DMatrix<C>) -> Option<Vec<C>> {
    let n = m.nrows();
    if n != m.ncols() || m.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return None;
    }
    if n == 0 {
        return Some(vec![]);
    }
    let mut h = m.clone().hessenberg().unpack_h();
    let scale = h.norm().max(f64::MIN_POSITIVE);
    let mut found = Vec::with_capacity(n);
    let mut size = n;
    let mut since = 0;
    for _ in 0..100 * n {
        while size > 0 {
            let last = size - 1;
            let negligible = size == 1
                || h[(last, last - 1)].norm()
                    <= f64::EPSILON
                        * (h[(last, last)].norm() + h[(last - 1, last - 1)].norm())
                            .max(scale * 1e-3);
            if !negligible {
                break;
            }
            found.push(h[(last, last)]);
            size -= 1;
            since = 0;
        }
        if size == 0 {
            return Some(found);
        }
        since += 1;
        let last = size - 1;
        let (a, b) = (h[(last - 1, last - 1)], h[(last - 1, last)]);
        let (c, d) = (h[(last, last - 1)], h[(last, last)]);
        // Wilkinson shift, with an odd one now and then to break symmetry.
        let shift = if since % 12 == 0 {
            d + C::new(c.norm() * 0.75, c.norm() * 0.4)
        } else {
            let half = (a - d) * 0.5;
            let root = (half * half + b * c).sqrt();
            let (x, y) = (d + half + root, d + half - root);
            if (x - d).norm() < (y - d).norm() {
                x
            } else {
                y
            }
        };
        let mut block = h.view((0, 0), (size, size)).into_owned();
        for i in 0..size {
            block[(i, i)] -= shift;
        }
        let (q, r) = block.qr().unpack();
        let mut next = r * q;
        for i in 0..size {
            next[(i, i)] += shift;
        }
        h.view_mut((0, 0), (size, size)).copy_from(&next);
    }
    None
}

pub(crate) fn complex(m: &DMatrix<f64>) -> DMatrix<C> {
    m.map(|x| C::new(x, 0.0))
}

/// Largest eigenvalue modulus, NaN if not known.
pub(crate) fn spectral_radius(m: &DMatrix<C>) -> f64 {
    match eigenvalues(m) {
        Some(e) => e.iter().map(|z| z.norm()).fold(0.0, f64::max),
        None => f64::NAN,
    }
}

/// `reach[i][j]`: there is a path of length at least one from i to j.
fn reachability(m: &DMatrix<f64>) -> Vec<Vec<bool>> {
    let n = m.nrows();
    (0..n)
        .map(|start| {
            let mut seen = vec![false; n];
            let mut stack = vec![start];
            while let Some(i) = stack.pop() {
                for j in 0..n {
                    if m[(i, j)] != 0.0 && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
            seen
        })
        .collect()
}

/// Strongly connected classes of the graph with an edge i -> j when m[i][j] != 0.
/// A state on no cycle is a class of its own.
pub(crate) fn classes(m: &DMatrix<f64>) -> Vec<Vec<usize>> {
    let reach = reachability(m);
    let mut done = vec![false; m.nrows()];
    let mut out = Vec::new();
    for i in 0..m.nrows() {
        if done[i] {
            continue;
        }
        let class: Vec<usize> = (0..m.nrows())
            .filter(|&j| j == i || (reach[i][j] && reach[j][i]))
            .collect();
        for &j in &class {
            done[j] = true;
        }
        out.push(class);
    }
    out
}

pub(crate) fn irreducible(m: &DMatrix<f64>) -> bool {
    m.nrows() > 0 && reachability(m).iter().all(|r| r.iter().all(|&x| x))
}

/// Perron root and right eigenvector of an irreducible non-negative matrix.
/// Collatz-Wielandt bounds show when the root has been found.
fn irreducible_pair(m: &DMatrix<f64>) -> Option<(f64, DVector<f64>)> {
    let n = m.nrows();
    // Adding a multiple of I removes periodicity.
    let shift = m.row_iter().map(|r| r.sum()).fold(0.0, f64::max);
    let mut v = DVector::from_element(n, 1.0 / n as f64);
    for _ in 0..200_000 {
        let w = m * &v;
        let (mut low, mut high) = (f64::INFINITY, 0.0_f64);
        for i in 0..n {
            low = low.min(w[i] / v[i]);
            high = high.max(w[i] / v[i]);
        }
        if high - low <= 1e-12 * high {
            return Some(((low + high) / 2.0, v));
        }
        let next = w + &v * shift;
        let sum = next.sum();
        if !(sum > 0.0 && sum.is_finite()) {
            return None;
        }
        v = next / sum;
    }
    None
}

/// Spectral radius of a non-negative matrix: the largest Perron root over its
/// classes. NaN if the input is not non-negative or the iteration fails.
pub(crate) fn perron_root(m: &DMatrix<f64>) -> f64 {
    if !nonnegative(m) {
        return f64::NAN;
    }
    let mut best = 0.0_f64;
    for class in classes(m) {
        let k = class.len();
        let sub = DMatrix::from_fn(k, k, |i, j| m[(class[i], class[j])]);
        if sub.iter().all(|&x| x == 0.0) {
            continue;
        }
        match irreducible_pair(&sub) {
            Some((root, _)) => best = best.max(root),
            None => return f64::NAN,
        }
    }
    best
}

/// Perron data of an irreducible non-negative matrix.
pub(crate) struct Perron {
    pub root: f64,
    pub right: DVector<f64>,
    /// `left[i] * right[i]`, scaled to sum to one.
    pub measure: DVector<f64>,
}

pub(crate) fn perron(m: &DMatrix<f64>) -> Option<Perron> {
    if !nonnegative(m) || !irreducible(m) {
        return None;
    }
    let (root, right) = irreducible_pair(m)?;
    let (_, left) = irreducible_pair(&m.transpose())?;
    let product = left.component_mul(&right);
    let sum = product.sum();
    (sum > 0.0).then(|| Perron {
        root,
        right,
        measure: product / sum,
    })
}
