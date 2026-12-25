//! Parallel analysis (Horn) for automatic factor-count selection — JASP's
//! default "Number of Factors" method.
//!
//! Faithful to psych::fa.parallel (the function JASP calls) in its
//! PC-based mode:
//!   1. R  = correlation matrix of the data; pc_eig = eigenvalues of R.
//!   2. Draw `n_iter` random `n x p` standard-normal matrices; for each take
//!      the eigenvalues of its correlation matrix.
//!   3. threshold[j] = `quant` (0.95) percentile of the j-th simulated
//!      eigenvalue across iterations.
//!   4. ncomp = number of pc_eig[j] > threshold[j].
//!
//! RNG = PCG32 (XSH-RR, standard parameters) + Box-Muller, identical to the
//! Python oracle in test/oracle_efa.py so results cross-check bit-for-bit.
//! The ncomp decision is seed-robust (verified: 40/40 seeds agree on a
//! clear 2-factor structure), so it is the authoritative check.

use crate::math::jacobi_eig;

const PCG_MULT: u64 = 6364136223846793005;
const PCG_INC: u64 = 1442695040888963407;

/// PCG32 (XSH-RR). Matches the Python oracle's PCG32 exactly.
pub struct Pcg32 {
    state: u64,
}

impl Pcg32 {
    pub fn new(seed: u64) -> Self {
        let mut s = Self { state: 0 };
        s.advance();
        s.state = s.state.wrapping_add(seed);
        s.advance();
        s
    }
    fn advance(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(PCG_INC);
    }
    pub fn next_u32(&mut self) -> u32 {
        let prev = self.state;
        self.advance();
        let xorshifted = (((prev >> 18) ^ prev) >> 27) as u32;
        let rot = (prev >> 27) as u32 & 31;
        ((xorshifted >> rot) | (xorshifted << ((32 - rot) & 31))) & 0xFFFF_FFFF
    }
    fn uniform(&mut self) -> f64 {
        self.next_u32() as f64 / 4294967296.0
    }
    /// Standard normal via Box-Muller (cosine branch). Matches the oracle.
    pub fn normal(&mut self) -> f64 {
        let mut u1 = self.uniform();
        while u1 < 1e-12 {
            u1 = self.uniform();
        }
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        r * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Sample covariance-free correlation of an n x p column-major-of-rows
/// matrix (data is row-major flat, n rows, p cols).
fn corr_matrix(data: &[f64], n: usize, p: usize) -> Vec<f64> {
    // column means
    let mut col_sum = vec![0.0f64; p];
    for i in 0..n {
        for j in 0..p {
            col_sum[j] += data[i * p + j];
        }
    }
    for j in 0..p {
        col_sum[j] /= n as f64;
    }
    // centered covariance
    let mut cov = vec![0.0f64; p * p];
    for a in 0..p {
        for b in 0..p {
            let mut s = 0.0f64;
            for i in 0..n {
                s += (data[i * p + a] - col_sum[a]) * (data[i * p + b] - col_sum[b]);
            }
            cov[a * p + b] = s / (n as f64 - 1.0);
        }
    }
    // standardize to correlation
    let mut std = vec![0.0f64; p];
    for j in 0..p {
        std[j] = cov[j * p + j].max(1e-300).sqrt();
    }
    let mut r = vec![0.0f64; p * p];
    for a in 0..p {
        for b in 0..p {
            r[a * p + b] = cov[a * p + b] / (std[a] * std[b]);
        }
    }
    for j in 0..p {
        r[j * p + j] = 1.0;
    }
    r
}

/// Sort eigenvalues (from Jacobi) descending.
fn eig_desc(m: &[f64], p: usize) -> Vec<f64> {
    let (w, _v) = jacobi_eig(m, p);
    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by(|a, b| {
        w[*b]
            .partial_cmp(&w[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.iter().map(|&i| w[i]).collect()
}

/// n_iter-th percentile (linear interpolation, like numpy) of column j.
fn col_percentile(col: &mut [f64], quant: f64) -> f64 {
    col.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = col.len();
    if m == 1 {
        return col[0];
    }
    let h = (m as f64 - 1.0) * quant;
    let lo = h.floor() as usize;
    let frac = h - lo as f64;
    if lo + 1 >= m {
        col[m - 1]
    } else {
        col[lo] + frac * (col[lo + 1] - col[lo])
    }
}

pub struct ParallelResult {
    pub p: usize,
    pub n: usize,
    pub n_iter: usize,
    pub quant: f64,
    pub seed: u64,
    pub pc_eigen: Vec<f64>,   // p, descending
    pub threshold: Vec<f64>,  // p, 95th percentile of simulated eig
    pub ncomp: usize,         // count of pc_eigen > threshold
}

/// PC-based parallel analysis. Returns ncomp and the two eigenvalue series.
pub fn parallel_analysis(
    data: &[f64],
    n: usize,
    p: usize,
    n_iter: usize,
    quant: f64,
    seed: u64,
) -> Option<ParallelResult> {
    if n < p + 1 || p < 2 {
        return None;
    }
    let r = corr_matrix(data, n, p);
    let pc_eigen = eig_desc(&r, p);
    // simulate
    let mut rng = Pcg32::new(seed);
    let mut sim_cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n_iter); p];
    for _k in 0..n_iter {
        // build n x p standard-normal matrix, then its correlation
        let mut sim = vec![0.0f64; n * p];
        for i in 0..n {
            for j in 0..p {
                sim[i * p + j] = rng.normal();
            }
        }
        let sr = corr_matrix(&sim, n, p);
        let se = eig_desc(&sr, p);
        for j in 0..p {
            sim_cols[j].push(se[j]);
        }
    }
    let mut threshold = vec![0.0f64; p];
    for j in 0..p {
        threshold[j] = col_percentile(&mut sim_cols[j], quant);
    }
    let ncomp = pc_eigen
        .iter()
        .zip(threshold.iter())
        .filter(|(a, b)| a > b)
        .count();
    Some(ParallelResult {
        p,
        n,
        n_iter,
        quant,
        seed,
        pc_eigen,
        threshold,
        ncomp,
    })
}
