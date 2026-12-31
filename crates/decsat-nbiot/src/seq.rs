//! The NB-IoT sequences of TS 36.211 clause 10.2 (and 7.2 for the scrambler).

use num_complex::Complex32;
use std::f64::consts::PI;

/// Number of narrowband physical cell identities.
pub const CELLS: usize = 504;

/// `n` bits of the length-31 Gold sequence of TS 36.211 clause 7.2.
pub fn gold(c_init: u32, n: usize) -> Vec<u8> {
    const NC: usize = 1600;
    // Both registers as words: bit i of the word is x(n + i).
    let mut x1 = 1u32;
    let mut x2 = c_init & 0x7FFF_FFFF;
    let mut out = Vec::with_capacity(n);
    for i in 0..NC + n {
        if i >= NC {
            out.push(((x1 ^ x2) & 1) as u8);
        }
        let f1 = (x1 ^ (x1 >> 3)) & 1;
        let f2 = (x2 ^ (x2 >> 1) ^ (x2 >> 2) ^ (x2 >> 3)) & 1;
        x1 = (x1 >> 1) | (f1 << 30);
        x2 = (x2 >> 1) | (f2 << 30);
    }
    out
}

fn polar(phase: f64) -> Complex32 {
    Complex32::new(phase.cos() as f32, phase.sin() as f32)
}

/// NPSS (10.2.7.1): 11 symbols (3 to 13) of 11 subcarriers.
pub fn npss() -> [[Complex32; 11]; 11] {
    const S: [f32; 11] = [1., 1., 1., 1., -1., -1., 1., 1., 1., -1., 1.];
    std::array::from_fn(|l| {
        std::array::from_fn(|n| polar(-PI * 5.0 * (n * (n + 1)) as f64 / 11.0) * S[l])
    })
}

/// NSSS (10.2.7.2) without its cyclic shift: 132 symbols, subcarriers first.
pub fn nsss_base(pci: u16) -> Vec<Complex32> {
    let u = f64::from(pci % 126 + 3);
    // The four binary sequences are rows of the 128-point Hadamard matrix.
    let row = [0usize, 31, 63, 127][usize::from(pci / 126)];
    (0..132usize)
        .map(|n| {
            let sign = if ((n % 128) & row).count_ones() & 1 == 1 {
                -1.0
            } else {
                1.0
            };
            let m = (n % 131) as f64;
            polar(-PI * u * m * (m + 1.0) / 131.0) * sign
        })
        .collect()
}

/// The NSSS cyclic shift for frames nf = 2 × `th` (mod 8).
pub fn nsss_shift(th: usize) -> Vec<Complex32> {
    (0..132)
        .map(|n| polar(-2.0 * PI * (th * n % 4) as f64 / 4.0))
        .collect()
}

/// NRS of `port` in slot `ns` (0–19), symbol `l` (5 or 6): the two
/// subcarriers and their values (10.2.6).
pub fn nrs(pci: u16, ns: usize, l: usize, port: usize) -> [(usize, Complex32); 2] {
    let n = u32::from(pci);
    let c_init = 1024 * (7 * (ns as u32 + 1) + l as u32 + 1) * (2 * n + 1) + 2 * n + 1;
    // The sequence is that of the middle of a 110-block carrier.
    let c = gold(c_init, 2 * 111);
    let v = if (port == 0) == (l == 5) { 0 } else { 3 };
    std::array::from_fn(|m| {
        let i = 109 + m;
        let b = |x: u8| (1.0 - 2.0 * f32::from(x)) * std::f32::consts::FRAC_1_SQRT_2;
        (
            6 * m + (v + usize::from(pci % 6)) % 6,
            Complex32::new(b(c[2 * i]), b(c[2 * i + 1])),
        )
    })
}

/// The NPBCH's per-frame rotation (10.2.4.4): 100 symbols for nf mod 8.
pub fn npbch_rotation(pci: u16, nf8: usize) -> Vec<Complex32> {
    let n = u32::from(pci);
    let k = nf8 as u32 % 8 + 1;
    let c_init = (n + 1)
        .wrapping_mul(k * k * k)
        .wrapping_mul(512)
        .wrapping_add(n);
    gold(c_init, 200)
        .chunks(2)
        .map(|c| match (c[0], c[1]) {
            (0, 0) => Complex32::new(1., 0.),
            (0, _) => Complex32::new(-1., 0.),
            (_, 0) => Complex32::new(0., 1.),
            _ => Complex32::new(0., -1.),
        })
        .collect()
}

/// Scrambler start for an NPDSCH that carries the BCCH (10.2.3.1): SI-RNTI,
/// and the frame in which this repetition starts.
pub fn bcch_c_init(pci: u16, sfn: u32) -> u32 {
    const SI_RNTI: u32 = 0xFFFF;
    SI_RNTI
        .wrapping_mul(1 << 15) // bit 31 falls off, as the register has 31
        .wrapping_add((u32::from(pci) + 1) * (sfn % 1024 % 61 + 1))
        & 0x7FFF_FFFF
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nsss_tells_cells_apart() {
        let a = nsss_base(1);
        for other in [0u16, 2, 127, 253, 379] {
            let b = nsss_base(other);
            let c: Complex32 = a.iter().zip(&b).map(|(x, y)| x * y.conj()).sum();
            assert!(c.norm() / 132.0 < 0.35, "{other}: {}", c.norm() / 132.0);
        }
    }

    #[test]
    fn gold_starts_as_the_bitwise_definition() {
        let (init, n) = (0x0123_4567u32, 64usize);
        let mut x1 = vec![0u8; 1600 + n + 31];
        let mut x2 = x1.clone();
        x1[0] = 1;
        for (i, b) in x2.iter_mut().take(31).enumerate() {
            *b = ((init >> i) & 1) as u8;
        }
        for i in 0..1600 + n {
            x1[i + 31] = x1[i + 3] ^ x1[i];
            x2[i + 31] = x2[i + 3] ^ x2[i + 2] ^ x2[i + 1] ^ x2[i];
        }
        let want: Vec<u8> = (0..n).map(|i| x1[1600 + i] ^ x2[1600 + i]).collect();
        assert_eq!(gold(init, n), want);
    }
}
