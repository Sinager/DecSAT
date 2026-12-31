//! The NB-IoT resource grid at 1.92 MS/s: 12 subcarriers of 15 kHz, half a
//! subcarrier off the carrier's centre, normal cyclic prefix.

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

pub const FS: f64 = 1_920_000.0;
pub const NFFT: usize = 128;
/// Samples in a subframe (1 ms) and in a frame.
pub const SUBFRAME: usize = 1920;
pub const FRAME: usize = 10 * SUBFRAME;
/// The FFT window opens this many samples inside the cyclic prefix.
const ADVANCE: usize = 4;

pub type Grid = [[Complex32; 12]; 14];

/// Cyclic prefix of symbol `l` (0–13).
pub const fn cp(l: usize) -> usize {
    if l == 0 || l == 7 { 10 } else { 9 }
}

/// First sample after symbol `l`'s cyclic prefix.
pub fn start(l: usize) -> usize {
    (0..l).map(|i| cp(i) + NFFT).sum::<usize>() + cp(l)
}

fn polar(p: f64) -> Complex32 {
    Complex32::new(p.cos() as f32, p.sin() as f32)
}

fn bin(k: usize) -> usize {
    (k + NFFT - 6) % NFFT
}

/// Modulate one subframe.
pub fn modulate(g: &Grid) -> Vec<Complex32> {
    let ifft = FftPlanner::new().plan_fft_inverse(NFFT);
    let mut out = Vec::with_capacity(SUBFRAME);
    for (l, row) in g.iter().enumerate() {
        let mut b = vec![Complex32::default(); NFFT];
        for (k, &v) in row.iter().enumerate() {
            b[bin(k)] = v;
        }
        ifft.process(&mut b);
        let c = cp(l) as isize;
        out.extend((-c..NFFT as isize).map(|n| {
            b[n.rem_euclid(NFFT as isize) as usize]
                * polar(std::f64::consts::PI * n as f64 / NFFT as f64)
                / (12f32).sqrt()
        }));
    }
    out
}

pub struct Demod {
    fft: Arc<dyn Fft<f32>>,
    half: Vec<Complex32>,
    buf: Vec<Complex32>,
}

impl Demod {
    pub fn new() -> Self {
        Demod {
            fft: FftPlanner::new().plan_fft_forward(NFFT),
            half: (0..NFFT)
                .map(|n| polar(-std::f64::consts::PI * (n as f64 - ADVANCE as f64) / NFFT as f64))
                .collect(),
            buf: vec![Complex32::default(); NFFT],
        }
    }

    /// Demodulate a subframe (`sf` has its [`SUBFRAME`] samples) that starts
    /// `frac` samples after `sf[0]`.
    pub fn subframe(&mut self, sf: &[Complex32], frac: f64) -> Grid {
        let mut g = Grid::default();
        // Undo the early window and the fraction of a sample.
        let ramp: [Complex32; 12] = std::array::from_fn(|k| {
            let f = k as f64 - 6.0;
            polar(2.0 * std::f64::consts::PI * f * (ADVANCE as f64 + frac) / NFFT as f64)
                * ((12f32).sqrt() / NFFT as f32)
        });
        for (l, row) in g.iter_mut().enumerate() {
            let s = start(l) - ADVANCE;
            for ((b, x), h) in self.buf.iter_mut().zip(&sf[s..s + NFFT]).zip(&self.half) {
                *b = x * h;
            }
            self.fft.process(&mut self.buf);
            for (k, v) in row.iter_mut().enumerate() {
                *v = self.buf[bin(k)] * ramp[k];
            }
        }
        g
    }
}

impl Default for Demod {
    fn default() -> Self {
        Self::new()
    }
}

/// Resampler from any rate to [`FS`]: a windowed-sinc low-pass that keeps the
/// carrier's ±90 kHz, on 128 phases.
pub struct Resampler {
    step: f64,
    pos: f64,
    hist: Vec<Complex32>,
    taps: Vec<Vec<f32>>,
    len: usize,
}

const PHASES: usize = 128;

impl Resampler {
    pub fn new(in_rate: f64) -> Self {
        // ±32 µs of filter: a transition of about 60 kHz.
        let half = ((32e-6 * in_rate).ceil() as usize).max(8);
        let len = 2 * half;
        let cut = (125_000.0 / in_rate).min(0.5);
        let taps = (0..=PHASES)
            .map(|p| {
                let mu = p as f64 / PHASES as f64;
                let mut h: Vec<f64> = (0..len)
                    .map(|i| {
                        let t = i as f64 - (half as f64 - 1.0) - mu;
                        let x = 2.0 * cut * t;
                        let sinc = if x.abs() < 1e-9 {
                            1.0
                        } else {
                            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                        };
                        let w = (t / half as f64).clamp(-1.0, 1.0) * std::f64::consts::PI;
                        sinc * (0.42 + 0.5 * w.cos() + 0.08 * (2.0 * w).cos())
                    })
                    .collect();
                let g: f64 = h.iter().sum();
                h.iter_mut().for_each(|x| *x /= g);
                h.into_iter().map(|x| x as f32).collect()
            })
            .collect();
        Resampler {
            step: in_rate / FS,
            pos: 0.0,
            hist: Vec::new(),
            taps,
            len,
        }
    }

    pub fn push(&mut self, iq: &[Complex32], out: &mut Vec<Complex32>) {
        self.hist.extend_from_slice(iq);
        while self.pos as usize + self.len <= self.hist.len() {
            let i = self.pos as usize;
            let p = ((self.pos - i as f64) * PHASES as f64).round() as usize;
            let mut a = Complex32::default();
            for (x, h) in self.hist[i..i + self.len].iter().zip(&self.taps[p]) {
                a += x * h;
            }
            out.push(a);
            self.pos += self.step;
        }
        let used = (self.pos as usize).min(self.hist.len());
        self.hist.drain(..used);
        self.pos -= used as f64;
    }
}
