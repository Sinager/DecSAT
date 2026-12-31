//! Inmarsat IsatData Pro (IDP) forward bursts on a VFO, and the wider
//! bursts of the same network that are most likely OGx, its successor.
//! Receive only: the bursts are found, demodulated and measured, and their
//! signalling words read. The payload is not decoded (its code, interleaver
//! and scrambler are not known to us).
//!
//! What is published: IDP's to-mobile channel is OQPSK, 3000 symbols/s, RRC
//! 0.5, in 0.5 s subframes, ten to a 5 s block (Square Peg DC-390304, the
//! IDP physical layer test requirements). Everything else here was measured
//! on recordings of Alphasat (Inmarsat-4A F4) around 1540 MHz, three
//! carriers of each kind, 2026-12-31:
//!
//! * Bits lie on the rails in turn, I first: bit n is a_n j^(n mod 2).
//! * A burst holds a unique word near its middle and, spread over it at a
//!   fixed step, pairs of bits that carry a signalling word: it differs from
//!   carrier to carrier, and (weak bursts on a carrier) from beam to beam.
//! * | [`Format`]   | symbols/s | bits | unique word | pairs, step  |
//!   |--------------|-----------|------|-------------|--------------|
//!   | [`IDP`]      | 3000      | 2984 | 124 bits    | 21 + 10, 70  |
//!   | [`SHORT`]    | 8000      | 1000 | 120 bits    | 11, 42       |
//!   | [`LONG`]     | 8000      | 2000 | 80 bits     | 16, 62       |
//!   | [`FAST`]     | 16000     | 2000 | as [`LONG`] | 16, 62       |
//! * [`SHORT`] and [`FAST`] share a centre, [`LONG`] is 6.25 kHz below it.
//!   The three keep IDP's 5 s cycle, on a 62.5 ms grid.
//! * Two counters, checked across recordings hours of signal apart: a 4-bit
//!   one of 5 s frames in the word of [`LONG`] and [`FAST`], and a 5-bit one
//!   of 32 s periods, in clear, in IDP's bursts.
//!
//! That the wider bursts are OGx is a deduction (the same 5 s cycle and the
//! same block of spectrum), not something a document says.
//!
//! The receiver: each format has a channel, resampled to 4 samples a bit.
//! At every half bit the unique word is taken off the samples and what is
//! left, a tone when a burst is there, looked for with an FFT, so the
//! carrier may be anywhere in the VFO's middle. Once a strong burst gives
//! the carrier, the search runs behind the matched filter there alone.

use std::collections::VecDeque;
use std::io::{LineWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use decsat_core::Iq;
use decsat_dsp::rrc::rrc_taps;
use num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};

/// Samples a bit in a channel (a symbol is two bits).
const SPB: usize = 4;
/// The bursts' roll-off.
const ROLL_OFF: f64 = 0.5;
/// The matched filter's one-sided length, symbols, and in samples.
const MF_SPAN: usize = 6;
const MF_HALF: usize = MF_SPAN * 2 * SPB;
/// Samples taken either side of a burst to demodulate it.
const MARGIN: usize = MF_HALF + 4 * SPB;
/// The unique word search's FFT.
const NFFT: usize = 128;
/// The FFT for a burst's fine carrier offset.
const FINE_NFFT: usize = 8192;
/// Bits the phase is averaged over (a Hann window).
const PHASE_BITS: usize = 301;
/// The network's cycle, s.
pub const CYCLE_S: f64 = 5.0;
/// MER (dB) from which a burst counts as strong: of the beam the antenna is
/// in. The recordings' were 15–25 dB, the other beams' 2–8 dB.
const STRONG_MER_DB: f32 = 10.0;
/// Share of the unique word's bits that may be wrong in a burst.
const UW_BAD_MAX: f32 = 0.3;
/// The least baseband rates: for IDP, and for the wider bursts.
pub const LEAST_RATE: f64 = 8_000.0;
pub const LEAST_WIDE_RATE: f64 = 30_000.0;
/// The widths of a VFO for each, Hz.
pub const IDP_VFO_BW: f64 = 8_000.0;
pub const WIDE_VFO_BW: f64 = 30_000.0;
/// How far below the other two the 1000-symbol 8 kBd bursts are, Hz.
pub const LONG_BELOW_HZ: f64 = 6_250.0;
/// Log lines and constellation points kept.
const LINES: usize = 300;
const SCATTER: usize = 1500;
/// A slot of the cycle not heard for this long, s, is dropped.
const SLOT_KEPT_S: f64 = 30.0;
/// No strong burst for this long, s: not locked, and another carrier may be
/// taken.
const LOST_S: f64 = 12.0;
/// Bursts of one slot start within this of each other, s.
const SAME_SLOT_S: f64 = 0.02;
/// A step in the bursts' grid larger than this, s: samples were lost.
const JUMP_S: f64 = 0.004;

/// A kind of burst: everything the receiver has to know of it.
#[derive(Debug)]
pub struct Format {
    /// In records and on the command line.
    pub key: &'static str,
    /// For people.
    pub name: &'static str,
    pub symbol_rate: f64,
    pub bits: usize,
    uw_at: usize,
    uw: &'static str,
    /// The signalling word's pairs: runs of (first bit, step, pairs).
    pairs: &'static [(usize, usize, usize)],
    /// Bits of the word naming the carrier, where they are apart.
    carrier_bits: Option<usize>,
    /// Bursts start on a grid of this, s.
    grid_s: f64,
    /// Where the carrier is looked for: a centre and how far either side.
    centre_hz: f64,
    reach_hz: f64,
    /// The unique word correlation (0..1) that makes a burst: noise alone
    /// gets there less than once in days.
    threshold: f32,
}

/// The 80-bit unique word [`LONG`] and [`FAST`] share.
const UW80: &str =
    "11011010000001100100001111110000110011010001111110000000011110111100100110101101";

/// IsatData Pro's to-mobile traffic channel.
pub static IDP: Format = Format {
    key: "idp",
    name: "IDP",
    symbol_rate: 3000.0,
    bits: 2984,
    uw_at: 1430,
    uw: "0111010111011010100110011101100010011100010011010011001010101110010001111110010001010000101111011100110010000110100110010001",
    pairs: &[(0, 70, 21), (1558, 70, 10)],
    carrier_bits: None,
    grid_s: 0.5,
    centre_hz: 0.0,
    reach_hz: 1500.0,
    threshold: 0.5,
};

/// 500 symbols at 8 kBd.
pub static SHORT: Format = Format {
    key: "wide-8k-short",
    name: "8k short",
    symbol_rate: 8000.0,
    bits: 1000,
    uw_at: 440,
    uw: "110001001100100111010010111101101111001100110010000101100110000001100010001000110110111001100110111000110011011101010011",
    pairs: &[(0, 42, 11)],
    carrier_bits: Some(16),
    grid_s: 0.0625,
    centre_hz: 0.0,
    reach_hz: 3500.0,
    threshold: 0.5,
};

/// 1000 symbols at 8 kBd, 6.25 kHz below the others.
pub static LONG: Format = Format {
    key: "wide-8k-long",
    name: "8k long",
    symbol_rate: 8000.0,
    bits: 2000,
    uw_at: 960,
    uw: UW80,
    pairs: &[(0, 62, 16)],
    carrier_bits: Some(16),
    grid_s: 0.0625,
    // Either the VFO is on the other two's centre, or midway.
    centre_hz: -LONG_BELOW_HZ / 2.0,
    reach_hz: 4500.0,
    threshold: 0.58,
};

/// 1000 symbols at 16 kBd.
pub static FAST: Format = Format {
    key: "wide-16k",
    name: "16k",
    symbol_rate: 16000.0,
    bits: 2000,
    uw_at: 960,
    uw: UW80,
    pairs: &[(0, 62, 16)],
    carrier_bits: Some(16),
    grid_s: 0.0625,
    centre_hz: 0.0,
    reach_hz: 3500.0,
    threshold: 0.58,
};

/// The wider bursts' formats.
static WIDE: [&Format; 3] = [&SHORT, &LONG, &FAST];

impl Format {
    /// The unique word as ±1.
    fn unique_word(&self) -> Vec<f32> {
        self.uw
            .bytes()
            .map(|c| if c == b'1' { 1.0 } else { -1.0 })
            .collect()
    }

    /// Where the signalling word's bits are in the burst.
    fn word_at(&self) -> Vec<usize> {
        self.pairs
            .iter()
            .flat_map(|&(first, step, n)| {
                (0..n).flat_map(move |k| [first + step * k, first + step * k + 1])
            })
            .collect()
    }

    /// Where the search looks until the carrier is known. IDP's bursts may
    /// all be weak (a carrier of other beams), so it looks behind matched
    /// filters side by side, near enough to lose little; the wider bursts,
    /// as many samples a second to look at as they are, are found by a
    /// strong one first.
    fn search_places(&self) -> Vec<Seen> {
        let seen = |hz| Seen { hz, x: Vec::new() };
        if self.is_wide() {
            return vec![seen(None)];
        }
        let step = 0.2 * self.symbol_rate;
        let n = (self.reach_hz / step).ceil() as i32;
        (-n..=n).map(|k| seen(Some(f64::from(k) * step))).collect()
    }

    fn is_wide(&self) -> bool {
        self.symbol_rate > 3000.0
    }

    /// The number of the 5 s frame (0–15), from the word: bits 23–26, three
    /// of them inverted.
    fn frame_counter(&self, word: &[f32]) -> Option<u8> {
        (self.bits == 2000)
            .then(|| word.get(23..27).map(|w| number(w) ^ 0b1110))
            .flatten()
    }

    /// The number of the 32 s period (0–31), in clear in an IDP burst.
    fn period_counter(&self, z: &[f32]) -> Option<u8> {
        const AT: [usize; 5] = [1595, 1664, 1665, 1734, 1735];
        (!self.is_wide()).then(|| number(&AT.map(|i| z.get(i).copied().unwrap_or(-1.0))))
    }

    /// The word as text, its carrier part apart; `?` for a bit not sure.
    fn word_text(&self, word: &[f32], sure: f32) -> String {
        let mut s: String = word
            .iter()
            .map(|&v| match v {
                v if v.abs() < sure => '?',
                v if v > 0.0 => '1',
                _ => '0',
            })
            .collect();
        if let Some(n) = self.carrier_bits.filter(|&n| n < s.len()) {
            s.insert(n, ' ');
        }
        s
    }
}

/// Soft bits as a number, the first the most significant.
fn number(soft: &[f32]) -> u8 {
    soft.iter().fold(0, |n, &v| (n << 1) | u8::from(v > 0.0))
}

/// One burst, demodulated.
#[derive(Debug, Clone)]
pub struct Burst {
    pub format: &'static Format,
    /// Its start, s of signal since the VFO started.
    pub seconds: f64,
    /// Its carrier's offset from the VFO's centre, Hz.
    pub carrier_hz: f64,
    pub cn0_dbhz: f32,
    pub mer_db: f32,
    /// Bits of the unique word that were wrong.
    pub uw_errors: usize,
    /// Its bits, soft: ±1 on average.
    pub soft: Vec<f32>,
}

impl Burst {
    pub fn strong(&self) -> bool {
        self.mer_db >= STRONG_MER_DB
    }

    /// The signalling word's soft bits.
    fn word(&self) -> Vec<f32> {
        self.format
            .word_at()
            .into_iter()
            .map(|i| self.soft[i])
            .collect()
    }
}

/// Mixes a channel to 0 Hz and resamples it, both filters in one: a
/// windowed sinc, tabulated between the input's samples.
struct Resampler {
    /// Input samples an output one.
    step: f64,
    /// The mixer: radians an input sample, and its phase.
    turn: f64,
    phase: f64,
    /// `PHASES` filters of `taps` taps.
    table: Vec<f32>,
    taps: usize,
    hist: Vec<Iq>,
    pos: f64,
}

const PHASES: usize = 256;

impl Resampler {
    /// From `in_rate` to `out_rate`, `centre_hz` moved to 0 Hz, `pass_hz`
    /// either side of it kept and the stopband `skirt_hz` further out.
    fn new(in_rate: f64, out_rate: f64, centre_hz: f64, pass_hz: f64, skirt_hz: f64) -> Self {
        use std::f64::consts::PI;
        let cut = (pass_hz + skirt_hz / 2.0).min(0.48 * in_rate) / in_rate;
        // A Blackman window's transition is 5.5 bins wide.
        let taps = ((5.5 * in_rate / skirt_hz).ceil() as usize).max(12) / 2 * 2;
        let half = taps as f64 / 2.0;
        let mut table = Vec::with_capacity(PHASES * taps);
        for p in 0..PHASES {
            // Output between inputs half − 1 and half: `mu` after the first.
            let mu = (p as f64 + 0.5) / PHASES as f64;
            let row: Vec<f64> = (0..taps)
                .map(|k| {
                    let t = k as f64 - (half - 1.0) - mu;
                    let x = 2.0 * PI * cut * t;
                    let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                    let w = PI * t / half;
                    let window = 0.42 + 0.5 * w.cos() + 0.08 * (2.0 * w).cos();
                    if t.abs() < half { sinc * window } else { 0.0 }
                })
                .collect();
            let sum: f64 = row.iter().sum();
            table.extend(row.iter().map(|v| (v / sum) as f32));
        }
        Resampler {
            step: in_rate / out_rate,
            turn: -2.0 * PI * centre_hz / in_rate,
            phase: 0.0,
            table,
            taps,
            // The first output is at the first input.
            hist: vec![Iq::new(0.0, 0.0); taps / 2 - 1],
            pos: 0.0,
        }
    }

    fn process(&mut self, iq: &[Iq], out: &mut Vec<Iq>) {
        let mut osc = Complex64::from_polar(1.0, self.phase);
        let turn = Complex64::from_polar(1.0, self.turn);
        self.hist.extend(iq.iter().map(|x| {
            let y = x * Complex32::new(osc.re as f32, osc.im as f32);
            osc *= turn;
            y
        }));
        self.phase = (self.phase + self.turn * iq.len() as f64) % std::f64::consts::TAU;
        while self.pos as usize + self.taps <= self.hist.len() {
            let i = self.pos as usize;
            let p = ((self.pos - i as f64) * PHASES as f64) as usize;
            let h = &self.table[p.min(PHASES - 1) * self.taps..][..self.taps];
            out.push(
                self.hist[i..i + self.taps]
                    .iter()
                    .zip(h)
                    .map(|(x, &c)| x * c)
                    .sum(),
            );
            self.pos += self.step;
        }
        let used = (self.pos as usize).min(self.hist.len());
        self.hist.drain(..used);
        self.pos -= used as f64;
    }
}

/// The noise's power in a channel: a low percentile of its power in short
/// blocks, over the last seconds. It wants a pause between bursts.
#[derive(Default)]
struct Floor {
    sum: f32,
    n: usize,
    blocks: VecDeque<f32>,
    value: Option<f32>,
}

impl Floor {
    fn push(&mut self, y: &[Iq], block: usize) {
        for s in y {
            self.sum += s.norm_sqr();
            self.n += 1;
            if self.n == block {
                self.blocks.push_back(self.sum / block as f32);
                // Two cycles.
                if self.blocks.len() > 320 {
                    self.blocks.pop_front();
                }
                (self.sum, self.n) = (0.0, 0);
                // A second of them, or a burst alone would pass for the noise.
                if self.blocks.len() >= 32 {
                    let mut v: Vec<f32> = self.blocks.iter().copied().collect();
                    v.sort_by(f32::total_cmp);
                    self.value = Some(v[v.len() / 5]);
                }
            }
        }
    }
}

/// The samples behind a filter: the matched one round `hz` from the
/// channel's centre (the samples keep their offset), or none.
struct Seen {
    hz: Option<f64>,
    x: Vec<Iq>,
}

/// One format's receiver.
struct Channel {
    format: &'static Format,
    fs: f64,
    resampler: Resampler,
    /// The channel's noise bandwidth, Hz.
    noise_hz: f64,
    uw: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
    fine: Arc<dyn Fft<f32>>,
    matched: Vec<f32>,
    /// Samples from absolute number `base` on, as resampled.
    y: Vec<Iq>,
    /// The same as the search sees them, once for each place the carrier
    /// is looked for.
    seen: Vec<Seen>,
    base: u64,
    /// The next place the search looks at, in `y`.
    scan: usize,
    /// The best place of a run of them over the threshold.
    best: Option<(usize, f32, f64)>,
    floor: Floor,
    /// The noise behind the matched filter, as last heard.
    noise: Option<f32>,
    /// The carrier, Hz from the channel's centre, and when a strong burst
    /// last was on it.
    lock: Option<(f64, f64)>,
    /// That burst's power behind the matched filter.
    strong_power: f32,
}

impl Channel {
    fn new(format: &'static Format, in_rate: f64, centre_hz: f64) -> Self {
        let rs = format.symbol_rate;
        let fs = 2.0 * SPB as f64 * rs;
        let half = rs * (1.0 + ROLL_OFF) / 2.0;
        let pass = half + format.reach_hz;
        let mut planner = FftPlanner::new();
        Channel {
            format,
            fs,
            resampler: Resampler::new(in_rate, fs, centre_hz + format.centre_hz, pass, 0.4 * rs),
            noise_hz: 2.0 * (pass + 0.2 * rs).min(0.48 * in_rate),
            uw: format.unique_word(),
            fft: planner.plan_fft_forward(NFFT),
            fine: planner.plan_fft_forward(FINE_NFFT),
            matched: rrc_taps(2.0 * SPB as f64, ROLL_OFF, MF_SPAN),
            y: Vec::new(),
            seen: format.search_places(),
            base: 0,
            scan: 0,
            best: None,
            floor: Floor::default(),
            noise: None,
            strong_power: 0.0,
            lock: None,
        }
    }

    fn push(&mut self, iq: &[Iq], out: &mut Vec<Burst>) {
        self.resampler.process(iq, &mut self.y);
        self.filter();
        self.search(out);
    }

    /// Bring what the search sees up to `y`, and hear the noise in it.
    fn filter(&mut self) {
        let to = self.y.len().saturating_sub(MF_HALF);
        let heard = self.seen[self.seen.len() / 2].x.len();
        for s in &mut self.seen {
            let Some(hz) = s.hz else {
                s.x.extend_from_slice(&self.y[s.x.len()..]);
                continue;
            };
            let taps = turned(&self.matched, hz / self.fs);
            for i in s.x.len()..to {
                // Rust note: `saturating_sub` stops at 0, so the first
                // samples of all, with nothing before them, use what there is.
                let from = i.saturating_sub(MF_HALF);
                let skipped = from + MF_HALF - i;
                s.x.push(filtered(&self.y[from..=i + MF_HALF], &taps[skipped..]));
            }
        }
        let middle = &self.seen[self.seen.len() / 2].x;
        self.floor.push(&middle[heard..], (self.fs * 0.03) as usize);
        if let Some(n) = self.floor.value {
            // The unit-energy matched filter passes N0 × fs of the noise:
            // the floor itself, or if heard without it, over the channel's
            // width.
            self.noise = Some(match self.seen[self.seen.len() / 2].hz {
                Some(_) => n,
                None => n * (self.fs / self.noise_hz) as f32,
            });
        }
    }

    /// Look for unique words where a whole burst round one is in the buffer.
    fn search(&mut self, out: &mut Vec<Burst>) {
        let ahead = (self.format.bits - self.format.uw_at) * SPB + MARGIN;
        let end = self.seen.iter().map(|s| s.x.len()).min().unwrap_or(0);
        while self.scan + ahead < end {
            let at = self.scan;
            // Checked every 8 bits: noise alone from here on is passed over.
            if at.is_multiple_of(8 * SPB) && self.best.is_none() && self.quiet(at) {
                self.scan += 8 * SPB;
                continue;
            }
            let (c, hz) = self.correlate(at);
            if c >= self.format.threshold && self.best.is_none_or(|b| c > b.1) {
                self.best = Some((at, c, hz));
            }
            self.scan += SPB / 2;
            // The best place within a few bits is the burst's.
            let Some((p, _, hz)) = self.best.filter(|b| at >= b.0 + 8 * SPB) else {
                continue;
            };
            self.best = None;
            let Some((b, power)) = self.demodulate(p, hz) else {
                continue;
            };
            // The next burst's unique word is a burst's length on.
            self.scan = self.scan.max(p + (self.format.bits - 16) * SPB);
            if b.strong() {
                self.take_lock(b.carrier_hz - self.format.centre_hz, b.seconds, power);
            }
            out.push(b);
        }
        // Kept: a burst's first part before the next place looked at.
        let behind = self.format.uw_at * SPB + MARGIN + 16 * SPB;
        let first = self.best.map_or(self.scan, |b| b.0.min(self.scan));
        let drop = first.saturating_sub(behind).min(end);
        if drop > 4096 {
            self.y.drain(..drop);
            for s in &mut self.seen {
                s.x.drain(..drop.min(s.x.len()));
            }
            self.base += drop as u64;
            self.scan -= drop;
            if let Some(b) = &mut self.best {
                b.0 -= drop;
            }
        }
    }

    /// Whether a unique word in the next 8 bits would be in noise alone, by
    /// the power there. Only on a carrier known, and with a floor well under
    /// its strong bursts: without a pause to hear the noise in, the floor is
    /// the signal's own.
    fn quiet(&self, at: usize) -> bool {
        // The weakest bursts found stand twice as high.
        const OVER: f32 = 1.35;
        let Some(noise) = self.noise.filter(|&n| n < 0.2 * self.strong_power) else {
            return false;
        };
        if self.lock.is_none() {
            return false;
        }
        let word = self.uw.len() * SPB;
        let Some(x) = self.seen[0].x.get(at + 8 * SPB..at + word) else {
            return false;
        };
        let power: f32 = x.iter().step_by(SPB).map(|s| s.norm_sqr()).sum();
        power * (SPB as f32) < OVER * noise * x.len() as f32
    }

    /// A strong burst's carrier: the search moves behind the matched filter
    /// there, unless it follows another carrier that is still on.
    fn take_lock(&mut self, hz: f64, now: f64, power: f32) {
        match &mut self.lock {
            Some((f, at)) if (*f - hz).abs() < 0.01 * self.format.symbol_rate => {
                *at = now;
                self.strong_power = power;
            }
            Some((_, at)) if now - *at < LOST_S => {}
            _ => {
                self.lock = Some((hz, now));
                self.strong_power = power;
                self.floor = Floor::default();
                self.seen = vec![Seen {
                    hz: Some(hz),
                    x: Vec::new(),
                }];
                self.filter();
            }
        }
    }

    /// The unique word's correlation with the samples from `at` on (its
    /// first bit there), 0..1, at the carrier offset that gives the most,
    /// and that offset (Hz from the channel's centre).
    fn correlate(&self, at: usize) -> (f32, f64) {
        self.seen
            .iter()
            .map(|s| self.correlate_in(&s.x[at..]))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((0.0, 0.0))
    }

    fn correlate_in(&self, x: &[Iq]) -> (f32, f64) {
        let mut buf = [Complex32::new(0.0, 0.0); NFFT];
        let mut power = 0.0;
        for ((b, &u), s) in buf.iter_mut().zip(&self.uw).zip(x.iter().step_by(SPB)) {
            *b = s * u;
            power += s.norm_sqr();
        }
        // The odd bits are on Q.
        for b in buf.iter_mut().skip(1).step_by(2) {
            *b = Complex32::new(b.im, -b.re);
        }
        if power <= 0.0 {
            return (0.0, 0.0);
        }
        let mut scratch = [Complex32::new(0.0, 0.0); NFFT];
        self.fft
            .process_outofplace_with_scratch(&mut buf, &mut scratch, &mut []);
        let spec = scratch;
        let (k, top) = (0..NFFT)
            .map(|k| {
                // A carrier midway between two bins splits over them, with
                // opposite signs: their difference holds it.
                let split = (spec[k] - spec[(k + 1) % NFFT]).norm_sqr() / 2.0;
                (k, spec[k].norm_sqr().max(split))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0));
        // The offset by the parabola on the largest bin there.
        let p = |k: usize| spec[k % NFFT].norm();
        let k = if p(k + 1) > p(k) { k + 1 } else { k };
        let (a, b, c) = (p(k + NFFT - 1), p(k), p(k + 1));
        let shift = f64::from((0.5 * (a - c) / (a - 2.0 * b + c).min(-1e-12)).clamp(-0.5, 0.5));
        let k = (k % NFFT) as f64
            - if k % NFFT < NFFT / 2 {
                0.0
            } else {
                NFFT as f64
            };
        let bin = 2.0 * self.format.symbol_rate / NFFT as f64;
        (
            (top / (power * self.uw.len() as f32)).sqrt(),
            (k + shift) * bin,
        )
    }

    /// Demodulate the burst whose unique word starts at `at`, its carrier
    /// `hz` from the channel's centre; with its power behind the matched
    /// filter.
    fn demodulate(&self, at: usize, hz: f64) -> Option<(Burst, f32)> {
        let f = self.format;
        let from = at.checked_sub(f.uw_at * SPB + MARGIN)?;
        let seg = self.y.get(from..from + f.bits * SPB + 2 * MARGIN)?;
        // Carrier off, the unique word's middle at phase 0; matched filter.
        let w = -std::f64::consts::TAU * hz / self.fs;
        let mid = (MARGIN + (f.uw_at + self.uw.len() / 2) * SPB) as f64;
        let taps = turned(&self.matched, hz / self.fs);
        let x: Vec<Iq> = (MF_HALF..seg.len() - MF_HALF)
            .map(|i| {
                let s = filtered(&seg[i - MF_HALF..=i + MF_HALF], &taps);
                let a = (w * (i as f64 - mid)) % std::f64::consts::TAU;
                s * Complex32::from_polar(1.0, a as f32)
            })
            .collect();
        // Rust note: `x[0]` is `seg[MF_HALF]`, so bit 0 is at this index.
        let zero = (MARGIN - MF_HALF) as f64;
        let bit = |n: usize, off: f64| sample(&x, zero + (n * SPB) as f64 + off);
        // Timing: where the unique word sums to the most.
        let uw_sum = |off: f64| -> f32 {
            self.uw
                .iter()
                .enumerate()
                .map(|(k, &u)| rail(bit(f.uw_at + k, off), f.uw_at + k) * u)
                .sum::<Iq>()
                .norm()
        };
        let around: Vec<f32> = (-4..=4).map(|o| uw_sum(f64::from(o))).collect();
        let (k, _) = around[1..8]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))?;
        let (a, b, c) = (around[k], around[k + 1], around[k + 2]);
        let off = k as f64 - 3.0 + f64::from(0.5 * (a - c) / (a - 2.0 * b + c).min(-1e-12));
        let mut z: Vec<Iq> = (0..f.bits).map(|n| rail(bit(n, off), n)).collect();
        let power = z.iter().map(|s| s.norm_sqr()).sum::<f32>() / f.bits as f32;
        // What is left of the carrier offset, from the squared bits (their
        // data gone), then the phase along the burst the same way.
        let left = self.fine_offset(&z);
        let turn = -std::f64::consts::TAU * left / (2.0 * f.symbol_rate);
        let centre = (f.uw_at + self.uw.len() / 2) as f64;
        for (n, s) in z.iter_mut().enumerate() {
            *s *= Complex32::from_polar(1.0, (turn * (n as f64 - centre)) as f32);
        }
        let phase = phases(&z);
        let mut soft: Vec<f32> = z
            .iter()
            .zip(&phase)
            .map(|(s, &p)| (s * Complex32::from_polar(1.0, -p)).re)
            .collect();
        let uw_at = f.uw_at..f.uw_at + self.uw.len();
        let sign: f32 = soft[uw_at.clone()]
            .iter()
            .zip(&self.uw)
            .map(|(a, b)| a * b)
            .sum();
        let mean = soft.iter().map(|v| v.abs()).sum::<f32>() / f.bits as f32;
        if mean <= 0.0 {
            return None;
        }
        let scale = sign.signum() / mean;
        soft.iter_mut().for_each(|v| *v *= scale);
        let uw_errors = soft[uw_at]
            .iter()
            .zip(&self.uw)
            .filter(|(a, b)| *a * *b < 0.0)
            .count();
        if uw_errors as f32 > UW_BAD_MAX * self.uw.len() as f32 {
            return None;
        }
        let error = soft.iter().map(|v| (v.abs() - 1.0).powi(2)).sum::<f32>() / f.bits as f32;
        let mer_db = -10.0 * error.max(1e-9).log10();
        let burst = Burst {
            format: f,
            seconds: (self.base + from as u64) as f64 / self.fs + (MARGIN as f64 + off) / self.fs,
            carrier_hz: hz + left + f.centre_hz,
            cn0_dbhz: self.cn0(power, mer_db),
            mer_db,
            uw_errors,
            soft,
        };
        Some((burst, power))
    }

    /// C/N0 from the burst's power behind the matched filter and the noise
    /// between bursts; for a weak burst, or with no pause to hear the noise
    /// in, from its MER (2 Eb/N0 when noise is all there is).
    fn cn0(&self, power: f32, mer_db: f32) -> f32 {
        let from_mer = mer_db - 3.0 + 10.0 * (2.0 * self.format.symbol_rate as f32).log10();
        let Some(n) = self.noise.filter(|&n| n > 0.0) else {
            return from_mer;
        };
        let ratio = power / n - 1.0;
        if mer_db < STRONG_MER_DB || ratio < 4.0 {
            return from_mer;
        }
        // It also takes α/4 off the signal's power.
        // The MER, which other faults only lower, is the least it can be.
        let share = 1.0 - ROLL_OFF as f32 / 4.0;
        (10.0 * (ratio * self.format.symbol_rate as f32 / share).log10()).max(from_mer)
    }

    /// The carrier offset left in a burst's bits, Hz, from their squares.
    fn fine_offset(&self, z: &[Iq]) -> f64 {
        let mut buf: Vec<Complex32> = z.iter().map(|s| s * s).collect();
        buf.resize(FINE_NFFT, Complex32::new(0.0, 0.0));
        self.fine.process(&mut buf);
        let rs = self.format.symbol_rate;
        // Squared, an offset shows doubled.
        let bin = 2.0 * rs / FINE_NFFT as f64 / 2.0;
        let span = (1.2 * rs / self.uw.len() as f64 / bin).ceil() as isize;
        let p = |k: isize| buf[k.rem_euclid(FINE_NFFT as isize) as usize].norm();
        let k = (-span..=span)
            .max_by(|&a, &b| p(a).total_cmp(&p(b)))
            .unwrap_or(0);
        let (a, b, c) = (p(k - 1), p(k), p(k + 1));
        let d = 0.5 * (a - c) / (a - 2.0 * b + c).min(-1e-12);
        (k as f64 + f64::from(d.clamp(-0.5, 0.5))) * bin
    }
}

/// The matched filter moved to a carrier `f` cycles a sample off 0.
fn turned(taps: &[f32], f: f64) -> Vec<Complex32> {
    let mid = (taps.len() / 2) as f64;
    taps.iter()
        .enumerate()
        .map(|(k, &t)| {
            // The sample k − mid after the output's: its carrier phase off,
            // the output's own left on.
            let a = -std::f64::consts::TAU * f * (k as f64 - mid);
            Complex32::from_polar(1.0, a as f32) * t
        })
        .collect()
}

/// One output of a filter: the sum of `y` times `taps`.
fn filtered(y: &[Iq], taps: &[Complex32]) -> Iq {
    y.iter().zip(taps).map(|(s, t)| s * t).sum()
}

/// `x` between its samples.
fn sample(x: &[Iq], at: f64) -> Iq {
    let i = (at.floor() as usize).clamp(1, x.len() - 3);
    decsat_dsp::timing::cubic(x[i - 1], x[i], x[i + 1], x[i + 2], (at - i as f64) as f32)
}

/// Bit `n`'s rail turned onto the real axis.
fn rail(s: Iq, n: usize) -> Iq {
    if n.is_multiple_of(2) {
        s
    } else {
        Iq::new(s.im, -s.re)
    }
}

/// The phase at each bit, from the squared bits averaged over
/// [`PHASE_BITS`]; the sign stays open.
fn phases(z: &[Iq]) -> Vec<f32> {
    let half = PHASE_BITS / 2;
    let window: Vec<f32> = (0..PHASE_BITS)
        .map(|k| {
            let x = std::f32::consts::PI * (k + 1) as f32 / (PHASE_BITS + 1) as f32;
            x.sin().powi(2)
        })
        .collect();
    let sq: Vec<Iq> = z.iter().map(|s| s * s).collect();
    let mut last = 0.0f32;
    let mut out: Vec<f32> = Vec::with_capacity(z.len());
    for n in 0..z.len() {
        let from = n.saturating_sub(half);
        let to = (n + half + 1).min(z.len());
        let sum: Iq = sq[from..to]
            .iter()
            .zip(&window[from + half - n..])
            .map(|(s, &w)| s * w)
            .sum();
        let mut a = sum.arg();
        if n > 0 {
            a += std::f32::consts::TAU * ((last - a) / std::f32::consts::TAU).round();
        }
        last = a;
        out.push(a / 2.0);
    }
    out
}

/// One line of the log.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IdpLine {
    /// Seconds of signal since the VFO started.
    pub seconds: f64,
    pub text: String,
}

/// A place in the 5 s cycle where bursts come.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct IdpSlot {
    /// The bursts' kind ([`Format::name`]) and length, s.
    pub format: String,
    pub length_s: f64,
    /// Where in the cycle they start, s (the cycle's own start is not known).
    pub at_s: f64,
    /// Bursts seen, and when the last was, s of signal.
    pub bursts: u64,
    pub last_s: f64,
    pub cn0_dbhz: f32,
    pub mer_db: f32,
    pub strong: bool,
    /// The signalling word over the last bursts, `?` where not sure.
    pub word: String,
    /// The word's soft bits, averaged.
    #[serde(skip)]
    soft: Vec<f32>,
}

/// What the UI shows.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct IdpView {
    /// No burst seen yet.
    pub searching: bool,
    /// A strong burst in the last seconds.
    pub locked: bool,
    /// The bursts are the wider ones (most likely OGx), not IDP's.
    pub wide: bool,
    /// The last strong burst's symbol rate, Bd.
    pub symbol_rate: f64,
    /// The carrier's offset from the VFO's centre, Hz (of the wider bursts:
    /// the centre [`SHORT`] and [`FAST`] share).
    pub carrier_hz: f64,
    /// Of the strong bursts, averaged.
    pub cn0_dbhz: f32,
    pub mer_db: f32,
    /// Strong and weak bursts, and the strong ones by kind.
    pub strong: u64,
    pub weak: u64,
    pub kinds: Vec<(String, u64)>,
    /// The strong bursts' unique words: bits, and those that were wrong.
    pub uw_bits: u64,
    pub uw_errors: u64,
    /// The 5 s frame's number (0–15), from the wider bursts, and the 32 s
    /// period's (0–31), from IDP's.
    pub frame: Option<u8>,
    pub period: Option<u8>,
    /// Steps in the bursts' timing: samples lost before the VFO.
    pub time_jumps: u64,
    /// The cycle's slots in use, in order.
    pub slots: Vec<IdpSlot>,
    pub lines: Vec<IdpLine>,
    /// Constellation: the soft bits in rail pairs, so OQPSK shows as four
    /// clusters.
    #[serde(skip)]
    pub scatter: Vec<Iq>,
    pub message: String,
    /// The VFO is too narrow for a carrier.
    pub too_narrow: bool,
    /// The file being recorded, and its records.
    pub recording: Option<(PathBuf, u64)>,
}

pub struct IdpSession {
    in_rate: f64,
    samples: u64,
    channels: Vec<Channel>,
    view: IdpView,
    slots: Vec<(&'static Format, IdpSlot)>,
    lines: VecDeque<IdpLine>,
    scatter: VecDeque<Iq>,
    last_strong: Option<f64>,
    /// Each kind's place on its grid at its last strong burst, s.
    grids: Vec<(&'static Format, f64)>,
    file: Option<(LineWriter<std::fs::File>, PathBuf, u64)>,
}

impl IdpSession {
    /// A receiver for a VFO's baseband at `in_rate`: IDP, and in a VFO wide
    /// enough for them the wider bursts too.
    pub fn new(in_rate: f64) -> Self {
        let mut formats: Vec<&'static Format> = Vec::new();
        if in_rate >= LEAST_RATE {
            formats.push(&IDP);
        }
        if in_rate >= LEAST_WIDE_RATE {
            formats.extend(WIDE);
        }
        Self::with(&formats, in_rate, 0.0)
    }

    /// One for `formats`, their carrier looked for round `centre_hz`.
    fn with(formats: &[&'static Format], in_rate: f64, centre_hz: f64) -> Self {
        let channels: Vec<Channel> = formats
            .iter()
            .map(|f| Channel::new(f, in_rate, centre_hz))
            .collect();
        IdpSession {
            in_rate,
            samples: 0,
            view: IdpView {
                searching: true,
                too_narrow: channels.is_empty(),
                ..Default::default()
            },
            channels,
            slots: Vec::new(),
            lines: VecDeque::new(),
            scatter: VecDeque::new(),
            last_strong: None,
            grids: Vec::new(),
            file: None,
        }
    }

    /// Write a JSON record a burst to `dir` while `on`: a file
    /// `{tag}_idp_{unix time}.jsonl`.
    pub fn set_recording(&mut self, on: bool, dir: &Path, tag: &str) {
        match (on, self.file.is_some()) {
            (true, false) => {
                let stamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs());
                let path = dir.join(format!("{tag}_idp_{stamp}.jsonl"));
                let _ = std::fs::create_dir_all(dir);
                if let Ok(f) = std::fs::File::create(&path) {
                    self.file = Some((LineWriter::new(f), path, 0));
                }
            }
            (false, true) => self.file = None,
            _ => {}
        }
    }

    /// Feed the VFO's baseband.
    pub fn push(&mut self, iq: &[Iq]) {
        for b in self.demodulate(iq) {
            self.take(&b);
        }
    }

    /// The bursts `iq` completes, in the order they started.
    fn demodulate(&mut self, iq: &[Iq]) -> Vec<Burst> {
        self.samples += iq.len() as u64;
        let mut found = Vec::new();
        // A VFO is on one or the other: with the wider bursts found, IDP's
        // are not looked for.
        let wide = self
            .channels
            .iter()
            .any(|c| c.format.is_wide() && c.lock.is_some());
        for c in &mut self.channels {
            if c.format.is_wide() || !wide {
                c.push(iq, &mut found);
            }
        }
        found.sort_by(|a, b| a.seconds.total_cmp(&b.seconds));
        found
    }

    fn seconds(&self) -> f64 {
        self.samples as f64 / self.in_rate
    }

    fn log(&mut self, seconds: f64, text: String) {
        if self.lines.len() == LINES {
            self.lines.pop_front();
        }
        self.lines.push_back(IdpLine { seconds, text });
    }

    fn take(&mut self, b: &Burst) {
        let f = b.format;
        let word = b.word();
        let (frame, period) = (f.frame_counter(&word), f.period_counter(&b.soft));
        self.view.searching = false;
        if b.strong() {
            self.watch_grid(b);
            self.view.strong += 1;
            self.last_strong = Some(b.seconds);
            self.view.wide = f.is_wide();
            self.view.symbol_rate = f.symbol_rate;
            self.view.carrier_hz = centre_of(b);
            self.view.uw_bits += f.uw.len() as u64;
            self.view.uw_errors += b.uw_errors as u64;
            let first = self.view.strong == 1;
            let mean = |old: f32, new: f32| if first { new } else { 0.9 * old + 0.1 * new };
            self.view.cn0_dbhz = mean(self.view.cn0_dbhz, b.cn0_dbhz);
            self.view.mer_db = mean(self.view.mer_db, b.mer_db);
            match self.view.kinds.iter_mut().find(|k| k.0 == f.name) {
                Some(k) => k.1 += 1,
                None => self.view.kinds.push((f.name.into(), 1)),
            }
            // A new counter value: once a log line.
            if frame.is_some() && frame != self.view.frame {
                self.view.frame = frame;
            }
            if period.is_some() && period != self.view.period {
                self.view.period = period;
                self.log(
                    b.seconds,
                    format!("32 s period {}", period.unwrap_or_default()),
                );
            }
            for p in b.soft.as_chunks::<2>().0.iter().step_by(4) {
                self.scatter.push_back(Iq::new(p[0], p[1]));
            }
            while self.scatter.len() > SCATTER {
                self.scatter.pop_front();
            }
        } else {
            self.view.weak += 1;
        }
        self.slot(b, &word);
        if let Some((w, _, n)) = &mut self.file {
            // The word and counters of a weak burst are given as read: its
            // MER says how far to trust them.
            let record = serde_json::json!({
                "record": "burst",
                "seconds": (b.seconds * 1e6).round() / 1e6,
                "format": f.key,
                "symbol_rate": f.symbol_rate,
                "carrier_offset_hz": (b.carrier_hz * 10.0).round() / 10.0,
                "cn0_dbhz": (f64::from(b.cn0_dbhz) * 100.0).round() / 100.0,
                "mer_db": (f64::from(b.mer_db) * 100.0).round() / 100.0,
                "strong": b.strong(),
                "uw_errors": b.uw_errors,
                "uw_bits": f.uw.len(),
                "signalling": f.word_text(&word, 0.0),
                "frame_5s": frame,
                "period_32s": period,
            });
            if writeln!(w, "{record}").is_ok() {
                *n += 1;
            }
        }
    }

    /// Bursts of a kind keep to a grid; a step in it is time lost before
    /// the VFO (dropped samples), and the slots found so far are off.
    fn watch_grid(&mut self, b: &Burst) {
        let f = b.format;
        let at = b.seconds.rem_euclid(f.grid_s);
        let Some(g) = self.grids.iter_mut().find(|g| std::ptr::eq(g.0, f)) else {
            self.grids.push((f, at));
            return;
        };
        let step = (at - g.1 + f.grid_s / 2.0).rem_euclid(f.grid_s) - f.grid_s / 2.0;
        g.1 = at;
        if step.abs() > JUMP_S {
            // The other kinds see the same step at their next burst.
            self.grids.retain(|g| std::ptr::eq(g.0, f));
            self.slots.clear();
            self.view.time_jumps += 1;
            self.log(
                b.seconds,
                format!(
                    "timing step of {:+.1} ms on the {:.1} ms grid: samples were lost",
                    step * 1e3,
                    f.grid_s * 1e3
                ),
            );
        }
    }

    /// Put a burst in its slot of the cycle.
    fn slot(&mut self, b: &Burst, word: &[f32]) {
        let f = b.format;
        let at = b.seconds.rem_euclid(CYCLE_S);
        let known = self.slots.iter().position(|(sf, s)| {
            let d = (at - s.at_s + CYCLE_S / 2.0).rem_euclid(CYCLE_S) - CYCLE_S / 2.0;
            std::ptr::eq(*sf, f) && d.abs() < SAME_SLOT_S
        });
        let i = known.unwrap_or_else(|| {
            self.slots.push((
                f,
                IdpSlot {
                    format: f.name.into(),
                    length_s: f.bits as f64 / (2.0 * f.symbol_rate),
                    cn0_dbhz: b.cn0_dbhz,
                    mer_db: b.mer_db,
                    soft: word.to_vec(),
                    ..Default::default()
                },
            ));
            self.slots.len() - 1
        });
        let s = &mut self.slots[i].1;
        // The clocks differ by some ppm: the slot follows.
        s.at_s = at;
        s.bursts += 1;
        s.last_s = b.seconds;
        s.cn0_dbhz += 0.2 * (b.cn0_dbhz - s.cn0_dbhz);
        s.mer_db += 0.2 * (b.mer_db - s.mer_db);
        s.strong = s.mer_db >= STRONG_MER_DB;
        for (a, w) in s.soft.iter_mut().zip(word) {
            *a += 0.25 * (w - *a);
        }
        s.word = f.word_text(&s.soft, 0.25);
        if known.is_none() {
            let text = format!(
                "{} slot at {at:.2} s of the cycle · {:.1} dB-Hz · MER {:.1} dB · {}",
                f.name, b.cn0_dbhz, b.mer_db, self.slots[i].1.word
            );
            self.log(b.seconds, text);
        }
    }

    pub fn view(&self) -> IdpView {
        let now = self.seconds();
        let mut v = self.view.clone();
        v.locked = self.last_strong.is_some_and(|t| now - t < LOST_S);
        v.slots = self
            .slots
            .iter()
            .filter(|(_, s)| now - s.last_s < SLOT_KEPT_S)
            .map(|(_, s)| s.clone())
            .collect();
        v.slots.sort_by(|a, b| a.at_s.total_cmp(&b.at_s));
        v.lines = self.lines.iter().cloned().collect();
        v.scatter = self.scatter.iter().copied().collect();
        v.recording = self.file.as_ref().map(|(_, p, n)| (p.clone(), *n));
        let kind = if v.wide { "wide bursts (OGx?)" } else { "IDP" };
        v.message = if v.too_narrow {
            format!(
                "VFO too narrow ({:.1} kHz of IQ): widen it to 8 kHz for IDP, 30 kHz for the wider bursts",
                self.in_rate / 1e3
            )
        } else if v.searching {
            "looking for IsatData Pro bursts".into()
        } else if v.strong == 0 {
            format!("weak bursts only ({}), of other beams most likely", v.weak)
        } else {
            format!(
                "{kind} · {} bursts, {} weak · C/N0 {:.1} dB-Hz · MER {:.1} dB",
                v.strong, v.weak, v.cn0_dbhz, v.mer_db
            )
        };
        v
    }
}

/// The centre a VFO wants for a burst's carrier, Hz.
fn centre_of(b: &Burst) -> f64 {
    if std::ptr::eq(b.format, &LONG) {
        b.carrier_hz + LONG_BELOW_HZ
    } else {
        b.carrier_hz
    }
}

/// The widest VFO Identify looks for these bursts in, Hz.
pub const LOOK_MAX_HZ: f64 = 60_000.0;
/// A look this long, s, holds a strong burst wherever in the cycle it
/// starts (the recordings' longest pause was 2.5 s).
pub const LISTEN_S: f64 = 4.0;

/// What [`look`] found.
#[derive(Debug, Clone)]
pub struct Found {
    pub wide: bool,
    pub symbol_rate: f64,
    /// The centre a VFO wants, Hz.
    pub carrier_hz: f64,
    pub mer_db: f32,
    /// The burst's soft bits in rail pairs.
    pub scatter: Vec<Iq>,
}

/// Is there a carrier of these bursts in `x`, the baseband of a VFO
/// `width_hz` wide at `rate`? Looked for at the VFO's centre, then round
/// `band_centre_hz`. One strong burst says yes: its unique word whole (or
/// all but), which noise and other carriers do not give.
pub fn look(x: &[Iq], rate: f64, width_hz: f64, band_centre_hz: f64) -> Option<Found> {
    if width_hz > LOOK_MAX_HZ {
        return None;
    }
    // Those a VFO this wide can hold whole: one drawn round the wider
    // bursts' lower part alone is named by it.
    let formats: Vec<&'static Format> = [&IDP, &SHORT, &LONG, &FAST]
        .into_iter()
        .filter(|f| rate >= LEAST_RATE.max(1.8 * f.symbol_rate))
        .collect();
    let near = |centre: f64| {
        let mut s = IdpSession::with(&formats, rate, centre);
        let found = x
            .chunks(1 << 14)
            .flat_map(|c| s.demodulate(c))
            .filter(|b| b.strong() && b.uw_errors * 25 <= b.format.uw.len())
            .max_by(|a, b| a.mer_db.total_cmp(&b.mer_db))?;
        Some(Found {
            wide: found.format.is_wide(),
            symbol_rate: found.format.symbol_rate,
            carrier_hz: centre + centre_of(&found),
            mer_db: found.mer_db,
            scatter: found
                .soft
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| Iq::new(p[0], p[1]))
                .collect(),
        })
    };
    near(0.0).or_else(|| (band_centre_hz.abs() > 500.0).then(|| near(band_centre_hz))?)
}

/// The width of a VFO for the bursts `symbol_rate` belongs to.
pub fn vfo_width(symbol_rate: Option<f64>) -> f64 {
    if symbol_rate.is_some_and(|rs| rs > 1.5 * IDP.symbol_rate) {
        WIDE_VFO_BW
    } else {
        IDP_VFO_BW
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Reproducible noise (xorshift), uniform and Gaussian.
    pub(crate) struct Rng(u64);

    impl Rng {
        pub(crate) fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
        }

        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn gauss(&mut self) -> f64 {
            (-2.0 * (1.0 - self.uniform()).ln()).sqrt()
                * (std::f64::consts::TAU * self.uniform()).cos()
        }
    }

    /// A burst's bits: random, its unique word in place, then `set`.
    fn burst_bits(f: &Format, rng: &mut Rng, set: &[(usize, u8)]) -> Vec<f32> {
        let mut b: Vec<f32> = (0..f.bits)
            .map(|_| if rng.uniform() < 0.5 { -1.0 } else { 1.0 })
            .collect();
        b[f.uw_at..f.uw_at + f.uw.len()].copy_from_slice(&f.unique_word());
        for &(i, v) in set {
            b[i] = if v == 1 { 1.0 } else { -1.0 };
        }
        b
    }

    /// `seconds` of signal at `rate`: bursts of (format, start s, carrier Hz,
    /// C/N0 dB-Hz, bits), in noise of N0 = 1/rate each… (unit power overall).
    pub(crate) fn signal(
        rate: f64,
        seconds: f64,
        bursts: &[(&'static Format, f64, f64, f64, Vec<f32>)],
        rng: &mut Rng,
    ) -> Vec<Iq> {
        let mut x: Vec<Iq> = (0..(rate * seconds) as usize)
            .map(|_| {
                let k = std::f64::consts::FRAC_1_SQRT_2;
                Iq::new((k * rng.gauss()) as f32, (k * rng.gauss()) as f32)
            })
            .collect();
        for (f, start, hz, cn0, bits) in bursts {
            // Pulses 8 samples a symbol, read off between samples.
            const FINE: f64 = 64.0;
            let taps = rrc_taps(FINE, ROLL_OFF, 8);
            let bit_s = 1.0 / (2.0 * f.symbol_rate);
            // Unit-energy pulses, 2 rs of them a second.
            let energy = 10f64.powf(cn0 / 10.0) * bit_s;
            let gain = (energy * FINE * f.symbol_rate / rate).sqrt();
            for (n, &b) in bits.iter().enumerate() {
                let at = start + n as f64 * bit_s;
                let reach = 8.0 / f.symbol_rate;
                let from = ((at - reach) * rate).ceil().max(0.0) as usize;
                let to = (((at + reach) * rate).floor() as usize).min(x.len() - 1);
                for (i, s) in x.iter_mut().enumerate().take(to + 1).skip(from) {
                    let t = (i as f64 / rate - at) * f.symbol_rate * FINE;
                    let k = (t + 8.0 * FINE).round() as usize;
                    let v = gain * f64::from(taps.get(k).copied().unwrap_or(0.0) * b);
                    let p = if n % 2 == 0 {
                        Complex64::new(v, 0.0)
                    } else {
                        Complex64::new(0.0, v)
                    };
                    let turn = std::f64::consts::TAU * hz * i as f64 / rate + 1.0;
                    let y = p * Complex64::from_polar(1.0, turn);
                    *s += Iq::new(y.re as f32, y.im as f32);
                }
            }
        }
        x
    }

    /// Three IDP slots a cycle, as recorded: a carrier for `look` and the
    /// session, at `hz`.
    pub(crate) fn idp_signal(rate: f64, seconds: f64, hz: f64, cn0: f64) -> Vec<Iq> {
        let mut rng = Rng::new(5);
        let mut bursts = Vec::new();
        let mut t = 0.2;
        while t + 0.5 < seconds {
            for at in [0.0, 2.0, 3.0] {
                if t + at + 0.5 < seconds {
                    let bits = burst_bits(&IDP, &mut rng, &[]);
                    bursts.push((&IDP, t + at, hz, cn0, bits));
                }
            }
            t += CYCLE_S;
        }
        signal(rate, seconds, &bursts, &mut rng)
    }

    fn run(x: &[Iq], rate: f64) -> Vec<Burst> {
        let mut s = IdpSession::new(rate);
        x.chunks(3001).flat_map(|c| s.demodulate(c)).collect()
    }

    fn wrong(b: &Burst, sent: &[f32]) -> usize {
        b.soft
            .iter()
            .zip(sent)
            .filter(|(a, s)| *a * *s < 0.0)
            .count()
    }

    #[test]
    fn formats_are_consistent() {
        for f in [&IDP, &SHORT, &LONG, &FAST] {
            let w = f.word_at();
            let uw = f.uw_at..f.uw_at + f.uw.len();
            assert!(uw.end <= f.bits && f.uw.len() <= NFFT, "{}", f.key);
            assert!(
                w.iter().all(|&i| i < f.bits && !uw.contains(&i)),
                "{}",
                f.key
            );
        }
        assert_eq!(IDP.word_at().len(), 62);
        assert_eq!(SHORT.word_at().len(), 22);
        assert_eq!(LONG.word_at().len(), 32);
    }

    /// Every kind, its carrier well off the VFO's centre: all bits right,
    /// and the carrier, start and C/N0 as sent.
    #[test]
    fn demodulates_each_kind() {
        for (f, hz, rate) in [
            (&IDP, 1234.5, 17_066.7),
            (&IDP, -900.0, 62_500.0),
            (&SHORT, 2500.0, 50_000.0),
            (&LONG, -6250.0 + 300.0, 51_200.0),
            (&FAST, -2100.0, 58_514.0),
        ] {
            let mut rng = Rng::new(11);
            let sent = burst_bits(f, &mut rng, &[]);
            let cn0 = 10.0 * (2.0 * f.symbol_rate).log10() + 15.0;
            let x = signal(rate, 1.6, &[(f, 0.7003, hz, cn0, sent.clone())], &mut rng);
            let got = run(&x, rate);
            assert_eq!(got.len(), 1, "{} {}", f.key, got.len());
            let b = &got[0];
            assert!(std::ptr::eq(b.format, f));
            assert_eq!((wrong(b, &sent), b.uw_errors), (0, 0), "{}", f.key);
            assert!(
                (b.carrier_hz - hz).abs() < 1.0,
                "{} {}",
                f.key,
                b.carrier_hz
            );
            assert!((b.seconds - 0.7003).abs() < 1e-4, "{} {}", f.key, b.seconds);
            assert!(
                (f64::from(b.cn0_dbhz) - cn0).abs() < 0.7,
                "{} {} {cn0}",
                f.key,
                b.cn0_dbhz
            );
            assert!(b.strong(), "{} {}", f.key, b.mer_db);
        }
    }

    /// Near the noise the bit errors are OQPSK's own: within a fifth more
    /// than theory at Eb/N0 = 4 dB (1.25 %).
    #[test]
    fn bit_errors_follow_theory() {
        let mut rng = Rng::new(3);
        let cn0 = 10.0 * (2.0 * IDP.symbol_rate).log10() + 4.0;
        let sent: Vec<Vec<f32>> = (0..12).map(|_| burst_bits(&IDP, &mut rng, &[])).collect();
        let bursts: Vec<_> = sent
            .iter()
            .enumerate()
            .map(|(k, b)| (&IDP, 0.3 + k as f64, 400.0, cn0, b.clone()))
            .collect();
        let x = signal(17_066.7, 12.5, &bursts, &mut rng);
        let got = run(&x, 17_066.7);
        assert_eq!(got.len(), 12);
        let bad: usize = got.iter().zip(&sent).map(|(b, s)| wrong(b, s)).sum();
        let ber = bad as f64 / (12 * IDP.bits) as f64;
        assert!((0.010..0.015).contains(&ber), "{ber}");
    }

    /// Weak bursts (another beam's) between strong ones, 21 dB down.
    #[test]
    fn hears_weak_bursts_beside_strong_ones() {
        let mut rng = Rng::new(9);
        let mut bursts = Vec::new();
        for c in 0..4 {
            for (at, cn0) in [(0.2, 59.0), (1.7, 38.0), (2.2, 59.0), (4.2, 38.0)] {
                let bits = burst_bits(&IDP, &mut rng, &[]);
                bursts.push((&IDP, f64::from(c) * CYCLE_S + at, 250.0, cn0, bits));
            }
        }
        let x = signal(17_066.7, 20.0, &bursts, &mut rng);
        let mut s = IdpSession::new(17_066.7);
        x.chunks(4096).for_each(|c| s.push(c));
        let v = s.view();
        assert_eq!(v.strong, 8);
        assert!((6..=8).contains(&v.weak), "{}", v.weak);
        assert_eq!(
            v.slots.iter().map(|s| s.strong).collect::<Vec<_>>(),
            [true, false, true, false]
        );
        assert!(v.locked && v.time_jumps == 0 && !v.wide);
    }

    #[test]
    fn reads_the_counters_and_the_word() {
        let mut rng = Rng::new(21);
        // Period 12, and a 16k burst of frame 3 with a known word.
        let period = [(1595, 0), (1664, 1), (1665, 1), (1734, 0), (1735, 0)];
        let word: Vec<(usize, u8)> = FAST
            .word_at()
            .into_iter()
            .zip("11011000110111100101100110100010".bytes().map(|c| c - b'0'))
            .collect();
        let bursts = [
            (&IDP, 0.2, 0.0, 60.0, burst_bits(&IDP, &mut rng, &period)),
            (&FAST, 1.0, 0.0, 66.0, burst_bits(&FAST, &mut rng, &word)),
        ];
        let x = signal(50_000.0, 1.6, &bursts, &mut rng);
        let mut s = IdpSession::new(50_000.0);
        s.push(&x);
        let v = s.view();
        assert_eq!((v.period, v.frame), (Some(12), Some(3)));
        assert_eq!(v.slots[1].word, "1101100011011110 0101100110100010");
    }

    /// 56 ms lost between two bursts of the same slot, as a recording had.
    #[test]
    fn tells_lost_samples() {
        let rate = 17_066.7;
        let mut x = idp_signal(rate, 10.0, 0.0, 60.0);
        let at = (4.4 * rate) as usize;
        x.drain(at..at + (0.0555 * rate) as usize);
        let mut s = IdpSession::new(rate);
        x.chunks(4096).for_each(|c| s.push(c));
        assert_eq!(s.view().time_jumps, 1);
    }

    #[test]
    fn noise_and_other_carriers_give_nothing() {
        let mut rng = Rng::new(77);
        let x = signal(50_000.0, 10.0, &[], &mut rng);
        assert!(run(&x, 50_000.0).is_empty());
        // OQPSK at IDP's own rate without the unique word.
        let bits: Vec<f32> = (0..24_000)
            .map(|_| if rng.uniform() < 0.5 { -1.0 } else { 1.0 })
            .collect();
        let x = signal(17_000.0, 4.2, &[(&IDP, 0.1, 100.0, 60.0, bits)], &mut rng);
        assert!(run(&x, 17_000.0).is_empty());
    }

    #[test]
    fn look_finds_a_carrier_off_centre() {
        let x = idp_signal(20_000.0, 4.0, 3000.0, 58.0);
        let f = look(&x, 20_000.0, 12_000.0, 2900.0).expect("found");
        assert!(
            !f.wide && (f.carrier_hz - 3000.0).abs() < 2.0,
            "{}",
            f.carrier_hz
        );
        assert!(look(&x, 20_000.0, 100_000.0, 2900.0).is_none());
    }

    #[test]
    fn records_a_line_a_burst() {
        let dir = std::env::temp_dir().join(format!("decsat-idp-test-{}", std::process::id()));
        let mut s = IdpSession::new(17_066.7);
        s.set_recording(true, &dir, "t");
        s.push(&idp_signal(17_066.7, 5.0, 100.0, 60.0));
        let (path, n) = s.view().recording.expect("recording");
        s.set_recording(false, &dir, "t");
        let text = std::fs::read_to_string(&path).expect("read");
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!((n, text.lines().count()), (3, 3));
        let v: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(v["format"], "idp");
        assert_eq!(v["uw_errors"], 0);
        assert_eq!(v["signalling"].as_str().unwrap().len(), 62);
    }

    #[test]
    fn a_narrow_vfo_says_so() {
        let v = IdpSession::new(5_000.0).view();
        assert!(v.too_narrow && v.message.contains("too narrow"));
    }
}
