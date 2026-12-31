//! The receiver behind a VFO: cell search (NPSS, NSSS), frame tracking, then
//! the broadcast channels, each checked by its CRC.

use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::Arc;

use decsat_core::Iq;
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::cell::{self, SiSchedule};
use crate::ofdm::{self, Demod, FRAME, FS, Grid, Resampler, SUBFRAME};
use crate::rrc::{self, Mib, Sib, Sib1, Sib2, Sib31};
use crate::{fec, seq};

/// The least baseband rate: the carrier is 180 kHz wide.
pub const LEAST_RATE: f64 = 190_000.0;
/// The VFO width to use: the 200 kHz channel.
pub const VFO_BW: f64 = 200_000.0;

/// The search runs on every eighth sample, over this many frames.
const DEC: usize = 8;
const SEARCH_FRAMES: usize = 16;
const SEARCH_FFT: usize = 40_960;
const SEARCH_FRAME: usize = FRAME / DEC;
/// Carrier offsets searched, Hz: past half a subcarrier the NPSS would match
/// one subcarrier along as well.
const SEARCH_HZ: f64 = 10_000.0;
const SEARCH_STEP: f64 = 400.0;
/// The least NPSS correlation (share of the power): to call a candidate, and
/// in one frame to steer by.
const FOUND: f32 = 0.05;
const STEER: f32 = 0.12;
/// Frames without an NPSS before the search starts again.
const LOST: u32 = 60;
/// The NPSS search range in a tracked frame, samples either side.
const REACH: usize = 14;
/// Samples needed past a frame's end.
const MARGIN: usize = 40;
/// NSSS looked at before giving the candidate up.
const NSSS_TRIES: u32 = 60;
/// MIB-NB blocks (80 ms) that fail before the cell search starts again.
const MIB_TRIES: u32 = 48;
/// The satellite's position moves in every message: logged this often (s).
const SIB31_EVERY: f64 = 60.0;
const LINES: usize = 300;
const SCATTER: usize = 1200;

/// One line of what the cell sent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NbiotLine {
    /// Seconds of signal since the VFO started.
    pub seconds: f64,
    pub title: String,
    pub text: String,
}

/// What the UI shows.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NbiotView {
    /// No NB-IoT carrier found (yet, or any more).
    pub searching: bool,
    /// A broadcast block decoded in the last few seconds.
    pub locked: bool,
    pub too_narrow: bool,
    /// Carrier offset from the VFO's centre, Hz.
    pub carrier_hz: f64,
    /// Es/N0 of a resource element, from the reference signals, dB.
    pub es_n0_db: f32,
    /// The physical cell identity.
    pub pci: Option<u16>,
    /// Antenna ports (1 or 2).
    pub ports: u8,
    pub sfn: Option<u16>,
    pub hsfn: Option<u16>,
    pub frames: u64,
    pub mib_good: u64,
    pub mib_bad: u64,
    pub sib1_good: u64,
    pub sib1_bad: u64,
    pub si_good: u64,
    pub si_bad: u64,
    /// Share of the subframes free for terminals that had power in them.
    pub load: Option<f32>,
    pub mib: Option<Mib>,
    pub sib1: Option<Sib1>,
    pub sib2: Option<Sib2>,
    pub sib31: Option<Sib31>,
    /// UTC of the last SIB16-NB, ms of the Unix epoch.
    pub utc_ms: Option<i64>,
    pub lines: Vec<NbiotLine>,
    /// Constellation of the broadcast channels (QPSK), equalised.
    #[serde(skip)]
    pub scatter: Vec<Iq>,
    pub message: String,
}

/// A frame clock found by the NPSS search.
struct Track {
    /// The next frame's start, in samples of the buffer.
    at: f64,
    /// Carrier offset, Hz, and the frame clock's error, samples a frame.
    hz: f64,
    drift: f64,
    frames: u32,
    lost: u32,
}

/// The NSSS metric of every cell, by the frame's parity and the shift the
/// first frame would have.
struct CellSearch {
    acc: Vec<f32>,
    seen: [u32; 2],
    frame: usize,
}

impl CellSearch {
    fn new() -> Self {
        CellSearch {
            acc: vec![0.0; 2 * 4 * seq::CELLS],
            seen: [0; 2],
            frame: 0,
        }
    }
}

/// Soft bits of the MIB-NB's 640 ms period.
#[derive(Default)]
struct MibRx {
    /// Per port hypothesis (one, two), the current 80 ms block.
    block: [Vec<f32>; 2],
    /// Frames of the block gathered.
    have: usize,
    /// Blocks before it, oldest first.
    past: VecDeque<[Vec<f32>; 2]>,
    failed: u32,
}

/// An NPDSCH block being gathered over its subframes.
struct Block {
    llr: Vec<f32>,
    scramble: Vec<u8>,
    need: usize,
}

/// What is known of the cell.
struct Cell {
    pci: u16,
    /// The frame number: modulo 8 from the NSSS until a MIB-NB is read.
    sfn: u32,
    sfn_known: bool,
    hsfn: Option<u32>,
    ports: usize,
    /// Reference signals by slot, symbol (5, 6) and port.
    nrs: Vec<[(usize, Complex32); 2]>,
    npbch: Vec<(usize, usize)>,
    rotation: Vec<Vec<Complex32>>,
    mib_scramble: Vec<u8>,
    data: Vec<(usize, usize)>,
    mib_rx: MibRx,
    sib1_block: Option<Block>,
    /// Soft bits of the repetitions in this 2.56 s period.
    sib1_sum: Vec<f32>,
    si_block: Option<(usize, Block)>,
    si_sum: Vec<f32>,
    schedule: Option<Arc<SiSchedule>>,
    busy: [u32; 2],
}

pub struct NbiotSession {
    in_rate: f64,
    resampler: Resampler,
    y: Vec<Iq>,
    /// Samples dropped from the front of `y` so far.
    base: u64,
    demod: Demod,
    // search
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
    npss: Vec<Complex32>,
    npss_spectrum: Vec<Complex32>,
    // cell search
    nsss: Vec<Complex32>,
    nsss_shift: Vec<Vec<Complex32>>,
    track: Option<Track>,
    search: CellSearch,
    cell: Option<Cell>,
    // results
    view: NbiotView,
    lines: VecDeque<NbiotLine>,
    scatter: VecDeque<Iq>,
    last_good: Option<f64>,
    last_sib31: Option<f64>,
    snr: Option<f32>,
}

/// The NPSS part (symbols 3 to 13) of its subframe, unit energy.
fn npss_wave() -> Vec<Complex32> {
    let mut g = Grid::default();
    for (l, row) in seq::npss().iter().enumerate() {
        g[l + 3][..11].copy_from_slice(row);
    }
    let from = ofdm::start(3) - ofdm::cp(3);
    let mut w = ofdm::modulate(&g)[from..].to_vec();
    let e = w.iter().map(|x| x.norm_sqr()).sum::<f32>().sqrt();
    w.iter_mut().for_each(|x| *x /= e);
    w
}

fn decimate(x: &[Iq]) -> Vec<Iq> {
    x.as_chunks::<DEC>()
        .0
        .iter()
        .map(|c| c.iter().sum::<Iq>() / DEC as f32)
        .collect()
}

/// Rotate `x` by `-hz`, continuously from its first sample.
fn derotate(x: &[Iq], hz: f64) -> Vec<Iq> {
    let w = -2.0 * PI * hz / FS;
    let step = Complex32::from_polar(1.0, w as f32);
    let mut out = Vec::with_capacity(x.len());
    for (i, c) in x.chunks(256).enumerate() {
        // From the angle again in every chunk: no error builds up.
        let a = (w * (i * 256) as f64) % (2.0 * PI);
        let mut r = Complex32::from_polar(1.0, a as f32);
        for &v in c {
            out.push(v * r);
            r *= step;
        }
    }
    out
}

impl NbiotSession {
    pub fn new(in_rate: f64) -> Self {
        let mut plan = FftPlanner::new();
        let fft = plan.plan_fft_forward(SEARCH_FFT);
        let ifft = plan.plan_fft_inverse(SEARCH_FFT);
        let npss = npss_wave();
        let mut t = decimate(&npss);
        let e = t.iter().map(|x| x.norm_sqr()).sum::<f32>().sqrt();
        t.iter_mut().for_each(|x| *x /= e);
        t.resize(SEARCH_FFT, Complex32::default());
        fft.process(&mut t);
        NbiotSession {
            in_rate,
            resampler: Resampler::new(in_rate.max(LEAST_RATE / 2.0)),
            y: Vec::new(),
            base: 0,
            demod: Demod::new(),
            fft,
            ifft,
            npss,
            npss_spectrum: t,
            nsss: (0..seq::CELLS as u16).flat_map(seq::nsss_base).collect(),
            nsss_shift: (0..4).map(seq::nsss_shift).collect(),
            track: None,
            search: CellSearch::new(),
            cell: None,
            view: NbiotView {
                searching: true,
                ..Default::default()
            },
            lines: VecDeque::new(),
            scatter: VecDeque::new(),
            last_good: None,
            last_sib31: None,
            snr: None,
        }
    }

    fn too_narrow(&self) -> bool {
        self.in_rate < LEAST_RATE
    }

    /// Feed the VFO's baseband.
    pub fn push(&mut self, iq: &[Iq]) {
        if self.too_narrow() {
            return;
        }
        self.resampler.push(iq, &mut self.y);
        loop {
            let used = match &self.track {
                None => {
                    let n = SEARCH_FFT * DEC;
                    if self.y.len() < n {
                        break;
                    }
                    self.find();
                    // On success the frames start in what was searched.
                    match &self.track {
                        Some(t) => t.at as usize,
                        None => SEARCH_FRAMES * FRAME,
                    }
                }
                Some(t) => {
                    if self.y.len() < t.at as usize + FRAME + MARGIN {
                        break;
                    }
                    self.frame();
                    match &self.track {
                        Some(t) => t.at as usize,
                        None => FRAME,
                    }
                }
            };
            // Keep a little before the frame for the NPSS's reach.
            let used = used.saturating_sub(MARGIN).min(self.y.len());
            self.y.drain(..used);
            self.base += used as u64;
            if let Some(t) = &mut self.track {
                t.at -= used as f64;
            }
        }
    }

    /// Look for the NPSS, which every frame has in subframe 5.
    fn find(&mut self) {
        let mut x = decimate(&self.y[..SEARCH_FFT * DEC]);
        let tlen = self.npss.len() / DEC;
        // Power under the NPSS at every position of a frame.
        let mut power = vec![0f32; SEARCH_FRAME];
        let mut sum: f64 = x[..tlen].iter().map(|v| f64::from(v.norm_sqr())).sum();
        for i in 0..SEARCH_FRAMES * SEARCH_FRAME {
            power[i % SEARCH_FRAME] += sum.max(1e-30) as f32;
            sum += f64::from(x[i + tlen].norm_sqr()) - f64::from(x[i].norm_sqr());
        }
        self.fft.process(&mut x);
        let bin = FS / DEC as f64 / SEARCH_FFT as f64;
        let steps = (SEARCH_HZ / SEARCH_STEP) as i32;
        let mut best = (0f32, 0usize, 0f64);
        let mut buf = vec![Complex32::default(); SEARCH_FFT];
        for s in -steps..=steps {
            let shift = (f64::from(s) * SEARCH_STEP / bin).round() as isize;
            for (k, b) in buf.iter_mut().enumerate() {
                let i = (k as isize + shift).rem_euclid(SEARCH_FFT as isize) as usize;
                *b = x[i] * self.npss_spectrum[k].conj();
            }
            self.ifft.process(&mut buf);
            let mut fold = vec![0f32; SEARCH_FRAME];
            for (i, b) in buf[..SEARCH_FRAMES * SEARCH_FRAME].iter().enumerate() {
                fold[i % SEARCH_FRAME] += b.norm_sqr();
            }
            for (i, (f, p)) in fold.iter().zip(&power).enumerate() {
                let m = f / p / (SEARCH_FFT as f32).powi(2);
                if m > best.0 {
                    best = (m, i, shift as f64 * bin);
                }
            }
        }
        if best.0 < FOUND {
            self.view.searching = true;
            return;
        }
        let from = ofdm::start(3) - ofdm::cp(3);
        let mut at = (best.1 * DEC) as f64 - (5 * SUBFRAME + from) as f64;
        while at < MARGIN as f64 {
            at += FRAME as f64;
        }
        self.track = Some(Track {
            at,
            hz: best.2,
            drift: 0.0,
            frames: 0,
            lost: 0,
        });
        self.search = CellSearch::new();
        self.cell = None;
    }

    /// Give the carrier up and search again.
    fn give_up(&mut self) {
        self.track = None;
        self.cell = None;
        self.snr = None;
        self.view.searching = true;
        self.view.pci = None;
        self.view.sfn = None;
        self.view.hsfn = None;
        self.view.load = None;
    }

    /// One frame: steer by its NPSS, then read its channels.
    fn frame(&mut self) {
        let Some(t) = &mut self.track else { return };
        // ---- timing and frequency
        let from = 5 * SUBFRAME + ofdm::start(3) - ofdm::cp(3);
        let lo = t.at.round() as usize + from - REACH;
        let w = derotate(&self.y[lo..lo + self.npss.len() + 2 * REACH], t.hz);
        let half = self.npss.len() / 2;
        let mut c = [(0f32, 0f32); 2 * REACH + 1];
        for (i, c) in c.iter_mut().enumerate() {
            let mut parts = [Complex32::default(); 2];
            for (j, (x, h)) in w[i..].iter().zip(&self.npss).enumerate() {
                parts[usize::from(j >= half)] += x * h.conj();
            }
            *c = (
                (parts[0] + parts[1]).norm_sqr(),
                (parts[1] * parts[0].conj()).arg(),
            );
        }
        let i = (0..c.len())
            .max_by(|&a, &b| c[a].0.total_cmp(&c[b].0))
            .unwrap_or(REACH);
        let e: f32 = w[i..i + self.npss.len()].iter().map(|x| x.norm_sqr()).sum();
        if c[i].0 / e.max(1e-30) > STEER {
            t.lost = 0;
            let frac = if i > 0 && i + 1 < c.len() {
                let (a, b, d) = (c[i - 1].0, c[i].0, c[i + 1].0);
                f64::from(0.5 * (a - d) / (a - 2.0 * b + d).min(-1e-30))
            } else {
                0.0
            };
            let late = (lo + i) as f64 + frac - from as f64 - t.at;
            let hz = f64::from(c[i].1) / (2.0 * PI) * FS / half as f64;
            let gain = if t.frames < 6 { 0.8 } else { 0.1 };
            t.at += gain * late;
            t.hz += gain * hz;
            if t.frames >= 6 {
                t.drift += 0.005 * late;
            }
        } else {
            t.lost += 1;
        }
        t.frames += 1;
        let (at, hz, lost, settled) = (t.at, t.hz, t.lost, t.frames > 4);
        t.at += FRAME as f64 + t.drift;
        if lost > LOST {
            self.give_up();
            return;
        }
        self.view.carrier_hz = hz;
        self.view.frames += 1;
        if !settled {
            return;
        }

        // ---- the grid
        let s = at.round() as usize;
        let x = derotate(&self.y[s..s + FRAME], hz);
        let frac = at - s as f64;
        let g: Vec<Grid> = x
            .as_chunks::<SUBFRAME>()
            .0
            .iter()
            .map(|sf| self.demod.subframe(sf, frac))
            .collect();
        let now = (self.base + s as u64) as f64 / FS;
        if self.cell.is_none() {
            self.find_cell(&g[9]);
        }
        if self.cell.is_some() {
            self.read(&g, now);
        }
    }

    /// Add this frame's NSSS (if it has one) to every cell's metric.
    fn find_cell(&mut self, g: &Grid) {
        let d: Vec<Complex32> = g[3..14].iter().flatten().copied().collect();
        let e: f32 = d.iter().map(|x| x.norm_sqr()).sum::<f32>().max(1e-30);
        let i = self.search.frame;
        let parity = i % 2;
        self.search.frame += 1;
        self.search.seen[parity] += 1;
        for (th, shift) in self.nsss_shift.iter().enumerate() {
            let x: Vec<Complex32> = d.iter().zip(shift).map(|(a, b)| a * b.conj()).collect();
            let first = (th + 4 - i / 2 % 4) % 4;
            let at = (parity * 4 + first) * seq::CELLS;
            for (a, s) in self.search.acc[at..at + seq::CELLS]
                .iter_mut()
                .zip(self.nsss.as_chunks::<132>().0)
            {
                let c: Complex32 = x.iter().zip(s).map(|(a, b)| a * b.conj()).sum();
                *a += c.norm_sqr() / (132.0 * e);
            }
        }
        if self.search.seen[parity] < 3 {
            return;
        }
        let n = self.search.seen[parity] as f32;
        let mut best = (0f32, 0usize);
        for (j, &a) in self.search.acc.iter().enumerate() {
            if a > best.0 {
                best = (a, j);
            }
        }
        let pci = best.1 % seq::CELLS;
        let second = self
            .search
            .acc
            .iter()
            .enumerate()
            .filter(|(j, _)| j % seq::CELLS != pci)
            .map(|(_, &a)| a)
            .fold(0f32, f32::max);
        if best.0 / n > 0.03 && best.0 > 2.0 * second {
            let (p, first) = (best.1 / seq::CELLS / 4, best.1 / seq::CELLS % 4);
            // The frame just seen: 2 × its shift, or one either side of it.
            let sfn8 = if p == parity {
                2 * ((first + i / 2) % 4)
            } else if parity == 1 {
                // the even frame was the one before
                2 * ((first + i / 2) % 4) + 1
            } else {
                // the pair's odd frame is the even one: this is before it
                (2 * ((first + i / 2) % 4) + 7) % 8
            };
            self.view.pci = Some(pci as u16);
            self.view.searching = false;
            self.cell = Some(Cell::new(pci as u16, sfn8 as u32));
        } else if self.search.seen[0] > NSSS_TRIES {
            self.give_up();
        }
    }

    /// Read a frame's broadcast channels.
    fn read(&mut self, g: &[Grid], now: f64) {
        let Some(mut c) = self.cell.take() else {
            return;
        };
        let ch: Vec<Channel> = (0..10).map(|sf| c.channel(&g[sf], sf)).collect();
        // Es/N0 from the subframes that always have reference signals.
        let (mut s, mut n) = (0f32, 0f32);
        for sf in [0, 1, 2, 3, 4, 6, 7, 8] {
            s += ch[sf].h[0].norm_sqr();
            n += ch[sf].noise;
        }
        let noise = (n / 8.0).max(1e-30);
        let snr = (s / 8.0 / noise - 0.125).max(1e-3);
        self.snr = Some(self.snr.map_or(snr, |o| 0.95 * o + 0.05 * snr));

        self.read_mib(&mut c, &g[0], &ch[0], noise, now);
        if c.sfn_known {
            for sf in 1..10 {
                self.read_data(&mut c, &g[sf], &ch[sf], noise, sf, now);
            }
        }
        self.view.sfn = c.sfn_known.then_some(c.sfn as u16);
        self.view.hsfn = c.hsfn.map(|h| h as u16);
        self.view.load = (c.busy[1] > 200).then(|| c.busy[0] as f32 / c.busy[1] as f32);
        c.sfn += 1;
        if c.sfn == 1024 {
            c.sfn = 0;
            c.hsfn = c.hsfn.map(|h| (h + 1) % 1024);
        }
        if c.mib_rx.failed > MIB_TRIES {
            self.give_up();
        } else {
            self.cell = Some(c);
        }
    }

    fn read_mib(&mut self, c: &mut Cell, g: &Grid, ch: &Channel, noise: f32, now: f64) {
        let nf8 = c.sfn as usize % 8;
        if nf8 == 0 {
            c.mib_rx.block = [vec![0.0; 200], vec![0.0; 200]];
            c.mib_rx.have = 0;
        }
        if c.mib_rx.block[0].is_empty() {
            return; // joined in the middle of a block
        }
        let y: Vec<Complex32> = c
            .npbch
            .iter()
            .zip(&c.rotation[nf8])
            .map(|(&(l, k), r)| g[l][k] * r.conj())
            .collect();
        for ports in [1, 2] {
            let x = combine(&y, &ch.h, ports);
            for (b, v) in c.mib_rx.block[ports - 1].chunks_mut(2).zip(&x) {
                b[0] += v.re / noise;
                b[1] += v.im / noise;
            }
            if ports == c.ports {
                self.points(&x, &ch.h, ports, 12);
            }
        }
        c.mib_rx.have += 1;
        if nf8 != 7 || c.mib_rx.have != 8 {
            return;
        }
        let done = std::mem::take(&mut c.mib_rx.block);
        c.mib_rx.past.push_back(done);
        if c.mib_rx.past.len() > 8 {
            c.mib_rx.past.pop_front();
        }
        // Which of the period's eight blocks was this one?
        let known = c.sfn_known.then_some((c.sfn as usize / 8) % 8);
        if known.is_some_and(|k| k != 7) {
            return; // once locked, once a period
        }
        let guesses = known.map_or(0..8, |k| k..k + 1);
        let mut found = None;
        'all: for last in guesses {
            for ports in [1, 2] {
                if c.sfn_known && ports != c.ports {
                    continue;
                }
                let mut l = vec![0f32; 1600];
                for (back, b) in c.mib_rx.past.iter().rev().take(last + 1).enumerate() {
                    let at = 200 * (last - back);
                    for (i, v) in b[ports - 1].iter().enumerate() {
                        let s = c.mib_scramble[at + i];
                        l[at + i] = if s == 1 { -v } else { *v };
                    }
                }
                let bits = fec::decode(&l, 50);
                let mask = if ports == 1 { 0 } else { 0xFFFF };
                if fec::crc16(&bits[..34]) ^ mask == fec::number(&bits[34..])
                    && let Some(m) = rrc::mib(&bits[..34])
                {
                    found = Some((last, ports, m));
                    break 'all;
                }
            }
        }
        let expected = |m: &Mib| u32::from(m.sfn_msb) == c.sfn / 64;
        match found {
            Some((last, ports, m)) if !c.sfn_known || expected(&m) => {
                c.mib_rx.failed = 0;
                if !c.sfn_known {
                    c.sfn = u32::from(m.sfn_msb) * 64 + last as u32 * 8 + 7;
                    c.sfn_known = true;
                    c.ports = ports;
                    c.data = cell::data_res(c.pci, ports);
                }
                if let Some(h) = c.hsfn
                    && h % 4 != u32::from(m.hsfn_lsb)
                {
                    c.hsfn = None;
                }
                self.view.mib_good += 1;
                self.view.ports = ports as u8;
                self.last_good = Some(now);
                let same = |o: &Mib| {
                    Mib {
                        sfn_msb: m.sfn_msb,
                        hsfn_lsb: m.hsfn_lsb,
                        ..*o
                    } == m
                };
                if !self.view.mib.as_ref().is_some_and(same) {
                    self.line(
                        now,
                        "MIB",
                        format!(
                            "PCI {} · {} · {} antenna port{} · SFN {}",
                            c.pci,
                            m.deployment.label(),
                            ports,
                            if ports == 1 { "" } else { "s" },
                            c.sfn
                        ),
                    );
                }
                self.view.mib = Some(m);
            }
            _ => {
                // Until the first one, most of the 80 ms blocks tried alone
                // are only waited on: not counted as bad.
                if c.sfn_known {
                    self.view.mib_bad += 1;
                    // Two running and the frame number is wrong (samples
                    // were lost): find the cell again.
                    c.mib_rx.failed += MIB_TRIES / 2 + 1;
                } else {
                    c.mib_rx.failed += 1;
                }
            }
        }
    }

    fn read_data(&mut self, c: &mut Cell, g: &Grid, ch: &Channel, noise: f32, sf: usize, now: f64) {
        let Some(mib) = self.view.mib else { return };
        // Inside an LTE carrier the resource elements are fewer, by a
        // control region SIB1-NB itself gives: not supported.
        if mib.deployment.in_lte() {
            return;
        }
        let Some((tbs, reps)) = cell::sib1_format(mib.sib1_scheduling) else {
            return;
        };
        let bits = 2 * c.data.len();
        let soft = |c: &Cell| -> (Vec<f32>, Vec<Complex32>) {
            let y: Vec<Complex32> = c.data.iter().map(|&(l, k)| g[l][k]).collect();
            let x = combine(&y, &ch.h, c.ports);
            (
                x.iter()
                    .flat_map(|v| [v.re / noise, v.im / noise])
                    .collect(),
                x,
            )
        };

        // ---- SIB1-NB
        if let Some((first, part)) = cell::sib1_part(c.pci, reps, c.sfn, sf) {
            if part == 0 {
                c.sib1_block = Some(Block::new(c.pci, first, 8 * bits));
                // The HSFN in it changes between periods: add up inside one.
                if first % 256 < 256 / reps || c.sib1_sum.len() != 8 * bits {
                    c.sib1_sum = vec![0.0; 8 * bits];
                }
            }
            let (l, x) = soft(c);
            self.points(&x, &ch.h, c.ports, 8);
            if let Some(b) = &mut c.sib1_block
                && b.add(&l)
            {
                let l = std::mem::take(&mut b.llr);
                c.sib1_block = None;
                let got = decode_block(&l, &mut c.sib1_sum, tbs).and_then(|b| rrc::sib1(&b, &mib));
                match got {
                    Some(s) => self.got_sib1(c, s, now),
                    None => self.view.sib1_bad += 1,
                }
            }
            return;
        }

        // ---- the scheduled SI messages
        let (Some(h), Some(schedule)) = (c.hsfn, c.schedule.clone()) else {
            return;
        };
        if !schedule.usable(c.pci, c.sfn, sf) {
            return;
        }
        let first_usable = (1..10).find(|&s| schedule.usable(c.pci, c.sfn, s)) == Some(sf);
        if first_usable {
            let abs = h * 1024 + c.sfn;
            for (n, e) in schedule.entries.iter().enumerate() {
                if let Some(rep) = schedule.starts(n, abs) {
                    let need = cell::si_subframes(e.tbs) * bits;
                    if rep == 0 || c.si_sum.len() != need {
                        c.si_sum = vec![0.0; need];
                    }
                    c.si_block = Some((n, Block::new(c.pci, c.sfn, need)));
                    break;
                }
            }
        }
        if c.si_block.is_none() {
            // Free for paging and terminals: only whether there is power.
            let p =
                c.data.iter().map(|&(l, k)| g[l][k].norm_sqr()).sum::<f32>() / c.data.len() as f32;
            let signal = ch.h.iter().take(c.ports).map(|h| h.norm_sqr()).sum::<f32>();
            c.busy[1] += 1;
            c.busy[0] += u32::from(p > noise + 0.5 * signal / c.ports as f32);
            if c.busy[1] > 60_000 {
                c.busy = c.busy.map(|x| x / 2);
            }
            return;
        }
        let (l, x) = soft(c);
        self.points(&x, &ch.h, c.ports, 8);
        if let Some((n, b)) = &mut c.si_block
            && b.add(&l)
        {
            let (tbs, l) = (schedule.entries[*n].tbs, std::mem::take(&mut b.llr));
            c.si_block = None;
            match decode_block(&l, &mut c.si_sum, tbs).and_then(|b| rrc::si(&b)) {
                Some(s) => {
                    self.view.si_good += 1;
                    self.last_good = Some(now);
                    self.got_si(s, now);
                }
                None => self.view.si_bad += 1,
            }
        }
    }

    fn got_sib1(&mut self, c: &mut Cell, s: Sib1, now: f64) {
        self.view.sib1_good += 1;
        self.last_good = Some(now);
        // The HSFN's lower two bits are in the MIB-NB read last, which can
        // be one behind when the SFN has wrapped since.
        let mib = self.view.mib.map_or(0, |m| u32::from(m.hsfn_lsb));
        let wrapped = self
            .view
            .mib
            .is_some_and(|m| u32::from(m.sfn_msb) * 64 > c.sfn);
        c.hsfn = Some(u32::from(s.hsfn_msb) * 4 + (mib + u32::from(wrapped)) % 4);
        let same = |o: &Sib1| {
            let mut o = o.clone();
            o.hsfn_msb = s.hsfn_msb;
            o == s
        };
        if !self.view.sib1.as_ref().is_some_and(same) {
            let plmn: Vec<String> = s
                .plmns
                .iter()
                .map(|p| match p.operator() {
                    Some(o) => format!("{p} ({o})"),
                    None => p.to_string(),
                })
                .collect();
            let access = match (s.barred, s.ntn_barred) {
                (true, Some(false)) => "NTN terminals only",
                (false, _) => "open",
                (true, _) => "barred",
            };
            let si: Vec<String> =
                s.si.iter()
                    .zip(&s.si_timing)
                    .map(|(n, t)| format!("{} every {:.2} s", n.join("+"), f64::from(t.0) / 100.0))
                    .collect();
            self.line(
                now,
                "SIB1",
                format!(
                    "PLMN {} · TAC {:04X} · cell {:07X} · band {} · {access} · {}",
                    plmn.join(", "),
                    s.tac,
                    s.cell_id,
                    s.band,
                    si.join(", ")
                ),
            );
        }
        if c.schedule.as_deref() != Some(&s.schedule) {
            c.schedule = Some(Arc::new(s.schedule.clone()));
            c.si_block = None;
        }
        self.view.sib1 = Some(s);
    }

    fn got_si(&mut self, sibs: Vec<Sib>, now: f64) {
        for s in sibs {
            match s {
                Sib::Sib2(s) => {
                    if self.view.sib2.as_ref() != Some(&s) {
                        let p: Vec<String> = s
                            .nprach
                            .iter()
                            .map(|n| {
                                format!(
                                    "{} subcarriers every {} ms, {}×",
                                    n.subcarriers, n.period_ms, n.repetitions
                                )
                            })
                            .collect();
                        self.line(
                            now,
                            "SIB2",
                            format!(
                                "paging every {:.2} s · NRS {} dBm · NPRACH {}",
                                f64::from(s.paging_cycle) / 100.0,
                                s.nrs_power_dbm,
                                p.join(", ")
                            ),
                        );
                    }
                    self.view.sib2 = Some(s);
                }
                Sib::Sib31(s) => {
                    if self.last_sib31.is_none_or(|t| now - t >= SIB31_EVERY) {
                        self.last_sib31 = Some(now);
                        self.line(now, "SIB31", s.describe());
                    }
                    self.view.sib31 = Some(s);
                }
                Sib::Time(ms) => self.view.utc_ms = Some(ms),
                Sib::Other(_) => {}
            }
        }
    }

    /// Constellation points: `x` as combined, scaled to unit amplitude.
    fn points(&mut self, x: &[Complex32], h: &[Complex32; 2], ports: usize, step: usize) {
        let g: f32 = h.iter().take(ports).map(|h| h.norm_sqr()).sum();
        if g <= 0.0 {
            return;
        }
        for v in x.iter().step_by(step) {
            self.scatter.push_back(v / g);
        }
        while self.scatter.len() > SCATTER {
            self.scatter.pop_front();
        }
    }

    fn line(&mut self, seconds: f64, title: &str, text: String) {
        self.lines.push_back(NbiotLine {
            seconds,
            title: title.into(),
            text,
        });
        if self.lines.len() > LINES {
            self.lines.pop_front();
        }
    }

    /// The carrier offset from the VFO's centre, once a cell is found.
    pub fn carrier_offset_hz(&self) -> Option<f64> {
        (!self.view.searching).then_some(self.view.carrier_hz)
    }

    pub fn view(&self) -> NbiotView {
        let mut v = self.view.clone();
        let now = (self.base + self.y.len() as u64) as f64 / FS;
        v.locked = !v.searching && self.last_good.is_some_and(|t| now - t < 5.0);
        v.es_n0_db = self.snr.map_or(0.0, |s| 10.0 * s.log10());
        v.lines = self.lines.iter().cloned().collect();
        v.scatter = self.scatter.iter().copied().collect();
        v.too_narrow = self.too_narrow();
        v.message = if v.too_narrow {
            format!(
                "VFO too narrow ({:.0} kHz of IQ): an NB-IoT carrier is 180 kHz wide, widen it to 200 kHz",
                self.in_rate / 1e3
            )
        } else if v.searching {
            "looking for an NB-IoT carrier (NPSS)".into()
        } else {
            let mut m = format!("NB-IoT PCI {}", v.pci.unwrap_or(0));
            if let Some(p) = v.sib1.as_ref().and_then(|s| s.plmns.first()) {
                m += &format!(" · {p}");
            }
            m + &format!(
                " · MIB {}/{} · SIB1 {}/{} · SI {}/{}",
                v.mib_good,
                v.mib_good + v.mib_bad,
                v.sib1_good,
                v.sib1_good + v.sib1_bad,
                v.si_good,
                v.si_good + v.si_bad
            )
        };
        v
    }
}

/// A subframe's channel: one value a port, and the noise a resource element.
struct Channel {
    h: [Complex32; 2],
    noise: f32,
}

impl Cell {
    fn new(pci: u16, sfn8: u32) -> Self {
        let mut nrs = Vec::with_capacity(80);
        for ns in 0..20 {
            for l in [5, 6] {
                for p in 0..2 {
                    nrs.push(seq::nrs(pci, ns, l, p));
                }
            }
        }
        Cell {
            pci,
            sfn: sfn8,
            sfn_known: false,
            hsfn: None,
            ports: 1,
            nrs,
            npbch: cell::npbch_res(pci),
            rotation: (0..8).map(|i| seq::npbch_rotation(pci, i)).collect(),
            mib_scramble: seq::gold(u32::from(pci), 1600),
            data: cell::data_res(pci, 1),
            mib_rx: MibRx::default(),
            sib1_block: None,
            sib1_sum: Vec::new(),
            si_block: None,
            si_sum: Vec::new(),
            schedule: None,
            busy: [0; 2],
        }
    }

    /// The channel from the subframe's reference signals.
    fn channel(&self, g: &Grid, sf: usize) -> Channel {
        let mut z = [[Complex32::default(); 8]; 2];
        for sl in 0..2 {
            for (il, l) in [5, 6].into_iter().enumerate() {
                for (p, z) in z.iter_mut().enumerate() {
                    let r = &self.nrs[((2 * sf + sl) * 2 + il) * 2 + p];
                    for (m, &(k, v)) in r.iter().enumerate() {
                        z[4 * sl + 2 * il + m] = g[7 * sl + l][k] * v.conj();
                    }
                }
            }
        }
        let h = z.map(|z| z.iter().sum::<Complex32>() / 8.0);
        let noise = z[0].iter().map(|v| (v - h[0]).norm_sqr()).sum::<f32>() / 7.0;
        Channel { h, noise }
    }
}

impl Block {
    fn new(pci: u16, sfn: u32, need: usize) -> Self {
        Block {
            llr: Vec::with_capacity(need),
            scramble: seq::gold(seq::bcch_c_init(pci, sfn), need),
            need,
        }
    }

    /// Add a subframe's soft bits, descrambled; true once complete.
    fn add(&mut self, l: &[f32]) -> bool {
        let at = self.llr.len();
        self.llr.extend(
            l.iter()
                .zip(&self.scramble[at..])
                .map(|(v, s)| if *s == 1 { -v } else { *v }),
        );
        self.llr.len() >= self.need
    }
}

/// Matched combining; on two ports the space-frequency block code undone.
/// The gain is the ports' summed power.
fn combine(y: &[Complex32], h: &[Complex32; 2], ports: usize) -> Vec<Complex32> {
    if ports == 1 {
        return y.iter().map(|v| v * h[0].conj()).collect();
    }
    y.as_chunks::<2>()
        .0
        .iter()
        .flat_map(|c| {
            [
                h[0].conj() * c[0] + h[1] * c[1].conj(),
                h[0].conj() * c[1] - h[1] * c[0].conj(),
            ]
        })
        .collect()
}

/// Decode an NPDSCH block of `tbs` bits alone, then with the repetitions
/// before it (`sum`, to which it is added).
fn decode_block(l: &[f32], sum: &mut [f32], tbs: usize) -> Option<Vec<u8>> {
    let mut more = false;
    for (s, v) in sum.iter_mut().zip(l) {
        more |= *s != 0.0;
        *s += v;
    }
    let good = |l: &[f32]| {
        let mut b = fec::decode(l, tbs + 24);
        (fec::crc24a(&b[..tbs]) == fec::number(&b[tbs..])).then(|| {
            b.truncate(tbs);
            b
        })
    };
    good(l).or_else(|| more.then(|| good(sum)).flatten())
}

/// A cell found by a short look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Found {
    pub pci: u16,
    /// Carrier offset from the centre of what was looked at, Hz.
    pub carrier_hz: f64,
    pub es_n0_db: f32,
}

/// Seconds a look needs at least, and the most it uses.
pub const LOOK_LEAST_S: f64 = 0.35;
const LOOK_MOST_S: f64 = 1.0;

/// Is there an NB-IoT carrier within 10 kHz of `offset_hz`? Both its
/// synchronisation signals must be there, so it is sure when it says yes.
pub fn look(x: &[Iq], rate: f64, offset_hz: f64) -> Option<Found> {
    if rate < LEAST_RATE || (x.len() as f64) < LOOK_LEAST_S * rate {
        return None;
    }
    let x = &x[..x.len().min((LOOK_MOST_S * rate) as usize)];
    let w = -2.0 * PI * offset_hz / rate;
    let mut s = NbiotSession::new(rate);
    let mut at = 0usize;
    for c in x.chunks(1 << 15) {
        let m: Vec<Iq> = c
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let a = (w * (at + i) as f64) % (2.0 * PI);
                v * Complex32::from_polar(1.0, a as f32)
            })
            .collect();
        at += c.len();
        s.push(&m);
        if s.cell.is_some() && s.snr.is_some() {
            break;
        }
    }
    let v = s.view();
    Some(Found {
        pci: v.pci?,
        carrier_hz: v.carrier_hz + offset_hz,
        es_n0_db: v.es_n0_db,
    })
}
