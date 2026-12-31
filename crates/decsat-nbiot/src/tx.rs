//! A small NB-IoT transmitter for the tests: NPSS, NSSS, NRS, MIB-NB,
//! SIB1-NB and scheduled SI messages of one standalone cell.

use crate::cell::{self, SiEntry, SiSchedule};
use crate::ofdm::{Grid, modulate};
use crate::{fec, seq};
use num_complex::Complex32;

/// What the cell sends.
pub struct Cell {
    pub pci: u16,
    pub ports: usize,
    /// The 34 bits of the MIB-NB; its frame number fields are filled in.
    pub mib: Vec<u8>,
    /// SIB1-NB, its HSFN field filled in; one of its transport block sizes.
    pub sib1: Vec<u8>,
    /// SI messages, in the order SIB1-NB schedules them.
    pub si: Vec<Vec<u8>>,
    pub schedule: SiSchedule,
}

fn qpsk(bits: &[u8]) -> Vec<Complex32> {
    let b = |x: u8| (1.0 - 2.0 * f32::from(x)) * std::f32::consts::FRAC_1_SQRT_2;
    bits.chunks(2)
        .map(|c| Complex32::new(b(c[0]), b(c[1])))
        .collect()
}

/// Per port, the symbols for the resource elements in order.
fn precode(x: &[Complex32], ports: usize) -> Vec<Vec<Complex32>> {
    if ports == 1 {
        return vec![x.to_vec()];
    }
    let g = std::f32::consts::FRAC_1_SQRT_2;
    let mut p = vec![Vec::new(), Vec::new()];
    for c in x.chunks(2) {
        p[0].extend([c[0] * g, c[1] * g]);
        p[1].extend([-c[1].conj() * g, c[0].conj() * g]);
    }
    p
}

fn bits(hex: &str) -> Vec<u8> {
    hex.chars()
        .flat_map(|c| {
            let v = c.to_digit(16).unwrap_or(0) as u8;
            (0..4).rev().map(move |i| (v >> i) & 1)
        })
        .collect()
}

impl Cell {
    /// A cell that broadcasts what a satellite one in the L band (1542.3 MHz,
    /// 31 December 2026) did.
    pub fn example(pci: u16, ports: usize) -> Cell {
        let entry = |tbs| SiEntry {
            period: 512,
            every: 8,
            tbs,
        };
        Cell {
            pci,
            ports,
            mib: bits("2400C0000")[..34].to_vec(),
            sib1: bits("4058b0c80a6275320038272000fe2e02701b02aca13200000000"),
            si: vec![
                bits("0002403e7fca6950f10cbb82005d8850406196eec01c1a00e000"),
                bits("002146c0f018296cfb6057989bb1ffee801520179fdb7d91ff6c0000e8980000"),
            ],
            schedule: SiSchedule {
                sib1_repetitions: 4,
                hsfn_at: 12,
                entries: vec![entry(208), entry(256)],
                window: 64,
                ..Default::default()
            },
        }
    }

    fn block(&self, bits: &[u8], sfn: u32, subframes: usize) -> Vec<Complex32> {
        let mut b = bits.to_vec();
        fec::append(&mut b, fec::crc24a(bits), 24);
        let e = subframes * 2 * cell::data_res(self.pci, self.ports).len();
        let mut c = fec::encode(&b, e);
        for (x, s) in c
            .iter_mut()
            .zip(seq::gold(seq::bcch_c_init(self.pci, sfn), e))
        {
            *x ^= s;
        }
        qpsk(&c)
    }

    /// `frames` frames from frame `first` (HSFN × 1024 + SFN), one stream of
    /// samples per antenna port at 1.92 MS/s.
    pub fn frames(&self, first: u32, frames: u32) -> Vec<Vec<Complex32>> {
        let mut out = vec![Vec::new(); self.ports];
        let pb = cell::npbch_res(self.pci);
        let pd = cell::data_res(self.pci, self.ports);
        // The SI block on the air: its symbols, and how many are sent.
        let mut si: Option<(Vec<Complex32>, usize)> = None;
        for abs in first..first + frames {
            let (sfn, hsfn) = (abs % 1024, abs / 1024 % 1024);
            for sf in 0..10usize {
                let mut g = vec![Grid::default(); self.ports];
                let mut put = |res: &[(usize, usize)], x: &[Complex32]| {
                    for (p, y) in precode(x, self.ports).iter().enumerate() {
                        for (&(l, k), &v) in res.iter().zip(y) {
                            g[p][l][k] = v;
                        }
                    }
                };
                let mut with_nrs = true;
                if sf == 0 {
                    let mut m = self.mib.clone();
                    let mut set = |at: usize, n: usize, v: u32| {
                        for i in 0..n {
                            m[at + i] = ((v >> (n - 1 - i)) & 1) as u8;
                        }
                    };
                    set(0, 4, sfn / 64);
                    set(4, 2, hsfn % 4);
                    let mask = if self.ports == 1 { 0 } else { 0xFFFF };
                    let c = fec::crc16(&m) ^ mask;
                    fec::append(&mut m, c, 16);
                    let c = fec::encode(&m, 1600);
                    let s = seq::gold(u32::from(self.pci), 1600);
                    let at = (sfn as usize % 64 / 8) * 200;
                    let b: Vec<u8> = (at..at + 200).map(|i| c[i] ^ s[i]).collect();
                    let x = qpsk(&b);
                    let rot = seq::npbch_rotation(self.pci, sfn as usize % 8);
                    for (p, y) in precode(&x, self.ports).iter().enumerate() {
                        for ((&(l, k), v), r) in pb.iter().zip(y).zip(&rot) {
                            g[p][l][k] = v * r;
                        }
                    }
                } else if sf == 5 {
                    with_nrs = false;
                    for (l, row) in seq::npss().iter().enumerate() {
                        g[0][l + 3][..11].copy_from_slice(row);
                    }
                } else if sf == 9 && sfn % 2 == 0 {
                    with_nrs = false;
                    let shift = seq::nsss_shift(sfn as usize / 2 % 4);
                    for (i, (a, b)) in seq::nsss_base(self.pci).iter().zip(&shift).enumerate() {
                        g[0][3 + i / 12][i % 12] = a * b;
                    }
                } else if let Some((start, j)) =
                    cell::sib1_part(self.pci, self.schedule.sib1_repetitions, sfn, sf)
                {
                    let mut b = self.sib1.clone();
                    for i in 0..8 {
                        // The HSFN's upper eight bits.
                        b[self.schedule.hsfn_at + i] = ((hsfn >> (9 - i)) & 1) as u8;
                    }
                    let x = self.block(&b, start, 8);
                    put(&pd, &x[j * pd.len()..(j + 1) * pd.len()]);
                } else {
                    if sf == 1 {
                        for (n, m) in self.si.iter().enumerate() {
                            if self.schedule.starts(n, abs).is_some() {
                                si = Some((self.block(m, sfn, cell::si_subframes(m.len())), 0));
                            }
                        }
                    }
                    if let Some((x, at)) = &mut si {
                        put(&pd, &x[*at..*at + pd.len()]);
                        *at += pd.len();
                        if *at >= x.len() {
                            si = None;
                        }
                    }
                }
                if with_nrs {
                    for (p, g) in g.iter_mut().enumerate() {
                        for sl in 0..2 {
                            for l in [5, 6] {
                                for (k, v) in seq::nrs(self.pci, 2 * sf + sl, l, p) {
                                    g[7 * sl + l][k] = v;
                                }
                            }
                        }
                    }
                }
                for (o, g) in out.iter_mut().zip(&g) {
                    o.extend(modulate(g));
                }
            }
        }
        out
    }
}
