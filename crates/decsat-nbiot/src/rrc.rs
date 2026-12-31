//! The broadcast messages of TS 36.331 clause 6.7 (NB-IoT), unaligned PER:
//! MIB-NB, SIB1-NB, and of the SI messages SIB2-NB, SIB16-NB (the time) and
//! SIB31-NB (the serving satellite, Release 17). Others are named only.

use crate::cell::{SiEntry, SiSchedule, sib1_format};
use serde::{Deserialize, Serialize};

/// A PER reader; every read past the end gives `None`.
struct Per<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Per<'a> {
    fn new(b: &'a [u8]) -> Self {
        Per { b, at: 0 }
    }
    fn bits(&mut self, n: usize) -> Option<u64> {
        let s = self.b.get(self.at..self.at + n)?;
        self.at += n;
        Some(s.iter().fold(0, |a, &x| (a << 1) | u64::from(x)))
    }
    fn small(&mut self, n: usize) -> Option<usize> {
        self.bits(n).map(|v| v as usize)
    }
    fn flag(&mut self) -> Option<bool> {
        self.bits(1).map(|v| v == 1)
    }
    /// An INTEGER (lo..hi).
    fn int(&mut self, lo: i64, hi: i64) -> Option<i64> {
        let span = (hi - lo) as u64;
        let v = lo + self.bits((64 - span.leading_zeros()) as usize)? as i64;
        (v <= hi).then_some(v)
    }
    /// An ENUMERATED whose names are `names`.
    fn pick<T: Copy>(&mut self, names: &[T]) -> Option<T> {
        let i = self.int(0, names.len() as i64 - 1)? as usize;
        names.get(i).copied()
    }
    /// A length determinant (below 16384), as OCTET STRING and open types use.
    fn length(&mut self) -> Option<usize> {
        if !self.flag()? {
            return self.small(7);
        }
        if self.flag()? {
            return None; // fragmented: longer than any SI message
        }
        self.small(14)
    }
    fn octets(&mut self) -> Option<()> {
        let n = self.length()?;
        self.bits_skip(8 * n)
    }
    fn bits_skip(&mut self, n: usize) -> Option<()> {
        self.at += n;
        (self.at <= self.b.len()).then_some(())
    }
    /// The extension additions of a SEQUENCE whose extension bit was set:
    /// each one present, with its number and its bits.
    fn additions(&mut self) -> Option<Vec<(usize, &'a [u8])>> {
        if self.flag()? {
            return None; // more than 64 additions
        }
        let n = self.small(6)? + 1;
        let mut have = Vec::new();
        for i in 0..n {
            if self.flag()? {
                have.push(i);
            }
        }
        have.into_iter()
            .map(|i| {
                let n = 8 * self.length()?;
                let s = self.b.get(self.at..self.at + n)?;
                self.at += n;
                Some((i, s))
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Deployment {
    InbandSamePci,
    InbandDifferentPci,
    Guardband,
    Standalone,
}

impl Deployment {
    pub fn label(self) -> &'static str {
        match self {
            Deployment::InbandSamePci => "in-band (same PCI)",
            Deployment::InbandDifferentPci => "in-band (different PCI)",
            Deployment::Guardband => "guard band",
            Deployment::Standalone => "standalone",
        }
    }
    /// The carrier is inside an LTE one, whose control region and reference
    /// signals take part of its resource elements.
    pub fn in_lte(self) -> bool {
        matches!(
            self,
            Deployment::InbandSamePci | Deployment::InbandDifferentPci
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mib {
    /// The SFN's upper four bits and the HSFN's lower two.
    pub sfn_msb: u8,
    pub hsfn_lsb: u8,
    pub sib1_scheduling: u8,
    pub value_tag: u8,
    pub access_barring: bool,
    pub deployment: Deployment,
    /// SIB1-NB is also sent in subframe 3 (Release 15).
    pub sib1_extra: bool,
}

/// The MIB-NB's 34 bits.
pub fn mib(b: &[u8]) -> Option<Mib> {
    let mut p = Per::new(b);
    let m = Mib {
        sfn_msb: p.bits(4)? as u8,
        hsfn_lsb: p.bits(2)? as u8,
        sib1_scheduling: p.bits(4)? as u8,
        value_tag: p.bits(5)? as u8,
        access_barring: p.flag()?,
        deployment: [
            Deployment::InbandSamePci,
            Deployment::InbandDifferentPci,
            Deployment::Guardband,
            Deployment::Standalone,
        ][p.small(2)?],
        sib1_extra: {
            p.bits(5)?;
            p.flag()?
        },
    };
    sib1_format(m.sib1_scheduling).map(|_| m)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plmn {
    pub mcc: String,
    pub mnc: String,
}

impl Plmn {
    /// The operator, for the shared (international) codes seen on satellites.
    pub fn operator(&self) -> Option<&'static str> {
        match (self.mcc.as_str(), self.mnc.as_str()) {
            ("901", "03") => Some("Iridium"),
            ("901", "11") => Some("Inmarsat"),
            ("901", "97") => Some("Sateliot"),
            ("901", "98") => Some("Skylo"),
            _ => None,
        }
    }
}

impl std::fmt::Display for Plmn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}-{}", self.mcc, self.mnc)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sib1 {
    /// The HSFN's upper eight bits.
    pub hsfn_msb: u8,
    pub plmns: Vec<Plmn>,
    pub tac: u16,
    pub cell_id: u32,
    pub barred: bool,
    /// Barred for satellite (NTN) terminals; `None` when the cell says
    /// nothing of NTN.
    pub ntn_barred: Option<bool>,
    pub band: u16,
    /// Per SI message, the SIBs in it.
    pub si: Vec<Vec<String>>,
    /// Per SI message: period and repetition in frames, block size in bits.
    pub si_timing: Vec<(u32, u32, usize)>,
    pub si_window: u32,
    #[serde(skip)]
    pub(crate) schedule: SiSchedule,
}

/// `BCCH-DL-SCH-Message-NB` holding a SIB1-NB.
pub fn sib1(b: &[u8], m: &Mib) -> Option<Sib1> {
    let mut p = Per::new(b);
    // CHOICE c1, then CHOICE systemInformationBlockType1.
    if p.bits(2)? != 0b01 {
        return None;
    }
    let mut opt = [false; 10];
    for o in &mut opt {
        *o = p.flag()?;
    }
    let hsfn_at = p.at;
    let hsfn_msb = p.bits(8)? as u8;
    let mut plmns: Vec<Plmn> = Vec::new();
    for _ in 0..p.int(1, 6)? {
        let attach = p.flag()?;
        let mcc = if p.flag()? {
            digits(&mut p, 3)?
        } else {
            // As the entry before it.
            plmns.last()?.mcc.clone()
        };
        let n = 2 + p.small(1)?;
        let mnc = digits(&mut p, n)?;
        p.flag()?; // cellReservedForOperatorUse
        if attach {
            // attachWithoutPDN-Connectivity has one value: no bits
        }
        plmns.push(Plmn { mcc, mnc });
    }
    let tac = p.bits(16)? as u16;
    let cell_id = p.bits(28)? as u32;
    let barred = !p.flag()?;
    p.flag()?; // intraFreqReselection
    p.int(-70, -22)?;
    p.int(-34, -3)?;
    if opt[0] {
        p.int(-30, 33)?;
    }
    let band = p.int(1, 256)? as u16;
    let ns_pmax = |p: &mut Per| -> Option<()> {
        for _ in 0..p.int(1, 4)? {
            if p.flag()? {
                p.int(-30, 33)?;
            }
            p.int(1, 32)?;
        }
        Some(())
    };
    if opt[1] {
        ns_pmax(&mut p)?;
    }
    if opt[2] {
        for _ in 0..p.int(1, 8)? {
            let (band, info) = (p.flag()?, p.flag()?);
            if band {
                p.int(1, 256)?;
            }
            if info {
                ns_pmax(&mut p)?;
            }
        }
    }
    let mut bitmap = Vec::new();
    if opt[3] {
        let n = if p.flag()? { 40 } else { 10 };
        for _ in 0..n {
            bitmap.push(u8::from(p.flag()?));
        }
    }
    if opt[4] {
        p.int(0, 2)?;
    }
    if opt[5] {
        p.bits(4)?;
    }
    let mut entries = Vec::new();
    let mut si: Vec<Vec<String>> = Vec::new();
    for i in 0..p.int(1, 8)? {
        let period = p.pick(&[64u32, 128, 256, 512, 1024, 2048, 4096, 0])?;
        let every = p.pick(&[2u32, 4, 8, 16])?;
        // The first message always starts with SIB2.
        let mut names: Vec<String> = (i == 0).then(|| "SIB2".into()).into_iter().collect();
        for _ in 0..p.bits(5)? {
            let n = p.pick(&[3u8, 4, 5, 14, 16, 15, 20, 22])?;
            names.push(format!("SIB{n}"));
        }
        let tbs = p.pick(&[56usize, 120, 208, 256, 328, 440, 552, 680])?;
        if period == 0 {
            return None;
        }
        entries.push(SiEntry { period, every, tbs });
        si.push(names);
    }
    let window = p.pick(&[16u32, 32, 48, 64, 96, 128, 160, 0])?;
    if window == 0 {
        return None;
    }
    let offset = if opt[6] { p.int(1, 15)? as u32 } else { 0 };
    let mut out = Sib1 {
        hsfn_msb,
        plmns,
        tac,
        cell_id,
        barred,
        ntn_barred: None,
        band,
        si_timing: entries.iter().map(|e| (e.period, e.every, e.tbs)).collect(),
        si,
        si_window: window,
        schedule: SiSchedule {
            sib1_repetitions: sib1_format(m.sib1_scheduling)?.1,
            hsfn_at,
            entries,
            window,
            offset,
            bitmap,
            sib1_extra: m.sib1_extra,
        },
    };
    if opt[7] {
        for _ in 0..p.int(1, 8)? {
            p.bits(2)?;
        }
    }
    if opt[8] {
        p.octets()?;
    }
    if opt[9] {
        // A later release than this knows must not lose what came before.
        let _ = sib1_later(&mut p, &mut out);
    }
    Some(out)
}

fn digits(p: &mut Per, n: usize) -> Option<String> {
    (0..n)
        .map(|_| p.int(0, 9).and_then(|d| char::from_digit(d as u32, 10)))
        .collect()
}

/// SIB1-NB's chain of non-critical extensions, v1350 to v1700.
fn sib1_later(p: &mut Per, out: &mut Sib1) -> Option<()> {
    // v1350
    let (a, next) = (p.flag()?, p.flag()?);
    if a {
        p.int(-8, -1)?;
    }
    if !next {
        return Some(());
    }
    // v1430
    let (a, next) = (p.flag()?, p.flag()?);
    if a {
        let (x, y) = (p.flag()?, p.flag()?);
        if x {
            p.int(0, 5)?;
        }
        if y {
            p.int(0, 6)?;
        }
    }
    if !next {
        return Some(());
    }
    // v1450
    let (a, next) = (p.flag()?, p.flag()?);
    if a {
        p.bits(4)?;
    }
    if !next {
        return Some(());
    }
    // v1530
    let (tdd, list, next) = (p.flag()?, p.flag()?, p.flag()?);
    if tdd {
        let map = p.flag()?;
        p.int(0, 4)?;
        p.int(0, 11)?;
        p.flag()?;
        if map {
            let n = if p.flag()? { 40 } else { 10 };
            p.bits(n)?;
        }
    }
    if list {
        for i in 0..p.int(1, 8)? as usize {
            if p.flag()? {
                for _ in 0..p.int(1, 8)? {
                    let n = p.pick(&[23u8, 27, 31, 32, 33, 0, 0, 0])?;
                    if let Some(s) = out.si.get_mut(i) {
                        s.push(format!("SIB{n}"));
                    }
                }
            }
        }
    }
    if !next {
        return Some(());
    }
    // v1610
    let (a, next) = (p.flag()?, p.flag()?);
    if a {
        let id = p.flag()?;
        for _ in 0..p.int(1, 6)? {
            let (x, y) = (p.flag()?, p.flag()?);
            let _ = (x, y); // each has one value: no bits
            if p.flag()? {
                p.int(1, 6)?;
            } else {
                if p.flag()? {
                    p.bits(12)?;
                }
                let n = 2 + p.small(1)?;
                p.bits(4 * n)?;
            }
            p.flag()?;
        }
        p.bits(24)?;
        if id {
            p.bits(28)?;
        }
        p.flag()?;
    }
    if !next {
        return Some(());
    }
    // v1700
    let (a, _next) = (p.flag()?, p.flag()?);
    if a {
        let _list = p.flag()?;
        out.ntn_barred = Some(!p.flag()?);
    }
    Some(())
}

/// One NPRACH resource (coverage level) of SIB2-NB.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nprach {
    pub period_ms: u16,
    pub start_ms: u16,
    pub first_subcarrier: u8,
    pub subcarriers: u8,
    pub repetitions: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sib2 {
    pub paging_cycle: u16,
    pub nprach: Vec<Nprach>,
    /// NRS power of the cell, dBm.
    pub nrs_power_dbm: i8,
    /// Uplink carrier (EARFCN) when it is not the band's usual distance away.
    pub ul_earfcn: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Ephemeris {
    /// Earth-fixed position (m) and velocity (m/s).
    State { pos: [f64; 3], vel: [f64; 3] },
    /// Orbital elements: m, —, and degrees.
    Orbit {
        semi_major_m: f64,
        eccentricity: f64,
        periapsis_deg: f64,
        node_deg: f64,
        inclination_deg: f64,
        anomaly_deg: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sib31 {
    pub ephemeris: Ephemeris,
    /// The delay the network has on its side (both ways), ms.
    pub common_ta_ms: Option<f64>,
    /// Its drift, µs/s.
    pub common_ta_drift: Option<f64>,
    pub validity_s: u16,
    pub k_offset_ms: u16,
}

impl Sib31 {
    /// The point under the satellite: longitude and latitude (geocentric),
    /// degrees, and its distance from the Earth's centre in km.
    pub fn sub_satellite(&self) -> Option<(f64, f64, f64)> {
        let Ephemeris::State { pos: [x, y, z], .. } = self.ephemeris else {
            return None;
        };
        let r = (x * x + y * y + z * z).sqrt();
        (r > 6.3e6).then(|| {
            (
                y.atan2(x).to_degrees(),
                (z / r).asin().to_degrees(),
                r / 1e3,
            )
        })
    }

    /// One way from the network's reference point to the satellite, km.
    pub fn feeder_km(&self) -> Option<f64> {
        self.common_ta_ms.map(|t| t * 299.792_458 / 2.0)
    }

    pub fn describe(&self) -> String {
        let mut s = match self.ephemeris {
            Ephemeris::State { vel, .. } => {
                let v = vel.iter().map(|v| v * v).sum::<f64>().sqrt();
                match self.sub_satellite() {
                    Some((lon, lat, r)) => format!(
                        "satellite over {:.2}°{} {:.2}°{}, radius {r:.0} km, {v:.1} m/s Earth-fixed",
                        lon.abs(),
                        if lon < 0.0 { "W" } else { "E" },
                        lat.abs(),
                        if lat < 0.0 { "S" } else { "N" },
                    ),
                    None => "satellite position not given".into(),
                }
            }
            Ephemeris::Orbit {
                semi_major_m,
                eccentricity,
                inclination_deg,
                ..
            } => format!(
                "orbit a {:.0} km, e {eccentricity:.5}, i {inclination_deg:.2}°",
                semi_major_m / 1e3
            ),
        };
        if let (Some(ta), Some(km)) = (self.common_ta_ms, self.feeder_km()) {
            s += &format!(" · common TA {ta:.2} ms ({km:.0} km one way)");
        }
        s + &format!(
            " · K-offset {} ms · valid {} s",
            self.k_offset_ms, self.validity_s
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Sib {
    Sib2(Sib2),
    /// SIB16-NB: UTC as milliseconds of the Unix epoch.
    Time(i64),
    Sib31(Sib31),
    /// Another SIB: its number. What follows it in the message cannot be
    /// read when it is one of Release 13's.
    Other(u8),
}

/// `BCCH-DL-SCH-Message-NB` holding an SI message: its SIBs.
pub fn si(b: &[u8]) -> Option<Vec<Sib>> {
    let mut p = Per::new(b);
    // c1, systemInformation, the systemInformation-r13 alternative; then
    // two bits of optional fields.
    if p.bits(3)? != 0 {
        return None;
    }
    p.bits(2)?;
    let mut out = Vec::new();
    for _ in 0..p.int(1, 32)? {
        if p.flag()? {
            // A SIB of a later release, in an open type.
            if p.flag()? {
                return None;
            }
            let i = p.small(6)?;
            let n = 8 * p.length()?;
            let s = p.b.get(p.at..p.at + n)?;
            p.at += n;
            let number = [15u8, 20, 22, 23, 27, 31, 32, 33].get(i).copied();
            out.push(match number {
                Some(31) => Sib::Sib31(sib31(s)?),
                n => Sib::Other(n.unwrap_or(0)),
            });
            continue;
        }
        match p.int(0, 5)? {
            0 => out.push(Sib::Sib2(sib2(&mut p)?)),
            5 => out.push(Sib::Time(sib16(&mut p)?)),
            n => {
                out.push(Sib::Other([2, 3, 4, 5, 14][n as usize]));
                break;
            }
        }
    }
    Some(out)
}

fn sib2(p: &mut Per) -> Option<Sib2> {
    let ext = p.flag()?;
    let (multi, late) = (p.flag()?, p.flag()?);
    // radioResourceConfigCommon
    let rr_ext = p.flag()?;
    let gap = p.flag()?;
    // rach-ConfigCommon
    let rach_ext = p.flag()?;
    let fail_offset = p.flag()?;
    p.int(0, 10)?;
    p.bits(6)?;
    for _ in 0..p.int(1, 3)? {
        p.bits(6)?;
    }
    if fail_offset {
        p.bits(4)?;
    }
    if rach_ext {
        p.additions()?;
    }
    p.bits(2)?; // bcch-Config
    let paging_cycle = p.pick(&[128u16, 256, 512, 1024])?;
    p.bits(8)?;
    // nprach-Config
    let thresholds = p.flag()?;
    p.flag()?;
    if thresholds {
        for _ in 0..p.int(1, 2)? {
            p.int(0, 97)?;
        }
    }
    let mut nprach = Vec::new();
    for _ in 0..p.int(1, 3)? {
        let period_ms = p.pick(&[40u16, 80, 160, 240, 320, 640, 1280, 2560])?;
        let start_ms = p.pick(&[8u16, 16, 32, 64, 128, 256, 512, 1024])?;
        let first_subcarrier = p.pick(&[0u8, 12, 24, 36, 2, 18, 34, 0])?;
        let subcarriers = p.pick(&[12u8, 24, 36, 48])?;
        p.bits(2)?;
        p.bits(3)?;
        let repetitions = p.pick(&[1u8, 2, 4, 8, 16, 32, 64, 128])?;
        p.bits(4 + 3 + 2)?;
        nprach.push(Nprach {
            period_ms,
            start_ms,
            first_subcarrier,
            subcarriers,
            repetitions,
        });
    }
    let nrs_power_dbm = p.int(-60, 50)? as i8;
    // npusch-ConfigCommon
    let (srs, dmrs) = (p.flag()?, p.flag()?);
    for _ in 0..p.int(1, 3)? {
        p.bits(3)?;
    }
    if srs {
        p.bits(4)?;
    }
    if dmrs {
        let (a, b, c) = (p.flag()?, p.flag()?, p.flag()?);
        if a {
            p.int(0, 12)?;
        }
        p.int(0, 2)?;
        if b {
            p.int(0, 14)?;
        }
        p.int(0, 3)?;
        if c {
            p.int(0, 30)?;
        }
    }
    p.flag()?;
    p.int(0, 29)?;
    if gap {
        p.bits(6)?;
    }
    p.int(-126, 24)?;
    p.bits(3)?;
    p.int(-1, 6)?;
    if rr_ext {
        p.additions()?;
    }
    // ue-TimersAndConstants
    let t_ext = p.flag()?;
    p.bits(3 + 3)?;
    p.int(0, 6)?;
    p.bits(3)?;
    p.int(0, 6)?;
    p.bits(3)?;
    if t_ext {
        p.additions()?;
    }
    // freqInfo
    let mut ul_earfcn = None;
    if p.flag()? {
        let off = p.flag()?;
        ul_earfcn = Some(p.bits(18)? as u32);
        if off {
            p.int(0, 20)?;
        }
    }
    p.int(1, 32)?;
    p.bits(3)?; // timeAlignmentTimerCommon
    if multi {
        for _ in 0..p.int(1, 8)? {
            p.bits(5)?;
        }
    }
    if late {
        p.octets()?;
    }
    if ext {
        p.additions()?;
    }
    Some(Sib2 {
        paging_cycle,
        nprach,
        nrs_power_dbm,
        ul_earfcn,
    })
}

fn sib16(p: &mut Per) -> Option<i64> {
    let ext = p.flag()?;
    let (time, late) = (p.flag()?, p.flag()?);
    let mut ms = None;
    if time {
        let (dst, leap, local) = (p.flag()?, p.flag()?, p.flag()?);
        // 10 ms units from 00:00 on 1 January 1900.
        ms = Some(p.bits(39)? as i64 * 10 - 2_208_988_800_000);
        if dst {
            p.bits(2)?;
        }
        if leap {
            p.bits(8)?;
        }
        if local {
            p.bits(7)?;
        }
    }
    if late {
        p.octets()?;
    }
    if ext {
        p.additions()?;
    }
    ms
}

fn sib31(b: &[u8]) -> Option<Sib31> {
    let mut p = Per::new(b);
    p.bits(2)?; // extension bit, lateNonCriticalExtension
    // ServingSatelliteInfo-r17
    p.flag()?;
    let (epoch, _k_mac) = (p.flag()?, p.flag()?);
    let ephemeris = if p.flag()? {
        const DEG: f64 = 2.341e-8 * 180.0 / std::f64::consts::PI;
        Ephemeris::Orbit {
            semi_major_m: 6.5e6 + p.bits(33)? as f64 * 4.249e-3,
            eccentricity: p.bits(20)? as f64 * 1.431e-8,
            periapsis_deg: p.bits(28)? as f64 * DEG,
            node_deg: p.bits(28)? as f64 * DEG,
            inclination_deg: p.int(-67_108_864, 67_108_863)? as f64 * DEG,
            anomaly_deg: p.bits(28)? as f64 * DEG,
        }
    } else {
        let mut pos = [0f64; 3];
        for x in &mut pos {
            *x = p.int(-33_554_432, 33_554_431)? as f64 * 1.3;
        }
        let mut vel = [0f64; 3];
        for v in &mut vel {
            *v = p.int(-131_072, 131_071)? as f64 * 0.06;
        }
        Ephemeris::State { pos, vel }
    };
    let (ta, drift, variation) = (p.flag()?, p.flag()?, p.flag()?);
    let common_ta_ms = if ta {
        Some(p.int(0, 8_316_827)? as f64 * 32.552_08e-6)
    } else {
        None
    };
    let common_ta_drift = if drift {
        Some(p.int(-261_935, 261_935)? as f64 * 0.2e-3)
    } else {
        None
    };
    if variation {
        p.int(0, 29_479)?;
    }
    let validity_s = p.pick(&[
        5u16, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 120, 180, 240, 900,
    ])?;
    if epoch {
        p.bits(10 + 4)?;
    }
    Some(Sib31 {
        ephemeris,
        common_ta_ms,
        common_ta_drift,
        validity_s,
        k_offset_ms: p.bits(10)? as u16,
    })
}
