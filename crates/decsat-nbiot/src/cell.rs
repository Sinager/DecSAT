//! Where a cell's channels are in time and frequency (TS 36.211 clause 10.2,
//! TS 36.213 clause 16.4 and TS 36.331 clause 5.2).

/// Resource elements of the NPBCH, in mapping order: it always leaves room
/// for the reference signals of two NB-IoT ports and four LTE ports.
pub fn npbch_res(pci: u16) -> Vec<(usize, usize)> {
    let v = usize::from(pci % 3);
    (3..14)
        .flat_map(|l| (0..12).map(move |k| (l, k)))
        .filter(|&(l, k)| !(matches!(l % 7, 0 | 1 | 4 | 5 | 6) && k % 3 == v))
        .collect()
}

/// Resource elements of an NPDSCH subframe outside an LTE carrier.
pub fn data_res(pci: u16, ports: usize) -> Vec<(usize, usize)> {
    let v = usize::from(pci % 6);
    (0..14usize)
        .flat_map(|l| (0..12usize).map(move |k| (l, k)))
        .filter(|&(l, k)| {
            let at = |p: usize| {
                let v0 = if (p == 0) == (l % 7 == 5) { 0 } else { 3 };
                k % 6 == (v0 + v) % 6
            };
            l % 7 < 5 || !(0..ports).any(at)
        })
        .collect()
}

/// SIB1-NB's transport block and repetitions from the MIB-NB's
/// `schedulingInfoSIB1` (TS 36.213 tables 16.4.1.3-3 and 16.4.1.5.2-1).
pub fn sib1_format(scheduling: u8) -> Option<(usize, u32)> {
    let tbs = *[208usize, 328, 440, 680].get(usize::from(scheduling / 3))?;
    Some((tbs, [4, 8, 16][usize::from(scheduling % 3)]))
}

/// If this subframe carries SIB1-NB: the frame its repetition started in and
/// which of the eight subframes it is.
pub fn sib1_part(pci: u16, repetitions: u32, sfn: u32, sf: usize) -> Option<(u32, usize)> {
    if sf != 4 {
        return None;
    }
    let first = match repetitions {
        4 => 16 * u32::from(pci % 4),
        8 => 16 * u32::from(pci % 2),
        _ => u32::from(pci % 2),
    };
    let every = 256 / repetitions;
    let at = (sfn % 1024 + 1024 - first) % every;
    (at < 16 && at.is_multiple_of(2)).then(|| ((sfn + 1024 - at) % 1024, (at / 2) as usize))
}

/// Subframes an SI message of `tbs` bits takes.
pub fn si_subframes(tbs: usize) -> usize {
    if tbs <= 120 { 2 } else { 8 }
}

/// One SI message's schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiEntry {
    pub period: u32,
    pub every: u32,
    pub tbs: usize,
}

/// SIB1-NB's scheduling information.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SiSchedule {
    pub sib1_repetitions: u32,
    /// SIB1-NB's bit where the HSFN starts (used by the test transmitter).
    pub hsfn_at: usize,
    pub entries: Vec<SiEntry>,
    /// SI window, in frames.
    pub window: u32,
    pub offset: u32,
    /// Subframes that may carry NPDSCH, over 10 or 40 ms; empty for all.
    pub bitmap: Vec<u8>,
    /// SIB1-NB also goes in subframe 3.
    pub sib1_extra: bool,
}

impl SiSchedule {
    /// If a transmission of message `n` starts in frame `abs` (HSFN × 1024 +
    /// SFN): which one of its window it is.
    pub fn starts(&self, n: usize, abs: u32) -> Option<u32> {
        let e = self.entries.get(n)?;
        let first = n as u32 * self.window + self.offset;
        let rel = (abs % e.period + 2 * e.period - first % e.period) % e.period;
        (rel < self.window && rel.is_multiple_of(e.every)).then_some(rel / e.every)
    }

    /// Can this subframe carry an SI message?
    pub fn usable(&self, pci: u16, sfn: u32, sf: usize) -> bool {
        let sib1 = sib1_part(pci, self.sib1_repetitions, sfn, 4).is_some();
        !(sf == 0
            || sf == 5
            || (sf == 9 && sfn.is_multiple_of(2))
            || (sib1 && (sf == 4 || (sf == 3 && self.sib1_extra)))
            || (!self.bitmap.is_empty()
                && self.bitmap[(sfn as usize * 10 + sf) % self.bitmap.len()] == 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_counts() {
        for pci in 0..12 {
            assert_eq!(npbch_res(pci).len(), 100);
            assert_eq!(data_res(pci, 1).len(), 160);
            assert_eq!(data_res(pci, 2).len(), 152);
        }
    }

    #[test]
    fn sib1_is_sent_as_often_as_the_mib_says() {
        for reps in [4u32, 8, 16] {
            for pci in 0..4 {
                let n = (0..256)
                    .filter(|&f| sib1_part(pci, reps, f, 4).is_some())
                    .count();
                assert_eq!(n as u32, 8 * reps, "pci {pci} reps {reps}");
            }
        }
    }
}
