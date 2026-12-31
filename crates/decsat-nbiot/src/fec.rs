//! Channel coding of the NPBCH and NPDSCH (TS 36.212): CRC, the K = 7
//! tail-biting convolutional code (133, 171, 165) and its rate matching.

const GEN: [u32; 3] = [0o133, 0o171, 0o165];
const STATES: usize = 64;
/// Column permutation of the sub-block interleaver (table 5.1.4-2).
const PERM: [usize; 32] = [
    1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2, 18,
    10, 26, 6, 22, 14, 30,
];

/// CRC over bits, MSB first, register from zero.
fn crc(bits: &[u8], poly: u32, len: u32) -> u32 {
    let mask = (1u64 << len) as u32;
    let mask = mask.wrapping_sub(1);
    bits.iter().fold(0, |r, &b| {
        let f = ((r >> (len - 1)) & 1) ^ u32::from(b);
        ((r << 1) & mask) ^ (f * poly)
    })
}

pub fn crc16(bits: &[u8]) -> u32 {
    crc(bits, 0x1021, 16)
}

pub fn crc24a(bits: &[u8]) -> u32 {
    crc(bits, 0x86_4CFB, 24)
}

/// Bits as a number, MSB first.
pub fn number(bits: &[u8]) -> u32 {
    bits.iter().fold(0, |a, &b| (a << 1) | u32::from(b))
}

/// Append a CRC of `len` bits.
pub fn append(bits: &mut Vec<u8>, value: u32, len: u32) {
    bits.extend((0..len).rev().map(|i| ((value >> i) & 1) as u8));
}

/// Where each bit of the circular buffer comes from: (stream, index).
fn buffer(k: usize) -> Vec<(usize, usize)> {
    let rows = k.div_ceil(32);
    let nulls = 32 * rows - k;
    let mut one = Vec::with_capacity(k);
    for col in PERM {
        for row in 0..rows {
            let i = row * 32 + col;
            if i >= nulls {
                one.push(i - nulls);
            }
        }
    }
    (0..3)
        .flat_map(|s| one.iter().map(move |&i| (s, i)))
        .collect()
}

/// Encode `bits` (CRC included) and rate match to `e` bits.
pub fn encode(bits: &[u8], e: usize) -> Vec<u8> {
    let k = bits.len();
    // Tail biting: the register starts as the last six bits.
    let mut reg = 0u32;
    for &b in &bits[k - 6..] {
        reg = ((reg >> 1) | (u32::from(b) << 6)) & 0x7F;
    }
    let mut d = vec![[0u8; 3]; k];
    for (o, &b) in d.iter_mut().zip(bits) {
        reg = (reg >> 1) | (u32::from(b) << 6);
        for (s, g) in GEN.iter().enumerate() {
            o[s] = ((reg & g).count_ones() & 1) as u8;
        }
    }
    let map = buffer(k);
    (0..e)
        .map(|i| {
            let (s, j) = map[i % map.len()];
            d[j][s]
        })
        .collect()
}

/// Undo the rate matching and decode: `llr` positive for 0, `k` bits out.
pub fn decode(llr: &[f32], k: usize) -> Vec<u8> {
    let map = buffer(k);
    let mut d = vec![[0f32; 3]; k];
    for (i, &l) in llr.iter().enumerate() {
        let (s, j) = map[i % map.len()];
        d[j][s] += l;
    }
    viterbi(&d)
}

/// Wrap-around Viterbi: around the circle three times, the middle kept.
fn viterbi(d: &[[f32; 3]]) -> Vec<u8> {
    let k = d.len();
    // Signs of the three outputs with the seven register bits `r`.
    let sign: Vec<[f32; 3]> = (0..128u32)
        .map(|r| GEN.map(|g| 1.0 - 2.0 * ((r & g).count_ones() & 1) as f32))
        .collect();
    let mut m = [0f32; STATES];
    let mut choice = vec![0u64; 3 * k];
    for (t, c) in choice.iter_mut().enumerate() {
        let l = d[t % k];
        let mut n = [0f32; STATES];
        for (to, out) in n.iter_mut().enumerate() {
            // The register is [new bit | state]; the new state drops bit 0.
            let r0 = to << 1;
            let metric = |r: usize| {
                let s = &sign[r];
                m[r & 63] + s[0] * l[0] + s[1] * l[1] + s[2] * l[2]
            };
            let (a, b) = (metric(r0), metric(r0 | 1));
            if b > a {
                *c |= 1 << to;
            }
            *out = a.max(b);
        }
        let top = n.iter().copied().fold(f32::MIN, f32::max);
        for x in &mut n {
            *x -= top;
        }
        m = n;
    }
    let mut s = (0..STATES)
        .max_by(|&a, &b| m[a].total_cmp(&m[b]))
        .unwrap_or(0);
    let mut out = vec![0u8; k];
    for t in (0..3 * k).rev() {
        if t / k == 1 {
            out[t - k] = (s >> 5) as u8;
        }
        s = ((s << 1) & 63) | ((choice[t] >> s) & 1) as usize;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_at_every_size_used() {
        for (k, e) in [(50, 1600), (50, 200), (232, 2560), (280, 2560), (704, 2432)] {
            let bits: Vec<u8> = (0..k).map(|i| ((i * i + i / 3) % 7 % 2) as u8).collect();
            let llr: Vec<f32> = encode(&bits, e)
                .iter()
                .map(|&b| 1.0 - 2.0 * f32::from(b))
                .collect();
            assert_eq!(decode(&llr, k), bits, "k {k} e {e}");
        }
    }

    #[test]
    fn crc_check_values() {
        let bits: Vec<u8> = b"123456789"
            .iter()
            .flat_map(|b| (0..8).rev().map(move |i| (b >> i) & 1))
            .collect();
        assert_eq!(crc16(&bits), 0x31C3); // CRC-16/XMODEM
        assert_eq!(crc24a(&bits), 0xCD_E703); // CRC-24/LTE-A
    }
}
