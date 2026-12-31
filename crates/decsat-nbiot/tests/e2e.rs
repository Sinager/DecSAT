//! Transmitter -> impaired IQ -> receiver.

use decsat_nbiot::rrc::{Deployment, Ephemeris};
use decsat_nbiot::session::{NbiotSession, look};
use decsat_nbiot::tx::Cell;
use num_complex::Complex32;

struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> Complex32 {
        let r = (-self.uniform().max(1e-300).ln()).sqrt();
        let a = 2.0 * std::f64::consts::PI * self.uniform();
        Complex32::new((r * a.cos()) as f32, (r * a.sin()) as f32)
    }
}

/// The ports through a flat channel each, a carrier offset and noise at
/// `es_n0` dB a resource element, then every fourth sample (480 kS/s).
fn channel(tx: &[Vec<Complex32>], hz: f64, es_n0: f64) -> Vec<Complex32> {
    let mut rng = Rng(0x5EED_1234_5678_9ABC);
    let h = [
        Complex32::from_polar(0.8, 1.1),
        Complex32::from_polar(0.6, -2.0),
    ];
    // A resource element of unit power is 1/12 a sample, over 128 samples
    // of the FFT's 1.92 MHz; at a quarter of the rate a quarter of the noise.
    let sigma = (128.0 / 12.0 / 4.0 * 10f64.powf(-es_n0 / 10.0)).sqrt() as f32;
    let w = 2.0 * std::f64::consts::PI * hz / 1.92e6;
    (0..tx[0].len())
        .step_by(4)
        .map(|i| {
            let s: Complex32 = tx.iter().zip(&h).map(|(t, h)| t[i] * h).sum();
            let g: f32 = h[..tx.len()].iter().map(|h| h.norm_sqr()).sum();
            s / g.sqrt()
                * Complex32::from_polar(1.0, ((w * i as f64) % std::f64::consts::TAU) as f32)
                + rng.gauss() * sigma
        })
        .collect()
}

fn run(pci: u16, ports: usize, hz: f64, es_n0: f64) -> decsat_nbiot::NbiotView {
    // From just before the SFN and the HSFN's lower bits wrap.
    let tx = Cell::example(pci, ports).frames(559 * 1024 + 1000, 700);
    let iq = channel(&tx, hz, es_n0);
    let mut rx = NbiotSession::new(480e3);
    for c in iq.chunks(10_007) {
        rx.push(c);
    }
    rx.view()
}

fn check(v: &decsat_nbiot::NbiotView, pci: u16, ports: u8, hz: f64) {
    assert_eq!(v.pci, Some(pci), "{}", v.message);
    assert_eq!(v.ports, ports);
    assert!((v.carrier_hz - hz).abs() < 15.0, "{}", v.carrier_hz);
    let m = v.mib.expect("MIB");
    assert_eq!(m.deployment, Deployment::Standalone);
    let s = v.sib1.as_ref().expect("SIB1");
    assert_eq!(s.plmns[0].to_string(), "901-98");
    assert_eq!((s.tac, s.cell_id, s.band), (0x3A99, 0x1C139, 255));
    assert_eq!((s.barred, s.ntn_barred), (true, Some(false)));
    assert_eq!(
        s.si,
        [["SIB2"], ["SIB31"]].map(|n| n.map(String::from).to_vec())
    );
    let s2 = v.sib2.as_ref().expect("SIB2");
    assert_eq!(s2.nrs_power_dbm, 50);
    assert_eq!(s2.nprach[0].period_ms, 640);
    let s31 = v.sib31.expect("SIB31");
    let Ephemeris::State { pos, .. } = s31.ephemeris else {
        panic!("state vectors expected")
    };
    assert!((pos[0] - 29_384_869.0 * 1.3).abs() < 2_000.0);
    let (lon, lat, r) = s31.sub_satellite().unwrap();
    assert!((lon - 24.86).abs() < 0.01 && (lat + 2.99).abs() < 0.01);
    assert!((r - 42_158.0).abs() < 1.0);
    assert_eq!((s31.k_offset_ms, s31.validity_s), (550, 240));
    assert_eq!(
        (v.sib1_bad, v.si_bad, v.mib_bad),
        (0, 0, 0),
        "{}",
        v.message
    );
    assert!(
        v.mib_good >= 8 && v.sib1_good >= 8 && v.si_good >= 8,
        "{}",
        v.message
    );
    assert_eq!(v.hsfn, Some(560));
}

#[test]
fn one_port() {
    let v = run(1, 1, -1_430.0, 10.0);
    check(&v, 1, 1, -1_430.0);
    assert!((v.es_n0_db - 10.0).abs() < 1.0, "{}", v.es_n0_db);
    assert!(v.load.unwrap() < 0.02);
}

#[test]
fn two_ports_and_another_cell() {
    check(&run(317, 2, 6_200.0, 8.0), 317, 2, 6_200.0);
}

#[test]
fn weak() {
    // Below the noise in each resource element: the repetitions carry it.
    let v = run(502, 1, 900.0, -2.0);
    assert_eq!(v.pci, Some(502), "{}", v.message);
    assert!(v.mib_good >= 8 && v.sib1_good >= 8, "{}", v.message);
    assert!(v.sib31.is_some(), "{}", v.message);
}

#[test]
fn lost_samples_are_recovered_from() {
    let tx = Cell::example(1, 1).frames(559 * 1024, 900);
    let mut iq = channel(&tx, 500.0, 10.0);
    // 61.3 ms gone after 3 s: the frame clock and the frame number both jump.
    let at = 3 * 480_000;
    iq.drain(at..at + 29_424);
    let mut rx = NbiotSession::new(480e3);
    for c in iq.chunks(10_007) {
        rx.push(c);
    }
    let v = rx.view();
    // The last frame lacks the few samples the filter needs past it.
    assert_eq!((v.sfn, v.hsfn), (Some(898), Some(559)), "{}", v.message);
    assert!(v.locked && v.mib_bad <= 2, "{}", v.message);
    assert!(v.mib_good >= 9, "{}", v.message);
}

#[test]
fn nothing_there() {
    let mut rng = Rng(77);
    let noise: Vec<Complex32> = (0..960_000).map(|_| rng.gauss()).collect();
    assert_eq!(look(&noise, 480e3, 0.0), None);
    // A single carrier as wide: 151.2 kBd 16QAM, like BGAN's.
    let mut level = Complex32::default();
    let mut t = 1.0;
    let qam: Vec<Complex32> = (0..960_000)
        .map(|_| {
            t += 151.2 / 480.0;
            if t >= 1.0 {
                t -= 1.0;
                let mut l = || (rng.uniform() * 4.0).floor() as f32 * 2.0 - 3.0;
                level = Complex32::new(l(), l());
            }
            level + rng.gauss() * 0.3
        })
        .collect();
    assert_eq!(look(&qam, 480e3, 0.0), None);
}

#[test]
fn too_narrow_is_said() {
    let mut rx = NbiotSession::new(100e3);
    rx.push(&[Complex32::default(); 64]);
    assert!(rx.view().too_narrow);
}
