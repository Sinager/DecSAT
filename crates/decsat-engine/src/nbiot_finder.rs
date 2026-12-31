//! Finds NB-IoT carriers across the span, for the carrier list.
//!
//! The list's detector looks for flat tops. A quiet NB-IoT cell has none: it
//! sends little but the same few blocks again and again, and its averaged
//! spectrum is ragged, so it comes out as ten narrow carriers. Here the
//! spectrum only says where one could be; the cell's synchronisation signals
//! decide, and the pieces are then listed as the one carrier they are.
//!
//! A thread of its own at display priority. The front end hands it a stretch
//! of the signal when it asks for one, never waiting on it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use decsat_core::Iq;
use decsat_dsp::ddc::Ddc;

use crate::carriers::Carrier;

/// The width a found carrier is listed with, Hz: twelve subcarriers.
const WIDTH_HZ: f64 = 180_000.0;
/// Centres tried are this far apart: each look covers 10 kHz either side.
const STEP_HZ: f64 = 15_000.0;
/// Signal looked at, seconds: what a look needs and the filter's start.
const TAKE_S: f64 = 0.5;
/// A band stands this far above the gaps beside it, dB (median, and its
/// lowest tenth).
const MEDIAN_UP_DB: f32 = 4.0;
const LOW_UP_DB: f32 = 2.0;
/// A centre where nothing was found is tried again after this, doubling.
const RETRY: Duration = Duration::from_secs(4);
const RETRY_MOST: Duration = Duration::from_secs(64);
/// A found carrier is looked at again this often, and dropped when missing
/// this many times running.
const RECHECK: Duration = Duration::from_secs(15);
const MISSES: u32 = 3;
/// Looks in one stretch of signal.
const LOOKS: usize = 24;

type Take = Vec<Arc<Vec<Iq>>>;

/// The front end's side: cells found, and the signal asked for.
#[derive(Default)]
pub(crate) struct Finder {
    cells: Mutex<Vec<f64>>,
    wants: AtomicBool,
    stop: AtomicBool,
}

/// Gathers the stretch asked for out of the front end's blocks.
pub(crate) struct Tap {
    finder: Arc<Finder>,
    tx: SyncSender<Take>,
    take: Take,
    have: usize,
    need: usize,
    joins_at: u64,
}

impl Tap {
    /// A block that starts at `at` (samples); a gap starts the take again.
    pub(crate) fn offer(&mut self, at: u64, block: &Arc<Vec<Iq>>) {
        if !self.finder.wants.load(Ordering::Relaxed) {
            return;
        }
        if at != self.joins_at {
            self.take.clear();
            self.have = 0;
        }
        self.joins_at = at + block.len() as u64;
        self.take.push(Arc::clone(block));
        self.have += block.len();
        if self.have >= self.need {
            self.finder.wants.store(false, Ordering::Relaxed);
            self.have = 0;
            let _ = self.tx.try_send(std::mem::take(&mut self.take));
        }
    }
}

impl Drop for Tap {
    /// The front end has ended: no more looks (the thread is not waited for).
    fn drop(&mut self) {
        self.finder.stop.store(true, Ordering::Relaxed);
    }
}

struct Tried {
    hz: f64,
    next: Instant,
    wait: Duration,
}

struct Known {
    hz: f64,
    next: Instant,
    misses: u32,
}

impl Finder {
    /// Start looking; `spectrum` gives the averaged spectrum (dB,
    /// FFT-shifted). The thread ends once the [`Tap`] is dropped.
    pub(crate) fn start(
        rate: f64,
        spectrum: impl Fn() -> Vec<f32> + Send + 'static,
    ) -> (Arc<Finder>, Option<Tap>) {
        let finder = Arc::new(Finder::default());
        if rate < decsat_nbiot::LEAST_RATE {
            return (finder, None);
        }
        let (tx, rx) = sync_channel(1);
        let f = Arc::clone(&finder);
        let thread = std::thread::Builder::new()
            .name("decsat-nbiot-finder".into())
            .spawn(move || {
                crate::thread_priority::set_display_priority();
                f.run(rate, &rx, spectrum);
            });
        let tap = Tap {
            finder: Arc::clone(&finder),
            tx,
            take: Vec::new(),
            have: 0,
            need: (TAKE_S * rate) as usize,
            joins_at: 0,
        };
        (finder, thread.is_ok().then_some(tap))
    }

    fn run(&self, rate: f64, rx: &Receiver<Take>, spectrum: impl Fn() -> Vec<f32>) {
        let mut tried: Vec<Tried> = Vec::new();
        let mut known: Vec<Known> = Vec::new();
        loop {
            // Also the pause between two looks at the spectrum.
            match rx.recv_timeout(Duration::from_millis(400)) {
                Err(RecvTimeoutError::Disconnected) => return,
                Err(RecvTimeoutError::Timeout) => {
                    let db = spectrum();
                    let now = Instant::now();
                    let due = known.iter().any(|k| k.next <= now)
                        || places(&db, rate)
                            .iter()
                            .any(|&hz| is_due(hz, &tried, &known, now));
                    if due {
                        self.wants.store(true, Ordering::Relaxed);
                    }
                }
                Ok(take) => {
                    let now = Instant::now();
                    let mut left = LOOKS;
                    for k in known.iter_mut().filter(|k| k.next <= now) {
                        k.next = now + RECHECK;
                        match look(&take, rate, k.hz) {
                            Some(hz) => (k.hz, k.misses) = (hz, 0),
                            None => k.misses += 1,
                        }
                        left = left.saturating_sub(1);
                    }
                    known.retain(|k| k.misses < MISSES);
                    for hz in places(&spectrum(), rate) {
                        if left == 0 {
                            break;
                        }
                        if self.stop.load(Ordering::Relaxed) {
                            return;
                        }
                        if !is_due(hz, &tried, &known, now) {
                            continue;
                        }
                        left -= 1;
                        if let Some(hz) = look(&take, rate, hz) {
                            known.push(Known {
                                hz,
                                next: Instant::now() + RECHECK,
                                misses: 0,
                            });
                            self.publish(&known);
                        } else if let Some(t) = tried.iter_mut().find(|t| near(t.hz, hz)) {
                            t.wait = (t.wait * 2).min(RETRY_MOST);
                            t.next = Instant::now() + t.wait;
                        } else {
                            tried.push(Tried {
                                hz,
                                next: Instant::now() + RETRY,
                                wait: RETRY,
                            });
                        }
                    }
                    self.publish(&known);
                }
            }
        }
    }

    fn publish(&self, known: &[Known]) {
        *self.cells.lock().unwrap() = known.iter().map(|k| k.hz).collect();
    }

    /// List each cell found as one carrier, in place of its pieces.
    pub(crate) fn apply(&self, carriers: &mut Vec<Carrier>) {
        apply(&self.cells.lock().unwrap(), carriers);
    }
}

fn apply(cells: &[f64], carriers: &mut Vec<Carrier>) {
    for &hz in cells {
        let mut snr_db = 0f32;
        carriers.retain(|c| {
            let piece =
                (c.center_hz - hz).abs() < WIDTH_HZ / 2.0 && c.bandwidth_hz < 1.5 * WIDTH_HZ;
            if piece {
                snr_db = snr_db.max(c.snr_db);
            }
            !piece
        });
        carriers.push(Carrier {
            center_hz: hz,
            bandwidth_hz: WIDTH_HZ,
            symbol_rate_hz: WIDTH_HZ,
            snr_db,
            narrow: false,
            rough: false,
        });
    }
    if !cells.is_empty() {
        carriers.sort_by(|a, b| a.center_hz.total_cmp(&b.center_hz));
    }
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < STEP_HZ / 2.0
}

fn is_due(hz: f64, tried: &[Tried], known: &[Known], now: Instant) -> bool {
    // Two carriers are 180 kHz apart at the least.
    !known.iter().any(|k| (k.hz - hz).abs() < 0.8 * WIDTH_HZ)
        && !tried.iter().any(|t| near(t.hz, hz) && t.next > now)
}

/// The cell's exact centre, if there is one near `hz`.
fn look(take: &Take, rate: f64, hz: f64) -> Option<f64> {
    let mut ddc = Ddc::new(rate, hz, 220_000f64.min(rate));
    let mut x = Vec::new();
    let mut y = Vec::new();
    for b in take {
        y.clear();
        ddc.process(b, &mut y);
        x.extend_from_slice(&y);
    }
    decsat_nbiot::look(&x, ddc.out_rate(), 0.0).map(|f| hz + f.carrier_hz)
}

/// Centres of bands about 180 kHz wide that stand above the gaps on both
/// sides. A wider carrier has none; a BGAN carrier is one, and ruled out by
/// the look.
fn places(db: &[f32], rate: f64) -> Vec<f64> {
    let n = db.len();
    let bin = rate / n.max(1) as f64;
    if n < 64 || bin > STEP_HZ {
        return Vec::new();
    }
    let quantile = |lo: f64, hi: f64, q: f64| -> Option<f32> {
        let at = |f: f64| (f / bin + n as f64 / 2.0).round();
        let (a, b) = (at(lo).max(0.0) as usize, at(hi).min(n as f64) as usize);
        if a >= b {
            return None; // past the span's edge
        }
        let mut v = db[a..b].to_vec();
        let k = ((v.len() - 1) as f64 * q).round() as usize;
        Some(*v.select_nth_unstable_by(k, f32::total_cmp).1)
    };
    let half = WIDTH_HZ / 2.0;
    let steps = ((rate / 2.0 - half) / STEP_HZ).floor().max(0.0) as i64;
    (-steps..=steps)
        .map(|i| i as f64 * STEP_HZ)
        .filter(|&c| {
            // The gap to a neighbour can be narrow: its lowest part counts.
            let gaps = [
                quantile(c - half - 40e3, c - half + 5e3, 0.1),
                quantile(c + half - 5e3, c + half + 40e3, 0.1),
            ];
            let (Some(median), Some(low)) = (
                quantile(c - half + 10e3, c + half - 10e3, 0.5),
                quantile(c - half + 10e3, c + half - 10e3, 0.1),
            ) else {
                return false;
            };
            gaps.into_iter()
                .flatten()
                .all(|g| median > g + MEDIAN_UP_DB && low > g + LOW_UP_DB)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(center_hz: f64, bandwidth_hz: f64) -> Carrier {
        Carrier {
            center_hz,
            bandwidth_hz,
            symbol_rate_hz: bandwidth_hz / 1.2,
            snr_db: 9.0,
            narrow: false,
            rough: true,
        }
    }

    #[test]
    fn a_cells_pieces_become_one_carrier() {
        let mut c = vec![
            piece(-120e3, 15e3),
            piece(-60e3, 5e3),
            piece(0.0, 30e3),
            piece(80e3, 9e3),
            piece(250e3, 100e3),
        ];
        apply(&[1_000.0], &mut c);
        let centres: Vec<f64> = c.iter().map(|c| c.center_hz).collect();
        assert_eq!(centres, [-120e3, 1_000.0, 250e3]);
        assert!(c[1].is_clean() && c[1].snr_db == 9.0);
        // The VFO on it is wide enough, and clear of the neighbour.
        let bw = c[1].vfo_bandwidth_among(&c);
        assert!((200e3..=230e3).contains(&bw), "{bw}");
    }

    #[test]
    fn places_are_bands_of_the_right_width() {
        let (n, rate) = (2048usize, 2e6);
        let spectrum = |width: f64| -> Vec<f32> {
            (0..n)
                .map(|k| {
                    let f = (k as f64 / n as f64 - 0.5) * rate;
                    let ripple = ((k * 7919) % 13) as f32 * 0.3;
                    if (f - 300e3).abs() < width / 2.0 {
                        -80.0 + ripple
                    } else {
                        -95.0 + ripple * 0.2
                    }
                })
                .collect()
        };
        let p = places(&spectrum(180e3), rate);
        assert!(!p.is_empty() && p.len() <= 4, "{p:?}");
        assert!(p.iter().any(|c| (c - 300e3).abs() <= 7.5e3), "{p:?}");
        assert!(places(&spectrum(900e3), rate).is_empty());
        assert!(places(&spectrum(30e3), rate).is_empty());
        assert!(places(&spectrum(0.0), rate).is_empty());
    }

    /// A quiet cell and a QPSK carrier beside it, through the engine: the
    /// list has two carriers.
    #[test]
    fn a_quiet_cell_is_listed_whole() {
        use decsat_core::SampleFormat;
        use decsat_io::{IqFileReader, IqFileWriter};
        let rate = decsat_nbiot::ofdm::FS;
        let tx = decsat_nbiot::tx::Cell::example(77, 1).frames(1000, 200);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let mut qpsk = Iq::default();
        let x: Vec<Iq> = tx[0]
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let turn = |hz: f64| {
                    let a = std::f64::consts::TAU * (hz * i as f64 / rate).fract();
                    Iq::from_polar(1.0, a as f32)
                };
                if i % 32 == 0 {
                    qpsk = Iq::new(random().signum(), random().signum()) * 0.2;
                }
                (v * turn(303_500.0) + qpsk * turn(-400e3) + Iq::new(random(), random())) * 0.2
            })
            .collect();
        let path = std::env::temp_dir().join("decsat-engine-nbiot.cf32");
        let mut w = IqFileWriter::create(&path, SampleFormat::Cf32).unwrap();
        w.write(&x).unwrap();
        w.finish().unwrap();
        let src = IqFileReader::open(&path, SampleFormat::Cf32, rate, 1 << 16).unwrap();
        let eng = crate::Engine::start(
            Box::new(src),
            crate::EngineOptions {
                realtime: false,
                loop_file: true,
                ..Default::default()
            },
        );
        let t0 = Instant::now();
        let mut listed = Vec::new();
        while t0.elapsed() < Duration::from_secs(40) {
            std::thread::sleep(Duration::from_millis(200));
            listed = eng.front().carriers;
            if listed.iter().any(|c| c.bandwidth_hz == WIDTH_HZ) {
                break;
            }
        }
        drop(eng);
        let _ = std::fs::remove_file(&path);
        let near: Vec<&Carrier> = listed
            .iter()
            .filter(|c| (c.center_hz - 303_500.0).abs() < 90e3)
            .collect();
        assert_eq!(near.len(), 1, "{listed:#?}");
        assert!((near[0].center_hz - 303_500.0).abs() < 50.0, "{near:?}");
    }
}
