//! Decode a cf32 recording with the receiver alone, without the engine:
//!   nbiot_file FILE.cf32 SAMPLE_RATE
use decsat_nbiot::NbiotSession;
use num_complex::Complex32;
use std::io::Read;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (Some(path), Some(Ok(rate))) = (a.get(1), a.get(2).map(|r| r.parse::<f64>())) else {
        eprintln!("usage: nbiot_file FILE.cf32 SAMPLE_RATE");
        std::process::exit(2);
    };
    let mut f = std::fs::File::open(path).expect("open the recording");
    let mut rx = NbiotSession::new(rate);
    let mut buf = vec![0u8; 1 << 19];
    loop {
        let mut n = 0;
        while n < buf.len() {
            match f.read(&mut buf[n..]).expect("read the recording") {
                0 => break,
                k => n += k,
            }
        }
        let iq: Vec<Complex32> = buf[..n]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                Complex32::new(
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                )
            })
            .collect();
        rx.push(&iq);
        if n < buf.len() {
            break;
        }
    }
    let v = rx.view();
    println!(
        "{}\ncarrier {:+.1} Hz · Es/N0 {:.1} dB · SFN {:?} HSFN {:?} · load {:?}",
        v.message, v.carrier_hz, v.es_n0_db, v.sfn, v.hsfn, v.load
    );
    for l in &v.lines {
        println!("[{:7.2} s] {:5} {}", l.seconds, l.title, l.text);
    }
}
