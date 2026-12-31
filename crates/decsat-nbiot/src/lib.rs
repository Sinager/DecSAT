//! NB-IoT forward-link receiver (3GPP LTE Cat NB, Releases 13 to 17), for
//! terrestrial carriers and for the satellite ones (NB-NTN) that share the
//! L band with BGAN: 180 kHz, twelve OFDM subcarriers of 15 kHz.
//!
//! Receive only, and only what a cell broadcasts to everyone: the cell
//! identity, MIB-NB, SIB1-NB (the network) and the scheduled system
//! information (SIB2-NB, and SIB31-NB with the satellite's position).
//! Paging and the traffic of terminals are not looked at.
//!
//! * [`session`]: the VFO's receiver and what the UI shows
//! * [`ofdm`], [`seq`], [`cell`]: waveform, sequences, channel positions
//! * [`fec`]: CRC, tail-biting convolutional code, rate matching
//! * [`rrc`]: the messages
//! * [`tx`]: a cell to test with

pub mod cell;
pub mod fec;
pub mod ofdm;
pub mod rrc;
pub mod seq;
pub mod session;
pub mod tx;

pub use session::{Found, LEAST_RATE, NbiotSession, NbiotView, VFO_BW, look};
