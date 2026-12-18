//! # dspnum-core — the vocabulary every dspnum crate speaks
//!
//! The complex sample type, the multi-stream signal, the unit newtypes and the decibel
//! conversions, the random generator and the error type. It contains no algorithm: the
//! numerical methods live in `dspnum-math`, the signal processing in `dspnum-signal`
//! (see `docs/ARCHITECTURE.md`).
//!
//! | Module | Content |
//! |---|---|
//! | [`signal`] | [`Signal`], a complex waveform of `streams × samples` with its sample rate |
//! | [`units`] | [`Db`], [`Hertz`], [`Seconds`] and the decibel conversions ([`db2lin`], [`lin2db`], …) |
//! | [`rng`] | [`Rng`] (xoshiro256\*\*), [`SimRng`], [`stream`], [`batch_rng`] |
//! | [`error`] | [`Error`], [`Result`], [`ensure`], [`ensure_shape`], [`expect_len`], [`same_len`] |
//!
//! # Conventions
//!
//! - Complex samples are [`C64`] (`num_complex::Complex<f64>`).
//! - Physical quantities are in SI units unless the name says otherwise (`_db`, `_dbm`,
//!   `_hz`, …).
//! - There is no global or thread-local generator anywhere: every random function takes
//!   a `&mut SimRng`, so every result is reproducible from its seed.
//!
//! [`Signal`]: signal::Signal
//! [`Db`]: units::Db
//! [`Hertz`]: units::Hertz
//! [`Seconds`]: units::Seconds
//! [`db2lin`]: units::db2lin
//! [`lin2db`]: units::lin2db
//! [`Rng`]: rng::Rng
//! [`SimRng`]: rng::SimRng
//! [`stream`]: rng::stream
//! [`batch_rng`]: rng::batch_rng

pub mod error;
pub mod rng;
pub mod signal;
pub mod units;

pub use error::{Error, Result, ensure, ensure_shape, expect_len, same_len};

/// Complex number with `f64` components (the type of every complex sample).
pub type C64 = num_complex::Complex<f64>;

/// The items used by most functions.
pub mod prelude {
    pub use crate::C64;
    pub use crate::error::{Error, Result};
    pub use crate::rng::{Rng, SimRng, batch_rng, stream};
    pub use crate::signal::Signal;
    pub use crate::units::{Db, Hertz, Seconds};
}
