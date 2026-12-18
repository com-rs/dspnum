//! # dspnum-signal — signal processing
//!
//! Windows, spectral estimation, filtering, resampling, phase unwrapping and the
//! elementary operations on complex signals. Nothing here assumes a waveform, a link or
//! a sensor: the libraries built on dspnum give these blocks their meaning.
//!
//! | Module | Content |
//! |---|---|
//! | [`filter`] | pulse shapes (rectangular, NRZ, raised cosine, root-raised cosine, return-to-zero), FIR filtering (`same` alignment), low-pass FIR design, Butterworth and Bessel IIR low-pass, moving average |
//! | [`phase`] | the unwrapping of a phase sequence |
//! | [`resample`] | up- and down-sampling, decimation, band-limited resampling, fractional delay |
//! | [`signal`] | normalisations, frequency shift and rotation, a memoryless map of the envelope |
//! | [`spectrum`] | spectral estimation: Welch's method with its options, the cross-spectral density and the coherence, the averaged periodogram |
//! | [`window`] | the sums of cosines (Hann, Hamming, Blackman, Blackman–Harris, flat top) and the Dolph–Chebyshev window, their coherent gain and noise bandwidth |
//!
//! # Examples
//! ```
//! use dspnum_signal::filter::{pulse_shape, fir_filter, PulseShape};
//! use dspnum_signal::resample::upsample;
//! use dspnum_math::C64;
//! let h = pulse_shape(PulseShape::Rrc { rolloff: 0.1 }, 4, 64)?;
//! assert!((h.iter().sum::<f64>() - 1.0).abs() < 1e-12);       // unit DC gain
//! let x = upsample(&[C64::new(1.0, 0.0); 8], 4);
//! assert_eq!(fir_filter(&h, &x).len(), x.len());
//! # Ok::<(), dspnum_core::Error>(())
//! ```

pub mod filter;
pub mod phase;
pub mod resample;
pub mod signal;
pub mod spectrum;
pub mod window;
