//! The multi-stream complex signal.
//!
//! A [`Signal`] is two-dimensional, streams × samples, in standard (row-major) layout,
//! with its sample rate; a single channel is `n_streams == 1`. Several antennas,
//! polarisations or sensors therefore reuse the same functions.
//!
//! # Examples
//! ```
//! use dspnum_core::signal::Signal;
//! use dspnum_core::units::Hertz;
//! let s = Signal::zeros(2, 1024, Hertz(64e9));
//! assert_eq!((s.n_streams(), s.len()), (2, 1024));
//! assert_eq!(s.stream(1).len(), 1024);
//! ```

use crate::C64;
use crate::error::{Error, Result, expect_len, same_len};
use crate::units::Hertz;
use ndarray::{Array2, ArrayView1};

/// A complex baseband waveform, `[n_streams, n_samples]`, with its sample rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Signal {
    // standard (row-major) layout, always
    data: Array2<C64>,
    sample_rate: Hertz,
}

impl Signal {
    /// A waveform from its samples (`[n_streams, n_samples]`) and its sample rate.
    pub fn new(data: Array2<C64>, sample_rate: Hertz) -> Signal {
        let data = if data.is_standard_layout() { data } else { data.as_standard_layout().into_owned() };
        Signal { data, sample_rate }
    }

    /// `n_streams` streams of `n_samples` zeros.
    pub fn zeros(n_streams: usize, n_samples: usize, sample_rate: Hertz) -> Signal {
        Signal { data: Array2::from_elem((n_streams, n_samples), C64::new(0.0, 0.0)), sample_rate }
    }

    /// A single-stream waveform.
    ///
    /// # Errors
    /// Never in practice; the signature matches [`Signal::from_streams`].
    pub fn from_stream(x: Vec<C64>, sample_rate: Hertz) -> Result<Signal> {
        let n = x.len();
        let data = Array2::from_shape_vec((1, n), x).map_err(|e| Error::Shape(e.to_string()))?;
        Ok(Signal { data, sample_rate })
    }

    /// A waveform from several streams of equal length.
    ///
    /// # Errors
    /// [`Error::Shape`] if the streams have different lengths.
    pub fn from_streams(streams: &[Vec<C64>], sample_rate: Hertz) -> Result<Signal> {
        let n = streams.first().map_or(0, Vec::len);
        for s in streams {
            same_len(s.len(), n, "streams")?;
        }
        let flat: Vec<C64> = streams.iter().flatten().copied().collect();
        let data = Array2::from_shape_vec((streams.len(), n), flat).map_err(|e| Error::Shape(e.to_string()))?;
        Ok(Signal { data, sample_rate })
    }

    /// Sample rate.
    pub fn sample_rate(&self) -> Hertz {
        self.sample_rate
    }

    /// Number of streams.
    pub fn n_streams(&self) -> usize {
        self.data.nrows()
    }

    /// Number of samples per stream.
    pub fn len(&self) -> usize {
        self.data.ncols()
    }

    /// Whether the streams are empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Stream `i` as a slice.
    pub fn stream(&self, i: usize) -> &[C64] {
        let n = self.len();
        &self.as_slice()[i * n..(i + 1) * n]
    }

    /// Stream `i` as an `ndarray` view.
    pub fn stream_view(&self, i: usize) -> ArrayView1<'_, C64> {
        self.data.row(i)
    }

    /// Stream `i` as a mutable slice.
    pub fn stream_mut(&mut self, i: usize) -> &mut [C64] {
        let n = self.len();
        &mut self.as_slice_mut()[i * n..(i + 1) * n]
    }

    /// All the samples, stream after stream (the layout is always standard).
    fn as_slice(&self) -> &[C64] {
        self.data.as_slice().unwrap_or(&[])
    }

    /// All the samples, stream after stream, mutable.
    fn as_slice_mut(&mut self) -> &mut [C64] {
        self.data.as_slice_mut().unwrap_or(&mut [])
    }

    /// The streams, one vector each (the inverse of [`Signal::from_streams`]).
    ///
    /// # Examples
    /// ```
    /// use dspnum_core::signal::Signal;
    /// use dspnum_core::units::Hertz;
    /// use num_complex::Complex64 as C64;
    /// let streams = vec![vec![C64::new(1.0, 0.0); 3], vec![C64::new(0.0, 1.0); 3]];
    /// let x = Signal::from_streams(&streams, Hertz(1.0))?;
    /// assert_eq!(x.to_streams(), streams);
    /// # Ok::<(), dspnum_core::Error>(())
    /// ```
    pub fn to_streams(&self) -> Vec<Vec<C64>> {
        (0..self.n_streams()).map(|i| self.stream(i).to_vec()).collect()
    }

    /// The samples, `[n_streams, n_samples]`.
    pub fn as_array(&self) -> &Array2<C64> {
        &self.data
    }

    /// The samples, mutable.
    pub fn as_array_mut(&mut self) -> &mut Array2<C64> {
        &mut self.data
    }

    /// Resize to `n_streams × n_samples` at `sample_rate` (the content is reset when the
    /// shape changes), for the `_into` methods.
    pub fn resize(&mut self, n_streams: usize, n_samples: usize, sample_rate: Hertz) {
        if self.data.dim() != (n_streams, n_samples) {
            self.data = Array2::from_elem((n_streams, n_samples), C64::new(0.0, 0.0));
        }
        self.sample_rate = sample_rate;
    }

    /// Make `self` the single stream `x` at `sample_rate`, reusing its storage when the
    /// length is unchanged.
    pub fn set_stream(&mut self, x: &[C64], sample_rate: Hertz) {
        self.resize(1, x.len(), sample_rate);
        self.as_slice_mut().copy_from_slice(x);
    }

    /// Make `self` a copy of `other`, reusing its storage when the shape is unchanged
    pub fn assign(&mut self, other: &Signal) {
        self.resize(other.n_streams(), other.len(), other.sample_rate);
        self.data.assign(&other.data);
        self.sample_rate = other.sample_rate;
    }

    /// Make `self` the streams `streams` at `sample_rate`, reusing its storage when the
    /// shape is unchanged.
    ///
    /// # Errors
    /// [`Error::Shape`] if the streams have different lengths (`self` is then left
    /// unchanged).
    pub fn set_streams(&mut self, streams: &[Vec<C64>], sample_rate: Hertz) -> Result<()> {
        let n = streams.first().map_or(0, Vec::len);
        for s in streams {
            same_len(s.len(), n, "streams")?;
        }
        self.resize(streams.len(), n, sample_rate);
        for (i, x) in streams.iter().enumerate() {
            self.stream_mut(i).copy_from_slice(x);
        }
        Ok(())
    }

    /// Fill `out` with `f(stream index, stream)` for every stream of `self`, at the
    /// same shape and sampling rate: the body of the `_into` methods of the blocks that
    /// process the streams independently.
    ///
    /// # Errors
    /// The first error of `f`; [`Error::Shape`] if `f` returns another number of
    /// samples than it was given, rather than leaving the samples of an earlier use of
    /// `out` in place.
    pub fn try_map_streams(
        &self,
        out: &mut Signal,
        mut f: impl FnMut(usize, &[C64]) -> Result<Vec<C64>>,
    ) -> Result<()> {
        out.resize(self.n_streams(), self.len(), self.sample_rate());
        for s in 0..self.n_streams() {
            let y = f(s, self.stream(s))?;
            expect_len(y.len(), self.len(), "samples returned")?;
            for (o, v) in out.as_array_mut().row_mut(s).iter_mut().zip(y) {
                *o = v;
            }
        }
        Ok(())
    }

    /// [`Signal::try_map_streams`] for an `f` that cannot fail.
    ///
    /// # Panics
    /// If `f` returns another number of samples than it was given (a broken invariant
    /// of the calling block).
    pub fn map_streams(&self, out: &mut Signal, mut f: impl FnMut(usize, &[C64]) -> Vec<C64>) {
        if let Err(e) = self.try_map_streams(out, |s, x| Ok(f(s, x))) {
            panic!("map_streams: {e}");
        }
    }

    /// Make `out` a copy of `self` (its storage reused when the shape is unchanged), then apply `f(stream index, stream)` to every stream of `out` in place: the
    /// body of the `_into` methods of the blocks that transform the samples where they
    /// are, with no allocation per stream.
    ///
    /// # Examples
    /// ```
    /// use dspnum_core::signal::Signal;
    /// use dspnum_core::units::Hertz;
    /// use num_complex::Complex64 as C64;
    /// let x = Signal::from_streams(&[vec![C64::new(1.0, 0.0); 3], vec![C64::new(0.0, 1.0); 3]], Hertz(1.0))?;
    /// let mut out = Signal::zeros(0, 0, Hertz(1.0));
    /// x.map_streams_in_place(&mut out, |s, y| y.iter_mut().for_each(|v| *v *= (s + 1) as f64));
    /// assert_eq!(out.stream(1), &[C64::new(0.0, 2.0); 3]);
    /// # Ok::<(), dspnum_core::Error>(())
    /// ```
    pub fn map_streams_in_place(&self, out: &mut Signal, mut f: impl FnMut(usize, &mut [C64])) {
        out.assign(self);
        for s in 0..out.n_streams() {
            f(s, out.stream_mut(s));
        }
    }

    /// Mean power of every stream, `mean(|x|²)`.
    pub fn power(&self) -> Vec<f64> {
        let n = self.len().max(1) as f64;
        (0..self.n_streams()).map(|i| self.stream(i).iter().map(C64::norm_sqr).sum::<f64>() / n).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setters_reuse_the_storage_of_an_unchanged_shape() {
        let mut out = Signal::zeros(1, 4, Hertz(1.0));
        let p = out.as_array().as_ptr();
        out.set_stream(&[C64::new(1.0, 0.0); 4], Hertz(2.0));
        assert_eq!((out.as_array().as_ptr(), out.sample_rate()), (p, Hertz(2.0)));
        out.set_streams(&[vec![C64::new(0.0, 1.0); 2], vec![C64::new(0.0, 2.0); 2]], Hertz(2.0)).unwrap();
        assert_eq!(out.stream(1), &[C64::new(0.0, 2.0); 2]);
        assert!(out.set_streams(&[vec![C64::new(0.0, 1.0); 2], vec![]], Hertz(2.0)).is_err());
        let x = Signal::from_streams(&[vec![C64::new(3.0, 0.0); 2], vec![C64::new(4.0, 0.0); 2]], Hertz(5.0)).unwrap();
        let p = out.as_array().as_ptr();
        out.assign(&x);
        out.stream_mut(1)[0] = C64::new(0.0, 0.0);
        assert_eq!((out.as_array().as_ptr(), out.sample_rate()), (p, Hertz(5.0)));
        assert_eq!(out.stream(1), &[C64::new(0.0, 0.0), C64::new(4.0, 0.0)]);
    }

    #[test]
    fn streams_and_reshape() {
        let s = Signal::from_streams(&[vec![C64::new(1.0, 0.0); 3], vec![C64::new(0.0, 2.0); 3]], Hertz(1.0)).unwrap();
        assert_eq!(s.power(), vec![1.0, 4.0]);
        assert!(Signal::from_streams(&[vec![C64::new(0.0, 0.0); 2], vec![]], Hertz(1.0)).is_err());
        let mut b = Signal::zeros(1, 2, Hertz(1.0));
        b.resize(2, 5, Hertz(2.0));
        assert_eq!((b.n_streams(), b.len(), b.as_array().len()), (2, 5, 10));
        assert_eq!(
            Signal::new(s.as_array().t().to_owned(), Hertz(1.0)).stream(2),
            &[C64::new(1.0, 0.0), C64::new(0.0, 2.0)]
        );
    }

    #[test]
    fn try_map_streams_rejects_a_short_stream_instead_of_keeping_stale_samples() {
        let x = Signal::from_streams(&[vec![C64::new(1.0, 0.0); 4]], Hertz(1.0)).unwrap();
        // a reused buffer of the same shape, full of samples of an earlier block
        let mut out = Signal::from_streams(&[vec![C64::new(9.0, 9.0); 4]], Hertz(1.0)).unwrap();
        let err = x.try_map_streams(&mut out, |_, s| Ok(s[..3].to_vec())).unwrap_err();
        assert!(matches!(err, Error::Shape(_)), "{err}");
        assert!(x.try_map_streams(&mut out, |_, s| Ok([s, s].concat())).is_err());
        x.try_map_streams(&mut out, |_, s| Ok(s.iter().map(|v| v * 2.0).collect())).unwrap();
        assert_eq!(out.stream(0), &[C64::new(2.0, 0.0); 4]);
    }

    #[test]
    fn map_streams_in_place_reuses_the_output_and_keeps_the_rate() {
        let x = Signal::from_streams(&[vec![C64::new(1.0, 0.0); 4], vec![C64::new(0.0, 1.0); 4]], Hertz(3.0)).unwrap();
        let mut out = Signal::zeros(2, 4, Hertz(1.0));
        let p = out.as_array().as_ptr();
        x.map_streams_in_place(&mut out, |s, y| y[0] *= (s + 2) as f64);
        assert_eq!((out.as_array().as_ptr(), out.sample_rate()), (p, Hertz(3.0)));
        assert_eq!(
            (out.stream(0)[0], out.stream(1)[0], out.stream(1)[1]),
            (C64::new(2.0, 0.0), C64::new(0.0, 3.0), C64::new(0.0, 1.0))
        );
    }

    #[test]
    #[should_panic(expected = "map_streams")]
    fn map_streams_panics_on_a_short_stream() {
        let x = Signal::from_streams(&[vec![C64::new(1.0, 0.0); 4]], Hertz(1.0)).unwrap();
        let mut out = x.clone();
        x.map_streams(&mut out, |_, s| s[..2].to_vec());
    }
}
