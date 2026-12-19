//! # dspnum-oracle — dspnum against NumPy and SciPy
//!
//! The outputs of NumPy and SciPy are recorded once by `tools/record_oracle.py` (`just
//! oracle`) into `tests/oracle/<module>.json`, with the call, the inputs, the versions and
//! the command; the tests of this crate, one module per file of the oracle, feed the same
//! inputs to dspnum and compare with written tolerances. `tests/oracle/correspondence.toml`
//! maps every public function of dspnum to its case here, or says why NumPy and SciPy
//! have none (`docs/CORRESPONDENCE.md`, `python3 tools/correspondence.py --check`).
//!
//! A tolerance is `|got - want| ≤ atol + rtol |want|`, element by element.

use dspnum_core::C64;
use ndarray::Array2;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock, PoisonError};

#[cfg(test)]
mod detection;
#[cfg(test)]
mod fft;
#[cfg(test)]
mod filter;
#[cfg(test)]
mod geometry;
#[cfg(test)]
mod linalg;
#[cfg(test)]
mod phase;
#[cfg(test)]
mod polynomial;
#[cfg(test)]
mod quadrature;
#[cfg(test)]
mod resample;
#[cfg(test)]
mod root;
#[cfg(test)]
mod search;
#[cfg(test)]
mod sequences;
#[cfg(test)]
mod signal;
#[cfg(test)]
mod sparse;
#[cfg(test)]
mod special;
#[cfg(test)]
mod spectrum;
#[cfg(test)]
mod stats;
#[cfg(test)]
mod window;

/// The recorded cases of one module, `tests/oracle/<module>.json`.
pub struct Oracle {
    module: String,
    cases: serde_json::Map<String, Value>,
}

impl Oracle {
    /// The oracle file of `module`, read once per run of the tests.
    ///
    /// # Panics
    /// If the file is missing or not the JSON that `tools/record_oracle.py` writes.
    pub fn load(module: &str) -> &'static Oracle {
        static CACHE: OnceLock<Mutex<HashMap<String, &'static Oracle>>> = OnceLock::new();
        let mut cache = CACHE.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner);
        cache.entry(module.to_string()).or_insert_with(|| Box::leak(Box::new(Oracle::read(module))))
    }

    fn read(module: &str) -> Oracle {
        let path = format!("{}/oracle/{module}.json", env!("CARGO_MANIFEST_DIR"));
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e} (run `just oracle {module}`)"));
        let mut doc: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
        let Some(Value::Object(cases)) = doc.get_mut("cases").map(Value::take) else { panic!("{path}: no cases") };
        Oracle { module: module.to_string(), cases }
    }

    /// The case `name`.
    ///
    /// # Panics
    /// If the module has no such case.
    pub fn case(&self, name: &str) -> Case<'_> {
        let v = self.cases.get(name).unwrap_or_else(|| panic!("{}: no case {name}", self.module));
        Case { name: format!("{}::{name}", self.module), value: v }
    }

    /// The names of the cases that start with `prefix`.
    pub fn names(&self, prefix: &str) -> Vec<String> {
        let names: Vec<String> = self.cases.keys().filter(|k| k.starts_with(prefix)).cloned().collect();
        assert!(!names.is_empty(), "{}: no case starts with {prefix}", self.module);
        names
    }
}

/// One recorded call: its inputs and its output.
pub struct Case<'a> {
    /// `module::case`, for the messages.
    pub name: String,
    value: &'a Value,
}

impl Case<'_> {
    /// The input `key`.
    ///
    /// # Panics
    /// If the case has no such input.
    pub fn input(&self, key: &str) -> &Value {
        self.value["inputs"].get(key).unwrap_or_else(|| panic!("{}: no input {key}", self.name))
    }

    /// The output.
    pub fn output(&self) -> &Value {
        &self.value["output"]
    }

    /// The field `key` of the output.
    ///
    /// # Panics
    /// If the output has no such field.
    pub fn out(&self, key: &str) -> &Value {
        self.value["output"].get(key).unwrap_or_else(|| panic!("{}: no output {key}", self.name))
    }
}

/// A real number.
///
/// # Panics
/// If `v` is not a number.
pub fn real(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

/// An unsigned integer.
///
/// # Panics
/// If `v` is not one.
pub fn int(v: &Value) -> usize {
    v.as_u64().unwrap_or_else(|| panic!("not an unsigned integer: {v}")) as usize
}

/// A list of real numbers.
pub fn reals(v: &Value) -> Vec<f64> {
    list(v).iter().map(real).collect()
}

/// A list of integers, as `i64`.
///
/// # Panics
/// If an element is not an integer.
pub fn ints(v: &Value) -> Vec<i64> {
    list(v).iter().map(|x| x.as_i64().unwrap_or_else(|| panic!("not an integer: {x}"))).collect()
}

/// A complex number: `{"re", "im"}`, or a real number.
pub fn complex(v: &Value) -> C64 {
    match v.get("re") {
        Some(re) => C64::new(real(re), real(&v["im"])),
        None => C64::new(real(v), 0.0),
    }
}

/// A list of complex numbers: `{"re": […], "im": […]}`, or a list of real numbers.
pub fn complexes(v: &Value) -> Vec<C64> {
    match v.get("re") {
        Some(re) => reals(re).into_iter().zip(reals(&v["im"])).map(|(a, b)| C64::new(a, b)).collect(),
        None => reals(v).into_iter().map(|a| C64::new(a, 0.0)).collect(),
    }
}

/// A complex matrix: rows, `{"re": [[…]], "im": [[…]]}` or a real list of rows.
pub fn cmatrix(v: &Value) -> Array2<C64> {
    let (re, im) = if let Some(re) = v.get("re") {
        (rows(re), rows(&v["im"]))
    } else {
        let re = rows(v);
        let im = re.iter().map(|r| vec![0.0; r.len()]).collect();
        (re, im)
    };
    let (m, n) = (re.len(), re.first().map_or(0, Vec::len));
    Array2::from_shape_fn((m, n), |(i, j)| C64::new(re[i][j], im[i][j]))
}

/// A real matrix, a list of rows.
pub fn rmatrix(v: &Value) -> Array2<f64> {
    let r = rows(v);
    let (m, n) = (r.len(), r.first().map_or(0, Vec::len));
    Array2::from_shape_fn((m, n), |(i, j)| r[i][j])
}

fn rows(v: &Value) -> Vec<Vec<f64>> {
    list(v).iter().map(reals).collect()
}

fn list(v: &Value) -> &Vec<Value> {
    v.as_array().unwrap_or_else(|| panic!("not a list: {v}"))
}

/// Assert `|got - want| ≤ atol + rtol |want|` element by element.
///
/// # Panics
/// On another length or the first element out of tolerance, with the largest error.
pub fn assert_close(what: &str, got: &[f64], want: &[f64], rtol: f64, atol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: {} values for {}", got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        // false for a NaN on either side
        let (err, tol) = ((g - w).abs(), atol + rtol * w.abs());
        assert!(err <= tol, "{what}[{i}]: {g} against {w} (error {err:e}, tolerance {tol:e})");
    }
}

/// [`assert_close`] of complex values, on the modulus of the difference.
///
/// # Panics
/// As [`assert_close`].
pub fn assert_close_c(what: &str, got: &[C64], want: &[C64], rtol: f64, atol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: {} values for {}", got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let (err, tol) = ((g - w).norm(), atol + rtol * w.norm());
        assert!(err <= tol, "{what}[{i}]: {g} against {w} (error {err:e}, tolerance {tol:e})");
    }
}

/// [`assert_close`] of one value.
///
/// # Panics
/// As [`assert_close`].
pub fn assert_close1(what: &str, got: f64, want: f64, rtol: f64, atol: f64) {
    assert_close(what, &[got], &[want], rtol, atol);
}
