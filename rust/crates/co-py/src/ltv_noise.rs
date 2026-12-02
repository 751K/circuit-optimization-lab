//! Python bindings for `co_core::ltv_noise` (circuitopt/analysis/ltv_noise.py wraps them).
//!
//! Every entry borrows the caller's contiguous float64 arrays (no copy of the
//! steps x n x n G/C stacks) and releases the GIL for the whole run.

use co_core::ltv_noise::Stack;
use numpy::ndarray::{Array2, Array3};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use co_core::ltv_noise::LtvSystem;

use crate::convert::core_error;

pub(crate) fn slice<'a, D: numpy::ndarray::Dimension>(
    array: &'a numpy::PyReadonlyArray<'_, f64, D>,
    name: &str,
) -> PyResult<&'a [f64]> {
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous float64 array")))
}

/// A stack of per-step matrices from Python: a dense `(steps, rows, cols)`
/// array, or a packed `(values (steps, nnz), index (nnz,), rows, cols)` tuple
/// whose `index` holds flat row-major positions (see `co_core::ltv_noise::Stack`).
#[derive(FromPyObject)]
pub enum StackArg<'py> {
    Dense(PyReadonlyArray3<'py, f64>),
    Packed(
        (
            PyReadonlyArray2<'py, f64>,
            PyReadonlyArray1<'py, i64>,
            usize,
            usize,
        ),
    ),
}

/// A [`StackArg`] with its index converted, ready to borrow as a `Stack`.
pub struct StackView<'py> {
    arg: StackArg<'py>,
    index: Vec<usize>,
}

impl<'py> StackView<'py> {
    pub(crate) fn new(arg: StackArg<'py>, name: &str) -> PyResult<Self> {
        let index = match &arg {
            StackArg::Dense(_) => Vec::new(),
            StackArg::Packed((values, index, rows, cols)) => {
                let index = index.as_slice().map_err(|_| {
                    PyValueError::new_err(format!("{name} index must be a contiguous int64 array"))
                })?;
                if values.shape()[1] != index.len()
                    || index.iter().any(|&i| i < 0 || i as usize >= rows * cols)
                {
                    return Err(PyValueError::new_err(format!(
                        "{name}: packed values must be (steps, nnz) with nnz in-range indices"
                    )));
                }
                index.iter().map(|&i| i as usize).collect()
            }
        };
        Ok(Self { arg, index })
    }

    /// (steps, rows, cols)
    pub(crate) fn shape(&self) -> (usize, usize, usize) {
        match &self.arg {
            StackArg::Dense(a) => (a.shape()[0], a.shape()[1], a.shape()[2]),
            StackArg::Packed((v, _, rows, cols)) => (v.shape()[0], *rows, *cols),
        }
    }

    pub(crate) fn stack(&self, name: &str) -> PyResult<Stack<'_>> {
        Ok(match &self.arg {
            StackArg::Dense(a) => {
                let (_, rows, cols) = self.shape();
                Stack::dense(rows, cols, slice(a, name)?)
            }
            StackArg::Packed((v, _, rows, cols)) => {
                Stack::packed(*rows, *cols, &self.index, slice(v, name)?)
            }
        })
    }
}

/// The borrowed system arguments shared by every entry point.
pub struct SystemArgs<'py> {
    t: PyReadonlyArray1<'py, f64>,
    g: StackView<'py>,
    c: StackView<'py>,
    b: PyReadonlyArray2<'py, f64>,
    sw: PyReadonlyArray2<'py, f64>,
    bf: PyReadonlyArray2<'py, f64>,
    kf: PyReadonlyArray2<'py, f64>,
    taus: PyReadonlyArray1<'py, f64>,
    dln: f64,
}

impl<'py> SystemArgs<'py> {
    fn system(&self) -> PyResult<LtvSystem<'_>> {
        let (steps, n, _) = self.g.shape();
        let ns = self.b.shape()[1];
        let nf = self.bf.shape()[1];
        if self.b.shape()[0] != n || self.bf.shape()[0] != n {
            return Err(PyValueError::new_err("B and B_f must have n rows"));
        }
        Ok(LtvSystem {
            n,
            steps,
            t: slice(&self.t, "t")?,
            g: self.g.stack("G")?,
            c: self.c.stack("C")?,
            ns,
            b: slice(&self.b, "B")?,
            sw: slice(&self.sw, "S_w")?,
            nf,
            bf: slice(&self.bf, "B_f")?,
            kf: slice(&self.kf, "K")?,
            taus: slice(&self.taus, "taus")?,
            dln: self.dln,
        })
    }
}

/// Exact covariance (na x na) of F_a = sum_k coef[k, a] * e^T v_k.
#[pyfunction]
#[pyo3(signature = (t, g, c, b, sw, bf, kf, taus, dln, coef, e, white=true, flicker=true))]
#[allow(clippy::too_many_arguments)]
pub fn ltv_functional_cov<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    g: StackArg<'py>,
    c: StackArg<'py>,
    b: PyReadonlyArray2<'py, f64>,
    sw: PyReadonlyArray2<'py, f64>,
    bf: PyReadonlyArray2<'py, f64>,
    kf: PyReadonlyArray2<'py, f64>,
    taus: PyReadonlyArray1<'py, f64>,
    dln: f64,
    coef: PyReadonlyArray2<'py, f64>,
    e: PyReadonlyArray1<'py, f64>,
    white: bool,
    flicker: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (g, c) = (StackView::new(g, "G")?, StackView::new(c, "C")?);
    let args = SystemArgs {
        t,
        g,
        c,
        b,
        sw,
        bf,
        kf,
        taus,
        dln,
    };
    let sys = args.system()?;
    let na = coef.shape()[1];
    let coef_s = slice(&coef, "coef")?;
    let e_s = slice(&e, "e")?;
    let out = py
        .detach(|| sys.functional_cov(coef_s, na, e_s, white, flicker))
        .map_err(core_error)?;
    Ok(Array2::from_shape_vec((na, na), out)
        .expect("na x na")
        .into_pyarray(py))
}

/// Exact variance of each probe row e_p^T v_k at every step (steps x np).
#[pyfunction]
#[pyo3(signature = (t, g, c, b, sw, bf, kf, taus, dln, probes, white=true, flicker=true))]
#[allow(clippy::too_many_arguments)]
pub fn ltv_probe_variance<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    g: StackArg<'py>,
    c: StackArg<'py>,
    b: PyReadonlyArray2<'py, f64>,
    sw: PyReadonlyArray2<'py, f64>,
    bf: PyReadonlyArray2<'py, f64>,
    kf: PyReadonlyArray2<'py, f64>,
    taus: PyReadonlyArray1<'py, f64>,
    dln: f64,
    probes: PyReadonlyArray2<'py, f64>,
    white: bool,
    flicker: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (g, c) = (StackView::new(g, "G")?, StackView::new(c, "C")?);
    let args = SystemArgs {
        t,
        g,
        c,
        b,
        sw,
        bf,
        kf,
        taus,
        dln,
    };
    let sys = args.system()?;
    let np = probes.shape()[0];
    let steps = sys.steps;
    let probes_s = slice(&probes, "probes")?;
    let out = py
        .detach(|| sys.probe_variance(probes_s, np, white, flicker))
        .map_err(core_error)?;
    Ok(Array2::from_shape_vec((steps, np), out)
        .expect("steps x np")
        .into_pyarray(py))
}

/// Monte-Carlo samples (samples x np x n_mc) of each probe at `sample_steps`.
#[pyfunction]
#[pyo3(signature = (t, g, c, b, sw, bf, kf, taus, dln, sample_steps, probes, n_mc, seed,
                    white=true, flicker=true))]
#[allow(clippy::too_many_arguments)]
pub fn ltv_monte_carlo<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    g: StackArg<'py>,
    c: StackArg<'py>,
    b: PyReadonlyArray2<'py, f64>,
    sw: PyReadonlyArray2<'py, f64>,
    bf: PyReadonlyArray2<'py, f64>,
    kf: PyReadonlyArray2<'py, f64>,
    taus: PyReadonlyArray1<'py, f64>,
    dln: f64,
    sample_steps: Vec<usize>,
    probes: PyReadonlyArray2<'py, f64>,
    n_mc: usize,
    seed: u64,
    white: bool,
    flicker: bool,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (g, c) = (StackView::new(g, "G")?, StackView::new(c, "C")?);
    let args = SystemArgs {
        t,
        g,
        c,
        b,
        sw,
        bf,
        kf,
        taus,
        dln,
    };
    let sys = args.system()?;
    let np = probes.shape()[0];
    let probes_s = slice(&probes, "probes")?;
    let nsamp = sample_steps.len();
    let out = py
        .detach(|| sys.monte_carlo(&sample_steps, probes_s, np, n_mc, seed, white, flicker))
        .map_err(core_error)?;
    Ok(Array3::from_shape_vec((nsamp, np, n_mc), out)
        .expect("samples x np x n_mc")
        .into_pyarray(py))
}

/// Small-signal response (nr x steps x n) to input perturbations `du`
/// (G/C/Gin/Cin dense or packed, see [`StackArg`])
/// (nr x steps x ni) along a recorded linearization, with the transient's own
/// integration coefficients `coef` (steps x 3). See
/// `co_core::ltv_noise::linear_response`.
#[pyfunction]
#[pyo3(signature = (g, c, gin, cin, coef, du, dc_start=true))]
#[allow(clippy::too_many_arguments)]
pub fn ltv_linear_response<'py>(
    py: Python<'py>,
    g: StackArg<'py>,
    c: StackArg<'py>,
    gin: StackArg<'py>,
    cin: StackArg<'py>,
    coef: PyReadonlyArray2<'py, f64>,
    du: PyReadonlyArray3<'py, f64>,
    dc_start: bool,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (g, c) = (StackView::new(g, "G")?, StackView::new(c, "C")?);
    let (gin, cin) = (StackView::new(gin, "Gin")?, StackView::new(cin, "Cin")?);
    let (steps, n, _) = g.shape();
    let ni = gin.shape().2;
    let nr = du.shape()[0];
    if du.shape()[1] != steps || du.shape()[2] != ni {
        return Err(PyValueError::new_err(
            "du must be (perturbations, steps, inputs)",
        ));
    }
    let (gs, cs, gis, cis, cos, dus) = (
        g.stack("G")?,
        c.stack("C")?,
        gin.stack("Gin")?,
        cin.stack("Cin")?,
        slice(&coef, "coef")?,
        slice(&du, "du")?,
    );
    let out = py
        .detach(|| {
            co_core::ltv_noise::linear_response(
                n, steps, ni, gs, cs, gis, cis, cos, dus, nr, dc_start,
            )
        })
        .map_err(core_error)?;
    Ok(Array3::from_shape_vec((nr, steps, n), out)
        .expect("nr x steps x n")
        .into_pyarray(py))
}
