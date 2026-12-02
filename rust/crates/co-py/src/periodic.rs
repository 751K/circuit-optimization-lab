//! Periodic (PSS/PAC/PNoise) bindings: the discrete orbit operator (PAC,
//! PNoise adjoint, source harmonics, shooting monodromy), HB blocks and PSD
//! folding. The orbit linearization itself comes from the transient engine's
//! record.

use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{
    Complex64, IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use co_core::periodic;
use co_core::periodic_orbit::{self, DiscreteOrbitOperator, Drive, OrbitRecord};

use crate::convert::core_error;
use crate::ltv_noise::{StackArg, StackView, slice};

/// Assemble dense harmonic-balance G+jwC and C conversion blocks.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn periodic_hb_blocks<'py>(
    py: Python<'py>,
    gf: PyReadonlyArray3<'py, Complex64>,
    cf: PyReadonlyArray3<'py, Complex64>,
    sidebands: usize,
    fundamental: f64,
    charge_caps: bool,
) -> PyResult<(
    Bound<'py, PyArray2<Complex64>>,
    Bound<'py, PyArray2<Complex64>>,
)> {
    let gf_view = gf.as_array();
    let cf_view = cf.as_array();
    let shape = gf_view.dim();
    if shape != cf_view.dim() || shape.0 == 0 || shape.1 == 0 || shape.1 != shape.2 {
        return Err(PyValueError::new_err(
            "gf and cf must have matching shape (samples, state, state)",
        ));
    }
    if !gf_view.is_standard_layout() || !cf_view.is_standard_layout() {
        return Err(PyValueError::new_err(
            "gf and cf must be C-contiguous complex128 arrays",
        ));
    }
    if !fundamental.is_finite() || fundamental < 0.0 {
        return Err(PyValueError::new_err(
            "fundamental must be a finite non-negative frequency",
        ));
    }
    let gf = gf
        .as_slice()
        .map_err(|_| PyValueError::new_err("gf must be C-contiguous complex128"))?;
    let cf = cf
        .as_slice()
        .map_err(|_| PyValueError::new_err("cf must be C-contiguous complex128"))?;
    let result = py
        .detach(move || {
            periodic::hb_blocks(
                gf,
                cf,
                shape.0,
                shape.1,
                sidebands,
                fundamental,
                charge_caps,
            )
        })
        .ok_or_else(|| PyValueError::new_err("periodic HB dimensions overflow"))?;
    let admittance = Array2::from_shape_vec((result.size, result.size), result.admittance)
        .map_err(|error| PyRuntimeError::new_err(format!("invalid HB shape: {error}")))?;
    let capacitance = Array2::from_shape_vec((result.size, result.size), result.capacitance)
        .map_err(|error| PyRuntimeError::new_err(format!("invalid HB shape: {error}")))?;
    Ok((admittance.into_pyarray(py), capacitance.into_pyarray(py)))
}

/// Fold scalar thermal and flicker sources through periodic adjoints.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn periodic_fold_psd<'py>(
    py: Python<'py>,
    adjs: PyReadonlyArray2<'py, Complex64>,
    frequencies: PyReadonlyArray1<'py, f64>,
    sidebands: usize,
    fundamental: f64,
    p_indices: PyReadonlyArray2<'py, i64>,
    q_indices: PyReadonlyArray2<'py, i64>,
    thermal: PyReadonlyArray3<'py, Complex64>,
    flicker: PyReadonlyArray2<'py, Complex64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
    let adj_shape = adjs.as_array().dim();
    let p_shape = p_indices.as_array().dim();
    let q_shape = q_indices.as_array().dim();
    let thermal_shape = thermal.as_array().dim();
    let flicker_shape = flicker.as_array().dim();
    let harmonics = sidebands
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| PyValueError::new_err("sideband count overflows"))?;
    let modulation_width = sidebands
        .checked_mul(4)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| PyValueError::new_err("sideband count overflows"))?;
    let frequency_count = frequencies.len()?;
    let source_count = p_shape.0;
    if adj_shape.0 != frequency_count
        || p_shape != (source_count, harmonics)
        || q_shape != p_shape
        || thermal_shape != (source_count, harmonics, harmonics)
        || flicker_shape != (source_count, modulation_width)
    {
        return Err(PyValueError::new_err(
            "periodic noise arrays have inconsistent dimensions",
        ));
    }
    if !fundamental.is_finite() || fundamental < 0.0 {
        return Err(PyValueError::new_err(
            "fundamental must be a finite non-negative frequency",
        ));
    }
    let adjs = adjs
        .as_slice()
        .map_err(|_| PyValueError::new_err("adjs must be C-contiguous complex128"))?;
    let frequencies = frequencies
        .as_slice()
        .map_err(|_| PyValueError::new_err("frequencies must be contiguous float64"))?;
    let p_indices = p_indices
        .as_slice()
        .map_err(|_| PyValueError::new_err("p_indices must be C-contiguous int64"))?;
    let q_indices = q_indices
        .as_slice()
        .map_err(|_| PyValueError::new_err("q_indices must be C-contiguous int64"))?;
    let thermal = thermal
        .as_slice()
        .map_err(|_| PyValueError::new_err("thermal must be C-contiguous complex128"))?;
    let flicker = flicker
        .as_slice()
        .map_err(|_| PyValueError::new_err("flicker must be C-contiguous complex128"))?;
    let result = py
        .detach(move || {
            periodic::fold_psd(
                adjs,
                frequencies,
                adj_shape.1,
                sidebands,
                fundamental,
                p_indices,
                q_indices,
                source_count,
                thermal,
                flicker,
            )
        })
        .ok_or_else(|| PyValueError::new_err("invalid periodic noise array contents"))?;
    let output = Array1::from_vec(result.output);
    let devices = Array2::from_shape_vec((result.sources, result.frequencies), result.devices)
        .map_err(|error| PyRuntimeError::new_err(format!("invalid PSD shape: {error}")))?;
    Ok((output.into_pyarray(py), devices.into_pyarray(py)))
}

/// The record arguments shared by the discrete-orbit entry points.
struct RecordArgs<'py> {
    tau: PyReadonlyArray1<'py, f64>,
    period: f64,
    coefficients: PyReadonlyArray2<'py, f64>,
    g: StackView<'py>,
    c: StackView<'py>,
    nodes: usize,
    internal: usize,
}

impl RecordArgs<'_> {
    fn record(&self) -> PyResult<OrbitRecord<'_>> {
        let coefficients = slice(&self.coefficients, "coefficients")?;
        if self.coefficients.as_array().dim().1 != 3 {
            return Err(PyValueError::new_err("coefficients must be (samples, 3)"));
        }
        Ok(OrbitRecord {
            tau: slice(&self.tau, "tau")?,
            period: self.period,
            coefficients,
            g: self.g.stack("G")?,
            c: self.c.stack("C")?,
            nodes: self.nodes,
            internal: self.internal,
        })
    }
}

/// The discrete periodic small-signal operator of one PSS orbit record
/// (`co_core::periodic_orbit`): built once per record/output/drive, then PAC
/// responses, PNoise node adjoints and per-step source harmonics per call.
///
/// `tau` are the record's sample times from the period start, `coefficients`
/// the integrator's `(samples, 3)` `[a0, a1, a2]`, `G`/`C` the record's
/// stacks (packed tuples or dense arrays), `nodes` the shooting state size and
/// `internal` the device-internal unknowns after it. `weights` is the output
/// sense vector over the state; `drive` an optional
/// `(Gin, Cin, amplitudes)` of the record's input couplings and one complex
/// amplitude per input.
#[pyclass(name = "DiscreteOrbitOperator", module = "circuitopt_core", frozen)]
pub(crate) struct PyDiscreteOrbitOperator {
    inner: DiscreteOrbitOperator,
}

#[pymethods]
impl PyDiscreteOrbitOperator {
    #[new]
    #[pyo3(signature = (tau, period, coefficients, g, c, nodes, internal, weights, drive=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn new<'py>(
        py: Python<'py>,
        tau: PyReadonlyArray1<'py, f64>,
        period: f64,
        coefficients: PyReadonlyArray2<'py, f64>,
        g: StackArg<'py>,
        c: StackArg<'py>,
        nodes: usize,
        internal: usize,
        weights: PyReadonlyArray1<'py, f64>,
        drive: Option<(
            StackArg<'py>,
            StackArg<'py>,
            PyReadonlyArray1<'py, Complex64>,
        )>,
    ) -> PyResult<Self> {
        let args = RecordArgs {
            tau,
            period,
            coefficients,
            g: StackView::new(g, "G")?,
            c: StackView::new(c, "C")?,
            nodes,
            internal,
        };
        let record = args.record()?;
        let weights = slice(&weights, "weights")?;
        let drive_views = match drive {
            Some((gin, cin, amplitudes)) => Some((
                StackView::new(gin, "Gin")?,
                StackView::new(cin, "Cin")?,
                amplitudes,
            )),
            None => None,
        };
        let drive = match &drive_views {
            Some((gin, cin, amplitudes)) => Some(Drive {
                g: gin.stack("Gin")?,
                c: cin.stack("Cin")?,
                amplitudes: amplitudes.as_slice().map_err(|_| {
                    PyValueError::new_err("amplitudes must be contiguous complex128")
                })?,
            }),
            None => None,
        };
        let inner = py
            .detach(|| DiscreteOrbitOperator::build(&record, weights, drive.as_ref()))
            .map_err(core_error)?;
        Ok(Self { inner })
    }

    /// Sideband-0 output response to the drive at each frequency (Hz).
    fn pac<'py>(
        &self,
        py: Python<'py>,
        freqs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
        let freqs = slice(&freqs, "freqs")?;
        let out = py.detach(|| self.inner.pac(freqs)).map_err(core_error)?;
        Ok(Array1::from_vec(out).into_pyarray(py))
    }

    /// Per-sideband node adjoints `(freqs, 2K+1, nodes)`.
    fn adjoint<'py>(
        &self,
        py: Python<'py>,
        freqs: PyReadonlyArray1<'py, f64>,
        max_sideband: usize,
        fundamental: f64,
    ) -> PyResult<Bound<'py, PyArray3<Complex64>>> {
        let freqs = slice(&freqs, "freqs")?;
        let count = freqs.len();
        let out = py
            .detach(|| self.inner.adjoint(freqs, max_sideband, fundamental))
            .map_err(core_error)?;
        let shape = (count, 2 * max_sideband + 1, self.inner.nodes());
        Ok(Array3::from_shape_vec(shape, out)
            .map_err(|e| PyRuntimeError::new_err(format!("adjoint shape: {e}")))?
            .into_pyarray(py))
    }

    /// Fourier coefficients of per-step samples `(samples - 1, columns)`
    /// laid out like an FFT of length `count`: `(count, columns)`.
    fn harmonics<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray2<'py, Complex64>,
        count: usize,
        fundamental: f64,
    ) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
        let columns = values.as_array().dim().1;
        let values = values
            .as_slice()
            .map_err(|_| PyValueError::new_err("values must be C-contiguous complex128"))?;
        let out = py
            .detach(|| self.inner.harmonics(values, columns, count, fundamental))
            .map_err(core_error)?;
        Ok(Array2::from_shape_vec((count, columns), out)
            .map_err(|e| PyRuntimeError::new_err(format!("harmonics shape: {e}")))?
            .into_pyarray(py))
    }

    /// Node monodromy `(nodes, nodes)`.
    #[getter]
    fn monodromy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.inner.nodes();
        Ok(
            Array2::from_shape_vec((n, n), self.inner.monodromy().to_vec())
                .map_err(|e| PyRuntimeError::new_err(format!("monodromy shape: {e}")))?
                .into_pyarray(py),
        )
    }

    #[getter]
    fn nodes(&self) -> usize {
        self.inner.nodes()
    }

    #[getter]
    fn size(&self) -> usize {
        self.inner.size()
    }

    #[getter]
    fn samples(&self) -> usize {
        self.inner.samples()
    }

    #[getter]
    fn internal(&self) -> usize {
        self.inner.internal()
    }

    #[getter]
    fn charge_rows(&self) -> Vec<usize> {
        self.inner.charge_rows().to_vec()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.nbytes()
    }
}

/// Exact one-period node monodromy `(nodes, nodes)` of an orbit record
/// (the PSS shooting Jacobian is this minus the identity).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_shooting_monodromy<'py>(
    py: Python<'py>,
    tau: PyReadonlyArray1<'py, f64>,
    period: f64,
    coefficients: PyReadonlyArray2<'py, f64>,
    g: StackArg<'py>,
    c: StackArg<'py>,
    nodes: usize,
    internal: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let args = RecordArgs {
        tau,
        period,
        coefficients,
        g: StackView::new(g, "G")?,
        c: StackView::new(c, "C")?,
        nodes,
        internal,
    };
    let record = args.record()?;
    let phi = py
        .detach(|| periodic_orbit::shooting_monodromy(&record))
        .map_err(core_error)?;
    Ok(Array2::from_shape_vec((nodes, nodes), phi)
        .map_err(|e| PyRuntimeError::new_err(format!("monodromy shape: {e}")))?
        .into_pyarray(py))
}
