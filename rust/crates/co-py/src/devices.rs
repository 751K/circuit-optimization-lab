//! Device-level bindings: OTFT model and batch evaluation, the BSIM4 device
//! handle, and the serial-evaluation scope.

use std::ffi::CString;
use std::os::raw::{c_int, c_void};

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::c_abi::OK;
use crate::c_abi::co_bsim4_eval_vp;
use co_bsim4::CoBsim4;
use co_core::otft;

/// Evaluate this thread's device batches inline for the duration of a `with`
/// block, leaving the parallelism to the caller.
///
/// The BSIM batch pool is process-wide, so concurrent transients all funnel
/// into it and starve each other. A driver that is itself running points,
/// conversions or trials in parallel enters this scope on each worker thread
/// and keeps the cores for its own level. Results are unaffected: batch slots
/// are written independently, so only the schedule changes.
#[pyclass(name = "serial_device_eval", module = "circuitopt_core")]
pub(crate) struct SerialDeviceEval {
    guard: Option<co_bsim4::SerialEvalGuard>,
}

#[pymethods]
impl SerialDeviceEval {
    #[new]
    fn new() -> Self {
        Self { guard: None }
    }

    fn __enter__(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        if slf.guard.is_none() {
            slf.guard = Some(co_bsim4::SerialEvalGuard::enter());
        }
        slf
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&mut self, _args: &Bound<'_, pyo3::types::PyTuple>) -> bool {
        self.guard = None;
        false
    }
}

/// Raw address of the `co_bsim4_eval_vp` C ABI entry, for callers that prefer
/// not to reopen the module with `ctypes.CDLL`.
#[pyfunction]
pub(crate) fn bsim4_eval_vp_address() -> usize {
    // Coerce the fn item to a fn pointer first, then to an address.
    let entry: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
    ) -> c_int = co_bsim4_eval_vp;
    entry as usize
}

fn otft_params_slice(values: &[f64]) -> PyResult<otft::Params> {
    otft::Params::from_slice(values).ok_or_else(|| {
        PyRuntimeError::new_err(format!(
            "OTFT parameter vector must contain exactly {} values, got {}",
            otft::Params::LEN,
            values.len()
        ))
    })
}

pub(crate) fn otft_params(values: Vec<f64>) -> PyResult<otft::Params> {
    otft_params_slice(&values)
}

/// Low-overhead wrapper for scalar OTFT model operations.
///
/// `reference=False` (default) is the production path: `powi(2)` `Vt`, the
/// analytic-Jacobian fast Newton, the analytic terminal derivatives, and
/// `capacitance_charges` — bit-frozen against the golden corpus. `reference=True`
/// selects the root-selection recovery oracle that the retired Python `_impl`
/// kernels used to provide: `powf(2.0)` `Vt`, the finite-difference Jacobian
/// Newton, the finite-difference-from-base terminal derivatives, and the
/// `capacitances` variant — reproducing `_impl` bit-for-bit. The mode is chosen
/// by `pmos_tft_model.rust_otft_reference_mode`; see
/// `docs/rust_core_rewrite_plan.md` §4-D4.
#[pyclass(frozen)]
pub(crate) struct OtftModel {
    params: otft::Params,
    reference: bool,
}

#[pymethods]
impl OtftModel {
    #[new]
    #[pyo3(signature = (params, reference=false))]
    fn new(params: Vec<f64>, reference: bool) -> PyResult<Self> {
        let mut params = otft_params(params)?;
        params.reference = reference;
        Ok(Self { params, reference })
    }

    fn eval_currents(&self, vs: f64, vd: f64, vg: f64, vs1: f64, vd1: f64) -> Vec<f64> {
        otft::eval_currents(&self.params, vs, vd, vg, vs1, vd1).to_vec()
    }

    #[pyo3(signature = (vs, vd, vg, x0s, x0d, tol=1e-12, maxit=40))]
    #[allow(clippy::too_many_arguments)]
    fn newton_internal(
        &self,
        vs: f64,
        vd: f64,
        vg: f64,
        x0s: f64,
        x0d: f64,
        tol: f64,
        maxit: usize,
    ) -> (bool, f64, f64) {
        // Production uses the analytic-Jacobian fast Newton; the reference oracle
        // uses the finite-difference-Jacobian Newton (`_newton_internal_impl`).
        let result = if self.reference {
            otft::newton_internal(&self.params, vs, vd, vg, x0s, x0d, tol, maxit)
        } else {
            otft::newton_internal_fast(&self.params, vs, vd, vg, x0s, x0d, tol, maxit)
        };
        (result.converged, result.vs1, result.vd1)
    }

    fn capacitance_charges(&self, vs: f64, vd: f64, vg: f64, vs1: f64, vd1: f64) -> Vec<f64> {
        otft::capacitance_charges(&self.params, vs, vd, vg, vs1, vd1).to_vec()
    }

    /// Return `(Cgss, Cgdd)`. Production reads them off `capacitance_charges`; the
    /// reference oracle uses the standalone `capacitances` equation
    /// (`_capacitances_impl`), whose intermediate association differs by up to 1 ULP.
    fn capacitances_pair(&self, vs: f64, vd: f64, vg: f64, vs1: f64, vd1: f64) -> (f64, f64) {
        if self.reference {
            let c = otft::capacitances(&self.params, vs, vd, vg, vs1, vd1);
            (c[0], c[1])
        } else {
            let c = otft::capacitance_charges(&self.params, vs, vd, vg, vs1, vd1);
            (c[2], c[3])
        }
    }

    #[pyo3(signature = (vs, vd, vg, vs1, vd1, need_gm=true, need_gds=true, use_abs=false, hh=1e-3))]
    #[allow(clippy::too_many_arguments)]
    fn terminal_derivatives(
        &self,
        vs: f64,
        vd: f64,
        vg: f64,
        vs1: f64,
        vd1: f64,
        need_gm: bool,
        need_gds: bool,
        use_abs: bool,
        hh: f64,
    ) -> (bool, f64, f64) {
        if self.reference {
            // Reference oracle: finite-difference-from-base terminal derivatives
            // (`_terminal_derivatives_impl`), inner Jacobian step `hx = 1e-6`.
            otft::terminal_derivatives(
                &self.params,
                vs,
                vd,
                vg,
                vs1,
                vd1,
                need_gm,
                need_gds,
                use_abs,
                hh,
                1e-6,
            )
        } else {
            let jac = otft::residual_pair_jac_internal(&self.params, vs, vd, vg, vs1, vd1);
            let idc0 = jac[1] - (vs1 - vd1) / 0.1;
            otft::terminal_derivatives_from_jac(
                &self.params,
                vs,
                vd,
                vg,
                vs1,
                vd1,
                jac[0],
                jac[1],
                idc0,
                [jac[2], jac[3], jac[4], jac[5]],
                need_gm,
                need_gds,
                use_abs,
                hh,
            )
        }
    }
}

/// Evaluate solved OTFT operating points in one GIL-free batch.
///
/// Each point is `(Vs, Vd, Vg, Vs1, Vd1)`. The returned tuple contains
/// currents `[5]`, charge/capacitance values `[4]`, residual/Jacobian values
/// `[6]`, and analytic `(ok, gm, gds)` records.
#[pyfunction]
#[pyo3(signature = (params, points, need_gm=true, need_gds=true, use_abs=true, hh=1e-3))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn otft_device_batch<'py>(
    py: Python<'py>,
    params: PyReadonlyArray1<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    need_gm: bool,
    need_gds: bool,
    use_abs: bool,
    hh: f64,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let params = params
        .as_slice()
        .map_err(|_| PyValueError::new_err("params must be a contiguous float64 array"))?;
    let params = otft_params_slice(params)?;
    let point_view = points.as_array();
    let point_shape = point_view.dim();
    if point_shape.1 != 5 {
        return Err(PyValueError::new_err("points must have shape (N, 5)"));
    }
    if !point_view.is_standard_layout() {
        return Err(PyValueError::new_err(
            "points must be a C-contiguous float64 array",
        ));
    }
    let points = points
        .as_slice()
        .map_err(|_| PyValueError::new_err("points must be a C-contiguous float64 array"))?;
    let count = point_shape.0;
    let (currents, charges, jacobians, derivatives) = py.detach(move || {
        let mut currents = Vec::with_capacity(count * 5);
        let mut charges = Vec::with_capacity(count * 4);
        let mut jacobians = Vec::with_capacity(count * 6);
        let mut derivatives = Vec::with_capacity(count * 3);
        for point in points.as_chunks::<5>().0 {
            let [vs, vd, vg, vs1, vd1] = [point[0], point[1], point[2], point[3], point[4]];
            let current = otft::eval_currents(&params, vs, vd, vg, vs1, vd1);
            let charge = otft::capacitance_charges(&params, vs, vd, vg, vs1, vd1);
            let jac = otft::residual_pair_jac_internal(&params, vs, vd, vg, vs1, vd1);
            let idc0 = jac[1] - (vs1 - vd1) / 0.1;
            let derivative = otft::terminal_derivatives_from_jac(
                &params,
                vs,
                vd,
                vg,
                vs1,
                vd1,
                jac[0],
                jac[1],
                idc0,
                [jac[2], jac[3], jac[4], jac[5]],
                need_gm,
                need_gds,
                use_abs,
                hh,
            );
            currents.extend_from_slice(&current);
            charges.extend_from_slice(&charge);
            jacobians.extend_from_slice(&jac);
            derivatives.extend_from_slice(&[f64::from(derivative.0), derivative.1, derivative.2]);
        }
        (currents, charges, jacobians, derivatives)
    });
    let make = |values, width, name: &str| {
        Array2::from_shape_vec((count, width), values)
            .map(|array| array.into_pyarray(py))
            .map_err(|error| PyRuntimeError::new_err(format!("invalid {name} shape: {error}")))
    };
    Ok((
        make(currents, 5, "OTFT currents")?,
        make(charges, 4, "OTFT charges")?,
        make(jacobians, 6, "OTFT Jacobians")?,
        make(derivatives, 3, "OTFT derivatives")?,
    ))
}

/// Evaluate the finite-difference reference terminal derivative path.
#[pyfunction]
#[pyo3(signature = (params, points, need_gm=true, need_gds=true, use_abs=true, hh=1e-3, hx=1e-6))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn otft_terminal_derivatives_batch<'py>(
    py: Python<'py>,
    params: PyReadonlyArray1<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    need_gm: bool,
    need_gds: bool,
    use_abs: bool,
    hh: f64,
    hx: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let params = params
        .as_slice()
        .map_err(|_| PyValueError::new_err("params must be a contiguous float64 array"))?;
    let params = otft_params_slice(params)?;
    let point_view = points.as_array();
    let point_shape = point_view.dim();
    if point_shape.1 != 5 {
        return Err(PyValueError::new_err("points must have shape (N, 5)"));
    }
    if !point_view.is_standard_layout() {
        return Err(PyValueError::new_err(
            "points must be a C-contiguous float64 array",
        ));
    }
    let points = points
        .as_slice()
        .map_err(|_| PyValueError::new_err("points must be a C-contiguous float64 array"))?;
    let count = point_shape.0;
    let values = py.detach(move || {
        let mut values = Vec::with_capacity(count * 3);
        for point in points.as_chunks::<5>().0 {
            let result = otft::terminal_derivatives(
                &params, point[0], point[1], point[2], point[3], point[4], need_gm, need_gds,
                use_abs, hh, hx,
            );
            values.extend_from_slice(&[f64::from(result.0), result.1, result.2]);
        }
        values
    });
    let array = Array2::from_shape_vec((count, 3), values).map_err(|error| {
        PyRuntimeError::new_err(format!("invalid OTFT derivative shape: {error}"))
    })?;
    Ok(array.into_pyarray(py))
}

/// Solve OTFT internal nodes for a batch of external biases and initial guesses.
#[pyfunction]
#[pyo3(signature = (params, points, tol=1e-12, maxit=40, analytic=true))]
pub(crate) fn otft_newton_batch<'py>(
    py: Python<'py>,
    params: PyReadonlyArray1<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    tol: f64,
    maxit: usize,
    analytic: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let params = params
        .as_slice()
        .map_err(|_| PyValueError::new_err("params must be a contiguous float64 array"))?;
    let params = otft_params_slice(params)?;
    let point_view = points.as_array();
    let point_shape = point_view.dim();
    if point_shape.1 != 5 {
        return Err(PyValueError::new_err("points must have shape (N, 5)"));
    }
    if !point_view.is_standard_layout() {
        return Err(PyValueError::new_err(
            "points must be a C-contiguous float64 array",
        ));
    }
    let points = points
        .as_slice()
        .map_err(|_| PyValueError::new_err("points must be a C-contiguous float64 array"))?;
    let count = point_shape.0;
    let values = py.detach(move || {
        let mut values = Vec::with_capacity(count * 5);
        for point in points.as_chunks::<5>().0 {
            let [vs, vd, vg, x0s, x0d] = [point[0], point[1], point[2], point[3], point[4]];
            let result = if analytic {
                otft::newton_internal_fast(&params, vs, vd, vg, x0s, x0d, tol, maxit)
            } else {
                otft::newton_internal(&params, vs, vd, vg, x0s, x0d, tol, maxit)
            };
            values.extend_from_slice(&[
                f64::from(result.converged),
                result.vs1,
                result.vd1,
                result.iterations as f64,
                result.fd_fallbacks as f64,
            ]);
        }
        values
    });
    let array = Array2::from_shape_vec((count, 5), values)
        .map_err(|error| PyRuntimeError::new_err(format!("invalid OTFT Newton shape: {error}")))?;
    Ok(array.into_pyarray(py))
}

fn check(status: c_int, action: &str) -> PyResult<()> {
    if status == OK {
        Ok(())
    } else {
        Err(PyRuntimeError::new_err(format!(
            "BSIM4 {action} failed with status {status}"
        )))
    }
}

/// In-process Berkeley BSIM4.5 device handle. Terminal order is always
/// `(drain, gate, source, bulk)`.
#[pyclass(unsendable)]
pub(crate) struct Bsim4Device {
    handle: *mut CoBsim4,
}

#[pymethods]
impl Bsim4Device {
    #[new]
    #[pyo3(signature = (polarity, temperature=300.15))]
    fn new(polarity: c_int, temperature: f64) -> PyResult<Self> {
        let handle = unsafe { co_bsim4::create(polarity, temperature) };
        if handle.is_null() {
            return Err(PyRuntimeError::new_err("BSIM4 device allocation failed"));
        }
        Ok(Self { handle })
    }

    fn set_model_param(&self, name: &str, value: f64) -> PyResult<()> {
        let cname = CString::new(name)
            .map_err(|_| PyRuntimeError::new_err("parameter name has an interior NUL"))?;
        check(
            unsafe { co_bsim4::set_model(self.handle, cname.as_ptr(), value) },
            "model setup",
        )
    }

    fn set_instance_param(&self, name: &str, value: f64) -> PyResult<()> {
        let cname = CString::new(name)
            .map_err(|_| PyRuntimeError::new_err("parameter name has an interior NUL"))?;
        check(
            unsafe { co_bsim4::set_instance(self.handle, cname.as_ptr(), value) },
            "instance setup",
        )
    }

    fn setup(&self) -> PyResult<()> {
        check(unsafe { co_bsim4::setup(self.handle) }, "setup")
    }

    fn node_count(&self) -> i32 {
        unsafe { co_bsim4::node_count(self.handle) }
    }

    /// Evaluate at one bias; returns `(I[4], G[4][4], Q[4], C[4][4], op[8])`.
    #[pyo3(signature = (drain, gate, source, bulk=0.0))]
    #[allow(clippy::type_complexity)]
    fn eval(
        &self,
        drain: f64,
        gate: f64,
        source: f64,
        bulk: f64,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>)> {
        let terminals = [drain, gate, source, bulk];
        let mut currents = [0.0f64; 4];
        let mut conductance = [0.0f64; 16];
        let mut charges = [0.0f64; 4];
        let mut capacitance = [0.0f64; 16];
        let mut op = [0.0f64; 8];
        let status = unsafe {
            co_bsim4::eval(
                self.handle,
                terminals.as_ptr(),
                currents.as_mut_ptr(),
                conductance.as_mut_ptr(),
                charges.as_mut_ptr(),
                capacitance.as_mut_ptr(),
                op.as_mut_ptr(),
            )
        };
        check(status, "evaluation")?;
        Ok((
            currents.to_vec(),
            reshape4(&conductance),
            charges.to_vec(),
            reshape4(&capacitance),
            op.to_vec(),
        ))
    }

    /// Terminal-current cross-spectral density at `frequency_hz`; returns
    /// `(total_real[4][4], total_imag[4][4], flicker_real[4][4], flicker_imag[4][4])`.
    #[allow(clippy::type_complexity)]
    fn noise(
        &self,
        frequency_hz: f64,
    ) -> PyResult<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        let mut total_real = [0.0f64; 16];
        let mut total_imag = [0.0f64; 16];
        let mut flicker_real = [0.0f64; 16];
        let mut flicker_imag = [0.0f64; 16];
        let status = unsafe {
            co_bsim4::noise(
                self.handle,
                frequency_hz,
                total_real.as_mut_ptr(),
                total_imag.as_mut_ptr(),
                flicker_real.as_mut_ptr(),
                flicker_imag.as_mut_ptr(),
            )
        };
        check(status, "noise evaluation")?;
        Ok((
            reshape4(&total_real),
            reshape4(&total_imag),
            reshape4(&flicker_real),
            reshape4(&flicker_imag),
        ))
    }
}

impl Drop for Bsim4Device {
    fn drop(&mut self) {
        unsafe { co_bsim4::destroy(self.handle) };
    }
}

/// Reshape a row-major 16-element buffer into a 4x4 list-of-lists.
fn reshape4(flat: &[f64; 16]) -> Vec<Vec<f64>> {
    (0..4).map(|r| flat[r * 4..r * 4 + 4].to_vec()).collect()
}
