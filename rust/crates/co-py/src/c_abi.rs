//! The `co_bsim4_*` C ABI.
//!
//! C ABI — identical to host.c. Every body is wrapped in `catch_unwind` so a
//! panic becomes an ordinary status code / null pointer instead of unwinding
//! into C (which is undefined behaviour).

use std::os::raw::{c_char, c_double, c_int, c_uint, c_void};
use std::panic::catch_unwind;

use co_bsim4::CoBsim4;

pub(crate) const OK: c_int = 0;
/// Vague internal error (ngspice `E_PANIC`); also what we return if a Rust panic
/// is caught at the FFI boundary.
const E_PANIC: c_int = 1;

#[unsafe(no_mangle)]
pub extern "C" fn co_bsim4_abi_version() -> c_uint {
    co_bsim4::abi_version() as c_uint
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_create(polarity: c_int, temperature_k: c_double) -> *mut c_void {
    catch_unwind(|| co_bsim4::create(polarity, temperature_k) as *mut c_void)
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_destroy(device: *mut c_void) {
    let _ = catch_unwind(|| co_bsim4::destroy(device as *mut CoBsim4));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_set_model(
    device: *mut c_void,
    name: *const c_char,
    value: c_double,
) -> c_int {
    catch_unwind(|| co_bsim4::set_model(device as *mut CoBsim4, name, value)).unwrap_or(E_PANIC)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_set_instance(
    device: *mut c_void,
    name: *const c_char,
    value: c_double,
) -> c_int {
    catch_unwind(|| co_bsim4::set_instance(device as *mut CoBsim4, name, value)).unwrap_or(E_PANIC)
}

/// Apply a whole model or instance card in one FFI crossing
/// (`instance != 0` selects the instance table).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_set_card(
    device: *mut c_void,
    names: *const *const c_char,
    values: *const c_double,
    count: usize,
    instance: c_int,
    failed_index: *mut usize,
) -> c_int {
    catch_unwind(|| {
        co_bsim4::set_card(
            device as *mut CoBsim4,
            names,
            values,
            count,
            instance != 0,
            failed_index,
        )
    })
    .unwrap_or(E_PANIC)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_setup(device: *mut c_void) -> c_int {
    catch_unwind(|| co_bsim4::setup(device as *mut CoBsim4)).unwrap_or(E_PANIC)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_node_count(device: *const c_void) -> c_int {
    catch_unwind(|| co_bsim4::node_count(device as *const CoBsim4)).unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_dc(
    device: *mut c_void,
    terminals: *const c_double,
    currents: *mut c_double,
    conductance: *mut c_double,
    charges: *mut c_double,
    capacitance: *mut c_double,
    op: *mut c_double,
) -> c_int {
    catch_unwind(|| {
        co_bsim4::dc(
            device as *mut CoBsim4,
            terminals,
            currents,
            conductance,
            charges,
            capacitance,
            op,
        )
    })
    .unwrap_or(E_PANIC)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_eval(
    device: *mut c_void,
    terminals: *const c_double,
    currents: *mut c_double,
    conductance: *mut c_double,
    charges: *mut c_double,
    capacitance: *mut c_double,
    op: *mut c_double,
) -> c_int {
    catch_unwind(|| {
        co_bsim4::eval(
            device as *mut CoBsim4,
            terminals,
            currents,
            conductance,
            charges,
            capacitance,
            op,
        )
    })
    .unwrap_or(E_PANIC)
}

/// All-`void*` evaluation ABI (host.c `co_bsim4_eval_vp`) — the entry the Numba
/// bridge takes the address of and calls as a machine-word function pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_eval_vp(
    device: *mut c_void,
    terminals: *mut c_void,
    currents: *mut c_void,
    conductance: *mut c_void,
    charges: *mut c_void,
    capacitance: *mut c_void,
) -> c_int {
    catch_unwind(|| {
        co_bsim4::eval_vp(
            device as *mut CoBsim4,
            terminals as *const c_double,
            currents as *mut c_double,
            conductance as *mut c_double,
            charges as *mut c_double,
            capacitance as *mut c_double,
        )
    })
    .unwrap_or(E_PANIC)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_eval_batch(
    devices: *const *mut c_void,
    count: usize,
    terminals: *const c_double,
    currents: *mut c_double,
    conductance: *mut c_double,
    charges: *mut c_double,
    capacitance: *mut c_double,
    statuses: *mut c_int,
) -> c_int {
    catch_unwind(|| {
        co_bsim4::eval_batch(
            devices as *const *mut CoBsim4,
            count,
            terminals,
            currents,
            conductance,
            charges,
            capacitance,
            statuses,
        )
    })
    .unwrap_or(E_PANIC)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_noise(
    device: *mut c_void,
    frequency_hz: c_double,
    total_real: *mut c_double,
    total_imag: *mut c_double,
    flicker_real: *mut c_double,
    flicker_imag: *mut c_double,
) -> c_int {
    catch_unwind(|| {
        co_bsim4::noise(
            device as *mut CoBsim4,
            frequency_hz,
            total_real,
            total_imag,
            flicker_real,
            flicker_imag,
        )
    })
    .unwrap_or(E_PANIC)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn co_bsim4_noise_batch(
    devices: *const *mut c_void,
    count: usize,
    frequencies: *const c_double,
    frequency_count: usize,
    total_real: *mut c_double,
    total_imag: *mut c_double,
    flicker_real: *mut c_double,
    flicker_imag: *mut c_double,
    statuses: *mut c_int,
) -> c_int {
    catch_unwind(|| {
        co_bsim4::noise_batch(
            devices as *const *mut CoBsim4,
            count,
            frequencies,
            frequency_count,
            total_real,
            total_imag,
            flicker_real,
            flicker_imag,
            statuses,
        )
    })
    .unwrap_or(E_PANIC)
}
