"""Narrow NumPy boundary for periodic kernels owned by the Rust core."""
from __future__ import annotations

import numpy as np


def _core():
    import circuitopt_core

    return circuitopt_core


def hb_blocks(Gf, Cf, K, fundamental, charge_caps):
    return _core().periodic_hb_blocks(
        np.ascontiguousarray(Gf, dtype=np.complex128),
        np.ascontiguousarray(Cf, dtype=np.complex128),
        int(K),
        float(fundamental),
        bool(charge_caps),
    )


def fold_psd(adjs, freqs, K, fundamental, p_indices, q_indices,
             thermal_grids, flicker_grids):
    return _core().periodic_fold_psd(
        np.ascontiguousarray(adjs, dtype=np.complex128),
        np.ascontiguousarray(freqs, dtype=np.float64),
        int(K),
        float(fundamental),
        np.ascontiguousarray(p_indices, dtype=np.int64),
        np.ascontiguousarray(q_indices, dtype=np.int64),
        np.ascontiguousarray(thermal_grids, dtype=np.complex128),
        np.ascontiguousarray(flicker_grids, dtype=np.complex128),
    )


def _record_args(tau, period, coefficients, G, C, nodes, internal):
    from .ltv_noise import _stack

    return (
        np.ascontiguousarray(tau, dtype=np.float64),
        float(period),
        np.ascontiguousarray(coefficients, dtype=np.float64),
        _stack(G, "G"),
        _stack(C, "C"),
        int(nodes),
        int(internal),
    )


def discrete_orbit_operator(tau, period, coefficients, G, C, nodes, internal,
                            weights, drive=None):
    """``circuitopt_core.DiscreteOrbitOperator`` of one orbit record.

    ``drive`` is ``None`` or ``(Gin, Cin, amplitudes)``: the record's input
    couplings and one complex amplitude per input."""
    from .ltv_noise import _stack

    core_drive = None
    if drive is not None:
        Gin, Cin, amps = drive
        core_drive = (_stack(Gin, "Gin"), _stack(Cin, "Cin"),
                      np.ascontiguousarray(amps, dtype=np.complex128))
    return _core().DiscreteOrbitOperator(
        *_record_args(tau, period, coefficients, G, C, nodes, internal),
        np.ascontiguousarray(weights, dtype=np.float64), core_drive)


def shooting_monodromy(tau, period, coefficients, G, C, nodes, internal):
    """Exact one-period node monodromy of an orbit record."""
    return _core().periodic_shooting_monodromy(
        *_record_args(tau, period, coefficients, G, C, nodes, internal))
