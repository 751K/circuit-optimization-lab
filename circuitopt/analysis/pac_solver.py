"""Generic PSS-assisted periodic AC solver.

The solver operates on an already-computed PSS orbit.  Circuit-specific wrappers
only need to provide the periodic operating point and the small-signal drive
definition; the finite-difference shooting PAC kernel is topology independent.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from scipy import sparse as _sp
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import linalg as _spla

from .ac_mna import branch_incidence
from .ac_solver import bw_from_gain, ac_solve
from ..circuit.device_factory import (
    apply_silicon_corner,
    resolve_binding,
)
from ..run_contract import SimulationInvalid
from ..circuit.topology import Topology
from .transient_solver import transient
from .. import diagnostics

if TYPE_CHECKING:
    from ..circuit.device_factory import CircuitBinding


def _periodic_average(t, values):
    t = np.asarray(t, float)
    values = np.asarray(values)
    period = float(t[-1] - t[0])
    if period <= 0.0:
        return np.mean(values, axis=0)
    return np.trapezoid(values, t, axis=0) / period


_PAC_TD_GROWTH_LIMIT = 1e120


def _max_abs_finite(x):
    if x.size == 0:
        return 0.0
    value = float(np.max(np.abs(x)))
    return value if np.isfinite(value) else np.inf


def _gear2_step_sequence(n_steps):
    return list(range(1, int(n_steps))) + [0]


def _build_gear2_chunk_maps(M, *, chunk_steps=16, growth_limit=_PAC_TD_GROWTH_LIMIT):
    """Condense gear2 one-step maps into short multiple-shooting chunks.

    Directly multiplying all companion matrices can overflow even when the
    quasi-periodic boundary solve is well behaved.  Short chunks keep each
    condensed map finite; the cyclic boundary condition is solved as a sparse
    block system per PAC frequency.
    """
    n_steps = int(M.shape[0])
    sysdim = int(M.shape[1])
    sequence = _gear2_step_sequence(n_steps)
    step = max(1, min(int(chunk_steps), max(1, n_steps)))
    while step >= 1:
        chunks = [sequence[i:i + step] for i in range(0, len(sequence), step)]
        A_chunks = []
        ok = True
        for chunk in chunks:
            A = np.eye(sysdim, dtype=complex)
            for k in chunk:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    A = M[k] @ A
                if (not np.all(np.isfinite(A))) or _max_abs_finite(A) > growth_limit:
                    ok = False
                    break
            if not ok:
                break
            A_chunks.append(A)
        if ok:
            return chunks, A_chunks, step
        if step == 1:
            break
        step = max(1, step // 2)
    raise FloatingPointError("gear2 PAC chunk map overflow")


def _gear2_chunk_forcing(M, s, chunks, *, growth_limit=_PAC_TD_GROWTH_LIMIT):
    sysdim = int(M.shape[1])
    b_chunks = []
    for chunk in chunks:
        b = np.zeros(sysdim, dtype=complex)
        for k in chunk:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                b = M[k] @ b + s[k]
            if (not np.all(np.isfinite(b))) or _max_abs_finite(b) > growth_limit:
                raise FloatingPointError("gear2 PAC chunk forcing overflow")
        b_chunks.append(b)
    return b_chunks


def _gear2_boundary_template(A_chunks):
    count = len(A_chunks)
    if count <= 1:
        return None
    sysdim = int(A_chunks[0].shape[0])
    eye = np.eye(sysdim, dtype=complex)
    data = []
    indices = []
    indptr = [0]
    corner_pos = -1
    for c, A in enumerate(A_chunks):
        if c + 1 < count:
            indices.extend([c, c + 1])
            data.extend([-np.asarray(A, complex), eye])
        else:
            indices.extend([0, c])
            corner_pos = len(data)
            data.extend([eye, -np.asarray(A, complex)])
        indptr.append(len(indices))
    return {
        "data": np.asarray(data, dtype=complex),
        "indices": np.asarray(indices, dtype=np.int32),
        "indptr": np.asarray(indptr, dtype=np.int32),
        "corner_pos": int(corner_pos),
        "eye": eye,
        "shape": (count * sysdim, count * sysdim),
    }


def _solve_gear2_chunk_boundary(M, s, gamma, chunks, A_chunks,
                                boundary_template=None):
    """Solve ``z(T)=gamma*z(0)`` without forming the full monodromy product."""
    count = len(chunks)
    sysdim = int(M.shape[1])
    b_chunks = _gear2_chunk_forcing(M, s, chunks)
    rhs = np.concatenate(b_chunks)
    if count == 1:
        mat = complex(gamma) * np.eye(sysdim, dtype=complex) - A_chunks[0]
        sol = np.linalg.solve(mat, rhs)
    elif boundary_template is not None:
        data = boundary_template["data"].copy()
        data[boundary_template["corner_pos"]] = complex(gamma) * boundary_template["eye"]
        mat = _sp.bsr_matrix(
            (data, boundary_template["indices"], boundary_template["indptr"]),
            shape=boundary_template["shape"],
        ).tocsc()
        sol = _spla.spsolve(mat, rhs)
    else:
        eye = np.eye(sysdim, dtype=complex)
        rows = []
        for c, A in enumerate(A_chunks):
            row = [None] * count
            row[c] = -A
            if c + 1 < count:
                row[c + 1] = eye
            else:
                row[0] = complex(gamma) * eye
            rows.append(row)
        mat = _sp.bmat(rows, format="csc", dtype=complex)
        sol = _spla.spsolve(mat, rhs)
    if not np.all(np.isfinite(sol)):
        dense_mat = mat.toarray() if hasattr(mat, "toarray") else mat
        sol = np.linalg.lstsq(dense_mat, rhs, rcond=None)[0]
    return np.asarray(sol[:sysdim], dtype=complex)


def _merge_sizes_and_nf(sizes, nf, pss_result):
    all_sizes = dict(pss_result.get("all_sizes", sizes))
    all_sizes.update(pss_result.get("switch_sizes", {}))

    if "all_nf" in pss_result and nf is None:
        all_nf = pss_result["all_nf"]
    else:
        if isinstance(nf, dict):
            all_nf = dict(nf)
        elif nf is None:
            all_nf = {}
        else:
            all_nf = {"__global__": nf}
        if "__global__" in all_nf:
            global_nf = all_nf.pop("__global__")
            all_nf = {name: global_nf for name in all_sizes}
        all_nf.update(pss_result.get("switch_nf", {}))
    if not all_nf:
        all_nf = None
    return all_sizes, all_nf


def _input_quadratures(input_drive, tgrid, omega):
    """Real quadrature waveforms q0/q90 such that q0 + j*q90 = a*exp(jwt)."""
    cos_w = np.cos(omega * tgrid)
    sin_w = np.sin(omega * tgrid)
    q0 = {}
    q90 = {}
    for key, amp in input_drive.items():
        amp = complex(amp)
        q0[key] = amp.real * cos_w - amp.imag * sin_w
        q90[key] = amp.real * sin_w + amp.imag * cos_w
    return q0, q90


def _freeze_complex_map(values):
    return tuple(
        (str(key), float(complex(val).real), float(complex(val).imag))
        for key, val in sorted(values.items())
    )


def _freeze_sizes(sizes):
    try:
        return tuple(
            (str(key), float(value[0]), float(value[1]))
            for key, value in sorted(sizes.items())
        )
    except Exception as exc:
        diagnostics.note("pac.freeze_sizes_fail", exc)
        return repr(sizes)


def _freeze_nf(nf):
    if isinstance(nf, dict):
        return tuple((str(k), int(v)) for k, v in sorted(nf.items()))
    return None if nf is None else int(nf)


def _freeze_kwargs(kwargs):
    if kwargs is None:
        return ()
    if not hasattr(kwargs, "items"):
        return (("__value__", repr(kwargs)),)
    return tuple((str(k), repr(v)) for k, v in sorted((kwargs or {}).items()))


def _is_constant_wave(values, tol=1e-12):
    arr = np.asarray(values, float)
    if arr.size == 0:
        return True
    scale = max(1.0, float(np.max(np.abs(arr))))
    return float(np.max(arr) - np.min(arr)) <= float(tol) * scale


def _drive_norm(input_drives, ac_drives):
    vals = list(ac_drives.values()) if ac_drives else list(input_drives.values())
    if not vals:
        return 1.0
    if len(vals) > 1 and max(vals) > min(vals):
        return float(max(vals) - min(vals))
    return float(max(abs(v) for v in vals) or 1.0)


def _pac_hb_blocks(Gf, Cf, K, N, n, fundamental, *, charge_caps=False):
    """Dense HB conversion blocks (same compiled kernel as pnoise)."""
    from ._rust_periodic import hb_blocks

    return hb_blocks(Gf, Cf, K, fundamental, charge_caps)


def _engine_orbit_linearization(all_sizes, all_nf, tbias, pss_result, N, *,
                                input_drive=None, noise=False):
    """The engine's own small-signal record of the PSS orbit on ``N`` uniform
    samples per period.

    One period is re-run from the PSS ``x0`` on the orbit's own grid merged
    with the uniform one (so every clock breakpoint the orbit resolved is kept)
    with ``linearize`` on, and the record is read at the uniform samples. The
    state is the circuit's nodes followed by every device's internal unknowns
    (a Verilog-A OTFT's ``d1 s1 gate1`` and its ``ddt`` variables); branch
    currents are left to the callers' bordered systems. Because a device's
    ``C(V)*ddt(V)`` reaches the matrices through its explicit ``ddt``
    unknowns, ``C`` is the derivative of the integrated charge and the
    conversion is the charge (``d/dt(C x)``) form for every device family.

    Returns ``(Gt, Ct, gdrive, cdrive, n_internal, noise)``: ``(N, s, s)``
    matrices, the ``(N, s)`` input couplings already weighted by
    ``input_drive`` ``{waveform key: amplitude}``, and with ``noise`` the
    per-device drain-source noise ``{"devices", "white",
    "flicker_amplitude"}`` (the white PSD and the square root of the 1 Hz
    flicker PSD, each cell-averaged; ``(devices, N)`` arrays), ``None``
    otherwise.
    """
    topo = pss_result["topology"]
    n = topo.n
    t_orbit = np.asarray(pss_result["t"], float)
    period = float(pss_result.get("period", t_orbit[-1] - t_orbit[0]))
    t0 = float(t_orbit[0])
    h = period / N
    # The record is the PSS orbit itself: the period is re-run from x0 on the
    # orbit's own grid (a different grid would move a C(V)*ddt(V) circuit's
    # orbit, whose edge charge depends on the steps taken).
    grid = t_orbit[t_orbit <= t0 + period]
    if grid[-1] < t0 + period:
        grid = np.append(grid, t0 + period)
    inputs = {
        key: np.interp(grid, t_orbit, np.asarray(val, float))
        for key, val in pss_result.get("inputs", {}).items()
    }
    keys = [key for key in (input_drive or {}) if key in inputs]
    request = {"noise_frequency": 1.0 if noise else None}
    if keys:
        request["inputs"] = keys
    tr = transient(
        all_sizes, tbias, grid, topo=topo, nf=all_nf,
        corner=pss_result.get("corner"),
        model_types=pss_result.get("model_types"),
        device_kwargs=pss_result.get("device_kwargs"),
        V0=np.asarray(pss_result["x0"], float), inputs=inputs,
        node_inputs=pss_result.get("node_inputs"),
        current_inputs=pss_result.get("current_inputs"),
        max_step=pss_result.get("transient_max_step"),
        integration_method=pss_result.get("integration_method", "gear2"),
        linearize=request,
    )
    if int(tr.get("nfail", 0)):
        raise SimulationInvalid(
            "not_converged", "periodic orbit re-run for the small-signal "
            "record did not converge", analysis="pac")
    lin = tr["linearization"]
    tau = np.asarray(lin["t"], float)
    # Sample m is the average of the record over its cell
    # [t_m - h/2, t_m + h/2]: a device's ddt unknowns spike on a clock edge,
    # which a point sample would alias. The record is piecewise linear between
    # its samples, so each cell integral is exact; cell 0 wraps through the
    # period end.
    edges = t0 + (np.arange(1, N + 1) - 0.5) * h
    j = np.clip(np.searchsorted(tau, edges, side="right") - 1, 0, len(tau) - 2)
    span = tau[j + 1] - tau[j]
    theta = (edges - tau[j]) / span

    def cell_average(values):
        # Integrate the change from the first sample, so an entry that is
        # constant over the period averages to exactly itself.
        base = np.asarray(values, float)[0]
        return base + _cell_integral(np.asarray(values, float) - base)

    def _cell_integral(values):
        shape = (-1,) + (1,) * (values.ndim - 1)
        cum = np.concatenate([
            np.zeros((1,) + values.shape[1:]),
            np.cumsum(0.5 * (values[1:] + values[:-1])
                      * np.diff(tau).reshape(shape), axis=0)])
        th = theta.reshape(shape)
        inside = values[j] + th * (values[j + 1] - values[j])
        at_edges = cum[j] + 0.5 * (edges - tau[j]).reshape(shape) * (values[j] + inside)
        start = np.concatenate([at_edges[-1:] - cum[-1], at_edges[:-1]])
        return (at_edges - start) / h

    def dense_average(packed, rows_out, cols_out):
        avg = cell_average(packed.values)
        out = np.zeros((N, packed.rows * packed.cols))
        out[:, packed.index] = avg
        return out.reshape(N, packed.rows, packed.cols)[:, :rows_out, :cols_out]

    size = lin["G"].rows
    n_internal = size - topo.n_aug
    s_count = n + n_internal
    Gt = dense_average(lin["G"], s_count, s_count)
    Ct = dense_average(lin["C"], s_count, s_count)
    gdrive = np.zeros((N, s_count), dtype=complex)
    cdrive = np.zeros((N, s_count), dtype=complex)
    if keys:
        amps = np.array([complex(input_drive[key]) for key in keys])
        gdrive = dense_average(lin["inputs"]["G"], s_count, len(keys)) @ amps
        cdrive = dense_average(lin["inputs"]["C"], s_count, len(keys)) @ amps
    device_noise = None
    if noise:
        # White noise folds through its power, flicker through its modulation
        # amplitude sqrt(PSD): each is averaged in the quantity it folds in.
        flicker = np.maximum(np.asarray(lin["noise"]["flicker"], float), 0.0)
        device_noise = {
            "devices": list(lin["devices"]),
            "white": cell_average(lin["noise"]["white"]).T,
            "flicker_amplitude": cell_average(np.sqrt(flicker)).T,
        }
    return Gt, Ct, gdrive, cdrive, int(n_internal), device_noise


def _try_lti_ac_fast_path(sizes, bias, freqs, pss_result, input_drive, nf,
                          corner=None,
                          compute_condition=False,
                          model_types=None, device_kwargs=None):
    """Use ordinary AC when the supplied PSS orbit is time invariant.

    This is an exact reduction for static operating points.  It is deliberately
    conservative: any time-varying orbit/input/current source or complex phased
    drive falls back to finite-difference PAC.
    """
    topo = pss_result["topology"]
    if pss_result.get("current_inputs"):
        return None
    if any(not _is_constant_wave(v) for v in pss_result.get("inputs", {}).values()):
        return None
    if any(not _is_constant_wave(pss_result["nodes"][node]) for node in topo.solved):
        return None
    drives = {str(k): complex(v) for k, v in input_drive.items()}
    if any(abs(v.imag) > 0.0 for v in drives.values()):
        return None

    tbias = dict(pss_result.get("bias", bias))
    node_inputs = dict(pss_result.get("node_inputs", {}) or {})
    input_drives = {}
    ac_drives = {}
    consumed = set()

    for node, key in node_inputs.items():
        if key not in drives:
            continue
        if node not in topo.rails:
            return None
        ref = topo.rails[node]
        dc_val = float(np.asarray(pss_result["inputs"][key], float)[0])
        if isinstance(ref, str):
            tbias[ref] = dc_val
        elif abs(float(ref) - dc_val) > 1e-9 * max(1.0, abs(dc_val)):
            return None
        ac_drives[str(node)] = float(drives[key].real)
        consumed.add(key)

    transient_inputs = dict(getattr(topo, "transient_inputs", {}) or {})
    dev_by_name = {name: (d, g, s) for name, d, g, s in topo.devices}
    for dev, key in transient_inputs.items():
        if key not in drives:
            continue
        if dev not in dev_by_name:
            return None
        gate = dev_by_name[dev][1]
        if gate in topo.idx or gate not in topo.rails:
            return None
        ref = topo.rails[gate]
        dc_val = float(np.asarray(pss_result["inputs"][key], float)[0])
        if isinstance(ref, str):
            tbias[ref] = dc_val
        elif abs(float(ref) - dc_val) > 1e-9 * max(1.0, abs(dc_val)):
            return None
        input_drives[str(dev)] = float(drives[key].real)
        consumed.add(key)

    if consumed != set(drives):
        return None
    if not input_drives and not ac_drives:
        return None

    fast_topo = Topology(
        solved=topo.solved,
        devices=topo.devices,
        rails=topo.rails,
        outputs=topo.outputs,
        input_drives=input_drives,
        ac_drives=ac_drives,
        load_caps=topo.load_caps,
        dc_guesses=[dict(zip(topo.solved, np.asarray(pss_result["x0"], float)))],
        aliases=topo.aliases,
        transient_inputs=topo.transient_inputs,
        resistors=topo.resistors,
        capacitors=topo.capacitors,
        isources=topo.isources,
        vccs=topo.vccs,
        vsources=topo.vsources,
        vcvs=topo.vcvs,
        cccs=topo.cccs,
        ccvs=topo.ccvs,
        dc_tol=topo.dc_tol,
        require_dc_in_box=topo.require_dc_in_box,
        model_types=getattr(topo, "model_types", None),
        device_kwargs=getattr(topo, "device_kwargs", None),
    )
    ac = ac_solve(
        sizes, tbias, freqs, topo=fast_topo, nf=nf, corner=corner,
        x0_guess=dict(zip(topo.solved, np.asarray(pss_result["x0"], float))),
        model_types=model_types, device_kwargs=device_kwargs,
    )
    if ac is None:
        return None
    norm = _drive_norm(input_drives, ac_drives)
    response = np.asarray(ac["response"], complex) * norm
    gains = np.abs(response)
    return {
        "freqs": np.asarray(freqs, float),
        "response": response,
        "gains": gains,
        "Hmag": gains,
        "Av_dc_dB": 20 * np.log10(max(float(gains[0]), 1e-300))
        if len(gains) else np.nan,
        "bw_Hz": bw_from_gain(freqs, gains) if len(gains) else np.nan,
        "pss": pss_result,
        "input_drive": input_drive,
        "pacmag": 1.0,
        "pac_residual": np.zeros(len(freqs)),
        "pac_condition": np.ones(len(freqs)),
        "pac_state_period_runs": 0,
        "pac_input_period_runs": 0,
        "pac_period_runs": 0,
        "pac_state_cache_hit": False,
        "pac_input_cache_hits": 0,
        "pac_cache_enabled": False,
        "pac_condition_computed": bool(compute_condition),
        "nfail": np.zeros(len(freqs), dtype=int),
        "method": "lti_ac_fast_path",
        "ac": ac,
    }


def _analytic_adjoint_pac(all_sizes, tbias, freqs, *, pss_result, input_drive,
                          all_nf, corner=None, n_period_samples=384,
                          max_sideband=10, cache=True, pacmag=1.0,
                          compute_condition=False,
                          model_types=None, device_kwargs=None):
    """Analytic-adjoint PAC from the PSS-orbit small-signal matrices.

    Samples the periodic small-signal G(t)/C(t) (and the input-coupling columns
    G_in(t)/C_in(t)) along the PSS trajectory, forms the harmonic-balance
    conversion matrix Y_HB(f) (blocks G_{kr-kc} + j*2pi*(f+kr*f0)*C_{kr-kc},
    matching the d/dt(C x) LPTV form), and reads the sideband-0 conversion gain
    from a single adjoint solve per frequency:

        out_sb0(f) = adj . b_input(f),   adj = Y_HB(f)^{-T} e,
        b_input[kr] = -(G_in_{kr} + j*2pi*(f+kr*f0)*C_in_{kr}) * drive

    Cost is O(1) (2K+1)n-block solves per frequency instead of the O(n_state)
    one-period transient runs of the finite-difference shooting kernel.
    """
    freqs = np.asarray(freqs, float)
    topo = pss_result["topology"]
    n = topo.n
    idx = topo.idx
    t_orbit = np.asarray(pss_result["t"], float)
    period = float(pss_result.get("period", t_orbit[-1] - t_orbit[0]))
    if period <= 0.0:
        return None
    fundamental = 1.0 / period
    K = int(max_sideband)
    # The HB matrix uses harmonics G_{kr-kc} for kr,kc in [-K,K], i.e. up to the
    # 2K-th harmonic. Sampling the orbit with fewer than 4K points aliases those
    # coefficients (a sharp-switched chopper has slowly-decaying harmonics), so
    # keep the period sampling above the Nyquist limit for the bands we read.
    N = max(int(n_period_samples), 4 * K + 2)
    nb = 2 * K + 1
    node_inputs = dict(pss_result.get("node_inputs", {}) or {})

    # driven input NODES (rails) carrying the small-signal drive
    drive_nodes = {}
    for node, key in node_inputs.items():
        if key in input_drive and node in topo.rails and node not in idx:
            drive_nodes[node] = drive_nodes.get(node, 0j) + complex(input_drive[key])
    dev_by_name = {name: (d, g, s) for name, d, g, s in topo.devices}
    for dev, key in (getattr(topo, "transient_inputs", {}) or {}).items():
        if key in input_drive and dev in dev_by_name:
            gate = dev_by_name[dev][1]
            if gate in topo.rails and gate not in idx:
                drive_nodes[gate] = drive_nodes.get(gate, 0j) + complex(input_drive[key])
    # Small-signal drive on a true-MNA voltage source: the input key matches a
    # vsource whose value is that waveform key.  Unlike a rail drive (which couples
    # through the periodic G_in/C_in node columns), this enters the bordered HB as a
    # baseband forcing on the source's branch-constraint row (V_p - V_q = drive).
    # It is what makes stiff tau>>T switched-cap PAC robust: the conversion matrix is
    # built from the continuous small-signal G(t)/C(t) along the orbit (integration-
    # method independent), instead of the x0-sensitive finite-difference shooting
    # whose (I-Phi)^-1 amplifies the tiny be-vs-gear2 orbit difference into a 24x gain.
    drive_branches = []  # (branch index within topo.vsources, complex amplitude)
    for k, vs in enumerate(topo.vsources):
        val = vs[3] if len(vs) > 3 else None
        if isinstance(val, str) and val in input_drive:
            drive_branches.append((k, complex(input_drive[val])))
    if not drive_nodes and not drive_branches:
        return None

    cache_store = pss_result.setdefault("_pac_analytic_cache", {}) if cache else {}
    charge_caps = True
    lin_key = (
        "pac_analytic_engine_v1", tuple(topo.solved), tuple(topo.devices),
        tuple(topo.resistors), tuple(topo.cap_list()), float(period), int(N),
        _freeze_sizes(all_sizes), _freeze_nf(all_nf), _freeze_kwargs(corner or {}),
        _freeze_complex_map(dict(input_drive)),
    )
    lin_cache_hit = bool(cache and lin_key in cache_store)
    t_linear0 = time.perf_counter()
    if lin_cache_hit:
        lin = cache_store[lin_key]
        Gf, Cf, Ginf, Cinf = lin["Gf"], lin["Cf"], lin["Ginf"], lin["Cinf"]
        n_state = int(lin.get("n_state", Gf.shape[1]))
        n_internal = int(lin.get("n_internal", max(0, n_state - n)))
    else:
        # A drive on a true-MNA source only reaches its branch row, which is
        # bordered below, so the node block's couplings are complete as is.
        Gt, Ct, gdrive, cdrive, n_internal, _ = _engine_orbit_linearization(
            all_sizes, all_nf, tbias, pss_result, N, input_drive=input_drive)
        n_state = Gt.shape[1]
        Gf = np.fft.fft(Gt, axis=0) / N
        Cf = np.fft.fft(Ct, axis=0) / N
        Ginf = np.fft.fft(gdrive, axis=0) / N
        Cinf = np.fft.fft(cdrive, axis=0) / N
        if cache:
            cache_store[lin_key] = {
                "Gf": Gf,
                "Cf": Cf,
                "Ginf": Ginf,
                "Cinf": Cinf,
                "n_state": int(n_state),
                "n_internal": int(n_internal),
            }
    linearization_time_s = time.perf_counter() - t_linear0

    t_hb0 = time.perf_counter()
    Y_base, C_block = _pac_hb_blocks(
        Gf, Cf, K, N, n_state, fundamental, charge_caps=charge_caps)
    hb_assembly_time_s = time.perf_counter() - t_hb0
    e = np.zeros(nb * n_state, dtype=complex)
    base0 = K * n_state
    for node, w in topo.output_weights().items():
        e[base0 + idx[node]] = w

    # Ideal voltage sources: border the harmonic-balance system with branch-current
    # unknowns (one per source per harmonic, appended after the nb*n node block). The
    # incidence is constant, so it couples node<->branch only within the same harmonic;
    # branch rows carry no capacitance (C border = 0) and the source is an AC short
    # (no stimulus -> b stays 0 there).
    nbr = topo.n_branches
    if nbr:
        all_branch_sources = list(topo.vsources) + list(topo.vcvs) + list(topo.ccvs)
        Binc = branch_incidence(all_branch_sources, idx, n)
        if n_state != n:
            Bpad = np.zeros((n_state, nbr))
            Bpad[:n, :] = Binc
            Binc = Bpad
        nt = nb * (n_state + nbr)
        Ya = np.zeros((nt, nt), dtype=complex)
        Ca = np.zeros((nt, nt), dtype=complex)
        Ya[:nb * n_state, :nb * n_state] = Y_base
        Ca[:nb * n_state, :nb * n_state] = C_block
        boff = nb * n_state
        for h in range(nb):
            r0, c0 = h * n_state, boff + h * nbr
            Ya[r0:r0 + n_state, c0:c0 + nbr] = Binc      # KCL: node <- branch current
            Ya[c0:c0 + nbr, r0:r0 + n_state] = Binc.T    # constraint: V_p - V_q = 0
        Y_base, C_block = Ya, Ca
        e = np.concatenate([e, np.zeros(nb * nbr, dtype=complex)])

    # Pre-stack the frequency-independent input-coupling harmonics so the per-
    # frequency RHS is one vectorized expression rather than a (2K+1) Python loop.
    # ``om_offset`` carries the per-block kr*f0 term used by charge/Q orbit caps;
    # for the non-conservative C(V)*ddt conversion the input sees only baseband.
    kr_arr = np.arange(-K, K + 1)
    Ginf_stacked = Ginf[kr_arr % N].reshape(nb * n_state)
    Cinf_stacked = Cinf[kr_arr % N].reshape(nb * n_state)
    om_offset = np.repeat(kr_arr * fundamental, n_state) if charge_caps else 0.0
    # ``b`` is rebuilt per frequency only in its node block; the branch rows are
    # frequency-independent (AC short -> 0, plus any driven true-MNA vsource
    # forcing), so set them once and reuse the buffer.
    b = np.zeros(e.shape[0], dtype=complex)
    for br_idx, amp in drive_branches:
        b[nb * n_state + K * nbr + br_idx] = amp
    # Reuse one conversion-matrix buffer instead of allocating Y_base + s*C_block
    # (a full (2K+1)n square complex matrix) every frequency.
    Ybuf = np.empty_like(Y_base)

    response = np.empty(len(freqs), dtype=complex)
    residuals = np.zeros(len(freqs))
    conditions = np.ones(len(freqs))
    for fi, f in enumerate(freqs):
        f = float(f)
        np.multiply(C_block, 2j * np.pi * f, out=Ybuf)   # Ybuf = (2j*pi*f) * C_block
        Ybuf += Y_base                                    # Ybuf = Y_base + (2j*pi*f) C
        if compute_condition:
            try:
                conditions[fi] = float(np.linalg.cond(Ybuf))
            except Exception as exc:
                diagnostics.note("pac.condition_number_fail", exc)
                conditions[fi] = np.inf
        try:
            adj = np.linalg.solve(Ybuf.T, e)
        except np.linalg.LinAlgError:
            adj = np.linalg.lstsq(Ybuf.T, e, rcond=None)[0]
        b[:nb * n_state] = -(Ginf_stacked + (2j * np.pi * (f + om_offset)) * Cinf_stacked)
        response[fi] = adj @ b

    gains = np.abs(response)
    return {
        "freqs": freqs,
        "response": response,
        "gains": gains,
        "Hmag": gains,
        "Av_dc_dB": 20 * np.log10(max(float(gains[0]), 1e-300)) if len(gains) else np.nan,
        "bw_Hz": bw_from_gain(freqs, gains) if len(gains) else np.nan,
        "pss": pss_result,
        "input_drive": input_drive,
        "pacmag": float(pacmag),
        "pac_residual": residuals,
        "pac_condition": conditions,
        "pac_state_period_runs": 0,
        "pac_input_period_runs": 0,
        "pac_period_runs": 0,
        "pac_state_cache_hit": bool(lin_cache_hit),
        "pac_input_cache_hits": 0,
        "pac_cache_enabled": bool(cache),
        "pac_condition_computed": bool(compute_condition),
        "pac_hb_size": int(nb * n_state),
        "pac_state_size": int(n_state),
        "pac_device_internal_states": int(n_internal),
        "pac_rust_linearization_used": True,
        "pac_rust_hb_used": True,
        "pac_linearization_time_s": float(linearization_time_s),
        "pac_hb_assembly_time_s": float(hb_assembly_time_s),
        "nfail": np.zeros(len(freqs), dtype=int),
        "method": "pss_analytic_adjoint",
    }


def _time_domain_pac(all_sizes, tbias, freqs, *, pss_result, input_drive,
                     all_nf, corner=None, n_period_samples=768,
                     integration="gear2", cache=True, pacmag=1.0,
                     model_types=None, device_kwargs=None):
    """Time-domain (shooting) PAC — the formulation Spectre uses, ~10-20x cheaper
    than the harmonic-balance kernel and truncation-free.

    The small-signal response to a baseband input ``exp(j*w*t)`` is, by Floquet,
    ``x(t) = exp(j*w*t)*p(t)`` with ``p`` T-periodic, i.e. the NON-enveloped state
    satisfies the quasi-periodic boundary ``x(T) = exp(j*w*T)*x(0)``.  Integrating
    the linearized orbit one period gives the *frequency-independent* monodromy
    ``Psi`` (built once); per frequency we only integrate the forced response and
    solve the ``(exp(j*w*T)*I - Psi) x0 = g`` boundary system (n×n for backward
    Euler, 2n×2n for gear2/BDF2) — no ``(2K+1)n`` HB matrix and no sideband
    truncation, so it converges to the all-harmonic limit the HB approaches only
    as ``K->inf``.  Sideband-0 output = ``w . <exp(-j*w*t) x(t)>``.

    Scope: the rail-driven chopper (well-conditioned ``I-Psi`` since |Floquet|<1).
    Returns ``None`` — so the caller falls back to the HB adjoint — for true-MNA
    vsource drives, bordered (``n_branches>0``) systems, or the stiff tau>>T
    case.
    """
    freqs = np.asarray(freqs, float)
    topo = pss_result["topology"]
    n = topo.n
    idx = topo.idx
    t_orbit = np.asarray(pss_result["t"], float)
    period = float(pss_result.get("period", t_orbit[-1] - t_orbit[0]))
    if period <= 0.0:
        return None
    N = int(n_period_samples)
    node_inputs = dict(pss_result.get("node_inputs", {}) or {})

    # Driven input NODES (rails) — identical detection to the HB adjoint path.
    drive_nodes = {}
    for node, key in node_inputs.items():
        if key in input_drive and node in topo.rails and node not in idx:
            drive_nodes[node] = drive_nodes.get(node, 0j) + complex(input_drive[key])
    dev_by_name = {name: (d, g, s) for name, d, g, s in topo.devices}
    for dev, key in (getattr(topo, "transient_inputs", {}) or {}).items():
        if key in input_drive and dev in dev_by_name:
            gate = dev_by_name[dev][1]
            if gate in topo.rails and gate not in idx:
                drive_nodes[gate] = drive_nodes.get(gate, 0j) + complex(input_drive[key])
    # Hand vsource/branch drives and bordered systems back to the HB adjoint (it
    # couples them through the branch-constraint row and is robust on stiff tau>>T).
    has_vsource_drive = any(
        len(vs) > 3 and isinstance(vs[3], str) and vs[3] in input_drive
        for vs in topo.vsources)
    if has_vsource_drive or getattr(topo, "n_branches", 0) or not drive_nodes:
        return None

    cache_store = pss_result.setdefault("_pac_td_cache", {}) if cache else {}
    lin_key = (
        "pac_td_engine_v1", tuple(topo.solved), tuple(topo.devices),
        tuple(topo.resistors), tuple(topo.cap_list()), float(period), int(N),
        _freeze_sizes(all_sizes), _freeze_nf(all_nf), _freeze_kwargs(corner or {}),
        _freeze_complex_map(dict(input_drive)))
    if cache and lin_key in cache_store:
        lin = cache_store[lin_key]
        Gt, Ct, Gin, Cin = lin["Gt"], lin["Ct"], lin["Gin"], lin["Cin"]
        n_internal = int(lin.get("n_internal", max(0, Gt.shape[1] - n)))
    else:
        Gt, Ct, Gin, Cin, n_internal, _ = _engine_orbit_linearization(
            all_sizes, all_nf, tbias, pss_result, N, input_drive=input_drive)
        if cache:
            cache_store[lin_key] = {
                "Gt": Gt, "Ct": Ct, "Gin": Gin, "Cin": Cin,
                "n_internal": int(n_internal),
            }

    n_state = Gt.shape[1]
    w = np.zeros(n_state, dtype=complex)
    for node, weight in topo.output_weights().items():
        if node in idx:
            w[idx[node]] = weight
    h = period / N
    tm = np.arange(N) * h
    # Only states that carry charge -- a nonzero column of C at some sample --
    # feed one step into the next: every propagator A^-1 C/h vanishes on the
    # other columns. The recurrences, the monodromy and the periodic boundary
    # therefore run on those r states (exactly), and each full state is
    # rebuilt from them with one n x r product. A compact model's resistive
    # internal nodes and algebraic unknowns make r much smaller than n.
    cols = np.nonzero(np.abs(Ct).max(axis=(0, 1)))[0]
    if len(cols) == 0:
        cols = np.arange(n_state)
    r_dim = len(cols)
    I_r = np.eye(r_dim, dtype=complex)

    # Frequency-INDEPENDENT one-period propagators + monodromy (built once).
    t_setup0 = time.perf_counter()
    Cin1 = np.roll(Cin, 1, axis=0)
    td_boundary_mode = "monodromy"
    td_chunk_steps = 0
    gear2_chunks = None
    gear2_A_chunks = None
    gear2_boundary_template = None
    if integration == "be":
        A = Ct / h + Gt
        Cprev = np.roll(Ct, 1, axis=0)
        luA = [lu_factor(A[m]) for m in range(N)]
        # P[m] = A_m^-1 C_{m-1}/h on the charge columns: x_m = P[m] x_{m-1}[cols] + r_m.
        P = np.array([lu_solve(luA[m], Cprev[m][:, cols] / h) for m in range(N)])
        Pr = P[:, cols, :]
        Psi = I_r.copy()
        for m in range(1, N + 1):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                Psi = Pr[m % N] @ Psi
            if (not np.all(np.isfinite(Psi))) or _max_abs_finite(Psi) > _PAC_TD_GROWTH_LIMIT:
                return None
        sysdim = r_dim
    else:
        # gear2/BDF2 on the uniform *cyclic* grid: the rho=1 row of the shared
        # BDF family (co-core/src/integrator.rs). Unlike an initial-value grid
        # there is no backward-Euler self-start -- the periodic recurrence
        # wraps, so every step is the uniform BDF2 row (3/2, -2, 1/2).
        a0, a1, a2 = 1.5, -2.0, 0.5
        A = a0 * Ct / h + Gt
        C1 = np.roll(Ct, 1, axis=0); C2 = np.roll(Ct, 2, axis=0)
        Cin2 = np.roll(Cin, 2, axis=0)
        luA = [lu_factor(A[m]) for m in range(N)]
        Zr = np.zeros((r_dim, r_dim), dtype=complex)
        # x_m = -B1[m] x_{m-1}[cols] - B2[m] x_{m-2}[cols] + s_m; the reduced
        # companion map M acts on (x_m[cols], x_{m-1}[cols]).
        B1s = np.empty((N, n_state, r_dim), dtype=complex)
        B2s = np.empty((N, n_state, r_dim), dtype=complex)
        M = np.empty((N, 2 * r_dim, 2 * r_dim), dtype=complex)
        for m in range(N):
            B1s[m] = lu_solve(luA[m], a1 * C1[m][:, cols] / h)
            B2s[m] = lu_solve(luA[m], a2 * C2[m][:, cols] / h)
            M[m] = np.block([[-B1s[m][cols], -B2s[m][cols]], [I_r, Zr]])
        Psi = np.eye(2 * r_dim, dtype=complex)
        for m in range(1, N + 1):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                Psi = M[m % N] @ Psi
            if (not np.all(np.isfinite(Psi))) or _max_abs_finite(Psi) > _PAC_TD_GROWTH_LIMIT:
                td_boundary_mode = "multiple_shooting"
                Psi = None
                break
        if td_boundary_mode == "multiple_shooting":
            gear2_chunks, gear2_A_chunks, td_chunk_steps = _build_gear2_chunk_maps(M)
            gear2_boundary_template = _gear2_boundary_template(gear2_A_chunks)
        sysdim = 2 * r_dim
    setup_time = time.perf_counter() - t_setup0
    Imat = np.eye(sysdim, dtype=complex)

    response = np.empty(len(freqs), dtype=complex)
    boundary_solve_time = 0.0
    replay_time = 0.0
    # The per-step forcing solve A_m x = f_m is independent across both orbit
    # samples and frequencies -- only the recurrences below are sequential. Done
    # one (sample, frequency) at a time it costs 4.4 us a call against 0.03 us of
    # arithmetic on a 7x7; assembling every frequency's forcing first and solving
    # each sample once with all of them as right-hand sides is 19x faster.
    # Same factorization and same LAPACK routine, but NOT bit-identical across
    # platforms: `?getrs` reaches `?trsm`, and a tuned BLAS dispatches nrhs=1 to
    # a different kernel from nrhs>1 (different blocking and vectorization, so a
    # different summation order). Accelerate agrees to the bit; OpenBLAS and MKL
    # differ in the last one, measured at 1.6e-17 relative on the chopper.
    wfs = 2.0 * np.pi * np.asarray(freqs, dtype=float)
    ph_all = np.exp(1j * np.outer(tm, wfs))                      # (sample, freq)
    if integration == "be":
        php_all = np.exp(1j * np.outer(tm - h, wfs))
        fm_all = -((Cin[:, None, :] * ph_all[:, :, None]
                    - Cin1[:, None, :] * php_all[:, :, None]) / h
                   + Gin[:, None, :] * ph_all[:, :, None])
    else:
        p1_all = np.exp(1j * np.outer(tm - h, wfs))
        p2_all = np.exp(1j * np.outer(tm - 2 * h, wfs))
        fm_all = -((a0 * Cin[:, None, :] * ph_all[:, :, None]
                    + a1 * Cin1[:, None, :] * p1_all[:, :, None]
                    + a2 * Cin2[:, None, :] * p2_all[:, :, None]) / h
                   + Gin[:, None, :] * ph_all[:, :, None])
    forced = np.empty_like(fm_all)                        # (sample, freq, state)
    for m in range(N):
        forced[m] = lu_solve(luA[m], fm_all[m].T).T
    for fi, f in enumerate(freqs):
        wf = 2.0 * np.pi * float(f)
        if integration == "be":
            r = forced[:, fi]
            rc = r[:, cols]
            gamma = np.exp(1j * wf * period)
            g = np.zeros(r_dim, dtype=complex)
            for m in range(1, N + 1):
                g = Pr[m % N] @ g + rc[m % N]
            y = np.linalg.solve(gamma * Imat - Psi, g)          # x_0[cols]
            x = np.empty((N, n_state), dtype=complex)
            for m in range(1, N):
                x[m] = P[m] @ y + r[m]
                y = x[m][cols]
            # Periodicity: x_N = gamma x_0, x_N = P[0] x_{N-1}[cols] + r_0.
            x[0] = (P[0] @ y + r[0]) / gamma
        else:
            full_forced = forced[:, fi]
            s = np.zeros((N, 2 * r_dim), dtype=complex)
            s[:, :r_dim] = full_forced[:, cols]
            gamma = np.exp(1j * wf * period)

            def full_state(m, zprev, _f=full_forced):
                # x_m from the reduced (x_{m-1}[cols], x_{m-2}[cols]).
                return (-B1s[m] @ zprev[:r_dim] - B2s[m] @ zprev[r_dim:]
                        + _f[m])
            direct_ok = td_boundary_mode == "monodromy"
            if direct_ok:
                g = np.zeros(2 * r_dim, dtype=complex)
                for m in range(1, N + 1):
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        g = M[m % N] @ g + s[m % N]
                    if (not np.all(np.isfinite(g))) or _max_abs_finite(g) > _PAC_TD_GROWTH_LIMIT:
                        direct_ok = False
                        break
            if direct_ok:
                z0 = np.linalg.solve(gamma * Imat - Psi, g)
                x = np.empty((N, n_state), dtype=complex)
                zprev = z0
                for m in range(1, N):
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        zi = M[m] @ zprev + s[m]
                    if (not np.all(np.isfinite(zi))) or _max_abs_finite(zi) > _PAC_TD_GROWTH_LIMIT:
                        direct_ok = False
                        break
                    x[m] = full_state(m, zprev)
                    zprev = zi
                if direct_ok:
                    x[0] = full_state(0, zprev) / gamma
            if not direct_ok:
                if gear2_chunks is None or gear2_A_chunks is None:
                    gear2_chunks, gear2_A_chunks, td_chunk_steps = _build_gear2_chunk_maps(M)
                    gear2_boundary_template = _gear2_boundary_template(gear2_A_chunks)
                    td_boundary_mode = "multiple_shooting"
                tb0 = time.perf_counter()
                z0 = _solve_gear2_chunk_boundary(
                    M, s, gamma, gear2_chunks, gear2_A_chunks,
                    boundary_template=gear2_boundary_template)
                boundary_solve_time += time.perf_counter() - tb0
                x = np.empty((N, n_state), dtype=complex)
                zprev = z0
                tr0 = time.perf_counter()
                for m in range(1, N):
                    x[m] = full_state(m, zprev)
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        zprev = M[m] @ zprev + s[m]
                    if not np.all(np.isfinite(zprev)):
                        raise FloatingPointError("gear2 PAC trajectory overflow")
                x[0] = full_state(0, zprev) / gamma
                replay_time += time.perf_counter() - tr0
        X0 = (np.exp(-1j * wf * tm)[:, None] * x).mean(axis=0)
        response[fi] = w @ X0

    gains = np.abs(response)
    return {
        "freqs": freqs, "response": response, "gains": gains, "Hmag": gains,
        "Av_dc_dB": 20 * np.log10(max(float(gains[0]), 1e-300)) if len(gains) else np.nan,
        "bw_Hz": bw_from_gain(freqs, gains) if len(gains) else np.nan,
        "pss": pss_result, "input_drive": input_drive, "pacmag": float(pacmag),
        "pac_residual": np.zeros(len(freqs)), "pac_condition": np.ones(len(freqs)),
        "pac_period_runs": 0, "pac_cache_enabled": bool(cache),
        "pac_td_setup_time_s": float(setup_time),
        "pac_td_boundary_solve_time_s": float(boundary_solve_time),
        "pac_td_replay_time_s": float(replay_time),
        "pac_td_integration": str(integration), "pac_td_samples": int(N),
        "pac_td_boundary_mode": td_boundary_mode,
        "pac_td_chunk_steps": int(td_chunk_steps),
        "pac_state_size": int(n_state),
        "pac_td_dynamic_states": int(r_dim),
        "pac_device_internal_states": int(n_internal),
        "nfail": np.zeros(len(freqs), dtype=int),
        "method": "pss_time_domain",
    }


def _discrete_pac(all_sizes, tbias, freqs, *, pss_result, input_drive, all_nf,
                  cache=True, pacmag=1.0):
    """PAC on the engine's own discretization of the orbit (see
    :mod:`circuitopt.analysis.periodic_discrete`): no resampling, no cell averaging,
    every drive (rail, vsource or current input) and every bordered system
    through the record's own input couplings. ``None`` hands the solve back to
    the resampled kernels (a drive that is not an orbit waveform, an engine
    without a record, or an overflowing orbit)."""
    from .periodic_discrete import build_operator, orbit_record

    topo = pss_result["topology"]
    t_setup0 = time.perf_counter()
    try:
        record = orbit_record(all_sizes, all_nf, tbias, pss_result,
                              input_keys=sorted(input_drive), noise=True,
                              cache=cache)
    except ValueError as exc:
        diagnostics.note("pac.discrete_record_unavailable", exc)
        return None
    if record is None:
        return None
    op = build_operator(
        record, topo, drive=input_drive, cache=cache,
        cache_store=pss_result.setdefault("_discrete_operator_cache", {}))
    if op is None:
        return None
    setup_time = time.perf_counter() - t_setup0
    with np.errstate(over="ignore", invalid="ignore"):
        response = op.pac(freqs)
    if not np.all(np.isfinite(response)):
        diagnostics.note("pac.discrete_non_finite",
                         detail="discrete PAC response non-finite")
        return None
    gains = np.abs(response)
    return {
        "freqs": freqs, "response": response, "gains": gains, "Hmag": gains,
        "Av_dc_dB": 20 * np.log10(max(float(gains[0]), 1e-300)) if len(gains) else np.nan,
        "bw_Hz": bw_from_gain(freqs, gains) if len(gains) else np.nan,
        "pss": pss_result, "input_drive": input_drive, "pacmag": float(pacmag),
        "pac_residual": np.zeros(len(freqs)), "pac_condition": np.ones(len(freqs)),
        "pac_period_runs": 0, "pac_cache_enabled": bool(cache),
        "pac_discrete_setup_time_s": float(setup_time),
        "pac_discrete_steps": int(op.M - 1),
        "pac_state_size": int(op.S),
        "pac_discrete_charge_rows": int(len(op.R)),
        "pac_device_internal_states": int(op.n_internal),
        "nfail": np.zeros(len(freqs), dtype=int),
        "method": "pss_discrete_orbit",
    }


def _resolve_compute_condition(compute_condition, profile=False, debug=False):
    if compute_condition is None:
        return bool(profile or debug)
    return bool(compute_condition)


def pac_solve(sizes: Mapping[str, tuple[float, float]], bias: Mapping[str, float],
              freqs: np.ndarray, *, pss_result: dict,
              input_drive: Mapping[str, complex],
              nf: int | Mapping[str, int] | None = None,
              corner: str | Mapping[str, Any] | None = None,
              fd_state_step: float = 1e-4, fd_input_step: float = 1e-4,
              transient_kwargs: Mapping[str, Any] | None = None,
              pacmag: float = 1.0,
              cache_linearization: bool = True,
              cache_forcing: bool = True, compute_condition: Any = None,
              lti_fast_path: bool = True,
              analytic: bool = True, n_period_samples: int = 384, max_sideband: int = 10,
              time_domain: bool = False, td_integration: str = "gear2",
              td_n_period_samples: int = 768, discrete: bool = True,
              profile: bool = False, debug: bool = False,
              binding: CircuitBinding | None = None) -> dict:
    """Solve sideband-0 PAC around a PSS orbit.

    Parameters
    ----------
    sizes, bias
        Device sizes and bias dictionary for the topology in ``pss_result``.
    freqs
        Baseband PAC frequencies in Hz.
    pss_result
        Result returned by :func:`circuitopt.analysis.pss_solver.pss_solve` or a wrapper that
        preserves its fields. It must contain ``topology``, ``t``, ``nodes``,
        ``x0``, ``x_end``, and ``output``.
    input_drive
        Mapping ``input_key -> complex amplitude`` for a 1-unit small-signal
        ``exp(j*w*t)`` drive.  For a differential input, use e.g.
        ``{"vip": 0.5, "vin": -0.5}``.
    binding
        Optional :class:`CircuitBinding`. Only its ``nf`` and ``corner`` fill in
        for the matching signature kwargs — ``topo``/``model_types``/
        ``device_kwargs`` travel with ``pss_result`` and are NOT overridden.
        Explicit non-None ``nf``/``corner`` still win, and both still fall back to
        ``pss_result`` after this. binding=None reproduces the legacy path exactly.
    discrete
        ``True`` (default) solves on the engine's own discretization of the
        orbit -- its steps and integration rows, no resampling (see
        :mod:`circuitopt.analysis.periodic_discrete`). ``False`` selects the resampled
        kernels below: ``time_domain`` (uniform-grid Floquet shooting on
        ``td_n_period_samples`` cell averages), the HB analytic adjoint
        (``analytic``), or finite-difference shooting. The discrete path also
        falls back to them when it does not apply.
    """
    _, nf, corner, _, _, _ = resolve_binding(binding, nf=nf, corner=corner)
    freqs = np.asarray(freqs, float)
    if np.any(freqs < 0.0):
        raise ValueError("PAC frequencies must be non-negative")
    if not input_drive:
        raise ValueError("input_drive must contain at least one driven input key")
    input_drive = dict(input_drive)
    transient_kwargs = dict(transient_kwargs or {})
    if corner is None:
        corner = pss_result.get("corner")
    # per-device model binding (silicon) travels with the PSS result
    model_types = pss_result.get("model_types")
    device_kwargs = pss_result.get("device_kwargs")
    device_kwargs, corner = apply_silicon_corner(
        model_types, device_kwargs, corner)
    compute_condition = _resolve_compute_condition(
        compute_condition, profile=profile, debug=debug)

    topo = pss_result["topology"]
    tgrid = np.asarray(pss_result["t"], float)
    period = float(pss_result.get("period", tgrid[-1] - tgrid[0]))
    if period <= 0.0:
        raise ValueError("PSS result must span one positive period")
    tbias = dict(pss_result.get("bias", bias))
    base_inputs = {
        key: np.asarray(val, float).copy()
        for key, val in pss_result.get("inputs", {}).items()
    }
    for key in input_drive:
        if key not in base_inputs:
            base_inputs[key] = np.zeros_like(tgrid)
    node_inputs = pss_result.get("node_inputs")
    current_inputs = pss_result.get(
        "current_inputs", pss_result.get("charge_injection_sources", ())
    )
    all_sizes, all_nf = _merge_sizes_and_nf(sizes, nf, pss_result)

    solved = list(topo.solved)
    ybase = np.asarray(pss_result["output"], float)
    x0 = np.asarray(pss_result["x0"], float)
    xend_base = np.asarray(pss_result["x_end"], float)
    fd_state_step = float(fd_state_step)
    fd_input_step = float(fd_input_step)
    if fd_state_step <= 0.0 or fd_input_step <= 0.0:
        raise ValueError("finite-difference steps must be positive")
    if lti_fast_path:
        fast = _try_lti_ac_fast_path(all_sizes, tbias, freqs, pss_result,
                                     input_drive, all_nf, corner=corner,
                                     compute_condition=compute_condition,
                                     model_types=model_types,
                                     device_kwargs=device_kwargs)
        if fast is not None:
            fast["pacmag"] = float(pacmag)
            return fast

    if discrete and analytic:
        dres = _discrete_pac(
            all_sizes, tbias, freqs, pss_result=pss_result,
            input_drive=input_drive, all_nf=all_nf,
            cache=cache_linearization, pacmag=pacmag)
        if dres is not None:
            return dres

    if time_domain and analytic:
        td = _time_domain_pac(
            all_sizes, tbias, freqs, pss_result=pss_result,
            input_drive=input_drive, all_nf=all_nf, corner=corner,
            n_period_samples=td_n_period_samples, integration=td_integration,
            cache=cache_linearization, pacmag=pacmag,
            model_types=model_types, device_kwargs=device_kwargs)
        if td is not None:
            return td

    if analytic:
        ana = _analytic_adjoint_pac(
            all_sizes, tbias, freqs, pss_result=pss_result,
            input_drive=input_drive, all_nf=all_nf, corner=corner,
            n_period_samples=n_period_samples, max_sideband=max_sideband,
            cache=cache_linearization, pacmag=pacmag,
            compute_condition=compute_condition,
            model_types=model_types, device_kwargs=device_kwargs)
        if ana is not None:
            return ana

    common_tr = dict(
        topo=topo,
        inputs=base_inputs,
        node_inputs=node_inputs,
        current_inputs=current_inputs,
        nf=all_nf,
        corner=corner,
        model_types=model_types,
        device_kwargs=device_kwargs,
        V0=x0,
        max_step=pss_result.get("transient_max_step"),
        newton_maxit=60,
        newton_step_limit=2.0,
    )
    common_tr.update(transient_kwargs)
    cache_key_base = (
        "pac_fd_v1",
        tuple(solved),
        len(tgrid),
        float(period),
        _freeze_sizes(all_sizes),
        _freeze_nf(all_nf),
        _freeze_kwargs(transient_kwargs),
        repr(node_inputs),
        repr(current_inputs),
        repr(common_tr.get("max_step")),
        repr(common_tr.get("newton_maxit")),
        repr(common_tr.get("newton_step_limit")),
        repr(common_tr.get("newton_vtol")),
    )
    pac_cache = pss_result.setdefault("_pac_cache", {}) if (
        cache_linearization or cache_forcing
    ) else {}

    def run_with(v0, perturb=None):
        inputs = dict(base_inputs)
        if perturb:
            for key, wave in perturb.items():
                inputs[key] = inputs.get(key, np.zeros_like(tgrid)) + fd_input_step * wave
        tr_kwargs = dict(common_tr)
        tr_kwargs["inputs"] = inputs
        tr_kwargs["V0"] = np.asarray(v0, float)
        return transient(all_sizes, tbias, tgrid, profile=False, **tr_kwargs)

    n = topo.n
    state_key = cache_key_base + ("state", float(fd_state_step))
    state_cached = bool(cache_linearization and state_key in pac_cache)
    state_period_runs = 0
    if state_cached:
        state = pac_cache[state_key]
        phi = np.asarray(state["phi"], float)
        y_cols = np.asarray(state["y_cols"], float)
    else:
        phi = np.empty((n, n), dtype=float)
        y_cols = np.empty((len(tgrid), n), dtype=float)
        for col in range(n):
            step = fd_state_step * max(1.0, abs(float(x0[col])))
            xp = x0.copy()
            xp[col] += step
            trp = run_with(xp)
            state_period_runs += 1
            phi[:, col] = (
                np.asarray([trp["nodes"][node][-1] for node in solved]) - xend_base
            ) / step
            y_cols[:, col] = (np.asarray(trp["output"], float) - ybase) / step
        if cache_linearization:
            pac_cache[state_key] = {"phi": phi.copy(), "y_cols": y_cols.copy()}

    out_response = np.empty(len(freqs), dtype=complex)
    residuals = np.empty(len(freqs), dtype=float)
    conditions = np.empty(len(freqs), dtype=float)
    nfail = np.empty(len(freqs), dtype=int)
    input_period_runs = 0
    input_cache_hits = 0
    input_drive_key = _freeze_complex_map(input_drive)
    for pos, freq in enumerate(freqs):
        omega = 2.0 * np.pi * float(freq)
        forcing_key = cache_key_base + (
            "forcing", float(fd_input_step), input_drive_key, float(freq),
        )
        forcing_cached = bool(cache_forcing and forcing_key in pac_cache)
        if forcing_cached:
            forcing = pac_cache[forcing_key]
            b_end = np.asarray(forcing["b_end"], complex)
            b_y = np.asarray(forcing["b_y"], complex)
            nfail[pos] = int(forcing["nfail"])
            input_cache_hits += 1
        else:
            q0, q90 = _input_quadratures(input_drive, tgrid, omega)
            tr0 = run_with(x0, q0)
            tr90 = run_with(x0, q90)
            input_period_runs += 2
            b_end = (
                np.asarray([tr0["nodes"][node][-1] for node in solved]) - xend_base
                + 1j * (
                    np.asarray([tr90["nodes"][node][-1] for node in solved]) - xend_base
                )
            ) / fd_input_step
            b_y = (
                np.asarray(tr0["output"], float) - ybase
                + 1j * (np.asarray(tr90["output"], float) - ybase)
            ) / fd_input_step
            nfail[pos] = int(tr0.get("nfail", 0)) + int(tr90.get("nfail", 0))
            if cache_forcing:
                pac_cache[forcing_key] = {
                    "b_end": b_end.copy(),
                    "b_y": b_y.copy(),
                    "nfail": int(nfail[pos]),
                }
        gamma = np.exp(1j * omega * period)
        mat = phi.astype(complex) - gamma * np.eye(n, dtype=complex)
        if compute_condition:
            try:
                cond = float(np.linalg.cond(mat))
            except Exception as exc:
                diagnostics.note("pac.boundary_condition_number_fail", exc)
                cond = np.inf
        else:
            cond = np.nan
        conditions[pos] = cond
        try:
            if compute_condition and ((not np.isfinite(cond)) or cond > 1e12):
                raise np.linalg.LinAlgError("ill-conditioned PAC boundary matrix")
            dx0 = np.linalg.solve(mat, -b_end)
        except np.linalg.LinAlgError:
            dx0 = np.linalg.lstsq(mat, -b_end, rcond=None)[0]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            y_env = b_y + y_cols @ dx0
        if not np.all(np.isfinite(y_env)):
            from ..run_contract import SimulationInvalid

            raise SimulationInvalid(
                "non_finite_result",
                f"PAC response became non-finite at {float(freqs[pos])} Hz",
                analysis="pac",
            )
        out_response[pos] = _periodic_average(
            tgrid, y_env * np.exp(-1j * omega * tgrid)
        )
        residuals[pos] = float(np.linalg.norm(mat @ dx0 + b_end, ord=np.inf))

    gains = np.abs(out_response)
    return {
        "freqs": freqs,
        "response": out_response,
        "gains": gains,
        "Hmag": gains,
        "Av_dc_dB": 20 * np.log10(max(float(gains[0]), 1e-300))
        if len(gains) else np.nan,
        "bw_Hz": bw_from_gain(freqs, gains) if len(gains) else np.nan,
        "pss": pss_result,
        "input_drive": input_drive,
        "pacmag": float(pacmag),
        "pac_residual": residuals,
        "pac_condition": conditions,
        "pac_state_period_runs": int(state_period_runs),
        "pac_input_period_runs": int(input_period_runs),
        "pac_period_runs": int(state_period_runs + input_period_runs),
        "pac_state_cache_hit": bool(state_cached),
        "pac_input_cache_hits": int(input_cache_hits),
        "pac_cache_enabled": bool(cache_linearization or cache_forcing),
        "pac_condition_computed": bool(compute_condition),
        "nfail": nfail,
        "method": "pss_finite_difference_shooting",
    }
