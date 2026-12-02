"""Circuit optimization solver package.

Quick start::

    from circuitopt import run_analysis_suite, load_circuit_json
    spec = load_circuit_json("examples/periodic_rc.json")
    results = run_analysis_suite(spec)

Or from the command line::

    python -m circuitopt examples/periodic_rc.json

Compute engine: as of v2.0.0 the numerical work runs on a single engine —
``"rust"``, the compiled ``circuitopt_core`` core. The ``--engine`` flag and
``CIRCUIT_ENGINE`` env var are retained but accept only ``rust``; the former
``python``/``numba`` engines (and ``--no-numba`` / ``CIRCUIT_USE_NUMBA``) were
removed and now error. ``current_engine()`` reports the active engine. See
``circuitopt/_engine.py``.
"""

# ── Engine selection pre-scan (MUST run before any solver import below) ────────
# apply_engine_env() resolves the engine from argv/env at the earliest possible
# point — before the solver imports below run. Under `python -m circuitopt …`
# this package __init__ (and its transitive solver imports) executes *before*
# __main__.py's code, so resolving here is what lets `--engine` / CIRCUIT_ENGINE
# be validated at all (and the retired numba switches rejected loudly); the
# resolved name is written back to CIRCUIT_ENGINE for child processes. See
# _engine.py.
from ._engine import apply_engine_env, current_engine

apply_engine_env()

# Single-source version: the number lives only in pyproject.toml. When installed
# (pip / wheel) importlib.metadata reads it back; a bare repo checkout with no
# `pip install` falls back to a local sentinel.
try:
    from importlib.metadata import version as _pkg_version
    __version__ = _pkg_version("circuit-optimization")
except Exception:  # not installed (repo checkout w/o pip install)
    __version__ = "0.0.0+local"

from .analysis.ac_solver import ac_solve
from .analysis.analysis_dispatch import run_analysis_suite, run_json_analyses
from .circuit.circuit_loader import CircuitSpec, load_circuit_json
from .circuit.device_factory import CircuitBinding
from .circuit.device_batch import DeviceBatch, evaluate_batch
from .circuit.device_model import (TransistorModel, OtftParams, PDK, create_device,
                                   create_transistor, register_model, register_pdk,
                                   get_default_model_type, get_default_pdk, get_pdk,
                                   list_pdks, registered_models, transistor_type)
from .analysis.noise_solver import band_rms, noise_analysis
from .analysis.pac_solver import pac_solve
from .circuit import pmos_tft_model  # noqa: F401 — triggers register_pdk("at4000tg", …)
from .pdk.sky130 import device as _sky130_native_device  # noqa: F401
from .pdk.freepdk45 import device as _freepdk45_native_device  # noqa: F401
from .pdk.tsmc28 import device as _tsmc28_native_device  # noqa: F401
from .pdk.tsmc65 import device as _tsmc65_native_device  # noqa: F401
from .pdk.gpdk045 import device as _gpdk045_native_device  # noqa: F401
from .analysis.pnoise_solver import pnoise_solve
from .analysis.pss_solver import pss_solve
from .circuit.topology import Topology
from .analysis.transient_solver import transient
from .adc.metrics import (average_supply_power, average_waveform_source_power,
                          bisect_code_transitions, carry_transition_codes,
                          code_density_metrics, decode_bit_waveforms, dynamic_metrics,
                          sampled_transfer_metrics, static_ramp_metrics,
                          transition_dnl_inl)
from .adc.sar import (run_sar_conversion, run_sar_signal, run_sar_sweep,
                      run_sar_transitions, sar_input_waveforms, sar_time_grid)
from .adc.sar_mc import sar_mismatch_mc
from .adc.sar_explore import (apply_sar_variables, evaluate_sar,
                              load_sar_explore_json, sar_explore_from_dict)
from .campaign.signoff_campaign import load_campaign_json, run_signoff_campaign

# ``explore`` / ``sar_explore`` (the driver functions) are *not* re-exported here
# because ``circuitopt.explore`` / ``circuitopt.sar_explore`` (the deprecated
# pre-subpackage module names, see ``_MOVED_MODULES`` below) refer to the *modules*.
# Use ``from circuitopt.campaign.explore import explore`` /
# ``from circuitopt.adc.sar_explore import sar_explore`` to reach the driver functions.
# All other top-level names exported below have no module-name collision.

__all__ = [
    # package metadata
    "__version__",
    # compute-engine switch (rust only, as of v2.0.0)
    "current_engine",
    # device model abstraction
    "TransistorModel",
    "OtftParams",
    "PDK",
    "create_device",
    "DeviceBatch",
    "evaluate_batch",
    "create_transistor",
    "register_model",
    "register_pdk",
    "get_default_model_type",
    "get_default_pdk",
    "get_pdk",
    "list_pdks",
    "registered_models",
    "transistor_type",
    # circuit loading
    "load_circuit_json",
    "CircuitSpec",
    "CircuitBinding",
    "Topology",
    # analysis dispatch
    "run_analysis_suite",
    "run_json_analyses",
    "load_campaign_json",
    "run_signoff_campaign",
    # individual solvers
    "ac_solve",
    "noise_analysis",
    "band_rms",
    "transient",
    "pss_solve",
    "pac_solve",
    "pnoise_solve",
    # SAR ADC workflow
    "run_sar_conversion",
    "run_sar_sweep",
    "run_sar_signal",
    "run_sar_transitions",
    "sar_input_waveforms",
    "sar_time_grid",
    "sar_mismatch_mc",
    "evaluate_sar",
    "apply_sar_variables",
    "load_sar_explore_json",
    "sar_explore_from_dict",
]

# v1.x compatibility alias (plan §7): OtftParams was named NumbaParams
# before the v2.0.0 numba teardown; deep-path importers keep working.
NumbaParams = OtftParams
__all__.append("NumbaParams")

# Pre-subpackage module names (moved into analysis/ circuit/ campaign/ adc/ after
# 2.7.0). ``import circuitopt.<old>`` goes through the one-version shim file at the
# old path; this hook covers plain attribute access (``circuitopt.<old>``,
# ``from circuitopt import <old>``) with the same DeprecationWarning, and keeps
# the old names in ``dir(circuitopt)``.
_MOVED_MODULES = {
    name: f"{pkg}.{name}"
    for pkg, names in {
        "analysis": ("ac_mna", "ac_solver", "adaptive_config", "analysis_dispatch",
                     "analysis_options", "chopper", "dc_measurements", "dc_solver",
                     "frequency_metrics", "ltv_noise", "noise_solver", "pac_solver",
                     "parasitic_sensitivity", "periodic_discrete", "pnoise_solver",
                     "pole_zero", "pss_solver", "startup", "transient_noise",
                     "transient_profile", "transient_solver", "_rust_lti",
                     "_rust_periodic", "_rust_transient"),
        "circuit": ("topology", "compiled_topology", "circuit_loader", "device_factory",
                    "device_model", "device_batch", "_device_batch", "pmos_tft_model",
                    "passive_bom"),
        "campaign": ("corners", "_campaign_sweep", "_rust_campaign", "signoff_campaign",
                     "dataset", "surrogate", "surrogate_torch", "explore", "search",
                     "optimize"),
        "adc": ("sar", "sar_explore", "sar_mc", "sar_rust"),
    }.items()
    for name in names
}


def __getattr__(name):
    moved = _MOVED_MODULES.get(name)
    if moved is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    import warnings

    warnings.warn(f"circuitopt.{name} is deprecated; import circuitopt.{moved} instead",
                  DeprecationWarning, stacklevel=2)
    return importlib.import_module(f"{__name__}.{moved}")


def __dir__():
    return sorted(set(globals()) | set(_MOVED_MODULES))
