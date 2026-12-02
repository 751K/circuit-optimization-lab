"""Circuit analyses on the native device engine.

DC (:mod:`.dc_solver`, :mod:`.dc_measurements`), small-signal AC / noise
(:mod:`.ac_mna`, :mod:`.ac_solver`, :mod:`.noise_solver`, :mod:`.pole_zero`,
:mod:`.frequency_metrics`, :mod:`.parasitic_sensitivity`), transient
(:mod:`.transient_solver`, :mod:`.transient_noise`, :mod:`.ltv_noise`,
:mod:`.transient_profile`, :mod:`.adaptive_config`, :mod:`.startup`), periodic
steady state and its small-signal companions (:mod:`.pss_solver`,
:mod:`.pac_solver`, :mod:`.pnoise_solver`, :mod:`.periodic_discrete`), the
differential chopper workflow (:mod:`.chopper`), the JSON analysis dispatch
(:mod:`.analysis_dispatch`, :mod:`.analysis_options`) and the private bridges to
the Rust core's LTI / periodic / transient kernels (``_rust_lti``,
``_rust_periodic``, ``_rust_transient``).

Kept import-free on purpose: each analysis module is imported on its own.
"""
