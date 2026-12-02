"""Multi-run campaigns, design-space search and the ML-surrogate loop.

Process corners / mismatch Monte-Carlo (:mod:`.corners`), PVT signoff
(:mod:`.signoff_campaign`), design-space exploration and sizing search
(:mod:`.explore`, :mod:`.search`), the surrogate dataset / model / optimize loop
(:mod:`.dataset`, :mod:`.surrogate`, :mod:`.surrogate_torch`, :mod:`.optimize`)
and the shared compiled-campaign dispatch onto the Rust core
(``_campaign_sweep``, ``_rust_campaign``).

Kept import-free on purpose: each module is imported on its own.
"""
