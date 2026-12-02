"""ADC workflows: waveform metrics and the transistor-level SAR ADC.

:mod:`.metrics` holds the ADC waveform decoding and static / dynamic metrics
(this package was the single module ``circuitopt/adc.py`` before the subpackage
split, so its public names are re-exported here unchanged); :mod:`.sar`,
:mod:`.sar_rust`, :mod:`.sar_mc` and :mod:`.sar_explore` are the closed-loop
SAR conversion, its compiled batch, mismatch Monte-Carlo and design-space
exploration.
"""
from .metrics import (average_supply_power, average_waveform_source_power,
                      bisect_code_transitions, carry_transition_codes,
                      code_density_metrics, decode_bit_waveforms, dynamic_metrics,
                      sampled_transfer_metrics, static_ramp_metrics,
                      transition_dnl_inl)

__all__ = [
    "average_supply_power",
    "average_waveform_source_power",
    "bisect_code_transitions",
    "carry_transition_codes",
    "code_density_metrics",
    "decode_bit_waveforms",
    "dynamic_metrics",
    "sampled_transfer_metrics",
    "static_ramp_metrics",
    "transition_dnl_inl",
]
