"""SPICE / Spectre netlist support used by native compact-model backends.

Deck parsing, elaboration and expression evaluation live in the compiled core
(``co-spice``, exposed through ``circuitopt_core``); the PDK compilers
(``co-pdk``) build every device card from it, and
:mod:`circuitopt.spice.spectre_import` maps a Spectre circuit netlist read by
the core onto a CircuitOpt circuit. Numerical compact models live under
:mod:`circuitopt.compact_models`, PDK selection and registration under
:mod:`circuitopt.pdk`.
"""
