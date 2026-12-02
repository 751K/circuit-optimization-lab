"""Independent ngspice reference oracles and engine cross-check tooling.

Everything here compares the native CircuitOpt engine against an external
reference (ngspice-C running the foundry / FreePDK45 / SKY130 decks): the
``<pdk>_ngspice`` model-card devices and their characterisation cache
(:mod:`.ngspice_char`, :mod:`.ngspice_device`, :mod:`.ngspice_process`,
:mod:`.freepdk45_model`, :mod:`.tsmc28_model`, :mod:`.sky130_model`), the
full-circuit ``.ac`` / ``.noise`` / ``.op`` / ``.tran`` deck oracles
(:mod:`.ngspice_render`, :mod:`.ngspice_ac`, :mod:`.ngspice_transient`) and the
two-engine comparison (:mod:`.engine_crosscheck`). The production analysis path
does not import this package; it is loaded only when an oracle device or a
cross-check is explicitly requested.
"""
