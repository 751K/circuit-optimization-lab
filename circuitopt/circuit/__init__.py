"""Circuit description and device binding.

The topology model (:mod:`.topology`, :mod:`.compiled_topology`), the JSON
circuit loader (:mod:`.circuit_loader`), the device-model abstraction and
registry (:mod:`.device_model`), per-device build / resolve / binding
(:mod:`.device_factory`), batched device evaluation (:mod:`.device_batch`,
``_device_batch``), the AT4000TG OTFT model (:mod:`.pmos_tft_model`) and the
passive bill of materials (:mod:`.passive_bom`).

Kept import-free on purpose: each module is imported on its own.
"""
