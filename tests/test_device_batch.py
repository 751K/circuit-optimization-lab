"""The public batch device interface equals the single-point path."""
import numpy as np
import pytest

from circuitopt import DeviceBatch, evaluate_batch


def _device(cls_name, vb):
    try:
        from circuitopt.pdk.tsmc65 import device as mod
        return getattr(mod, cls_name)(W=1.0, L=0.5, voltage="3.3V", corner="tt",
                                      temperature=300.15, vb=vb)
    except Exception as exc:
        pytest.skip(f"TSMC65 native device unavailable: {exc}")


def _close(a, b, atol):
    # Bulk entries are residuals of terms ~1e8 times larger (KCL closed at the
    # bulk), so compare to round-off of the array's own scale.
    scale = float(np.max(np.abs(b)))
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=max(atol, 1e-12 * scale))


@pytest.mark.parametrize("cls_name,vs,vb", [("Tsmc65NativeNfet", 0.0, 0.0),
                                            ("Tsmc65NativePfet", 3.3, 3.3)])
def test_batch_matches_single_point_methods(cls_name, vs, vb):
    t = np.linspace(0.0, 1.0, 700)          # not a multiple of the batch width
    vd = np.round(1.65 + 1.5 * np.sin(40 * t), 6)
    vg = np.round(1.65 + 1.6 * np.sin(7 * t + 1), 6)
    vd[100:200] = vd[100]                   # repeated points are evaluated once
    vg[100:200] = vg[100]
    out = _device(cls_name, vb).evaluate_batch(vs, vd, vg, noise_frequency=1e3)
    assert isinstance(out, DeviceBatch) and len(out) == 700
    ref = _device(cls_name, vb)
    for k in (0, 1, 150, 331, 699):
        G, C = ref.get_terminal_linearization(vs, vd[k], vg[k])
        _close(out.conductance[k], G, 1e-20)
        _close(out.capacitance[k], C, 1e-30)
        _close(out.currents[k], ref.get_terminal_currents(vs, vd[k], vg[k]), 1e-20)
        _close(out.charges[k], ref.get_terminal_charges(vs, vd[k], vg[k]), 1e-30)
        comp = ref.get_terminal_noise(vs, vd[k], vg[k], 1e3).components
        _close(out.noise_white[k], comp["white"], 1e-40)
        _close(out.noise_flicker[k], comp["flicker"], 1e-40)
    assert np.array_equal(out.conductance[100], out.conductance[199])


def test_without_noise_and_broadcast_bias():
    dev = _device("Tsmc65NativeNfet", 0.0)
    out = evaluate_batch(dev, 0.0, [1.0, 1.2], 1.0)
    assert out.noise_white is None and out.conductance.shape == (2, 4, 4)
    assert len(evaluate_batch(dev, [], [], [])) == 0


def test_backend_without_terminal_interface_is_rejected():
    from circuitopt import create_device

    otft = create_device("at4000tg.pmos", W=100.0, L=20.0)
    with pytest.raises(TypeError, match="four-terminal"):
        otft.evaluate_batch(0.0, -1.0, -1.0)


def test_bad_inputs():
    dev = _device("Tsmc65NativeNfet", 0.0)
    with pytest.raises(ValueError):
        dev.evaluate_batch(0.0, np.nan, 1.0)
    with pytest.raises(ValueError):
        dev.evaluate_batch(0.0, 1.0, 1.0, noise_frequency=-1.0)
