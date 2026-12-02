"""transient(linearize=...): the integrator's own small-signal record."""
import numpy as np
import pytest

from circuitopt.analysis.transient_solver import transient


def _spec():
    from circuitopt.circuit.circuit_loader import circuit_from_dict

    model = {"pdk": "tsmc65n", "model": "nmos", "section": "inherit", "bin": "auto",
             "voltage": "2.5V"}
    return circuit_from_dict({
        "name": "lin_cs",
        "solved": ["G", "OUT"],
        "rails": {"VDD": "VDD", "GND": 0.0, "IN": 0.0},
        "devices": [
            {"name": "M1", "drain": "OUT", "gate": "G", "source": "GND", "W": 2.0, "L": 0.28},
            {"name": "M2", "drain": "OUT", "gate": "IN", "source": "GND", "W": 1.0, "L": 0.28},
        ],
        "models": {"M1": model, "M2": model},
        "resistors": [["RIN", "IN", "G", 2e4], ["RL", "VDD", "OUT", 5e4]],
        "capacitors": [["CG", "G", "GND", 50e-15], ["CL", "OUT", "GND", 100e-15]],
        "bias": {"VDD": 2.5},
        "outputs": ["OUT"],
        "dc_guesses": [{"G": 0.8, "OUT": 1.5}],
    })


T = np.linspace(0.0, 20e-9, 401)


def _run(du=0.0, **kw):
    spec = _spec()
    try:
        u = 0.8 + 0.3 * np.sin(2 * np.pi * T / 10e-9) + du * (T > 5e-9)
        return transient(spec.sizes, spec.bias, T, binding=spec.binding(),
                         inputs={"w_in": u}, node_inputs={"IN": "w_in"},
                         **{"integration_method": "be", **kw}), spec
    except Exception as exc:
        if "TSMC65" in str(exc) or "tsmc65" in str(exc):
            pytest.skip(f"TSMC65 cards unavailable: {exc}")
        raise


def test_record_matches_batch_linearization_and_keeps_trajectory():
    plain, _ = _run()
    res, spec = _run(linearize={"noise_frequency": 1e3})
    for node in plain["nodes"]:
        assert np.array_equal(plain["nodes"][node], res["nodes"][node])
    lin = res["linearization"]
    assert lin["labels"][:2] == ["G", "OUT"] and lin["devices"] == ["M1", "M2"]
    G, C = lin["G"], lin["C"]
    assert G.shape == C.shape == (len(lin["t"]), 2, 2)
    # Reference: passives + each device's batched four-terminal G/C at the same points.
    from circuitopt.circuit.device_factory import build_devices

    devs = build_devices(spec.sizes, topo=spec.binding().topo,
                         model_types=spec.binding().model_types,
                         device_kwargs=spec.binding().device_kwargs)
    v = {"G": res["nodes"]["G"], "OUT": res["nodes"]["OUT"],
         "IN": 0.8 + 0.3 * np.sin(2 * np.pi * lin["t"] / 10e-9), "GND": np.zeros(len(T))}
    Gr = np.zeros_like(G)
    Cr = np.zeros_like(C)
    Gr[:, 0, 0] += 1 / 2e4
    Gr[:, 1, 1] += 1 / 5e4
    Cr[:, 0, 0] += 50e-15
    Cr[:, 1, 1] += 100e-15
    Gr[:, 0, 0] += 1e-12
    Gr[:, 1, 1] += 1e-12
    rows = {"G": 0, "OUT": 1}
    for name, d, g, s in (("M1", "OUT", "G", "GND"), ("M2", "OUT", "IN", "GND")):
        out = devs[name].evaluate_batch(v[s], v[d], v[g], noise_frequency=1e3)
        k = lin["devices"].index(name)
        np.testing.assert_allclose(lin["noise"]["white"][:, k], out.noise_white[:, 0, 0].real,
                                   rtol=1e-9)
        for p, a in enumerate((d, g, s)):
            for q, b in enumerate((d, g, s)):
                if a in rows and b in rows:
                    Gr[:, rows[a], rows[b]] += out.conductance[:, p, q]
                    Cr[:, rows[a], rows[b]] += out.capacitance[:, p, q]
    np.testing.assert_allclose(G, Gr, rtol=1e-9, atol=1e-18)
    np.testing.assert_allclose(C, Cr, rtol=1e-9, atol=1e-27)


def test_input_coupling_predicts_a_small_input_step():
    base, _ = _run(linearize={"inputs": ["w_in"]})
    du = 1e-5
    bumped, _ = _run(du=du)
    lin = base["linearization"]
    G, C = lin["G"], lin["C"]
    Gin, Cin = lin["inputs"]["G"][:, :, 0], lin["inputs"]["C"][:, :, 0]
    step = du * (lin["t"] > 5e-9)
    dx = np.zeros((len(T), G.shape[1]))
    for k in range(1, len(T)):
        h = T[k] - T[k - 1]
        rhs = (C[k - 1] @ dx[k - 1] + Cin[k - 1] * step[k - 1] - Cin[k] * step[k]) / h \
            - Gin[k] * step[k]
        dx[k] = np.linalg.solve(C[k] / h + G[k], rhs)
    actual = bumped["nodes"]["OUT"] - base["nodes"]["OUT"]
    out = lin["labels"].index("OUT")
    assert np.max(np.abs(actual)) > 10 * du * 1e-3
    np.testing.assert_allclose(dx[:, out], actual, atol=2e-3 * np.max(np.abs(actual)))


def test_from_transient_builds_channel_and_resistor_sources():
    from circuitopt.analysis.ltv_noise import LtvNoise

    res, spec = _run(linearize={"noise_frequency": 1e3})
    topo = spec.binding().topo
    sys = LtvNoise.from_transient(res, topo, exclude=("RIN",), flicker_devices=("M1",))
    lin = res["linearization"]
    assert sys.B.shape == (2, 3)                     # M1, M2 channels + RL
    np.testing.assert_array_equal(sys.B[:, 0], [0.0, -1.0])   # M1 drain=OUT, source=GND
    np.testing.assert_allclose(sys.Sw[2], 4 * 1.380649e-23 * 300.15 / 5e4)
    assert sys.K.shape == (1, len(lin["t"]))
    np.testing.assert_allclose(sys.K[0], np.maximum(lin["noise"]["flicker"][:, 0], 0) * 1e3)
    var = sys.probe_variance(["OUT"])[:, 0]
    assert np.all(np.isfinite(var)) and var[-1] > 0


def test_linearize_request_validation():
    with pytest.raises(ValueError, match="waveform inputs"):
        _run(linearize={"inputs": ["nope"]})
    with pytest.raises(ValueError, match="linearize must be"):
        _run(linearize={"bad": 1})


@pytest.mark.parametrize("method", ["be", "gear2"])
@pytest.mark.parametrize("offset", [False, True])
def test_linear_response_equals_a_rerun_transient_to_first_order(method, offset):
    """A step at 5 ns, alone or on top of a t0 offset: the re-run transient
    solves its start point at the perturbed u(t0), which ``dc_start`` mirrors."""
    from circuitopt.analysis.ltv_noise import linear_response

    base, _ = _run(linearize={"inputs": ["w_in"]}, integration_method=method)
    lin = base["linearization"]
    shape = (lin["t"] > 5e-9).astype(float) + (0.5 if offset else 0.0)
    resp = linear_response(base, {"w_in": shape})
    errors = []
    for du in (1e-3, 1e-4):
        spec = _spec()
        u = 0.8 + 0.3 * np.sin(2 * np.pi * T / 10e-9) + du * shape
        bumped = transient(spec.sizes, spec.bias, T, binding=spec.binding(),
                           inputs={"w_in": u}, node_inputs={"IN": "w_in"},
                           integration_method=method)
        fd = (bumped["nodes"]["OUT"] - base["nodes"]["OUT"]) / du
        errors.append(np.max(np.abs(resp["OUT"] - fd)) / np.max(np.abs(fd)))
    # The gap is curvature (O(du)) down to a ~4e-4 floor: BSIM's small-signal
    # capacitance matrix differs from the terminal charges' derivative by a few
    # percent, and the transient residual integrates the charges.
    assert errors[1] < 3e-3
    assert errors[1] < 0.3 * errors[0]


def test_native_start_point_follows_node_input_waveforms():
    """The DC start reads rails driven through node_inputs at u(t0), not the
    bias rail value (IN is 0 V in the rails table, the waveform starts at 0.8 V)."""
    res, _ = _run()
    assert res["nodes"]["G"][0] == pytest.approx(0.8, abs=1e-5)
    assert abs(res["nodes"]["G"][1] - res["nodes"]["G"][0]) < 2e-3


def test_linear_response_batch_and_validation():
    from circuitopt.analysis.ltv_noise import linear_response

    base, _ = _run(linearize={"inputs": ["w_in"]})
    n = len(base["linearization"]["t"])
    one = linear_response(base, {"w_in": np.ones(n)})
    two = linear_response(base, [{"w_in": np.ones(n)}, {"w_in": 2 * np.ones(n)}])
    np.testing.assert_allclose(two[0]["OUT"], one["OUT"], rtol=1e-12)
    np.testing.assert_allclose(two[1]["OUT"], 2 * one["OUT"], rtol=1e-12)
    with pytest.raises(KeyError):
        linear_response(base, {"nope": np.ones(n)})
    plain, _ = _run(linearize=True)
    with pytest.raises(ValueError, match="inputs"):
        linear_response(plain, {"w_in": np.ones(n)})


def test_packed_record_equals_dense_through_every_kernel():
    """The record is packed at its structural nonzeros; expanding it to dense
    stacks changes no kernel's answer (bit for bit)."""
    from circuitopt.analysis.ltv_noise import LtvNoise, PackedMatrices, linear_response

    res, spec = _run(linearize={"noise_frequency": 1e3, "inputs": ["w_in"]})
    lin = res["linearization"]
    assert isinstance(lin["G"], PackedMatrices) and isinstance(lin["inputs"]["C"], PackedMatrices)
    G = lin["G"].toarray()
    np.testing.assert_array_equal(lin["G"][7], G[7])
    np.testing.assert_array_equal(lin["G"][3:9].toarray(), G[3:9])
    np.testing.assert_array_equal(PackedMatrices.from_dense(G).toarray(), G)

    dense = {**lin, "G": G, "C": lin["C"].toarray(),
             "inputs": {**lin["inputs"], "G": lin["inputs"]["G"].toarray(),
                        "C": lin["inputs"]["C"].toarray()}}
    n = len(lin["t"])
    du = {"w_in": (lin["t"] > 5e-9).astype(float)}
    a = linear_response(res, du)["OUT"]
    b = linear_response({**res, "linearization": dense}, du)["OUT"]
    assert np.array_equal(a, b)

    topo = spec.binding().topo
    packed_sys = LtvNoise.from_transient(res, topo, flicker_devices=("M1",))
    dense_sys = LtvNoise.from_transient({**res, "linearization": dense}, topo,
                                        flicker_devices=("M1",))
    terms = [(4e-9, -1.0), (18e-9, 1.0)]
    assert packed_sys.components(terms, "OUT") == dense_sys.components(terms, "OUT")
    assert np.array_equal(packed_sys.probe_variance(["OUT", "G"]),
                          dense_sys.probe_variance(["OUT", "G"]))
    mc_p = packed_sys.monte_carlo({"s": 18e-9}, ["OUT"], n_mc=64, seed=3)
    mc_d = dense_sys.monte_carlo({"s": 18e-9}, ["OUT"], n_mc=64, seed=3)
    assert np.array_equal(mc_p["OUT"]["s"], mc_d["OUT"]["s"])
    assert n == G.shape[0] == len(lin["G"])
