"""Cadence GPDK045 Spectre-deck adapter: parser, elaboration, and PDK smoke tests.

The synthetic-deck tests need no PDK. Tests against the real delivery self-skip
unless ``gpdk045_mos.scs`` resolves (``GPDK045_MODEL_DIR``/``GPDK045_PDK_ROOT``
or a link at ``PDK/gpdk045``); the whole-circuit oracle also needs ngspice.
"""
from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

from circuitopt.spice.spectre_models import (
    SpectreModelSyntaxError,
    parse_spectre_model_library_text,
    split_assignments,
)

# A miniature deck with GPDK045's structure: corner sections that set deltas
# and include a mismatch-statistics section and the device section, an inline
# subckt with Pelgrom-style mismatch parameters, and a two-bin model.
_DECK = """\
simulator lang=spectre
library mini
section stat_mis_std
parameters
+rn1=0 rn2=0
statistics {
 mismatch {
  vary rn1 dist=gauss std=1/1
  vary rn2 dist=gauss std=1/1
  }
 }
endsection stat_mis_std
section stat
parameters random1 = 0
statistics {
    process {
        vary random1 dist=gauss std=1/1
    }
}
endsection stat
section tt
parameters
+tox_n = 2.4e-9   dvth0_n = 0
include "gpdk045_mos.scs" section = stat_mis_std
include "gpdk045_mos.scs" section = mos
endsection tt
section ff
parameters
+tox_n = 2.3e-9   dvth0_n = -0.05
include "gpdk045_mos.scs" section = stat_mis_std
include "gpdk045_mos.scs" section = mos
endsection ff
section mc
parameters a1 = random1
parameters
+tox_n = 2.4e-9   dvth0_n = 0.01*a1
include "gpdk045_mos.scs" section = stat_mis_std
include "gpdk045_mos.scs" section = mos
endsection mc
section mos
inline subckt g45n1svt ( d g s b )
parameters
+l=1e-6 w=1e-6 multi=1 nf=1
+misa1=rn1 misa2=rn2
+geo_fac = 1/sqrt(m*nf*l*w/nf*1e12)
+vthmis_n = 0.002*geo_fac*misa1
g45n1svt ( d g s b ) nch w=w l=l m=multi nf=nf
model nch bsim4 {
1:type=n minr=1e-60 mismatchmod=0  // long bin
+lmin = 1e-7 lmax = 2e-5 wmin = 1e-7 wmax = 2e-5
+version = 4.3 toxe = tox_n vth0 = 0.40+dvth0_n+vthmis_n
2:type=n minr=1e-60 mismatchmod=0
+lmin = 4e-8 lmax = 1e-7 wmin = 1e-7 wmax = 2e-5
+version = 4.3 toxe = tox_n vth0 = 0.45+dvth0_n+vthmis_n
}
ends g45n1svt
endsection mos
endlibrary mini
"""


@pytest.fixture()
def mini_library(tmp_path):
    from circuitopt.pdk.gpdk045.library import Gpdk045Library

    path = tmp_path / "gpdk045_mos.scs"
    path.write_text(_DECK)
    return Gpdk045Library(str(path))


def test_split_assignments_keeps_expressions_whole():
    assert split_assignments(" a=1 b = c+d*(e-1)  geo=1/sqrt(m*nf) ") == {
        "a": "1", "b": "c+d*(e-1)", "geo": "1/sqrt(m*nf)"}
    with pytest.raises(SpectreModelSyntaxError):
        split_assignments("stray a=1")


def test_parser_reads_sections_subckt_bins_and_statistics():
    lib = parse_spectre_model_library_text(_DECK)
    tt = lib.section("tt")
    assert tt.parameters["dvth0_n"] == "0"
    assert tt.includes == [("gpdk045_mos.scs", "stat_mis_std"),
                           ("gpdk045_mos.scs", "mos")]
    subckt = lib.section("mos").subckts["g45n1svt"]
    assert subckt.inline and subckt.ports == ("d", "g", "s", "b")
    assert subckt.instances[0].master == "nch"
    model = subckt.models[0]
    assert [b.index for b in model.bins] == [1, 2]
    assert model.bins[0].parameters["vth0"] == "0.40+dvth0_n+vthmis_n"
    assert model.bins[1].parameters["type"] == "n"
    assert lib.section("stat_mis_std").statistics[0].mismatch == {
        "rn1": "dist=gauss std=1/1", "rn2": "dist=gauss std=1/1"}
    assert lib.section("stat").statistics[0].process == {"random1": "dist=gauss std=1/1"}


def test_corner_section_sets_card_deltas_and_bin(mini_library):
    tt, _, _ = mini_library.device_cards("nmos", width_um=1.0, length_um=1.0)
    ff, _, _ = mini_library.device_cards("nmos", width_um=1.0, length_um=1.0, corner="ff")
    short, _, _ = mini_library.device_cards("nmos", width_um=1.0, length_um=0.05)
    assert tt.bin_name == "nch.1" and short.bin_name == "nch.2"
    assert tt.model_parameters["vth0"] == pytest.approx(0.40)
    assert ff.model_parameters["vth0"] == pytest.approx(0.35)
    assert ff.model_parameters["toxe"] == pytest.approx(2.3e-9)
    assert short.model_parameters["vth0"] == pytest.approx(0.45)
    # Spectre-only keys never reach the Berkeley parameter table.
    assert not {"type", "minr", "mismatchmod"} & set(tt.model_parameters)


def test_mismatch_draw_is_pelgrom_scaled_by_area_and_multiplicity(mini_library):
    def vth(**kw):
        card, _, _ = mini_library.device_cards(
            "nmos", width_um=kw.pop("w", 1.0), length_um=1.0,
            mismatch=(1.0, 0.0), **kw)
        return card.model_parameters["vth0"] - 0.40

    assert vth() == pytest.approx(0.002)
    assert vth(w=4.0) == pytest.approx(0.001)
    assert vth(mult=4) == pytest.approx(0.001)


def test_process_variables_only_apply_to_mc(mini_library):
    from circuitopt.pdk.gpdk045.library import Gpdk045ModelError

    card, _, _ = mini_library.device_cards(
        "nmos", width_um=1.0, length_um=1.0, corner="mc", process={"random1": 2.0})
    assert card.model_parameters["vth0"] == pytest.approx(0.42)
    with pytest.raises(Gpdk045ModelError, match="only apply to the 'mc' corner"):
        mini_library.device_cards(
            "nmos", width_um=1.0, length_um=1.0, process={"random1": 2.0})
    with pytest.raises(Gpdk045ModelError, match="unknown GPDK045 process"):
        mini_library.device_cards(
            "nmos", width_um=1.0, length_um=1.0, corner="mc", process={"bogus": 1.0})


def test_out_of_range_geometry_and_builtin_mismatchmod_are_rejected(tmp_path, mini_library):
    from circuitopt.pdk.gpdk045.library import Gpdk045Library, Gpdk045ModelError

    with pytest.raises(Gpdk045ModelError, match="selects 0 bins"):
        mini_library.device_cards("nmos", width_um=1.0, length_um=50.0)
    path = tmp_path / "builtin" / "gpdk045_mos.scs"
    path.parent.mkdir()
    path.write_text(_DECK.replace("mismatchmod=0  // long bin", "mismatchmod=1"))
    with pytest.raises(Gpdk045ModelError, match="mismatchmod"):
        Gpdk045Library(str(path)).device_cards("nmos", width_um=1.0, length_um=1.0)


def test_virtuoso_layout_overrides_wrapper_diffusion_geometry(mini_library):
    card, _, _ = mini_library.device_cards("nmos", width_um=4.0, length_um=0.18)
    inst = card.instance_parameters
    # The nmos1v datasheet netlist: sa=sb=140n sd=160n, as=w*sa, ps=2*(w+sa).
    assert (inst["sa"], inst["sb"], inst["sd"]) == pytest.approx((140e-9, 140e-9, 160e-9))
    assert inst["as"] == inst["ad"] == pytest.approx(4e-6 * 140e-9)
    assert inst["ps"] == inst["pd"] == pytest.approx(2 * (4e-6 + 140e-9))
    # Even nf: the source owns both outer diffusions, the drain the smaller area.
    even, _, _ = mini_library.device_cards("nmos", width_um=1.5, length_um=0.2, nf=6)
    fw = 0.25e-6
    assert even.instance_parameters["as"] == pytest.approx(fw * (2 * 140e-9 + 2 * 160e-9))
    assert even.instance_parameters["ad"] == pytest.approx(fw * 3 * 160e-9)
    wrapper, _, _ = mini_library.device_cards(
        "nmos", width_um=4.0, length_um=0.18, layout="wrapper")
    assert "sa" not in wrapper.instance_parameters  # the mini wrapper sets none
    with pytest.raises(ValueError, match="layout"):
        mini_library.device_cards("nmos", width_um=1.0, length_um=1.0, layout="lvs")


def test_model_names_resolve_to_flavours():
    from circuitopt.pdk.gpdk045.library import normalize_model

    assert normalize_model("nmos") == normalize_model("nmos1v") == normalize_model("g45n1svt")
    assert normalize_model("pmos1v_lvt").subckt == "g45p1lvt"
    assert normalize_model("nmos2v").subckt == "g45n2svt"
    assert normalize_model("nmos_hvt").suffix == "_hvt"


def test_pdk_is_registered():
    from circuitopt import list_pdks, registered_models

    assert "gpdk045" in list_pdks()
    assert {"gpdk045.nmos", "gpdk045.pmos", "gpdk045.nmos1v_lvt"} <= set(registered_models())


# --- real delivery -----------------------------------------------------------

def _real_model_path() -> str:
    from circuitopt.toolchain import gpdk045_model_dir

    path = os.path.join(gpdk045_model_dir(), "gpdk045_mos.scs")
    if not os.path.isfile(path):
        pytest.skip("set GPDK045_MODEL_DIR (or link PDK/gpdk045) for GPDK045 tests")
    return path


def _drain_current(pol, W, L, corner="tt", vgs=1.1, vds=1.1, T=25.0):
    from circuitopt.compact_models.bsim4 import Bsim4Bias, NativeBsim4Backend
    from circuitopt.pdk.gpdk045.library import load_gpdk045_library

    # The model report's targets carry no LOD stress: they match the wrapper's
    # own defaults (sa = sb = saref), not the Virtuoso CDF geometry.
    _, model, instance = load_gpdk045_library(_real_model_path()).device_cards(
        pol, width_um=W, length_um=L, corner=corner, temperature_c=T,
        layout="wrapper")
    sign, vs = (1.0, 0.0) if pol == "nmos" else (-1.0, 1.1)
    result = NativeBsim4Backend().evaluate(model, instance, Bsim4Bias(
        drain=vs + sign * vds, gate=vs + sign * vgs, source=vs, bulk=vs,
        temperature_k=T + 273.15))
    return abs(float(result.terminal_currents[0]))


# Idsat (Vgs=Vds=1.1 V, 25 C) targets from gpdk045_PDK_Model_Report.pdf,
# tables 2.5 and 2.7, columns ss/tt/ff.
_IDSAT_TARGETS = {
    ("nmos", 10, 0.04): (5.23e-3, 5.96e-3, 6.68e-3),
    ("nmos", 0.12, 0.04): (5.54e-5, 7.40e-5, 9.24e-5),
    ("nmos", 0.12, 10): (8.73e-7, 1.21e-6, 1.56e-6),
    ("pmos", 10, 0.04): (2.69e-3, 3.06e-3, 3.42e-3),
    ("pmos", 0.12, 0.04): (3.22e-5, 4.27e-5, 5.34e-5),
    ("pmos", 10, 10): (5.63e-5, 6.48e-5, 7.33e-5),
}


@pytest.mark.parametrize("key", sorted(_IDSAT_TARGETS))
def test_real_idsat_matches_model_report_targets(key):
    pol, W, L = key
    for corner, target in zip(("ss", "tt", "ff"), _IDSAT_TARGETS[key]):
        assert _drain_current(pol, W, L, corner) == pytest.approx(target, rel=0.02)


def test_real_virtuoso_layout_matches_spectre_lod_and_disables_wpe():
    """Spectre (Virtuoso schematic, tt, 27 C) measured a 0.25/0.22 diode at
    1.148 uA with Vgs = 0.467 V, and a 6-finger copy at Vds = 0.7 V carrying
    9.13x its current. The wrapper defaults give 0.448 V and 7.34x."""
    from scipy.optimize import brentq

    from circuitopt.compact_models.bsim4 import Bsim4Bias, NativeBsim4Backend
    from circuitopt.pdk.gpdk045.library import load_gpdk045_library

    library, backend = load_gpdk045_library(_real_model_path()), NativeBsim4Backend()

    def ids(W, nf, vgs, vds):
        _, model, instance = library.device_cards(
            "nmos", width_um=W, length_um=0.22, nf=nf)
        assert model.parameters["wpemod"] == 0
        return backend.evaluate(model, instance, Bsim4Bias(
            drain=vds, gate=vgs, source=0.0, bulk=0.0,
            temperature_k=300.15)).operating_point["ids"]

    vgs = brentq(lambda v: ids(0.25, 1, v, v) - 1.148e-6, 0.2, 0.8)
    assert vgs == pytest.approx(0.467, abs=2e-3)
    assert ids(1.5, 6, vgs, 0.7) / ids(0.25, 1, vgs, vgs) == pytest.approx(9.13, rel=0.02)


def test_real_flavours_and_skewed_corners_order():
    from circuitopt.pdk.gpdk045.library import load_gpdk045_library

    library = load_gpdk045_library(_real_model_path())
    vth0 = {}
    for model in ("nmos1v_lvt", "nmos1v", "nmos1v_hvt"):
        card, _, _ = library.device_cards("nmos", model=model, width_um=1.0, length_um=0.1)
        vth0[model] = card.model_parameters["vth0"]
    assert vth0["nmos1v_lvt"] < vth0["nmos1v"] < vth0["nmos1v_hvt"]
    n = {c: _drain_current("nmos", 1.0, 0.1, c) for c in ("ss", "sf", "tt", "fs", "ff")}
    p = {c: _drain_current("pmos", 1.0, 0.1, c) for c in ("ss", "fs", "tt", "sf", "ff")}
    assert n["ss"] < n["sf"] < n["tt"] < n["fs"] < n["ff"]
    assert p["ss"] < p["fs"] < p["tt"] < p["sf"] < p["ff"]


def _cs_amp(vin=0.5):
    from circuitopt.circuit.circuit_loader import circuit_from_dict

    def bind(model, **kw):
        # Bias points were set for the deck's own geometry (no LOD stress).
        return {"pdk": "gpdk045", "model": model, "section": "tt", "bin": "auto",
                "layout": "wrapper", **kw}

    return circuit_from_dict({
        "name": "gpdk045_cs",
        "solved": ["VS", "G", "VOUT"],
        "rails": {"VDD": "VDD", "GND": 0.0, "VBP": "VBP"},
        "devices": [
            {"name": "M1", "drain": "VOUT", "gate": "G", "source": "GND", "W": 2.0, "L": 0.1},
            {"name": "M2", "drain": "VOUT", "gate": "VBP", "source": "VDD", "W": 2.0, "L": 0.1},
        ],
        "models": {"M1": bind("nmos"), "M2": bind("pmos1v", vb=1.1)},
        "bias": {"VDD": 1.1, "VBP": 0.55},
        "vsources": [{"name": "VIN", "p": "VS", "q": "GND", "value": vin}],
        "resistors": [{"name": "RS", "a": "VS", "b": "G", "R": 10.0}],
        "capacitors": [{"name": "CL", "a": "VOUT", "b": "GND", "C": 1e-13}],
        "outputs": ["VOUT"],
        "ac_drives": {"VIN": 1.0},
        "dc_guesses": [{"VS": 0.5, "G": 0.5, "VOUT": 0.6}],
        "analyses": {"ac": {"freqs": {"start": 1e3, "stop": 1e10, "num": 351, "scale": "log"}}},
    })


@pytest.mark.ngspice_oracle
def test_real_cs_amp_matches_ngspice_with_the_same_flat_cards(tmp_path):
    """Whole-circuit oracle: ngspice's own BSIM4 on the cards this adapter
    elaborates. Pins the instance geometry, capacitances, and binning, not the
    Spectre expression evaluation (the Idsat-target test covers that)."""
    _real_model_path()
    from circuitopt.analysis.analysis_dispatch import run_analysis_suite
    from circuitopt.pdk.gpdk045.library import load_gpdk045_library
    from circuitopt.toolchain import ngspice_binary

    binary = ngspice_binary()
    if not binary:
        pytest.skip("ngspice not available")
    library = load_gpdk045_library()
    lines, models = [], []
    for name, d, g, s, b, pol in (("M1", "vout", "g", "0", "0", "nmos"),
                                   ("M2", "vout", "vbp", "vdd", "vdd", "pmos")):
        card, _, _ = library.device_cards(pol, width_um=2.0, length_um=0.1,
                                          layout="wrapper")
        params = dict(card.model_parameters, version=4.5)
        models.append(f".model m{name} {pol} level=54 "
                      + " ".join(f"{k}={v:.12g}" for k, v in params.items()))
        lines.append(f"{name} {d} {g} {s} {b} m{name} "
                     + " ".join(f"{k}={v:.12g}" for k, v in card.instance_parameters.items()))
    netlist = tmp_path / "cs.sp"
    netlist.write_text("\n".join([
        "* gpdk045 cs", ".options temp=27 tnom=27", "VDD vdd 0 1.1", "VBP vbp 0 0.55",
        "VIN vs 0 dc 0.5 ac 1", "RS vs g 10", *lines, "CL vout 0 100f", *models,
        ".control", "op", "print v(vout)", "ac dec 50 1k 10g",
        "let mag=abs(v(vout))", "meas ac a0 find mag at=1k",
        "let lim=a0/sqrt(2)", "meas ac f3 when mag=lim fall=1", ".endc", ".end", ""]))
    out = subprocess.run([binary, "-b", str(netlist)], capture_output=True, text=True,
                         timeout=60).stdout
    values = {}
    for line in out.splitlines():
        parts = line.replace("=", " ").split()
        if parts and parts[0] in {"v(vout)", "a0", "f3"}:
            values[parts[0]] = float(parts[1])
    ac = run_analysis_suite(_cs_amp())["ac"]
    assert ac["dc_op"]["VOUT"] == pytest.approx(values["v(vout)"], abs=1e-4)
    assert 10 ** (ac["Av_dc_dB"] / 20) == pytest.approx(values["a0"], rel=1e-3)
    assert ac["bw_Hz"] == pytest.approx(values["f3"], rel=5e-3)


def test_real_cs_amp_native_transient_runs():
    _real_model_path()
    from circuitopt.analysis.transient_solver import transient

    spec = _cs_amp(vin="vin")
    t = np.linspace(0.0, 2e-6, 2001)
    vin = 0.5 + 0.005 * np.sin(2 * np.pi * 1e6 * t)
    result = transient(spec.sizes, spec.bias, t, topo=spec.topology, inputs={"vin": vin},
                       model_types=spec.model_types, device_kwargs=spec.device_kwargs,
                       integration_method="gear2")
    assert result["bsim4_native_transient"] is True
    assert result["nfail"] == 0
    vout = np.asarray(result["vout"])[t >= 1e-6]
    # Small-signal gain is ~11 V/V, so 10 mVpp in gives ~110 mVpp out.
    assert 0.09 < vout.max() - vout.min() < 0.13


# --- passives ------------------------------------------------------------------

_TOP = """\
library gpdk045
section tt
include "gpdk045_mimcap.scs" section=tt3_mim
include "gpdk045_resistor.scs" section=tt_res3
endsection tt
section ss
include "gpdk045_mimcap.scs" section=ss3_mim
include "gpdk045_resistor.scs" section=ss_res3
endsection ss
endlibrary gpdk045
"""
_RES = """\
library gpdk045
section tt_res3
parameters r_sh = 600
parameters r_end = 10u
include "gpdk045_resistor.scs" section=res_3t
endsection tt_res3
section ss_res3
parameters r_sh = 690
parameters r_end = 10u
include "gpdk045_resistor.scs" section=res_3t
endsection ss_res3
section res_3t
subckt g45rnspp (ns ne body)
parameters l=1e-6 w=1e-6 mf=1 factor=1
+ rsh=r_sh rend0=r_end dw=0.1u pvc=0.5 ptc=1e-3
+ tf=1.0+ptc*(temp-25.0)
rend1 ( ns n2 ) bsource r=rend0/mf/w*tf*(1+pvc*(tanh(abs(v(ns,n2)))))
r1 ( n2 nm ) bsource r=rsh/mf*l/(2.0*(w-dw))*tf*(1+pvc*abs(v(n2,nm)))
r2 ( nm n1 ) bsource r=rsh/mf*l/(2.0*(w-dw))*tf
rend2 ( n1 ne ) bsource r=rend0/mf/w*tf
c1 ( body n2 ) capacitor c=mf*1e-16*l*1e6
c2 ( body n1 ) capacitor c=mf*1e-16*l*1e6
ends g45rnspp
endsection res_3t
endlibrary gpdk045
"""
_MIM = """\
library gpdk045
section tt3_mim
parameters mimfactor_b=1
parameters mimfactor_b_mis=0
include "gpdk045_mimcap.scs" section=cap3
endsection tt3_mim
section ss3_mim
parameters mimfactor_b=1.15
parameters mimfactor_b_mis=0
include "gpdk045_mimcap.scs" section=cap3
endsection ss3_mim
section stat3_mim
parameters mimfactor_b_mis = 0
statistics {
   mismatch {
            vary mimfactor_b_mis dist=gauss std=1/1
   }
}
endsection stat3_mim
section cap3
inline subckt g45cmim (n1 n2 body)
parameters w=1u l=1u trise=0
+ cpar=(w*l)*1e-3
model cmim_cap3 capacitor c=1.0f tc1=1e-3 tnom=25
l1 (n1 n11) inductor l=10p
g45cmim (n11 n33) cmim_cap3 c=cpar*mimfactor_b*(1+0.01*mimfactor_b_mis)
r2 (n33 n2) resistor r=0.5
c2 (n33 body) capacitor c=1f
ends g45cmim
endsection cap3
endlibrary gpdk045
"""


@pytest.fixture()
def mini_passives(tmp_path):
    from circuitopt.pdk.gpdk045.passives import Gpdk045PassiveLibrary

    (tmp_path / "gpdk045.scs").write_text(_TOP)
    (tmp_path / "gpdk045_resistor.scs").write_text(_RES)
    (tmp_path / "gpdk045_mimcap.scs").write_text(_MIM)
    return Gpdk045PassiveLibrary(str(tmp_path))


def test_resistor_expands_to_zero_bias_chain_with_body_caps(mini_passives):
    term = {"p": "A", "n": "B", "body": "GND"}
    out = mini_passives.expand("resnsppoly", "RB", term, width_um=2.0, length_um=40.0,
                               temperature_c=25.0)
    # ends 10u/2u = 5 ohm each, body 600 * 40 / (2 * 1.9) = 6315.8 ohm per half.
    assert out.terminal_resistance == pytest.approx(2 * 5.0 + 600 * 40 / 1.9)
    assert out.internal_nodes == ["RB.n2", "RB.nm", "RB.n1"]
    assert [c[1:3] for c in out.capacitors] == [("GND", "RB.n2"), ("GND", "RB.n1")]
    assert out.total_capacitance == pytest.approx(2 * 40e-16)
    hot = mini_passives.expand("resnsppoly", "RB", term, width_um=2.0, length_um=40.0,
                               temperature_c=125.0)
    assert hot.terminal_resistance == pytest.approx(1.1 * out.terminal_resistance)
    ss = mini_passives.expand("resnsppoly", "RB", term, width_um=2.0, length_um=40.0,
                              corner="ss", temperature_c=25.0)
    assert ss.terminal_resistance == pytest.approx(10.0 + 690 * 40 / 1.9)
    doubled = mini_passives.expand("resnsppoly", "RB", term, width_um=2.0, length_um=40.0,
                                   mult=2, temperature_c=25.0)
    assert doubled.terminal_resistance == pytest.approx(out.terminal_resistance / 2)
    assert doubled.total_capacitance == pytest.approx(2 * out.total_capacitance)


def test_mim_shorts_inductors_scales_temperature_and_mismatch(mini_passives):
    term = {"p": "A", "n": "B", "body": "GND"}
    out = mini_passives.expand("mimcap", "CC", term, width_um=10.0, length_um=10.0,
                               temperature_c=125.0)
    main = {c[0]: c for c in out.capacitors}["CC.g45cmim"]
    assert main[1] == "A"                      # l1 shorted n1 onto n11
    assert main[3] == pytest.approx(100e-15 * (1 + 1e-3 * 100))
    mis = mini_passives.expand("mimcap", "CC", term, width_um=10.0, length_um=10.0,
                               temperature_c=25.0, mismatch={"mimfactor_b_mis": 1.0})
    assert {c[0]: c for c in mis.capacitors}["CC.g45cmim"][3] == pytest.approx(101e-15)


def test_passive_errors_are_explicit(mini_passives):
    from circuitopt.pdk.gpdk045.passives import Gpdk045PassiveError

    term = {"p": "A", "n": "B", "body": "GND"}
    with pytest.raises(Gpdk045PassiveError, match="junction diodes"):
        mini_passives.expand("resnwsti", "R", term, width_um=1, length_um=1)
    with pytest.raises(Gpdk045PassiveError, match="missing terminal"):
        mini_passives.expand("resnsppoly", "R", {"p": "A", "n": "B"}, width_um=1, length_um=1)
    with pytest.raises(Gpdk045PassiveError, match="unknown mismatch"):
        mini_passives.expand("mimcap", "C", term, width_um=1, length_um=1,
                             mismatch={"bogus": 1.0})


def _real_passives():
    _real_model_path()
    from circuitopt.pdk.gpdk045.passives import load_gpdk045_passives

    return load_gpdk045_passives()


def test_real_poly_resistor_and_mim_match_deck_formulas():
    lib = _real_passives()
    term = {"p": "A", "n": "B", "body": "GND"}
    r = lib.expand("resnsppoly", "R", term, width_um=2.0, length_um=40.0, temperature_c=25.0)
    # tt_res3: 650 ohm/sq, dw = 0.0689 um, 86.7 ohm*um per contact end.
    assert r.terminal_resistance == pytest.approx(650 * 40 / (2 - 0.0689) + 2 * 86.7 / 2,
                                                  rel=1e-9)
    c = lib.expand("mimcap", "C", term, width_um=10.0, length_um=10.0, temperature_c=25.0)
    main = {e[0]: e[3] for e in c.capacitors}["C.g45cmim"]
    assert main == pytest.approx(100 * 1.025e-15 + 2 * 20 * 2.425e-16, rel=1e-9)
    corners = {k: lib.expand("resnsppoly", "R", term, width_um=2.0, length_um=40.0,
                             corner=k).terminal_resistance for k in ("ff", "tt", "ss", "fs")}
    assert corners["ff"] < corners["tt"] < corners["ss"] == corners["fs"]


def test_real_pdk_passives_through_the_loader():
    _real_model_path()
    from circuitopt.analysis.analysis_dispatch import run_analysis_suite
    from circuitopt.circuit.circuit_loader import circuit_from_dict

    def bind(model, **kw):
        # Bias points were set for the deck's own geometry (no LOD stress).
        return {"pdk": "gpdk045", "model": model, "section": "tt", "bin": "auto",
                "layout": "wrapper", **kw}

    spec = circuit_from_dict({
        "name": "poly_divider",
        "solved": ["MID", "OUT"],
        "rails": {"VDD": "VDD", "GND": 0.0},
        "devices": [{"name": "M1", "drain": "OUT", "gate": "MID", "source": "GND",
                     "W": 1.0, "L": 0.1}],
        "models": {"M1": bind("nmos")},
        "bias": {"VDD": 1.1},
        "resistors": [
            {"name": "RT", "a": "VDD", "b": "MID", "pdk": "gpdk045", "model": "resnsppoly",
             "w": 1.0, "l": 20.0, "body": "GND", "section": "tt"},
            {"name": "RBOT", "a": "MID", "b": "GND", "pdk": "gpdk045", "model": "resnsppoly",
             "w": 1.0, "l": 20.0, "body": "GND", "section": "tt"},
            {"name": "RD", "a": "VDD", "b": "OUT", "R": 1e4},
        ],
        "capacitors": [{"name": "CO", "a": "OUT", "b": "GND", "pdk": "gpdk045",
                        "model": "mimcap", "w": 10.0, "l": 10.0, "body": "GND",
                        "section": "tt"}],
        "outputs": ["OUT"],
        "dc_guesses": [{"MID": 0.55, "OUT": 0.8}],
        "analyses": {"ac": {"freqs": [1e3]}},
    })
    assert set(spec.passives) == {"RT", "RBOT", "CO"}
    assert "RT.nm" in spec.topology.solved
    assert spec.topology.dc_guesses[0]["RT.nm"] == pytest.approx(0.825)
    op = run_analysis_suite(spec, selected=["ac"])["ac"]["dc_op"]
    assert op["MID"] == pytest.approx(0.55, abs=1e-6)        # matched divider
    with pytest.raises(ValueError, match="conflicts with the fixed section"):
        run_analysis_suite(spec, selected=["ac"], corner="ss")


def test_real_segmented_resistors_follow_the_virtuoso_pcell():
    """Virtuoso's resnsppoly pcell netlists Segments=N as N whole g45rnspp
    instances (each with its own end resistances), chained in series or put
    in parallel. The 4x100 / 7x100 divider of the Virtuoso schematic sits at
    7/11 of 1.1 V; the 400 / 715 um pair the local design used sat at 0.7053 V."""
    _real_model_path()
    from circuitopt.analysis.analysis_dispatch import run_analysis_suite
    from circuitopt.circuit.circuit_loader import circuit_from_dict
    from circuitopt.pdk.gpdk045.passives import load_gpdk045_passives

    def poly(name, a, b, l, **kw):
        return {"name": name, "a": a, "b": b, "pdk": "gpdk045", "model": "resnsppoly",
                "w": 0.4, "l": l, "body": "GND", "section": "tt", **kw}

    def divider(top, bottom, extra=()):
        return circuit_from_dict({
            "name": "seg_divider", "solved": ["MID", "OUT"],
            "rails": {"VDD": "VDD", "GND": 0.0},
            "devices": [{"name": "M1", "drain": "OUT", "gate": "MID", "source": "GND",
                         "W": 1.0, "L": 0.1}],
            "models": {"M1": {"pdk": "gpdk045", "model": "nmos", "section": "tt",
                              "bin": "auto"}},
            "bias": {"VDD": 1.1},
            "resistors": [top, bottom, {"name": "RD", "a": "VDD", "b": "OUT", "R": 1e5},
                          *extra],
            "outputs": ["OUT"], "dc_guesses": [{"MID": 0.7, "OUT": 0.5}],
            "analyses": {"ac": {"freqs": [1e3]}},
        })

    one = load_gpdk045_passives().expand(
        "resnsppoly", "R", {"p": "a", "n": "b", "body": "GND"},
        width_um=0.4, length_um=100.0).terminal_resistance
    spec = divider(poly("RT", "VDD", "MID", 100.0, segments=4),
                   poly("RBOT", "MID", "GND", 100.0, segments=7),
                   [poly("RPAR", "VDD", "GND", 100.0, segments=2, connection="parallel")])
    assert spec.passives["RT"]["R"] == pytest.approx(4 * one)
    assert spec.passives["RPAR"]["R"] == pytest.approx(one / 2)
    assert {"RT.j1", "RT.j3", "RT.s1.nm", "RT.s4.nm"} <= set(spec.topology.solved)
    assert "RT.j4" not in spec.topology.solved
    mid = run_analysis_suite(spec, selected=["ac"])["ac"]["dc_op"]["MID"]
    assert mid == pytest.approx(1.1 * 7 / 11, abs=2e-4)
    single = divider(poly("RT", "VDD", "MID", 400.0), poly("RBOT", "MID", "GND", 715.0))
    assert run_analysis_suite(single, selected=["ac"])["ac"]["dc_op"]["MID"] \
        == pytest.approx(0.7053, abs=2e-4)
    with pytest.raises(ValueError, match="connection"):
        divider(poly("RT", "VDD", "MID", 100.0, segments=2, connection="mesh"),
                poly("RBOT", "MID", "GND", 100.0))


def test_real_instance_overrides_win_over_the_virtuoso_layout():
    from circuitopt.pdk.gpdk045.library import Gpdk045ModelError, load_gpdk045_library

    library = load_gpdk045_library(_real_model_path())
    wrapper, _, _ = library.device_cards("nmos", width_um=0.25, length_um=0.22,
                                         layout="wrapper")
    pinned, _, _ = library.device_cards(
        "nmos", width_um=0.25, length_um=0.22, instance={"sa": "610n", "sb": 6.1e-7})
    assert pinned.instance_parameters["sa"] == pytest.approx(wrapper.instance_parameters["sa"])
    assert pinned.instance_parameters["sd"] == pytest.approx(160e-9)   # still the CDF's
    with pytest.raises(Gpdk045ModelError, match="not a parameter"):
        library.device_cards("nmos", width_um=0.25, length_um=0.22, instance={"spa": 1e-7})


def test_real_instance_overrides_through_the_json_binding():
    _real_model_path()
    from circuitopt.analysis.analysis_dispatch import run_analysis_suite
    from circuitopt.circuit.circuit_loader import circuit_from_dict

    def spec(**kw):
        return circuit_from_dict({
            "name": "diode", "solved": ["G"], "rails": {"VDD": "VDD", "GND": 0.0},
            "devices": [{"name": "M1", "drain": "G", "gate": "G", "source": "GND",
                         "W": 0.25, "L": 0.22}],
            "models": {"M1": {"pdk": "gpdk045", "model": "nmos1v", "section": "tt",
                              "bin": "auto", **kw}},
            "bias": {"VDD": 1.1},
            "resistors": [{"name": "RB", "a": "VDD", "b": "G", "R": 5e5}],
            "outputs": ["G"], "dc_guesses": [{"G": 0.45}],
            "analyses": {"ac": {"freqs": [1e3]}},
        })

    def vg(s):
        return run_analysis_suite(s, selected=["ac"])["ac"]["dc_op"]["G"]

    assert vg(spec(instance={"sa": "610n", "sb": "610n"})) == pytest.approx(
        vg(spec(layout="wrapper")), abs=2e-3)
    assert vg(spec()) - vg(spec(layout="wrapper")) > 0.01


def test_real_invariant_bin_reuse_matches_a_cold_build():
    """Geometry-independent bin parameters are reused across W/L, mismatch and
    overrides; every card must equal the one a library with empty caches builds."""
    from circuitopt.pdk.gpdk045.library import Gpdk045Library

    path = _real_model_path()
    warm = Gpdk045Library(path)
    cases = [
        dict(width_um=1.0, length_um=0.1),
        dict(width_um=2.3, length_um=0.12),            # same bin, new geometry
        dict(width_um=2.3, length_um=0.12, mismatch=(1.0, -0.5)),
        dict(width_um=0.5, length_um=1.5, nf=2),        # another bin
        dict(width_um=2.3, length_um=0.12, corner="ss", temperature_c=-40.0),
        dict(width_um=2.3, length_um=0.12, instance={"sa": 1.0e-6}),
    ]
    for kw in cases:
        warm_card = warm.device_cards("nmos", **kw)[0]
        cold_card = Gpdk045Library(path).device_cards("nmos", **kw)[0]
        assert warm_card.bin_name == cold_card.bin_name
        assert dict(warm_card.model_parameters) == dict(cold_card.model_parameters)
        assert list(warm_card.model_parameters) == list(cold_card.model_parameters)
    assert warm._invariant_values   # the reuse path actually ran
