# GPDK045 Native Adapter

[English](gpdk045.md) | [中文说明](gpdk045_zh.md)

The `gpdk045` binding evaluates the Cadence Generic PDK 45 nm (GPDK045 v6.0)
Spectre MOS deck inside CircuitOpt. It does not launch Spectre or ngspice:
CircuitOpt parses `gpdk045_mos.scs`, evaluates the corner section, the device
wrapper's parameters and the selected geometry bin, and runs the resulting BSIM4
card through the bundled native compact-model backend.

GPDK045 is distributed with Cadence software licences. Keep the delivery outside
Git; the adapter only reads it.

## Local Model Files

Resolution order for the directory that holds `gpdk045_mos.scs`:

1. `GPDK045_MODEL_DIR`
2. `GPDK045_PDK_ROOT` (the delivery root, its `models/spectre`, or a directory
   containing the delivery)
3. project-local `PDK/gpdk045` (ignored by Git; a symbolic link to the delivery
   works)
4. `PDK_ROOT/gpdk045`

```bash
ln -s /path/to/gpdk045_v_6_0 PDK/gpdk045
```

## JSON Binding

```json
{
  "models": {
    "M1": {"pdk": "gpdk045", "model": "nmos1v",
           "section": "tt", "bin": "auto"},
    "M2": {"pdk": "gpdk045", "model": "pmos1v",
           "section": "tt", "bin": "auto", "vb": 1.1}
  }
}
```

Geometry is in micrometres (drawn `W`, `L`; `NF` is the finger count). The core
devices are 1.1 V. Corners are `tt`, `ff`, `ss`, `fs`, `sf` (`nom` aliases `tt`)
and `mc` for statistical runs; `"section": "inherit"` lets `--corner` choose.
Temperature is the `temperature` key in kelvin (default 300.15 K).

### Instance geometry (`layout`)

The deck's wrappers default to `sa = sb = 0.61 µm`, which equals the cards'
`saref`, so they carry no length-of-diffusion (LOD) stress. A Virtuoso
schematic does not use those defaults: the `nmos1v`/`pmos1v` CDF netlists its
own `sa sb sd as ad ps pd nrs nrd`. `layout` picks which one the adapter uses:

| `layout` | `sa = sb` / `sd` | Use it for |
| --- | --- | --- |
| `virtuoso` (default) | 140 / 160 nm (1.8 V devices 150 / 180 nm) | matching a Virtuoso/Spectre run |
| `wrapper` | 610 / 80 nm (deck defaults) | the model report's targets |

With `virtuoso`, `as = w·sa` and `ps = 2·(w+sa)` for one finger, as on the
reference manual's datasheets. With several fingers the inner diffusions are
`sd` long, and for an even finger count the source takes both outer diffusions.
The stress matters for narrow devices. Against Spectre on a Virtuoso
schematic (tt, 27 °C):

| Measurement | Spectre | `virtuoso` | `wrapper` |
| --- | --- | --- | --- |
| Vgs of a 0.25/0.22 µm NMOS diode at 1.148 µA | 0.467 V | 0.467 V | 0.448 V |
| Current ratio, 6-finger copy at Vds = 0.7 V | 9.13 | 9.17 | 7.34 |

`instance` overrides single wrapper parameters on top of either layout, e.g.
values copied from a netlist: `"instance": {"sa": "200n", "sb": "200n"}`.
Names must be wrapper parameters; `w`, `l`, `nf` and `multi` stay on the binding.

The model report's Idsat targets are reproduced only with `wrapper`; with
`virtuoso` the same devices shift by −22 % to +7 %. The report therefore
carries no LOD stress.

### Device names

`model` accepts the short name, the Virtuoso library cell name, or the Spectre
wrapper name; all three resolve to the same device:

| Short | Virtuoso cell | Spectre wrapper | Device |
| --- | --- | --- | --- |
| `nmos` / `pmos` | `nmos1v` / `pmos1v` | `g45n1svt` / `g45p1svt` | 1.1 V standard Vt |
| `nmos_hvt` / `pmos_hvt` | `nmos1v_hvt` / `pmos1v_hvt` | `g45n1hvt` / `g45p1hvt` | 1.1 V high Vt |
| `nmos_lvt` / `pmos_lvt` | `nmos1v_lvt` / `pmos1v_lvt` | `g45n1lvt` / `g45p1lvt` | 1.1 V low Vt |
| `nmos_na` | `nmos1v_nat` | `g45n1nvt` | 1.1 V native NMOS |
| `nmos_18` / `pmos_18` | `nmos2v` / `pmos2v` | `g45n2svt` / `g45p2svt` | 1.8 V thick oxide |
| `nmos_na18` | `nmos2v_nat` | `g45n2nvt` | 1.8 V native NMOS |

A geometry outside a flavour's binned range fails with `selects 0 bins` rather
than falling back to another bin.

## Statistics (Python API)

The deck's statistics are exposed on the device constructors
(`Gpdk045NativeNfet` / `Gpdk045NativePfet`); drawing the random numbers is left
to the caller.

- `mismatch=(z1, z2)`: the two per-instance standard-normal draws the wrapper
  calls `misa1`/`misa2`. The wrapper scales them by
  `1/sqrt(m*nf*L*W)` (Pelgrom) into Vth, L, W and tox shifts. For the
  standard-Vt NMOS, one unit of `misa1` on a 1 µm² device shifts Vth by about
  0.43 mV (0.001364 × 0.314 V).
- `process={"random1": ..., "random24": ...}` with `corner="mc"`: the global
  process draws the `mc*` sections fold into the corner deltas. Every device of
  one Monte Carlo sample must receive the same `process` mapping.

```python
from circuitopt.pdk.gpdk045 import Gpdk045NativeNfet

dev = Gpdk045NativeNfet(2.0, 0.1, corner="mc",          # W, L in µm; model nmos1v
                        process={"random1": 0.8}, mismatch=(-1.2, 0.4))
dev.model_card, dev.instance_card   # the BSIM4 cards the native backend evaluates
dev.bin_name, dev.card_path         # selected bin and source deck
```

## Resistors and MIM Capacitor

`resistors` and `capacitors` entries may name a GPDK045 cell instead of a value.
The loader expands the cell into the deck's own R/C network at load time:

```json
"resistors": [
  {"name": "RB", "a": "VBP", "b": "GND", "pdk": "gpdk045", "model": "resnsppoly",
   "w": 1.0, "l": 100.0, "body": "GND", "section": "tt"}
],
"capacitors": [
  {"name": "CC", "a": "OUT", "b": "GND", "pdk": "gpdk045", "model": "mimcap",
   "w": 10.0, "l": 10.0, "body": "GND", "section": "tt"}
]
```

- `model` is the Virtuoso cell: `resnsppoly`, `resnsnpoly`, `ressppoly`,
  `ressnpoly` (and their `_2` two-pin cells), `resm1` ... `resm11`, `mimcap`.
  Three-terminal cells need `body`. `w`/`l` are micrometres; `mult` puts copies
  in parallel; `temperature` is kelvin (default 300.15).
- Resistors also take `segments` and `connection` (`series`, the default, or
  `parallel`), matching the Virtuoso CDF's Segments and Segment Connection.
  As in the Virtuoso pcell, each segment is a whole cell with its own end
  resistances: `"l": 100, "segments": 7` is seven 100 µm resistors in series,
  joined at nodes `<name>.j1` ... `<name>.j6`, with the segments' internal
  nodes under `<name>.s1.` ... A single `l = 700` resistor has one pair of
  ends instead of seven, so for a 0.4 µm `resnsppoly` it reads about 0.2 %
  lower (one end pair ≈ 433 Ω).
- A high-resistance poly resistor (`resnsppoly`) becomes two contact
  resistances, four body segments and five capacitors to `body`; the MIM
  capacitor becomes its main capacitor, two series resistances and the
  bottom-plate capacitance to `body`. Internal nodes are named `<name>.<node>`,
  added to `solved`, and seeded halfway between the terminals in `dc_guesses`.
- `section` must be explicit (`tt`, `ff`, `ss`, `fs`, `sf`, `mc`): passives are
  expanded once, at load time, so `inherit` is rejected and `run --corner X`
  fails if a passive's section is not `X`. As in `gpdk045.scs`, the `fs` and
  `sf` corners use the slow passive sections.
- `spec.passives` reports each cell's subcircuit, end-to-end resistance and
  parasitic capacitance.
- The Python API `circuitopt.pdk.gpdk045.expand_passive(model, name, terminals,
  width_um=..., length_um=..., ...)` returns the same expansion and also takes
  `process` (with `corner="mc"`) and `mismatch` (`mimfactor_b_mis` for the MIM
  capacitor).

Diffusion and n-well resistors (`ressndiff`, `resnwsti`, ...) contain
bias-dependent junction diodes to the body and are not supported; binding one
fails with a message saying so.

## Validation

- Idsat (Vgs = Vds = 1.1 V, 25 °C) agrees with the targets in
  `gpdk045_PDK_Model_Report.pdf` (tables 2.5 and 2.7) within +0.2 % to +1.4 %
  at all five corners and the four reported geometries, NMOS and PMOS
  (`layout="wrapper"`).
- Constant-current Vth (Icon = 1e-8 A × W/L, Vds = 0.05 V) agrees within 5 mV for
  the 0.12/0.04, 10/0.04 and 0.12/10 µm geometries. For 10/10 µm the report's
  value matches the model's own `vth` output (0.359 V vs 0.36 V) rather than the
  constant-current reading, so the report is not consistent about its extraction
  method there.
- The same flat cards run in ngspice's BSIM4 reproduce a common-source
  amplifier's operating point, gain, and −3 dB bandwidth (tested in
  `tests/test_gpdk045.py`), and a 1 MHz transient within 10 µV.

- Against Spectre on a Virtuoso schematic, a narrow NMOS diode and a 6-finger
  mirror agree within 1 mV and 0.5 % with `layout="virtuoso"` (table above;
  `tests/test_gpdk045.py`).

The Spectre comparison is so far a single bias point on a single geometry.
Compare a wider sweep before relying on second-order effects.

## Dropped Spectre-Only Keys

`minr`, `mbewl`, `mvtwl` and `mismatchmod` are not in the Berkeley BSIM4
parameter table and are dropped. This does not change results: every card sets
`mismatchmod=0`, which switches off Spectre's built-in mismatch model and with it
the only use of `mbewl`/`mvtwl`, and `minr` is a numerical floor. The adapter
refuses a card that sets `mismatchmod` to anything else.

## Known Approximations

- The cards declare BSIM4 `version=4.3`; they are evaluated with the bundled
  BSIM4.5 equations. The cards also set `wpemod=1`, but the well-proximity
  effect only exists from BSIM4.5 on, so the adapter forces `wpemod=0`. That
  agrees with Spectre: the comparison above matches to 1 mV without WPE, and
  the CDF's `sca`/`scb`/`scc` values would move Vth by hundreds of mV under the
  4.5 equations.
- Multi-finger areas and perimeters follow the reference manual's description,
  not the CDF callback's code, which ships compiled. They only set the junction
  capacitances.
- The wrapper's poly gate resistor (`xrg`, about 15 Ω/sq) is not modelled, so its
  thermal noise and the RC it forms with the gate capacitance are missing. For a
  1 µm × 45 nm device it is about 110 Ω.
- Passives are evaluated at zero bias: the resistors' voltage coefficients
  (`v(a,b)` terms) are dropped. For the poly resistors this moves R by less than
  0.2 %. The MIM capacitor's few-pH series inductors are treated as shorts.
- In the deck's `mc` section the poly resistors' width bias is written as
  `dxw × draw`, so the Monte Carlo nominal (all draws 0) is about 3 % below
  `tt` for `resnsppoly`. The adapter reproduces the deck; it does not correct it.
- Diodes, bipolar devices, varactors, inductors and the diffusion/n-well
  resistors are not bound.
- `circuitopt.spice.spectre_import` (netlist import) still binds only TSMC65N
  masters.
