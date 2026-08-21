# TSMC65N Native Adapter

[English](tsmc65n.md) | [中文说明](tsmc65n_zh.md)

The `tsmc65n` binding evaluates a locally installed, licensed TSMC 65 nm
low-power model deck inside CircuitOpt. The default `tsmc65n.nmos` and
`tsmc65n.pmos` model types do not launch ngspice: CircuitOpt parses the HSPICE
library, resolves the selected macro/bin, and evaluates the resulting BSIM4.5
model through the bundled native compact-model backend.

## Local Model Files

The extracted model payload should stay outside Git. The project-local layout is:

```text
PDK/tsmc65n/models/online/2.5V/hspice/crn65lp_2d5_lk_v1d7.l
PDK/tsmc65n/models/online/3.3V/hspice/crn65lp_3d3_lk_v1d5.l
```

Resolution order is:

1. `TSMC65_MODEL_DIR`
2. `TSMC65_PDK_ROOT`
3. project-local `PDK/tsmc65n`
4. `PDK_ROOT/tsmc65n`

## JSON Binding

```json
{
  "models": {
    "MN": {"pdk": "tsmc65n", "model": "nmos",
           "section": "inherit", "bin": "auto", "voltage": "2.5V"},
    "MP": {"pdk": "tsmc65n", "model": "pmos",
           "section": "inherit", "bin": "auto", "voltage": "2.5V", "vb": 2.5}
  }
}
```

`voltage` selects the 2.5 V or 3.3 V deck family. Geometry is in micrometres.
Corners are `tt`, `ss`, `ff`, `sf`, and `fs`; `nom` aliases `tt`.

### Threshold and oxide flavours

`model` accepts more than a polarity. A circuit imported from a Cadence netlist
names the foundry model the design actually used, and that name is honoured:

```json
{"pdk": "tsmc65n", "model": "nch_hvt",
 "section": "inherit", "bin": "auto", "voltage": "2.5V"}
```

| `model` | device |
| --- | --- |
| `nmos` / `pmos` | standard-Vt core (`nch_mac` / `pch_mac`) |
| `nch_hvt` / `pch_hvt` | high-Vt core |
| `nch_lvt` / `pch_lvt` | low-Vt core |
| `nch_mlvt` / `pch_mlvt` | mid-low-Vt core |
| `nch_18`, `nch_25`, `nch_33` (and `pch_`) | 1.8 V / 2.5 V / 3.3 V I/O |
| `nch_25od33`, `nch_25ud18` (and `pch_`) | over-/under-driven I/O |

Each name also accepts its `_mac` spelling (`nch_hvt_mac`), and both resolve to
the same macro subcircuit — the wrapper TSMC supports for circuit use. Note the
consequence: a device the netlist wrote as the bare `nch_hvt` model card is
simulated through `nch_hvt_mac`, which is the foundry's intended usage but is
not bit-identical to Spectre instantiating the bare card.

An I/O flavour needs I/O geometry. `nch_25` has no 60 nm bin, so a request for
one fails with `selects 0 bins` rather than quietly falling back to a core
device; use a length the flavour actually bins (0.28 µm and up for 2.5 V).

Run the smoke example with:

```bash
circuit-opt run examples/tsmc65n_inverter.json --analysis transient
```

## Scope

The adapter is meant for local simulation and optimization experiments. It does
not replace the official TSMC flow, schematic/layout libraries, reliability or
statistical sign-off, extraction, DRC, LVS, or foundry-approved tapeout checks.
