# TSMC28HPC+ Native Adapter

[English](tsmc28hpcp.md) | [中文说明](tsmc28hpcp_zh.md)

> **Status: maintained adapter guide.** Scope is the documented 0.9 V core MOS
> wrappers and the analysis paths listed below, not the complete iPDK.

The `tsmc28hpcp` binding evaluates a locally installed, licensed TSMC 28HPC+
model deck inside circuitopt. The default `tsmc28hpcp.nmos` and
`tsmc28hpcp.pmos` model types do not launch ngspice: circuitopt parses the
HSPICE library closure, resolves the foundry MOS macros and bins, and evaluates
the resulting BSIM4.5 models through its bundled native compact-model backend.

The adapter targets the 0.9 V core `nch_mac` and `pch_mac` wrappers in the 1d8
HSPICE model deck. Foundry files remain local and must not be committed.

## Model Entry

The portable project-local entry point is:

```text
PDK/tsmc28hpcp/models/hspice/cln28hpcp_1d8_elk_v1d0_2p2.l
```

Only this main model file is required for the current core-device adapter; the
complete iPDK delivery does not need to be copied into the repository. The
licensed `models/` payload is ignored by Git.

External installations can use:

```bash
export TSMC28_MODEL_DIR=/path/to/models/hspice
# or
export TSMC28_PDK_ROOT=/path/to/iPDK_delivery
```

Resolution order is `TSMC28_MODEL_DIR`, `TSMC28_PDK_ROOT`, the project-local
entry, then `PDK_ROOT/tsmc28hpcp`. No machine-specific absolute path is stored
in circuit JSON or Python source.

The vendored Berkeley BSIM4.5 device source is compiled into the
`circuitopt_core` extension at build time (the `co-bsim4` Rust crate drives the
build), not on first use at runtime. Installing a released `circuitopt-core`
wheel needs no compiler at all; building it from a source checkout needs a Rust
toolchain (rustup) and a C compiler once, via `maturin develop --release -m
rust/crates/co-py/Cargo.toml`. ngspice is not required for normal simulation.

## Device Binding

```json
{
  "devices": [
    {"name": "MN", "drain": "OUT", "gate": "IN", "source": "GND", "W": 1.0, "L": 0.03},
    {"name": "MP", "drain": "OUT", "gate": "IN", "source": "VDD", "W": 2.0, "L": 0.03}
  ],
  "models": {
    "MN": {"pdk": "tsmc28hpcp", "model": "nmos",
           "section": "inherit", "bin": "auto"},
    "MP": {"pdk": "tsmc28hpcp", "model": "pmos",
           "section": "inherit", "bin": "auto", "vb": 0.9}
  },
  "bias": {"VDD": 0.9}
}
```

Geometry is in micrometres. `NF` is passed through the foundry macro rather
than approximated by scaling a one-finger result. PMOS bulk should normally be
set explicitly to the 0.9 V core rail.

Supported corners are `tt`, `ss`, `ff`, `sf`, and `fs`; `nom` aliases `tt`.
`temperature` is expressed in kelvin. Per-instance threshold mismatch is
forwarded through the macro `_delvto` parameter.

### Layout-dependent parameters (`instance`)

With `"layout": "macro"` the macro's own defaults apply: `sa = saref`,
`sb = sbref`, `spa`, `sap`, `spba` ... at their reference values, and
`sca = scb = scc = 0`. That is a device with no LOD or layout-dependent shift. A Virtuoso schematic
of the TSMC N28 PDK netlists layout-derived values instead, for example for
`nch_mac l=30n w=500n nf=1`:

```
sd=100n ad=3.75e-14 as=3.75e-14 pd=1.15u ps=1.15u nrd=0.662935 nrs=0.662935
sa=75.0n sb=75.0n sa1=75.0n ... spa=100n ... sap=91.9776n sapb=114.444n
spba=115.715n spba1=117.043n dfm_flag=0 spmt=1.11111e+15 ...
```

`"layout": "virtuoso"`, the default, generates these values the way the CDF
does, for any W, L and `nf`. `"layout": "macro"` keeps the macro's defaults and
is what the model report uses. The ngspice oracle honours the same `layout` and
`instance` settings: it writes the generated values onto its instance lines (and
into its characterisation decks), so both engines describe the same device. The
Rust campaign engine regenerates the layout at every candidate geometry, so
size sweeps, corners and Monte Carlo use the same values as the scalar path.
The
rules were reverse-engineered from TSMC N28 HPC+ schematic netlists: the LDE
terms from core and ulvt `nch_mac`/`pch_mac` at L = 30 nm with nf = 1 to 40, the
areas and perimeters also from L = 1 µm and nf up to 220:

- Fingers sit at `sa0 + i·(sd + L)` from the diffusion edge, with `sa0 = 75 nm`
  and `sd = 100 nm`.
- Each of `sa`, `sa1`, `sa2`, `sa3`, `sa4` is the distance at which the
  macro's own stress kernel for that term equals the kernel's mean over the
  fingers (`inv_sa`, `inv_sa1` ... and the `1/(s·scale + 1 nm)` of `sap`).
  For `sa` this is BSIM4's multi-finger average; `sb_k = sa_k`.
- `spa`, `sap`, `spba`, `spba1` follow from the macro's own expressions. The
  CDF writes `sapb` with `spbvar − spavar + 1 nm`, which the adapter reproduces.
- `spmt = spmb = 1e15/0.9`, `spomt = spomb = 0` and `spomt1`/`spomb1` are the
  CDF's "no metal nearby" values.
- Areas and perimeters are whole diffusion rectangles (`75 nm` outer, `100 nm`
  inner). With an even `nf` the source owns both outer diffusions.

Against 20 netlisted instances, every value agrees to the netlist's 6
significant digits, and the drain current matches the card built from the
netlisted values to 3e-7. Not reproduced:

- `nrd`/`nrs`: the CDF folds in a contact term that the samples do not pin
  down, so the macro default is kept. On a 500 nm single-finger NMOS that is a
  0.6 % (0.45 V) to 1.2 % (0.9 V) current difference; pass the netlisted
  value through `instance` if it matters.
- Some large instances in those netlists carried no LDE parameters at all
  (only `sd`, areas and perimeters). For them use `"layout": "macro"` with
  `"instance": {"sd": "100n", ...}`.
- The LDE terms were only sampled at L = 30 nm; other lengths rely on the
  kernels' own L dependence.

Or copy them into the binding to reproduce one instance exactly:

```json
"MN": {"pdk": "tsmc28hpcp", "model": "nmos", "section": "inherit", "bin": "auto",
       "instance": {"sd": "100n", "sa": "75.0n", "sb": "75.0n", "spa": "100n",
                    "sap": "91.9776n", "...": "..."}}
```

Values are numbers or SPICE number strings. Names must be parameters of the
macro, so a typo fails. `w`, `l`, `nf` and `multi` stay on `W`/`L`/`NF`/`mult`.
For the instance above the netlisted values lower the current at
Vgs = Vds = 0.45 V by 19 % (about +19 mV of Vgs). The values depend on W and
`nf`, so copy them for each geometry. The netlist did not pass `sca`/`sodx`,
so Spectre also used the macro defaults for those.

## Analysis Coverage

The native path supports:

- nonlinear DC and four-terminal operating-point currents;
- full four-terminal conductance and charge linearization for AC and PAC;
- correlated four-terminal white and flicker noise for noise and PNoise;
- charge-conserving backward-Euler and Gear2 transient integration;
- PSS shooting with an analytic full-terminal monodromy;
- PAC harmonic conversion and PNoise cyclostationary folding.

PNoise retains the terminal covariance matrix and extracts the foundry deck's
flicker exponent instead of assuming every device follows exactly `1/f`.

ngspice remains available only as an independent oracle. Bind every MOS to
`tsmc28hpcp_ngspice.nmos` / `tsmc28hpcp_ngspice.pmos`, or use the helpers in
`circuitopt.oracle.ngspice_ac`, when an explicit comparison against ngspice is wanted.
Set `NGSPICE_BIN` only for that oracle path.

The oracle deck defines `.func pwr(x,y)` as HSPICE does, `sign(x)*|x|^y`.
ngspice's built-in parameter `pwr()` drops the sign, even with
`ngbehavior=hsa`, and `pch_mac` feeds a negative base into it in an LOD stress
term (`steta002*pwr(kstress_vth002,1)`). Without the override a Virtuoso-layout
PMOS gets a 12 % higher `eta0` in ngspice, about 4 mV of DC shift on a 2 µm /
50 nm device. With it, native and ngspice agree to within 0.01 mV on NMOS and
PMOS, from 1 to 4 fingers, for both layouts.

This adapter covers circuit simulation and optimization. Cadence library setup,
layout, DRC/LVS, extraction, reliability checks, and tapeout sign-off remain
responsibilities of the official installed iPDK and approved foundry tools.

## Five-Transistor OTA Verification

The compact benchmark contains exactly five MOS devices and no ADC/CDAC logic:

```bash
python experiments/tsmc28_5t_ota_compare.py \
  --output /tmp/tsmc28_5t_compare.json
pytest -q tests/test_tsmc28_5t_ota.py
```

The comparison runs the same TSMC28 5T OTA through the native backend and the
explicit ngspice oracle. It checks device `Id/gm/gds`, differential AC, output
noise integrated from 1 kHz to 10 GHz, and a 2 mV differential input-step
transient. The report contains fixed pass thresholds and a top-level `passed`
flag.

The model remains subject to the user's foundry agreement/NDA. Keeping it in an
ignored local directory prevents accidental Git publication; it does not alter
the licensing terms.
