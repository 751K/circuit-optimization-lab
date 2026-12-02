# R5-B parity surface — `circuitopt_core`

The compiled core (`circuitopt_core`, built by `co-py`) exposes the co-spice
deck parser + elaborator + Spectre readers and the co-pdk PDK compilers (all
five PDKs through one `CompiledPdk.device_card`). Production builds every
device card through it: the one shared Python wrapper
(`circuitopt.pdk.native_device.NativeBsim4Fet`, registered per PDK), the
GPDK045 passives, the TSMC28 oracle macro parameters and the compiled silicon
campaign all call the same `device_card` / `macro_parameters` /
`expand_passive` through `circuitopt.pdk.compiled`. Every entry point
was a 1:1 port of the Python reference implementation (the former
`circuitopt/pdk/*/library.py`, `gpdk045/passives.py` and `circuitopt/spice`
parser/elaborator/expression modules), verified against it bit-for-bit before
that reference was deleted; "the reference" below means that deleted code,
whose behaviour (messages, ordering, CPython arithmetic) the core keeps. All heavy compute runs under `py.detach` (GIL released); Rust errors
map to Python exceptions and never panic across the boundary.

## Exceptions (all `ValueError` subclasses)

| Class | Base | Raised by |
|-------|------|-----------|
| `SpiceExpressionError` | `ValueError` | expression parse/eval |
| `UnknownSymbolError` | `SpiceExpressionError` | missing symbol/function |
| `ParameterCycleError` | `SpiceExpressionError` | lazy-parameter cycle |
| `SpiceSyntaxError` | `ValueError` | malformed deck syntax |
| `SpiceElaborationError` | `ValueError` | section cycle / unknown section / unknown subckt |
| `SpectreModelSyntaxError` | `ValueError` | malformed Spectre model library (`spectre_models`) |
| `SpectreSyntaxError` | `ValueError` | malformed Spectre netlist (`spectre_netlist`) |

PDK-specific model errors (the Python `Freepdk45ModelError` / `Sky130ModelError`
/ `Tsmc28ModelError` / `Tsmc65ModelError` / `Gpdk045ModelError` /
`Gpdk045PassiveError`, themselves `ValueError` subclasses) surface as plain
`ValueError` with the reference's message text. Failures the reference lets
propagate from `circuitopt.spice` (e.g. numericization inside TSMC
elaboration) surface as the matching co-spice class above; an I/O failure while
reading a deck is `OSError`.

## SPICE deck parser + elaborator functions

```python
spice_parse_number(text: str) -> float
spice_logical_lines(text: str, path: str = "<string>")
    -> list[tuple[str, tuple[str, int, int]]]        # (joined line, (path, first, last))
spice_parse_assignments(text: str) -> list[dict]     # {name, expression, formal_parameters}
spice_parse_library(path: str) -> dict               # canonical tree (reads the file, encoding="ascii")
spice_parse_library_text(text: str, path: str = "<string>") -> dict
spice_select_sections(path: str, sections: list[str]) -> list[str]   # ordered, de-duplicated
spice_elaborate(path: str, sections: list[str], overrides: dict | None = None) -> dict
    # {model_name: {"name", "model_type", "parameters": {name: float}}} for section-level .model
spice_elaborate_instance(path, sections, subckt, params=None, overrides=None) -> dict
    # {"models": [{"name","model_type","parameters"}...], "elements": [{"kind","name","parameters"}...]}
```

`overrides` seeds the elaboration root scope (`initial_values`, e.g.
`{"temper": 27.0}`); `params` are subcircuit instance overrides
(`Mapping[str, float | str]`).

### Expression scope, dependency walk and Spectre readers

```python
class SpiceScope:                                   # circuitopt.spice.EvaluationScope
    def __init__(self, values: dict[str, float] | None = None): ...
    def define(self, name, expression); def set_value(self, name, value)
    def define_function(self, name, formals: list[str], expression)
    def resolve_symbol(self, name) -> float
    def evaluate(self, expression) -> float; def evaluate_all(self) -> dict[str, float]
spice_eval(expression: str, values: dict | None = None) -> float
spice_expression_symbols(expression: str) -> frozenset[str] | None   # expression_symbols
spectre_split_assignments(text) -> dict[str, str]                    # spectre_models.split_assignments
spectre_parse_model_library(path) -> dict                            # UTF-8, errors ignored
spectre_parse_model_library_text(text, path="<text>") -> dict
spectre_parse_netlist(text, path=None) -> {"path", "statements"}     # spectre_netlist
spectre_parse_statement(text, line) -> dict
spectre_logical_lines(text) -> list[tuple[int, str]]
spectre_tokenize(line) -> list[str]; spectre_unescape(token) -> str
```

Built-in functions: `abs sqrt exp tanh log log10 int sgn max min selmin pow
pwr agauss` (`log`/`log10` of a non-positive argument is CPython's
`math domain error`). Error messages are the reference's verbatim: a raw
Python arithmetic exception (`float division by zero`, `0.0 cannot be raised
to a negative power`, `(34, 'Result too large')` from a `**` overflow — the C
library's `strerror(ERANGE)`, so `Numerical result out of range` on Linux —,
`math range error`, `math domain error`, `cannot convert float infinity/NaN to
integer`) is wrapped by the innermost lazy parameter that hit it (`failed to
evaluate parameter 'x': ...`, the name as spelled at the reference) or else by
the top-level `evaluate` (`failed to evaluate expression '...': ...`); parse
errors and non-finite results quote with Python `repr` and `str(float)`.
`**`/`pow`/`pwr` follow CPython `float_pow` case-for-case (NaN/inf operands).
`evaluate_all` resolves lazy parameters in definition order (so the first
failure it reports is the reference's) and returns a dict in the reference's
insertion order (seed values, then resolution order). The Spectre trees mirror the `spectre_models` /
`spectre_netlist` dataclasses field-for-field (`SpectreSection.order` as
`("parameters", {..})` / `("include", (path, section))`).

### Canonical tree shape (field names mirror the Python dataclasses 1:1)

```
library    = {"path", "top_level": section, "sections": {name: section}}
section    = {"name", "location", "statements": [statement], "subcircuits": {name: subckt}}
subckt     = {"name", "location", "terminals": [str], "parameters": [assignment], "statements": [statement]}
statement  = {"kind", "location", "text", "name": str|None, "arguments": [str], "parameters": [assignment]}
assignment = {"name", "expression", "formal_parameters": [str]}
location   = (path: str, first_line: int, last_line: int)
```

Sequence fields (`arguments`, `terminals`, `formal_parameters`) are JSON lists;
`sections`/`subcircuits` are dicts keyed by lower-cased name. To compare against
Python, canonicalize its dataclasses with the same shape (tuples → lists,
`SourceLocation` → `(path, first_line, last_line)`).

## PDK compiler

One compiler per PDK; **one** entry point, `device_card`, serves all five.

```python
class circuitopt_core.CompiledPdk:
    def __init__(self, pdk: str, root: str | None = None, *,
                 search_dirs: list[str] | None = None,
                 voltage_dirs: dict[str, str] | None = None): ...
        # pdk: "freepdk45" | "sky130" | "tsmc28" ("tsmc28hpcp") | "tsmc65" ("tsmc65n") | "gpdk045"
    pdk: str                                     # canonical kind (read-only)
    def device_card(self, polarity, *, width_um, length_um, pdk=None, model=None,
                    section=None, bin_selector="auto", nf=1, mult=1, corner=None,
                    temperature_c=27.0, mismatch_v=0.0, mismatch=None,
                    reference_width_um=None, instance_parameters=None, instance=None,
                    layout=None, voltage=None, process=None) -> dict
    def macro_parameters(self, polarity, *, width_um, length_um, nf=1, corner="tt",
                         temperature_c=27.0, instance=None, layout="virtuoso") -> dict  # TSMC28
    def expand_passive(self, model, name, terminals: dict, *, width_um, length_um,
                       mult=1.0, corner="tt", temperature_c=27.0, process=None,
                       mismatch=None) -> dict                                          # GPDK045
    def process_variables(self) -> tuple[str, ...]                                     # GPDK045
    def passive_variables(self) -> tuple[tuple[str, ...], tuple[str, ...]]             # GPDK045

circuitopt_core.pdk_normalize_instance_overrides(values: dict | None, allowed: list[str],
                                                 where: str) -> tuple[tuple[str, float], ...]

# Stateless helpers behind the circuitopt.pdk.<pdk> package functions/constants:
circuitopt_core.pdk_constants(pdk) -> dict      # corners (+ supported_models, voltages,
                                                #  mos_flavours, passive_models)
circuitopt_core.pdk_normalize_corner(pdk, corner=None) -> str
circuitopt_core.pdk_normalize_polarity(pdk, polarity) -> str        # not GPDK045
circuitopt_core.pdk_normalize_model(pdk, model) -> (str, str, str)  # tsmc65 / gpdk045
circuitopt_core.pdk_tsmc65_normalize_voltage(voltage) -> str
circuitopt_core.pdk_gpdk045_normalize_passive(model) -> (str, str)
circuitopt_core.pdk_freepdk45_corner_card_dir(polarity, corner=None) -> str
circuitopt_core.pdk_freepdk45_card_path(root, polarity, corner=None) -> str
circuitopt_core.pdk_sky130_card_filename(polarity, width_um, length_um, corner=None) -> str
```

Paths (the Rust side reads no environment; pass what `circuitopt.toolchain` /
the adapters resolve):

| PDK | configuration | former Python reference (deleted) |
|-----|---------------|------------------|
| freepdk45 | `root=pdk_root()` | `load_freepdk45_library(pol, corner).device_cards(...)` |
| sky130 | `search_dirs=[str(p) for p in sky130_card_dirs()]` (or one card dir as `root`) | `load_sky130_device_cards(pol, ...)` |
| tsmc28 | `root=tsmc28_model_dir()` | `load_tsmc28_core_library().device_cards(pol, ...)` / `.macro_parameters(...)` |
| tsmc65 | `voltage_dirs={"2.5V": tsmc65_model_dir("2.5V"), "3.3V": tsmc65_model_dir("3.3V")}` (`root` = fallback for both) | `load_tsmc65_core_library(voltage=v).device_cards(pol, ...)` |
| gpdk045 | `root=gpdk045_model_dir()` | `load_gpdk045_library().device_cards(pol, ...)`, `load_gpdk045_passives().expand(...)` |

### `device_card` request (keyword arguments of the Python adapters)

| argument | PDKs | meaning (`None` = adapter default) |
|----------|------|------------------------------------|
| `polarity` | all | `nmos`/`pmos` (+ `n`/`nfet`/`p`/`pfet`); FreePDK45 also `nmos_vtl`/`pmos_vtl` (the loaded library's flavour); GPDK045 compares it un-normalized, as the reference |
| `pdk` | all | binding PDK (`freepdk45`, `sky130`, `tsmc28hpcp`, `tsmc65n`, `gpdk045`) |
| `model` | all | binding model; empty/`None` = polarity. TSMC65: bare/`_mac` flavours (`nch_hvt`, `pch_25od33_mac` ...); GPDK045: short / Virtuoso-cell / subckt names |
| `section` | all | `"inherit"` or the corner; default `"inherit"` (FreePDK45/SKY130) or the corner |
| `bin_selector` | all | `"auto"` or the resolved bin/model name (case-insensitive) |
| `width_um`, `length_um`, `nf`, `mult` | all | drawn geometry |
| `corner` | all | per-PDK names + aliases (`nom`); FreePDK45 corner is also the loaded corner |
| `temperature_c` | all | elaboration temperature (TSMC/GPDK045) and the card-key check |
| `mismatch_v` | all but GPDK045 | `delvto` (FreePDK45/SKY130) / `_delvto` macro shift (TSMC) |
| `mismatch` | GPDK045 | `(misa1, misa2)` |
| `reference_width_um` | SKY130 | `extract_w` card-bin width |
| `instance_parameters` | FreePDK45, SKY130 | instance passthrough `{name: float}` |
| `instance` | TSMC28, GPDK045 | explicit overrides `{name: float | SPICE string}` validated against the macro/wrapper parameters |
| `layout` | TSMC28 (`virtuoso`/`macro`), GPDK045 (`virtuoso`/`wrapper`) | instance-geometry generator |
| `voltage` | TSMC65 | `2.5V`/`3.3V` + aliases (`2.5`, `2d5`, ...) |
| `process` | GPDK045 | global process draws (`random1` ...), corner `mc` only |

A field the PDK's Python signature does not have must stay at its default
(else `ValueError: <pdk> device cards do not accept: ...`).

### `device_card` response

```
{
  "pdk": str, "polarity": str, "polarity_sign": +1 | -1, "corner": str, "temperature_c": float,
  "model_name": str,        # FreePDK45 NMOS_VTG...; SKY130 card stem; TSMC/GPDK045 bin name
  "bin_name": str,          # the wrappers' bin_name (FreePDK45/SKY130: == model_name)
  "model_type": "nmos" | "pmos",
  "bsim4_version": float,   # Bsim4ModelCard(version=...): 4.0 FreePDK45, 4.5 others
  "source_version": float,
  "model_parameters": {name: float},     # == the dict Python hands Bsim4ModelCard (post mulu0 fold; level/version kept, the card drops them)
  "instance_parameters": {name: float},  # == the dict Python hands Bsim4InstanceCard (mulu0 removed)
  "card_path": str,         # FreePDK45 card.path, SKY130 str(card.path), TSMC .l / GPDK045 .scs path
  "macro_name": str | None, # TSMC macro / GPDK045 wrapper subckt
  "voltage": str | None,    # TSMC65
  "layout": str | None,     # TSMC28 card.layout / GPDK045
  "instance_overrides": ((name, float), ...),          # TSMC28 card.instance_overrides / GPDK045
  "macro_overrides": ((name, float | str), ...),       # TSMC28 card.macro_overrides
  "bin": {"name","lmin","lmax","wmin","wmax"} | None,  # TSMC28/TSMC65
  "mulu0": float | None, "card_u0": float | None,      # TSMC fold record (pre-fold u0 when non-unity)
}
```

`Bsim4ModelCard(polarity=r["polarity_sign"], parameters=r["model_parameters"],
version=r["bsim4_version"])` and `Bsim4InstanceCard(r["instance_parameters"])`
equal the Python bundle's cards — values *and iteration order*.
`model_parameters` / `instance_parameters` iterate exactly like the
reference's dicts (deck/JSON order, `evaluate_all` resolution order, the
`mulu0` fold and Virtuoso-layout updates in place). The order is observable:
the native BSIM4 host marshals a card in its own order and the vendored setup
is not perfectly order-neutral (a reordered TSMC28 card moved a terminal
current by ~5e-10 relative), so the same order makes the native evaluation
bit-identical too. The compiled silicon campaign sets its handles in this
order as well.

Validation order and messages follow each adapter exactly, including the
`make_bsim4_card_cache_key` checks (finite geometry/temperature/mismatch,
non-empty binding fields, extra-parameter finiteness and duplicates) and the
post-build requested-bin check.

### `macro_parameters` / `expand_passive` / normalizer

`macro_parameters` returns `{name: float}` in application order (layout values,
then overrides), each evaluated in the macro scope; `layout="macro"` with no
`instance` returns `{}` without touching the deck. `expand_passive` returns
`{"model", "subckt", "internal_nodes": [str], "resistors": [(name, a, b, ohm)],
"capacitors": [(name, a, b, farad)]}` (= `ExpandedPassive` fields;
`terminal_resistance`/`total_capacitance` are derived properties).
`pdk_normalize_instance_overrides` is `normalize_instance_overrides(...,
error=ValueError)`. `instance` (and the normalizer's `values`) is read the way
the reference reads it: a falsy argument means no overrides, a truthy
non-`Mapping` raises `... instance overrides must be a mapping of name -> value`,
`str` values are SPICE expressions and every other value goes through Python
`float()` (bool/bytes/numpy pass; a value `float()` rejects raises the
reference's `... instance parameter 'x'=<repr> is not a number` after the name
checks).

### Regression baseline (frozen from the deleted reference)

Before the Python reference was deleted, the exhaustive differential sweep
(per PDK: geometry drawn per model bin — interior points, exact bounds, the
nearest floats inside/outside every bound, 1e-9-relative neighbours, bin
corners —, nf 1/2/3/4/5/8/16/40, mult 1/2/7, every corner and spelling, every
model alias, -40/0/27/85/125 °C, layouts, mismatch/process draws, overrides
incl. SPICE strings and invalid values, numpy scalars, every error path; TSMC28
`macro_parameters`; GPDK045 passives; a 20k-case random-expression fuzz of the
evaluator) matched Rust and Python on every case, bit-for-bit including
parameter order, and a few hundred cards per PDK gave identical native BSIM4
evaluations. Its case list (seed 0) and a SHA-256 digest of the reference's
canonical outcome per case (ordered parameter names + `float.hex` values,
polarity, version, binding metadata; error messages; passive element lists;
expression outcomes) were frozen locally:

```
PDK_ROOT=... python tools/pdk_card_digests.py [--pdk X|spice]
```

re-runs every case through `CompiledPdk` / `SpiceScope` and compares digests.
The baseline (`data/pdk_digests/`, gitignored, D12: hashes plus locally
derived case geometry, never a parameter value) cannot be regenerated — the
reference it came from is gone. Case counts: freepdk45 7500, sky130 8784,
tsmc28 11870 (incl. 3682 `macro_parameters`), tsmc65 11974, gpdk045 25156
(incl. 3640 passives), spice 20000 (32 documented complex-power deviations
frozen from the Rust side). Behaviour tests on the public API
(the per-PDK tests — `tests/test_freepdk45_native.py`, `tests/test_sky130.py`,
`tests/test_tsmc28.py`, `tests/pdk/`, `tests/test_gpdk045.py` — and
`tests/spice/`) cover
error paths, bin edges, layouts, overrides and passive structure without
values.

### Known deviations

- The reference parses TSMC decks when the library object is built, before
  binding validation; here parsing happens at first elaboration, so a corrupt
  deck is reported after (not before) a binding-validation error.
- FreePDK45 non-numeric `.model` parameter errors name the parameter only (no
  expression text, D12).
- A `KeyError` the reference raises raw (a missing GPDK045 `stat` include
  section, a missing `r`/`c`/`w`/`nf` key) surfaces as `ValueError` with the
  quoted key message.
- A negative finite base raised to a fractional power is a *complex* number in
  the reference: it escapes as a raw `TypeError` where a real is needed, or is
  silently swallowed by `==`/`!=`/`!`/`&&`/`||`/`?:` (e.g. `(-1)**0.5 ? 1 : 2`
  evaluates). co-spice has no complex values and raises `SpiceExpressionError`
  (`negative number cannot be raised to a fractional power`) at the `**`. No
  PDK deck reaches it in the sweep; the expression fuzz counts it separately.
- Argument typing at the `CompiledPdk` boundary is stricter than the Python
  duck typing (values are never affected): `nf`/`mult` must be integers
  (`int()` would truncate `2.7`), real-valued arguments must be real numbers
  (`float("1.0")` would parse a string; numpy scalars and `Decimal` pass),
  `instance_parameters`/`process` values must be real numbers, GPDK045
  `mismatch` must be a 2-tuple, `bin_selector` a string, and an explicit
  `None` for `corner`/`section`/`pdk`/`layout` selects the adapter default
  where the reference would stringify it (`'none'`). These raise `TypeError`
  (or succeed) where the reference raised its own `ValueError`/`TypeError`;
  the device wrappers always pass `int`/`float`/`str`.
- PDK model errors surface as plain `ValueError` (not the per-PDK subclass);
  the message is the reference's.
- The GPDK045 geometry-invariant bin-value cache is not reproduced (values are
  identical by construction; every bin expression is evaluated).

Cache (D12): immutable `CompiledPdk` + a process-local, thread-safe in-memory
cache keyed on file path + mtime/size (FreePDK45/SKY130 cards; TSMC28/TSMC65
parsed decks per voltage with elaborated programs per (corner, temperature
[, flavour]); GPDK045 deck with global scopes per (corner, flavour,
temperature, process); GPDK045 passive decks). No card content is persisted.

## Compiled campaign / candidate executor (R5-C)

`CompiledCampaign` holds an immutable circuit template + analysis plan and
evaluates a candidate matrix through a device-build → DC → AC → noise pipeline
entirely under one `py.detach`, with **no per-candidate Python callback**. The
generic batch machinery lives in `co_core::campaign` (single Rayon pool,
adaptive candidate-vs-frequency axis, candidate-index-ordered write-back, atomic
progress + cooperative cancel that never feed a reduction, and the
`bw_from_gain` / `band_rms` metric reductions). Two device families are wired:
the AFE OTFT evaluator (`co_core::otft_campaign`) and the generic silicon BSIM4
evaluator (`co-py/src/silicon_campaign.rs`, families freepdk45 / sky130 /
tsmc28). Eligible dataset, corner, mismatch, and benchmark batches use this
executor through `circuitopt.campaign._campaign_sweep`. The BSIM template is compiled
from generic `CircuitSpec` topology records, not a 5T macro: arbitrary MOS
connectivity, R/C elements, independent sources, all four controlled-source
forms, and augmented MNA branch unknowns are accepted. Eligible analog
`explore()` runs use it as well, including arbitrary candidate bias and a
prepared AC-prefilter/noise-survivor flow. Scalar paths remain the compatibility
reference/fallback; multistable AFE exploration requires a consistent seed.

```python
class circuitopt_core.CompiledCampaign:
    def __init__(self, spec: dict): ...
        # spec = {"family": "afe_otft" | "silicon_bsim4", "template": <template dict>}
    @property
    def family(self) -> str: ...
    def prepare_batch(self, candidates: list[dict], workers: int = 1
                      ) -> PreparedCampaign: ...  # silicon_bsim4
    def evaluate_batch(self, candidates: list[dict], workers: int = 1,
                       analyses: list[str] = ("dc", "ac", "noise")) -> list[dict]

class circuitopt_core.PreparedCampaign:
    @property
    def profile(self) -> dict: ...
    def evaluate_batch(self, indices: list[int] | None = None, workers: int = 1,
                       analyses: list[str] = ("dc", "ac")) -> list[dict]
```

`PreparedCampaign` owns only numeric state: DC operating point, terminal
currents, device G/C linearization embedded in the assembled `lti::System`,
forward gain response, and reduced AC metrics. A later `"noise"` call accepts
an arbitrary candidate-index subset and reuses those values. Native BSIM C
handles are never retained across calls; fresh handles are re-biased at the
saved operating point solely to establish the model state required by
`co_bsim4::noise`.

### Template dict (candidate-invariant; marshalled once from `CompiledTopology`)

Built by `circuitopt.campaign._rust_campaign.AfeOtftCampaign` from
`CompiledTopology(AFE_TOPO, bias)` + the analysis plan. All terminal tokens are
`(kind, ref, value)` triples: **kind 0** = solved-node index (`ref`), **kind 1**
= candidate bias slot (`ref`), and **kind 2** = fixed literal/AC value (`value`).
Only DC symbolic rails use kind 1; AC rail terms retain small-signal ground or
drive semantics.

```
{
  "family": "afe_otft",
  "template": {
    "n_aug": int, "n_nodes": int,
    "consts": [vt, ci, roff, reg, c1, c2, c3, c4, kv, kh, temperature],  # 11 AT4000TG defaults
    "bias_names": ["VDD", "VCM", ...],                  # stable slot order
    "bias_defaults": [40.0, 30.65, ...],                # finite defaults
    "devices": [ (dc_d, dc_g, dc_s, di, si, ac_d, ac_g, ac_s), ... ],    # 8-tuples per device
    #   dc_* / ac_* are (kind, ref, value) tuples; di/si are int KCL rows (-1 = none)
    "ac_caps": [ (a_term, b_term, value), ... ],
    "output_weights": [ (node_index, weight), ... ],   # e.g. (0, 1.0), (1, -1.0)
    "sense": [floats length n_aug],
    "vin_norm": float,
    "freqs": [floats],
    "band": [f_lo, f_hi],
    "gmin": float,
    "dc_tolerances"?: [reltol, vabstol, iabstol],        # default Spectre [1e-3, 1e-6, 1e-12]
    "dc_guesses": [[floats length n_aug], ...],         # topo.dc_guess_vectors(bias)
    "latch_nodes": (idx0, idx1) | None,
  },
}
```

### Candidate dict

```
{
  "devices": [ [w, l, nf, pvt0, mvt0, pbeta0, mbeta0], ... ],  # one row per template device
  "bias": {"VCM": 30.4, ...} | [full slot vector] | absent,     # partial named override or full vector
  "dc_guesses": [[floats length n_aug], ...] | absent,          # guesses for this candidate's bias
  "seed": [floats length n_aug] | absent,                      # optional DC operating-point seed
  "trust_seed_as_op": bool,                                    # default False
}
```

`trust_seed_as_op=True` uses `seed` verbatim as the DC operating point (no
re-solve) — the mode that isolates bit-exact AC/noise parity from DC-root
behaviour. `False` refines the seed (or the template guesses, cold) with the
Rust circuit Newton. A missing `bias` uses `bias_defaults`; a named mapping may
override any subset and is normalized to a full vector before the GIL is
released. Unknown names, wrong vector lengths, non-finite values, and malformed
candidate DC guesses fail explicitly. The Python wrappers generate
`dc_guesses` from `topo.dc_guess_vectors(merged_bias)` whenever a candidate
overrides bias. Random mismatch (`mvt0`/`mbeta0`) is drawn **up front** on
the Python side in candidate/device order (same rule as
`corners.mismatch_corner`) and baked into the candidate, so the detached batch
carries no RNG. `analyses` gates the noise stage (drop `"noise"` for the
AC-only prefilter — `irn_uV` becomes NaN).

### Silicon family (`"silicon_bsim4"`, freepdk45 / sky130 / tsmc28)

Template (built by `circuitopt.campaign._rust_campaign.BsimCampaign` from a loaded
circuit JSON; marshalled once):

```
{
  "pdk": circuitopt_core.CompiledPdk,   # the devices' own compiler (device.compiled_pdk)
  "circuit": CircuitProblem(passive_problem_spec(plan)),  # passive MNA circuit
  "n_aug": int,
  "bias_names": ["VDD", "VCM", "VB", ...],
  "bias_defaults": [floats in matching slot order],
  "dc_devices": [ ([d, g, s, (2, 0, vb)], [di, gi, si, -1]), ... ],  # solve_dc records
  "devices": [ (card_request, polarity_sign, vb, temperature_k, ac_d, ac_g, ac_s), ... ],
      # card_request = device.card_request: the device_card keyword arguments
      # without width_um/length_um/nf/mult/corner/mismatch_v (binding pdk/model/
      # section/bin, temperature_c, extract width, overrides, layout ...)
  "ac_caps"/"ac_resistors"/"ac_vccs"/"ac_vsources"/"ac_vcvs"/"ac_cccs"/"ac_ccvs":
      LtiProblem-shaped element records (drives applied),
  "resistor_noise": [ (a_term, b_term, R_ohms), ... ],          # 4kT/R at shared device temperature
  "output_weights", "sense", "vin_norm", "freqs", "band",
  "dc_guesses": [[floats length n_aug], ...],
  "dc_options": [max_iterations, step_limit, gmin],
      # ac_solver values: [100, max(0.25, rail_span/4), 1e-12]
  "dc_tolerances"?: [reltol, vabstol, iabstol],   # default Spectre [1e-3, 1e-6, 1e-12]
  "latch_nodes": (idx0, idx1) | None,
}
```

Candidate: `{"devices": [[w_um, l_um, nf, mult, delvto], ...], "corner": str,
"bias"?: {name: value} | [full slot vector], "dc_guesses"?: [[...], ...],
"seed"?: [...], "trust_seed_as_op"?: bool}` — the process corner is
per-candidate (the `apply_silicon_corner` semantics: one name stamped on every
device), `delvto` is the per-device mismatch volts (`0.0` mirrors the Python
`mismatch_v=0.0` default). Bias normalization and validation are identical to
the OTFT family; the full vector feeds both passive MNA terms and MOS terminal
resolution during DC and operating-point linearization.

Per-candidate pipeline (each step 1:1 with the frozen path):
`CompiledPdk::device_card` on the device's own `card_request` completed with
the candidate geometry/corner/`delvto` — the very call the scalar wrapper makes,
so the TSMC28 `mulu0 -> u0` fold and the Virtuoso LDE values are shared →
`Bsim4ModelCard`-equivalent normalization (lower-cased keys, `level`/`version`
dropped) → `co_bsim4` `create(polarity, temp_K)` / `set_model*` /
`set_instance*` / `setup` (the `_NativeDevice.__init__` sequence; fresh handles
per candidate, freed on drop) → `transient_engine::solve_dc` (the exact kernel
Python's rust engine calls through `DeviceTransientProblem.solve_dc`) → one
`eval_vp` per device at the op (the raw 4×4 G/C are
`get_terminal_linearization`, and the eval biases the handle for the noise
call — the evaluate-then-noise order `noise_solver` requires) → dense-device
LTI AC + transposed noise solve, per-device `max(Re(z·S·z*), 0)` with the 4×4
total spectral density, resistor `4kT/R`, then `bw_from_gain` / `band_rms`.

### Silicon differential gate

Reference = the frozen Python scalar path itself (`ac_solve` +
`noise_analysis` under the rust engine — the `bench_sweep`
`evaluate_ac`/`evaluate_ac_noise` semantics). BSIM4 evaluation is a pure
function of (card, bias) — there is **no** OTFT-style warm/cold split — so one
seeded gate covers parity directly. Observed on the three 5T OTA examples
(geometry × corner matrices, 21 (candidate, corner) cases): gain worst rel
~4e-16, bandwidth ~2e-15, IRN ~1.7e-16 (the `band_rms` summation ULP), and the
same-seed Rust DC Newton reproduces the Python operating point **bit-for-bit**
(1 iteration from a converged seed). Seeded `delvto` mismatch matches to
~1.4e-16. Byte-identical across workers {1, 2, 8}; zero Python
BSIM4-backend/solver callbacks during the batch.

### Silicon documented deviations

- **SKY130 reference width (`extract_w`) — supported (R5-D).** The frozen loader
  accepts `reference_width_um` (the device wrapper passes `extract_w` / its class
  default), letting the instance `w` differ from the card-stem width.
  The device's `card_request` carries its effective `reference_width_um`
  (`None` = the loader's actual-width branch) into the campaign, so
  `extract_w != W` geometries (the sky130 explore path) route through the
  campaign. Parity was pinned bit-for-bit against the reference loader over
  every bundled geometry with off-reference actual widths (now part of the
  frozen `tools/pdk_card_digests.py` baseline).
- **TSMC28 `mulu0` delivery values.** The exercised core-library bins/corners
  all carry `mulu0 = 1.0`, so end-to-end tsmc28 parity exercises the
  (load-bearing) *pop* arm — an un-popped `mulu0` would fail `set_instance` —
  while the multiply and missing-`u0` arms are pinned by direct `co-pdk` unit
  tests (`apply_mulu0_fold`, exact IEEE product).
- **TSMC28 nmos ff/sf/fs bins.** Some OTA geometries select zero bins in the
  ff/sf/fs sections of this delivery; both sides reject them identically
  (`ValueError` ↔ per-candidate `{ok: False}`), and the parity matrices use
  tt/ss where all bins resolve.

### Result dicts (candidate-index ordered)

```
{"ok": True, "gain_dB", "gain_peak_dB", "bw_Hz", "ugf_Hz",
 "irn_uV", "orn_V", "latch_dV",
 "dc_op": [floats length n_aug], "dc_iterations": int, "dc_from_seed": bool,
 "terminal_currents": [[Id, Ig, Is, Ib], ...],
 "ich": [floats, one per template device]}
# or, for a candidate that could not be evaluated:
{"ok": False, "error": str}          # a bad candidate never sinks the batch
```

`gain_dB` is the low-frequency gain (gain at the lowest analysis frequency, ==
`ac_solver.Av_dc_dB` = `20*log10(max(Av_dc, 1e-9))`), `ugf_Hz` is the first
descending unity crossing, and `orn_V` is output RMS noise over the template
band. `ich` is each silicon device's DC
channel current (`|drain terminal current|`, == the Python device get_ss_params
`Ich = abs(terminal_currents[0])`). `terminal_currents` carries the complete
four-terminal operating-point current for exact topology source-power reduction;
power is never reconstructed from `ich`. The OTFT family reports equivalent
drain/source terminal currents and an empty diagnostic-only `ich` vector.

### Differential gate (parity vs the frozen Python scalar path)

The semantically-correct reference is a **cold-consistent** Python evaluation:
fresh (cold) `PMOS_TFT` small-signal params at the shared DC op → the same
`circuitopt_core.LtiProblem` → the same `bw_from_gain` / `band_rms` reductions
(under the rust device engine, which dispatches to the identical `otft` kernels
the campaign uses). Against it the campaign is **bit-for-bit**: gain/bandwidth
worst rel ~1e-15 across sizes × {typical, slow, fast}, IRN ~2e-16 (the
`band_rms` naive-sum-vs-numpy-`np.sum` ULP), DC operating point bit-for-bit when
seeded, and byte-identical across worker counts {1, 2, 8}. Seeded mismatch
samples match the same reference to ~1e-15.

Cache/threads: one Rayon pool per `evaluate_batch`, sized to `workers`; the
frequency-level `lti` par-iter runs on that same pool (no nesting, no second
pool). No PDK/device text or numeric values cross the boundary beyond the
marshalled template the caller already owns (D12).

### Documented deviations

- **`band_rms` summation.** The trapezoid integral accumulates sequentially;
  NumPy's `np.trapezoid` reduces through `np.sum` (8-way unrolled + pairwise).
  The two agree to a relative error well inside `1e-12` (observed ~2e-16 on the
  IRN), not bit-for-bit.
- **AFE OTFT internal-node operating point is seed-path-dependent (flagged).**
  The device's internal 2-node Newton (`PMOS_TFT._solve_internal`) stops at
  `tol=1e-12`, so its `(Vs1, Vd1)` — and the `gm`/`gds` derived from it — depend
  on the Newton seed. The frozen `ac_solver`/`corners.metrics` path warm-starts
  this solve from a per-instance cache; a cold evaluation of the *same* model
  (e.g. `noise_solver.device_psd`, or a fresh instance) lands on an equally
  valid but different point. Python's own warm-vs-cold `gm`/`gds` disagree by up
  to ~6e-8 for the locked AFE design. The campaign is deterministically
  **cold-seed-consistent**, so it reproduces the cold reference bit-for-bit but
  agrees with the warm `corners.metrics` path only to that inherent ~1e-8 floor.
  This is a property of the frozen model, not a port error; wiring `metrics` to
  the campaign (R5-D) would standardise the whole stack on the cold path.
- **Circuit-level DC root.** The campaign's Rust circuit Newton (numeric
  Jacobian + backtracking) is not a bit-for-bit reproduction of the scipy
  `fsolve` (MINPACK hybrd) guard cascade in `ac_solver`. When seeded from a
  converged Python DC op it reproduces that op bit-for-bit (0 iterations); the
  cold multi-guess path can select a different physical branch on multistable
  points and is not exercised by the parity gate (which seeds from the Python
  reference). No silent root substitution occurs — a non-converging candidate is
  flagged `{"ok": False}`.
