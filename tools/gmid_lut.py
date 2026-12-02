"""Build gm/ID design lookup tables for a native-BSIM4 PDK.

For each polarity and channel length, sweeps |Vgs| at fixed |Vds| (Vsb = 0) on a
W = 1 um device and records the width-normalised quantities a gm/ID design needs:

    gm/ID [1/V], ID/W [uA/um], gm/gds [V/V], fT = gm/(2*pi*Cgg) [Hz]

Writes ``<out>/gmid_lut.npz``, ``<out>/gmid_lut.csv`` and ``<out>/gmid_curves.png``.

Example::

    python tools/gmid_lut.py --pdk gpdk045 --corner tt --temp 27 --vds 0.55 \
        --lengths 0.045 0.09 0.18 0.36 0.72 --out results/gpdk045_gmid
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from circuitopt.circuit.device_model import create_device

# Ordinal blue ramp (light -> dark = short -> long L), validated for a light surface.
_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
_INK, _MUTED, _GRID = "#2b2b29", "#6b6a66", "#e7e5e0"


def sweep(pdk: str, polarity: str, length_um: float, *, vdd: float, vds: float,
          corner: str, temp_c: float, points: int = 221) -> dict[str, np.ndarray]:
    kwargs = {"corner": corner, "temperature": temp_c + 273.15}
    if polarity == "pmos":
        kwargs["vb"] = vdd
    device = create_device(f"{pdk}.{polarity}", W=1.0, L=length_um, NF=1, **kwargs)
    vgs = np.linspace(0.05, vdd, points)
    rows = {key: [] for key in ("vgs", "id", "gm", "gds", "cgg")}
    for v in vgs:
        if polarity == "nmos":
            vs, vd, vg = 0.0, vds, v
        else:
            vs, vd, vg = vdd, vdd - vds, vdd - v
        conductance, capacitance = device.get_terminal_linearization(vs, vd, vg)
        current = abs(float(device.get_terminal_currents(vs, vd, vg)[0]))
        rows["vgs"].append(v)
        rows["id"].append(current)
        rows["gm"].append(abs(float(conductance[0, 1])))
        rows["gds"].append(abs(float(conductance[0, 0])))
        rows["cgg"].append(abs(float(capacitance[1, 1])))
    data = {key: np.asarray(value) for key, value in rows.items()}
    data["gm_id"] = data["gm"] / data["id"]
    data["id_w"] = data["id"] / 1.0 * 1e6          # uA per um of width
    data["gm_gds"] = data["gm"] / data["gds"]
    data["ft"] = data["gm"] / (2 * np.pi * data["cgg"])
    return data


def plot(tables, lengths, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("id_w", "ID/W [µA/µm]", True), ("gm_gds", "Intrinsic gain gm/gds [V/V]", False),
              ("ft", "fT [GHz]", True)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), constrained_layout=True)
    fig.patch.set_facecolor("#fcfcfb")
    for row, polarity in enumerate(("nmos", "pmos")):
        for col, (key, label, logy) in enumerate(panels):
            ax = axes[row, col]
            ax.set_facecolor("#fcfcfb")
            for index, length in enumerate(lengths):
                data = tables[(polarity, length)]
                # Below the gm/ID peak, leakage (gate/junction) rather than the
                # channel sets ID, and the curve folds back on itself.
                peak = int(np.argmax(data["gm_id"]))
                mask = (np.arange(len(data["gm_id"])) >= peak) & (data["gm_id"] > 2)
                y = data[key][mask] / (1e9 if key == "ft" else 1.0)
                ax.plot(data["gm_id"][mask], y, color=_RAMP[index], lw=2,
                        label=f"L = {length * 1e3:.0f} nm")
            if logy:
                ax.set_yscale("log")
            ax.set_xlim(2, 30)
            ax.grid(True, which="major", color=_GRID, lw=0.8)
            ax.grid(True, which="minor", color=_GRID, lw=0.4, alpha=0.6)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color(_MUTED)
            ax.tick_params(colors=_MUTED, labelsize=9)
            ax.set_xlabel("gm/ID [1/V]", color=_INK, fontsize=10)
            ax.set_ylabel(label, color=_INK, fontsize=10)
            ax.set_title(f"{polarity.upper()} — {label.split(' [')[0]}", color=_INK,
                         fontsize=11, loc="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha="left", color=_INK, fontsize=12)
    fig.legend(handles, labels, loc="outside lower center", ncol=len(lengths),
               frameon=False, fontsize=10, labelcolor=_INK)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdk", default="gpdk045")
    parser.add_argument("--corner", default="tt")
    parser.add_argument("--temp", type=float, default=27.0, help="Celsius")
    parser.add_argument("--vdd", type=float, default=1.1)
    parser.add_argument("--vds", type=float, default=0.55, help="|Vds| of the sweep")
    parser.add_argument("--lengths", type=float, nargs="+",
                        default=[0.045, 0.09, 0.18, 0.36, 0.72], help="micrometres")
    parser.add_argument("--out", default="results/gmid_lut")
    args = parser.parse_args(argv)
    if len(args.lengths) > len(_RAMP):
        parser.error(f"at most {len(_RAMP)} lengths per plot")

    import circuitopt  # noqa: F401  (registers the PDK adapters)

    os.makedirs(args.out, exist_ok=True)
    tables = {}
    for polarity in ("nmos", "pmos"):
        for length in args.lengths:
            tables[(polarity, length)] = sweep(
                args.pdk, polarity, length, vdd=args.vdd, vds=args.vds,
                corner=args.corner, temp_c=args.temp)

    np.savez(os.path.join(args.out, "gmid_lut.npz"),
             **{f"{p}_L{l:g}_{k}": v for (p, l), d in tables.items() for k, v in d.items()})
    with open(os.path.join(args.out, "gmid_lut.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["polarity", "L_um", "vgs_V", "id_A_per_um", "gm_S_per_um",
                         "gds_S_per_um", "cgg_F_per_um", "gm_id", "gm_gds", "ft_Hz"])
        for (polarity, length), d in tables.items():
            for i in range(len(d["vgs"])):
                writer.writerow([polarity, length, f"{d['vgs'][i]:.4f}", f"{d['id'][i]:.6e}",
                                 f"{d['gm'][i]:.6e}", f"{d['gds'][i]:.6e}", f"{d['cgg'][i]:.6e}",
                                 f"{d['gm_id'][i]:.4f}", f"{d['gm_gds'][i]:.4f}", f"{d['ft'][i]:.6e}"])
    title = (f"{args.pdk.upper()} gm/ID design curves — {args.corner}, {args.temp:g} °C, "
             f"|Vds| = {args.vds:g} V, Vsb = 0, W = 1 µm")
    plot(tables, args.lengths, os.path.join(args.out, "gmid_curves.png"), title)
    print(f"wrote {args.out}/gmid_lut.npz, gmid_lut.csv, gmid_curves.png")
    return tables


if __name__ == "__main__":
    main()
