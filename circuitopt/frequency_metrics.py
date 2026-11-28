"""Backend-independent frequency-response measurements."""
from __future__ import annotations

import numpy as np


def unity_gain_freq(freq, response):
    """First descending unity-gain crossing above the response peak, in hertz."""
    freq = np.asarray(freq, float)
    magnitude = np.abs(np.asarray(response, complex))
    order = np.argsort(freq)
    freq, magnitude = freq[order], magnitude[order]
    peak = int(np.argmax(magnitude))
    if magnitude[peak] < 1.0:
        return float("nan")
    for index in range(peak + 1, len(magnitude)):
        if magnitude[index] <= 1.0:
            f0, f1 = freq[index - 1], freq[index]
            g0 = np.log10(max(magnitude[index - 1], 1e-300))
            g1 = np.log10(max(magnitude[index], 1e-300))
            if f0 <= 0.0 or f1 <= 0.0 or g1 == g0:
                return float(f1)
            x0, x1 = np.log10(f0), np.log10(f1)
            crossing = x0 - g0 * (x1 - x0) / (g1 - g0)
            return float(10.0 ** np.clip(crossing, min(x0, x1), max(x0, x1)))
    return float("nan")


def phase_margin(freq, response):
    """Unity-feedback phase margin in degrees, or NaN without a unity crossing."""
    crossing = unity_gain_freq(freq, response)
    if not np.isfinite(crossing):
        return float("nan")
    freq = np.asarray(freq, float)
    response = np.asarray(response, complex)
    order = np.argsort(freq)
    sorted_freq = freq[order]
    phase = np.degrees(np.unwrap(np.angle(response[order])))
    magnitude = np.abs(response[order])
    reference = phase[int(np.argmax(magnitude))]
    crossing_phase = float(np.interp(
        np.log10(crossing), np.log10(sorted_freq), phase))
    return 180.0 + crossing_phase - reference


def integrated_rms(freq, psd, f_lo, f_hi):
    """RMS of a one-sided PSD integrated from ``f_lo`` to ``f_hi``.

    Trapezoid on the linear frequency axis over the sweep points inside the
    band, with both band edges added by log-log interpolation of the PSD, so
    the result does not depend on where the sweep grid happens to fall
    (unlike masking the grid, which drops the partial end intervals).
    """
    freq = np.asarray(freq, float)
    psd = np.asarray(psd, float)
    if not (0.0 < f_lo < f_hi):
        raise ValueError("need 0 < f_lo < f_hi")
    order = np.argsort(freq)
    freq, psd = freq[order], psd[order]
    log_f, log_p = np.log10(freq), np.log10(np.maximum(psd, 1e-300))

    def edge(x):
        return 10.0 ** np.interp(np.log10(x), log_f, log_p)

    inside = (freq > f_lo) & (freq < f_hi)
    f = np.concatenate([[f_lo], freq[inside], [f_hi]])
    p = np.concatenate([[edge(f_lo)], psd[inside], [edge(f_hi)]])
    return float(np.sqrt(np.trapezoid(p, f)))


def noise_contributions(noise, f_lo, f_hi):
    """Input-referred noise integrated over a band, split by device.

    ``noise`` is a noise-analysis result (``freqs``, ``irn_psd``, ``dev_psd``,
    ``Hmag``). Returns ``{"irn_rms": V, "shares": {device: fraction}}``: each
    device's share of the integrated input-referred noise power, largest
    first. Shares come from a trapezoid over the sweep points in the band.
    """
    freq = np.asarray(noise["freqs"], float)
    gain2 = np.maximum(np.asarray(noise["Hmag"], float) ** 2, 1e-300)
    mask = (freq >= f_lo) & (freq <= f_hi)
    power = {
        name: float(np.trapezoid((np.asarray(psd, float) / gain2)[mask], freq[mask]))
        for name, psd in noise["dev_psd"].items()
    }
    total = sum(power.values()) or 1.0
    shares = dict(sorted(((k, v / total) for k, v in power.items()), key=lambda kv: -kv[1]))
    return {"irn_rms": integrated_rms(freq, noise["irn_psd"], f_lo, f_hi), "shares": shares}
