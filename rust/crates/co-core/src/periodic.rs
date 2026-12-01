//! Harmonic-balance conversion blocks and cyclostationary-noise folding
//! for the periodic small-signal analyses. The orbit's `G(t)`/`C(t)` come
//! from the transient engine's own linearization.

use num_complex::Complex64;

pub struct HbBlocks {
    pub size: usize,
    pub admittance: Vec<Complex64>,
    pub capacitance: Vec<Complex64>,
}

pub struct FoldedPsd {
    pub frequencies: usize,
    pub sources: usize,
    pub output: Vec<f64>,
    pub devices: Vec<f64>,
}

#[inline]
fn checked_product(values: &[usize]) -> Option<usize> {
    values
        .iter()
        .try_fold(1usize, |acc, value| acc.checked_mul(*value))
}

/// Convert Fourier coefficients of G(t) and C(t) into dense harmonic-balance blocks.
///
/// `gf` and `cf` are row-major `(samples, state, state)` arrays. The returned
/// matrices are row-major `(harmonics * state, harmonics * state)` arrays.
pub fn hb_blocks(
    gf: &[Complex64],
    cf: &[Complex64],
    samples: usize,
    state: usize,
    sidebands: usize,
    fundamental: f64,
    charge_caps: bool,
) -> Option<HbBlocks> {
    let input_len = checked_product(&[samples, state, state])?;
    if samples == 0 || state == 0 || gf.len() != input_len || cf.len() != input_len {
        return None;
    }
    let harmonics = sidebands.checked_mul(2)?.checked_add(1)?;
    let size = harmonics.checked_mul(state)?;
    let output_len = size.checked_mul(size)?;
    let mut admittance = vec![Complex64::new(0.0, 0.0); output_len];
    let mut capacitance = vec![Complex64::new(0.0, 0.0); output_len];

    for row_harmonic in 0..harmonics {
        let kr = row_harmonic as isize - sidebands as isize;
        let row_base = row_harmonic * state;
        for column_harmonic in 0..harmonics {
            let kc = column_harmonic as isize - sidebands as isize;
            let column_base = column_harmonic * state;
            let delta = kr - kc;
            let coefficient = delta.rem_euclid(samples as isize) as usize;
            let omega_harmonic = if charge_caps { kr } else { kc };
            let derivative = Complex64::new(
                0.0,
                2.0 * std::f64::consts::PI * omega_harmonic as f64 * fundamental,
            );
            let coefficient_base = coefficient * state * state;
            for row in 0..state {
                for column in 0..state {
                    let source = coefficient_base + row * state + column;
                    let target = (row_base + row) * size + column_base + column;
                    let c_value = cf[source];
                    admittance[target] = gf[source] + derivative * c_value;
                    capacitance[target] = c_value;
                }
            }
        }
    }
    Some(HbBlocks {
        size,
        admittance,
        capacitance,
    })
}

/// Fold scalar cyclostationary thermal and 1/f sources through HB adjoints.
#[allow(clippy::too_many_arguments)]
pub fn fold_psd(
    adjs: &[Complex64],
    frequencies: &[f64],
    adjoint_width: usize,
    sidebands: usize,
    fundamental: f64,
    p_indices: &[i64],
    q_indices: &[i64],
    source_count: usize,
    thermal: &[Complex64],
    flicker: &[Complex64],
) -> Option<FoldedPsd> {
    let frequency_count = frequencies.len();
    let harmonics = sidebands.checked_mul(2)?.checked_add(1)?;
    let modulation_width = sidebands.checked_mul(4)?.checked_add(1)?;
    if adjoint_width == 0
        || adjs.len() != checked_product(&[frequency_count, adjoint_width])?
        || p_indices.len() != checked_product(&[source_count, harmonics])?
        || q_indices.len() != checked_product(&[source_count, harmonics])?
        || thermal.len() != checked_product(&[source_count, harmonics, harmonics])?
        || flicker.len() != checked_product(&[source_count, modulation_width])?
    {
        return None;
    }
    for &index in p_indices.iter().chain(q_indices) {
        if index < -1 || index >= adjoint_width as i64 {
            return None;
        }
    }

    let mut output = vec![0.0; frequency_count];
    let mut devices = vec![0.0; source_count * frequency_count];
    let mut inverse_frequency = vec![0.0; harmonics];
    let mut z = vec![Complex64::new(0.0, 0.0); harmonics];
    for (frequency_index, frequency) in frequencies.iter().copied().enumerate() {
        for (a, inverse) in inverse_frequency.iter_mut().enumerate() {
            let nu = (frequency + (a as isize - sidebands as isize) as f64 * fundamental)
                .abs()
                .max(1e-9);
            *inverse = 1.0 / nu;
        }
        let adjoint_base = frequency_index * adjoint_width;
        for source in 0..source_count {
            let index_base = source * harmonics;
            for r in 0..harmonics {
                let mut value = Complex64::new(0.0, 0.0);
                let p = p_indices[index_base + r];
                let q = q_indices[index_base + r];
                if p >= 0 {
                    value += adjs[adjoint_base + p as usize];
                }
                if q >= 0 {
                    value -= adjs[adjoint_base + q as usize];
                }
                z[r] = value;
            }

            let thermal_base = source * harmonics * harmonics;
            let mut contribution = 0.0;
            for r in 0..harmonics {
                let mut accumulated = Complex64::new(0.0, 0.0);
                for c in 0..harmonics {
                    accumulated += thermal[thermal_base + r * harmonics + c] * z[c].conj();
                }
                contribution += (z[r] * accumulated).re;
            }

            let modulation_base = source * modulation_width;
            for (a, inverse) in inverse_frequency.iter().copied().enumerate() {
                let base = 2 * sidebands - a;
                let mut u = Complex64::new(0.0, 0.0);
                for r in 0..harmonics {
                    u += z[r] * flicker[modulation_base + base + r];
                }
                contribution += u.norm_sqr() * inverse;
            }
            contribution = contribution.max(0.0);
            devices[source * frequency_count + frequency_index] = contribution;
            output[frequency_index] += contribution;
        }
    }
    Some(FoldedPsd {
        frequencies: frequency_count,
        sources: source_count,
        output,
        devices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_hb_block_repeats_static_matrix() {
        let g = vec![Complex64::new(2.0, 0.0)];
        let c = vec![Complex64::new(3.0, 0.0)];
        let blocks = hb_blocks(&g, &c, 1, 1, 1, 10.0, false).unwrap();
        assert_eq!(blocks.size, 3);
        assert_eq!(blocks.capacitance, vec![c[0]; 9]);
        assert_eq!(blocks.admittance[4], g[0]);
        assert_eq!(blocks.admittance[0].im, -60.0 * std::f64::consts::PI);
        assert_eq!(blocks.admittance[8].im, 60.0 * std::f64::consts::PI);
    }

    #[test]
    fn one_white_source_folds_to_adjoint_norm() {
        let result = fold_psd(
            &[Complex64::new(2.0, 0.0)],
            &[1.0],
            1,
            0,
            10.0,
            &[0],
            &[-1],
            1,
            &[Complex64::new(3.0, 0.0)],
            &[Complex64::new(0.0, 0.0)],
        )
        .unwrap();
        assert_eq!(result.output, vec![12.0]);
        assert_eq!(result.devices, vec![12.0]);
    }
}
