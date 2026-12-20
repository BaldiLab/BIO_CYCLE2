"""Generator of the recipe test: the benchmark (BIO_CYCLE_2) generator loop (as training_variants/scripts/gen.py, which
reproduces the original exactly), with these wave types:
  periodic : cosine, peak, triangle, square, cosine + linear, cosine + exp, cosine * exp, cosine2 (combined cosines)
  aperiodic: whitenoise, near_flat (slope ~ U(-tilt, tilt) per hour: slope * t, then the usual noise and outliers),
             ar, gp_rbf          (linear and the old exactly-constant flat type removed)
cosine2's recorded phase is its true peak: the original formula mixes hours and radians in its phase offsets, so the
peak of the noise-free curve is found numerically and stored as the phase (peak time = phase * period / 2 pi), as for
the other types.
"""
import numpy as np

import rt  # noqa: F401  (paths)
import sys
sys.path.insert(0, str(rt.BENCH / 'methods' / 'biocycle_new' / 'generators' / 'new'))
from utils import data_utils as du, misc_utils  # noqa: E402

PERIODIC = ["cosine", "peak", "triangle", "square", "cosine + linear", "cosine + exp", "cosine * exp", "cosine2"]
APERIODIC = ["whitenoise", "near_flat", "ar", "gp_rbf"]


def cosine2_peak_phase(periods, phases):
    """True peak phase (radians, [0, 2 pi)) of du.cosine2 for each (period, phase)."""
    out = np.zeros(len(periods))
    for i, (p, ph) in enumerate(zip(periods[:, 0], phases[:, 0])):
        t = np.linspace(0, p, 4001)[None, :]
        w = du.cosine2(t, np.array([[p]]), np.array([[ph]]))[0]
        out[i] = 2 * np.pi * t[0, np.argmax(w)] / p
    return np.mod(out, 2 * np.pi)


def get_data(tps_l, num_gen, per_type, tilt, period_range=(20, 28), phase_range=(-2 * np.pi, 2 * np.pi),
             slope_range=(-.1, .1), amp_range=(1, 100), offset_range=(-100, 100), snr_range=(1, 8), outlier_prob=0.05):
    num_tps = len(tps_l)
    tps = np.expand_dims(np.array(tps_l), 0)
    waves_l = []
    data = {k: [] for k in ('periods', 'phases', 'wave_types', 'amplitudes', 'offsets')}
    wave_types = PERIODIC if per_type.upper() == 'PERIODIC' else APERIODIC
    for wave_type, wave_num in zip(wave_types, misc_utils.split_evenly(num_gen, len(wave_types))):
        if wave_num == 0:
            continue
        periods = np.random.uniform(period_range[0], period_range[1], size=(wave_num, 1))
        phases = np.random.uniform(phase_range[0], phase_range[1], size=(wave_num, 1))
        slopes = np.random.uniform(slope_range[0], slope_range[1], size=(wave_num, 1))
        rec_phase = phases[:, 0]
        if wave_type == "cosine":
            waves_i = du.cosine(tps, periods, phases)
        elif wave_type == "cosine2":
            waves_i = du.cosine2(tps, periods, phases); rec_phase = cosine2_peak_phase(periods, phases)
        elif wave_type == "peak":
            waves_i = du.cosine_peak(tps, periods, phases)
        elif wave_type == "triangle":
            waves_i = du.sine_triangle(tps, periods, phases)
        elif wave_type == "square":
            waves_i = du.sine_square(tps, periods, phases)
        elif wave_type == "cosine + linear":
            waves_i = du.cosine_linear(tps, periods, phases, slopes)
        elif wave_type == "cosine + exp":
            waves_i = du.cosine_plus_exp(tps, periods, phases, slopes * 0.7)
        elif wave_type == "cosine * exp":
            waves_i = du.cosine_times_exp(tps, periods, phases, slopes * 0.5)
        elif wave_type == "whitenoise":
            waves_i = du.whitenoise(tps, wave_num)
        elif wave_type == "near_flat":
            waves_i = du.linear(tps, np.random.uniform(-tilt, tilt, size=(wave_num, 1)))
        elif wave_type == "ar":
            waves_i = du.ar(tps, wave_num)
        elif wave_type == "gp_rbf":
            waves_i = du.gp_rbf(tps, wave_num)
        else:
            raise ValueError(wave_type)
        noise = np.random.normal(0, 1, size=waves_i.shape)
        noise = noise * np.random.choice([0, 1], size=[noise.shape[0], 1], p=[0.05, 0.95])
        waves_i = waves_i + noise / np.random.uniform(snr_range[0], snr_range[1], size=waves_i.shape)
        has_outliers = np.random.choice([True, False], size=waves_i.shape[0], p=[outlier_prob, 1 - outlier_prob])
        num_outliers_max = int(np.ceil(num_tps * 0.05))
        for i in range(waves_i.shape[0]):
            if has_outliers[i]:
                k = np.random.choice([1, num_outliers_max])
                idx = np.random.choice(num_tps, size=k, replace=False)
                waves_i[i][idx] = waves_i[i][idx] + np.random.uniform(-20, 20, size=k)
        amplitudes = np.random.uniform(amp_range[0], amp_range[1], size=wave_num)
        waves_i = waves_i * np.expand_dims(amplitudes, 1)
        offsets = np.random.uniform(offset_range[0], offset_range[1], size=wave_num)
        waves_i = waves_i + np.expand_dims(offsets, 1)
        waves_l.append(waves_i)
        data['periods'].extend(list(periods[:, 0])); data['phases'].extend(list(rec_phase))
        data['amplitudes'].extend(list(amplitudes)); data['offsets'].extend(list(offsets))
        data['wave_types'].extend([wave_type] * wave_num)
    data['waves'] = np.concatenate(waves_l, axis=0)
    return data
