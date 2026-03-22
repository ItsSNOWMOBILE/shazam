"""Peak detection and fingerprint hash generation.

The algorithm follows the constellation-map approach from:
  Wang, A. (2003). An Industrial Strength Audio Search Algorithm.
  ISMIR 2003.

Key steps:
  1. Identify local maxima in the magnitude spectrogram.
  2. For each anchor peak, pair it with nearby target peaks that fall
     within a defined time-frequency "target zone".
  3. Hash each pair as (f_anchor, f_target, delta_t) and record the
     anchor's absolute time offset for use during matching.
"""

import hashlib

import numpy as np
from scipy.ndimage import (
    binary_erosion,
    generate_binary_structure,
    iterate_structure,
    maximum_filter,
)

from .audio import HOP_SIZE, WINDOW_SIZE, compute_spectrogram

# ---------------------------------------------------------------------------
# Peak detection
# ---------------------------------------------------------------------------

# Size of the 2-D neighbourhood used to determine local maxima. Larger values
# produce fewer, more prominent peaks and smaller fingerprint databases.
PEAK_NEIGHBORHOOD_SIZE = 10

# Any spectrogram bin below this amplitude is ignored. Raising this threshold
# reduces false positives from noise at the cost of missing quieter peaks.
# Audio is processed as normalised float32 in [-1, 1]. With scipy's default
# spectrum scaling the peak STFT magnitude for a unit-amplitude sine is ~0.5,
# so the threshold is calibrated accordingly rather than for raw int16 levels.
MIN_AMPLITUDE = 0.01

# ---------------------------------------------------------------------------
# Fingerprint pairing ("fanout")
# ---------------------------------------------------------------------------

# Maximum number of target peaks considered per anchor peak. Increasing this
# raises recall at the cost of a larger database and more lookup work.
FAN_VALUE = 15

# Limits on the absolute frequency-bin difference between pairs.
FREQ_DELTA_MIN = 0
FREQ_DELTA_MAX = 200

# Limits on the time-frame difference between pairs. Pairs where the target
# precedes the anchor (dt <= 0) are discarded; pairs too far apart carry
# little discriminative value and are also discarded.
TIME_DELTA_MIN = 1
TIME_DELTA_MAX = 200

# Length of the hex digest prefix stored per fingerprint. 20 hex chars =
# 80 bits, which gives a collision probability low enough for practical use.
HASH_LENGTH = 20


def find_peaks(
    spectrogram: np.ndarray,
    neighborhood_size: int = PEAK_NEIGHBORHOOD_SIZE,
    min_amplitude: float = MIN_AMPLITUDE,
) -> list[tuple[int, int]]:
    """Return (freq_bin, time_frame) indices of local maxima.

    A bin qualifies as a peak when it equals the maximum value within a
    structuring element of radius *neighborhood_size* AND it exceeds
    *min_amplitude*. Bins that are part of a silent (zero) background are
    excluded via binary erosion.

    Args:
        spectrogram:       2-D magnitude array of shape (n_freqs, n_frames).
        neighborhood_size: Dilation radius for the local-max filter.
        min_amplitude:     Hard floor on peak amplitude.

    Returns:
        List of (freq_idx, time_idx) tuples, one per detected peak.
    """
    struct = generate_binary_structure(2, 1)
    neighborhood = iterate_structure(struct, neighborhood_size)

    local_max = maximum_filter(spectrogram, footprint=neighborhood) == spectrogram

    background = spectrogram == 0
    eroded_background = binary_erosion(
        background, structure=neighborhood, border_value=1
    )

    peaks_mask = local_max & ~eroded_background & (spectrogram > min_amplitude)
    freq_idxs, time_idxs = np.where(peaks_mask)
    return list(zip(freq_idxs.tolist(), time_idxs.tolist()))


def generate_hashes(
    peaks: list[tuple[int, int]],
    fan_value: int = FAN_VALUE,
) -> list[tuple[str, int]]:
    """Produce fingerprint hashes from a constellation map.

    Peaks are sorted by time. For each anchor peak, the next *fan_value*
    peaks within the target zone (FREQ_DELTA_MAX, TIME_DELTA_MAX) are
    paired with it. Each pair yields one hash.

    Args:
        peaks:     List of (freq_idx, time_idx) peak coordinates.
        fan_value: Maximum number of targets considered per anchor.

    Returns:
        List of (hash_hex, anchor_time_frame) tuples.
    """
    if not peaks:
        return []

    sorted_peaks = sorted(peaks, key=lambda p: p[1])
    fingerprints: list[tuple[str, int]] = []

    for i, (f1, t1) in enumerate(sorted_peaks):
        for j in range(1, fan_value + 1):
            if i + j >= len(sorted_peaks):
                break

            f2, t2 = sorted_peaks[i + j]
            dt = t2 - t1

            if dt < TIME_DELTA_MIN:
                continue
            if dt > TIME_DELTA_MAX:
                break
            if abs(f2 - f1) > FREQ_DELTA_MAX:
                continue

            fingerprints.append((_hash(f1, f2, dt), t1))

    return fingerprints


def fingerprint_audio(
    samples: np.ndarray,
    sr: int,
    window_size: int = WINDOW_SIZE,
    hop_size: int = HOP_SIZE,
) -> list[tuple[str, int]]:
    """End-to-end fingerprint extraction from raw audio samples.

    Args:
        samples:     Mono float32 audio array.
        sr:          Sample rate in Hz.
        window_size: STFT window size passed to compute_spectrogram.
        hop_size:    STFT hop size passed to compute_spectrogram.

    Returns:
        List of (hash_hex, time_frame_offset) fingerprint tuples.
    """
    _, _, spectrogram = compute_spectrogram(samples, sr, window_size, hop_size)
    peaks = find_peaks(spectrogram)
    return generate_hashes(peaks)


def _hash(f1: int, f2: int, dt: int) -> str:
    """SHA-1 hash of the triplet (f1, f2, dt), truncated to HASH_LENGTH hex chars."""
    raw = f"{f1}|{f2}|{dt}"
    return hashlib.sha1(raw.encode()).hexdigest()[:HASH_LENGTH]
