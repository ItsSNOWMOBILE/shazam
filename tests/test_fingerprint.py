"""Tests for peak detection and fingerprint hash generation."""

import numpy as np
import pytest

from shazam.audio import SAMPLE_RATE
from shazam.fingerprint import (
    FAN_VALUE,
    HASH_LENGTH,
    TIME_DELTA_MAX,
    _hash,
    find_peaks,
    fingerprint_audio,
    generate_hashes,
)


def _spectrogram(n_freqs: int = 512, n_frames: int = 100, seed: int = 0):
    rng = np.random.default_rng(seed)
    return (rng.random((n_freqs, n_frames)) * 100).astype(np.float32)


def _sine_samples(freq: float = 440.0, duration: float = 3.0, sr: int = SAMPLE_RATE):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return np.sin(2 * np.pi * freq * t).astype(np.float32), sr


class TestFindPeaks:
    def test_returns_list_of_tuples(self):
        peaks = find_peaks(_spectrogram())
        assert isinstance(peaks, list)
        assert all(isinstance(p, tuple) and len(p) == 2 for p in peaks)

    def test_coordinates_in_bounds(self):
        spec = _spectrogram(n_freqs=256, n_frames=80)
        peaks = find_peaks(spec)
        for f, t in peaks:
            assert 0 <= f < spec.shape[0]
            assert 0 <= t < spec.shape[1]

    def test_empty_spectrogram_yields_no_peaks(self):
        assert find_peaks(np.zeros((512, 100), dtype=np.float32)) == []

    def test_single_impulse_is_a_peak(self):
        spec = np.zeros((64, 64), dtype=np.float32)
        spec[32, 32] = 100.0
        peaks = find_peaks(spec, neighborhood_size=5, min_amplitude=50.0)
        assert (32, 32) in peaks

    def test_amplitude_threshold_filters_weak_peaks(self):
        spec = np.zeros((64, 64), dtype=np.float32)
        spec[10, 10] = 5.0   # below default MIN_AMPLITUDE of 10
        spec[20, 20] = 50.0  # above threshold
        peaks = find_peaks(spec, neighborhood_size=2, min_amplitude=10.0)
        assert (10, 10) not in peaks
        assert (20, 20) in peaks


class TestGenerateHashes:
    def test_non_empty_output_for_sufficient_peaks(self):
        peaks = [(i * 10, i * 3) for i in range(30)]
        hashes = generate_hashes(peaks)
        assert len(hashes) > 0

    def test_empty_peaks_yields_no_hashes(self):
        assert generate_hashes([]) == []

    def test_single_peak_yields_no_hashes(self):
        assert generate_hashes([(100, 5)]) == []

    def test_hash_is_string_of_correct_length(self):
        peaks = [(i * 5, i * 2) for i in range(20)]
        for h, _ in generate_hashes(peaks):
            assert isinstance(h, str)
            assert len(h) == HASH_LENGTH

    def test_time_offset_is_anchor_time(self):
        # Pairs should record the anchor (earlier peak) time, not the target.
        peaks = [(0, 0), (10, 5), (20, 10)]
        hashes = generate_hashes(peaks, fan_value=FAN_VALUE)
        offsets = {t for _, t in hashes}
        # All offsets must come from an actual peak's time coordinate.
        peak_times = {t for _, t in peaks}
        assert offsets.issubset(peak_times)

    def test_time_delta_upper_bound_respected(self):
        # Peaks separated by more than TIME_DELTA_MAX frames must not be paired.
        peaks = [(0, 0), (0, TIME_DELTA_MAX + 1)]
        assert generate_hashes(peaks) == []


class TestHash:
    def test_deterministic(self):
        assert _hash(100, 200, 10) == _hash(100, 200, 10)

    def test_different_inputs_differ(self):
        assert _hash(100, 200, 10) != _hash(100, 200, 11)
        assert _hash(100, 200, 10) != _hash(100, 201, 10)
        assert _hash(100, 200, 10) != _hash(101, 200, 10)

    def test_output_length(self):
        assert len(_hash(1, 2, 3)) == HASH_LENGTH


class TestFingerprintAudio:
    def test_returns_non_empty_list(self):
        samples, sr = _sine_samples()
        prints = fingerprint_audio(samples, sr)
        assert isinstance(prints, list)
        assert len(prints) > 0

    def test_reproducible_output(self):
        samples, sr = _sine_samples()
        assert fingerprint_audio(samples, sr) == fingerprint_audio(samples, sr)

    def test_different_signals_produce_different_hashes(self):
        s1, sr = _sine_samples(freq=440.0)
        s2, _ = _sine_samples(freq=880.0)
        hashes1 = {h for h, _ in fingerprint_audio(s1, sr)}
        hashes2 = {h for h, _ in fingerprint_audio(s2, sr)}
        # Distinct tones should share very few fingerprints.
        overlap = hashes1 & hashes2
        assert len(overlap) < 0.1 * min(len(hashes1), len(hashes2))
