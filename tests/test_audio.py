"""Tests for audio loading and spectrogram computation."""

import numpy as np
import pytest
from scipy.io import wavfile

from shazam.audio import SAMPLE_RATE, compute_spectrogram, load_audio


def _write_wav(path, data: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    wavfile.write(str(path), sr, data)


def _sine_int16(sr: int = SAMPLE_RATE, freq: float = 440.0, duration: float = 1.0):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)


@pytest.fixture
def mono_wav(tmp_path):
    data = _sine_int16()
    path = tmp_path / "mono.wav"
    _write_wav(path, data)
    return path


@pytest.fixture
def stereo_wav(tmp_path):
    left = _sine_int16(freq=440.0)
    right = _sine_int16(freq=880.0)
    stereo = np.stack([left, right], axis=1)
    path = tmp_path / "stereo.wav"
    _write_wav(path, stereo)
    return path


class TestLoadAudio:
    def test_mono_shape_and_rate(self, mono_wav):
        samples, sr = load_audio(str(mono_wav))
        assert sr == SAMPLE_RATE
        assert samples.ndim == 1
        assert len(samples) == SAMPLE_RATE  # 1-second file

    def test_mono_normalised_range(self, mono_wav):
        samples, _ = load_audio(str(mono_wav))
        assert samples.dtype == np.float32
        assert samples.max() <= 1.0
        assert samples.min() >= -1.0

    def test_stereo_downmixed_to_mono(self, stereo_wav):
        samples, sr = load_audio(str(stereo_wav))
        assert sr == SAMPLE_RATE
        assert samples.ndim == 1

    def test_float32_source(self, tmp_path):
        data = np.sin(np.linspace(0, 2 * np.pi, SAMPLE_RATE)).astype(np.float32)
        path = tmp_path / "float32.wav"
        _write_wav(path, data)
        samples, _ = load_audio(str(path))
        assert samples.dtype == np.float32

    def test_missing_file_raises(self):
        with pytest.raises(ValueError, match="Cannot load audio file"):
            load_audio("/nonexistent/missing.wav")

    def test_invalid_file_raises(self, tmp_path):
        bad = tmp_path / "bad.wav"
        bad.write_bytes(b"not a wav file at all")
        with pytest.raises(ValueError):
            load_audio(str(bad))


class TestComputeSpectrogram:
    def test_output_shapes_consistent(self, mono_wav):
        samples, sr = load_audio(str(mono_wav))
        freqs, times, mag = compute_spectrogram(samples, sr)
        assert mag.shape == (len(freqs), len(times))

    def test_magnitude_non_negative(self, mono_wav):
        samples, sr = load_audio(str(mono_wav))
        _, _, mag = compute_spectrogram(samples, sr)
        assert np.all(mag >= 0)

    def test_sine_peak_at_correct_bin(self, mono_wav):
        """The highest-energy frequency bin should correspond to 440 Hz."""
        samples, sr = load_audio(str(mono_wav))
        freqs, _, mag = compute_spectrogram(samples, sr)
        dominant_bin = np.argmax(mag.sum(axis=1))
        dominant_freq = freqs[dominant_bin]
        assert abs(dominant_freq - 440.0) < 20.0  # within 20 Hz
