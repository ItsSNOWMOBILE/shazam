"""Audio loading and spectrogram computation."""

import numpy as np
from scipy.io import wavfile
from scipy.signal import stft as scipy_stft

# Default STFT parameters. These are intentionally coarse: a 4096-point
# window gives ~0.093 s resolution at 44.1 kHz, which is enough for
# fingerprinting without creating an excessively large spectrogram.
SAMPLE_RATE = 44100
WINDOW_SIZE = 4096
HOP_SIZE = 512


def load_audio(filepath: str) -> tuple[np.ndarray, int]:
    """Load a WAV file and return (mono_float32_samples, sample_rate).

    Stereo files are downmixed to mono by averaging channels. Samples are
    normalised to the range [-1.0, 1.0] regardless of the source bit depth.

    Raises:
        ValueError: If the file cannot be opened or decoded.
    """
    try:
        sr, data = wavfile.read(filepath)
    except Exception as exc:
        raise ValueError(f"Cannot load audio file '{filepath}': {exc}") from exc

    dtype = data.dtype
    if dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif dtype == np.int32:
        data = data.astype(np.float32) / 2_147_483_648.0
    elif dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    else:
        data = data.astype(np.float32)

    if data.ndim == 2:
        data = data.mean(axis=1)

    return data, int(sr)


def compute_spectrogram(
    samples: np.ndarray,
    sr: int,
    window_size: int = WINDOW_SIZE,
    hop_size: int = HOP_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a magnitude spectrogram via the Short-Time Fourier Transform.

    Args:
        samples:     Mono float32 audio samples.
        sr:          Sample rate in Hz.
        window_size: FFT window length in samples (nperseg).
        hop_size:    Step size between successive windows in samples.

    Returns:
        (freqs, times, magnitude) where magnitude has shape
        (n_freq_bins, n_time_frames).
    """
    freqs, times, Zxx = scipy_stft(
        samples,
        fs=sr,
        window="hann",
        nperseg=window_size,
        noverlap=window_size - hop_size,
    )
    return freqs, times, np.abs(Zxx)
