/// Audio loading and spectrogram computation.
use anyhow::{Context, Result};
use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftPlanner};

pub const WINDOW_SIZE: usize = 4096;
pub const HOP_SIZE: usize = 512;

/// Flat row-major spectrogram: `data[freq * n_frames + frame]`.
///
/// Storing as a single allocation instead of `Vec<Vec<f32>>` keeps all
/// magnitude data contiguous, which is friendlier to the CPU cache during
/// the row-wise sliding-max pass in `find_peaks`.
pub struct Spectrogram {
    pub data: Vec<f32>,
    pub n_freqs: usize,
    pub n_frames: usize,
}

impl Spectrogram {
    #[inline]
    pub fn get(&self, freq: usize, frame: usize) -> f32 {
        self.data[freq * self.n_frames + frame]
    }

    /// Contiguous slice for frequency row `freq` (all time frames).
    #[inline]
    pub fn row(&self, freq: usize) -> &[f32] {
        let start = freq * self.n_frames;
        &self.data[start..start + self.n_frames]
    }

    pub fn is_empty(&self) -> bool {
        self.n_frames == 0
    }
}

/// Load a WAV file and return (mono_float32_samples, sample_rate).
///
/// Stereo files are downmixed to mono by averaging channels. Samples are
/// normalised to [-1.0, 1.0] regardless of source bit depth.
pub fn load_audio(filepath: &str) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(filepath)
        .with_context(|| format!("Cannot open audio file '{filepath}'"))?;

    let spec = reader.spec();
    let sr = spec.sample_rate;
    let channels = spec.channels as usize;

    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.expect("sample read error") as f32 / max)
                .collect()
        }
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.expect("sample read error"))
            .collect(),
    };

    let mono: Vec<f32> = if channels == 1 {
        samples
    } else {
        samples
            .chunks(channels)
            .map(|ch| ch.iter().sum::<f32>() / channels as f32)
            .collect()
    };

    Ok((mono, sr))
}

/// Compute a magnitude spectrogram via the Short-Time Fourier Transform.
///
/// Frames are computed in parallel via rayon; the FFT plan (`Arc<dyn Fft>`)
/// is `Send + Sync` so it is shared across threads without copying.
/// Results are assembled into a flat row-major array `[freq * n_frames + frame]`.
pub fn compute_spectrogram(
    samples: &[f32],
    _sr: u32,
    window_size: usize,
    hop_size: usize,
) -> Spectrogram {
    let n_bins = window_size / 2 + 1;

    if samples.len() < window_size {
        return Spectrogram {
            data: vec![0.0; n_bins * 0],
            n_freqs: n_bins,
            n_frames: 0,
        };
    }

    let n_frames = (samples.len() - window_size) / hop_size + 1;

    let hann: Vec<f32> = (0..window_size)
        .map(|i| {
            0.5 * (1.0
                - (2.0 * std::f32::consts::PI * i as f32 / (window_size - 1) as f32).cos())
        })
        .collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(window_size); // Arc<dyn Fft<f32>>: Send + Sync

    // Each frame is independent — process in parallel.
    let frame_mags: Vec<Vec<f32>> = (0..n_frames)
        .into_par_iter()
        .map(|frame_idx| {
            let start = frame_idx * hop_size;
            let mut buf: Vec<Complex<f32>> = samples[start..start + window_size]
                .iter()
                .zip(hann.iter())
                .map(|(&s, &w)| Complex::new(s * w, 0.0))
                .collect();
            fft.process(&mut buf); // &self — safe to call from multiple threads
            buf[..n_bins].iter().map(|c| c.norm()).collect()
        })
        .collect();

    // Assemble into flat row-major layout [freq * n_frames + frame].
    let mut data = vec![0.0f32; n_bins * n_frames];
    for (frame_idx, frame) in frame_mags.iter().enumerate() {
        for (bin, &mag) in frame.iter().enumerate() {
            data[bin * n_frames + frame_idx] = mag;
        }
    }

    Spectrogram {
        data,
        n_freqs: n_bins,
        n_frames,
    }
}
