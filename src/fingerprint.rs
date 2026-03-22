/// Peak detection and fingerprint hash generation.
///
/// Follows the constellation-map approach from:
///   Wang, A. (2003). An Industrial Strength Audio Search Algorithm. ISMIR 2003.
use std::collections::VecDeque;

use rayon::prelude::*;
use sha1::{Digest, Sha1};

use crate::audio::{compute_spectrogram, Spectrogram};

// ── Constants ─────────────────────────────────────────────────────────────────

pub const PEAK_NEIGHBORHOOD_SIZE: usize = 10;
pub const MIN_AMPLITUDE: f32 = 0.01;
pub const FAN_VALUE: usize = 15;
pub const FREQ_DELTA_MAX: i64 = 200;
pub const TIME_DELTA_MIN: i64 = 1;
pub const TIME_DELTA_MAX: i64 = 200;
pub const HASH_LENGTH: usize = 20;

// ── Peak detection ────────────────────────────────────────────────────────────

/// Return `(freq_bin, time_frame)` indices of local maxima.
///
/// Uses a separable 2-D sliding-window maximum (two O(n) passes with a
/// monotonic deque) instead of the naïve O(n · r²) neighbourhood scan,
/// reducing complexity from ~233 M comparisons to ~1 M for a 3-second clip.
///
/// Pass 1 — row-wise max over time, parallelised across freq rows via rayon.
/// Pass 2 — column-wise max over freq, sequential (strided memory access).
/// A bin is a peak when `spec[f][t] == local_max[f][t] > MIN_AMPLITUDE`.
pub fn find_peaks(spec: &Spectrogram) -> Vec<(usize, usize)> {
    if spec.is_empty() {
        return vec![];
    }

    let n_freqs = spec.n_freqs;
    let n_frames = spec.n_frames;
    let r = PEAK_NEIGHBORHOOD_SIZE;

    // ── Pass 1: row-wise sliding max (time axis), parallel over freq rows ──
    let mut row_max = vec![0.0f32; n_freqs * n_frames];
    row_max
        .par_chunks_mut(n_frames)
        .enumerate()
        .for_each(|(fi, out)| sliding_max_1d(spec.row(fi), out, r));

    // ── Pass 2: column-wise sliding max (freq axis) ────────────────────────
    let mut local_max = vec![0.0f32; n_freqs * n_frames];
    let mut col_in = vec![0.0f32; n_freqs];
    let mut col_out = vec![0.0f32; n_freqs];
    for ti in 0..n_frames {
        for fi in 0..n_freqs {
            col_in[fi] = row_max[fi * n_frames + ti];
        }
        sliding_max_1d(&col_in, &mut col_out, r);
        for fi in 0..n_freqs {
            local_max[fi * n_frames + ti] = col_out[fi];
        }
    }

    // ── Collect peaks ──────────────────────────────────────────────────────
    let mut peaks = Vec::new();
    for fi in 0..n_freqs {
        for ti in 0..n_frames {
            let idx = fi * n_frames + ti;
            let val = spec.data[idx];
            if val > MIN_AMPLITUDE && val == local_max[idx] {
                peaks.push((fi, ti));
            }
        }
    }
    peaks
}

/// O(n) sliding maximum over a centered window of radius `r`.
///
/// Uses a monotonic deque so each element is pushed and popped at most once.
/// `output[i]` = max of `input[max(0, i-r) ..= min(n-1, i+r)]`.
fn sliding_max_1d(input: &[f32], output: &mut [f32], r: usize) {
    let n = input.len();
    let win = 2 * r + 1;
    let mut deque: VecDeque<usize> = VecDeque::with_capacity(win);

    // We treat the centered window [i-r, i+r] as a trailing window of length
    // `win` ending at j = i+r, iterating j from 0 to (n-1)+r.
    for j in 0..(n + r) {
        // Admit the element at position j (if it exists).
        if j < n {
            while deque.back().map_or(false, |&k| input[k] <= input[j]) {
                deque.pop_back();
            }
            deque.push_back(j);
        }

        // Evict elements that have fallen outside the window [j-win+1, j].
        while deque.front().map_or(false, |&k| k + win <= j) {
            deque.pop_front();
        }

        // output[i] where i + r == j.
        if j >= r {
            let i = j - r;
            if i < n {
                output[i] = deque.front().map_or(0.0, |&k| input[k]);
            }
        }
    }
}

// ── Fingerprint hashing ───────────────────────────────────────────────────────

/// Produce fingerprint hashes from a constellation map.
///
/// Returns `(hash_hex, anchor_time_frame)` pairs.
pub fn generate_hashes(peaks: &[(usize, usize)]) -> Vec<(String, i64)> {
    if peaks.is_empty() {
        return vec![];
    }

    let mut sorted = peaks.to_vec();
    sorted.sort_by_key(|&(_, t)| t);

    let mut fingerprints = Vec::new();

    for i in 0..sorted.len() {
        let (f1, t1) = sorted[i];
        for j in 1..=FAN_VALUE {
            let idx = i + j;
            if idx >= sorted.len() {
                break;
            }
            let (f2, t2) = sorted[idx];
            let dt = t2 as i64 - t1 as i64;
            if dt < TIME_DELTA_MIN {
                continue;
            }
            if dt > TIME_DELTA_MAX {
                break;
            }
            if (f2 as i64 - f1 as i64).abs() > FREQ_DELTA_MAX {
                continue;
            }
            fingerprints.push((hash_triplet(f1, f2, dt), t1 as i64));
        }
    }

    fingerprints
}

/// End-to-end fingerprint extraction from raw audio samples.
pub fn fingerprint_audio(
    samples: &[f32],
    sr: u32,
    window_size: usize,
    hop_size: usize,
) -> Vec<(String, i64)> {
    let spec = compute_spectrogram(samples, sr, window_size, hop_size);
    let peaks = find_peaks(&spec);
    generate_hashes(&peaks)
}

fn hash_triplet(f1: usize, f2: usize, dt: i64) -> String {
    let raw = format!("{f1}|{f2}|{dt}");
    let digest = Sha1::digest(raw.as_bytes());
    hex::encode(digest)[..HASH_LENGTH].to_string()
}
