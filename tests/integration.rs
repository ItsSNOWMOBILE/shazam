/// Integration tests ported from the Python test suite.
use std::sync::atomic::{AtomicU64, Ordering};

use shazam::audio::{compute_spectrogram, load_audio, HOP_SIZE, WINDOW_SIZE};
use shazam::database::Database;
use shazam::fingerprint::{
    find_peaks, generate_hashes, fingerprint_audio, HASH_LENGTH, TIME_DELTA_MAX,
};
use shazam::recognize::{recognize, MIN_MATCH_COUNT};

// ── Helpers ──────────────────────────────────────────────────────────────────

const SR: u32 = 44100;

fn sine(freq: f32, duration: f32) -> Vec<f32> {
    let n = (SR as f32 * duration) as usize;
    (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / SR as f32).sin())
        .collect()
}

fn write_wav(path: &str, samples: &[f32]) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SR,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for &s in samples {
        w.write_sample(s).unwrap();
    }
}

/// Generate a unique temp file path for each test, unique across runs.
fn tmp_path(suffix: &str) -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    static CTR: AtomicU64 = AtomicU64::new(0);
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    format!(
        "{}/shazam_test_{ts}_{n}_{suffix}",
        std::env::temp_dir().to_string_lossy()
    )
}

fn tmp_db() -> Database {
    Database::new(&tmp_path("db")).unwrap()
}

fn register(db: &Database, name: &str, samples: &[f32]) -> i64 {
    let id = db.add_song(name, None).unwrap();
    let prints = fingerprint_audio(samples, SR, WINDOW_SIZE, HOP_SIZE);
    db.store_fingerprints(id, &prints).unwrap();
    id
}

// ── audio: load_audio ────────────────────────────────────────────────────────

#[test]
fn load_audio_mono_shape_and_rate() {
    let path = tmp_path("mono.wav");
    write_wav(&path, &sine(440.0, 1.0));
    let (samples, sr): (Vec<f32>, u32) = load_audio(&path).unwrap();
    assert_eq!(sr, SR);
    assert_eq!(samples.len(), SR as usize);
}

#[test]
fn load_audio_normalised_range() {
    let path = tmp_path("norm.wav");
    write_wav(&path, &sine(440.0, 1.0));
    let (samples, _): (Vec<f32>, u32) = load_audio(&path).unwrap();
    assert!(samples.iter().all(|&s: &f32| s >= -1.0 && s <= 1.0));
}

#[test]
fn load_audio_stereo_downmixed_to_mono() {
    // Write a 2-channel WAV manually via hound.
    let path = tmp_path("stereo.wav");
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: SR,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let left = sine(440.0, 1.0);
    let right = sine(880.0, 1.0);
    let mut w = hound::WavWriter::create(&path, spec).unwrap();
    for (&l, &r) in left.iter().zip(right.iter()) {
        w.write_sample(l).unwrap();
        w.write_sample(r).unwrap();
    }
    drop(w);

    let (samples, sr): (Vec<f32>, u32) = load_audio(&path).unwrap();
    assert_eq!(sr, SR);
    assert_eq!(samples.len(), SR as usize); // still one channel worth of samples
}

#[test]
fn load_audio_missing_file_errors() {
    assert!(load_audio("/nonexistent/missing.wav").is_err());
}

// ── audio: compute_spectrogram ───────────────────────────────────────────────

#[test]
fn spectrogram_non_negative_magnitudes() {
    let samples = sine(440.0, 1.0);
    let spec = compute_spectrogram(&samples, SR, WINDOW_SIZE, HOP_SIZE);
    assert!(spec.data.iter().all(|&v| v >= 0.0));
}

#[test]
fn spectrogram_shape_consistent() {
    let samples = sine(440.0, 1.0);
    let spec = compute_spectrogram(&samples, SR, WINDOW_SIZE, HOP_SIZE);
    let n_bins = WINDOW_SIZE / 2 + 1;
    assert_eq!(spec.n_freqs, n_bins);
    assert_eq!(spec.data.len(), spec.n_freqs * spec.n_frames);
}

#[test]
fn spectrogram_sine_peak_at_correct_bin() {
    // The frequency bin with the most energy should be close to 440 Hz.
    let samples = sine(440.0, 2.0);
    let spec = compute_spectrogram(&samples, SR, WINDOW_SIZE, HOP_SIZE);

    // Sum energy across time frames for each freq bin.
    let energy: Vec<f32> = (0..spec.n_freqs)
        .map(|fi| spec.row(fi).iter().sum::<f32>())
        .collect();
    let dominant_bin = energy
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, _)| i)
        .unwrap();

    let bin_hz = dominant_bin as f32 * SR as f32 / WINDOW_SIZE as f32;
    assert!(
        (bin_hz - 440.0).abs() < 20.0,
        "dominant bin {bin_hz:.1} Hz is too far from 440 Hz"
    );
}

// ── fingerprint: find_peaks ───────────────────────────────────────────────────

use shazam::audio::Spectrogram;

fn make_spec(n_freqs: usize, n_frames: usize, data: Vec<f32>) -> Spectrogram {
    Spectrogram { data, n_freqs, n_frames }
}

fn zeros_spec(n_freqs: usize, n_frames: usize) -> Spectrogram {
    make_spec(n_freqs, n_frames, vec![0.0f32; n_freqs * n_frames])
}

fn set(spec: &mut Spectrogram, freq: usize, frame: usize, val: f32) {
    spec.data[freq * spec.n_frames + frame] = val;
}

#[test]
fn find_peaks_returns_vec_of_pairs() {
    let samples = sine(440.0, 2.0);
    let spec = compute_spectrogram(&samples, SR, WINDOW_SIZE, HOP_SIZE);
    let peaks = find_peaks(&spec);
    assert!(!peaks.is_empty());
    for (f, t) in &peaks {
        assert!(*f < spec.n_freqs);
        assert!(*t < spec.n_frames);
    }
}

#[test]
fn find_peaks_empty_spectrogram_yields_none() {
    let spec = zeros_spec(512, 100);
    assert!(find_peaks(&spec).is_empty());
}

#[test]
fn find_peaks_single_impulse_is_detected() {
    let mut spec = zeros_spec(64, 64);
    set(&mut spec, 32, 32, 100.0); // well above MIN_AMPLITUDE
    let peaks = find_peaks(&spec);
    assert!(peaks.contains(&(32, 32)));
}

#[test]
fn find_peaks_weak_bin_ignored() {
    let mut spec = zeros_spec(64, 64);
    set(&mut spec, 10, 10, 0.001); // below MIN_AMPLITUDE (0.01)
    set(&mut spec, 40, 40, 50.0);  // well above, far enough away to be its own peak
    let peaks = find_peaks(&spec);
    assert!(!peaks.contains(&(10, 10)));
    assert!(peaks.contains(&(40, 40)));
}

// ── fingerprint: generate_hashes ─────────────────────────────────────────────

#[test]
fn generate_hashes_non_empty_for_sufficient_peaks() {
    let peaks: Vec<(usize, usize)> = (0..30).map(|i| (i * 10, i * 3)).collect();
    assert!(!generate_hashes(&peaks).is_empty());
}

#[test]
fn generate_hashes_empty_input() {
    assert!(generate_hashes(&[]).is_empty());
}

#[test]
fn generate_hashes_single_peak_yields_nothing() {
    assert!(generate_hashes(&[(100, 5)]).is_empty());
}

#[test]
fn generate_hashes_correct_length() {
    let peaks: Vec<(usize, usize)> = (0..20).map(|i| (i * 5, i * 2)).collect();
    for (h, _) in generate_hashes(&peaks) {
        assert_eq!(h.len(), HASH_LENGTH, "hash has wrong length");
    }
}

#[test]
fn generate_hashes_offset_is_anchor_time() {
    let peaks = vec![(0usize, 0usize), (10, 5), (20, 10)];
    let peak_times: std::collections::HashSet<i64> = peaks.iter().map(|&(_, t)| t as i64).collect();
    for (_, offset) in generate_hashes(&peaks) {
        assert!(peak_times.contains(&offset), "offset {offset} is not an anchor time");
    }
}

#[test]
fn generate_hashes_respects_time_delta_max() {
    // Two peaks separated by more than TIME_DELTA_MAX should not be paired.
    let peaks = vec![(0usize, 0usize), (0, (TIME_DELTA_MAX + 1) as usize)];
    assert!(generate_hashes(&peaks).is_empty());
}

// ── fingerprint: fingerprint_audio ───────────────────────────────────────────

#[test]
fn fingerprint_audio_non_empty() {
    let samples = sine(440.0, 3.0);
    let prints = fingerprint_audio(&samples, SR, WINDOW_SIZE, HOP_SIZE);
    assert!(!prints.is_empty());
}

#[test]
fn fingerprint_audio_reproducible() {
    let samples = sine(440.0, 2.0);
    let a = fingerprint_audio(&samples, SR, WINDOW_SIZE, HOP_SIZE);
    let b = fingerprint_audio(&samples, SR, WINDOW_SIZE, HOP_SIZE);
    assert_eq!(a, b);
}

#[test]
fn fingerprint_audio_distinct_signals_differ() {
    let s1 = sine(440.0, 3.0);
    let s2 = sine(880.0, 3.0);
    let h1: std::collections::HashSet<_> =
        fingerprint_audio(&s1, SR, WINDOW_SIZE, HOP_SIZE).into_iter().map(|(h, _)| h).collect();
    let h2: std::collections::HashSet<_> =
        fingerprint_audio(&s2, SR, WINDOW_SIZE, HOP_SIZE).into_iter().map(|(h, _)| h).collect();
    let overlap = h1.intersection(&h2).count();
    let min_size = h1.len().min(h2.len());
    assert!(
        overlap < min_size / 10,
        "too much overlap ({overlap}) between distinct tones"
    );
}

// ── recognize ────────────────────────────────────────────────────────────────

#[test]
fn recognize_exact_match() {
    let db = tmp_db();
    let samples = sine(440.0, 5.0);
    register(&db, "Song A", &samples);
    let result = recognize(&samples, SR, &db).unwrap();
    assert!(result.is_some());
    assert_eq!(result.unwrap().song.name, "Song A");
}

#[test]
fn recognize_partial_clip_matches_full_track() {
    let db = tmp_db();
    let full = sine(440.0, 10.0);
    // 3-second excerpt starting at 3 s
    let clip = full[SR as usize * 3..SR as usize * 6].to_vec();
    register(&db, "Song B", &full);
    let result = recognize(&clip, SR, &db).unwrap();
    assert!(result.is_some());
    assert_eq!(result.unwrap().song.name, "Song B");
}

#[test]
fn recognize_unregistered_signal_returns_none() {
    let db = tmp_db();
    register(&db, "Song C", &sine(440.0, 5.0));
    // Tiny-amplitude noise is unlikely to produce MIN_MATCH_COUNT coherent hits.
    let noise: Vec<f32> = (0..SR as usize * 3).map(|i| (i as f32 * 0.00001).sin() * 0.001).collect();
    assert!(recognize(&noise, SR, &db).unwrap().is_none());
}

#[test]
fn recognize_correct_song_from_multiple() {
    let db = tmp_db();
    let freqs = [220.0f32, 440.0, 880.0, 1320.0];
    for (i, &freq) in freqs.iter().enumerate() {
        register(&db, &format!("Song {}", i + 1), &sine(freq, 5.0));
    }
    let result = recognize(&sine(880.0, 5.0), SR, &db).unwrap();
    assert!(result.is_some());
    assert_eq!(result.unwrap().song.name, "Song 3");
}

#[test]
fn recognize_match_count_above_minimum() {
    let db = tmp_db();
    let samples = sine(440.0, 5.0);
    register(&db, "Song D", &samples);
    let result = recognize(&samples, SR, &db).unwrap().unwrap();
    assert!(result.match_count >= MIN_MATCH_COUNT);
}

#[test]
fn recognize_empty_database_returns_none() {
    let db = tmp_db();
    assert!(recognize(&sine(440.0, 3.0), SR, &db).unwrap().is_none());
}

// ── database ─────────────────────────────────────────────────────────────────

#[test]
fn database_song_exists() {
    let db = tmp_db();
    assert!(!db.song_exists("X").unwrap());
    db.add_song("X", None).unwrap();
    assert!(db.song_exists("X").unwrap());
}

#[test]
fn database_list_songs_ordered() {
    let db = tmp_db();
    db.add_song("Alpha", None).unwrap();
    db.add_song("Beta", None).unwrap();
    let songs = db.list_songs().unwrap();
    assert_eq!(songs.len(), 2);
    assert_eq!(songs[0].name, "Alpha");
    assert_eq!(songs[1].name, "Beta");
}

#[test]
fn database_get_song_round_trip() {
    let db = tmp_db();
    let id = db.add_song("My Song", Some("/some/path.wav")).unwrap();
    let song = db.get_song(id).unwrap().unwrap();
    assert_eq!(song.name, "My Song");
    assert_eq!(song.path.as_deref(), Some("/some/path.wav"));
}
