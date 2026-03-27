# Shazam

An audio fingerprinting and recognition engine written in Rust. Identifies songs from short audio clips using constellation-map fingerprinting based on [Wang (2003)](https://www.ee.columbia.edu/~dpwe/papers/Wang03-shazam.pdf).

Register songs into a local SQLite database, then recognize them from partial recordings in milliseconds.

## Features

- **Audio Fingerprinting** -- Constellation-map algorithm with SHA-1 hashing for robust, compact fingerprints
- **Song Recognition** -- Time-offset alignment voting identifies songs from ~5-second clips
- **Parallel Processing** -- STFT computation parallelized via [rayon](https://github.com/rayon-rs/rayon) for multi-core throughput
- **Multiple Formats** -- Reads Int16, Int32, and Float32 WAV files; stereo automatically downmixed to mono
- **Persistent Storage** -- SQLite-backed fingerprint database (bundled, no system dependency)
- **Comprehensive Tests** -- 29 integration tests covering audio loading, peak detection, hashing, recognition, and database operations

## Quick Start

### Prerequisites

- **Rust 1.70+** with Cargo
- **C compiler** (for bundled SQLite)

### Build

```bash
cargo build --release
```

### Install

```bash
cargo install --path .
```

## Usage

```
shazam [OPTIONS] <COMMAND>
```

### Register a Song

```bash
shazam register song.wav "Bohemian Rhapsody"
# => Registered 'Bohemian Rhapsody' (4523 fingerprints).
```

### Recognize a Clip

```bash
shazam recognize snippet.wav
# => Match: Bohemian Rhapsody (score: 47, offset: 2048 frames)
```

Exits with code 1 if no match is found.

### List Registered Songs

```bash
shazam list
# =>   1.  Bohemian Rhapsody  [song.wav]
# =>   2.  Hotel California
```

### Custom Database Path

```bash
shazam --db music.db register song.wav "Title"
shazam --db music.db recognize clip.wav
```

Default database: `shazam.db` in the current directory.

## How It Works

```
WAV File ─► Audio Loading ─► STFT Spectrogram ─► Peak Detection ─► Hash Generation ─► Database
                                                                                         │
Clip ─► Same Pipeline ─► Hash Lookup ─► Time-Offset Voting ─► Best Match ◄──────────────┘
```

### 1. Audio Loading & Spectrogram

Audio is loaded from WAV files, converted to mono, and normalized to `[-1.0, 1.0]`. A Short-Time Fourier Transform (STFT) with a Hann window produces a magnitude spectrogram stored in a flat row-major array for cache efficiency.

| Parameter     | Value | Description                         |
|---------------|-------|-------------------------------------|
| `WINDOW_SIZE` | 4096  | FFT window length (~93 ms @ 44.1 kHz) |
| `HOP_SIZE`    | 512   | Frame stride (~11.6 ms)             |

FFT frames are computed in parallel across CPU cores using rayon with a shared `Arc<dyn Fft>` plan.

### 2. Peak Detection

Local maxima are extracted from the spectrogram using a two-pass O(n) sliding-window algorithm with monotonic deques:

1. **Row-wise pass** (parallel): sliding max over the time axis for each frequency bin
2. **Column-wise pass**: sliding max over the frequency axis for each time frame
3. **Collection**: points where the spectrogram value equals the local max and exceeds `MIN_AMPLITUDE` (0.01)

This reduces comparisons from ~233M (naive) to ~1M for a typical 3-second clip.

### 3. Constellation-Map Hashing

Peaks are sorted by time and paired using a fan-out strategy (up to 15 targets per anchor). Each `(freq_anchor, freq_target, delta_time)` triplet is hashed with SHA-1, truncated to 20 hex characters (80 bits). The anchor's time frame is stored as the offset.

| Parameter        | Value | Description                       |
|------------------|-------|-----------------------------------|
| `FAN_VALUE`      | 15    | Max target peaks per anchor       |
| `FREQ_DELTA_MAX` | 200   | Max frequency bin distance        |
| `TIME_DELTA_MIN` | 1     | Min time frame distance           |
| `TIME_DELTA_MAX` | 200   | Max time frame distance           |
| `HASH_LENGTH`    | 20    | Hex characters per hash           |

### 4. Recognition

Query fingerprints are looked up in the database. For each hash match, a time delta `(t_database - t_query)` is computed. Matches that align to the same `(song_id, delta)` vote together. The song with the most votes wins, provided it meets the minimum threshold (`MIN_MATCH_COUNT = 5`).

### Database Schema

```sql
CREATE TABLE songs (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    name  TEXT NOT NULL,
    path  TEXT
);

CREATE TABLE fingerprints (
    hash    TEXT NOT NULL,
    offset  INTEGER NOT NULL,
    song_id INTEGER NOT NULL REFERENCES songs(id)
);

CREATE INDEX idx_fingerprints_hash ON fingerprints (hash);
```

## Project Structure

```
shazam/
├── Cargo.toml              # Dependencies and project metadata
├── src/
│   ├── main.rs             # CLI entry point (register, recognize, list)
│   ├── lib.rs              # Module declarations
│   ├── audio.rs            # WAV loading, mono conversion, parallel STFT
│   ├── fingerprint.rs      # Peak detection, constellation-map hashing
│   ├── database.rs         # SQLite storage and lookup
│   └── recognize.rs        # Time-offset voting recognition engine
├── tests/
│   └── integration.rs      # 29 integration tests
└── python/                 # Legacy Python implementation (reference)
    ├── shazam/
    │   ├── audio.py
    │   ├── fingerprint.py
    │   ├── recognize.py
    │   ├── database.py
    │   └── cli.py
    └── tests/
```

## Dependencies

| Crate      | Version | Purpose                    |
|------------|---------|----------------------------|
| hound      | 3       | WAV file I/O               |
| rustfft    | 6       | FFT computation            |
| rusqlite   | 0.31    | SQLite database (bundled)  |
| sha1       | 0.10    | Fingerprint hashing        |
| hex        | 0.4     | Hex encoding               |
| clap       | 4       | CLI argument parsing       |
| anyhow     | 1       | Error handling             |
| rayon      | 1       | Parallel computation       |

## Testing

```bash
cargo test --all                          # Run all tests
cargo test --test integration             # Integration tests only
cargo test test_recognize -- --nocapture  # Specific test with output
```

Tests cover:

- **Audio** -- WAV loading, format normalization, stereo downmixing, error handling
- **Spectrogram** -- Shape consistency, magnitude non-negativity, frequency bin accuracy
- **Peak Detection** -- Local maxima extraction, amplitude thresholding, boundary conditions
- **Hashing** -- Determinism, hash length, offset correctness, constraint enforcement
- **Recognition** -- Exact match, partial clip match, multi-song discrimination, empty database
- **Database** -- Song storage, fingerprint retrieval, existence checks, listing

All tests use synthetic sine waves and isolated temp databases for full reproducibility.

## Tuning

| Parameter         | Effect of Increasing                                  |
|-------------------|-------------------------------------------------------|
| `MIN_AMPLITUDE`   | Fewer fingerprints, smaller DB, faster but less recall |
| `FAN_VALUE`       | More fingerprints, better recall, slower matching      |
| `MIN_MATCH_COUNT` | Stricter matching, fewer false positives               |
| `PEAK_NEIGHBORHOOD_SIZE` | Fewer, more prominent peaks                   |

## References

- Wang, A. (2003). *An Industrial Strength Audio Search Algorithm.* Proceedings of the 4th International Conference on Music Information Retrieval (ISMIR).
