"""Integration tests for the recognition pipeline."""

import numpy as np
import pytest

from shazam.audio import SAMPLE_RATE
from shazam.database import Database
from shazam.fingerprint import fingerprint_audio
from shazam.recognize import MIN_MATCH_COUNT, recognize


def _sine(freq: float, duration: float = 5.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def _register(db: Database, name: str, samples: np.ndarray) -> int:
    song_id = db.add_song(name)
    db.store_fingerprints(song_id, fingerprint_audio(samples, SAMPLE_RATE))
    return song_id


@pytest.fixture
def db(tmp_path):
    return Database(str(tmp_path / "test.db"))


class TestRecognize:
    def test_exact_match(self, db):
        samples = _sine(440.0)
        _register(db, "Song A", samples)

        result = recognize(samples, SAMPLE_RATE, db)

        assert result is not None
        assert result["name"] == "Song A"

    def test_partial_clip_matches_full_track(self, db):
        full = _sine(440.0, duration=10.0)
        clip = full[SAMPLE_RATE * 3: SAMPLE_RATE * 6]  # 3-second excerpt

        _register(db, "Song B", full)

        result = recognize(clip, SAMPLE_RATE, db)

        assert result is not None
        assert result["name"] == "Song B"

    def test_unregistered_signal_returns_none(self, db):
        _register(db, "Song C", _sine(440.0))

        # Pure noise has a negligible chance of producing MIN_MATCH_COUNT
        # coherent hits against a sine-wave fingerprint database.
        rng = np.random.default_rng(42)
        noise = rng.random(SAMPLE_RATE * 3).astype(np.float32) * 0.001

        result = recognize(noise, SAMPLE_RATE, db)

        assert result is None

    def test_correct_song_selected_from_multiple(self, db):
        freqs = [220.0, 440.0, 880.0, 1320.0]
        for i, freq in enumerate(freqs, start=1):
            _register(db, f"Song {i}", _sine(freq))

        target = _sine(880.0)
        result = recognize(target, SAMPLE_RATE, db)

        assert result is not None
        assert result["name"] == "Song 3"

    def test_match_count_above_minimum(self, db):
        samples = _sine(440.0)
        _register(db, "Song D", samples)

        result = recognize(samples, SAMPLE_RATE, db)

        assert result is not None
        assert result["match_count"] >= MIN_MATCH_COUNT

    def test_empty_database_returns_none(self, db):
        result = recognize(_sine(440.0), SAMPLE_RATE, db)
        assert result is None

    def test_result_contains_expected_keys(self, db):
        samples = _sine(440.0)
        _register(db, "Song E", samples)

        result = recognize(samples, SAMPLE_RATE, db)

        assert result is not None
        assert {"id", "name", "path", "match_count", "offset"} <= result.keys()
