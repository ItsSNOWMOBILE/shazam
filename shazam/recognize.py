"""Recognition engine: match a query clip against the fingerprint database.

Matching works by computing, for each database fingerprint that shares a hash
with the query, the time offset delta between the database anchor time and the
query anchor time:

    delta = t_database - t_query

For a true match the same song at the same position will produce many query
fingerprints that all land on the same delta. Grouping by (song_id, delta) and
choosing the group with the highest count gives us both the song identity and
the temporal alignment. Songs with fewer than MIN_MATCH_COUNT coherent hits
are treated as non-matches to keep false-positive rates low.
"""

from collections import defaultdict

import numpy as np

from .database import Database
from .fingerprint import fingerprint_audio

# Minimum number of time-aligned fingerprint collisions required before a
# candidate song is considered a valid match. Raising this makes the recogniser
# more conservative; lower values help with very short or noisy clips.
MIN_MATCH_COUNT = 5


def recognize(
    samples: np.ndarray,
    sr: int,
    db: Database,
) -> dict | None:
    """Identify the best matching song for an audio clip.

    Args:
        samples: Mono float32 audio samples for the query clip.
        sr:      Sample rate of *samples* in Hz.
        db:      Fingerprint database to search.

    Returns:
        A song dict (keys: ``id``, ``name``, ``path``, ``match_count``,
        ``offset``) for the best match, or ``None`` when no song clears
        the minimum match threshold.
    """
    query_prints = fingerprint_audio(samples, sr)
    if not query_prints:
        return None

    # Build a hash -> [t_query, ...] lookup for all query fingerprints.
    query_map: dict[str, list[int]] = defaultdict(list)
    for h, t_query in query_prints:
        query_map[h].append(t_query)

    db_rows = db.lookup(list(query_map.keys()))
    if not db_rows:
        return None

    # Accumulate votes. Each (song_id, delta) pair gets one vote per
    # aligned fingerprint pair.
    votes: dict[tuple[int, int], int] = defaultdict(int)
    for h, t_db, song_id in db_rows:
        for t_query in query_map[h]:
            delta = t_db - t_query
            votes[(song_id, delta)] += 1

    if not votes:
        return None

    best_key = max(votes, key=lambda k: votes[k])
    best_song_id, best_delta = best_key
    best_count = votes[best_key]

    if best_count < MIN_MATCH_COUNT:
        return None

    song = db.get_song(best_song_id)
    if song is None:
        return None

    song["match_count"] = best_count
    song["offset"] = best_delta
    return song
