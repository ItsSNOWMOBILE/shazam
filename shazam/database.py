"""SQLite-backed storage for songs and their fingerprints."""

import sqlite3
from contextlib import contextmanager
from typing import Generator

_SCHEMA = """
CREATE TABLE IF NOT EXISTS songs (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    name    TEXT NOT NULL,
    path    TEXT
);

CREATE TABLE IF NOT EXISTS fingerprints (
    hash    TEXT    NOT NULL,
    offset  INTEGER NOT NULL,
    song_id INTEGER NOT NULL REFERENCES songs(id)
);

CREATE INDEX IF NOT EXISTS idx_fingerprints_hash ON fingerprints (hash);
"""


class Database:
    """Thin wrapper around an SQLite database that stores fingerprint data.

    All public methods open and close their own connection so the object
    can be shared across threads without external locking. Each write
    operation is wrapped in an implicit transaction and committed before
    the connection is released.

    Args:
        path: Filesystem path to the SQLite file. Defaults to
              ``shazam.db`` in the current working directory.
    """

    def __init__(self, path: str = "shazam.db") -> None:
        self.path = path
        self._init_schema()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add_song(self, name: str, path: str | None = None) -> int:
        """Insert a song record and return its auto-assigned ID.

        Args:
            name: Human-readable song title.
            path: Optional path to the source audio file.

        Returns:
            The ``rowid`` of the newly inserted row.
        """
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO songs (name, path) VALUES (?, ?)", (name, path)
            )
            return cur.lastrowid  # type: ignore[return-value]

    def store_fingerprints(
        self, song_id: int, fingerprints: list[tuple[str, int]]
    ) -> None:
        """Bulk-insert fingerprint rows for the given song.

        Args:
            song_id:      Primary key of the song these fingerprints belong to.
            fingerprints: Iterable of (hash_hex, time_offset) pairs as
                          returned by :func:`~shazam.fingerprint.generate_hashes`.
        """
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO fingerprints (hash, offset, song_id) VALUES (?, ?, ?)",
                [(h, offset, song_id) for h, offset in fingerprints],
            )

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def lookup(self, hashes: list[str]) -> list[tuple[str, int, int]]:
        """Return all fingerprint rows whose hash appears in *hashes*.

        Args:
            hashes: List of hash strings to query.

        Returns:
            List of (hash, db_offset, song_id) tuples.
        """
        if not hashes:
            return []
        placeholders = ",".join("?" * len(hashes))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT hash, offset, song_id "
                f"FROM fingerprints WHERE hash IN ({placeholders})",
                hashes,
            ).fetchall()
        return [(row["hash"], row["offset"], row["song_id"]) for row in rows]

    def get_song(self, song_id: int) -> dict | None:
        """Fetch a single song record by primary key."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, path FROM songs WHERE id = ?", (song_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_songs(self) -> list[dict]:
        """Return all registered songs ordered by insertion ID."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, path FROM songs ORDER BY id"
            ).fetchall()
        return [dict(r) for r in rows]

    def song_exists(self, name: str) -> bool:
        """Return True if a song with the given name is already registered."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM songs WHERE name = ?", (name,)
            ).fetchone()
        return row is not None
