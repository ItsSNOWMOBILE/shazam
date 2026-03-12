"""Command-line interface for the Shazam fingerprinting tool.

Usage examples::

    # Register a song
    shazam register song.wav "Artist - Title"

    # Identify a recorded clip
    shazam recognize clip.wav

    # List all registered songs
    shazam list

    # Use a custom database path
    shazam --db /data/music.db register song.wav "Artist - Title"
"""

import argparse
import sys

from .audio import load_audio
from .database import Database
from .fingerprint import fingerprint_audio
from .recognize import recognize


def cmd_register(args: argparse.Namespace, db: Database) -> int:
    """Register an audio file into the database."""
    if db.song_exists(args.name):
        print(f"'{args.name}' is already registered.")
        return 1

    try:
        samples, sr = load_audio(args.file)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    song_id = db.add_song(args.name, args.file)
    prints = fingerprint_audio(samples, sr)
    db.store_fingerprints(song_id, prints)

    print(f"Registered '{args.name}' ({len(prints):,} fingerprints).")
    return 0


def cmd_recognize(args: argparse.Namespace, db: Database) -> int:
    """Identify the best match for an audio clip."""
    try:
        samples, sr = load_audio(args.file)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    result = recognize(samples, sr, db)
    if result is None:
        print("No match found.")
        return 1

    print(f"Match: {result['name']}  (score: {result['match_count']})")
    return 0


def cmd_list(args: argparse.Namespace, db: Database) -> int:
    """Print all songs currently in the database."""
    songs = db.list_songs()
    if not songs:
        print("No songs registered.")
        return 0

    width = len(str(songs[-1]["id"]))
    for song in songs:
        path_note = f"  [{song['path']}]" if song["path"] else ""
        print(f"  {song['id']:>{width}}.  {song['name']}{path_note}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shazam",
        description="Audio fingerprinting and recognition tool.",
    )
    parser.add_argument(
        "--db",
        default="shazam.db",
        metavar="PATH",
        help="Path to the fingerprint database (default: shazam.db).",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    reg = sub.add_parser("register", help="Register a song into the database.")
    reg.add_argument("file", help="Path to the audio file (WAV).")
    reg.add_argument("name", help="Song name to store.")

    rec = sub.add_parser("recognize", help="Identify a recorded audio clip.")
    rec.add_argument("file", help="Path to the audio clip (WAV).")

    sub.add_parser("list", help="List all registered songs.")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    db = Database(args.db)

    handlers = {
        "register": cmd_register,
        "recognize": cmd_recognize,
        "list": cmd_list,
    }
    sys.exit(handlers[args.command](args, db))
