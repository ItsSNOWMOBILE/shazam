/// SQLite-backed storage for songs and their fingerprints.
use anyhow::Result;
use rusqlite::{params, Connection};

const SCHEMA: &str = "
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
";

pub struct Song {
    pub id: i64,
    pub name: String,
    pub path: Option<String>,
}

pub struct Database {
    pub path: String,
}

impl Database {
    pub fn new(path: &str) -> Result<Self> {
        let db = Database {
            path: path.to_string(),
        };
        db.init_schema()?;
        Ok(db)
    }

    fn connect(&self) -> Result<Connection> {
        Ok(Connection::open(&self.path)?)
    }

    fn init_schema(&self) -> Result<()> {
        self.connect()?.execute_batch(SCHEMA)?;
        Ok(())
    }

    // ── Write operations ──────────────────────────────────────────────────────

    pub fn add_song(&self, name: &str, path: Option<&str>) -> Result<i64> {
        let conn = self.connect()?;
        conn.execute(
            "INSERT INTO songs (name, path) VALUES (?1, ?2)",
            params![name, path],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub fn store_fingerprints(&self, song_id: i64, fingerprints: &[(String, i64)]) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO fingerprints (hash, offset, song_id) VALUES (?1, ?2, ?3)",
            )?;
            for (hash, offset) in fingerprints {
                stmt.execute(params![hash, offset, song_id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    // ── Read operations ───────────────────────────────────────────────────────

    pub fn lookup(&self, hashes: &[String]) -> Result<Vec<(String, i64, i64)>> {
        if hashes.is_empty() {
            return Ok(vec![]);
        }

        let conn = self.connect()?;
        let placeholders = hashes.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT hash, offset, song_id FROM fingerprints WHERE hash IN ({placeholders})"
        );

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(hashes.iter()), |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })?;

        rows.map(|r| Ok(r?)).collect()
    }

    pub fn get_song(&self, song_id: i64) -> Result<Option<Song>> {
        let conn = self.connect()?;
        let mut stmt =
            conn.prepare("SELECT id, name, path FROM songs WHERE id = ?1")?;
        let mut rows = stmt.query_map(params![song_id], |row| {
            Ok(Song {
                id: row.get(0)?,
                name: row.get(1)?,
                path: row.get(2)?,
            })
        })?;
        Ok(rows.next().transpose()?)
    }

    pub fn list_songs(&self) -> Result<Vec<Song>> {
        let conn = self.connect()?;
        let mut stmt =
            conn.prepare("SELECT id, name, path FROM songs ORDER BY id")?;
        let rows = stmt.query_map([], |row| {
            Ok(Song {
                id: row.get(0)?,
                name: row.get(1)?,
                path: row.get(2)?,
            })
        })?;
        rows.map(|r| Ok(r?)).collect()
    }

    pub fn song_exists(&self, name: &str) -> Result<bool> {
        let conn = self.connect()?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM songs WHERE name = ?1",
            params![name],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }
}
