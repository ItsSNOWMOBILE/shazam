/// Recognition engine: match a query clip against the fingerprint database.
///
/// For each database fingerprint sharing a hash with the query we compute
///   delta = t_database - t_query
/// A true match produces many query fingerprints that land on the same delta.
/// We pick the (song_id, delta) pair with the most votes.
use std::collections::HashMap;

use anyhow::Result;

use crate::audio::{HOP_SIZE, WINDOW_SIZE};
use crate::database::{Database, Song};
use crate::fingerprint::fingerprint_audio;

/// Minimum coherent fingerprint collisions required for a valid match.
pub const MIN_MATCH_COUNT: usize = 5;

pub struct Match {
    pub song: Song,
    pub match_count: usize,
    pub offset: i64,
}

pub fn recognize(samples: &[f32], sr: u32, db: &Database) -> Result<Option<Match>> {
    let query_prints = fingerprint_audio(samples, sr, WINDOW_SIZE, HOP_SIZE);
    if query_prints.is_empty() {
        return Ok(None);
    }

    // hash -> [t_query, ...]
    let mut query_map: HashMap<String, Vec<i64>> = HashMap::new();
    for (h, t) in &query_prints {
        query_map.entry(h.clone()).or_default().push(*t);
    }

    let hashes: Vec<String> = query_map.keys().cloned().collect();
    let db_rows = db.lookup(&hashes)?;
    if db_rows.is_empty() {
        return Ok(None);
    }

    // Accumulate votes on (song_id, delta).
    let mut votes: HashMap<(i64, i64), usize> = HashMap::new();
    for (h, t_db, song_id) in &db_rows {
        if let Some(t_queries) = query_map.get(h) {
            for t_query in t_queries {
                let delta = t_db - t_query;
                *votes.entry((*song_id, delta)).or_default() += 1;
            }
        }
    }

    let Some((&(best_song_id, best_delta), &best_count)) =
        votes.iter().max_by_key(|(_, &v)| v)
    else {
        return Ok(None);
    };

    if best_count < MIN_MATCH_COUNT {
        return Ok(None);
    }

    Ok(db.get_song(best_song_id)?.map(|song| Match {
        song,
        match_count: best_count,
        offset: best_delta,
    }))
}
