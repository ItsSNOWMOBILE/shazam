use anyhow::Result;
use clap::{Parser, Subcommand};

use shazam::audio::{load_audio, HOP_SIZE, WINDOW_SIZE};
use shazam::database::Database;
use shazam::fingerprint::fingerprint_audio;
use shazam::recognize::recognize;

#[derive(Parser)]
#[command(name = "shazam", about = "Audio fingerprinting and recognition tool.")]
struct Cli {
    /// Path to the fingerprint database.
    #[arg(long, default_value = "shazam.db")]
    db: String,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Register a song into the database.
    Register {
        /// Path to the audio file (WAV).
        file: String,
        /// Song name to store.
        name: String,
    },
    /// Identify a recorded audio clip.
    Recognize {
        /// Path to the audio clip (WAV).
        file: String,
    },
    /// List all registered songs.
    List,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let db = Database::new(&cli.db)?;

    match cli.command {
        Command::Register { file, name } => cmd_register(&file, &name, &db),
        Command::Recognize { file } => cmd_recognize(&file, &db),
        Command::List => cmd_list(&db),
    }
}

fn cmd_register(file: &str, name: &str, db: &Database) -> Result<()> {
    if db.song_exists(name)? {
        eprintln!("'{name}' is already registered.");
        std::process::exit(1);
    }

    let (samples, sr) = load_audio(file)?;
    let song_id = db.add_song(name, Some(file))?;
    let prints = fingerprint_audio(&samples, sr, WINDOW_SIZE, HOP_SIZE);
    db.store_fingerprints(song_id, &prints)?;

    println!("Registered '{name}' ({} fingerprints).", prints.len());
    Ok(())
}

fn cmd_recognize(file: &str, db: &Database) -> Result<()> {
    let (samples, sr) = load_audio(file)?;

    match recognize(&samples, sr, db)? {
        None => {
            println!("No match found.");
            std::process::exit(1);
        }
        Some(m) => {
            println!(
                "Match: {}  (score: {}, offset: {} frames)",
                m.song.name, m.match_count, m.offset
            );
        }
    }
    Ok(())
}

fn cmd_list(db: &Database) -> Result<()> {
    let songs = db.list_songs()?;
    if songs.is_empty() {
        println!("No songs registered.");
        return Ok(());
    }

    let width = songs.last().map(|s| s.id.to_string().len()).unwrap_or(1);
    for song in &songs {
        let path_note = song
            .path
            .as_deref()
            .map(|p| format!("  [{p}]"))
            .unwrap_or_default();
        println!("  {:>width$}.  {}{path_note}", song.id, song.name);
    }
    Ok(())
}
