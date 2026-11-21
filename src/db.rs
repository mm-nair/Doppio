use crate::opponent::{OpponentBook, OpponentProfile};
use anyhow::Result;
use rusqlite::{params, Connection};
use std::path::Path;

pub struct DoppioDb {
    conn: Connection,
}

impl DoppioDb {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS opponents (
                 name_key TEXT PRIMARY KEY,
                 display_name TEXT NOT NULL,
                 hands_observed INTEGER NOT NULL,
                 profile_json TEXT NOT NULL,
                 updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
             );
             CREATE TABLE IF NOT EXISTS hands (
                 hand_id TEXT PRIMARY KEY,
                 table_id TEXT,
                 hero_cards TEXT,
                 board TEXT,
                 position TEXT,
                 pot INTEGER,
                 delta_chips INTEGER,
                 hero_stack_end INTEGER,
                 table_ev REAL,
                 opponents_json TEXT,
                 strategy_version TEXT NOT NULL DEFAULT 'v1.0',
                 created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
             );",
        )?;
        // Non-breaking migration for existing v1.0 databases
        let _ = conn.execute(
            "ALTER TABLE hands ADD COLUMN strategy_version TEXT NOT NULL DEFAULT 'v1.0'",
            [],
        );
        Ok(Self { conn })
    }

    pub fn load_all_opponents(&self) -> Result<OpponentBook> {
        let mut book = OpponentBook::default();
        let mut stmt = self
            .conn
            .prepare("SELECT name_key, profile_json FROM opponents")?;
        let rows = stmt.query_map([], |row| {
            let key: String = row.get(0)?;
            let json: String = row.get(1)?;
            Ok((key, json))
        })?;
        for r in rows {
            if let Ok((key, json)) = r {
                if let Ok(mut prof) = serde_json::from_str::<OpponentProfile>(&json) {
                    // Auto-heal legacy v1-v4 corrupted three_bet records where record(false) was missing
                    if prof.three_bet.opps >= 1.5 && prof.three_bet.hits >= prof.three_bet.opps * 0.985 {
                        prof.three_bet = crate::opponent::EwmaRate::default();
                    }
                    book.profiles.insert(key, prof);
                }
            }
        }
        Ok(book)
    }

    pub fn save_opponent(&self, profile: &OpponentProfile) -> Result<()> {
        let key = profile.name.to_lowercase();
        let json = serde_json::to_string(profile)?;
        self.conn.execute(
            "INSERT INTO opponents (name_key, display_name, hands_observed, profile_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, CURRENT_TIMESTAMP)
             ON CONFLICT(name_key) DO UPDATE SET
                 display_name = excluded.display_name,
                 hands_observed = excluded.hands_observed,
                 profile_json = excluded.profile_json,
                 updated_at = CURRENT_TIMESTAMP",
            params![key, profile.name, profile.hands_observed as i64, json],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_hand(
        &self,
        hand_id: &str,
        table_id: &str,
        hero_cards: &str,
        board: &str,
        position: &str,
        pot: i64,
        delta_chips: i64,
        hero_stack_end: i64,
        table_ev: f64,
        opponents: &[String],
        strategy_version: &str,
    ) -> Result<()> {
        let opps_json = serde_json::to_string(opponents)?;
        self.conn.execute(
            "INSERT OR REPLACE INTO hands
             (hand_id, table_id, hero_cards, board, position, pot, delta_chips, hero_stack_end, table_ev, opponents_json, strategy_version)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                hand_id,
                table_id,
                hero_cards,
                board,
                position,
                pot,
                delta_chips,
                hero_stack_end,
                table_ev,
                opps_json,
                strategy_version
            ],
        )?;
        Ok(())
    }
}
