//! Run with cargo run --release --example throughput -- [games] [headless|outcome] [first_game_id]
mod common;

use pokax::engine::EmitMode;
use std::time::Instant;

fn main() {
    let games: usize = std::env::args()
        .nth(1)
        .map_or(100000, |n| n.parse().unwrap());
    assert!(games > 0);
    let mode = match std::env::args().nth(2).as_deref() {
        None | Some("headless") => EmitMode::Headless,
        Some("outcome") => EmitMode::OutcomeOnly,
        _ => panic!("expected headless or outcome"),
    };
    // Independent streams per game keep results stable across schedules and shards.
    let first: u64 = std::env::args().nth(3).map_or(0, |id| id.parse().unwrap());
    first
        .checked_add((games - 1) as u64)
        .expect("game ID overflow");
    let batch = common::training_pool();
    let threads = rayon::current_num_threads();
    let t = Instant::now();
    let stats = batch
        .simulate_random(games as u64, 42, first, mode)
        .unwrap();
    let dt = t.elapsed().as_secs_f64();
    assert_eq!(stats.p1_wins + stats.p2_wins + stats.draws, games as u64);
    println!(
        "{mode:?}, {threads} threads, {games} games starting at {first}, {} p1 wins, {} p2 wins, {} draws, {} turns, {} steps in {dt:.3}s, {:.0} games/s, {:.0} steps/s",
        stats.p1_wins, stats.p2_wins, stats.draws, stats.turns, stats.steps,
        games as f64 / dt, stats.steps as f64 / dt,
    );
}
