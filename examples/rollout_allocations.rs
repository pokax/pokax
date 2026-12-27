//! Diagnostic only. Count system allocation requests during one rollout batch.
//! Run with RAYON_NUM_THREADS=1 to compare against the fixed single-worker baseline.
mod common;

use pokax::{
    engine::{BattleEngine, EmitMode, OutcomeEngine},
    state::{MoveSlot, PokemonState, SideState},
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAllocator;

static REQUESTS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

// SAFETY: allocation and deallocation are forwarded unchanged to System.
// The counter does not allocate or panic. Default realloc also uses alloc.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        REQUESTS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn main() {
    let batch = common::training_pool();
    let threads = rayon::current_num_threads();
    let games = 10_000;
    REQUESTS.store(0, Ordering::Relaxed);
    let stats = batch
        .simulate_random(games, 42, 0, EmitMode::OutcomeOnly)
        .unwrap();
    let requests = REQUESTS.load(Ordering::Relaxed);
    assert_eq!(stats.p1_wins + stats.p2_wins + stats.draws, games);
    println!(
        "bytes: slot={} pokemon={} side={} tracked={} outcome={}",
        size_of::<MoveSlot>(),
        size_of::<PokemonState>(),
        size_of::<SideState>(),
        size_of::<BattleEngine>(),
        size_of::<OutcomeEngine>()
    );
    println!("{threads} threads, {games} games, {requests} requests, {:.4} allocations/game including worker setup",
        requests as f64 / games as f64);
}
