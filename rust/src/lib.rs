//! pokax: Rust exact Pokémon Champions battle core with PkAI protocol & static-shape RL buffers.

pub mod batch;
pub mod dex;
mod dispatch;
pub mod encode;
pub mod engine;
pub mod physics;
pub mod pkai;
pub mod rng;
pub mod rollout;
pub mod ruleset;
pub mod state;
pub mod tracker;

#[cfg(feature = "python")]
pub mod python;
