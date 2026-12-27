//! Deterministic PRNG supporting both:
//! 1. Exact Pokémon Showdown `SodiumRNG` (ChaCha20 with nonce `LibsodiumDRG`)
//!    for bit-exact differential verification against `refsim/server.js`.
//! 2. Fast `Xoshiro256++` (period $2^{256}-1$) with ChaCha20 counter-based domain-separated
//!    key derivation (`from_key`) and Blackman–Vigna `jump()` / `long_jump()` stream splitting
//!    for cycle-free, statistically independent parallel RL self-play.

const SODIUM_NONCE: &[u8; 12] = b"LibsodiumDRG";

/// Domain separator tags for counter-based PRNG key derivation (`Rng::from_key`).
pub const DOMAIN_BATTLE_RNG: u64 = 0x4241_5454_4C45_524E; // "BATTLERN"
pub const DOMAIN_TEAM_SAMPLE: u64 = 0x5445_414D_504F_4F4C; // "TEAMPOOL"

#[derive(Clone, Debug)]
enum Backend {
    Xoshiro([u64; 4]),
    Sodium([u8; 32]),
}

#[derive(Clone, Debug)]
pub struct Rng {
    backend: Backend,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn quarter(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

fn chacha20_block(key: &[u8; 32]) -> [u8; 64] {
    let mut init = [0u32; 16];
    init[..4].copy_from_slice(&[0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574]);
    for i in 0..8 {
        init[4 + i] = u32::from_le_bytes(key[4 * i..4 * i + 4].try_into().unwrap());
    }
    init[12] = 0;
    for i in 0..3 {
        init[13 + i] = u32::from_le_bytes(SODIUM_NONCE[4 * i..4 * i + 4].try_into().unwrap());
    }
    let mut s = init;
    for _ in 0..10 {
        quarter(&mut s, 0, 4, 8, 12);
        quarter(&mut s, 1, 5, 9, 13);
        quarter(&mut s, 2, 6, 10, 14);
        quarter(&mut s, 3, 7, 11, 15);
        quarter(&mut s, 0, 5, 10, 15);
        quarter(&mut s, 1, 6, 11, 12);
        quarter(&mut s, 2, 7, 8, 13);
        quarter(&mut s, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[4 * i..4 * i + 4].copy_from_slice(&s[i].wrapping_add(init[i]).to_le_bytes());
    }
    out
}

impl Rng {
    /// Fast Xoshiro256++ PRNG for self-play seeded from a single `u64` via SplitMix64.
    pub fn from_u64(seed: u64) -> Self {
        let mut st = seed;
        let mut state = [
            splitmix64(&mut st),
            splitmix64(&mut st),
            splitmix64(&mut st),
            splitmix64(&mut st),
        ];
        if state == [0; 4] {
            state[0] = 1;
        }
        Self {
            backend: Backend::Xoshiro(state),
        }
    }

    /// Counter-based, domain-separated 256-bit Xoshiro256++ PRNG derived via 20-round ChaCha20 PRF
    /// from `(root_seed, stream_id, episode_id, domain)`.
    ///
    /// Guarantees:
    /// - Strictly monotonic `episode_id` counter ($2^{64}$ unique episodes per stream, zero short cycles).
    /// - Cryptographically independent 256-bit states across parallel `stream_id`s and `domain`s
    ///   (e.g. `DOMAIN_TEAM_SAMPLE` vs `DOMAIN_BATTLE_RNG`).
    /// - $2^{256} - 1$ intra-episode period (all-zero forbidden state explicitly guarded).
    pub fn from_key(root_seed: u64, stream_id: u64, episode_id: u64, domain: u64) -> Self {
        let mut key = [0u8; 32];
        key[0..8].copy_from_slice(&root_seed.to_le_bytes());
        key[8..16].copy_from_slice(&stream_id.to_le_bytes());
        key[16..24].copy_from_slice(&episode_id.to_le_bytes());
        key[24..32].copy_from_slice(&domain.to_le_bytes());
        let block = chacha20_block(&key);
        let mut state = [
            u64::from_le_bytes(block[0..8].try_into().unwrap()),
            u64::from_le_bytes(block[8..16].try_into().unwrap()),
            u64::from_le_bytes(block[16..24].try_into().unwrap()),
            u64::from_le_bytes(block[24..32].try_into().unwrap()),
        ];
        if state == [0; 4] {
            state[0] = 1;
        }
        Self {
            backend: Backend::Xoshiro(state),
        }
    }

    /// Counter-based, domain-separated Showdown-compatible `SodiumRNG` derived via ChaCha20 PRF.
    pub fn sodium_from_key(root_seed: u64, stream_id: u64, episode_id: u64, domain: u64) -> Self {
        let mut key = [0u8; 32];
        key[0..8].copy_from_slice(&root_seed.to_le_bytes());
        key[8..16].copy_from_slice(&stream_id.to_le_bytes());
        key[16..24].copy_from_slice(&episode_id.to_le_bytes());
        key[24..32].copy_from_slice(&domain.to_le_bytes());
        let block = chacha20_block(&key);
        let mut sodium_key = [0u8; 32];
        sodium_key.copy_from_slice(&block[..32]);
        Self {
            backend: Backend::Sodium(sodium_key),
        }
    }

    /// Advance a Xoshiro256++ stream by $2^{128}$ steps (Blackman–Vigna jump polynomial),
    /// producing provably non-overlapping substreams. For `Sodium`, advances one ChaCha20 rekey.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        self.apply_xoshiro_jump(&JUMP);
    }

    /// Advance a Xoshiro256++ stream by $2^{192}$ steps (Blackman–Vigna long-jump polynomial)
    /// for multi-node distributed training shards.
    pub fn long_jump(&mut self) {
        const LONG_JUMP: [u64; 4] = [
            0x76e1_5d3e_fefd_cbbf,
            0xc500_4e44_1c52_2fb3,
            0x7771_0069_854e_e241,
            0x3910_9bb0_2acb_e635,
        ];
        self.apply_xoshiro_jump(&LONG_JUMP);
    }

    fn apply_xoshiro_jump(&mut self, poly: &[u64; 4]) {
        match &mut self.backend {
            Backend::Xoshiro(s) => {
                let mut acc = [0u64; 4];
                for &word in poly {
                    for b in 0..64 {
                        if (word & (1u64 << b)) != 0 {
                            acc[0] ^= s[0];
                            acc[1] ^= s[1];
                            acc[2] ^= s[2];
                            acc[3] ^= s[3];
                        }
                        let _ = Self::next_xoshiro(s);
                    }
                }
                *s = acc;
            }
            Backend::Sodium(key) => {
                let block = chacha20_block(key);
                key.copy_from_slice(&block[..32]);
            }
        }
    }

    /// Reference Showdown SodiumRNG seeded from `"sodium,<hex>"`.
    pub fn from_showdown_seed(seed: &str) -> Result<Self, String> {
        let hex = seed
            .strip_prefix("sodium,")
            .ok_or_else(|| format!("expected 'sodium,<hex>' seed, got '{seed}'"))?;
        if hex.len() > 64 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(format!("invalid sodium hex seed: '{seed}'"));
        }
        let padded = format!("{hex:0<64}");
        let mut key = [0u8; 32];
        for (i, byte) in key.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&padded[2 * i..2 * i + 2], 16)
                .map_err(|e| format!("hex parse error: {e}"))?;
        }
        Ok(Self {
            backend: Backend::Sodium(key),
        })
    }

    /// Build a deterministic SodiumRNG from a u64 seed (useful for exact Showdown replayability).
    pub fn sodium_from_u64(seed: u64) -> Self {
        let mut st = seed;
        let a = splitmix64(&mut st);
        let b = splitmix64(&mut st);
        let hex = format!("{a:016x}{b:016x}");
        Self::from_showdown_seed(&format!("sodium,{hex}")).unwrap()
    }

    #[cfg(feature = "python")]
    pub(crate) fn xoshiro_state(&self) -> Option<[u64; 4]> {
        match &self.backend {
            Backend::Xoshiro(words) => Some(*words),
            Backend::Sodium(_) => None,
        }
    }

    pub fn showdown_seed(&self) -> Option<String> {
        match &self.backend {
            Backend::Sodium(key) => {
                let mut s = String::with_capacity(7 + 64);
                s.push_str("sodium,");
                for b in key {
                    s.push_str(&format!("{b:02x}"));
                }
                Some(s)
            }
            Backend::Xoshiro(_) => None,
        }
    }

    #[inline]
    fn next_xoshiro(s: &mut [u64; 4]) -> u64 {
        let result = (s[0].wrapping_add(s[3])).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Raw 32-bit unsigned draw matching Showdown `PRNG.rng.next()`.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        match &mut self.backend {
            Backend::Xoshiro(s) => (Self::next_xoshiro(s) >> 32) as u32,
            Backend::Sodium(key) => {
                let block = chacha20_block(key);
                key.copy_from_slice(&block[..32]);
                u32::from_be_bytes(block[32..36].try_into().unwrap())
            }
        }
    }

    /// Uniform integer in `[0, n)` matching Showdown `PRNG.random(n)`.
    #[inline]
    pub fn random(&mut self, n: u32) -> u32 {
        debug_assert!(n > 0);
        ((self.next_u32() as u64 * n as u64) >> 32) as u32
    }

    /// Uniform integer in `[lo, hi)` matching Showdown `PRNG.random(lo, hi)`.
    #[inline]
    pub fn random_range(&mut self, lo: u32, hi: u32) -> u32 {
        lo + self.random(hi - lo)
    }

    /// True with probability `num / den` matching Showdown `PRNG.randomChance(num, den)`.
    #[inline]
    pub fn chance(&mut self, num: u32, den: u32) -> bool {
        debug_assert!(den > 0);
        self.random(den) < num
    }

    /// Uniform element sample matching Showdown `PRNG.sample(items)`.
    #[inline]
    pub fn sample<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.random(items.len() as u32) as usize]
    }

    /// Sample a short, replayable candidate list in iteration order without
    /// allocating. Empty lists consume no random draw.
    pub(crate) fn sample_candidates<T>(
        &mut self,
        mut candidates: impl Iterator<Item = T> + Clone,
    ) -> Option<T> {
        let count = candidates.clone().count();
        if count == 0 {
            return None;
        }
        candidates.nth(self.random(count as u32) as usize)
    }

    /// Fisher-Yates shuffle of `items[start..end]` matching Showdown `PRNG.shuffle`.
    pub fn shuffle<T>(&mut self, items: &mut [T], mut start: usize, end: usize) {
        while start + 1 < end {
            let next = self.random_range(start as u32, end as u32) as usize;
            if start != next {
                items.swap(start, next);
            }
            start += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sodium_matches_showdown_reference_vectors() {
        // Verified against Showdown sim/prng.ts SodiumRNG
        let mut r = Rng::from_showdown_seed("sodium,0123456789abcdef0123456789abcdef").unwrap();
        let draws: Vec<u32> = (0..5).map(|_| r.next_u32()).collect();
        assert_eq!(
            draws,
            [1564598223, 2628916691, 3021397871, 1916167142, 4157841405]
        );
        assert_eq!(
            r.showdown_seed().unwrap(),
            "sodium,51b3d614ec21851a6419bc898430b29563817b1ec4fa00ea8c2cf63b160efc26"
        );
        let mut q = Rng::from_showdown_seed("sodium,0123456789abcdef0123456789abcdef").unwrap();
        assert_eq!(
            (
                q.random(16),
                q.random(100),
                q.random_range(2, 5),
                q.chance(1, 3),
                q.random(6)
            ),
            (5, 61, 4, false, 5)
        );
    }

    #[test]
    fn counter_based_keys_and_jumps_are_independent_and_deterministic() {
        let mut a1 = Rng::from_key(42, 0, 0, DOMAIN_BATTLE_RNG);
        let mut a2 = Rng::from_key(42, 0, 0, DOMAIN_BATTLE_RNG);
        let mut b = Rng::from_key(42, 1, 0, DOMAIN_BATTLE_RNG);
        let mut c = Rng::from_key(42, 0, 1, DOMAIN_BATTLE_RNG);
        let mut d = Rng::from_key(42, 0, 0, DOMAIN_TEAM_SAMPLE);

        let seq_a1: Vec<u32> = (0..16).map(|_| a1.next_u32()).collect();
        let seq_a2: Vec<u32> = (0..16).map(|_| a2.next_u32()).collect();
        let seq_b: Vec<u32> = (0..16).map(|_| b.next_u32()).collect();
        let seq_c: Vec<u32> = (0..16).map(|_| c.next_u32()).collect();
        let seq_d: Vec<u32> = (0..16).map(|_| d.next_u32()).collect();

        assert_eq!(seq_a1, seq_a2);
        assert_ne!(seq_a1, seq_b);
        assert_ne!(seq_a1, seq_c);
        assert_ne!(seq_a1, seq_d);
        assert_ne!(seq_b, seq_c);

        // Jump & long_jump preserve determinism and diverge immediately
        let mut j1 = Rng::from_key(42, 0, 0, DOMAIN_BATTLE_RNG);
        let mut j2 = j1.clone();
        j1.jump();
        j2.long_jump();
        assert_ne!(j1.next_u32(), j2.next_u32());
        assert_ne!(j1.next_u32(), seq_a1[1]);

        // Sodium counter-based seeding produces a valid 64-hex showdown seed
        let s = Rng::sodium_from_key(42, 3, 7, DOMAIN_BATTLE_RNG);
        assert!(s.showdown_seed().unwrap().starts_with("sodium,"));
    }
}
