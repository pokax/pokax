//! Deterministic PRNG supporting both:
//! 1. Exact Pokémon Showdown `SodiumRNG` (ChaCha20 with nonce `LibsodiumDRG`)
//!    for bit-exact differential verification against `refsim/server.js`.
//! 2. Fast `Xoshiro256++` for high-throughput RL self-play.

const SODIUM_NONCE: &[u8; 12] = b"LibsodiumDRG";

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
    /// Fast Xoshiro256++ PRNG for self-play.
    pub fn from_u64(seed: u64) -> Self {
        let mut st = seed;
        let state = [
            splitmix64(&mut st),
            splitmix64(&mut st),
            splitmix64(&mut st),
            splitmix64(&mut st),
        ];
        Self {
            backend: Backend::Xoshiro(state),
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
}
