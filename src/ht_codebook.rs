//! HT trellis procedural codebooks (author qparam bits 8–11).
//!
//! - id 2 (`mul1`): EXL3 MUL1 / Flash-Next — `state * 0x83DCD12D`
//! - id 3 (`pk16`): Qwen4-35B-A3B — packed 16-bit muls `0x8D27` / `0xB27B`
//!
//! Shared finish: `h = f16(bits 0x6400 + bytesum(x))`, then one f16 round of
//! `h * f16(0x1EEE) + f16(0xC931)`.

use half::f16;
use std::sync::LazyLock;

fn bytesum32(x: u32) -> u32 {
    x.to_le_bytes().iter().map(|&b| u32::from(b)).sum()
}

fn finish_mul1_family(x: u32) -> f32 {
    let h = f16::from_bits((0x6400 + bytesum32(x)) as u16);
    let c = f16::from_bits(0x1eee);
    let d = f16::from_bits(0xc931);
    f16::from_f32(h.to_f32() * c.to_f32() + d.to_f32()).to_f32()
}

/// Codebook id 2 — EXL3 MUL1 (Flash-Next / published QFN HT).
pub fn mul1_value(state: u16) -> f32 {
    finish_mul1_family(u32::from(state).wrapping_mul(0x83dcd12d))
}

/// Codebook id 3 — pk16 (published Qwen4-35B-A3B HT trunk + experts).
pub fn pk16_value(state: u16) -> f32 {
    let s = u32::from(state);
    let lo = s.wrapping_mul(0x8d27) & 0xffff;
    let hi = s.wrapping_mul(0xb27b) & 0xffff;
    finish_mul1_family(lo | (hi << 16))
}

static MUL1_TABLE: LazyLock<Vec<f32>> =
    LazyLock::new(|| (0..=u16::MAX).map(mul1_value).collect());
static PK16_TABLE: LazyLock<Vec<f32>> =
    LazyLock::new(|| (0..=u16::MAX).map(pk16_value).collect());

pub fn mul1_table() -> &'static [f32] {
    &MUL1_TABLE
}

pub fn pk16_table() -> &'static [f32] {
    &PK16_TABLE
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use sha2::{Digest, Sha256};

    #[test]
    fn pk16_spot_checks_and_sha256() {
        let checks = [
            (0x0000u16, 0xc2e8u16),
            (0x0001, 0xb257),
            (0x1234, 0x403c),
            (0x8000, 0xbee2),
            (0xffff, 0x32a8),
        ];
        for (state, bits) in checks {
            assert_eq!(
                f16::from_f32(pk16_value(state)).to_bits(),
                bits,
                "pk16 state {state:#06x}"
            );
        }
        let mut hasher = Sha256::new();
        for state in 0..=u16::MAX {
            hasher.update(f16::from_f32(pk16_value(state)).to_le_bytes());
        }
        assert_eq!(
            format!("{:x}", hasher.finalize()),
            "7d19dd682845fb70f988c1c334fb393369fb906bf0c813812e8e6126d029cbfb"
        );
    }

    #[test]
    fn mul1_table_sha256() {
        let mut hasher = Sha256::new();
        for state in 0..=u16::MAX {
            hasher.update(f16::from_f32(mul1_value(state)).to_le_bytes());
        }
        assert_eq!(
            format!("{:x}", hasher.finalize()),
            "bc48d02cb1c14939dc47b90f870dd689d63e3b1ab69a157e65538db68677a6c8"
        );
    }
}
