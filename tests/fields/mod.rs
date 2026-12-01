//! The `fgf` field spellings the test crates share.
//!
//! `fgf` names a field by construction, so each long spelling is written
//! once here and the test files and benches import it. Benches reach this
//! module through `#[path]`, so there is still exactly one definition. No
//! single crate uses every alias, so each item allows dead code on its own.

use fgf::FiniteField;
use fgf::binary::{self, Polynomial};
use fgf::extension::Extension;
use fgf::prime::PrimeIdentity;

/// GF(2^8) under the AES polynomial `0x11B`.
#[allow(dead_code)]
pub type Gf8B = FiniteField<2, 8, Polynomial<{ binary::AES }>>;
/// GF(2^8) under the Reed–Solomon polynomial `0x11D`.
#[allow(dead_code)]
pub type Gf8D = FiniteField<2, 8, Polynomial<{ binary::RS }>>;
/// GF(2^16) as a quadratic tower over [`Gf8B`].
#[allow(dead_code)]
pub type Gf16 = FiniteField<2, 16, Extension<binary::Rijndael16, 2>>;
/// GF(2^32) as a quadratic tower over [`Gf16`].
#[allow(dead_code)]
pub type Gf32 = FiniteField<2, 32, Extension<binary::Rijndael32, 2>>;
/// GF(2^64) as a quadratic tower over [`Gf32`].
#[allow(dead_code)]
pub type Gf64 = FiniteField<2, 64, Extension<binary::Rijndael64, 2>>;
/// GF(2^8) under the Fan–Paar tower.
#[allow(dead_code)]
pub type FanPaar8 = FiniteField<2, 8, Extension<binary::FanPaar8, 2>>;
/// GF(2^16) under the Fan–Paar tower.
#[allow(dead_code)]
pub type FanPaar16 = FiniteField<2, 16, Extension<binary::FanPaar16, 2>>;
/// GF(2^32) under the Fan–Paar tower.
#[allow(dead_code)]
pub type FanPaar32 = FiniteField<2, 32, Extension<binary::FanPaar32, 2>>;
/// GF(2^64) under the Fan–Paar tower.
#[allow(dead_code)]
pub type FanPaar64 = FiniteField<2, 64, Extension<binary::FanPaar64, 2>>;
/// GF(2^31 − 1).
#[allow(dead_code)]
pub type Mersenne31 = fgf::prime::Mersenne31;
/// GF(2^64 − 2^32 + 1).
#[allow(dead_code)]
pub type Goldilocks = fgf::prime::Goldilocks;
/// GF((2^31 − 1)²), the quadratic extension of [`Mersenne31`].
#[allow(dead_code)]
pub type QuadMersenne31 = fgf::extension::QuadMersenne31;

/// The prime characteristic `p`, the prime with `p · x = 0` for every `x`.
#[allow(dead_code)]
pub fn characteristic<F: fgf::Field>() -> u64 {
    <F::Characteristic as PrimeIdentity>::CHARACTERISTIC
}
