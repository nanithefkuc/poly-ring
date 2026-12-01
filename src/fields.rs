//! The exact `fgf` spellings of the measured transform presentations.
//!
//! `fgf` names each field by construction (characteristic, degree, and
//! representation), so the exact-type transform fast paths are written here
//! once as aliases instead of repeating the long generic spelling per
//! module. These are not the prepared engine's implementor set: every
//! `FieldBuffer` presentation is served by schoolbook and Karatsuba.

use fgf::Field;
#[cfg(any(feature = "fft", test))]
use fgf::FiniteField;
#[cfg(any(feature = "fft", test))]
use fgf::binary::{self, Polynomial};
#[cfg(feature = "fft")]
use fgf::extension::Extension;
use fgf::prime::PrimeIdentity;

/// GF(2^8) under the AES polynomial `0x11B`.
#[cfg(any(feature = "fft", test))]
pub(crate) type Gf8B = FiniteField<2, 8, Polynomial<{ binary::AES }>>;
/// GF(2^8) under the Reed–Solomon polynomial `0x11D`.
#[cfg(test)]
pub(crate) type Gf8D = FiniteField<2, 8, Polynomial<{ binary::RS }>>;
/// GF(2^16) as a quadratic tower over [`Gf8B`].
#[cfg(feature = "fft")]
pub(crate) type Gf16 = FiniteField<2, 16, Extension<binary::Rijndael16, 2>>;
/// GF(2^32) as a quadratic tower over [`Gf16`].
#[cfg(feature = "fft")]
pub(crate) type Gf32 = FiniteField<2, 32, Extension<binary::Rijndael32, 2>>;
/// GF(2^64) as a quadratic tower over [`Gf32`].
#[cfg(feature = "fft")]
pub(crate) type Gf64 = FiniteField<2, 64, Extension<binary::Rijndael64, 2>>;
/// GF(2^8) under the Fan–Paar tower.
#[cfg(feature = "fft")]
pub(crate) type FanPaar8 = FiniteField<2, 8, Extension<binary::FanPaar8, 2>>;
/// GF(2^16) under the Fan–Paar tower.
#[cfg(feature = "fft")]
pub(crate) type FanPaar16 = FiniteField<2, 16, Extension<binary::FanPaar16, 2>>;
/// GF(2^32) under the Fan–Paar tower.
#[cfg(feature = "fft")]
pub(crate) type FanPaar32 = FiniteField<2, 32, Extension<binary::FanPaar32, 2>>;
/// GF(2^64) under the Fan–Paar tower.
#[cfg(feature = "fft")]
pub(crate) type FanPaar64 = FiniteField<2, 64, Extension<binary::FanPaar64, 2>>;
/// GF(2^31 − 1).
#[cfg(any(feature = "fft", test))]
pub(crate) type Mersenne31 = fgf::prime::Mersenne31;
/// GF(2^64 − 2^32 + 1).
#[cfg(feature = "fft")]
pub(crate) type Goldilocks = fgf::prime::Goldilocks;
/// GF((2^31 − 1)²), the quadratic extension of [`Mersenne31`].
#[cfg(feature = "fft")]
pub(crate) type QuadMersenne31 = fgf::extension::QuadMersenne31;

/// The prime characteristic `p`, the prime with `p · x = 0` for every `x`.
pub(crate) const fn characteristic<F: Field>() -> u64 {
    <F::Characteristic as PrimeIdentity>::CHARACTERISTIC
}
