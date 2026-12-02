//! The polynomial ring over binary and prime fields.
//!
//! > Given field elements and polynomials, compute in the ring — multiply,
//! > divide, differentiate, evaluate, interpolate, find roots, and work
//! > modulo x^t — and never construct a code, a matrix, a transform buffer,
//! > or a decoder. Field arithmetic comes from `fgf`; structured-domain
//! > evaluation/interpolation composes `butterfly-fft`. This crate receives
//! > polynomials and returns polynomials.
//!
//! # The object
//!
//! [`poly::Polynomial<F>`] is the dense monomial-basis polynomial over a
//! `fgf` field: coefficients stored as `fgf`'s packed little-endian bytes, low
//! degree first, always normalized (no trailing zero coefficients), with the
//! zero polynomial represented by the empty buffer.
//! [`poly::BivariatePolynomial<F>`] is the row-oriented dense bivariate form
//! the interpolation engines consume; [`poly::SparsePolynomial<F, N>`] is the
//! sparse multivariate form with explicit [`poly::MonomialOrder`] ranking.
//! Conversions between the dense and sparse forms are explicit and lossless.
//!
//! Field arithmetic is composed, never re-hosted: coefficient vectors run
//! through [`fgf::ops`] packed kernels above the measured lane-bytes
//! crossover and through scalar [`fgf::FieldElem`] arithmetic below it.
//! Structured-domain (additive subspace / affine coset) evaluation and
//! interpolation compose `butterfly-fft` transforms under the default-on
//! `fft` feature; the arbitrary-point Horner and subproduct-tree paths are
//! this crate's own. Subspace-basis independence and linearized/affine root
//! solving compose `gfm::bits` elimination. Hasse derivatives, jets, and the
//! sparse multivariate surface are exact over every characteristic —
//! binomial factors are taken in the field's characteristic, never as parity
//! masks or factorials.
//!
//! # Layout
//!
//! - [`poly`] — the ring: construction, add/subtract/scale/shift/multiply
//!   (schoolbook, Karatsuba, AFFT), the dense bivariate object, sparse
//!   multivariate elements with monomial orders, division, gcd / extended
//!   gcd / truncated EEA (the key-equation primitive), complete finite-field
//!   factorization, prepared quotient-ring arithmetic, composition, and
//!   truncated power-series inversion.
//! - [`derivative`] and [`jet`] — prepared Hasse derivatives of one fixed
//!   order, and the truncated Taylor translation `f(a + T) mod T^s`.
//! - [`eval`] — Horner and subproduct-tree evaluation, Newton and Lagrange
//!   interpolation, multiplicity-weighted multipoint evaluation, Hermite
//!   reconstruction, [`eval::EvaluationDomain`] backend selection, and the
//!   `fft`-gated transform composition.
//! - [`roots`] — binary Chien search, factorization-backed base-field roots,
//!   linearized/affine solving, and Roth–Ruckenstein / Alekhnovich power-series
//!   root lifting.
//!
//! Errors shared across modules are at the crate root. Measured crossover
//! constants, backend classes, and the pure strategy selectors are not stable
//! API: they are reachable only through the feature-gated `internals` facade.
//!
//! # Features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | default (`std`, `simd`, `fft`) | full ring, transforms, Hasse plans, roots |
//! | `--no-default-features` | `no_std` core ring: gcd/EEA, division, Chien, Horner, Hasse plans, sparse multivariate arithmetic, power series; no `butterfly-fft` |
//! | `fft` without `std` | transform composition available in `no_std` builds |
//! | `internals` | unstable benchmarking surface, no compatibility promise |

//! ```
//! use fgf::binary::Rijndael16;
//! use fgf::extension::Extension;
//! use fgf::{Elem, FiniteField};
//! use poly_ring::poly::{Polynomial, truncated_eea};
//!
//! type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
//!
//! let a = Polynomial::<Gf16>::from_coefficients(&[
//!     Elem::<Gf16>::from_raw(1),
//!     Elem::<Gf16>::from_raw(2),
//! ])
//! .unwrap();
//! let b = Polynomial::<Gf16>::from_coefficients(&[Elem::<Gf16>::from_raw(5)]).unwrap();
//!
//! let product = a.multiply(&b).unwrap();
//! let (quotient, remainder) = product.div_rem(&b).unwrap();
//! assert_eq!(quotient, a);
//! assert!(remainder.is_zero());
//!
//! // Bézout cofactors: s·a + t·b == g.
//! let relation = a.extended_gcd(&b).unwrap();
//! assert_eq!(
//!     relation.a_cofactor.multiply(&a).unwrap()
//!         .add(&relation.b_cofactor.multiply(&b).unwrap()).unwrap(),
//!     relation.gcd
//! );
//!
//! // The key-equation primitive: stop the Euclidean algorithm the moment
//! // the remainder degree drops below the bound.
//! let step = truncated_eea(&a.shifted(8).unwrap(), &b, 4).unwrap();
//! assert!(step.remainder.degree().is_none_or(|d| d < 4));
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]
#![allow(
    // Degree/length arithmetic moves through checked products; the
    // truncating casts that remain (field order u128 -> usize on capacities
    // already bounded by F::ORDER) are provably in range.
    clippy::cast_possible_truncation,
    // The crate is named after its object; Polynomial/EvaluationDomain-style
    // names read better than prefixed aliases.
    clippy::module_name_repetitions,
    // Ring identities read as equations; the trait method names that trip
    // this lint are the mathematical ones.
    clippy::similar_names,
    // `as_chunks::<F::BYTES>()` needs a const generic depending on a
    // generic parameter, which stable Rust rejects; the iterator form is
    // the only spelling that compiles for every field width.
    clippy::chunks_exact_to_as_chunks
)]

extern crate alloc;

pub mod derivative;
pub mod eval;
#[cfg(feature = "internals")]
pub mod internals;
pub mod jet;
pub mod poly;
pub mod roots;

mod cost;
mod error;
mod fields;
mod geometry;

pub use error::{
    AlekhnovichError, AllocationError, ArbitraryDomainError, ComposeModError, ConstantModulusError,
    DependentBasisError, DistinctDegreeFactorizationError, DivisionByZeroError, DivisionError,
    DuplicatePointError, EqualDegreeFactorizationError, FactorizationError, HermiteError,
    InverseError, LinearizedRootError, ModulusError, NonExactDivisionError, NotEqualDegreeError,
    NotInvertibleError, NotLinearizedError, NotSquareFreeError, PlanCapacityError, ProductError,
    RemainderError, ResourceLimitError, RothRuckensteinError, SeriesError,
    SquareFreeFactorizationError, SubspaceDomainError, XPowerDivisionError,
    ZeroBivariatePolynomialError, ZeroConstantTermError, ZeroPolynomialError,
};
