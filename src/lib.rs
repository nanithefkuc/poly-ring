//! The polynomial ring over every finite-field presentation of `fgf`.
//!
//! # The object
//!
//! `poly-ring` computes in the polynomial ring `𝔽[x]` over one
//! [`fgf::FieldBuffer`] presentation 𝔽, together with its row form `𝔽[x][y]`,
//! its sparse form `𝔽[x₁…xₙ]`, its quotients `𝔽[x]/(m)` for any runtime
//! modulus m, its truncations `𝔽[x]/(xᵗ)`, evaluation at points of 𝔽, and
//! Hasse derivatives. Power-series inversion and Roth–Ruckenstein and
//! Alekhnovich lifting are computations in the truncated quotient, not a
//! second object. The crate receives polynomials and returns polynomials, or
//! facts about them — values, roots, factors.
//!
//! [`poly::Polynomial<F>`] is the dense monomial basis: coefficients stored as
//! `fgf`'s packed little-endian bytes, low degree first, always normalized (no
//! trailing zero coefficients), with the zero polynomial represented by the
//! empty buffer. [`poly::BivariatePolynomial<F>`] is the row-oriented dense
//! form for `𝔽[x][y]`; [`poly::SparsePolynomial<F, N>`] is the sparse
//! multivariate form with explicit [`poly::MonomialOrder`] ranking.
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
//! Transforms belong to `butterfly-fft`, field presentations and maps to
//! `fgf`, matrices and GF(2) elimination to `gfm`, ideals and Gröbner bases
//! to `order-domain`, `𝔽[x]`-modules to `polymat`, and decoding pipelines to
//! engines. Linearized solving stays because it reads an ordinary polynomial;
//! the composition ring of linearized polynomials is out of scope.
//!
//! # Layout
//!
//! - [`poly`] — the ring: construction, add/subtract/scale/shift/multiply
//!   (schoolbook, Karatsuba, AFFT), the dense bivariate object, sparse
//!   multivariate elements with monomial orders, division, gcd / extended
//!   gcd / truncated EEA (the key-equation primitive), complete finite-field
//!   factorization, prepared quotient-ring arithmetic, composition, and
//!   truncated power-series inversion.
//! - [`eval`] — Horner and subproduct-tree evaluation, Newton and Lagrange
//!   interpolation, multiplicity-weighted multipoint evaluation, Hermite
//!   reconstruction, [`eval::EvaluationDomain`] backend selection, and the
//!   `fft`-gated transform composition.
//! - [`roots`] — binary Chien search, factorization-backed base-field roots,
//!   linearized/affine solving, and Roth–Ruckenstein / Alekhnovich power-series
//!   root lifting.
//! - [`derivative`] and [`jet`] — prepared Hasse derivatives of one fixed
//!   order, and the truncated Taylor translation `f(a + T) mod T^s`.
//! - `internals` — feature-gated re-export-only facade for the unstable
//!   benchmarking surface: measured crossovers, backend classes, and pure
//!   strategy selectors.
//!
//! Errors shared across modules are at the crate root; the private `error`
//! module holds them. Measured crossover constants, backend classes, and the
//! pure strategy selectors are not stable API.
//!
//! # Features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | default (`std`, `simd`, `fft`) | full ring, transforms, Hasse plans, roots |
//! | `std` | `fgf`, `gfm`, and `butterfly-fft` runtime support |
//! | `simd` | `fgf`, `gfm`, and `butterfly-fft` architecture kernels; implies `std` |
//! | `simd512` | propagates `simd512` across `fgf`, `gfm`, and `butterfly-fft`; implies `simd` |
//! | `--no-default-features` | `no_std` plus `alloc` core ring with `gfm`: gcd/EEA, division, Chien, Horner, Hasse plans, sparse multivariate arithmetic, power series; no `butterfly-fft` |
//! | `fft` | structured evaluation, additive and multiplicative product transforms, and transform-backed lifting; works without `std` |
//! | `internals` | this crate's own unstable benchmarking surface, never `fgf`'s; no compatibility promise |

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
