# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

## [2.5.1] - 2026-12-25

### Changed

- Replaced low-byte LCG generators in polynomial benchmarks with SplitMix64 and
  recalibrated binary polynomial multiplication crossovers.
- Implemented genuinely truncated polynomial low and middle products, and
  switched prepared polynomial convolution batching to coefficient-major lane
  operations that avoid redundant broadcast-and-gather setup.
  [#45](https://github.com/nanithefkuc/poly-ring/issues/45).

## [2.5.0] - 2026-12-20

### Added

- `TruncatedEeaRight`, `truncated_eea_right`, and `truncated_eea_right_into`
  under `poly_ring::poly` for right-cofactor truncated extended Euclidean
  reduction without allocating or updating the left cofactor.
  [#41](https://github.com/nanithefkuc/poly-ring/issues/41).

### Changed

- Added field-width, characteristic, and SIMD-lane-width aware Karatsuba
  crossover and recursion-base selection, zero-copy packed canonical output
  construction, contiguous NTT pointwise multiplication, and direct
  `ops::add_assign` / `ops::sub_assign` paths in `Polynomial`.
  [#38](https://github.com/nanithefkuc/poly-ring/issues/38).
- Replaced allocating series inversion with half-length Newton doubling, routed
  large `TreePool` nodes through `ConvolutionScratch`, skipped unused
  transform plans below field crossovers, and stopped rebuilding the
  subproduct tree in `PreparedArbitrary` and Lagrange interpolation.
  [#39](https://github.com/nanithefkuc/poly-ring/issues/39).
- Routed 1-byte and 2-byte binary lane Horner evaluation through
  `fgf::ops::horner_lanes_into`, added radix-4 lane Horner for 32-bit prime
  fields and multi-order lane-parallel Horner-jet evaluation, and pre-packed
  evaluation points in `PreparedArbitrary` and uniform `MultiplicityPlan`.
  [#23](https://github.com/nanithefkuc/poly-ring/issues/23),
  [#40](https://github.com/nanithefkuc/poly-ring/issues/40).
- Added precomputed Barrett reduction in `ModulusPlan`, packed characteristic-2
  `square_into`, `fgf::ops::batch_invert_assign_scratch` in `DerivativePlan`
  and `NewtonBasis`, direct quotient encoding with a branchless leading-inverse
  multiply in `div_rem_into`, quotient-free `remainder_into` for
  `Polynomial::remainder` and `Polynomial::gcd`, and removed redundant
  distinct-degree factorization in `Polynomial::factor`.
  [#41](https://github.com/nanithefkuc/poly-ring/issues/41).

## [2.4.0] - 2026-12-16

### Added

- `MultiIndex::checked_sub` performs checked componentwise exponent subtraction,
  returning `None` on underflow.
- `MonomialOrder::compare` ranks two `MultiIndex` exponents directly across
  `Lex`, `GradedLex`, and `Weighted` orders (using exact `(carries, low)`
  weighted dot-product comparison and reverse lexicographic tie-breaking).

### Changed

- Relaxed `Cargo.toml` dependencies from exact (`=`) pins to three-component
  SemVer caret floors (`fgf = "4.5.0"`, `gfm = "2.2.3"`,
  `butterfly-fft = "2.0.7"`, and dev-only `winter-math = "0.13.1"`).

## [2.3.0] - 2026-12-15

### Added

- `EvaluationDomain::vanishing_polynomial` exposes the monic vanishing
  polynomial across arbitrary, additive-subspace, and affine-coset domains
  ([#33](https://github.com/nanithefkuc/poly-ring/issues/33)).
- `NewtonScratch` and `interpolate_newton_scratch` provide incremental
  Newton interpolation with reusable two-buffer storage and zero steady-state
  heap allocations ([#33](https://github.com/nanithefkuc/poly-ring/issues/33)).
- `simd512` feature propagating 512-bit vector support across `fgf`, `gfm`, and
  `butterfly-fft` ([#33](https://github.com/nanithefkuc/poly-ring/issues/33)).

### Changed

- Relaxed `roth_ruckenstein_roots` and `roth_ruckenstein_roots_into` from
  `BinaryField + FieldBuffer` to `FieldBuffer`, supporting both binary and
  odd-characteristic fields with characteristic-exact binomial substitution and
  `gcd(f, X^|F| - X)` base-field root extraction
  ([#33](https://github.com/nanithefkuc/poly-ring/issues/33)).
- Pin `fgf = "=4.5.0"`, `gfm = "=2.2.3"`, and `butterfly-fft = "=2.0.7"`.
  Consumers with a direct `fgf` dependency must match that pin
  ([#33](https://github.com/nanithefkuc/poly-ring/issues/33)).

### Fixed

- Coefficient rows route to the packed `fgf` kernels from the field family's
  measured crossover (16 bytes for binary fields, 32 bytes otherwise, capped at
  the backend lane width) instead of from one full lane, so enabling
  `simd512` no longer pushes mid-sized rows onto the scalar element loop
  ([#29](https://github.com/nanithefkuc/poly-ring/issues/29)).

## [2.2.0] - 2026-12-10

### Added

- `EeaScratch`, `truncated_eea_into`, `TruncatedEea::zero`, and
  `TruncatedEea: Default` run the truncated extended Euclidean algorithm with
  zero steady-state heap allocations; `Polynomial::divide_exact_into` divides
  exactly into caller-owned quotient and scratch storage
  ([#25](https://github.com/nanithefkuc/poly-ring/issues/25),
  [#26](https://github.com/nanithefkuc/poly-ring/pull/26)).

### Changed

- `EvaluationDomain::arbitrary` caches its subproduct tree and batch-inverted
  barycentric weights, so repeated `interpolate_into` calls perform zero
  steady-state heap allocations; one-shot Lagrange interpolation uses batch
  inversion ([#24](https://github.com/nanithefkuc/poly-ring/issues/24),
  [#26](https://github.com/nanithefkuc/poly-ring/pull/26)).
- Lane Horner evaluation pads working buffers to whole vector widths and seeds
  the leading coefficient directly
  ([#23](https://github.com/nanithefkuc/poly-ring/issues/23),
  [#26](https://github.com/nanithefkuc/poly-ring/pull/26)).
- `truncated_eea`, `Polynomial::gcd`, `Polynomial::extended_gcd`, and
  `Polynomial::div_rem` reuse division and product scratch across iterations
  and report allocation refusal instead of aborting
  ([#25](https://github.com/nanithefkuc/poly-ring/issues/25),
  [#26](https://github.com/nanithefkuc/poly-ring/pull/26)).
- Pin `fgf = "=4.4.0"`, `gfm = "=2.2.2"`, and `butterfly-fft = "=2.0.6"`.
  Consumers with a direct `fgf` dependency must match that pin
  ([#27](https://github.com/nanithefkuc/poly-ring/issues/27)).

## [2.1.2] - 2026-12-09

### Changed

- Pin `fgf = "=4.3.2"`, `gfm = "=2.2.1"`, and `butterfly-fft = "=2.0.5"`.
  Consumers with a direct `fgf` dependency must match that pin.

## [2.1.1] - 2026-12-04

### Changed

- Pin `fgf = "=4.3.0"`, `gfm = "=2.2.0"`, and `butterfly-fft = "=2.0.3"`.
  Consumers with a direct `fgf` dependency must match that pin.

## [2.1.0] - 2026-12-03

### Added

- `Polynomial::product_coefficient` queries a single product coefficient
  without allocating a polynomial ([#15](https://github.com/nanithefkuc/poly-ring/issues/15),
  [#16](https://github.com/nanithefkuc/poly-ring/pull/16)).

### Changed

- Pin `fgf = "=4.2.1"`, `gfm = "=2.1.1"`, and `butterfly-fft = "=2.0.2"`.
  Consumers with a direct `fgf` dependency must match that pin.

## [2.0.0] - 2026-12-02

### Added

- Every `fgf::FieldBuffer` presentation is a `PolynomialField`: the prepared
  product engine, `HermitePlan`, `MultiplicityPlan`, `JetPlan`, and
  `DerivativePlan` accept flat binary fields of any degree, `Normal` and
  `Cantor` bases, generic prime residues, and `Components` extensions. These
  presentations use the schoolbook and Karatsuba products; the additive FFT,
  NTT, and embedded Mersenne31 routes stay exact-type fast paths for the
  measured presentations. See poly-ring
  [#4](https://github.com/nanithefkuc/poly-ring/issues/4).

### Changed

- Documentation states the crate's object — 𝔽[x] over one
  `fgf::FieldBuffer` presentation, its row and sparse forms, its quotients
  and truncations, evaluation, and Hasse derivatives — and the ownership of
  transforms, field presentations and maps, matrices and GF(2) elimination,
  ideals and Gröbner bases, 𝔽[x]-modules, and decoding pipelines. See
  poly-ring [#4](https://github.com/nanithefkuc/poly-ring/issues/4).
- **Breaking:** Every stable item has exactly one public path. The
  crate-root re-exports are removed except the shared error types; each item
  lives at its module path, and the measured crossovers, backend classes, and
  pure strategy selectors live only in the feature-gated `internals` facade.

  | Old path | New path |
  | --- | --- |
  | `poly_ring::{Polynomial, BivariatePolynomial, SparsePolynomial, Term, MultiIndex, MonomialOrder, WeightedTerm, BezoutRelation, TruncatedEea, DistinctDegreeFactor, IrreducibleFactor, SquareFreeFactor, ModulusPlan, ModulusScratch, ConvolutionScratch, PolynomialField, PolynomialProductScratch, ProductStrategy}` and `poly_ring::{binomial, series_divide, truncated_eea, multiply_rows_into, multiply_batch_truncated_into}` | `poly_ring::poly::…` |
  | `poly_ring::{DomainScratch, EvaluationDomain, HermitePlan, MultiplicityPlan, MultiplicityScratch, MultipointScratch, NewtonBasis, RemainderScratch, RemainderTree, TransformScratch}` and `poly_ring::{evaluate_multipoint, evaluate_multipoint_into, interpolate_lagrange, interpolate_newton, interpolate_newton_into, evaluate_coset_into, evaluate_subspace, evaluate_subspace_into, interpolate_subspace, interpolate_subspace_into}` | `poly_ring::eval::…` |
  | `poly_ring::{BaseFieldRoots, ChienScratch, BinaryRootScratch, RothRuckensteinLimits, RothRuckensteinScratch, AffineRootFamily, AlekhnovichLimits, AlekhnovichScratch}` and `poly_ring::{chien_roots, chien_roots_into, base_field_roots, binary_field_roots_into, linearized_roots, roth_ruckenstein_roots, roth_ruckenstein_roots_into, alekhnovich_roots, alekhnovich_roots_into}` | `poly_ring::roots::…` |
  | `poly_ring::DerivativePlan` | `poly_ring::derivative::DerivativePlan` |
  | `poly_ring::{JetPlan, JetScratch}` | `poly_ring::jet::…` |
  | `poly_ring::cost::…` and the root re-exports `poly_ring::{BackendClass, ProductCostKey, select_product, product_crossover, chien_equal_degree_crossover, …}` | `poly_ring::internals::…` |
  | `poly_ring::eval::{MULTIPOINT_EVAL_CROSSOVER, MULTIPOINT_LANE_STEP_CROSSOVER, NEWTON_INTERPOLATION_CROSSOVER}`, `poly_ring::poly::{AFFT_PRODUCT_CROSSOVER, AFFT_BATCH4_CROSSOVER, AFFT_BATCH8_CROSSOVER, AFFT_BATCH16_CROSSOVER, SCALAR_AFFT_PRODUCT_CROSSOVER, SCALAR_AFFT_BATCH4_CROSSOVER, SCALAR_AFFT_BATCH8_CROSSOVER, SCALAR_AFFT_BATCH16_CROSSOVER}`, and `poly_ring::roots::DEFAULT_ROTH_RUCKENSTEIN_CROSSOVER` | `poly_ring::internals::…` (requires the `internals` feature) |
  | `poly_ring::eval::{EvaluationBackend, EvaluationDomain::backend}` | `poly_ring::internals::{EvaluationBackend, evaluation_backend}` (requires the `internals` feature) |
  | `poly_ring::error::…` | `poly_ring::…` |

  Only the shared error types stay at the crate root; the `error` and `cost`
  modules are private.
  Migration: import every item from its module path, and import crossovers,
  backend classes, selectors, and the evaluation-backend query from
  `poly_ring::internals`. The stable
  module set is closed at `poly`, `eval`, `roots`, `derivative`, `jet`, and
  `internals`.
- **Breaking:** The nine catch-all error enums are replaced by one type per
  condition at the crate root. Geometry, buffer-length, scratch-capacity, and
  representable-size checks panic before writing; allocation refusal is
  `AllocationError`; data-dependent outcomes keep values.

  | Old variant | New type or behavior |
  | --- | --- |
  | `ConfigError::AllocationFailed` | `AllocationError` |
  | `ConfigError::GeometryOverflow`, `BufferLength`, `ScratchTooSmall`, `ZeroParameter` | panic |
  | `PolynomialError::Config` | panic for geometry; `AllocationError` when the operation returns an allocation outcome |
  | `PolynomialError::DivisionByZero`, `NonExactDivision` | `DivisionError::{DivisionByZero, NonExactDivision}` for exact division; `RemainderError::{DivisionByZero, Allocation}` for `div_rem`, `remainder`, `multiply_mod`, `square_mod`, `pow_mod`, and `RemainderTree::new`; `XPowerDivisionError::{NonExactDivision, Allocation}` for `divide_by_x_power` |
  | `PolynomialError::ConstantModulus` | `ModulusError::ConstantModulus`; `ModulusPlan::new` reports a zero modulus as `ModulusError::ZeroModulus`, and `Polynomial::compose_mod` reports either modulus condition as `ComposeModError::Modulus` |
  | `PolynomialError::NotInvertibleModulo` | `InverseError::NotInvertible` |
  | `PolynomialError::ZeroConstantTerm` | `SeriesError::ZeroConstantTerm` |
  | `FactorizationError::{Polynomial(allocation), ZeroPolynomial, ZeroFactorDegree, NotSquareFree, NotEqualDegree, Invariant}` | `SquareFreeFactorizationError::{ZeroPolynomial, Allocation}`, `DistinctDegreeFactorizationError::{ZeroPolynomial, NotSquareFree, Allocation}`, `EqualDegreeFactorizationError::{ZeroPolynomial, NotSquareFree, NotEqualDegree, Allocation}`, and `FactorizationError::{ZeroPolynomial, Allocation}`; a zero factor degree panics and internal identities are assertions |
  | `ProductError::{Config(allocation), Polynomial, Transform, Ntt, Plan}` | `ProductError::{Allocation, PlanCapacity}`; only a forced transform route reports the plan cap |
  | `RootError::{Polynomial(allocation), Product(allocation), Factorization, ZeroBivariatePolynomial, NotLinearized, ResourceLimitExceeded, FactorizationInvariant}` | `RothRuckensteinError` and `AlekhnovichError` for lifting, `LinearizedRootError` for the linearized solver, and `AllocationError` for Chien and base-field roots |
  | `DomainError::{Config(allocation), DuplicatePoint, NotSubspace, TransformPlan, Config(FieldCapacityExceeded)}` | `ArbitraryDomainError::{Allocation, DuplicatePoint}` and `SubspaceDomainError::{Allocation, DependentBasis}`; a non-power-of-two size, short basis, field capacity, and transform plan cap panic |
  | `DomainError::LengthMismatch`, `EvalError` | panic for lengths; evaluation paths return `AllocationError` |
  | `HermiteError::{Config, Polynomial, Hasse, LengthMismatch, DuplicatePoint}` | `HermiteError::{Allocation, DuplicatePoint}`; lengths panic |
  | `HasseError::{GeometryOverflow, LengthMismatch, ScratchMismatch, BatchCapacityExceeded, AllocationFailed, CoefficientCapacityExceeded, Polynomial, Product}` | panic, except allocation → `AllocationError` |

  Migration: match the specific struct or operation-family variant, treat
  length, geometry, scratch, and caller-knowable capacity mismatches as
  panics, and replace `?`/`unwrap` on the removed conversion arms with
  direct propagation of `AllocationError`.
  [#4](https://github.com/nanithefkuc/poly-ring/issues/4).
- **Breaking:** Capacity checks moved from values to panics and the
  degree/error signatures changed:
  `RemainderTree::remainders_into`, `JetPlan::evaluate_into`,
  `JetPlan::evaluate_batch_into`, `DerivativePlan::apply_into`,
  `DerivativePlan::apply_batch_into`, `DerivativePlan::output_coefficients`,
  and `MultiplicityPlan::evaluate_into` / `evaluate_batch_into` no longer
  return a capacity error; the capacity arm is gone, though multiplicity
  execution still returns `Result<(), AllocationError>` for reservation
  failures.
  `RemainderTree::new` returns `RemainderError`;
  `Polynomial::div_rem` / `remainder` / `*_mod` return `RemainderError`;
  `Polynomial::divide_by_x_power` returns `XPowerDivisionError`;
  `Polynomial::scaled_shifted` returns `AllocationError`.
  `multiply_rows_into` and `BivariatePolynomial::substitute_y_affine_truncated_fast`
  return `AllocationError`; the forced-route entries keep `ProductError`.
  `EvaluationDomain::additive_subspace` and `affine_coset` return
  `AllocationError`.
  `MultiIndex::checked_add` returns `Option<Self>`;
  `MultiIndex::total_degree` and `BivariatePolynomial::weighted_degree`
  return `u128` (the latter `Option<u128>`, `None` only for the zero
  polynomial); `WeightedTerm::weighted_degree` is a public `u128` field.
  `leading_term` compares a weighted dot product beyond `u128` by exact
  carry, never saturation.
  `HasseError` is removed. [#4](https://github.com/nanithefkuc/poly-ring/issues/4).
- **Breaking:** The crate moves to the `fgf` 4.x field model. Use
  `fgf =4.2.0`, `gfm =2.1.0`, and `butterfly-fft =2.0.1` alongside
  `poly-ring =2.0.0`; spell fields as `FiniteField<…>` and elements as
  `Elem<F>`. [#4](https://github.com/nanithefkuc/poly-ring/issues/4).
- **Breaking:** `Polynomial::factor`,
  `Polynomial::equal_degree_factorization`, `base_field_roots`,
  `binary_field_roots_into`, `linearized_roots`, `roth_ruckenstein_roots`,
  `roth_ruckenstein_roots_into`, `alekhnovich_roots`, and
  `alekhnovich_roots_into` take `F: fgf::FieldBuffer`, with `BinaryField`
  where the operation requires characteristic two. In 1.0.0 these functions were
  bounded by `fgf::kernel::FieldKernels` and, on the transform-gated paths,
  `butterfly_fft::kernel::ButterflyKernels`, while their candidate
  enumeration, trace splitting, and linearized coordinate basis read the
  field's multiplicative generator; they now name elements through
  `FieldElem::from_index` and `FieldElem::to_index` and never read a
  generator. `chien_roots` and `chien_roots_into` gain
  `F: fgf::HasGenerator`, because the Chien scan walks the field by
  generator steps; the NTT product route keeps the bound as well.
  `PolynomialField` does not require `HasGenerator`. Migration: for the
  first group, drop generator-driven code that fed these calls; for
  `chien_roots` and `chien_roots_into`, supply a field presentation that
  exposes a checked generator.
- **Breaking:** `internals::element_key` is removed. Root order is the
  presentation index (`FieldElem::to_index`), and factor order stays the
  canonical packed-byte order, so factor order is unchanged for 1.0.0
  callers. Migration: replace `element_key(element)` with
  `FieldElem::to_index(element)`; code that read the raw packed
  little-endian bytes uses `Elem::to_raw` instead.
- **Breaking:** Binary-only operations now require
  `F: fgf::binary::BinaryField` in addition to `FieldBuffer`, and the Chien
  search also requires `F: fgf::HasGenerator`: `EvaluationDomain`'s
  `additive_subspace`, `additive_subspace_with_basis`, `affine_coset`, and
  `affine_coset_with_basis`; `chien_roots` and `chien_roots_into`;
  `linearized_roots`; and
  `roth_ruckenstein_roots` / `roth_ruckenstein_roots_into`.
  `binary_field_roots_into` instead requires the exact characteristic-two
  bound `F: Field<Characteristic = fgf::prime::PrimeCharacteristic<2>>`, so
  characteristic-two `Components` presentations without a packed binary
  layout remain accepted. `EvaluationDomain<F>` is one type bounded by
  `FieldBuffer` in every feature set, so arbitrary-point domains over prime
  fields compile with and without `fft`; the `fft` feature selects the
  structured fast path for subspace and coset domains, and adds that path's
  plan cap and `transform_plan()` accessor. `RootError::UnsupportedField` is
  removed. Migration: for a prime field, use
  `EvaluationDomain::arbitrary` for arbitrary-point evaluation and
  interpolation, and `base_field_roots` for root extraction; non-binary
  callers never had working results for the binary-only operations.
- **Breaking:** `chien_equal_degree_crossover` returns `Option<usize>`
  instead of `usize`: `None` means the Chien-versus-equal-degree threshold
  overflows `usize`, which happens only for fields so wide that a
  full-field Chien scan is never the right answer, and `select_base_roots`
  routes those fields to the equal-degree backend. Migration: `None` means
  take the equal-degree route; match on the option instead of comparing a
  bare threshold.
- **Breaking:** `AlekhnovichLimits::roth_ruckenstein_crossover()` returns
  `Option<usize>`: `None` means the adaptive default, which honors the
  measured crossover but forces Roth–Ruckenstein on scalar backends, and
  `Some` is the explicit override set by
  `with_roth_ruckenstein_crossover`. Migration: match on the option instead
  of comparing against `20_000`; the default no longer reports a fixed
  number.
- **Breaking:** `ProductError::Plan` and `DomainError::TransformPlan` carry
  the rejected size and the field's plan cap (`{ size, cap }`).
  `DomainError` no longer implements `From<PlanError>`, and `ProductError`
  no longer implements `From<PlanError>`, `From<TransformError>`, or
  `From<NttError>`. `ProductError::Transform` and `ProductError::Ntt` are
  reserved and not produced.
- `additive_subspace_with_basis` and `affine_coset_with_basis` return
  `DomainError::NotSubspace` when `size` is not a power of two.
- **Breaking:** A transform whose plan table cannot be allocated no longer
  degrades to "no transform route". `butterfly-fft` 2.0 panics when an NTT
  plan table cannot be allocated and aborts when an additive-FFT plan table
  cannot be allocated.
- `poly-ring` depends on `gfm =2.1.0` for its GF(2) elimination:
  subspace-basis independence and the linearized/affine root solver build
  `gfm::bits::BitMatrix` systems and decompose or solve them with
  `gfm::bits::Ple`, so no GF(2) elimination remains in this crate. `gfm`
  types do not appear in the public API. See poly-ring
  [#4](https://github.com/nanithefkuc/poly-ring/issues/4).
- `linearized_roots` and the subspace-domain constructors document that
  `gfm`'s elimination buffers allocate without a fallible path.

### Fixed

- Packed inputs are interpreted by field value: prime aliases are reduced
  and padding bits of flat binary rows are cleared. Raw packed rows are
  canonicalized on entry, in every characteristic, so ingress,
  normalization, and equality agree with the field values.
  Already-canonical rows, including everything packed from `Elem` values,
  are unchanged.
- Newton interpolation built its basis over `X + α` and folded the
  discrepancy with an addition, which is exact only in characteristic two.
  Over odd-characteristic fields the denominators, the duplicate-point
  detection (which matched `a` against `−a`), and the interpolant itself
  were wrong. The basis is now `∏(X − α_j)` and the discrepancy subtracts;
  binary results are bit-identical.
- In 1.0.0 the parity-selected `Y` substitution dropped terms outside
  characteristic two; the bound now rejects those fields at compile time.
- Without `fft`, subspace and coset domains accepted non-binary fields; the
  constructors now require `BinaryField` in every build.
- Roth–Ruckenstein lifting validates its coefficient-prefix and frame-stack
  layouts before the constant-input early return, so a constant input with
  `max_degree = isize::MAX` panics as a geometry violation instead of
  returning an empty result.

## [1.0.0] - 2026-09-26

### Added

- `poly-ring` opens at 1.0.0 as the ecosystem's single polynomial-ring
  crate, carrying the univariate ring in full plus the surfaces this
  version adds.
- `BivariatePolynomial<F>` / `WeightedTerm` (`poly::bivariate`): the dense
  `Q(X,Y) = Σ Q_j(X)·Y^j` object, general-field by construction. The
  Hasse discrepancy, the `Y` substitutions, and the root predicate
  (`Y − f(X)` divides, not `Y + f(X)`) run through `binomial::<F>` instead
  of binary parity rules; ordinary ring operations (`add`, `sub`,
  `scaled`, `multiply`, `hasse_derivative`) and the warmed bulk ingress
  `assign_y_coefficients_packed` join the surface. The batched
  `substitute_y_affine_truncated_fast` runs on the ring's own product
  engine under `fft`.
- Sparse multivariate elements (`poly::monomial`, `poly::multivariate`):
  `MultiIndex<N>`, `Term<F, N>`, `MonomialOrder<N>` (lex, graded lex,
  weighted), and `SparsePolynomial<F, N>` — canonical sparse storage,
  scalar term-pair arithmetic, ordered multivariate Hasse evaluation
  (`evaluate_hasse`, `evaluate_jet_into`), leading terms under any order,
  and lossless conversions to and from the dense univariate and bivariate
  forms.
- `HermitePlan<F>` (`eval::hermite`): the inverse of multiplicity-weighted
  evaluation. Reconstructs the unique polynomial of degree below the total
  weight from every point's local jet through a prepared scalar CRT —
  ring multiplication, exact division, extended gcd, and jet translation;
  no matrices, no Gaussian elimination. Conflicting duplicate points are
  rejected at construction; zero weights stay legal.
- `HermiteError` joins the error surface; `HasseError` now carries this
  crate's own polynomial and product errors.
- Dense `Polynomial<F>` subtraction, additive negation, and the `is_one`
  identity query complete the named ring vocabulary. Square-free
  decomposition handles inseparable inputs through coefficient-field
  characteristic roots; distinct-degree and equal-degree factorization cover
  binary extension and odd-characteristic fields with deterministic factor
  ordering.
- `Polynomial::factor` and `Polynomial::is_irreducible` complete the
  factorization surface. Allocating base-field root extraction now retains
  linear factors over odd-characteristic fields as well as binary extensions;
  the scratch-backed root path remains binary to preserve its reuse contract.
- `ModulusPlan<F>` and `ModulusScratch<F>` provide reusable reduction,
  multiplication, squaring, exponentiation, inversion, and composition in
  `F[X]/(m)`. `Polynomial::compose` and `Polynomial::compose_mod` expose the
  corresponding one-shot compositions.

- Prime-field correctness across the ring: Karatsuba recombination,
  Euclidean division, Newton series inversion, subproduct-tree
  leaves, and Hasse derivatives now carry their signs and binomial factors
  through the field's characteristic instead of the characteristic-two
  shortcuts. Binary results are unchanged. Polynomial ingress
  (`from_coefficients`, `from_packed`, `assign_coefficients`,
  `assign_packed`, `set_coefficient`) canonicalizes prime-field lanes, so
  noncanonical raw inputs can no longer reach the packed kernels.
- `binomial<F>(upper, lower)`: the binomial coefficient as a field element,
  by Lucas' theorem over base-`F::CHARACTERISTIC` digits; parity rule in
  characteristic two.
- Prepared product engine (`poly::convolution`): `PolynomialField` (sealed,
  every packed field), `ConvolutionScratch`, and `multiply_rows_into` over
  coefficient-major batched lane rows. Routes: schoolbook/Karatsuba
  (always), the shared AFFT row pipeline (binary fields, `fft`), an NTT
  over Goldilocks and QuadMersenne31, and exact QuadMersenne31 embedding
  for Mersenne31. `Auto` keeps the measured binary crossovers and selects the
  Goldilocks NTT by shorter operand and batch width; the other prime routes
  remain explicit under `internals`.
- Prepared remainder tree (`eval::remainder`): `RemainderTree` and
  `RemainderScratch`, fast remainders of batched lane rows modulo arbitrary
  monic-normalized moduli by one Newton short-division descent over the
  shared product-tree topology (`eval::tree`, which multipoint evaluation
  now also uses). Prepared execution allocates nothing.
- Competitor benchmark harness (`benches/competitors.rs`) measuring
  multiplication, division, gcd/EEA, evaluation, and interpolation against
  `ark-poly` and `lambdaworks-math`. Its ring panel retains the matched-width
  comparison, while a separate Goldilocks product panel supplies identical
  coefficients to all libraries and checks exact agreement before timing.
  The measured numbers live in `BENCHMARKS.md`.

### Changed

- Goldilocks `Polynomial::multiply` and prepared `multiply_rows_into` select
  the existing number-theoretic transform at their measured crossovers.
  Smaller products retain the schoolbook and Karatsuba routes.

- QuadMersenne31 prepared products select the number-theoretic transform at
  the shared shorter-operand crossovers, and Mersenne31 products select the
  embedded QuadMersenne31 route past its own measured crossovers; smaller
  products retain the Karatsuba route.

- The one-shot `Polynomial::multiply` selects the number-theoretic
  transform for Goldilocks, `QuadMersenne31`, and Mersenne31 (embedded in
  `QuadMersenne31`) at their measured shorter-operand crossovers. The
  Goldilocks one-shot crossover moves 256 → 512: the earlier value no
  longer reproduces against the current kernels. Smaller products retain
  the schoolbook and Karatsuba routes.
- The manifest declares its package contents with an `include` list —
  sources, tests, benches, examples, and release documents — instead of an
  exclude list, and carries `readme`, `homepage`, `categories`, and
  `keywords` metadata.
- Coset evaluation takes `&TransformPlan<F>`. The transform crate merged its
  shifted plan into `TransformPlan::with_shift`, so the separate shifted-plan
  parameter no longer exists, and `ProductError::Transform` carries the
  transform crate's non-exhaustive `TransformError`.
- **Breaking:** Output-writing free functions now take the destination first;
  receiver methods keep the receiver and other inputs first and place output
  last. The public names now use `extended_gcd`, `divide_exact`,
  `BinaryRootScratch`, `binary_field_roots_into`, `RootLiftingBackend`,
  `RootLiftingCostKey`, `select_root_lifting`,
  `NEWTON_INTERPOLATION_CROSSOVER`, and
  `multiply_batch_truncated_into`. Implementation-only route controls and
  helpers moved under the unstable `internals` feature.
- The prepared remainder descent (`RemainderTree`, and with it
  `MultiplicityPlan` weighted evaluation) sizes each node's Newton short
  division by the live dividend length rather than by the node's prepared
  bound, so a dividend shorter than the tree's moduli no longer divides
  padded rows at every node. The quotient-times-modulus product is
  truncated to the rows the remainder reads, a single-lane descent
  multiplies the prepared reciprocal and modulus rows in place instead of
  broadcasting them per node, leaf output indices come from a prepared map
  rather than a rescan, and node depths come from the construction walk.
  Results, scratch sizes, and the allocation-free steady state are
  unchanged.
- Multipoint evaluation gains a lane-parallel Horner route that applies one
  Horner step across every point at once through the packed field kernels,
  and `MULTIPOINT_LANE_STEP_CROSSOVER` selects it against the
  subproduct-tree descent by multiply-add step count.
  `MultiplicityPlan::evaluate_batch_into` takes the same route for
  single-lane requests whose every multiplicity is one. Results and the
  allocation-free steady state are unchanged.
- The lane-parallel Horner route now multiplies its single accumulator in
  place with `fgf::ops::mul_elementwise_assign` and folds in each
  coefficient with `fgf::ops::add_assign_scalar`, and the Chien scan
  updates its running terms in place; both drop the ping-pong or
  successor buffer and the per-step broadcast fill or copy. The crate
  pins `fgf` 1.2.1 and `butterfly-fft` 1.0.2. Results and the
  allocation-free steady state are unchanged.

### Fixed

- `extended_gcd` and `truncated_eea` updated their Bézout cofactors with a
  field addition where the Euclidean recurrence requires a subtraction.
  Correct in characteristic two (where subtraction is addition); over
  prime fields the cofactor identity `s·a + t·b = g` held only up to
  sign. Binary results are unchanged.

### Removed

- The `parallel` placeholder feature and its optional `rayon` dependency.
  No source consumed it; batch-axis parallelism is not in the 1.0 surface.

- `Polynomial::inverse_mod_x_power_naive` is removed. The naive series
  solver survives only as the `naive_series_inverse` test oracle in
  `tests/oracles.rs`; no shipped path called it.
