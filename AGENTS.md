# AGENTS.md

Working rules for `poly-ring`. Rustdoc owns API contracts, `README.md` owns
scope and usage, `BENCHMARKS.md` owns public measurements, and `CHANGELOG.md`
owns release changes and migration guidance. Public files never reference
planning material.

## Scope and ownership

`poly-ring` computes in the polynomial ring 𝔽[x] over one `fgf::FieldBuffer`
presentation 𝔽, together with its row form 𝔽[x][y], its sparse form
𝔽[x₁…xₙ], its quotients 𝔽[x]/(m) for any runtime modulus m, its truncations
𝔽[x]/(xᵗ), evaluation at points of 𝔽, and Hasse derivatives. Power-series
inversion and Roth–Ruckenstein and Alekhnovich lifting are computations in
the truncated quotient, not a second object. The crate receives polynomials
and returns polynomials or facts about them — values, roots, factors.

It is not a codec, matrix library, or transform buffer. Transforms belong to
`butterfly-fft`; field presentations and maps to `fgf`; matrices and GF(2)
elimination to `gfm`; ideals and Gröbner bases to `order-domain`;
𝔽[x]-modules to `polymat`; decoding pipelines to engines. Linearized solving
stays because it reads an ordinary polynomial; the composition ring of
linearized polynomials is out of scope. Never re-host a lower crate's solved
problem.

Binary-only operations bound `BinaryField`; generator-walking operations
bound `HasGenerator`; transform routes are exact-type fast paths, never the
ring's admission set.

`src/cost.rs` is private and holds pure strategy selectors over explicit cost
keys. `BackendClass::detect` queries upstream field selection; selectors
themselves perform no CPU detection. The module is reachable only through the
`internals` facade. Threshold changes require independent correctness checks
and a paired measurement campaign.

## Required workflow

Run routine commands from the crate root through `just`:

```sh
just test [ARGS]        # all-features run on the host's best backend
just features           # no-default, default, all-features
just test-tiers         # one run per declared tier
just lint               # fmt and clippy at both feature ends, -D warnings
just doc                # rustdoc with warnings denied
just msrv               # +1.93.0 check, all features and targets
just api                # stable inventory and one-path gate
just cover              # per-tier merged coverage, 95% gate
just validate           # the pull-request gate
```

`just validate` runs before opening a pull request; a focused regression runs
first while iterating. `just doctor` confirms tooling before assuming it.
Edition 2024, MSRV 1.93 (the `fgf` floor).

`justfile` is a byte-identical vendored copy; editing it fails the umbrella's
`just drift` check. Crate-specific values (`CRATE`, `MSRV`, `TIERS`, `MIRI`,
`COV_IGNORE`, `API_*`) and recipes live in `crate.just`.

## Algebra and storage invariants

- **Compose `fgf`, never re-host.** Coefficient work runs through scalar
  `fgf::Elem` below the measured lane-bytes crossover and through
  `fgf::ops` packed kernels above it. No hand-rolled field loop anywhere.
- **Compose `butterfly-fft` for structured domains.** Subspace and affine
  coset evaluation/interpolation call `TransformPlan` and the
  monomial↔novel conversion under the `fft` feature. The arbitrary-point
  Horner and subproduct-tree paths are this crate's own; there is no second
  additive FFT.
- **Compose `gfm` for GF(2) elimination.** Subspace-basis independence and
  the linearized/affine root solver build `gfm::bits::BitMatrix` systems and
  decompose or solve them with `gfm::bits::Ple`. The basis check is this
  crate's, including in the non-`fft` build; the elimination is `gfm`'s.
  No elimination over element keys is local.
- **One ring, canonical representations.** `Polynomial<F>` stores `fgf`'s
  packed little-endian bytes, low degree first, with no trailing zero
  coefficient surviving any constructor or mutation; the zero polynomial is
  the empty buffer and its `degree()` is `None`. `BivariatePolynomial<F>`
  keeps normalized rows and drops trailing zero `Y` rows, including on
  partial failure — a representation stays canonical even when an operation
  errors. `SparsePolynomial<F, N>` stores exactly its nonzero terms, sorted
  ascending lexicographically on the exponent arrays (variable 0 first),
  duplicates merged, no zero coefficients. Dense↔sparse conversions are
  explicit and lossless.
- **Characteristic-exact, not binary-first.** Hasse factors, `Y`
  substitutions, and root signs run through `binomial::<F>` and the field's
  negation. A parity mask is a characteristic-two optimization, never the
  general rule; no factorials over finite fields.
- **`inv(0) == 0` is inherited from `fgf`.** Test pivots and roots with
  `is_zero()`; never infer singularity or "not a root" from a division
  result.
- **Checked geometry, fallible reservation.** Validate public buffer geometry
  before execution. Document each operation's errors and failure-state
  guarantees; preserve canonical representations when an operation fails.
  Do not infer transactionality from the presence of a typed error.
- **Ecosystem mutation vocabulary.** `_into` overwrites a write-only
  destination, `_assign` folds into its destination, `_with` consumes
  prepared state, and `_scratch` borrows a caller-owned workspace. A
  reusable preparation and a mutable execution scratch are separate types.
  Output-writing free functions take the destination first.

## Modules and features

Source subtrees use the module-named file style: `eval.rs` beside `eval/`,
`poly.rs` beside `poly/`. A module-named file holds the subtree's module doc,
submodule declarations, re-exports, and genuinely shared surface; concrete
implementations are submodules. Public module files are facades only. Preserve
that style. `src/geometry.rs`, `src/cost.rs`, and `src/error.rs` stay private.

The stable module set is closed for the major version: `poly`, `eval`,
`roots`, `derivative`, `jet`, and the feature-gated `internals` facade.

| Module | Role |
| --- | --- |
| `poly` | the ring: arithmetic, schoolbook/Karatsuba/AFFT/NTT products, bivariate and sparse forms, division, gcd/EEA, factorization, prepared quotient rings, series |
| `eval` | multipoint evaluation and interpolation, domains, Hermite reconstruction, `fft`-gated transform composition |
| `roots` | Chien search, base-field roots, linearized solving, Roth–Ruckenstein and Alekhnovich lifting |
| `derivative`, `jet` | Hasse derivative plans; truncated Taylor translation |
| `cost` | private: `BackendClass`, measured crossovers, and pure strategy selectors, reachable only through `internals` |
| `error` | private: hand-rolled error enums, one per failure domain, re-exported at the crate root |
| `internals` | re-export-only unstable facade |

Features:

- `default = ["std", "simd", "fft"]`.
- `std` forwards `fgf/std` and `gfm/std`.
- `simd` implies `std`: `fgf`'s backend cache is a `LazyLock`, and a
  simd-without-std build would compile and silently run scalar. It forwards
  `fgf/simd` and `gfm/simd`.
- `fft` activates the optional `butterfly-fft` dependency and works without
  `std` — the transform core is `no_std`-capable and everything it gates here
  is too. `std` and `simd` forward to it through the weak `butterfly-fft?`
  activation only when `fft` selected the dependency.
- `internals = []` exposes this crate's own unstable surface
  (`karatsuba_multiply`, `ProductRoute`, `binomial_odd`, the affine `Y`
  substitution, the evaluation-backend query, and every `cost` item) as a
  re-export-only facade. It activates no dependencies and never enables
  `fgf`'s `internals`. Stable APIs do not depend on it. The self
  dev-dependency turns the feature on for tests and benches without leaking it
  into the published dependency graph.

Dev-dependencies: `ark-ff`/`ark-poly`, `lambdaworks-math`, and
`winter-math` are the competitor panel; `criterion` runs without its default
features; `proptest` covers property suites; fixed-seed LCG helpers follow
`fgf`'s `noise` shape. Never `rand`, never a runtime dependency outside the
allowlist.

## Public API surface

`poly-ring` adopts umbrella A1–A10 in full. Public modules are facades:
documentation, attributes, module declarations, and explicit re-exports only,
never operation bodies. Each stable item has exactly one path. The crate root
exports only the shared error types. `cost` and `error` are private modules.

New stable items are placed by this ordered first-match list:

1. polynomial types, ring operations, division/gcd/EEA, factorization,
   quotient rings, series, prepared products and their scratch/strategy types
   go in `poly`;
2. evaluation/interpolation, domains, Hermite, multiplicity, remainder trees
   and their scratch go in `eval`;
3. root finding (Chien, base-field, linearized, lifting) and their
   scratch/limits go in `roots`;
4. a Hasse derivative plan goes in `derivative`; jets go in `jet`;
5. an error type used across modules stays at the crate root; an error type
   owned by one module may live there;
6. otherwise, stop and ask the maintainer.

Beyond the named query/policy list, the stable API exposes no backend facts:
no tier list, measured crossover, capability boolean, kernel name, or cost
key. The list is `ProductStrategy` — caller policy, because forcing `Afft`
has observable, documented failure behavior. `src/cost.rs` items,
`EvaluationBackend`/`evaluation_backend`, and every other backend fact are
reachable only through `internals`. External re-exports appear only for types
that occur in public signatures. `PolynomialField` is sealed with a private supertrait, and
stable signatures never require `internals`.

`api/` is the source-level contract: `surface.py`, its fixture tests,
`inventory/`, and `metadata.txt`. `just api` regenerates each inventory from
the pinned `API_NIGHTLY` and `API_PUBLIC_API` toolchain, then fails on any
difference from the committed files, on any item reachable through two stable
paths, on any glob re-export outside `internals`, and when the all-features
document exports a stable path the stable-feature document does not.
`just api-update` rewrites the inventory and runs only inside an authorized API
change. The committed configurations are portable (`--no-default-features`),
default, and all-stable-features (`fft,simd,std`); a stable surface must be
identical on every supported target. The stable surface carries no
target-dependent `cfg`, so the three target cells must agree. That check
covers export paths only; methods, impls, or signatures added under
`cfg(feature = "internals")` are excluded by rule F4 and review, not by this
check.

## Error classification

Umbrella E1–E4 decides whether a broken contract is a compile-time
assertion, a panic, or a value. Moving a row is an API change.

|Check|Class|Evidence test|
|---|---|---|
|Const-generic capacities and type-parameter bounds|E1, compile time|Sealed `PolynomialField`, `BinaryField`/`HasGenerator` bounds in `tests/behavior/admitted_fields.rs`|
|Type-dependent construction limits|E2, none|Every such limit is an E1 bound or an E3 representable-range check|
|Representable-size geometry: a derived length, offset, or byte count that overflows `usize` or exceeds the `Vec` limit, in every feature configuration|E3, panic before writes|`capacity_limits::convolution_required_buffer_geometry_panics`, `capacity_limits::sparse_dense_conversion_huge_columns_are_geometry_panics`, `capacity_limits::bivariate_huge_row_counts_are_geometry_panics`, `capacity_limits::multiplicity_overflow_branches_name_their_operation`, `lift_divide_conquer::roth_ruckenstein_impossible_layout_panics_before_draining`, `poly_edges::shifted_operations_name_themselves_on_geometry_overflow`, `jet_edges::unrepresentable_staging_panics`, `eval_instantiations::validation_rejects_bad_geometries_over_every_instantiated_field`|
|Caller buffer geometry: slice and byte lengths that disagree with the declared operand, output, or plan|E3, panic before writes|`remainder::zero_modulus_is_rejected_and_geometry_errors_preserve_output`, `prepared_evaluation::remainder_validation_names_each_violation`, `convolution_coverage::buffer_and_capacity_violations_report_their_contexts`|
|Caller scratch geometry: coefficient, lane, or batch capacity, or a scratch built for another plan/tree|E3, panic before writes|`eval_branches::multiplicity_zero_weight_and_scratch_mismatch`, `eval_branches::multiplicity_tree_mismatch_leaves_the_scratch_reusable`, `prepared_evaluation::jet_batch_validation_names_each_violation`, `prepared_evaluation::jet_scratch_rejection_leaves_the_scratch_reusable`|
|Caller-knowable capacity and domain limits: an input above a prepared coefficient bound, a subspace/coset size that is not a power of two, a short basis, a size above the field or transform cap, a zero factor degree, or a point support above the field|E3, panic before writes|`capacity_limits::newton_basis_huge_support_is_a_geometry_panic`, `eval_instantiations::validation_rejects_bad_geometries_over_every_instantiated_field`, `eval_edges::subspace_sizes_reject_non_subspaces_and_overcapacity`, `factor_instantiations::equal_degree_splits_recover_for`, `eval_edges::arbitrary_domains_reject_empty_and_overfull_supports`|
|Empty support or zero size where a count is required|E3, panic before writes|`eval_edges::arbitrary_domains_reject_empty_and_overfull_supports`, `eval_branches::multiplicity_zero_weight_and_scratch_mismatch`|
|Allocation refusal of a reservation poly-ring makes itself|E4, `AllocationError`|`behavior::alloc_resistance`, `eval_error_coverage::multiplicity_scratch_reports_leaf_staging_reservation_failure`, `eval_error_coverage::jet_scratch_reports_scalar_output_reservation_failure`, `eval_error_coverage::remainder_scratch_names_staging_reservation_failure`|
|Data-dependent algebraic outcome (zero divisor, non-exact division, constant modulus, non-invertible residue, zero constant term, zero polynomial factorization, not square-free, mixed factor degree, duplicate points, dependent basis, forced transform plan capacity, resource limit, zero bivariate polynomial, not linearized)|E4, one struct or a small operation-family enum|`behavior::factorization`, `behavior::roots`, `behavior::eval_edges`, `behavior::quotient`, `eval_error_coverage`|

Every E3 panic names the operation. Every E4 type represents one documented
condition, or exactly the fixed set of conditions one operation can return;
operation-family enums combine that set with `AllocationError` and never with
an internal invariant. `#[non_exhaustive]` is reserved for types whose
payloads may grow.

A required buffer whose byte length is not representable is E3 geometry
and panics; an optional transform work buffer that is not representable
only leaves the transform route uncached, so execution falls back. Evidence:
`capacity_limits::convolution_required_buffer_geometry_panics` and
`capacity_limits::convolution_optional_transform_geometry_falls_back` for
the required/optional split, and
`transform_limits::unrepresentable_transform_geometry_falls_back_to_schoolbook`
for the fallback.

## Backend selection

This crate owns no SIMD kernels and no detection. `simdispatch`, reached
through `fgf`, is the single source for detection, ordering, and the
process-startup downgrade-only `SIMD_BACKEND` request; per-field selection is
`backend_for::<F>()`. `BackendClass::detect` wraps the selected backend once
per stage and threads it into the pure selectors — never a second probe,
override, or cache.

`crate.just` declares `TIERS = v3_gfni_crypto v3 v2 scalar`: the tiers `fgf`'s
packed field ops reach and, through `fft`, `butterfly-fft`'s butterflies.
`just test-tiers` and `just cover` start one process per tier because
dispatch resolves one backend per process. An unsupported requested tier
falls back; a green forced-tier run is not execution evidence — inspect the
reported backend.

## Safety and tests

Library code is `#![forbid(unsafe_code)]` at the crate root; SIMD lives
upstream. The attribute covers `src/` and its in-module tests, not the
separate test crates. The repository's only unsafe is the trait-mandated
`GlobalAlloc` surface of the two test-only allocators below. Any new unsafe
needs a per-item allowance, a SINCE–THUS proof, and an entry here.

| Item | Residue | Proof |
| --- | --- | --- |
| `tests/zero_alloc.rs`: `CountingAllocator`'s `GlobalAlloc` impl | Test-only counting callbacks | Pointers and layouts forward unchanged to `System`; only the thread whose gate is set increments the counter, so parallel sibling tests are never charged; null results are not counted. |
| `tests/behavior/alloc_resistance.rs`: `FailingAllocator`'s `GlobalAlloc` impl | Test-only refusal gate | Refuses only above the thread-local threshold and never while a thread unwinds, so assertion messages still allocate and failures stay visible; a matched-size gate refuses an exact allocation count once, then disarms; failed thread-local access defaults to not refusing. |

Allocation contracts:

- `tests/zero_alloc.rs` proves steady-state zero allocation for the
  `*_into` and scratch-owning paths over binary and prime fields, including
  first calls from a fresh scratch and packed row-buffer reuse. This is a
  per-path contract, not a crate-wide property: operations without a scratch
  form may allocate by design.
- `tests/behavior/alloc_resistance.rs` exercises fallible reservation paths
  with an allocation-refusal gate. Preserve the operation-specific error and
  state guarantees it checks; do not generalize these to untested paths.

Test layout and discipline:

- `tests/oracles.rs` holds naive scalar references, structurally unrelated to
  every dispatched path and never optimized. An implementation is never its
  own oracle.
- `tests/behavior.rs` pulls the `tests/behavior/` files through explicit
  `#[path]` declarations; the `*_instantiations`, `*_coverage`, and
  `*_edges` files each defend one surface. Public behavior is tested from
  outside the crate; private state is exercised by in-module tests.
- Tests assert exact values, error variants with payloads, boundaries, and
  state preservation. Panic tests match only a stable operation-specific
  fragment. No source-text, field-copy, or forwarding assertions.
- Deterministic inputs only: fixed-seed LCG in `fgf`'s `noise` shape. No
  `rand`, no snapshot framework, no async test runtime.
- `MIRI` is empty, so `just unsafe-check` reports and skips. `COV_IGNORE` is
  empty: every library line counts toward the coverage gate.

## Benchmarks

Standard evaluation hosts are `cachy` (Golden Cove, Intel Core i7-12700K,
`FEC_GOLDEN_CORE=8`) and `zbox` (Willow Cove, Intel Core i5-1135G7,
`FEC_GOLDEN_CORE=3`). Records name hosts by microarchitecture; never measure
on a development laptop. The bench recipes taskset to `$FEC_GOLDEN_CORE` and
warn when it is unset; verify actual affinity.

```sh
FEC_GOLDEN_CORE=8 just bench-save poly   # baseline on the comparison commit
FEC_GOLDEN_CORE=8 just bench poly        # candidate against the baseline
```

A performance comparison reruns its baseline in the same session, interleaves
variants, and retains an unchanged control. Public measurement refreshes must
state their sampling and aggregation without claiming an optimization result.
Separate construction from prepared execution; include allocation when it is
part of the operation being measured. Check correctness before timing.
Record CPU, OS, toolchain, resolved backends, geometry, aggregation, and warmup
in `BENCHMARKS.md`: units in headers, `-` for unavailable values, factual
caveats without result commentary. Internal timings belong in git-ignored
storage. Never change a crossover from reasoning or cross-session comparisons.

Target classification — what is public API versus internal tuning:

| Target | Classification |
| --- | --- |
| `poly` | Mixed. Public: the `schoolbook` multiply arms and the `divide`, `gcd`, `gcd/ext`, and `series` groups. The `karatsuba/*` arms call `internals::karatsuba_multiply` — internal tuning, excluded from the public record. Requires `internals` to build. |
| `prepared` | Mixed. Public: `construct-scratch` and `execute/auto` arms over `ConvolutionScratch` and `multiply_rows_into`. The `execute/karatsuba` and `execute/transform` arms and the `prepared_tuning/goldilocks` group use `internals` for crossover evidence and are excluded from the public record. Unsupported forced transforms are omitted rather than rerouted. Requires `internals` to build. |
| `hasse` | Public, all arms: `MultiplicityPlan` construction, scratch construction, and steady-state weighted evaluation across binary and prime fields, uniform and nonuniform multiplicities. |
| `competitors` | Public and dev-only comparison arms. The original ring operations compare `Gf64` against Goldilocks at matched element width, not identical field arithmetic. The matched Goldilocks product panel supplies identical coefficients and checks exact agreement across libraries before timing. The Goldilocks Hasse panel also checks outputs; multiplicities above one use explicitly composed baselines. Copyleft libraries stay outside the build. Confirm each comparator actually ran. |

The bench recipes pass `--all-features`, so targets requiring `internals`
build. `bench-save NAME` selects a target and saves Criterion's `before`
baseline; `bench NAME` compares against it. Public timing records do not
substitute for the internal A/B evidence needed to change a selector.

## Documentation and release

Rustdoc states contracts: what an operation computes, its invariants, its
panics, and who owns each buffer. Every public item and module carries a
one-line summary; `just doc` treats warnings as errors. Doc comments name the
layout when a packed buffer is read. Prose uses third person, present tense,
and plain words. Measured effects belong in `BENCHMARKS.md`, not guides or
comments. Public files never cite private planning material.

`README.md` covers scope, usage, features, build instructions, MSRV, and
license with the AI-authorship warning. `CHANGELOG.md` follows Keep a
Changelog 1.1.0 with a maintained topmost `Unreleased` section; breaking
entries carry migration guidance.

The manifest is publishable and carries no `publish = false` gate. The `include` list follows the
ecosystem convention — `src/`, `tests/`, `benches/`, `examples/`, `README.md`,
`LICENSE`, `CHANGELOG.md` — so a packaged tree carries the library, its
tests and benches, and user-facing documents only; `AGENTS.md`,
`BENCHMARKS.md`, the command surface, and CI stay outside. Release
verification runs from a packaged copy against published dependencies; the
umbrella patch table is for local integration and is never edited to hide a
resolution failure.

Commit subjects stay near ten words, shaped `poly-ring: short verb phrase`.
What changed and why lives in the pull request and `CHANGELOG.md`. One crate
per pull request, validation green before it opens.
