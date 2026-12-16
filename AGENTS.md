# AGENTS.md — `poly-ring`

Crate-local operating guide for `poly-ring` (shared ecosystem rules live in
root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Branch model & contribution rules:** `CONTRIBUTING.md`
- **Public measurements:** `BENCHMARKS.md`; git-ignored `bench-records/` holds captures
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

## Scope & Tooling Quick Start

`poly-ring` computes in the polynomial ring 𝔽[x] over one `fgf::FieldBuffer`
presentation, together with its row form 𝔽[x][y], sparse form 𝔽[x₁…xₙ],
quotients 𝔽[x]/(m), truncations 𝔽[x]/(xᵗ), evaluation at points of 𝔽, and Hasse
derivatives. Power-series inversion and Roth–Ruckenstein / Alekhnovich lifting
are computations in the truncated quotient, not a second object. It is not a
codec, matrix library, or transform buffer: transforms belong to
`butterfly-fft`, field presentations to `fgf`, GF(2) elimination to `gfm`,
ideals to `order-domain`, 𝔽[x]-modules to `polymat`, decoding pipelines to
engines. Never re-host a lower crate's solved problem.

Run all build, test, and benchmark commands on a remote compute node (`U1`);
run `just --list` for the exact recipe surface:

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` / `just test tiers` — host tests, or every tier in
  `scripts/common.sh`'s `TIERS`.
- `just validate` / `just validate <check>` — full PR gate or a single check
  (`lint`, `doc`, `deps`, `features`, `miri`, `coverage`, `api`, `msrv`,
  `cross`, `package`, `publish-dry`).
- `just api-update` — regenerate `api/` inventory (authorized API change only).
- `just release-preflight <X.Y.Z> [BASE]` — advisory `release:*` Issue/PR audit (`U9`).
- `just bench <mode> [ARGS]` — crate benchmarks (pin to `ETALE_CORE` under
  `etale-bench` per `B2`); modes in `scripts/bench.sh`.

Normal `cargo` commands are fine for fast inner-loop work.

## Closed Public Module Surface (`A1`, `A2`)

The stable module set is closed for the major version. Every stable item has
exactly one canonical export path behind facade modules.

| Module | Holds |
| --- | --- |
| `poly_ring` (crate root) | `PolynomialField` (sealed), shared error types |
| `poly` | the ring: arithmetic, products, bivariate/sparse forms, division, gcd/EEA, factorization, prepared quotient rings, series |
| `eval` | multipoint evaluation, interpolation, domains, Hermite reconstruction, `fft`-gated transform composition |
| `roots` | Chien search, base-field roots, linearized solving, Roth–Ruckenstein and Alekhnovich lifting |
| `derivative`, `jet` | Hasse derivative plans; truncated Taylor translation |
| `internals` | feature-gated re-export-only facade (`karatsuba_multiply`, `ProductRoute`, `binomial_odd`, affine `Y` substitution, evaluation-backend query, every `cost` item) |

Placement rules (first match):

1. Polynomial types, ring operations, division/gcd/EEA, factorization, quotient
   rings, series, prepared products and their scratch/strategy types → `poly`.
2. Evaluation/interpolation, domains, Hermite, multiplicity, remainder trees
   and their scratch → `eval`.
3. Root finding (Chien, base-field, linearized, lifting) and their scratch →
   `roots`.
4. A Hasse derivative plan → `derivative`; jets → `jet`.
5. An error type used across modules stays at the crate root; one owned by a
   single module may live there.
6. Otherwise stop and ask the maintainer.

Surface constraints:

- Public modules (`src/poly.rs`, `src/eval.rs`, `src/roots.rs`,
  `src/derivative.rs`, `src/jet.rs`) are facades: documentation, attributes,
  module declarations, and explicit re-exports only; implementations sit in
  private submodules. `src/geometry.rs`, `src/cost.rs`, and `src/error.rs` are
  private.
- `src/internals.rs` is the sole `cfg(feature = "internals")` site; it compiles
  unconditionally and exposes no stability promise. Nothing behind `internals`
  is a compatibility guarantee.
- Beyond `ProductStrategy` (caller policy, because forcing `Afft` has
  observable documented failure behavior), the stable API exposes no backend
  facts: no tier list, measured crossover, capability boolean, kernel name, or
  cost key. `EvaluationBackend`/`evaluation_backend` and every `cost` item are
  `internals`-only. External re-exports appear only for types in public
  signatures. `PolynomialField` is sealed with a private supertrait.
- Sysroot paths are written absolutely (`::core::…`, `::alloc::…`, `::std::…`);
  never reach for `std` outside its functional gate.

## Error Classification (`A3`)

Changing any row is a breaking API change. Every fallible constructor returns
a single-condition struct; the crate never uses a catch-all enum.

| Check | Class |
| --- | --- |
| Const-generic capacities and type-parameter bounds (sealed `PolynomialField`, `BinaryField`/`HasGenerator`) | E1, compile time |
| Type-dependent construction limits | E1 bound or E3 representable-range check (never a silent limit) |
| Representable-size geometry: a derived length, offset, or byte count that overflows `usize` or exceeds the `Vec` limit | E3, panic before writes, naming the operation |
| Caller buffer/scratch geometry: slice or byte lengths disagreeing with the declared operand, output, or plan | E3, panic before writes |
| Caller-knowable capacity and domain limits: input above a prepared coefficient bound, non-power-of-two subspace/coset size, short basis, zero factor degree, point support above the field | E3, panic before writes |
| Allocation refusal of a reservation poly-ring makes itself | E4, `AllocationError` |
| Data-dependent algebraic outcome (zero divisor, non-exact division, constant modulus, non-invertible residue, zero polynomial factorization, not square-free, duplicate points, dependent basis, forced transform capacity, zero bivariate polynomial, not linearized) | E4, one struct or a small operation-family enum |

Every E3 panic names the operation and offending operand; rejected execution
leaves destination and scratch unchanged. Every E4 type represents one
documented condition, or exactly the fixed set one operation can return;
operation-family enums combine that set with `AllocationError` and never an
internal invariant. `#[non_exhaustive]` is reserved for types whose payloads
may grow. A required buffer whose byte length is not representable is E3
geometry and panics; an optional transform work buffer that is not representable
only leaves the transform route uncached, so execution falls back.

## Domain Invariants (frozen for 2.x)

- **Compose `fgf`, never re-host.** Coefficient work runs through scalar
  `fgf::Elem` below the measured lane-bytes crossover and through `fgf::ops`
  packed kernels above it. No hand-rolled field loop anywhere.
- **Compose `butterfly-fft` for structured domains.** Subspace and affine coset
  evaluation/interpolation call `TransformPlan` and the monomial↔novel
  conversion under the `fft` feature. The arbitrary-point Horner and
  subproduct-tree paths are this crate's own; there is no second additive FFT.
- **Compose `gfm` for GF(2) elimination.** Subspace-basis independence and the
  linearized/affine root solver build `gfm::bits::BitMatrix` systems and
  decompose or solve them with `gfm::bits::Ple`. The basis check is this
  crate's; the elimination is `gfm`'s.
- **One ring, canonical representations.** `Polynomial<F>` stores `fgf`'s
  packed little-endian bytes, low degree first, with no trailing zero
  coefficient surviving any constructor or mutation; the zero polynomial is the
  empty buffer and its `degree()` is `None`. `BivariatePolynomial<F>` keeps
  normalized rows and drops trailing zero `Y` rows, including on partial
  failure. `SparsePolynomial<F, N>` stores exactly its nonzero terms, sorted
  ascending lexicographically (variable 0 first), duplicates merged. Dense↔sparse
  conversions are explicit and lossless.
- **Characteristic-exact, not binary-first.** Hasse factors, `Y` substitutions,
  and root signs run through `binomial::<F>` and the field's negation. A parity
  mask is a characteristic-two optimization, never the general rule; no
  factorials over finite fields.
- **`inv(0) == 0` is inherited from `fgf`.** Test pivots and roots with
  `is_zero()`; never infer singularity or "not a root" from a division result.
- **Checked geometry, fallible reservation.** Validate public buffer geometry
  before execution. Preserve canonical representations when an operation fails;
  do not infer transactionality from the presence of a typed error.
- **Mutation vocabulary.** `_into` overwrites a write-only destination,
  `_assign` folds into its destination, `_with` consumes prepared state, and
  `_scratch` borrows a caller-owned workspace. A reusable preparation and a
  mutable execution scratch are separate types. Output-writing free functions
  take the destination first.

## Backends, Coverage & Benchmarks

- **Dispatch:** this crate owns no SIMD kernels and no detection. `simdispatch`,
  reached through `fgf`, is the single source for detection, ordering, and the
  process-startup downgrade-only `SIMD_BACKEND` request; per-field selection is
  `backend_for::<F>()`. `BackendClass::detect` wraps the selected backend once
  per stage and threads it into the pure selectors — never a second probe,
  override, or cache. `kernel::POLY_RING_TIERS` holds this crate's tiers; the
  cached `Selection` resolves once per process.
- **Tiers:** `v3_gfni_crypto`, `v3`, `v2`, `scalar` — the tiers `fgf`'s packed
  field ops reach and, through `fft`, `butterfly-fft`'s butterflies. `just test
  tiers` and coverage start one process per tier because dispatch resolves one
  backend per process. An unsupported requested tier falls back; a green
  forced-tier run is not execution evidence — `POLY_RING_REQUIRE_TIER` in
  `tests/backend.rs` fails closed when the resolved backend differs.
- **Coverage (`U7`):** `COV_IGNORE` is empty — every library line counts toward
  the ≥95% gate. CI runs the `native` shard plus the `v3_gfni_crypto` tier under
  Intel SDE via `.github/scripts/sde-runner.sh` (`just _cover-shard` /
  `just _cover-merge`, which verifies every shard's build identity).
- **Unsafe / Miri:** the library denies unsafe (`#![forbid(unsafe_code)]`);
  `MIRI` is empty, so `just validate miri` reports and skips; see `UNSAFE.md`
  for the test-only allocator residues (13 `GlobalAlloc` wrappers across `tests/`).
- **Benchmarks (`B1`–`B5`):** the public targets are `poly`, `prepared`, and
  `hasse`; `competitors` runs the dev-only comparison panel (`ark-ff`,
  `lambdaworks-math`, `winter-math`), which is never part of the published
  package. Performance changes land with before/after pairs from one session
  pinned to `ETALE_CORE`; never publish a number without its record and never
  put numbers in prose or comments.

## Tests

Public contracts belong in integration tests under `tests/`; private state
belongs in local unit tests. `tests/behavior.rs` pulls the `tests/behavior/`
files through explicit `#[path]` declarations; the `*_instantiations`,
`*_coverage`, and `*_edges` files each defend one surface. `tests/oracles.rs`
holds naive scalar references, structurally unrelated to every dispatched path
and never optimized — an implementation is never its own oracle. Every
documented identity has an independent behavioral check. Formal derivatives are
checked through monomial-basis differentiation. Tests assert exact field
values, error variants with payloads, boundaries, and state preservation —
never source text, Debug formatting, error wording, or forwarding; panic tests
match only a stable operation-specific fragment. A bug fix includes a regression
that fails for the observed bug. Deterministic inputs only: fixed-seed LCG in
`fgf`'s `noise` shape; never `rand`, no snapshot framework, no async test
runtime.

## Documentation & Release

Public items and modules need summary sentences and complete errors, panics,
layout, and ownership contracts: third person, present tense, plain words, no
temporal status or history in prose. Measurements are linked rather than quoted.
Public files never cite private planning material. The package allowlist covers
sources, tests, benchmarks, examples, and user-facing release documents;
`AGENTS.md`, `BENCHMARKS.md`, tooling, CI, and external harnesses stay outside
the package. `CHANGELOG.md` keeps an `Unreleased` section above release entries;
breaking entries include migration guidance.