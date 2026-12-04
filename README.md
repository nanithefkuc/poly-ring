> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

> [!WARNING]
> `poly-ring` makes no constant-time guarantee. Division, gcd,
> factorization, and root search branch on intermediate values, and field
> arithmetic comes from variable-time `fgf`. Handling secret elements,
> coefficients, or buffers requires a separate audit.

# poly-ring — The Polynomial Ring over Finite Fields

`poly-ring` computes in 𝔽[x] and its quotients over any `fgf::FieldBuffer`
field; it receives polynomials and returns polynomials or facts about them —
values, roots, factors. The object is 𝔽[x] over one presentation 𝔽, together
with its row form 𝔽[x][y], its sparse form 𝔽[x₁…xₙ], its quotients 𝔽[x]/(m)
for any runtime modulus m, its truncations 𝔽[x]/(xᵗ), evaluation at points
of 𝔽, and Hasse derivatives. Power-series inversion and Roth–Ruckenstein and
Alekhnovich lifting are computations in the truncated quotient, not a second
object.

The dense monomial-basis `Polynomial<F>`, the row-canonical
`BivariatePolynomial<F>`, and the sparse `SparsePolynomial<F, N>` with
explicit monomial orders share that ring object: multiply, divide,
differentiate, evaluate, interpolate, factor, find roots, and work in a
quotient. Conversions between the dense and sparse forms are explicit and
lossless.

| Main property | What it provides |
| --- | --- |
| Checked public API | Typed errors describe invalid polynomial, buffer, workspace, and domain geometry. |
| Composed field arithmetic | Coefficient operations use `fgf` scalar elements and packed kernels. |
| Composed elimination | Subspace-basis independence and linearized/affine root solving build and solve `gfm::bits` systems; no GF(2) elimination is local. |
| Reusable workspace | Prepared products and weighted evaluation have scratch-backed execution, covered by counting-allocator tests. |
| Structured domains | Subspace and coset evaluation and interpolation compose `butterfly-fft` under the `fft` feature; the Horner and subproduct-tree paths are this crate's own. |
| Characteristic-exact | Hasse derivatives, `Y` substitutions, and root signs take binomial factors in the field's characteristic, never as parity masks or factorials. |
| Runtime SIMD | `fgf` field kernels and `butterfly-fft` additive butterflies are selected upstream; the crate owns no kernels and no detector. |
| Portable builds | `no_std` plus `alloc` core ring; the `fft` feature composes transforms without `std`. |

`poly-ring` is a ring library, not a codec, matrix library, or transform
buffer. Structured transforms belong to
[`butterfly-fft`](https://github.com/nanithefkuc/butterfly-fft); field
presentations and maps to [`fgf`](https://github.com/nanithefkuc/fgf);
matrices and GF(2) elimination to
[`gfm`](https://github.com/nanithefkuc/gfm). Ideals and Gröbner bases belong
to `order-domain`; 𝔽[x]-modules to `polymat`; decoding pipelines to engines.
Linearized solving stays here because it reads an ordinary polynomial; the
composition ring of linearized polynomials is out of scope.

## Installation

The minimum supported Rust version is 1.93, edition 2024.

```toml
[dependencies]
poly-ring = "2.1"
fgf = "=4.3.0"
```

The exact `fgf` pin keeps one field-type copy across the graph; it tracks
the release in `Cargo.toml`.

For the portable `no_std` core ring without the transform feature:

```toml
[dependencies]
poly-ring = { version = "2.1", default-features = false }
fgf = { version = "=4.3.0", default-features = false }
```

## Quick start

Polynomials store `fgf` elements packed little-endian, low degree first,
always normalized; the zero polynomial is the empty buffer:

```rust
use fgf::binary::Rijndael16;
use fgf::extension::Extension;
use fgf::{Elem, FiniteField};
use poly_ring::poly::{Polynomial, truncated_eea};

type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

let a = Polynomial::<Gf16>::from_coefficients(&[
    Elem::<Gf16>::from_raw(1),
    Elem::<Gf16>::from_raw(2),
])
.unwrap();
let b = Polynomial::<Gf16>::from_coefficients(&[Elem::<Gf16>::from_raw(5)]).unwrap();

let product = a.multiply(&b).unwrap();
let (quotient, remainder) = product.div_rem(&b).unwrap();
assert_eq!(quotient, a);
assert!(remainder.is_zero());

// Bézout cofactors: s·a + t·b == g.
let relation = a.extended_gcd(&b).unwrap();
assert_eq!(
    relation.a_cofactor.multiply(&a).unwrap()
        .add(&relation.b_cofactor.multiply(&b).unwrap()).unwrap(),
    relation.gcd
);

// The key-equation primitive: stop the Euclidean algorithm the moment
// the remainder degree drops below the bound.
let step = truncated_eea(&a.shifted(8).unwrap(), &b, 4).unwrap();
assert!(step.remainder.degree().is_none_or(|d| d < 4));
```

## Supported fields

Ring operations admit every `fgf` field type implementing `FieldBuffer`:
arithmetic, division, gcd, factorization, evaluation, interpolation, and the
sealed prepared product engine. The table lists the measured transform fast
paths by their public presentation; every other presentation uses schoolbook
and Karatsuba. GF(2) itself has no packed byte lane and is outside the
product engine.

| Field | Presentation | Prepared transform with `fft` |
| --- | --- | --- |
| GF(2^8), AES polynomial | `FiniteField<2, 8, Polynomial<{ AES }>>` | additive transform |
| GF(2^16) | `FiniteField<2, 16, Extension<Rijndael16, 2>>` | additive transform |
| GF(2^32) | `FiniteField<2, 32, Extension<Rijndael32, 2>>` | additive transform |
| GF(2^64) | `FiniteField<2, 64, Extension<Rijndael64, 2>>` | additive transform |
| Fan–Paar GF(2^N), `N` in {8, 16, 32, 64} | `FiniteField<2, N, Extension<FanPaarN, 2>>` | additive transform |
| GF(2^64 − 2^32 + 1) | `FiniteField<0xFFFF_FFFF_0000_0001, 1, prime::GoldilocksFold>` | number-theoretic transform |
| GF((2^31 − 1)²) | `FiniteField<0x7FFF_FFFF, 2, Extension<extension::ComplexMersenne31, 2>>` | number-theoretic transform |
| GF(2^31 − 1) | `FiniteField<0x7FFF_FFFF, 1, prime::MersenneFold>` | embedded into the QM31 transform |
| GF(2^8), polynomial `0x11D` | `FiniteField<2, 8, Polynomial<{ RS }>>` | schoolbook/Karatsuba only |

Every other `FieldBuffer` presentation — flat binary fields of every admitted
degree, `Normal` and `Cantor` bases, generic prime residues, and `Components`
extensions — is a `PolynomialField` with schoolbook and Karatsuba products
and no transform route.

Availability does not imply automatic selection. Goldilocks and
QuadMersenne31 automatic products use the NTT once the shorter operand
reaches the measured crossover, and Mersenne31 products use the embedded
route past its own crossover; the one-shot `Polynomial::multiply` takes
the same routes past its own per-field crossovers. Without `fft`,
prepared products use schoolbook and Karatsuba.

## The ring's surface

| Surface | Contract |
| --- | --- |
| Ring arithmetic | `Polynomial::multiply` selects an algorithm from input geometry; `multiply_rows_into` handles packed batched products with reusable `ConvolutionScratch`. |
| Division and gcd | `div_rem`, extended gcd with Bézout cofactors, and `truncated_eea`, the decoding key-equation primitive. |
| Factorization | Square-free separation, distinct-degree factors, and complete irreducible factorization. |
| Hasse derivatives and jets | `DerivativePlan` prepares one fixed derivative order; `JetPlan` computes the truncated Taylor translation `f(a + T) mod T^s`. |
| Evaluation | Horner, lane-parallel Horner over the packed field kernels, and subproduct-tree multipoint evaluation selected by request geometry; `RemainderTree` reduction modulo arbitrary polynomials, Newton and Lagrange interpolation, and `EvaluationDomain` selection. |
| Roots | Binary Chien search, factorization-backed base-field roots, linearized solving, and power-series lifting over binary extension fields; affine root families and Alekhnovich lifting require `fft`. |
| Prepared quotient rings | `ModulusPlan` prepares reduction, arithmetic, and composition modulo an arbitrary modulus; `ModulusScratch` holds execution workspace. |
| Power series | Truncated inversion and series division. |

## Features

| Feature | Effect |
| --- | --- |
| default (`std`, `simd`, `fft`) | full ring, transforms, Hasse plans, roots |
| `std` | `fgf`, `gfm`, and `butterfly-fft` runtime support |
| `simd` | `fgf`, `gfm`, and `butterfly-fft` architecture kernels; implies `std` |
| `fft` | structured evaluation, additive and multiplicative product transforms, and transform-backed lifting; works without `std` |
| `internals` | this crate's own unstable benchmarking surface, never `fgf`'s; no compatibility promise |

Without default features the crate builds the `no_std` plus `alloc` core
ring with `gfm`: gcd/EEA, division, Chien search, Horner evaluation, Hasse
plans, sparse multivariate arithmetic, and power series, with no
`butterfly-fft`. There is no separate `alloc` feature: polynomial storage
always allocates.

## Platforms and backends

`poly-ring` owns no SIMD kernels and adds no CPU detector. Packed
coefficient work runs on `fgf`'s selected field kernels; subspace and coset
transforms run on `butterfly-fft`'s additive butterflies; GF(2) elimination
runs on `gfm::bits`. `fgf::backend_for::<F>()` reports the upstream field
backend.

Route selection is internal: measured crossovers, backend classes, and the
pure selectors are not stable API. They are reachable only through the
feature-gated `internals` facade for benchmarks and experiments.

[`simdispatch`](https://github.com/nanithefkuc/simdispatch) owns detection
and the downgrade-only `SIMD_BACKEND` override. It may request a weaker
backend at process startup; unsupported upgrades are ignored.

## Layout and safety

`Polynomial<F>` stores `fgf`'s packed little-endian element encodings, low
degree first, always normalized, with the zero polynomial as the empty
buffer. `BivariatePolynomial<F>` keeps canonical rows and drops trailing
all-zero `Y` rows. `SparsePolynomial<F, N>` stores exactly its nonzero
terms, sorted and merged. Conversions between the dense and sparse forms
are explicit and lossless.

The crate forbids unsafe Rust; the architecture-specific kernels are
supplied by its dependencies. Invalid geometry, buffer lengths, scratch
capacities, caller-knowable capacity limits, and representable-size overflows
panic with the operation name; data-dependent outcomes return typed errors at
the crate root. Safe memory access does not imply constant-time execution.

## Performance

[BENCHMARKS.md](https://github.com/nanithefkuc/poly-ring/blob/main/BENCHMARKS.md)
records public API measurements and competitor comparisons. `poly` and
`prepared` mix public paths with internal variants; the public record excludes
the internal timings. `hasse` measures weighted evaluation and construction,
and `competitors` runs the dev-only comparison panel:

```sh
FEC_GOLDEN_CORE=8 just bench-save poly
FEC_GOLDEN_CORE=8 just bench poly
```

## Building

From the repository, `just` provides the build and verification commands:

```sh
just build       # release build with all features
just features    # no-default, default, and all-feature tests
just test
just test-tiers  # one run per backend tier; dispatch resolves one backend per process
just doc
just validate    # complete CI gate, including coverage
```

## License

MIT — see [LICENSE](https://github.com/nanithefkuc/poly-ring/blob/main/LICENSE).
