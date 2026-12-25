//! Backend-explicit cost keys and pure strategy selectors.
//!
//! Every automatic strategy decision in this crate resolves through this
//! module. A selector is a *pure* function of a small cost key: it performs
//! no CPU detection and reads no environment variable, so it is
//! deterministic and directly testable across hypothetical backends.
//! Detection happens exactly once at a stage boundary via
//! [`BackendClass::detect`]; the resulting class is then threaded into the
//! key.
//!
//! The crossover constants these selectors compare against, and the exact
//! measurement commands and hardware that set them, are recorded in
//! `BENCHMARKS.md`; source carries only a one-line pointer.

use fgf::{Backend, FieldBuffer, backend_for};

/// Backend capability class consumed by cost keys.
///
/// Derived once from the upstream `fgf`/`simdispatch` selected backend. It
/// does not perform detection itself; [`BackendClass::detect`] is the single
/// seam that queries the host, and the selectors below take a
/// [`BackendClass`] by value.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendClass {
    lane_bytes: usize,
    scalar: bool,
}

impl BackendClass {
    /// Build a class from an explicit lane width and scalar flag.
    ///
    /// Prefer [`BackendClass::detect`] on a real decode path; this
    /// constructor exists so selectors can be exercised for held-out
    /// backends in tests.
    #[allow(dead_code)]
    #[must_use]
    pub const fn new(lane_bytes: usize, scalar: bool) -> Self {
        Self { lane_bytes, scalar }
    }

    /// Classify the backend `fgf` selected for field `F`.
    ///
    /// This is the only cost-model function that observes the host.
    #[allow(dead_code)]
    #[must_use]
    pub fn detect<F: FieldBuffer>() -> Self {
        let backend = backend_for::<F>();
        Self {
            lane_bytes: backend.lane_bytes(),
            scalar: backend == Backend::Scalar,
        }
    }

    /// SIMD lane width in bytes reported by the selected backend.
    #[allow(dead_code)]
    #[must_use]
    pub const fn lane_bytes(self) -> usize {
        self.lane_bytes
    }

    /// Whether the selected backend has no wide SIMD kernels.
    #[allow(dead_code)]
    #[must_use]
    pub const fn is_scalar(self) -> bool {
        self.scalar
    }
}

/// Polynomial-product backend choice for one batch.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProductBackend {
    /// Truncated schoolbook multiplication.
    Schoolbook,
    /// Packed additive-FFT multiplication.
    Afft,
}

/// Cost key for choosing a polynomial-product backend.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProductCostKey {
    /// Left operand coefficient count of the widest pair.
    pub left_coefficients: usize,
    /// Right operand coefficient count of the widest pair.
    pub right_coefficients: usize,
    /// Full (untruncated) product coefficient count of the widest pair.
    pub output_coefficients: usize,
    /// Number of pairs in the batch.
    pub batch: usize,
    /// Element width in bytes.
    pub elem_bytes: usize,
    /// Number of elements in the field.
    pub field_order: u128,
    /// Selected backend class.
    pub backend: BackendClass,
}

/// Root-extraction backend choice for one interpolation polynomial.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootLiftingBackend {
    /// Coefficient-prefix Roth–Ruckenstein lifting.
    RothRuckenstein,
    /// Divide-and-conquer Alekhnovich lifting.
    Alekhnovich,
}

/// Base-field root-finding backend choice for one univariate polynomial.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseRootBackend {
    /// Classical Chien domain scan, `O(|F| * deg)`.
    Chien,
    /// `gcd(p, X^|F| + X)` plus trace splitting.
    EqualDegree,
}

/// Cost key for choosing a root-extraction backend.
///
/// `roth_ruckenstein_crossover`/`backend_adaptive` carry the caller's root
/// policy so the selector stays pure while honoring explicit overrides.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootLiftingCostKey {
    /// Weighted input size (precision times `Y` rows).
    pub weighted_coefficients: usize,
    /// `Y`-coefficient row count.
    pub y_degree: usize,
    /// Target root precision (maximum root degree plus one).
    pub target_precision: usize,
    /// Selected backend class.
    pub backend: BackendClass,
    /// Crossover at or below which Roth–Ruckenstein runs.
    pub roth_ruckenstein_crossover: usize,
    /// Whether the selector forces Roth–Ruckenstein on scalar backends.
    pub backend_adaptive: bool,
}

/// Cost key for choosing a base-field root backend.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseRootCostKey {
    /// Polynomial degree.
    pub degree: usize,
    /// Number of elements in the field.
    pub field_order: u128,
}

/// Degree at or below which the Chien scan wins over equal-degree
/// factorization for base-field roots, on GF(2^8). Scales with the field
/// order because Chien's cost is `O(|F| * deg)` while the equal-degree route
/// is `O(deg^2)`-dominated. Measured; see `BENCHMARKS.md`.
///
/// `None` when the threshold exceeds the address range: the field is so
/// wide that a full-field Chien scan is out of the question, and the
/// caller must take the equal-degree route.
#[allow(dead_code)]
#[must_use]
pub fn chien_equal_degree_crossover(field_order: u128) -> Option<usize> {
    // The scan visits every field element; the split route performs
    // O(m) modular Frobenius chains of length log2(|F|) per split level.
    // Chien wins while the polynomial is small relative to the field.
    let bits = u128::from(field_order.checked_ilog2().map_or(0, u32::from));
    // An unrepresentable threshold means the crossover itself exceeds every
    // polynomial degree a `usize` can name, so the equal-degree route wins
    // outright; mapping it to `usize::MAX` would instead route every
    // degree to the full-field Chien scan.
    usize::try_from(field_order / (bits * bits))
        .ok()
        .map(|crossover| crossover.max(8))
}

/// AFFT product crossover in full-product coefficients for a batch bucket
/// and element width in bytes.
#[must_use]
#[cfg(feature = "fft")]
pub fn product_crossover(scalar: bool, elem_bytes: usize, batch: usize) -> usize {
    use crate::poly::afft::{
        AFFT_BATCH4_CROSSOVER, AFFT_BATCH8_CROSSOVER, AFFT_BATCH16_CROSSOVER,
        AFFT_BATCH16_WIDE_CROSSOVER, AFFT_PRODUCT_CROSSOVER, SCALAR_AFFT_BATCH4_CROSSOVER,
        SCALAR_AFFT_BATCH8_CROSSOVER, SCALAR_AFFT_BATCH16_CROSSOVER, SCALAR_AFFT_PRODUCT_CROSSOVER,
    };
    match (scalar, batch) {
        (true, 0..=3) => SCALAR_AFFT_PRODUCT_CROSSOVER,
        (true, 4..=7) => SCALAR_AFFT_BATCH4_CROSSOVER,
        (true, 8..=15) => SCALAR_AFFT_BATCH8_CROSSOVER,
        (true, _) => SCALAR_AFFT_BATCH16_CROSSOVER,
        (false, 0..=3) => AFFT_PRODUCT_CROSSOVER,
        (false, 4..=7) => AFFT_BATCH4_CROSSOVER,
        (false, 8..=15) => AFFT_BATCH8_CROSSOVER,
        (false, _) if elem_bytes <= 2 => AFFT_BATCH16_CROSSOVER,
        (false, _) => AFFT_BATCH16_WIDE_CROSSOVER,
    }
}

/// Choose the polynomial-product backend. Pure. See `BENCHMARKS.md`.
///
/// Without the `fft` feature the AFFT tier does not exist and the selector
/// degrades cleanly to schoolbook.
#[allow(dead_code)]
#[must_use]
pub fn select_product(key: ProductCostKey) -> ProductBackend {
    select_product_backend(key)
}

#[cfg(not(feature = "fft"))]
#[allow(dead_code)]
fn select_product_backend(_key: ProductCostKey) -> ProductBackend {
    ProductBackend::Schoolbook
}

#[cfg(feature = "fft")]
fn select_product_backend(key: ProductCostKey) -> ProductBackend {
    if key.field_order <= 256 {
        return ProductBackend::Schoolbook;
    }
    if key.output_coefficients
        >= product_crossover(key.backend.is_scalar(), key.elem_bytes, key.batch)
    {
        ProductBackend::Afft
    } else {
        ProductBackend::Schoolbook
    }
}

/// Polynomial-product backend choice over a field with a multiplicative NTT.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NttProductBackend {
    /// Packed Karatsuba, lane by lane.
    Karatsuba,
    /// The multiplicative NTT over the field itself.
    Ntt,
}

/// Shorter-operand coefficient crossover for prepared Goldilocks and
/// `QuadMersenne31` products at small batch widths. See `BENCHMARKS.md`.
#[allow(dead_code)]
pub const NTT_PREPARED_PRODUCT_CROSSOVER: usize = 256;

/// Shorter-operand coefficient crossover for prepared Goldilocks and
/// `QuadMersenne31` products at medium batch widths. See `BENCHMARKS.md`.
#[allow(dead_code)]
pub const NTT_PREPARED_BATCH4_CROSSOVER: usize = 128;

/// Shorter-operand coefficient crossover for prepared Goldilocks and
/// `QuadMersenne31` products at wide batch widths. See `BENCHMARKS.md`.
#[allow(dead_code)]
pub const NTT_PREPARED_BATCH16_CROSSOVER: usize = 64;

/// Shorter-operand coefficient crossover for prepared Mersenne31 products
/// (embedded in `QuadMersenne31`) at small batch widths. See `BENCHMARKS.md`.
#[allow(dead_code)]
pub const NTT_PREPARED_EMBEDDED_CROSSOVER: usize = 1024;

/// Shorter-operand coefficient crossover for prepared Mersenne31 products
/// (embedded in `QuadMersenne31`) at medium batch widths. See `BENCHMARKS.md`.
#[allow(dead_code)]
pub const NTT_PREPARED_EMBEDDED_BATCH4_CROSSOVER: usize = 1024;

/// Shorter-operand coefficient crossover for prepared Mersenne31 products
/// (embedded in `QuadMersenne31`) at wide batch widths. See `BENCHMARKS.md`.
#[allow(dead_code)]
pub const NTT_PREPARED_EMBEDDED_BATCH16_CROSSOVER: usize = 512;

/// Shorter-operand coefficient crossover for one-shot Goldilocks products.
/// See `BENCHMARKS.md`.
#[allow(dead_code)]
pub const NTT_ONESHOT_PRODUCT_CROSSOVER: usize = 384;

/// Shorter-operand coefficient crossover for one-shot `QuadMersenne31`
/// products. See `BENCHMARKS.md`.
#[allow(dead_code)]
pub const NTT_ONESHOT_QM31_CROSSOVER: usize = 1024;

/// Shorter-operand coefficient crossover for one-shot Mersenne31 products
/// (embedded in `QuadMersenne31`). See `BENCHMARKS.md`.
#[allow(dead_code)]
pub const NTT_ONESHOT_EMBEDDED_CROSSOVER: usize = 4096;

/// Return the measured prepared Goldilocks and `QuadMersenne31` crossover for
/// a batch width.
#[allow(dead_code)]
#[must_use]
pub const fn ntt_prepared_product_crossover(batch: usize) -> usize {
    match batch {
        0..=3 => NTT_PREPARED_PRODUCT_CROSSOVER,
        4..=15 => NTT_PREPARED_BATCH4_CROSSOVER,
        _ => NTT_PREPARED_BATCH16_CROSSOVER,
    }
}

/// Return the measured prepared Mersenne31 crossover for a batch width.
#[allow(dead_code)]
#[must_use]
pub const fn ntt_prepared_product_crossover_embedded(batch: usize) -> usize {
    match batch {
        0..=3 => NTT_PREPARED_EMBEDDED_CROSSOVER,
        4..=15 => NTT_PREPARED_EMBEDDED_BATCH4_CROSSOVER,
        _ => NTT_PREPARED_EMBEDDED_BATCH16_CROSSOVER,
    }
}

/// Choose the NTT-field product backend against an explicit shorter-operand
/// crossover. Pure. See `BENCHMARKS.md`.
#[allow(dead_code)]
#[must_use]
pub fn select_ntt_product(
    left_coefficients: usize,
    right_coefficients: usize,
    crossover: usize,
) -> NttProductBackend {
    if left_coefficients.min(right_coefficients) >= crossover {
        NttProductBackend::Ntt
    } else {
        NttProductBackend::Karatsuba
    }
}

/// Choose the root-extraction backend. Pure. See `BENCHMARKS.md`.
///
/// Without the `fft` feature the Alekhnovich tier does not exist and the
/// selector degrades cleanly to Roth–Ruckenstein.
#[allow(dead_code)]
#[must_use]
pub fn select_root_lifting(key: RootLiftingCostKey) -> RootLiftingBackend {
    select_root_lifting_backend(key)
}

#[cfg(not(feature = "fft"))]
#[allow(dead_code)]
fn select_root_lifting_backend(_key: RootLiftingCostKey) -> RootLiftingBackend {
    RootLiftingBackend::RothRuckenstein
}

#[cfg(feature = "fft")]
fn select_root_lifting_backend(key: RootLiftingCostKey) -> RootLiftingBackend {
    let crossover = if key.backend_adaptive && key.backend.is_scalar() {
        usize::MAX
    } else {
        key.roth_ruckenstein_crossover
    };
    if key.weighted_coefficients <= crossover {
        RootLiftingBackend::RothRuckenstein
    } else {
        RootLiftingBackend::Alekhnovich
    }
}

/// Choose the base-field root backend. Pure. See `BENCHMARKS.md`.
///
/// An unrepresentable Chien crossover routes to the equal-degree backend:
/// the threshold only grows past `usize` for fields so wide that a
/// full-field scan is never the right answer.
#[allow(dead_code)]
#[must_use]
pub fn select_base_roots(key: BaseRootCostKey) -> BaseRootBackend {
    match chien_equal_degree_crossover(key.field_order) {
        Some(crossover) if key.degree < crossover => BaseRootBackend::Chien,
        Some(_) | None => BaseRootBackend::EqualDegree,
    }
}

/// Field-width, characteristic, and backend-width aware Karatsuba crossover
/// in coefficients of the shorter operand.
#[must_use]
pub(crate) const fn karatsuba_crossover_for(
    characteristic: u64,
    elem_bytes: usize,
    backend: BackendClass,
) -> usize {
    if characteristic == 2 {
        match elem_bytes {
            1 | 2 => crate::poly::karatsuba::KARATSUBA_CROSSOVER,
            _ => 512,
        }
    } else if elem_bytes <= 4 {
        if backend.lane_bytes() >= 64 {
            1024
        } else {
            128
        }
    } else {
        64
    }
}

/// Field-width, characteristic, and backend-width aware Karatsuba recursion
/// base in coefficients of the shorter operand.
#[must_use]
pub(crate) const fn karatsuba_base_for(
    characteristic: u64,
    elem_bytes: usize,
    backend: BackendClass,
) -> usize {
    if characteristic == 2 && !backend.is_scalar() && backend.lane_bytes() >= 16 {
        if elem_bytes <= 2 { 1024 } else { 256 }
    } else if backend.lane_bytes() >= 64 {
        64
    } else {
        crate::poly::karatsuba::KARATSUBA_BASE
    }
}

/// Field-width, characteristic, and backend-width aware truncated short-product
/// crossover in output coefficients (`n` for `n x n mod X^n`).
#[must_use]
pub(crate) const fn short_product_crossover_for(
    characteristic: u64,
    elem_bytes: usize,
    backend: BackendClass,
) -> usize {
    if backend.is_scalar() {
        return 96;
    }
    if characteristic == 2 {
        match elem_bytes {
            1 | 2 => 3072,
            _ => 768,
        }
    } else if elem_bytes <= 4 {
        1024
    } else {
        128
    }
}

/// Field-width, characteristic, and backend-width aware Mulders short-product
/// recursion base in output coefficients.
#[must_use]
pub(crate) const fn short_product_base_for(
    characteristic: u64,
    elem_bytes: usize,
    backend: BackendClass,
) -> usize {
    short_product_crossover_for(characteristic, elem_bytes, backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_covers_transform_free_small_fields() {
        // GF(2^8) always stays schoolbook: the transform cannot cover the
        // full product length for degree >= 255 without hitting the field
        // size, so the selector short-circuits.
        let key = ProductCostKey {
            left_coefficients: 1000,
            right_coefficients: 1000,
            output_coefficients: 1999,
            batch: 8,
            elem_bytes: 1,
            field_order: 256,
            backend: BackendClass::new(32, false),
        };
        assert_eq!(select_product(key), ProductBackend::Schoolbook);
    }

    #[cfg(feature = "fft")]
    #[test]
    fn scalar_single_products_enter_afft_above_their_crossover() {
        let key = ProductCostKey {
            left_coefficients: 600,
            right_coefficients: 600,
            output_coefficients: 1199,
            batch: 1,
            elem_bytes: 2,
            field_order: 65_536,
            backend: BackendClass::new(1, true),
        };
        assert_eq!(select_product(key), ProductBackend::Afft);
        let small = ProductCostKey {
            output_coefficients: 510,
            ..key
        };
        assert_eq!(select_product(small), ProductBackend::Schoolbook);
    }

    #[cfg(feature = "fft")]
    #[test]
    fn batch16_afft_crossover_distinguishes_element_width() {
        use crate::poly::afft::{AFFT_BATCH16_CROSSOVER, AFFT_BATCH16_WIDE_CROSSOVER};

        assert_eq!(product_crossover(false, 2, 16), AFFT_BATCH16_CROSSOVER);
        assert_eq!(product_crossover(false, 4, 16), AFFT_BATCH16_WIDE_CROSSOVER);
        assert_eq!(product_crossover(false, 8, 16), AFFT_BATCH16_WIDE_CROSSOVER);
        let wide_key = ProductCostKey {
            left_coefficients: 4_096,
            right_coefficients: 4_096,
            output_coefficients: 8_191,
            batch: 16,
            elem_bytes: 4,
            field_order: 1_u128 << 32,
            backend: BackendClass::new(32, false),
        };
        assert_eq!(select_product(wide_key), ProductBackend::Schoolbook);
        let narrow_key = ProductCostKey {
            elem_bytes: 2,
            field_order: 65_536,
            ..wide_key
        };
        assert_eq!(select_product(narrow_key), ProductBackend::Afft);
    }

    #[test]
    fn unrepresentable_chien_crossover_routes_to_equal_degree() {
        // A field order wide enough that the Chien crossover itself
        // exceeds `usize`: the selector must take the equal-degree route,
        // never a full-field scan. The selectors are pure functions of the
        // cost keys, so no narrow host is needed to exercise the branch.
        let wide_order = 0xFFFF_FFFF_0000_0001_u128.pow(2);
        assert_eq!(chien_equal_degree_crossover(wide_order), None);
        assert_eq!(
            select_base_roots(BaseRootCostKey {
                degree: 1,
                field_order: wide_order,
            }),
            BaseRootBackend::EqualDegree
        );
        // Representable thresholds keep their routing: bits = 8 for GF(2^8),
        // 256 / 64 = 4, floored at 8.
        assert_eq!(chien_equal_degree_crossover(256), Some(8));
        assert_eq!(
            select_base_roots(BaseRootCostKey {
                degree: 1,
                field_order: 256,
            }),
            BaseRootBackend::Chien
        );
    }

    #[cfg(feature = "fft")]
    #[test]
    fn root_selection_honors_the_adaptive_scalar_guard() {
        let key = RootLiftingCostKey {
            weighted_coefficients: 100_000,
            y_degree: 4,
            target_precision: 128,
            backend: BackendClass::new(1, true),
            roth_ruckenstein_crossover: 20_000,
            backend_adaptive: true,
        };
        assert_eq!(
            select_root_lifting(key),
            RootLiftingBackend::RothRuckenstein
        );
        assert_eq!(
            select_root_lifting(RootLiftingCostKey {
                backend_adaptive: false,
                ..key
            }),
            RootLiftingBackend::Alekhnovich
        );
    }

    #[test]
    fn base_roots_pick_chien_for_small_locators() {
        assert_eq!(
            select_base_roots(BaseRootCostKey {
                degree: 3,
                field_order: 256
            }),
            BaseRootBackend::Chien
        );
        assert_eq!(
            select_base_roots(BaseRootCostKey {
                degree: 40,
                field_order: 256
            }),
            BaseRootBackend::EqualDegree
        );
    }

    #[test]
    fn short_product_thresholds_stay_separate_from_full_karatsuba() {
        let scalar = BackendClass::new(1, true);
        let avx2 = BackendClass::new(32, false);
        let avx512 = BackendClass::new(64, false);

        assert_eq!(short_product_crossover_for(2, 1, scalar), 96);
        assert_eq!(short_product_crossover_for(0x7FFF_FFFF, 4, scalar), 96);
        assert_eq!(short_product_crossover_for(2, 1, avx2), 3072);
        assert_eq!(short_product_crossover_for(2, 2, avx512), 3072);
        assert_eq!(short_product_crossover_for(2, 4, avx2), 768);
        assert_eq!(short_product_crossover_for(2, 8, avx512), 768);
        assert_eq!(short_product_crossover_for(0x7FFF_FFFF, 4, avx2), 1024);
        assert_eq!(short_product_crossover_for(0x7FFF_FFFF, 4, avx512), 1024);
        assert_eq!(short_product_crossover_for(0x7FFF_FFFF, 8, avx2), 128);
        assert_eq!(short_product_base_for(2, 1, avx2), 3072);
        assert_eq!(short_product_base_for(0x7FFF_FFFF, 4, avx2), 1024);
    }

    #[test]
    fn ntt_selection_uses_the_shorter_operand_and_batch_bucket() {
        assert_eq!(
            select_ntt_product(
                NTT_ONESHOT_PRODUCT_CROSSOVER - 1,
                NTT_ONESHOT_PRODUCT_CROSSOVER * 4,
                NTT_ONESHOT_PRODUCT_CROSSOVER,
            ),
            NttProductBackend::Karatsuba
        );
        assert_eq!(
            select_ntt_product(
                NTT_ONESHOT_PRODUCT_CROSSOVER,
                NTT_ONESHOT_PRODUCT_CROSSOVER,
                NTT_ONESHOT_PRODUCT_CROSSOVER,
            ),
            NttProductBackend::Ntt
        );
        assert_eq!(
            ntt_prepared_product_crossover(1),
            NTT_PREPARED_PRODUCT_CROSSOVER
        );
        assert_eq!(
            ntt_prepared_product_crossover(4),
            NTT_PREPARED_BATCH4_CROSSOVER
        );
        assert_eq!(
            ntt_prepared_product_crossover(16),
            NTT_PREPARED_BATCH16_CROSSOVER
        );
        assert_eq!(
            ntt_prepared_product_crossover_embedded(1),
            NTT_PREPARED_EMBEDDED_CROSSOVER
        );
        assert_eq!(
            ntt_prepared_product_crossover_embedded(4),
            NTT_PREPARED_EMBEDDED_BATCH4_CROSSOVER
        );
        assert_eq!(
            ntt_prepared_product_crossover_embedded(16),
            NTT_PREPARED_EMBEDDED_BATCH16_CROSSOVER
        );
        assert_eq!(
            select_ntt_product(
                NTT_ONESHOT_QM31_CROSSOVER - 1,
                NTT_ONESHOT_QM31_CROSSOVER * 4,
                NTT_ONESHOT_QM31_CROSSOVER,
            ),
            NttProductBackend::Karatsuba
        );
        assert_eq!(
            select_ntt_product(
                NTT_ONESHOT_EMBEDDED_CROSSOVER - 1,
                NTT_ONESHOT_EMBEDDED_CROSSOVER * 4,
                NTT_ONESHOT_EMBEDDED_CROSSOVER,
            ),
            NttProductBackend::Karatsuba
        );
    }
}
