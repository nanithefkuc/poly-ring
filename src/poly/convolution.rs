//! Prepared polynomial products over coefficient-major batched rows.
//!
//! One polynomial is batch size one; a batch of `B` independent polynomials is
//! held as `count` coefficient rows of `B` lanes each, lane `l`'s coefficient
//! `d` at `(d * B + l) * F::BYTES`. This layout is an arithmetic contract
//! shared with the remainder tree and the `hasse` crate above, not a wire
//! format.
//!
//! The engine has one stable entry point, [`multiply_rows_into`], and one
//! reusable workspace, [`ConvolutionScratch`]. Routes:
//!
//! - **Schoolbook / Karatsuba** — the corrected packed kernels from
//!   Karatsuba kernels from the poly module, run lane by lane. Always
//!   available, so
//!   `--no-default-features` and transform-disabled fields keep exact
//!   products at `O(n²)` / `O(n^{1.585})` cost.
//! - **Additive transform** (binary fields, `fft`) — the shared AFFT row
//!   pipeline shared with the AFFT batch product.
//! - **Multiplicative transform** (`fft`) — `butterfly-fft`'s NTT over
//!   `Goldilocks` and `QuadMersenne31`, padded to the **full** product size.
//! - **Embedded** (`fft`) — Mersenne31 convolves inside
//!   `QuadMersenne31` through the prime-subfield embedding because its own
//!   multiplicative group admits no useful radix-two transform.
//!
//! `Auto` keeps the measured binary-field AFFT crossovers
//! ([`crate::cost::select_product`]). Prepared Goldilocks and
//! `QuadMersenne31` products select the NTT by shorter operand and batch
//! width, and prepared Mersenne31 products select the embedded route by its
//! own crossovers. The one-shot [`Polynomial::multiply`](super::Polynomial::multiply)
//! path takes the same routes past its own crossovers.

use alloc::vec::Vec;
use core::marker::PhantomData;

use fgf::FieldBuffer;
use fgf::ops;

use crate::error::{AllocationError, ProductError};
#[cfg(feature = "fft")]
use crate::fields::{
    FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf8B, Gf16, Gf32, Gf64, Goldilocks, Mersenne31,
    QuadMersenne31,
};
#[cfg(feature = "fft")]
use crate::geometry::MAX_VEC_BYTES;
use crate::geometry::{checked_buffer_len, checked_product, require_bytes};

use super::karatsuba::{
    KaratsubaScratch, karatsuba_base, karatsuba_broadcast_into, karatsuba_broadcast_low_into,
    karatsuba_crossover, karatsuba_into, karatsuba_low_into, schoolbook_broadcast_low_into,
    schoolbook_into, schoolbook_low_into, short_product_crossover,
};

#[cfg(feature = "fft")]
use {
    super::afft::afft_rows_convolve,
    butterfly_fft::basis::{
        conversion_scratch_elements, monomial_to_novel_bytes_scratch,
        novel_to_monomial_bytes_scratch,
    },
    butterfly_fft::ntt::{NttPlan, NttScratch},
    butterfly_fft::transform::TransformPlan,
    core::any::TypeId,
    fgf::{Elem, FieldElem, maps::Embedding},
};

/// A field whose polynomials the prepared product engine serves.
///
/// Every [`fgf::FieldBuffer`] presentation implements this trait: packed
/// byte-lane rows are the engine's only input, and the schoolbook and
/// Karatsuba products are exact for all of them.
///
/// Sealed, so downstream crates cannot add a route. With `fft`, transform
/// routes are measured fast paths for exactly these presentations:
/// `FiniteField<2, 8, Polynomial<{ binary::AES }>>`,
/// `FiniteField<2, N, Extension<binary::RijndaelN, 2>>` for `N` in 16, 32,
/// and 64, and `FiniteField<2, N, Extension<binary::FanPaarN, 2>>` for `N`
/// in 8, 16, 32, and 64, through the additive transform;
/// `fgf::prime::Goldilocks` and `fgf::extension::QuadMersenne31` through the
/// number-theoretic transform; and `fgf::prime::Mersenne31` embedded into
/// `QuadMersenne31`. The README's supported-fields table lists each route.
/// Every other presentation — flat binary fields of any degree, `Normal`
/// and `Cantor` bases, generic prime residues, and `Components` extensions
/// — takes the schoolbook/Karatsuba route and reports no transform.
pub trait PolynomialField: FieldBuffer + private::Sealed {}
impl<F: FieldBuffer> PolynomialField for F {}

mod private {
    pub trait Sealed {}
    impl<F: fgf::FieldBuffer> Sealed for F {}
}

/// Which transform family serves a field's prepared products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "fft"), allow(dead_code))]
pub(crate) enum Route {
    /// The additive FFT over a binary field.
    Afft,
    /// A multiplicative NTT over the field itself.
    Ntt,
    /// Convolution inside an exact field extension.
    Embedded,
    /// No transform route; schoolbook and Karatsuba only.
    None,
}

/// Inputs and reusable buffers for one transform-domain convolution.
#[cfg_attr(not(feature = "fft"), allow(dead_code))]
pub(crate) struct TransformRows<'a, P> {
    left: &'a [u8],
    left_count: usize,
    right: &'a [u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    plan: &'a mut P,
    operands: &'a mut [u8],
    products: &'a mut [u8],
    conversion: &'a mut [u8],
    output: &'a mut [u8],
}
/// A cached transform plan for one measured presentation.
///
/// The variants name the exact measured types. A plan is only ever built for
/// a field whose `TypeId` matches its variant, so the byte rows it operates
/// on have the variant's element width, component layout, and coefficient
/// kernels. Other presentations never cache a plan.
#[cfg(feature = "fft")]
#[derive(Clone, Debug)]
pub(crate) enum RoutePlan {
    AfftGf8B(TransformPlan<Gf8B>),
    AfftGf16(TransformPlan<Gf16>),
    AfftGf32(TransformPlan<Gf32>),
    AfftGf64(TransformPlan<Gf64>),
    AfftFanPaar8(TransformPlan<FanPaar8>),
    AfftFanPaar16(TransformPlan<FanPaar16>),
    AfftFanPaar32(TransformPlan<FanPaar32>),
    AfftFanPaar64(TransformPlan<FanPaar64>),
    NttGoldilocks(NttRoute<Goldilocks>),
    NttQuadMersenne31(NttRoute<QuadMersenne31>),
    Embedded {
        ntt: NttRoute<QuadMersenne31>,
        map: Embedding<Mersenne31, QuadMersenne31>,
    },
}

/// Without `fft` no presentation has a transform route, so the plan type is
/// uninhabited and the execution path never builds one.
#[cfg(not(feature = "fft"))]
#[derive(Clone, Debug)]
pub(crate) enum RoutePlan {}

/// Route selection for the prepared product engine.
///
/// Unstable surface under the `internals` feature: the forced modes exist so
/// benchmark panels can compare routes reproducibly; `Auto` is the only
/// mode callers should rely on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "internals"), expect(dead_code))]
pub enum ProductRoute {
    /// The measured per-field default.
    Auto,
    /// Packed schoolbook convolution, lane by lane.
    Schoolbook,
    /// Karatsuba, lane by lane.
    Karatsuba,
    /// The field's transform route; an error if the size is unsupported.
    Transform,
}

/// An NTT plan bundled with its execution scratch.
///
/// [`NttScratch`] records only the element width and row length, so one
/// scratch built for the largest prepared row length serves every plan of
/// the same field.
#[cfg(feature = "fft")]
#[derive(Clone, Debug)]
pub(crate) struct NttRoute<F: FieldBuffer> {
    plan: NttPlan<F>,
    scratch: NttScratch,
}

/// Batched-schedule region size `NttScratch` caps its two region buffers at
/// (see `butterfly-fft` 2.0 `ntt/plan.rs`).
#[cfg(feature = "fft")]
const NTT_BATCH_BYTES: usize = 64 * 1024;

#[cfg(feature = "fft")]
impl<F: FieldBuffer + fgf::HasGenerator> NttRoute<F> {
    fn new(size: usize, batch: usize) -> Option<Self> {
        // `butterfly-fft` 2.0's `NttPlan::scratch` reserves fallibly and
        // panics when a reservation fails. Probe the same byte total before
        // calling it, so an allocation refusal is "no route": the caller
        // falls back, or errors under a forced route.
        let row_len = batch.checked_mul(F::BYTES)?;
        if size == 0
            || !size.is_power_of_two()
            || size > NttPlan::<F>::MAX_SIZE
            || row_len == 0
            || row_len > MAX_VEC_BYTES
        {
            return None;
        }
        // `NttScratch::new(row_len, size >> 1)` reserves one row of
        // `row_len` bytes and two region buffers of
        // `min((size >> 1) * row_len, max(NTT_BATCH_BYTES, row_len))`.
        let widest_half = (size >> 1).saturating_mul(row_len);
        let region = widest_half.min(NTT_BATCH_BYTES.max(row_len));
        let mut probe = Vec::<u8>::new();
        probe
            .try_reserve_exact(row_len.checked_add(region.checked_mul(2)?)?)
            .ok()?;
        drop(probe);
        let plan = NttPlan::new(size);
        let scratch = plan.scratch(row_len);
        Some(Self { plan, scratch })
    }
}

// ---------------------------------------------------------------------------
// Route dispatch over the measured presentations.
//
// Stable Rust has no specialization, so the blanket `PolynomialField` impl
// picks a route by exact field identity at run time (`TypeId`). The
// comparisons constant-fold for the measured types; every other
// `FieldBuffer` presentation reports `Route::None` and takes the packed
// schoolbook/Karatsuba path.

#[cfg(feature = "fft")]
fn route_of<F: FieldBuffer>() -> Route {
    let id = TypeId::of::<F>();
    if id == TypeId::of::<Gf8B>()
        || id == TypeId::of::<Gf16>()
        || id == TypeId::of::<Gf32>()
        || id == TypeId::of::<Gf64>()
        || id == TypeId::of::<FanPaar8>()
        || id == TypeId::of::<FanPaar16>()
        || id == TypeId::of::<FanPaar32>()
        || id == TypeId::of::<FanPaar64>()
    {
        Route::Afft
    } else if id == TypeId::of::<Goldilocks>() || id == TypeId::of::<QuadMersenne31>() {
        Route::Ntt
    } else if id == TypeId::of::<Mersenne31>() {
        Route::Embedded
    } else {
        Route::None
    }
}

#[cfg(not(feature = "fft"))]
#[allow(clippy::extra_unused_type_parameters)]
fn route_of<F: FieldBuffer>() -> Route {
    Route::None
}

/// The largest transform dimension a measured presentation admits.
#[cfg(feature = "fft")]
fn transform_plan_cap<F: FieldBuffer>() -> Option<usize> {
    let id = TypeId::of::<F>();
    if id == TypeId::of::<Gf8B>() {
        Some(TransformPlan::<Gf8B>::MAX_SIZE)
    } else if id == TypeId::of::<Gf16>() {
        Some(TransformPlan::<Gf16>::MAX_SIZE)
    } else if id == TypeId::of::<Gf32>() {
        Some(TransformPlan::<Gf32>::MAX_SIZE)
    } else if id == TypeId::of::<Gf64>() {
        Some(TransformPlan::<Gf64>::MAX_SIZE)
    } else if id == TypeId::of::<FanPaar8>() {
        Some(TransformPlan::<FanPaar8>::MAX_SIZE)
    } else if id == TypeId::of::<FanPaar16>() {
        Some(TransformPlan::<FanPaar16>::MAX_SIZE)
    } else if id == TypeId::of::<FanPaar32>() {
        Some(TransformPlan::<FanPaar32>::MAX_SIZE)
    } else if id == TypeId::of::<FanPaar64>() {
        Some(TransformPlan::<FanPaar64>::MAX_SIZE)
    } else if id == TypeId::of::<Goldilocks>() {
        Some(NttPlan::<Goldilocks>::MAX_SIZE)
    } else if id == TypeId::of::<QuadMersenne31>() || id == TypeId::of::<Mersenne31>() {
        Some(NttPlan::<QuadMersenne31>::MAX_SIZE)
    } else {
        None
    }
}

/// Whether `transform_size` is within the measured presentation's cap.
#[cfg(feature = "fft")]
fn admits_size<F: FieldBuffer>(transform_size: usize) -> bool {
    transform_plan_cap::<F>().is_some_and(|cap| transform_size <= cap)
}

#[cfg(not(feature = "fft"))]
#[allow(clippy::extra_unused_type_parameters)]
fn admits_size<F: FieldBuffer>(_transform_size: usize) -> bool {
    false
}

/// Build the exact measured type's AFFT plan for `full_size`.
#[cfg(feature = "fft")]
macro_rules! afft_plan {
    ($field:ty, $variant:ident, $full_size:expr) => {{
        // The AFFT row copies are byte-preserving, so they are sound only
        // when the storage width equals the field degree and no padding bits
        // can exist.
        const {
            assert!(<$field as FieldBuffer>::STORAGE_BITS == <$field as fgf::Field>::DEGREE);
        }
        let size = $full_size.checked_next_power_of_two()?;
        (size <= TransformPlan::<$field>::MAX_SIZE)
            .then(|| RoutePlan::$variant(TransformPlan::new(size)))
    }};
}

/// Build the exact measured type's NTT plan for `full_size`.
#[cfg(feature = "fft")]
macro_rules! ntt_plan {
    ($field:ty, $variant:ident, $full_size:expr, $batch:expr) => {{
        let size = $full_size.checked_next_power_of_two()?;
        NttRoute::<$field>::new(size, $batch).map(RoutePlan::$variant)
    }};
}

/// Build the route plan for one exact measured presentation.
///
/// Returns `None` for every other `FieldBuffer` presentation and for a size
/// beyond the measured route's cap.
#[cfg(feature = "fft")]
fn build_plan<F: FieldBuffer>(full_size: usize, batch: usize) -> Option<RoutePlan> {
    let id = TypeId::of::<F>();
    if id == TypeId::of::<Gf8B>() {
        return afft_plan!(Gf8B, AfftGf8B, full_size);
    }
    if id == TypeId::of::<Gf16>() {
        return afft_plan!(Gf16, AfftGf16, full_size);
    }
    if id == TypeId::of::<Gf32>() {
        return afft_plan!(Gf32, AfftGf32, full_size);
    }
    if id == TypeId::of::<Gf64>() {
        return afft_plan!(Gf64, AfftGf64, full_size);
    }
    if id == TypeId::of::<FanPaar8>() {
        return afft_plan!(FanPaar8, AfftFanPaar8, full_size);
    }
    if id == TypeId::of::<FanPaar16>() {
        return afft_plan!(FanPaar16, AfftFanPaar16, full_size);
    }
    if id == TypeId::of::<FanPaar32>() {
        return afft_plan!(FanPaar32, AfftFanPaar32, full_size);
    }
    if id == TypeId::of::<FanPaar64>() {
        return afft_plan!(FanPaar64, AfftFanPaar64, full_size);
    }
    if id == TypeId::of::<Goldilocks>() {
        return ntt_plan!(Goldilocks, NttGoldilocks, full_size, batch);
    }
    if id == TypeId::of::<QuadMersenne31>() {
        return ntt_plan!(QuadMersenne31, NttQuadMersenne31, full_size, batch);
    }
    if id == TypeId::of::<Mersenne31>() {
        let size = full_size.checked_next_power_of_two()?;
        return NttRoute::new(size, batch).map(|ntt| RoutePlan::Embedded {
            ntt,
            map: Embedding::new(),
        });
    }
    None
}

#[cfg(not(feature = "fft"))]
#[allow(clippy::extra_unused_type_parameters)]
fn build_plan<F: FieldBuffer>(_full_size: usize, _batch: usize) -> Option<RoutePlan> {
    None
}

/// Byte sizes of the shared work buffers for one transform size:
/// `(operands, products, conversion)`.
#[cfg(feature = "fft")]
fn work_bytes<F: FieldBuffer>(transform_size: usize, batch: usize) -> (usize, usize, usize) {
    match route_of::<F>() {
        Route::Afft => {
            let pair_bytes = checked_product("AFFT lane bytes", batch, F::BYTES);
            let operand_row_bytes = checked_product("AFFT operand row bytes", pair_bytes, 2);
            let operands = checked_product("AFFT operand bytes", transform_size, operand_row_bytes);
            let products = checked_product("AFFT product bytes", transform_size, pair_bytes);
            (operands, products, products)
        }
        Route::Ntt => {
            let lane_bytes = checked_product("NTT lane bytes", batch, F::BYTES);
            let block = checked_product("NTT block bytes", transform_size, lane_bytes);
            let operands = checked_product("NTT operand bytes", block, 2);
            (operands, block, 0)
        }
        Route::Embedded => {
            let lane_bytes = checked_product("embedded lane bytes", batch, QuadMersenne31::BYTES);
            let block = checked_product("embedded block bytes", transform_size, lane_bytes);
            let operands = checked_product("embedded operand bytes", block, 2);
            (operands, block, 0)
        }
        Route::None => (0, 0, 0),
    }
}

#[cfg(not(feature = "fft"))]
#[allow(clippy::extra_unused_type_parameters)]
fn work_bytes<F: FieldBuffer>(_transform_size: usize, _batch: usize) -> (usize, usize, usize) {
    (0, 0, 0)
}

/// [`work_bytes`] for the optional transform route: `None` when the
/// geometry is not representable, so the route stays uncached and execution
/// falls back.
#[cfg(feature = "fft")]
#[allow(clippy::extra_unused_type_parameters)]
fn optional_work_bytes<F: FieldBuffer>(
    transform_size: usize,
    batch: usize,
) -> Option<(usize, usize, usize)> {
    let sizes = match route_of::<F>() {
        Route::Afft => {
            let pair_bytes = batch.checked_mul(F::BYTES)?;
            let operand_row_bytes = pair_bytes.checked_mul(2)?;
            let operands = transform_size.checked_mul(operand_row_bytes)?;
            let products = transform_size.checked_mul(pair_bytes)?;
            (operands, products, products)
        }
        Route::Ntt => {
            let lane_bytes = batch.checked_mul(F::BYTES)?;
            let block = transform_size.checked_mul(lane_bytes)?;
            (block.checked_mul(2)?, block, 0)
        }
        Route::Embedded => {
            let lane_bytes = batch.checked_mul(QuadMersenne31::BYTES)?;
            let block = transform_size.checked_mul(lane_bytes)?;
            (block.checked_mul(2)?, block, 0)
        }
        Route::None => (0, 0, 0),
    };
    (sizes.0 <= MAX_VEC_BYTES && sizes.1 <= MAX_VEC_BYTES && sizes.2 <= MAX_VEC_BYTES)
        .then_some(sizes)
}

#[cfg(not(feature = "fft"))]
#[allow(clippy::extra_unused_type_parameters, clippy::unnecessary_wraps)]
fn optional_work_bytes<F: FieldBuffer>(
    _transform_size: usize,
    _batch: usize,
) -> Option<(usize, usize, usize)> {
    Some((0, 0, 0))
}

/// Pack coefficient-major lane rows into the AFFT operand block, run the
/// convolution, and copy the kept rows out.
#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
fn afft_transform_rows<T: fgf::binary::BinaryField + FieldBuffer>(
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    plan: &mut TransformPlan<T>,
    operands: &mut [u8],
    products: &mut [u8],
    conversion: &mut [u8],
    output: &mut [u8],
) {
    let pair_bytes = batch * T::BYTES;
    operands.fill(0);
    for (rows, count, lane_offset) in [(left, left_count, 0), (right, right_count, pair_bytes)] {
        for degree in 0..count {
            for lane in 0..batch {
                let source = (degree * batch + lane) * T::BYTES;
                let destination = degree * 2 * pair_bytes + lane_offset + lane * T::BYTES;
                operands[destination..destination + T::BYTES]
                    .copy_from_slice(&rows[source..source + T::BYTES]);
            }
        }
    }
    afft_rows_convolve::<T>(plan, operands, products, conversion, pair_bytes);
    let out_rows = (left_count + right_count - 1).min(precision);
    let kept = out_rows * pair_bytes;
    output[..kept].copy_from_slice(&products[..kept]);
}

// ---------------------------------------------------------------------------
// Prime fields: the multiplicative transform route.

/// Forward-transform both operand blocks, multiply pointwise, invert.
///
/// The lane rows are already coefficient-major — row `d` is `batch`
/// contiguous lanes — which is exactly the NTT block layout, so packing is
/// a copy of the live prefix into the zero-filled block. The NTT
/// canonicalizes every lane of the block before its first butterfly, so
/// alias and dirty raw encodings never reach the packed kernels and the
/// tails need no separate pass.
#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
fn ntt_rows_convolve<F: FieldBuffer>(
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    route: &mut NttRoute<F>,
    operands: &mut [u8],
    products: &mut [u8],
    output: &mut [u8],
) {
    let row_bytes = batch * F::BYTES;
    let block = route.plan.size() * row_bytes;
    let (left_block, right_block) = operands.split_at_mut(block);
    let left_bytes = left_count * row_bytes;
    let right_bytes = right_count * row_bytes;
    left_block.fill(0);
    right_block.fill(0);
    left_block[..left_bytes].copy_from_slice(&left[..left_bytes]);
    right_block[..right_bytes].copy_from_slice(&right[..right_bytes]);
    let scratch = &mut route.scratch;
    route
        .plan
        .forward_bytes_scratch(left_block, row_bytes, scratch);
    route
        .plan
        .forward_bytes_scratch(right_block, row_bytes, scratch);
    ops::mul_elementwise_into::<F>(&mut products[..block], left_block, right_block);
    route
        .plan
        .inverse_bytes_scratch(products, row_bytes, scratch);
    let out_rows = (left_count + right_count - 1).min(precision);
    let kept = out_rows * row_bytes;
    output[..kept].copy_from_slice(&products[..kept]);
}

// ---------------------------------------------------------------------------
// Mersenne31: exact restriction through QuadMersenne31.
//
// `p − 1 = 2 · (2^30 − 1)` admits no radix-two transform beyond size two, so
// Mersenne31 convolution maps coefficients into the quadratic extension,
// convolves there, and reads back the real component. Products stay in the
// prime-subfield image.

/// Run the embedded Mersenne31 convolution over `QuadMersenne31` lanes.
#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
fn embedded_transform_rows(
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    route: &mut NttRoute<QuadMersenne31>,
    map: &Embedding<Mersenne31, QuadMersenne31>,
    operands: &mut [u8],
    products: &mut [u8],
    output: &mut [u8],
) {
    let wide_row = batch * QuadMersenne31::BYTES;
    let block = route.plan.size() * wide_row;
    let (left_block, right_block) = operands.split_at_mut(block);
    left_block.fill(0);
    right_block.fill(0);
    embed_rows(left, left_count, batch, left_block, map);
    embed_rows(right, right_count, batch, right_block, map);

    let scratch = &mut route.scratch;
    route
        .plan
        .forward_bytes_scratch(left_block, wide_row, scratch);
    route
        .plan
        .forward_bytes_scratch(right_block, wide_row, scratch);
    ops::mul_elementwise_into::<QuadMersenne31>(&mut products[..block], left_block, right_block);
    route
        .plan
        .inverse_bytes_scratch(products, wide_row, scratch);

    let full = left_count + right_count - 1;
    let out_rows = full.min(precision);
    for degree in 0..out_rows {
        for lane in 0..batch {
            let source = degree * wide_row + lane * QuadMersenne31::BYTES;
            let wide = QuadMersenne31::decode(&products[source..source + QuadMersenne31::BYTES]);
            let [real, imaginary] = wide.to_components();
            debug_assert!(
                imaginary.is_zero(),
                "embedded product lies in the base field"
            );
            let destination =
                &mut output[(degree * batch + lane) * Mersenne31::BYTES..][..Mersenne31::BYTES];
            Mersenne31::encode(destination, real);
        }
    }
}

/// Map decoded base-field lanes into their prime-subfield image.
#[cfg(feature = "fft")]
fn embed_rows(
    rows: &[u8],
    count: usize,
    batch: usize,
    destination: &mut [u8],
    map: &Embedding<Mersenne31, QuadMersenne31>,
) {
    let wide_row = batch * QuadMersenne31::BYTES;
    for degree in 0..count {
        for lane in 0..batch {
            let source = (degree * batch + lane) * Mersenne31::BYTES;
            let wide = map.embed(Mersenne31::decode(
                &rows[source..source + Mersenne31::BYTES],
            ));
            let target = degree * wide_row + lane * QuadMersenne31::BYTES;
            QuadMersenne31::encode(
                &mut destination[target..target + QuadMersenne31::BYTES],
                wide,
            );
        }
    }
}

/// Execute one cached transform plan over coefficient-major lane rows.
///
/// All buffer lengths are pre-validated by the caller; `operands`,
/// `products`, and `conversion` are at least as large as [`work_bytes`]
/// reported for the plan's transform size. The plan is mutable because NTT
/// routes keep their execution scratch inside it; its geometry is immutable.
#[cfg(feature = "fft")]
fn transform_rows(rows: TransformRows<'_, RoutePlan>) {
    let TransformRows {
        left,
        left_count,
        right,
        right_count,
        batch,
        precision,
        plan,
        operands,
        products,
        conversion,
        output,
    } = rows;
    macro_rules! afft_call {
        ($field:ty, $plan:expr) => {
            afft_transform_rows::<$field>(
                left,
                left_count,
                right,
                right_count,
                batch,
                precision,
                $plan,
                operands,
                products,
                conversion,
                output,
            )
        };
    }
    macro_rules! ntt_call {
        ($field:ty, $plan:expr) => {
            ntt_rows_convolve::<$field>(
                left,
                left_count,
                right,
                right_count,
                batch,
                precision,
                $plan,
                operands,
                products,
                output,
            )
        };
    }
    match plan {
        RoutePlan::AfftGf8B(plan) => afft_call!(Gf8B, plan),
        RoutePlan::AfftGf16(plan) => afft_call!(Gf16, plan),
        RoutePlan::AfftGf32(plan) => afft_call!(Gf32, plan),
        RoutePlan::AfftGf64(plan) => afft_call!(Gf64, plan),
        RoutePlan::AfftFanPaar8(plan) => afft_call!(FanPaar8, plan),
        RoutePlan::AfftFanPaar16(plan) => afft_call!(FanPaar16, plan),
        RoutePlan::AfftFanPaar32(plan) => afft_call!(FanPaar32, plan),
        RoutePlan::AfftFanPaar64(plan) => afft_call!(FanPaar64, plan),
        RoutePlan::NttGoldilocks(plan) => ntt_call!(Goldilocks, plan),
        RoutePlan::NttQuadMersenne31(plan) => ntt_call!(QuadMersenne31, plan),
        RoutePlan::Embedded { ntt, map } => embedded_transform_rows(
            left,
            left_count,
            right,
            right_count,
            batch,
            precision,
            ntt,
            map,
            operands,
            products,
            output,
        ),
    }
}

#[cfg(not(feature = "fft"))]
#[allow(clippy::needless_pass_by_value)]
fn transform_rows(rows: TransformRows<'_, RoutePlan>) {
    match *rows.plan {}
}

// ---------------------------------------------------------------------------
// The prepared engine.

/// L1 working-set cap for direct coefficient-major broadcast Karatsuba /
/// Mulders recursion. Larger problems fall back to per-lane execution reading
/// the scalar operand directly.
const BROADCAST_KARATSUBA_L1_CAP: usize = 256 * 1024;

/// Whether `F` has a SIMD `ops::mul_elementwise_into` kernel on the active
/// backend (strictly polynomial-root `GF(2^8)`, `Rijndael16`, `Mersenne31`,
/// `Goldilocks`, and `QuadMersenne31`).
fn has_simd_mul_elementwise<F: FieldBuffer>() -> bool {
    type Rijndael16Field =
        fgf::FiniteField<2, 16, fgf::extension::Extension<fgf::binary::Rijndael16, 2>>;
    type FanPaar8Field =
        fgf::FiniteField<2, 8, fgf::extension::Extension<fgf::binary::FanPaar8, 2>>;
    if fgf::backend_for::<F>() == fgf::Backend::Scalar {
        return false;
    }
    let id = core::any::TypeId::of::<F>();
    (crate::fields::characteristic::<F>() == 2
        && F::BYTES == 1
        && id != core::any::TypeId::of::<FanPaar8Field>())
        || id == core::any::TypeId::of::<Rijndael16Field>()
        || id == core::any::TypeId::of::<fgf::prime::Mersenne31>()
        || id == core::any::TypeId::of::<fgf::prime::Goldilocks>()
        || id == core::any::TypeId::of::<fgf::extension::QuadMersenne31>()
}

/// Across-lane SIMD schoolbook convolution for small-degree, wide-batch
/// products on fields with SIMD `mul_elementwise_into`.
#[allow(clippy::too_many_arguments)]
fn schoolbook_batched_low_into<F: FieldBuffer>(
    output: &mut [u8],
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
    batch: usize,
    out_rows: usize,
    row_tmp: &mut [u8],
) {
    let row_bytes = batch * F::BYTES;
    output[..out_rows * row_bytes].fill(0);
    let tmp = &mut row_tmp[..row_bytes];
    for j in 0..right_count {
        let r_row = &right[j * row_bytes..(j + 1) * row_bytes];
        if ops::is_zero::<F>(r_row) {
            continue;
        }
        let i_limit = left_count.min(out_rows - j);
        for i in 0..i_limit {
            let l_row = &left[i * row_bytes..(i + 1) * row_bytes];
            if ops::is_zero::<F>(l_row) {
                continue;
            }
            ops::mul_elementwise_into::<F>(tmp, l_row, r_row);
            let dst = &mut output[(i + j) * row_bytes..(i + j + 1) * row_bytes];
            ops::add_assign::<F>(dst, tmp);
        }
    }
}

/// Pointwise multiply `size` rows of `left_block` (row width `batch * F::BYTES`)
/// against single-lane `right_scratch` (scalar values in `right_scratch[..size * F::BYTES]`),
/// fanning out backwards in place inside `right_scratch[..size * batch * F::BYTES]`
/// when rows are narrower than the packed multiply threshold.
#[cfg(feature = "fft")]
fn pointwise_broadcast_mul<F: FieldBuffer>(
    products: &mut [u8],
    left_block: &[u8],
    right_scratch: &mut [u8],
    batch: usize,
    size: usize,
) {
    let row_bytes = batch * F::BYTES;
    let block = size * row_bytes;
    if batch == 1 {
        ops::mul_elementwise_into::<F>(
            &mut products[..block],
            &left_block[..block],
            &right_scratch[..block],
        );
        return;
    }
    let packed_min = if crate::fields::characteristic::<F>() == 2 {
        16
    } else {
        32
    };
    if row_bytes >= fgf::backend_for::<F>().lane_bytes().min(packed_min) {
        for row in 0..size {
            let coeff = F::decode(&right_scratch[row * F::BYTES..(row + 1) * F::BYTES]);
            ops::mul_into::<F>(
                &mut products[row * row_bytes..(row + 1) * row_bytes],
                coeff,
                &left_block[row * row_bytes..(row + 1) * row_bytes],
            );
        }
    } else {
        for row in (0..size).rev() {
            let src_off = row * F::BYTES;
            let dst_off = row * row_bytes;
            for lane in (0..batch).rev() {
                let target = dst_off + lane * F::BYTES;
                if target != src_off {
                    right_scratch.copy_within(src_off..src_off + F::BYTES, target);
                }
            }
        }
        ops::mul_elementwise_into::<F>(
            &mut products[..block],
            &left_block[..block],
            &right_scratch[..block],
        );
    }
}

/// Broadcast AFFT convolution: transform `left` at `row_len = batch * T::BYTES`
/// and `scalar_right` once at `row_len = T::BYTES`, pointwise multiply, invert.
#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
fn afft_transform_rows_broadcast<T: fgf::binary::BinaryField + FieldBuffer>(
    left: &[u8],
    left_count: usize,
    scalar_right: &[u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    plan: &mut TransformPlan<T>,
    operands: &mut [u8],
    products: &mut [u8],
    conversion: &mut [u8],
    output: &mut [u8],
) {
    let size = plan.size();
    let pair_bytes = batch * T::BYTES;
    let block = size * pair_bytes;
    let (left_block, right_block) = operands.split_at_mut(block);
    let left_bytes = left_count * pair_bytes;
    left_block.fill(0);
    left_block[..left_bytes].copy_from_slice(&left[..left_bytes]);
    let right_bytes = right_count * T::BYTES;
    let right_scalar_bytes = size * T::BYTES;
    right_block[..right_scalar_bytes].fill(0);
    right_block[..right_bytes].copy_from_slice(&scalar_right[..right_bytes]);

    let conv_elems = conversion_scratch_elements(size);
    monomial_to_novel_bytes_scratch::<T>(
        left_block,
        pair_bytes,
        plan,
        &mut conversion[..conv_elems * pair_bytes],
    );
    plan.forward_bytes(left_block, pair_bytes);
    monomial_to_novel_bytes_scratch::<T>(
        &mut right_block[..right_scalar_bytes],
        T::BYTES,
        plan,
        &mut conversion[..conv_elems * T::BYTES],
    );
    plan.forward_bytes(&mut right_block[..right_scalar_bytes], T::BYTES);

    pointwise_broadcast_mul::<T>(&mut products[..block], left_block, right_block, batch, size);
    plan.inverse_bytes(&mut products[..block], pair_bytes);
    novel_to_monomial_bytes_scratch::<T>(
        &mut products[..block],
        pair_bytes,
        plan,
        &mut conversion[..conv_elems * pair_bytes],
    );
    let out_rows = (left_count + right_count - 1).min(precision);
    let kept = out_rows * pair_bytes;
    output[..kept].copy_from_slice(&products[..kept]);
}

/// Broadcast NTT convolution: transform `left` at `row_len = batch * F::BYTES`
/// and `scalar_right` once at `row_len = F::BYTES`.
#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
fn ntt_rows_broadcast_convolve<F: FieldBuffer>(
    left: &[u8],
    left_count: usize,
    scalar_right: &[u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    route: &mut NttRoute<F>,
    operands: &mut [u8],
    products: &mut [u8],
    output: &mut [u8],
) {
    let size = route.plan.size();
    let row_bytes = batch * F::BYTES;
    let block = size * row_bytes;
    let (left_block, right_block) = operands.split_at_mut(block);
    let left_bytes = left_count * row_bytes;
    left_block.fill(0);
    left_block[..left_bytes].copy_from_slice(&left[..left_bytes]);
    let right_scalar_bytes = size * F::BYTES;
    let right_bytes = right_count * F::BYTES;
    right_block[..right_scalar_bytes].fill(0);
    right_block[..right_bytes].copy_from_slice(&scalar_right[..right_bytes]);

    let scratch = &mut route.scratch;
    route
        .plan
        .forward_bytes_scratch(left_block, row_bytes, scratch);
    route
        .plan
        .forward_bytes_scratch(&mut right_block[..right_scalar_bytes], F::BYTES, scratch);
    pointwise_broadcast_mul::<F>(&mut products[..block], left_block, right_block, batch, size);
    route
        .plan
        .inverse_bytes_scratch(&mut products[..block], row_bytes, scratch);
    let out_rows = (left_count + right_count - 1).min(precision);
    let kept = out_rows * row_bytes;
    output[..kept].copy_from_slice(&products[..kept]);
}

/// Broadcast embedded Mersenne31 convolution inside `QuadMersenne31`.
#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
fn embedded_transform_rows_broadcast(
    left: &[u8],
    left_count: usize,
    scalar_right: &[u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    route: &mut NttRoute<QuadMersenne31>,
    map: &Embedding<Mersenne31, QuadMersenne31>,
    operands: &mut [u8],
    products: &mut [u8],
    output: &mut [u8],
) {
    let size = route.plan.size();
    let wide_row = batch * QuadMersenne31::BYTES;
    let block = size * wide_row;
    let (left_block, right_block) = operands.split_at_mut(block);
    let right_scalar_bytes = size * QuadMersenne31::BYTES;
    left_block.fill(0);
    right_block[..right_scalar_bytes].fill(0);
    embed_rows(left, left_count, batch, left_block, map);
    embed_rows(
        scalar_right,
        right_count,
        1,
        &mut right_block[..right_scalar_bytes],
        map,
    );

    let scratch = &mut route.scratch;
    route
        .plan
        .forward_bytes_scratch(left_block, wide_row, scratch);
    route.plan.forward_bytes_scratch(
        &mut right_block[..right_scalar_bytes],
        QuadMersenne31::BYTES,
        scratch,
    );
    pointwise_broadcast_mul::<QuadMersenne31>(
        &mut products[..block],
        left_block,
        right_block,
        batch,
        size,
    );
    route
        .plan
        .inverse_bytes_scratch(&mut products[..block], wide_row, scratch);

    let out_rows = (left_count + right_count - 1).min(precision);
    for degree in 0..out_rows {
        for lane in 0..batch {
            let source = degree * wide_row + lane * QuadMersenne31::BYTES;
            let wide = QuadMersenne31::decode(&products[source..source + QuadMersenne31::BYTES]);
            let [real, imaginary] = wide.to_components();
            debug_assert!(
                imaginary.is_zero(),
                "embedded broadcast product lies in the base field"
            );
            let destination =
                &mut output[(degree * batch + lane) * Mersenne31::BYTES..][..Mersenne31::BYTES];
            Mersenne31::encode(destination, real);
        }
    }
}

#[cfg(feature = "fft")]
fn transform_rows_broadcast(rows: TransformRows<'_, RoutePlan>) {
    let TransformRows {
        left,
        left_count,
        right,
        right_count,
        batch,
        precision,
        plan,
        operands,
        products,
        conversion,
        output,
    } = rows;
    macro_rules! afft_call {
        ($field:ty, $plan:expr) => {
            afft_transform_rows_broadcast::<$field>(
                left,
                left_count,
                right,
                right_count,
                batch,
                precision,
                $plan,
                operands,
                products,
                conversion,
                output,
            )
        };
    }
    macro_rules! ntt_call {
        ($field:ty, $plan:expr) => {
            ntt_rows_broadcast_convolve::<$field>(
                left,
                left_count,
                right,
                right_count,
                batch,
                precision,
                $plan,
                operands,
                products,
                output,
            )
        };
    }
    match plan {
        RoutePlan::AfftGf8B(plan) => afft_call!(Gf8B, plan),
        RoutePlan::AfftGf16(plan) => afft_call!(Gf16, plan),
        RoutePlan::AfftGf32(plan) => afft_call!(Gf32, plan),
        RoutePlan::AfftGf64(plan) => afft_call!(Gf64, plan),
        RoutePlan::AfftFanPaar8(plan) => afft_call!(FanPaar8, plan),
        RoutePlan::AfftFanPaar16(plan) => afft_call!(FanPaar16, plan),
        RoutePlan::AfftFanPaar32(plan) => afft_call!(FanPaar32, plan),
        RoutePlan::AfftFanPaar64(plan) => afft_call!(FanPaar64, plan),
        RoutePlan::NttGoldilocks(plan) => ntt_call!(Goldilocks, plan),
        RoutePlan::NttQuadMersenne31(plan) => ntt_call!(QuadMersenne31, plan),
        RoutePlan::Embedded { ntt, map } => embedded_transform_rows_broadcast(
            left,
            left_count,
            right,
            right_count,
            batch,
            precision,
            ntt,
            map,
            operands,
            products,
            output,
        ),
    }
}

#[cfg(not(feature = "fft"))]
#[allow(clippy::needless_pass_by_value)]
fn transform_rows_broadcast(rows: TransformRows<'_, RoutePlan>) {
    match *rows.plan {}
}

/// Reusable workspace for prepared polynomial products.
///
/// Construct once for a maximum operand geometry, then run
/// [`multiply_rows_into`] any number of times: every execution inside the
/// prepared capacity — fallback or transform route — allocates nothing. The
/// constructor pre-warms the Karatsuba slots and caches a transform plan
/// for every transform size the maximum can request that the field's route
/// and the address space admit, so even the first transform-routed
/// execution is allocation-free.
/// [`ConvolutionScratch::prepare_transform`] remains for callers that want
/// an explicit confirmation, and is idempotent.
pub struct ConvolutionScratch<F: PolynomialField> {
    max_left: usize,
    max_right: usize,
    max_batch: usize,
    lane_left: Vec<u8>,
    lane_right: Vec<u8>,
    lane_product: Vec<u8>,
    row_tmp: Vec<u8>,
    karatsuba: KaratsubaScratch,
    broadcast_karatsuba: KaratsubaScratch,
    broadcast_max_coeffs: usize,
    broadcast_max_row_bytes: usize,
    operands: Vec<u8>,
    products: Vec<u8>,
    conversion: Vec<u8>,
    plans: Vec<(usize, RoutePlan)>,
    _field: PhantomData<F>,
}

impl<F: PolynomialField> ConvolutionScratch<F> {
    /// Build scratch for operands of at most `max_left` and `max_right`
    /// coefficients and batches of at most `batch_capacity` lanes.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when one of this crate's own reservations
    /// cannot be made. An NTT scratch that cannot be allocated leaves that
    /// transform route uncached, so executions fall back. Transform-plan
    /// construction panics (NTT routes) or aborts (additive-FFT routes) when
    /// the transform crate cannot allocate a plan table.
    ///
    /// # Panics
    ///
    /// Panics when a required lane buffer's byte length is not
    /// representable. A transform work buffer that is not representable
    /// only leaves the optional transform route uncached, so execution
    /// falls back.
    pub fn new(
        max_left: usize,
        max_right: usize,
        batch_capacity: usize,
    ) -> Result<Self, AllocationError> {
        Self::build(max_left, max_right, batch_capacity, false)
    }

    /// Internal constructor that skips caching transform plans below the
    /// field's automatic crossover (for callers that only execute `Auto`).
    pub(crate) fn new_for_auto(
        max_left: usize,
        max_right: usize,
        batch_capacity: usize,
    ) -> Result<Self, AllocationError> {
        Self::build(max_left, max_right, batch_capacity, true)
    }

    pub(crate) fn max_left(&self) -> usize {
        self.max_left
    }

    pub(crate) fn max_right(&self) -> usize {
        self.max_right
    }

    pub(crate) fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub(crate) fn karatsuba_mut(&mut self) -> &mut KaratsubaScratch {
        &mut self.karatsuba
    }

    pub(crate) fn warm_middle(&mut self, max_n: usize) -> Result<(), AllocationError> {
        self.karatsuba.try_warm_middle::<F>(max_n)
    }

    #[allow(clippy::too_many_lines)]
    fn build(
        max_left: usize,
        max_right: usize,
        batch_capacity: usize,
        auto_only: bool,
    ) -> Result<Self, AllocationError> {
        let max_operand = max_left.max(max_right);
        let max_full = max_left
            .checked_add(max_right)
            .and_then(|sum| sum.checked_sub(1))
            .unwrap_or(0);
        // Validate every required lane layout before the first reservation:
        // an unrepresentable product size must not surface as an operand
        // allocation refusal.
        let operand_bytes = checked_product(
            "ConvolutionScratch::new: prepared operand lanes",
            max_operand,
            F::BYTES,
        );
        checked_buffer_len(
            "ConvolutionScratch::new: prepared operand lanes",
            operand_bytes,
        );
        let product_bytes = checked_product(
            "ConvolutionScratch::new: prepared product lanes",
            max_full,
            F::BYTES,
        );
        checked_buffer_len(
            "ConvolutionScratch::new: prepared product lanes",
            product_bytes,
        );
        let lane_bytes =
            |context: &'static str, bytes: usize| -> Result<Vec<u8>, AllocationError> {
                let mut buffer = Vec::new();
                buffer
                    .try_reserve_exact(bytes)
                    .map_err(|_| AllocationError {
                        context,
                        elements: bytes,
                        element_size: 1,
                    })?;
                buffer.resize(bytes, 0);
                Ok(buffer)
            };
        // Optional fast-path temporary for across-lane SIMD schoolbook; if
        // its geometry is unrepresentable or reservation refuses, leave it
        // empty and fall back to lane-by-lane execution.
        let row_tmp = if max_full > 0 && has_simd_mul_elementwise::<F>() {
            batch_capacity
                .checked_mul(F::BYTES)
                .filter(|&bytes| {
                    #[cfg(feature = "fft")]
                    {
                        bytes <= MAX_VEC_BYTES
                    }
                    #[cfg(not(feature = "fft"))]
                    {
                        bytes <= usize::try_from(isize::MAX).unwrap_or(usize::MAX)
                    }
                })
                .and_then(|bytes| {
                    let mut buf = Vec::new();
                    buf.try_reserve_exact(bytes).ok()?;
                    buf.resize(bytes, 0);
                    Some(buf)
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut prepared = Self {
            max_left,
            max_right,
            max_batch: batch_capacity,
            lane_left: lane_bytes("prepared operand lanes", operand_bytes)?,
            lane_right: lane_bytes("prepared operand lanes", operand_bytes)?,
            lane_product: lane_bytes("prepared product lanes", product_bytes)?,
            row_tmp,
            karatsuba: KaratsubaScratch::new(),
            broadcast_karatsuba: KaratsubaScratch::new(),
            broadcast_max_coeffs: 0,
            broadcast_max_row_bytes: 0,
            operands: Vec::new(),
            products: Vec::new(),
            conversion: Vec::new(),
            plans: Vec::new(),
            _field: PhantomData,
        };
        // Pre-warm the Karatsuba slot vectors geometrically without running
        // a zeroed product, so every reachable slot (including `z2` and
        // `middle`) is ready before the first execution, and trigger `fgf`'s
        // shared dispatch cache now (flat fields return `Backend::Scalar`
        // from `backend_for` without initializing it).
        if max_full > 0 {
            let warm_bytes = (operand_bytes.min(product_bytes).min(64) / F::BYTES) * F::BYTES;
            if warm_bytes > 0 {
                ops::add_assign::<F>(
                    &mut prepared.lane_product[..warm_bytes],
                    &prepared.lane_left[..warm_bytes],
                );
                prepared.lane_product[..warm_bytes].fill(0);
            }
        }
        if max_full > 0 && max_operand >= karatsuba_base::<F>() {
            prepared.karatsuba.try_warm::<F>(max_left, max_right)?;
            if batch_capacity > 1 {
                let row_bytes = batch_capacity.saturating_mul(F::BYTES);
                if max_operand.saturating_mul(row_bytes).saturating_mul(7)
                    <= BROADCAST_KARATSUBA_L1_CAP
                {
                    prepared
                        .broadcast_karatsuba
                        .try_warm_broadcast::<F>(max_operand, row_bytes)?;
                    prepared.broadcast_max_coeffs = max_operand;
                    prepared.broadcast_max_row_bytes = row_bytes;
                }
            }
        }
        // Cache a transform plan for every transform size the prepared
        // maximum can request: any full product within the caps maps to one
        // of these sizes, so no execution — first or later — allocates.
        // Auto-only callers skip sizes strictly below the field's automatic
        // crossover, since `Auto` never enters those plans; NTT and embedded
        // routes include one step below for cyclic wrap-around remainders
        // and half-size Newton steps.
        if max_full > 0 {
            let top = transform_size_of(max_full);
            let min_full = if auto_only {
                auto_min_transform_full_size::<F>(batch_capacity)
            } else {
                0
            };
            let min_size = if min_full == usize::MAX {
                usize::MAX
            } else if auto_only && matches!(route_of::<F>(), Route::Ntt | Route::Embedded) {
                transform_size_of(min_full) / 2
            } else {
                transform_size_of(min_full)
            };
            let mut size = 1_usize;
            while size <= top {
                if size >= min_size {
                    prepared.prepare_transform_size(size, batch_capacity)?;
                }
                // `top` never exceeds the largest representable power of
                // two, so a saturated step exits the ladder instead of
                // overflowing.
                size = size.saturating_mul(2);
            }
        }
        Ok(prepared)
    }

    /// Cache the transform plan and work buffers for one full-product size.
    ///
    /// Plans are keyed by transform size and built for the scratch's lane
    /// capacity, so a later call for the same size at any batch within the
    /// capacity is a no-op. Safe to call for sizes a particular run never
    /// reaches. If the size is beyond this field's route, nothing is cached
    /// and `Ok(())` is returned — the execution path falls back (or errors,
    /// under a forced route) exactly as it would have.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when one of this crate's own work buffers
    /// cannot be reserved. An NTT scratch that cannot be allocated leaves the
    /// size uncached instead. Transform-plan construction panics (NTT routes)
    /// or aborts (additive-FFT routes) when the transform crate cannot
    /// allocate a plan table.
    ///
    /// # Panics
    ///
    /// An unrepresentable work-buffer geometry is not a panic: the optional
    /// transform route is left uncached and execution falls back. Panics
    /// when transform-plan construction itself panics (NTT routes) or
    /// aborts (additive-FFT routes).
    pub fn prepare_transform(
        &mut self,
        full_size: usize,
        batch: usize,
    ) -> Result<(), AllocationError> {
        self.prepare_transform_size(transform_size_of(full_size), batch)
    }

    fn prepare_transform_size(
        &mut self,
        transform_size: usize,
        batch: usize,
    ) -> Result<(), AllocationError> {
        if transform_size == 0 {
            return Ok(());
        }
        if self.plans.iter().any(|(size, _)| *size == transform_size) {
            return Ok(());
        }
        // Plans and buffers serve any lane count within the capacity: build
        // them once at the largest batch this scratch accepts.
        let lanes = batch.max(self.max_batch);
        // A size above the route's cap is "no route": nothing is cached and
        // the execution path falls back (or errors, under a forced route).
        if !admits_size::<F>(transform_size) {
            return Ok(());
        }
        let grow = |buffer: &mut Vec<u8>, required: usize, context: &'static str| {
            checked_buffer_len(context, required);
            if buffer.len() < required {
                buffer
                    .try_reserve_exact(required - buffer.len())
                    .map_err(|_| AllocationError {
                        context,
                        elements: required,
                        element_size: 1,
                    })?;
                buffer.resize(required, 0);
            }
            Result::<(), AllocationError>::Ok(())
        };
        // The transform route is optional: a work-buffer geometry that is
        // not representable leaves it uncached and the execution path falls
        // back. Required lane buffers were already checked by `new`.
        let Some((operands, products, conversion)) =
            optional_work_bytes::<F>(transform_size, lanes)
        else {
            return Ok(());
        };
        let plan = if route_of::<F>() == Route::Afft {
            // Validate and reserve the work buffers before constructing the
            // additive plan, so a geometry that cannot be represented never
            // allocates a plan first.
            grow(&mut self.operands, operands, "prepared transform operands")?;
            grow(&mut self.products, products, "prepared transform products")?;
            grow(
                &mut self.conversion,
                conversion,
                "prepared transform conversion",
            )?;
            let Some(plan) = build_plan::<F>(transform_size, lanes) else {
                return Ok(());
            };
            plan
        } else {
            // NTT routes carry their execution scratch in the plan; an
            // allocation refusal there is "no route", decided before any
            // work buffer is sized or reserved.
            let Some(plan) = build_plan::<F>(transform_size, lanes) else {
                return Ok(());
            };
            grow(&mut self.operands, operands, "prepared transform operands")?;
            grow(&mut self.products, products, "prepared transform products")?;
            grow(
                &mut self.conversion,
                conversion,
                "prepared transform conversion",
            )?;
            plan
        };
        self.plans.push((transform_size, plan));
        Ok(())
    }
}

impl<F: PolynomialField> core::fmt::Debug for ConvolutionScratch<F> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ConvolutionScratch")
            .field("max_left", &self.max_left)
            .field("max_right", &self.max_right)
            .field("max_batch", &self.max_batch)
            .field("cached_plans", &self.plans.len())
            .finish_non_exhaustive()
    }
}

/// The transform size covering a full product of `full_size` coefficients.
///
/// Zero when no power of two represents the size; the transform route is
/// then unavailable.
#[cfg(feature = "fft")]
fn transform_size_of(full_size: usize) -> usize {
    full_size.checked_next_power_of_two().unwrap_or(0)
}

#[cfg(not(feature = "fft"))]
fn transform_size_of(_full_size: usize) -> usize {
    0
}

/// The number of output rows a truncated product keeps.
fn output_rows(left_count: usize, right_count: usize, precision: usize) -> Option<usize> {
    if left_count == 0 || right_count == 0 || precision == 0 {
        return Some(0);
    }
    left_count
        .checked_add(right_count)?
        .checked_sub(1)
        .map(|full| full.min(precision))
}

/// Multiply two coefficient-major lane-row operands into `output`.
///
/// Inputs hold `left_count` and `right_count` coefficient rows of `batch`
/// lanes each — lane `l`'s coefficient `d` at `(d * batch + l) * F::BYTES`.
/// `output` receives `min(precision, left_count + right_count − 1)` rows in
/// the same layout, or zero rows when either operand or the precision is
/// empty. Batch zero is a valid empty geometry.
///
/// Route selection is the field's measured default; a forced route is
/// available only through `internals`. All lengths, the scratch capacity,
/// and the output size are validated before `output` is touched. The
/// constructor caches every transform size the prepared maximum can
/// request, so any execution inside the capacity — first or later,
/// transform or fallback — allocates nothing.
///
/// # Errors
///
/// Returns [`AllocationError`] when a supporting buffer cannot be
/// reserved. The automatic route never reports a plan-capacity outcome:
/// an infeasible or unrepresentable transform route falls back.
///
/// # Panics
///
/// Panics before any write when a buffer length, scratch capacity, or
/// representable byte count does not match the requested geometry, and when
/// a forced transform route has no prepared plan.
#[allow(clippy::too_many_arguments)]
pub fn multiply_rows_into<F: PolynomialField>(
    output: &mut [u8],
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    scratch: &mut ConvolutionScratch<F>,
) -> Result<(), AllocationError> {
    multiply_rows_route(
        left,
        left_count,
        right,
        right_count,
        batch,
        precision,
        RouteSelection::Auto,
        scratch,
        output,
    )
    .map_err(ProductError::into_allocation)
}

/// Forced-route form of [`multiply_rows_into`].
///
/// Unstable surface under the `internals` feature, for benchmark panels and
/// differential tests. `Transform` on a field (or size) without a transform
/// route, or without a prepared plan, is an error rather than a silent
/// fallback.
///
/// # Errors
///
/// Returns [`ProductError`]: unlike [`multiply_rows_into`], a forced route
/// can report [`ProductError::PlanCapacity`] for a size beyond the field's
/// transform cap. A forced transform size without a cached plan panics.
#[cfg_attr(not(feature = "internals"), expect(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn multiply_rows_route_into<F: PolynomialField>(
    output: &mut [u8],
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    route: ProductRoute,
    scratch: &mut ConvolutionScratch<F>,
) -> Result<(), ProductError> {
    let selection = match route {
        ProductRoute::Auto => RouteSelection::Auto,
        ProductRoute::Schoolbook => RouteSelection::Schoolbook,
        ProductRoute::Karatsuba => RouteSelection::Karatsuba,
        ProductRoute::Transform => RouteSelection::Transform,
    };
    multiply_rows_route(
        left,
        left_count,
        right,
        right_count,
        batch,
        precision,
        selection,
        scratch,
        output,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
enum RouteSelection {
    Auto,
    Schoolbook,
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    Karatsuba,
    Transform,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn multiply_rows_route<F: PolynomialField>(
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    selection: RouteSelection,
    scratch: &mut ConvolutionScratch<F>,
    output: &mut [u8],
) -> Result<(), ProductError> {
    // Structural validation, in full, before any mutation.
    let expected = |count: usize, context: &'static str| -> usize {
        let bytes = checked_product(context, checked_product(context, count, batch), F::BYTES);
        checked_buffer_len(context, bytes);
        bytes
    };
    let left_bytes = expected(left_count, "multiply_rows_into: left operand bytes");
    require_bytes("multiply_rows_into: left operand", left_bytes, left.len());
    let right_bytes = expected(right_count, "multiply_rows_into: right operand bytes");
    require_bytes(
        "multiply_rows_into: right operand",
        right_bytes,
        right.len(),
    );
    let out_rows = output_rows(left_count, right_count, precision).unwrap_or_else(|| {
        panic!("multiply_rows_into: prepared product rows exceeds the address space")
    });
    let output_bytes = expected(out_rows, "multiply_rows_into: output bytes");
    require_bytes("multiply_rows_into: output", output_bytes, output.len());
    assert!(
        left_count <= scratch.max_left && right_count <= scratch.max_right,
        "multiply_rows_into: prepared operand coefficient capacity needs {}, scratch holds {}",
        left_count.max(right_count),
        scratch.max_left.max(scratch.max_right)
    );
    assert!(
        batch <= scratch.max_batch,
        "multiply_rows_into: prepared lane capacity needs {batch}, scratch holds {}",
        scratch.max_batch
    );
    if out_rows == 0 || batch == 0 {
        return Ok(());
    }
    let row_bytes = batch * F::BYTES;
    let eff_left = left_count.min(precision);
    let eff_right = right_count.min(precision);
    let eff_full = eff_left + eff_right - 1;
    let left = &left[..eff_left * row_bytes];
    let right = &right[..eff_right * row_bytes];

    // Route decision.
    let use_transform = match selection {
        RouteSelection::Schoolbook | RouteSelection::Karatsuba => false,
        RouteSelection::Transform => true,
        RouteSelection::Auto => auto_uses_transform::<F>(eff_left, eff_right, batch, eff_full),
    };

    if use_transform {
        let transform_size = transform_size_of(eff_full);
        // A cache miss under Auto prepares the plan once and retries; a
        // forced route without a plan, or a size beyond this field's
        // transform route, is an error rather than a silent fallback.
        let mut plan_slot = scratch
            .plans
            .iter()
            .position(|(size, _)| *size == transform_size);
        if plan_slot.is_none() && selection == RouteSelection::Auto {
            scratch.prepare_transform_size(transform_size, batch)?;
            plan_slot = scratch
                .plans
                .iter()
                .position(|(size, _)| *size == transform_size);
        }
        if let Some(index) = plan_slot {
            let (operand_bytes, product_bytes, conversion_bytes) =
                work_bytes::<F>(transform_size, batch);
            let ConvolutionScratch {
                plans,
                operands,
                products,
                conversion,
                ..
            } = scratch;
            transform_rows(TransformRows {
                left,
                left_count: eff_left,
                right,
                right_count: eff_right,
                batch,
                precision,
                plan: &mut plans[index].1,
                operands: &mut operands[..operand_bytes],
                products: &mut products[..product_bytes],
                conversion: &mut conversion[..conversion_bytes],
                output,
            });
            return Ok(());
        }
        assert!(
            selection != RouteSelection::Transform,
            "multiply_rows_route_into: forced transform size has no prepared plan (needs a full product of {eff_full})"
        );
        // Auto with no feasible plan for this size: fall back below.
    }

    // Across-lane SIMD schoolbook for small-degree, wide-batch products on
    // fields with native packed `mul_elementwise_into`.
    let packed_min = if crate::fields::characteristic::<F>() == 2 {
        16
    } else {
        32
    };
    if selection != RouteSelection::Karatsuba
        && batch > 1
        && has_simd_mul_elementwise::<F>()
        && row_bytes <= scratch.row_tmp.len()
        && row_bytes >= fgf::backend_for::<F>().lane_bytes().min(packed_min)
        && eff_left.max(eff_right).saturating_mul(2) <= batch
    {
        schoolbook_batched_low_into::<F>(
            output,
            left,
            eff_left,
            right,
            eff_right,
            batch,
            out_rows,
            &mut scratch.row_tmp,
        );
        return Ok(());
    }

    // Fallback: never route truncated `out_rows < eff_full` into full
    // Karatsuba; truncated falls back to Mulders (`karatsuba_low_into`) or
    // `schoolbook_low_into`.
    let truncated = out_rows < eff_full;
    let schoolbook = selection == RouteSelection::Schoolbook
        || (selection != RouteSelection::Karatsuba
            && if truncated {
                out_rows < short_product_crossover::<F>()
                    || eff_left.min(eff_right) < karatsuba_base::<F>()
            } else {
                eff_left.min(eff_right) < karatsuba_crossover::<F>()
            });
    let use_full_schoolbook = truncated
        && schoolbook
        && crate::fields::characteristic::<F>() == 2
        && F::BYTES <= 2
        && fgf::backend_for::<F>() != fgf::Backend::Scalar
        && eff_left.max(eff_right) <= 256
        && eff_full
            .checked_mul(F::BYTES)
            .is_some_and(|n| n <= scratch.lane_product.len());
    debug_assert!(eff_left * F::BYTES <= scratch.lane_left.len());
    debug_assert!(eff_right * F::BYTES <= scratch.lane_right.len());
    debug_assert!(
        (if truncated { out_rows } else { eff_full }) * F::BYTES <= scratch.lane_product.len()
    );

    if batch == 1 {
        let (l_slice, r_slice) = if crate::jet::plan::canonical_raw_lanes::<F>() {
            (left, right)
        } else {
            ops::canonicalize_into::<F>(&mut scratch.lane_left[..eff_left * F::BYTES], left);
            ops::canonicalize_into::<F>(&mut scratch.lane_right[..eff_right * F::BYTES], right);
            (
                &scratch.lane_left[..eff_left * F::BYTES],
                &scratch.lane_right[..eff_right * F::BYTES],
            )
        };
        let out_slice = &mut output[..out_rows * F::BYTES];
        if use_full_schoolbook {
            let full_bytes = eff_full * F::BYTES;
            schoolbook_into::<F>(&mut scratch.lane_product[..full_bytes], l_slice, r_slice);
            out_slice.copy_from_slice(&scratch.lane_product[..out_rows * F::BYTES]);
        } else if schoolbook {
            schoolbook_low_into::<F>(out_slice, l_slice, r_slice, out_rows);
        } else if truncated {
            karatsuba_low_into::<F>(
                out_slice,
                l_slice,
                r_slice,
                out_rows,
                &mut scratch.karatsuba,
            );
        } else {
            karatsuba_into::<F>(out_slice, l_slice, r_slice, 0, &mut scratch.karatsuba);
        }
        return Ok(());
    }

    let prod_bytes = if truncated && !use_full_schoolbook {
        out_rows
    } else {
        eff_full
    } * F::BYTES;
    for lane in 0..batch {
        gather_lane::<F>(left, eff_left, batch, lane, &mut scratch.lane_left);
        gather_lane::<F>(right, eff_right, batch, lane, &mut scratch.lane_right);
        let l_slice = &scratch.lane_left[..eff_left * F::BYTES];
        let r_slice = &scratch.lane_right[..eff_right * F::BYTES];
        if use_full_schoolbook {
            schoolbook_into::<F>(&mut scratch.lane_product[..prod_bytes], l_slice, r_slice);
        } else if schoolbook {
            schoolbook_low_into::<F>(
                &mut scratch.lane_product[..prod_bytes],
                l_slice,
                r_slice,
                out_rows,
            );
        } else if truncated {
            karatsuba_low_into::<F>(
                &mut scratch.lane_product[..prod_bytes],
                l_slice,
                r_slice,
                out_rows,
                &mut scratch.karatsuba,
            );
        } else {
            karatsuba_into::<F>(
                &mut scratch.lane_product[..prod_bytes],
                l_slice,
                r_slice,
                0,
                &mut scratch.karatsuba,
            );
        }
        scatter_lane::<F>(&scratch.lane_product, out_rows, batch, lane, output);
    }
    Ok(())
}

/// Multiply coefficient-major batched `left` (`left_count` rows of `batch`
/// canonical lanes) by single-lane canonical `scalar_right` (`right_count`
/// elements), truncating to `precision` rows.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn multiply_rows_broadcast_into<F: PolynomialField>(
    output: &mut [u8],
    left: &[u8],
    left_count: usize,
    scalar_right: &[u8],
    right_count: usize,
    batch: usize,
    precision: usize,
    scratch: &mut ConvolutionScratch<F>,
) -> Result<(), AllocationError> {
    let expected = |count: usize, lanes: usize, context: &'static str| -> usize {
        let bytes = checked_product(context, checked_product(context, count, lanes), F::BYTES);
        checked_buffer_len(context, bytes);
        bytes
    };
    let left_bytes = expected(
        left_count,
        batch,
        "multiply_rows_broadcast_into: left operand bytes",
    );
    require_bytes(
        "multiply_rows_broadcast_into: left operand",
        left_bytes,
        left.len(),
    );
    let right_bytes = expected(
        right_count,
        1,
        "multiply_rows_broadcast_into: right operand bytes",
    );
    require_bytes(
        "multiply_rows_broadcast_into: right operand",
        right_bytes,
        scalar_right.len(),
    );
    let out_rows = output_rows(left_count, right_count, precision).unwrap_or_else(|| {
        panic!("multiply_rows_broadcast_into: prepared product rows exceeds the address space")
    });
    let output_bytes = expected(
        out_rows,
        batch,
        "multiply_rows_broadcast_into: output bytes",
    );
    require_bytes(
        "multiply_rows_broadcast_into: output",
        output_bytes,
        output.len(),
    );
    assert!(
        left_count <= scratch.max_left && right_count <= scratch.max_right,
        "multiply_rows_broadcast_into: prepared operand coefficient capacity needs {}, scratch holds {}",
        left_count.max(right_count),
        scratch.max_left.max(scratch.max_right)
    );
    assert!(
        batch <= scratch.max_batch,
        "multiply_rows_broadcast_into: prepared lane capacity needs {batch}, scratch holds {}",
        scratch.max_batch
    );
    if out_rows == 0 || batch == 0 {
        return Ok(());
    }
    if batch == 1 {
        return multiply_rows_route(
            left,
            left_count,
            scalar_right,
            right_count,
            1,
            precision,
            RouteSelection::Auto,
            scratch,
            output,
        )
        .map_err(ProductError::into_allocation);
    }

    let row_bytes = batch * F::BYTES;
    let eff_left = left_count.min(precision);
    let eff_right = right_count.min(precision);
    let eff_full = eff_left + eff_right - 1;
    let left = &left[..eff_left * row_bytes];
    let scalar_right = &scalar_right[..eff_right * F::BYTES];

    if auto_uses_transform::<F>(eff_left, eff_right, batch, eff_full) {
        let transform_size = transform_size_of(eff_full);
        let mut plan_slot = scratch
            .plans
            .iter()
            .position(|(size, _)| *size == transform_size);
        if plan_slot.is_none() {
            scratch.prepare_transform_size(transform_size, batch)?;
            plan_slot = scratch
                .plans
                .iter()
                .position(|(size, _)| *size == transform_size);
        }
        if let Some(index) = plan_slot {
            let (operand_bytes, product_bytes, conversion_bytes) =
                work_bytes::<F>(transform_size, batch);
            let ConvolutionScratch {
                plans,
                operands,
                products,
                conversion,
                ..
            } = scratch;
            transform_rows_broadcast(TransformRows {
                left,
                left_count: eff_left,
                right: scalar_right,
                right_count: eff_right,
                batch,
                precision,
                plan: &mut plans[index].1,
                operands: &mut operands[..operand_bytes],
                products: &mut products[..product_bytes],
                conversion: &mut conversion[..conversion_bytes],
                output,
            });
            return Ok(());
        }
    }

    let truncated = out_rows < eff_full;
    let schoolbook = if truncated {
        out_rows < short_product_crossover::<F>() || eff_left.min(eff_right) < karatsuba_base::<F>()
    } else {
        eff_left.min(eff_right) < karatsuba_crossover::<F>()
    };
    if schoolbook {
        schoolbook_broadcast_low_into::<F>(
            output,
            left,
            eff_left,
            scalar_right,
            eff_right,
            batch,
            out_rows,
        );
        return Ok(());
    }

    if eff_left.max(eff_right) <= scratch.broadcast_max_coeffs
        && row_bytes <= scratch.broadcast_max_row_bytes
    {
        if truncated {
            karatsuba_broadcast_low_into::<F>(
                output,
                left,
                scalar_right,
                batch,
                out_rows,
                &mut scratch.broadcast_karatsuba,
            );
        } else {
            karatsuba_broadcast_into::<F>(
                output,
                left,
                scalar_right,
                batch,
                &mut scratch.broadcast_karatsuba,
            );
        }
        return Ok(());
    }

    // Above the L1 cap for direct broadcast Karatsuba: run per-lane reading
    // the already-canonical `scalar_right` directly without gathering it.
    let prod_bytes = if truncated { out_rows } else { eff_full } * F::BYTES;
    for lane in 0..batch {
        gather_lane::<F>(left, eff_left, batch, lane, &mut scratch.lane_left);
        let l_slice = &scratch.lane_left[..eff_left * F::BYTES];
        if truncated {
            karatsuba_low_into::<F>(
                &mut scratch.lane_product[..prod_bytes],
                l_slice,
                scalar_right,
                out_rows,
                &mut scratch.karatsuba,
            );
        } else {
            karatsuba_into::<F>(
                &mut scratch.lane_product[..prod_bytes],
                l_slice,
                scalar_right,
                0,
                &mut scratch.karatsuba,
            );
        }
        scatter_lane::<F>(&scratch.lane_product, out_rows, batch, lane, output);
    }
    Ok(())
}

/// Cyclic NTT wrap-around remainder Step 2 for `Route::Ntt` and
/// `Route::Embedded` ONLY (never `Route::Afft`).
///
/// Computes `dst[k] = dividend[k] + dividend[k + N] - (quotient * modulus mod (X^N - 1))[k]`
/// for `0 <= k < modulus_degree`, where `N = modulus_degree.next_power_of_two()`
/// and `length <= 2 * modulus_degree`. Returns `false` if this route does not
/// apply or no plan for `N` is cached.
#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_cyclic_ntt_remainder_into<F: PolynomialField>(
    dst: &mut [u8],
    dividend: &[u8],
    length: usize,
    quotient: &[u8],
    q_len: usize,
    modulus: &[u8],
    modulus_degree: usize,
    batch: usize,
    scratch: &mut ConvolutionScratch<F>,
) -> bool {
    let route = route_of::<F>();
    if !matches!(route, Route::Ntt | Route::Embedded)
        || modulus_degree == 0
        || q_len == 0
        || batch == 0
        || length > 2 * modulus_degree
        || q_len > modulus_degree
    {
        return false;
    }
    let Some(n) = modulus_degree.checked_next_power_of_two() else {
        return false;
    };
    let modulus_len = modulus_degree + 1;
    if !auto_uses_transform::<F>(q_len, modulus_len, batch, q_len + modulus_degree) {
        return false;
    }
    let Some(plan_index) = scratch.plans.iter().position(|(size, _)| *size == n) else {
        return false;
    };
    let (operand_bytes, product_bytes, _) = work_bytes::<F>(n, batch);
    let ConvolutionScratch {
        plans,
        operands,
        products,
        ..
    } = scratch;
    let operands = &mut operands[..operand_bytes];
    let products = &mut products[..product_bytes];
    match &mut plans[plan_index].1 {
        RoutePlan::NttGoldilocks(ntt_route) => ntt_cyclic_remainder_convolve::<Goldilocks>(
            dst,
            dividend,
            length,
            quotient,
            q_len,
            modulus,
            modulus_degree,
            batch,
            ntt_route,
            operands,
            products,
        ),
        RoutePlan::NttQuadMersenne31(ntt_route) => {
            ntt_cyclic_remainder_convolve::<QuadMersenne31>(
                dst,
                dividend,
                length,
                quotient,
                q_len,
                modulus,
                modulus_degree,
                batch,
                ntt_route,
                operands,
                products,
            );
        }
        RoutePlan::Embedded { ntt, map } => embedded_cyclic_remainder_convolve(
            dst,
            dividend,
            length,
            quotient,
            q_len,
            modulus,
            modulus_degree,
            batch,
            ntt,
            map,
            operands,
            products,
        ),
        _ => return false,
    }
    true
}

#[cfg(not(feature = "fft"))]
#[allow(clippy::too_many_arguments, clippy::extra_unused_type_parameters)]
pub(crate) fn try_cyclic_ntt_remainder_into<F: PolynomialField>(
    _dst: &mut [u8],
    _dividend: &[u8],
    _length: usize,
    _quotient: &[u8],
    _q_len: usize,
    _modulus: &[u8],
    _modulus_degree: usize,
    _batch: usize,
    _scratch: &mut ConvolutionScratch<F>,
) -> bool {
    false
}

#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
fn ntt_cyclic_remainder_convolve<F: FieldBuffer>(
    dst: &mut [u8],
    dividend: &[u8],
    length: usize,
    quotient: &[u8],
    q_len: usize,
    modulus: &[u8],
    modulus_degree: usize,
    batch: usize,
    route: &mut NttRoute<F>,
    operands: &mut [u8],
    products: &mut [u8],
) {
    let n = route.plan.size();
    let row_bytes = batch * F::BYTES;
    let block = n * row_bytes;
    let (q_block, m_block) = operands.split_at_mut(block);
    let q_bytes = q_len * row_bytes;
    q_block.fill(0);
    q_block[..q_bytes].copy_from_slice(&quotient[..q_bytes]);

    let m_scalar_bytes = n * F::BYTES;
    m_block[..m_scalar_bytes].fill(0);
    if modulus_degree == n {
        // Monic M(X) = X^N + sum_{k<N} M[k] X^k reduces mod (X^N - 1) by
        // folding M[N] = 1 into the constant term.
        let copy_bytes = modulus_degree * F::BYTES;
        m_block[..copy_bytes].copy_from_slice(&modulus[..copy_bytes]);
        let folded = F::decode(&modulus[..F::BYTES]).add(Elem::<F>::ONE);
        F::encode(&mut m_block[..F::BYTES], folded);
    } else {
        let copy_bytes = (modulus_degree + 1) * F::BYTES;
        m_block[..copy_bytes].copy_from_slice(&modulus[..copy_bytes]);
    }

    let ntt_scratch = &mut route.scratch;
    route
        .plan
        .forward_bytes_scratch(q_block, row_bytes, ntt_scratch);
    route
        .plan
        .forward_bytes_scratch(&mut m_block[..m_scalar_bytes], F::BYTES, ntt_scratch);
    pointwise_broadcast_mul::<F>(&mut products[..block], q_block, m_block, batch, n);
    route
        .plan
        .inverse_bytes_scratch(&mut products[..block], row_bytes, ntt_scratch);

    let out_bytes = modulus_degree * row_bytes;
    dst[..out_bytes].copy_from_slice(&dividend[..out_bytes]);
    if length > n {
        let wrap_bytes = (length - n) * row_bytes;
        ops::add_assign::<F>(
            &mut dst[..wrap_bytes],
            &dividend[n * row_bytes..length * row_bytes],
        );
    }
    ops::sub_assign::<F>(&mut dst[..out_bytes], &products[..out_bytes]);
}

#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
fn embedded_cyclic_remainder_convolve(
    dst: &mut [u8],
    dividend: &[u8],
    length: usize,
    quotient: &[u8],
    q_len: usize,
    modulus: &[u8],
    modulus_degree: usize,
    batch: usize,
    route: &mut NttRoute<QuadMersenne31>,
    map: &Embedding<Mersenne31, QuadMersenne31>,
    operands: &mut [u8],
    products: &mut [u8],
) {
    let n = route.plan.size();
    let wide_row = batch * QuadMersenne31::BYTES;
    let block = n * wide_row;
    let (q_block, m_block) = operands.split_at_mut(block);
    let m_scalar_bytes = n * QuadMersenne31::BYTES;
    q_block.fill(0);
    m_block[..m_scalar_bytes].fill(0);
    embed_rows(quotient, q_len, batch, q_block, map);
    if modulus_degree == n {
        embed_rows(
            modulus,
            modulus_degree,
            1,
            &mut m_block[..m_scalar_bytes],
            map,
        );
        let folded = Mersenne31::decode(&modulus[..Mersenne31::BYTES]).add(Elem::<Mersenne31>::ONE);
        QuadMersenne31::encode(&mut m_block[..QuadMersenne31::BYTES], map.embed(folded));
    } else {
        embed_rows(
            modulus,
            modulus_degree + 1,
            1,
            &mut m_block[..m_scalar_bytes],
            map,
        );
    }

    let ntt_scratch = &mut route.scratch;
    route
        .plan
        .forward_bytes_scratch(q_block, wide_row, ntt_scratch);
    route.plan.forward_bytes_scratch(
        &mut m_block[..m_scalar_bytes],
        QuadMersenne31::BYTES,
        ntt_scratch,
    );
    pointwise_broadcast_mul::<QuadMersenne31>(&mut products[..block], q_block, m_block, batch, n);
    route
        .plan
        .inverse_bytes_scratch(&mut products[..block], wide_row, ntt_scratch);

    let row_bytes = batch * Mersenne31::BYTES;
    let out_bytes = modulus_degree * row_bytes;
    dst[..out_bytes].copy_from_slice(&dividend[..out_bytes]);
    if length > n {
        let wrap_bytes = (length - n) * row_bytes;
        ops::add_assign::<Mersenne31>(
            &mut dst[..wrap_bytes],
            &dividend[n * row_bytes..length * row_bytes],
        );
    }
    for degree in 0..modulus_degree {
        for lane in 0..batch {
            let source = degree * wide_row + lane * QuadMersenne31::BYTES;
            let wide = QuadMersenne31::decode(&products[source..source + QuadMersenne31::BYTES]);
            let [real, imaginary] = wide.to_components();
            debug_assert!(
                imaginary.is_zero(),
                "embedded cyclic remainder lies in the base field"
            );
            let target = (degree * batch + lane) * Mersenne31::BYTES;
            let current = Mersenne31::decode(&dst[target..target + Mersenne31::BYTES]);
            Mersenne31::encode(
                &mut dst[target..target + Mersenne31::BYTES],
                current.sub(real),
            );
        }
    }
}

/// Fused odd-characteristic Newton Steps A+B at transform size
/// `N = doubled.next_power_of_two()` for `Route::Ntt` and `Route::Embedded`
/// ONLY (never `Route::Afft`).
///
/// Computes `corr = (b * r) mod X^{doubled - precision}` where `r = (a * b)[precision..doubled]`,
/// reusing `NTT_N(b)` across both steps. Returns `false` if this route does
/// not apply or no plan for `N` is cached.
#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_newton_step_ntt_into<F: PolynomialField>(
    out_corr: &mut [u8],
    a: &[u8],
    a_len: usize,
    b: &[u8],
    b_len: usize,
    precision: usize,
    doubled: usize,
    scratch: &mut ConvolutionScratch<F>,
) -> bool {
    let route = route_of::<F>();
    if !matches!(route, Route::Ntt | Route::Embedded)
        || a_len == 0
        || b_len == 0
        || doubled <= precision
        || doubled > 2 * precision
    {
        return false;
    }
    let Some(n) = doubled.checked_next_power_of_two() else {
        return false;
    };
    if !auto_uses_transform::<F>(a_len, b_len, 1, doubled + precision - 1) {
        return false;
    }
    let Some(plan_index) = scratch.plans.iter().position(|(size, _)| *size == n) else {
        return false;
    };
    let (operand_bytes, product_bytes, _) = work_bytes::<F>(n, 1);
    let ConvolutionScratch {
        plans,
        operands,
        products,
        ..
    } = scratch;
    let operands = &mut operands[..operand_bytes];
    let products = &mut products[..product_bytes];
    match &mut plans[plan_index].1 {
        RoutePlan::NttGoldilocks(ntt_route) => ntt_fused_newton_step::<Goldilocks>(
            out_corr, a, a_len, b, b_len, precision, doubled, ntt_route, operands, products,
        ),
        RoutePlan::NttQuadMersenne31(ntt_route) => ntt_fused_newton_step::<QuadMersenne31>(
            out_corr, a, a_len, b, b_len, precision, doubled, ntt_route, operands, products,
        ),
        RoutePlan::Embedded { ntt, map } => embedded_fused_newton_step(
            out_corr, a, a_len, b, b_len, precision, doubled, ntt, map, operands, products,
        ),
        _ => return false,
    }
    true
}

#[cfg(not(feature = "fft"))]
#[allow(clippy::too_many_arguments, clippy::extra_unused_type_parameters)]
pub(crate) fn try_newton_step_ntt_into<F: PolynomialField>(
    _out_corr: &mut [u8],
    _a: &[u8],
    _a_len: usize,
    _b: &[u8],
    _b_len: usize,
    _precision: usize,
    _doubled: usize,
    _scratch: &mut ConvolutionScratch<F>,
) -> bool {
    false
}

#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
fn ntt_fused_newton_step<F: FieldBuffer>(
    out_corr: &mut [u8],
    a: &[u8],
    a_len: usize,
    b: &[u8],
    b_len: usize,
    precision: usize,
    doubled: usize,
    route: &mut NttRoute<F>,
    operands: &mut [u8],
    products: &mut [u8],
) {
    let n = route.plan.size();
    let row = F::BYTES;
    let block = n * row;
    let (a_block, b_hat) = operands.split_at_mut(block);
    a_block.fill(0);
    b_hat.fill(0);
    a_block[..a_len * row].copy_from_slice(&a[..a_len * row]);
    b_hat[..b_len * row].copy_from_slice(&b[..b_len * row]);

    let ntt_scratch = &mut route.scratch;
    route.plan.forward_bytes_scratch(a_block, row, ntt_scratch);
    route.plan.forward_bytes_scratch(b_hat, row, ntt_scratch);
    ops::mul_elementwise_into::<F>(&mut products[..block], a_block, b_hat);
    route
        .plan
        .inverse_bytes_scratch(&mut products[..block], row, ntt_scratch);

    // Terms wrapping past N land at index <= doubled + precision - 2 - N < precision,
    // so [precision..doubled) is exact and wrap-free.
    let high_len = doubled - precision;
    let high_bytes = high_len * row;
    let r_slice = &products[precision * row..doubled * row];
    if ops::is_zero::<F>(r_slice) {
        out_corr[..high_bytes].fill(0);
        return;
    }
    a_block.fill(0);
    a_block[..high_bytes].copy_from_slice(r_slice);
    route.plan.forward_bytes_scratch(a_block, row, ntt_scratch);
    ops::mul_elementwise_into::<F>(&mut products[..block], a_block, b_hat);
    route
        .plan
        .inverse_bytes_scratch(&mut products[..block], row, ntt_scratch);
    out_corr[..high_bytes].copy_from_slice(&products[..high_bytes]);
}

#[cfg(feature = "fft")]
#[allow(clippy::too_many_arguments)]
fn embedded_fused_newton_step(
    out_corr: &mut [u8],
    a: &[u8],
    a_len: usize,
    b: &[u8],
    b_len: usize,
    precision: usize,
    doubled: usize,
    route: &mut NttRoute<QuadMersenne31>,
    map: &Embedding<Mersenne31, QuadMersenne31>,
    operands: &mut [u8],
    products: &mut [u8],
) {
    let n = route.plan.size();
    let wide = QuadMersenne31::BYTES;
    let block = n * wide;
    let (a_block, b_hat) = operands.split_at_mut(block);
    a_block.fill(0);
    b_hat.fill(0);
    embed_rows(a, a_len, 1, a_block, map);
    embed_rows(b, b_len, 1, b_hat, map);

    let ntt_scratch = &mut route.scratch;
    route.plan.forward_bytes_scratch(a_block, wide, ntt_scratch);
    route.plan.forward_bytes_scratch(b_hat, wide, ntt_scratch);
    ops::mul_elementwise_into::<QuadMersenne31>(&mut products[..block], a_block, b_hat);
    route
        .plan
        .inverse_bytes_scratch(&mut products[..block], wide, ntt_scratch);

    let high_len = doubled - precision;
    let r_bytes = high_len * wide;
    let r_slice = &products[precision * wide..doubled * wide];
    if ops::is_zero::<QuadMersenne31>(r_slice) {
        out_corr[..high_len * Mersenne31::BYTES].fill(0);
        return;
    }
    a_block.fill(0);
    a_block[..r_bytes].copy_from_slice(r_slice);
    route.plan.forward_bytes_scratch(a_block, wide, ntt_scratch);
    ops::mul_elementwise_into::<QuadMersenne31>(&mut products[..block], a_block, b_hat);
    route
        .plan
        .inverse_bytes_scratch(&mut products[..block], wide, ntt_scratch);

    for degree in 0..high_len {
        let source = degree * wide;
        let wide_val = QuadMersenne31::decode(&products[source..source + wide]);
        let [real, imaginary] = wide_val.to_components();
        debug_assert!(
            imaginary.is_zero(),
            "embedded fused Newton correction lies in the base field"
        );
        let destination = &mut out_corr[degree * Mersenne31::BYTES..][..Mersenne31::BYTES];
        Mersenne31::encode(destination, real);
    }
}

/// Smallest full-product coefficient count at which `Auto` may enter a
/// transform plan for `F` at `batch` lanes, or `usize::MAX` if never.
#[cfg(feature = "fft")]
pub(crate) fn auto_min_transform_full_size<F: PolynomialField>(batch: usize) -> usize {
    match route_of::<F>() {
        Route::Afft => {
            if F::ORDER <= 256 {
                usize::MAX
            } else {
                crate::cost::product_crossover(
                    crate::cost::BackendClass::detect::<F>().is_scalar(),
                    F::BYTES,
                    batch,
                )
            }
        }
        Route::Ntt => crate::cost::ntt_prepared_product_crossover(batch)
            .saturating_mul(2)
            .saturating_sub(1),
        Route::Embedded => crate::cost::ntt_prepared_product_crossover_embedded(batch)
            .saturating_mul(2)
            .saturating_sub(1),
        Route::None => usize::MAX,
    }
}

#[cfg(not(feature = "fft"))]
#[allow(clippy::extra_unused_type_parameters)]
pub(crate) fn auto_min_transform_full_size<F: PolynomialField>(_batch: usize) -> usize {
    usize::MAX
}

/// The measured Auto rule: binary fields keep their AFFT crossovers;
/// Goldilocks and `QuadMersenne31` select the NTT by shorter operand and batch
/// width, Mersenne31 selects its embedded route by the embedded crossovers.
/// Fields without a transform route stay on Karatsuba.
#[cfg(feature = "fft")]
pub(crate) fn auto_uses_transform<F: PolynomialField>(
    left_count: usize,
    right_count: usize,
    batch: usize,
    full: usize,
) -> bool {
    match route_of::<F>() {
        Route::Afft => {
            crate::cost::select_product(crate::cost::ProductCostKey {
                left_coefficients: left_count,
                right_coefficients: right_count,
                output_coefficients: full,
                batch,
                elem_bytes: F::BYTES,
                field_order: F::ORDER,
                backend: crate::cost::BackendClass::detect::<F>(),
            }) == crate::cost::ProductBackend::Afft
        }
        Route::Ntt => {
            crate::cost::select_ntt_product(
                left_count,
                right_count,
                crate::cost::ntt_prepared_product_crossover(batch),
            ) == crate::cost::NttProductBackend::Ntt
        }
        Route::Embedded => {
            crate::cost::select_ntt_product(
                left_count,
                right_count,
                crate::cost::ntt_prepared_product_crossover_embedded(batch),
            ) == crate::cost::NttProductBackend::Ntt
        }
        Route::None => false,
    }
}

/// Return a one-shot automatic NTT product for the public ring API.
///
/// The result is present when the field is `Goldilocks`,
/// `QuadMersenne31`, or Mersenne31 (embedded in `QuadMersenne31`), the
/// shorter operand reaches the field's one-shot crossover, a transform plan
/// is available, and the engine accepts the internally generated buffers.
/// Every other case leaves route selection to the caller.
#[cfg_attr(not(feature = "fft"), allow(clippy::extra_unused_type_parameters))]
pub(crate) fn oneshot_ntt_product<F: FieldBuffer>(
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
) -> Option<Vec<u8>> {
    #[cfg(feature = "fft")]
    {
        if left_count == 0 || right_count == 0 {
            return None;
        }
        if TypeId::of::<F>() == TypeId::of::<Goldilocks>() {
            if crate::cost::select_ntt_product(
                left_count,
                right_count,
                crate::cost::NTT_ONESHOT_PRODUCT_CROSSOVER,
            ) != crate::cost::NttProductBackend::Ntt
            {
                return None;
            }
            return oneshot_ntt_convolve::<Goldilocks>(left, left_count, right, right_count);
        }
        if TypeId::of::<F>() == TypeId::of::<QuadMersenne31>() {
            if crate::cost::select_ntt_product(
                left_count,
                right_count,
                crate::cost::NTT_ONESHOT_QM31_CROSSOVER,
            ) != crate::cost::NttProductBackend::Ntt
            {
                return None;
            }
            return oneshot_ntt_convolve::<QuadMersenne31>(left, left_count, right, right_count);
        }
        if TypeId::of::<F>() == TypeId::of::<Mersenne31>() {
            if crate::cost::select_ntt_product(
                left_count,
                right_count,
                crate::cost::NTT_ONESHOT_EMBEDDED_CROSSOVER,
            ) != crate::cost::NttProductBackend::Ntt
            {
                return None;
            }
            return mersenne31_oneshot_convolve(left, left_count, right, right_count);
        }
        None
    }
    #[cfg(not(feature = "fft"))]
    {
        let _ = (left, left_count, right, right_count);
        None
    }
}

/// Allocate a zeroed one-shot work buffer, or `None` on overflow or
/// reservation failure.
#[cfg(feature = "fft")]
fn oneshot_buffer(bytes: usize) -> Option<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(bytes).ok()?;
    buffer.resize(bytes, 0);
    Some(buffer)
}

/// Run the field's NTT engine once over freshly allocated work buffers.
#[cfg(feature = "fft")]
fn oneshot_ntt_convolve<F: FieldBuffer + fgf::HasGenerator>(
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
) -> Option<Vec<u8>> {
    let full = left_count.checked_add(right_count)?.checked_sub(1)?;
    let size = full.checked_next_power_of_two()?;
    let mut route = NttRoute::<F>::new(size, 1)?;
    let (operands_bytes, products_bytes, _) = work_bytes::<F>(size, 1);
    let output_bytes = checked_product("polynomial product coefficients", full, F::BYTES);
    let mut operands = oneshot_buffer(operands_bytes)?;
    let mut products = oneshot_buffer(products_bytes)?;
    let mut output = oneshot_buffer(output_bytes)?;
    ntt_rows_convolve::<F>(
        left,
        left_count,
        right,
        right_count,
        1,
        full,
        &mut route,
        &mut operands,
        &mut products,
        &mut output,
    );
    Some(output)
}

/// Run the embedded Mersenne31 route once over freshly allocated work
/// buffers. The convolution stays in the prime-subfield image, so the
/// real component is the base-field result.
#[cfg(feature = "fft")]
fn mersenne31_oneshot_convolve(
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
) -> Option<Vec<u8>> {
    let full = left_count.checked_add(right_count)?.checked_sub(1)?;
    let size = full.checked_next_power_of_two()?;
    let Some(RoutePlan::Embedded { mut ntt, map }) = build_plan::<Mersenne31>(full, 1) else {
        return None;
    };
    let (operands_bytes, products_bytes, _) = work_bytes::<Mersenne31>(size, 1);
    let output_bytes = checked_product("polynomial product coefficients", full, Mersenne31::BYTES);
    let mut operands = oneshot_buffer(operands_bytes)?;
    let mut products = oneshot_buffer(products_bytes)?;
    let mut output = oneshot_buffer(output_bytes)?;
    embedded_transform_rows(
        left,
        left_count,
        right,
        right_count,
        1,
        full,
        &mut ntt,
        &map,
        &mut operands,
        &mut products,
        &mut output,
    );
    Some(output)
}
#[cfg(not(feature = "fft"))]
// The type parameter is unused here but keeps the call sites uniform with
// the `fft` twin above.
#[allow(clippy::extra_unused_type_parameters)]
pub(crate) fn auto_uses_transform<F: PolynomialField>(
    _left_count: usize,
    _right_count: usize,
    _batch: usize,
    _full: usize,
) -> bool {
    false
}

/// Gather lane `lane`'s coefficients into single-lane rows, canonicalized.
///
/// The raw lane copy is canonicalized in place before the packed multiply
/// kernels read it, so a noncanonical prime lane or a dirty binary padding
/// bit cannot change the result.
fn gather_lane<F: FieldBuffer>(
    rows: &[u8],
    count: usize,
    batch: usize,
    lane: usize,
    out: &mut [u8],
) {
    let gathered = &mut out[..count * F::BYTES];
    for degree in 0..count {
        let source = (degree * batch + lane) * F::BYTES;
        let destination = degree * F::BYTES;
        gathered[destination..destination + F::BYTES]
            .copy_from_slice(&rows[source..source + F::BYTES]);
    }
    ops::canonicalize_assign::<F>(gathered);
}

/// Copy lane `lane`'s first `count` coefficients into coefficient-major rows.
fn scatter_lane<F: FieldBuffer>(
    lanes: &[u8],
    count: usize,
    batch: usize,
    lane: usize,
    out: &mut [u8],
) {
    for degree in 0..count {
        let source = degree * F::BYTES;
        let destination = (degree * batch + lane) * F::BYTES;
        out[destination..destination + F::BYTES].copy_from_slice(&lanes[source..source + F::BYTES]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::Gf8D;
    #[cfg(not(feature = "fft"))]
    use fgf::FieldElem as _;

    #[test]
    fn transform_free_domain_needs_no_work_buffers() {
        assert_eq!(route_of::<Gf8D>(), Route::None);
        assert!(!admits_size::<Gf8D>(8));
        assert!(build_plan::<Gf8D>(8, 1).is_none());
        assert_eq!(work_bytes::<Gf8D>(8, 2), (0, 0, 0));
        let mut scratch = ConvolutionScratch::<Gf8D>::new(0, 0, 1).unwrap();
        scratch.prepare_transform_size(0, 1).unwrap();
    }

    #[test]
    fn gather_lane_canonicalizes_aliased_raw_lanes() {
        use crate::fields::Mersenne31;

        const P: u32 = 0x7FFF_FFFF;
        const BYTES: usize = 4;
        let batch = 3;
        // Two coefficient rows, three lanes: raw `p + k` aliases `k`.
        let raw_words = [[P, P + 5, P + 1], [2, P, 7]];
        let expected = [[0_u32, 2], [5, 0], [1, 7]];
        let mut raw = Vec::new();
        for row in raw_words {
            for word in row {
                raw.extend_from_slice(&word.to_le_bytes());
            }
        }
        let mut gathered = [0_u8; 2 * BYTES];
        for (lane, values) in expected.iter().enumerate() {
            gather_lane::<Mersenne31>(&raw, 2, batch, lane, &mut gathered);
            for (degree, word) in values.iter().enumerate() {
                let start = degree * BYTES;
                assert_eq!(
                    &gathered[start..start + BYTES],
                    &word.to_le_bytes(),
                    "lane {lane} degree {degree}"
                );
            }
        }
    }

    #[test]
    fn gather_lane_clears_binary_padding_bits() {
        use fgf::binary::Polynomial as BinaryModulus;

        type PaddedGf12 = fgf::FiniteField<2, 12, BinaryModulus<0x1009>>;

        let batch = 2;
        let count = 3;
        // Every word carries dirty padding above bit 11; the gathered rows
        // must hold the clean degree-12 encodings.
        let clean = [[0x012_u16, 0x345], [0x0AB, 0x001], [0x0CD, 0x0EF]];
        let mut raw = Vec::new();
        for row in clean {
            for word in row {
                raw.extend_from_slice(&(word | 0xF000).to_le_bytes());
            }
        }
        let mut gathered = [0_u8; 3 * <PaddedGf12 as FieldBuffer>::BYTES];
        for lane in 0..batch {
            gather_lane::<PaddedGf12>(&raw, count, batch, lane, &mut gathered);
            for (degree, row) in clean.iter().enumerate() {
                let start = degree * <PaddedGf12 as FieldBuffer>::BYTES;
                assert_eq!(
                    &gathered[start..start + <PaddedGf12 as FieldBuffer>::BYTES],
                    &row[lane].to_le_bytes(),
                    "lane {lane} degree {degree}"
                );
            }
        }
    }

    fn splitmix_packed<F: FieldBuffer>(count: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut out = Vec::with_capacity(count * F::BYTES);
        let mut raw = alloc::vec![0_u8; F::BYTES];
        for _ in 0..count {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let word = (z ^ (z >> 31)).to_le_bytes();
            raw.copy_from_slice(&word[..F::BYTES]);
            let start = out.len();
            out.resize(start + F::BYTES, 0);
            F::encode(&mut out[start..], F::decode(&raw));
        }
        out
    }

    fn naive_broadcast_oracle<F: FieldBuffer>(
        left: &[u8],
        left_count: usize,
        scalar_right: &[u8],
        right_count: usize,
        batch: usize,
        precision: usize,
    ) -> Vec<u8> {
        let row_bytes = batch * F::BYTES;
        let out_rows = (left_count + right_count - 1).min(precision);
        let mut out = alloc::vec![0_u8; out_rows * row_bytes];
        for lane in 0..batch {
            for i in 0..left_count.min(precision) {
                let a = F::decode(&left[(i * batch + lane) * F::BYTES..][..F::BYTES]);
                for j in 0..right_count.min(precision - i) {
                    let b = F::decode(&scalar_right[j * F::BYTES..][..F::BYTES]);
                    let off = ((i + j) * batch + lane) * F::BYTES;
                    let cur = F::decode(&out[off..off + F::BYTES]);
                    F::encode(&mut out[off..off + F::BYTES], cur.add(a.mul(b)));
                }
            }
        }
        out
    }

    #[test]
    fn multiply_rows_broadcast_matches_oracle_across_routes() {
        fn check<F: PolynomialField>(
            left_count: usize,
            right_count: usize,
            batch: usize,
            precision: usize,
        ) {
            let left = splitmix_packed::<F>(left_count * batch, 0x9100);
            let scalar = splitmix_packed::<F>(right_count, 0x9200);
            let expected = naive_broadcast_oracle::<F>(
                &left,
                left_count,
                &scalar,
                right_count,
                batch,
                precision,
            );
            let out_rows = (left_count + right_count - 1).min(precision);
            let mut got = alloc::vec![0xAA_u8; out_rows * batch * F::BYTES];
            let mut scratch = ConvolutionScratch::<F>::new(left_count, right_count, batch).unwrap();
            multiply_rows_broadcast_into::<F>(
                &mut got,
                &left,
                left_count,
                &scalar,
                right_count,
                batch,
                precision,
                &mut scratch,
            )
            .unwrap();
            assert_eq!(
                got,
                expected,
                "{} {left_count}x{right_count} b={batch} p={precision}",
                F::NAME
            );
        }

        for &(l, r, p) in &[(17, 13, 29), (33, 25, 25), (300, 300, 300)] {
            for &batch in &[1_usize, 2, 4, 16] {
                check::<crate::fields::Gf8B>(l, r, batch, p);
                check::<crate::fields::Mersenne31>(l, r, batch, p);
                #[cfg(feature = "fft")]
                {
                    check::<crate::fields::Gf16>(l, r, batch, p);
                    check::<crate::fields::Goldilocks>(l, r, batch, p);
                    check::<crate::fields::QuadMersenne31>(l, r, batch, p);
                }
            }
        }
    }

    #[cfg(feature = "fft")]
    #[test]
    fn cyclic_ntt_remainder_covers_monic_fold_and_sub_power_degrees() {
        fn check<F: PolynomialField>(modulus_degree: usize, length: usize, batch: usize) {
            let row_bytes = batch * F::BYTES;
            let mut modulus = splitmix_packed::<F>(modulus_degree + 1, 0xA100);
            F::encode(&mut modulus[modulus_degree * F::BYTES..], Elem::<F>::ONE);
            let q_len = length - modulus_degree;
            let quotient = splitmix_packed::<F>(q_len * batch, 0xA200);
            let dividend = splitmix_packed::<F>(length * batch, 0xA300);
            let mut expected = dividend[..modulus_degree * row_bytes].to_vec();
            let mut prod = alloc::vec![0_u8; modulus_degree * row_bytes];
            schoolbook_broadcast_low_into::<F>(
                &mut prod,
                &quotient,
                q_len,
                &modulus,
                modulus_degree + 1,
                batch,
                modulus_degree,
            );
            ops::sub_assign::<F>(&mut expected, &prod);
            // Adjust expected high wrap terms: since `dividend` is random
            // rather than `q * m + r`, compare directly against the exact
            // cyclic identity `(dividend - q * m) mod (X^N - 1)`.
            let n = modulus_degree.next_power_of_two();
            let mut cyclic_expected = alloc::vec![0_u8; modulus_degree * row_bytes];
            let full_prod = naive_broadcast_oracle::<F>(
                &quotient,
                q_len,
                &modulus,
                modulus_degree + 1,
                batch,
                length,
            );
            for d in 0..modulus_degree {
                for lane in 0..batch {
                    let off = (d * batch + lane) * F::BYTES;
                    let mut val = F::decode(&dividend[off..off + F::BYTES]);
                    if d + n < length {
                        let hi = ((d + n) * batch + lane) * F::BYTES;
                        val = val.add(F::decode(&dividend[hi..hi + F::BYTES]));
                    }
                    val = val.sub(F::decode(&full_prod[off..off + F::BYTES]));
                    if d + n < length {
                        let hi = ((d + n) * batch + lane) * F::BYTES;
                        val = val.sub(F::decode(&full_prod[hi..hi + F::BYTES]));
                    }
                    F::encode(&mut cyclic_expected[off..off + F::BYTES], val);
                }
            }

            let mut scratch = ConvolutionScratch::<F>::new_for_auto(
                modulus_degree + 1,
                modulus_degree + 1,
                batch,
            )
            .unwrap();
            let mut got = alloc::vec![0x55_u8; modulus_degree * row_bytes];
            let expected_cyclic =
                auto_uses_transform::<F>(q_len, modulus_degree + 1, batch, q_len + modulus_degree);
            let ran_cyclic = try_cyclic_ntt_remainder_into::<F>(
                &mut got,
                &dividend,
                length,
                &quotient,
                q_len,
                &modulus,
                modulus_degree,
                batch,
                &mut scratch,
            );
            assert_eq!(
                ran_cyclic,
                expected_cyclic,
                "cyclic NTT gate mismatch for {} m={modulus_degree} L={length} b={batch}",
                F::NAME
            );
            if ran_cyclic {
                assert_eq!(
                    got,
                    cyclic_expected,
                    "{} m={modulus_degree} L={length} b={batch}",
                    F::NAME
                );
            }
        }

        for &(m, len) in &[(256, 512), (256, 420), (300, 600), (300, 560)] {
            check::<Goldilocks>(m, len, 1);
            check::<Goldilocks>(m, len, 4);
            check::<QuadMersenne31>(m, len, 1);
            check::<QuadMersenne31>(m, len, 2);
        }
        for &(m, len) in &[(1024, 2048), (1024, 1700), (1100, 2200)] {
            check::<Mersenne31>(m, len, 1);
            check::<Mersenne31>(m, len, 4);
        }
    }

    #[test]
    fn batched_schoolbook_matches_oracle_including_noncanonical_prime_aliases() {
        const P: u32 = 0x7FFF_FFFF;
        fn check<F: PolynomialField>(count: usize, batch: usize) {
            let left = splitmix_packed::<F>(count * batch, 0xB100);
            let right = splitmix_packed::<F>(count * batch, 0xB200);
            let full = 2 * count - 1;
            let mut scratch = ConvolutionScratch::<F>::new(count, count, batch).unwrap();
            let mut out_auto = alloc::vec![0_u8; full * batch * F::BYTES];
            let mut out_sb = alloc::vec![0_u8; full * batch * F::BYTES];
            multiply_rows_into::<F>(
                &mut out_auto,
                &left,
                count,
                &right,
                count,
                batch,
                full,
                &mut scratch,
            )
            .unwrap();
            for lane in 0..batch {
                gather_lane::<F>(&left, count, batch, lane, &mut scratch.lane_left);
                gather_lane::<F>(&right, count, batch, lane, &mut scratch.lane_right);
                schoolbook_low_into::<F>(
                    &mut scratch.lane_product[..full * F::BYTES],
                    &scratch.lane_left[..count * F::BYTES],
                    &scratch.lane_right[..count * F::BYTES],
                    full,
                );
                scatter_lane::<F>(&scratch.lane_product, full, batch, lane, &mut out_sb);
            }
            assert_eq!(out_auto, out_sb, "{} count={count} batch={batch}", F::NAME);
        }

        for &(count, batch) in &[(8, 32), (16, 16), (16, 64), (32, 32)] {
            check::<crate::fields::Gf8B>(count, batch);
            check::<crate::fields::Mersenne31>(count, batch);
            #[cfg(feature = "fft")]
            {
                check::<crate::fields::Gf16>(count, batch);
                check::<crate::fields::Goldilocks>(count, batch);
                check::<crate::fields::QuadMersenne31>(count, batch);
            }
        }

        // Noncanonical Mersenne31 words (p and p + k) in batched schoolbook.
        let count = 8;
        let batch = 16;
        let mut raw_left = Vec::with_capacity(count * batch * 4);
        let mut raw_right = Vec::with_capacity(count * batch * 4);
        let mut clean_left = Vec::with_capacity(count * batch * 4);
        let mut clean_right = Vec::with_capacity(count * batch * 4);
        for d in 0..count {
            for l in 0..batch {
                let v = ((d * batch + l) as u32) % 97;
                raw_left.extend_from_slice(&v.wrapping_add(P).to_le_bytes());
                clean_left.extend_from_slice(&v.to_le_bytes());
                let w = ((d * 13 + l * 7) as u32) % 89;
                raw_right.extend_from_slice(&w.wrapping_add(P).to_le_bytes());
                clean_right.extend_from_slice(&w.to_le_bytes());
            }
        }
        let full = 2 * count - 1;
        let mut scratch =
            ConvolutionScratch::<crate::fields::Mersenne31>::new(count, count, batch).unwrap();
        let mut out_raw = alloc::vec![0_u8; full * batch * 4];
        let mut out_clean = alloc::vec![0_u8; full * batch * 4];
        multiply_rows_into::<crate::fields::Mersenne31>(
            &mut out_raw,
            &raw_left,
            count,
            &raw_right,
            count,
            batch,
            full,
            &mut scratch,
        )
        .unwrap();
        multiply_rows_into::<crate::fields::Mersenne31>(
            &mut out_clean,
            &clean_left,
            count,
            &clean_right,
            count,
            batch,
            full,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(out_raw, out_clean);
    }

    #[test]
    fn has_simd_mul_elementwise_excludes_wide_towers_and_padded_fields() {
        use fgf::binary::Polynomial as BinaryModulus;
        type PaddedGf12 = fgf::FiniteField<2, 12, BinaryModulus<0x1009>>;
        assert!(!has_simd_mul_elementwise::<PaddedGf12>());
        #[cfg(feature = "fft")]
        {
            assert!(!has_simd_mul_elementwise::<Gf32>());
            assert!(!has_simd_mul_elementwise::<Gf64>());
            assert!(!has_simd_mul_elementwise::<FanPaar8>());
            assert!(!has_simd_mul_elementwise::<FanPaar16>());
            assert!(!has_simd_mul_elementwise::<FanPaar32>());
            assert!(!has_simd_mul_elementwise::<FanPaar64>());
        }
    }

    #[test]
    fn multiply_rows_karatsuba_multilane_truncated_matches_oracle() {
        type Gl = fgf::prime::Goldilocks;
        let size = 160;
        let batch = 2;
        let precision = 160;
        let left = splitmix_packed::<Gl>(size * batch, 0xC100);
        let right = splitmix_packed::<Gl>(size * batch, 0xC200);
        let mut scratch = ConvolutionScratch::<Gl>::new(size, size, batch).unwrap();
        let mut got = alloc::vec![0xAA_u8; precision * batch * Gl::BYTES];
        multiply_rows_route(
            &left,
            size,
            &right,
            size,
            batch,
            precision,
            RouteSelection::Karatsuba,
            &mut scratch,
            &mut got,
        )
        .unwrap();

        let mut expected = alloc::vec![0_u8; precision * batch * Gl::BYTES];
        for lane in 0..batch {
            gather_lane::<Gl>(&left, size, batch, lane, &mut scratch.lane_left);
            gather_lane::<Gl>(&right, size, batch, lane, &mut scratch.lane_right);
            schoolbook_low_into::<Gl>(
                &mut scratch.lane_product[..precision * Gl::BYTES],
                &scratch.lane_left[..size * Gl::BYTES],
                &scratch.lane_right[..size * Gl::BYTES],
                precision,
            );
            scatter_lane::<Gl>(&scratch.lane_product, precision, batch, lane, &mut expected);
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn multiply_rows_broadcast_covers_karatsuba_and_l1_cap_fallback() {
        type Gl = fgf::prime::Goldilocks;

        // Non-truncated direct broadcast Karatsuba (`precision == eff_full`).
        let size = 64;
        let batch = 2;
        let full = 2 * size - 1;
        let left = splitmix_packed::<Gl>(size * batch, 0xD100);
        let scalar = splitmix_packed::<Gl>(size, 0xD200);
        let expected_full = naive_broadcast_oracle::<Gl>(&left, size, &scalar, size, batch, full);
        let mut scratch = ConvolutionScratch::<Gl>::new(size, size, batch).unwrap();
        let mut got = alloc::vec![0xAA_u8; full * batch * Gl::BYTES];
        multiply_rows_broadcast_into::<Gl>(
            &mut got,
            &left,
            size,
            &scalar,
            size,
            batch,
            full,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(got, expected_full);

        // Scratch above the broadcast L1 cap leaves `broadcast_max_coeffs == 0`.
        let large_scratch = ConvolutionScratch::<crate::fields::Gf8B>::new(1024, 1024, 40).unwrap();
        assert_eq!(large_scratch.broadcast_max_coeffs, 0);

        // Above-L1-cap per-lane fallback for both truncated and full products.
        let fb_size = 128;
        let fb_full = 2 * fb_size - 1;
        let fb_left = splitmix_packed::<Gl>(fb_size * batch, 0xD300);
        let fb_scalar = splitmix_packed::<Gl>(fb_size, 0xD400);
        let mut fb_scratch = ConvolutionScratch::<Gl>::new(fb_size, fb_size, batch).unwrap();
        fb_scratch.broadcast_max_coeffs = 0;

        for &precision in &[fb_size, fb_full] {
            let expected = naive_broadcast_oracle::<Gl>(
                &fb_left, fb_size, &fb_scalar, fb_size, batch, precision,
            );
            let mut out = alloc::vec![0xBB_u8; precision * batch * Gl::BYTES];
            multiply_rows_broadcast_into::<Gl>(
                &mut out,
                &fb_left,
                fb_size,
                &fb_scalar,
                fb_size,
                batch,
                precision,
                &mut fb_scratch,
            )
            .unwrap();
            assert_eq!(out, expected, "fallback precision={precision}");
        }
    }

    #[cfg(feature = "fft")]
    #[test]
    fn multiply_rows_broadcast_lazily_prepares_missing_plan() {
        let size = 256;
        let batch = 4;
        let precision = 256;
        let left = splitmix_packed::<Goldilocks>(size * batch, 0xD500);
        let scalar = splitmix_packed::<Goldilocks>(size, 0xD600);
        let expected =
            naive_broadcast_oracle::<Goldilocks>(&left, size, &scalar, size, batch, precision);
        let mut scratch =
            ConvolutionScratch::<Goldilocks>::new_for_auto(size, size, batch).unwrap();
        scratch.plans.clear();
        let mut got = alloc::vec![0xCC_u8; precision * batch * Goldilocks::BYTES];
        multiply_rows_broadcast_into::<Goldilocks>(
            &mut got,
            &left,
            size,
            &scalar,
            size,
            batch,
            precision,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(got, expected);
        assert!(!scratch.plans.is_empty());
    }

    #[cfg(feature = "fft")]
    #[test]
    fn transform_rows_broadcast_covers_all_afft_arms() {
        fn check<F: PolynomialField>() {
            let left_count = 4;
            let right_count = 4;
            let batch = 2;
            let precision = 7;
            let transform_size = transform_size_of(precision);
            let left = splitmix_packed::<F>(left_count * batch, 0xE100);
            let scalar = splitmix_packed::<F>(right_count, 0xE200);
            let expected = naive_broadcast_oracle::<F>(
                &left,
                left_count,
                &scalar,
                right_count,
                batch,
                precision,
            );
            let mut plan = build_plan::<F>(precision, batch).expect("AFFT plan");
            let (op_bytes, prod_bytes, conv_bytes) = work_bytes::<F>(transform_size, batch);
            let mut operands = alloc::vec![0_u8; op_bytes];
            let mut products = alloc::vec![0_u8; prod_bytes];
            let mut conversion = alloc::vec![0_u8; conv_bytes];
            let mut output = alloc::vec![0x55_u8; precision * batch * F::BYTES];
            transform_rows_broadcast(TransformRows {
                left: &left,
                left_count,
                right: &scalar,
                right_count,
                batch,
                precision,
                plan: &mut plan,
                operands: &mut operands,
                products: &mut products,
                conversion: &mut conversion,
                output: &mut output,
            });
            assert_eq!(output, expected, "{}", F::NAME);
        }

        check::<Gf8B>();
        check::<FanPaar8>();
        check::<FanPaar16>();
        check::<FanPaar32>();
        check::<FanPaar64>();
    }

    #[cfg(feature = "fft")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn ntt_remainder_and_newton_step_edge_returns_and_zero_residual() {
        let mut gl_scratch = ConvolutionScratch::<Goldilocks>::new_for_auto(512, 512, 1).unwrap();
        let mut dst = alloc::vec![0xAA_u8; 512 * Goldilocks::BYTES];
        let dummy = alloc::vec![0_u8; 512 * Goldilocks::BYTES];

        // Edge-return guards for `try_cyclic_ntt_remainder_into`.
        assert!(!try_cyclic_ntt_remainder_into::<Goldilocks>(
            &mut dst,
            &dummy,
            0,
            &dummy,
            1,
            &dummy,
            0,
            1,
            &mut gl_scratch,
        ));
        assert!(!try_cyclic_ntt_remainder_into::<Goldilocks>(
            &mut dst,
            &dummy,
            256,
            &dummy,
            0,
            &dummy,
            256,
            1,
            &mut gl_scratch,
        ));
        assert!(!try_cyclic_ntt_remainder_into::<Goldilocks>(
            &mut dst,
            &dummy,
            513,
            &dummy,
            256,
            &dummy,
            256,
            1,
            &mut gl_scratch,
        ));
        assert!(!try_cyclic_ntt_remainder_into::<Goldilocks>(
            &mut dst,
            &dummy,
            300,
            &dummy,
            256,
            &dummy,
            256,
            0,
            &mut gl_scratch,
        ));
        assert!(!try_cyclic_ntt_remainder_into::<Goldilocks>(
            &mut dst,
            &dummy,
            300,
            &dummy,
            257,
            &dummy,
            256,
            1,
            &mut gl_scratch,
        ));
        assert!(!try_cyclic_ntt_remainder_into::<Goldilocks>(
            &mut dst,
            &dummy,
            32,
            &dummy,
            16,
            &dummy,
            16,
            1,
            &mut gl_scratch,
        ));
        let mut gf8_scratch = ConvolutionScratch::<Gf8B>::new(256, 256, 1).unwrap();
        assert!(!try_cyclic_ntt_remainder_into::<Gf8B>(
            &mut dst,
            &dummy,
            300,
            &dummy,
            256,
            &dummy,
            256,
            1,
            &mut gf8_scratch,
        ));
        gl_scratch.plans.clear();
        assert!(!try_cyclic_ntt_remainder_into::<Goldilocks>(
            &mut dst,
            &dummy,
            512,
            &dummy,
            256,
            &dummy,
            256,
            1,
            &mut gl_scratch,
        ));

        // Edge-return guards for `try_newton_step_ntt_into`.
        assert!(!try_newton_step_ntt_into::<Gf8B>(
            &mut dst,
            &dummy,
            256,
            &dummy,
            256,
            256,
            512,
            &mut gf8_scratch,
        ));
        assert!(!try_newton_step_ntt_into::<Goldilocks>(
            &mut dst,
            &dummy,
            0,
            &dummy,
            256,
            256,
            512,
            &mut gl_scratch,
        ));
        assert!(!try_newton_step_ntt_into::<Goldilocks>(
            &mut dst,
            &dummy,
            256,
            &dummy,
            0,
            256,
            512,
            &mut gl_scratch,
        ));
        assert!(!try_newton_step_ntt_into::<Goldilocks>(
            &mut dst,
            &dummy,
            256,
            &dummy,
            256,
            256,
            256,
            &mut gl_scratch,
        ));
        assert!(!try_newton_step_ntt_into::<Goldilocks>(
            &mut dst,
            &dummy,
            256,
            &dummy,
            256,
            256,
            513,
            &mut gl_scratch,
        ));
        assert!(!try_newton_step_ntt_into::<Goldilocks>(
            &mut dst,
            &dummy,
            16,
            &dummy,
            16,
            16,
            32,
            &mut gl_scratch,
        ));
        assert!(!try_newton_step_ntt_into::<Goldilocks>(
            &mut dst,
            &dummy,
            256,
            &dummy,
            256,
            256,
            512,
            &mut gl_scratch,
        ));

        // Zero-residual `r == 0` in `ntt_fused_newton_step` (Goldilocks).
        let mut gl_scratch = ConvolutionScratch::<Goldilocks>::new_for_auto(512, 512, 1).unwrap();
        let mut one_gl = alloc::vec![0_u8; 256 * Goldilocks::BYTES];
        Goldilocks::encode(&mut one_gl[..Goldilocks::BYTES], Elem::<Goldilocks>::ONE);
        let mut corr_gl = alloc::vec![0xAA_u8; 256 * Goldilocks::BYTES];
        assert!(try_newton_step_ntt_into::<Goldilocks>(
            &mut corr_gl,
            &one_gl,
            256,
            &one_gl,
            256,
            256,
            512,
            &mut gl_scratch,
        ));
        assert!(corr_gl.iter().all(|&b| b == 0));

        // Zero-residual `r == 0` in `embedded_fused_newton_step` (Mersenne31).
        let mut m31_scratch =
            ConvolutionScratch::<Mersenne31>::new_for_auto(2048, 2048, 1).unwrap();
        let mut one_m31 = alloc::vec![0_u8; 1024 * Mersenne31::BYTES];
        Mersenne31::encode(&mut one_m31[..Mersenne31::BYTES], Elem::<Mersenne31>::ONE);
        let mut corr_m31 = alloc::vec![0xAA_u8; 1024 * Mersenne31::BYTES];
        assert!(try_newton_step_ntt_into::<Mersenne31>(
            &mut corr_m31,
            &one_m31,
            1024,
            &one_m31,
            1024,
            1024,
            2048,
            &mut m31_scratch,
        ));
        assert!(corr_m31.iter().all(|&b| b == 0));
    }

    #[test]
    fn batched_schoolbook_skips_zero_rows_and_empty_broadcast_and_oneshot() {
        type Gl = fgf::prime::Goldilocks;
        type M31 = crate::fields::Mersenne31;
        let batch = 32;
        let count = 4;
        let full = 2 * count - 1;
        let mut left = splitmix_packed::<M31>(count * batch, 0xF100);
        let mut right = splitmix_packed::<M31>(count * batch, 0xF200);
        left[batch * M31::BYTES..2 * batch * M31::BYTES].fill(0);
        right[2 * batch * M31::BYTES..3 * batch * M31::BYTES].fill(0);
        let mut scratch = ConvolutionScratch::<M31>::new(count, count, batch).unwrap();
        let mut out = alloc::vec![0xAA_u8; full * batch * M31::BYTES];
        let mut row_tmp = alloc::vec![0_u8; batch * M31::BYTES];
        schoolbook_batched_low_into::<M31>(
            &mut out,
            &left,
            count,
            &right,
            count,
            batch,
            full,
            &mut row_tmp,
        );
        let mut expected = alloc::vec![0_u8; full * batch * M31::BYTES];
        for lane in 0..batch {
            gather_lane::<M31>(&left, count, batch, lane, &mut scratch.lane_left);
            gather_lane::<M31>(&right, count, batch, lane, &mut scratch.lane_right);
            schoolbook_low_into::<M31>(
                &mut scratch.lane_product[..full * M31::BYTES],
                &scratch.lane_left[..count * M31::BYTES],
                &scratch.lane_right[..count * M31::BYTES],
                full,
            );
            scatter_lane::<M31>(&scratch.lane_product, full, batch, lane, &mut expected);
        }
        assert_eq!(out, expected);

        // Empty broadcast geometries (`precision == 0` and `batch == 0`).
        let mut gl_scratch = ConvolutionScratch::<Gl>::new(4, 4, 2).unwrap();
        multiply_rows_broadcast_into::<Gl>(&mut [], &[], 0, &[], 0, 2, 0, &mut gl_scratch).unwrap();
        multiply_rows_broadcast_into::<Gl>(&mut [], &[], 0, &[], 0, 0, 4, &mut gl_scratch).unwrap();

        // Empty one-shot NTT product returns `None`.
        assert!(oneshot_ntt_product::<Gl>(&[], 0, &[], 0).is_none());
    }

    #[cfg(feature = "fft")]
    #[test]
    fn small_binary_truncated_uses_full_schoolbook_fast_path() {
        let mut s_gf8_1 = ConvolutionScratch::<Gf8B>::new(64, 64, 1).unwrap();
        let left8 = splitmix_packed::<Gf8B>(64, 0xA101);
        let right8 = splitmix_packed::<Gf8B>(64, 0xA202);
        let mut out8 = alloc::vec![0xAA_u8; 64 * Gf8B::BYTES];
        multiply_rows_into::<Gf8B>(&mut out8, &left8, 64, &right8, 64, 1, 64, &mut s_gf8_1)
            .unwrap();
        let mut exp8 = alloc::vec![0_u8; 64 * Gf8B::BYTES];
        schoolbook_low_into::<Gf8B>(&mut exp8, &left8, &right8, 64);
        assert_eq!(out8, exp8);

        let batch = 4;
        let mut s_gf16_b = ConvolutionScratch::<Gf16>::new(63, 64, batch).unwrap();
        let mut left16 = splitmix_packed::<Gf16>(63 * batch, 0xB101);
        let mut right16 = splitmix_packed::<Gf16>(64 * batch, 0xB202);
        left16[..batch * Gf16::BYTES].fill(0);
        right16[batch * Gf16::BYTES..2 * batch * Gf16::BYTES].fill(0);
        let mut out16 = alloc::vec![0xAA_u8; 63 * batch * Gf16::BYTES];
        multiply_rows_into::<Gf16>(
            &mut out16,
            &left16,
            63,
            &right16,
            64,
            batch,
            63,
            &mut s_gf16_b,
        )
        .unwrap();
        let mut exp16 = alloc::vec![0_u8; 63 * batch * Gf16::BYTES];
        for lane in 0..batch {
            gather_lane::<Gf16>(&left16, 63, batch, lane, &mut s_gf16_b.lane_left);
            gather_lane::<Gf16>(&right16, 64, batch, lane, &mut s_gf16_b.lane_right);
            schoolbook_low_into::<Gf16>(
                &mut s_gf16_b.lane_product[..63 * Gf16::BYTES],
                &s_gf16_b.lane_left[..63 * Gf16::BYTES],
                &s_gf16_b.lane_right[..64 * Gf16::BYTES],
                63,
            );
            scatter_lane::<Gf16>(&s_gf16_b.lane_product, 63, batch, lane, &mut exp16);
        }
        assert_eq!(out16, exp16);

        schoolbook_into::<Gf8B>(&mut [], &[], &left8[..Gf8B::BYTES]);
    }
}
