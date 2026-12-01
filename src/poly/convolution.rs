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
//!   `QuadMersenne31` by restricting to the real component with a zero
//!   imaginary component, because its own multiplicative group admits no
//!   useful radix-two transform.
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

use crate::error::{ConfigError, ProductError};
use crate::fields::{
    FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf8B, Gf8D, Gf16, Gf32, Gf64, Goldilocks,
    Mersenne31, QuadMersenne31,
};
#[cfg(feature = "fft")]
use crate::geometry::MAX_VEC_BYTES;
use crate::geometry::checked_product;

use super::karatsuba::{KARATSUBA_CROSSOVER, KaratsubaScratch, karatsuba_into, schoolbook_into};

#[cfg(feature = "fft")]
use {
    super::afft::afft_rows_convolve,
    butterfly_fft::ntt::{NttPlan, NttScratch},
    butterfly_fft::transform::TransformPlan,
    core::any::TypeId,
    fgf::{Elem, FieldElem},
};

/// A field whose polynomials the prepared product engine serves.
///
/// Sealed: the implementor set is exactly `fgf`'s packed byte-lane fields.
/// Bit-packed GF(2) is deliberately absent — this is a byte-lane engine.
/// Existing generic polynomial APIs keep their `FieldBuffer` bounds.
//
// The private supertrait seals the route surface, exactly as in `fgf`.
#[allow(private_bounds)]
pub trait PolynomialField: FieldBuffer + private::Sealed + ConvolutionDomain {}
impl<F> PolynomialField for F where F: FieldBuffer + private::Sealed + ConvolutionDomain {}

mod private {
    pub trait Sealed {}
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
/// Per-field convolution workspace and route operations.
///
/// Crate-private supertrait of [`PolynomialField`], mirroring `fgf`'s
/// kernel-dispatch pattern: generic code bounds on the public name and gets
/// the field's route through this trait without being able to name or
/// implement it.
pub(crate) trait ConvolutionDomain: FieldBuffer {
    /// A cached, cloneable transform plan (with its execution scratch, where
    /// the route needs one) for a single full-product size.
    type Plan: Clone;

    /// The route this field's prepared products take.
    #[cfg_attr(not(feature = "fft"), allow(dead_code))]
    const ROUTE: Route;

    /// Whether prepared `Auto` may take this field's NTT route.
    #[cfg_attr(not(feature = "fft"), allow(dead_code))]
    const AUTO_NTT: bool = false;

    /// Build the transform plan covering a full product of `full_size`
    /// coefficients over `batch` lanes, or `None` when the size is beyond
    /// this route.
    fn build_plan(full_size: usize, batch: usize) -> Option<Self::Plan>;

    /// Byte sizes of the shared work buffers for one transform size:
    /// `(operands, products, conversion)`.
    fn work_bytes(_: usize, _: usize) -> Result<(usize, usize, usize), ConfigError> {
        Ok((0, 0, 0))
    }

    /// Whether the additive transform admits `transform_size`, checked
    /// without constructing a plan. Sizes above the field's cap are "no
    /// route"; an admitted size has its work buffers validated before the
    /// plan is built.
    #[cfg_attr(not(feature = "fft"), allow(dead_code))]
    fn admits_size(_transform_size: usize) -> bool {
        false
    }

    /// Run the transform product over coefficient-major lane rows.
    ///
    /// All buffer lengths are pre-validated by the caller; `operands`,
    /// `products`, and `conversion` are at least as large as
    /// [`ConvolutionDomain::work_bytes`] reported for the plan's transform
    /// size. The plan is mutable because NTT routes keep their execution
    /// scratch inside it; its geometry is immutable.
    fn transform_rows(_rows: TransformRows<'_, Self::Plan>) -> Result<(), ProductError> {
        unreachable!("this field has no transform route")
    }
}

/// The plan type of a field with no transform route.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NoPlan<F> {
    _field: PhantomData<F>,
}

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
// Binary fields: the additive transform route.

#[cfg(feature = "fft")]
macro_rules! impl_afft_domain {
    ($($field:ty),+ $(,)?) => {$(
        impl private::Sealed for $field {}

        impl ConvolutionDomain for $field {
            type Plan = TransformPlan<$field>;

            const ROUTE: Route = Route::Afft;

            fn build_plan(full_size: usize, _batch: usize) -> Option<Self::Plan> {
                // The AFFT row copies below are byte-preserving, so they are
                // sound only when the storage width equals the field degree
                // and no padding bits can exist.
                const {
                    assert!(
                        <$field as FieldBuffer>::STORAGE_BITS
                            == <$field as fgf::Field>::DEGREE
                    );
                }
                // Sizes above `MAX_SIZE` are rejected before plan
                // construction.
                let size = full_size.checked_next_power_of_two()?;
                (size <= TransformPlan::<Self>::MAX_SIZE).then(|| TransformPlan::new(size))
            }

            fn work_bytes(
                transform_size: usize,
                batch: usize,
            ) -> Result<(usize, usize, usize), ConfigError> {
                let pair_bytes = checked_product("AFFT lane bytes", batch, Self::BYTES)?;
                let operand_row_bytes =
                    checked_product("AFFT operand row bytes", pair_bytes, 2)?;
                let operands =
                    checked_product("AFFT operand bytes", transform_size, operand_row_bytes)?;
                let products = checked_product("AFFT product bytes", transform_size, pair_bytes)?;
                let conversion = products;
                Ok((operands, products, conversion))
            }

            fn admits_size(transform_size: usize) -> bool {
                transform_size <= TransformPlan::<Self>::MAX_SIZE
            }

            fn transform_rows(rows: TransformRows<'_, Self::Plan>) -> Result<(), ProductError> {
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
                let pair_bytes = batch * Self::BYTES;
                operands.fill(0);
                for (rows, count, lane_offset) in
                    [(left, left_count, 0), (right, right_count, pair_bytes)]
                {
                    for degree in 0..count {
                        for lane in 0..batch {
                            let source = (degree * batch + lane) * Self::BYTES;
                            let destination =
                                degree * 2 * pair_bytes + lane_offset + lane * Self::BYTES;
                            operands[destination..destination + Self::BYTES]
                                .copy_from_slice(&rows[source..source + Self::BYTES]);
                        }
                    }
                }
                afft_rows_convolve::<Self>(plan, operands, products, conversion, pair_bytes);
                let out_rows = (left_count + right_count - 1).min(precision);
                let kept = out_rows * pair_bytes;
                output[..kept].copy_from_slice(&products[..kept]);
                Ok(())
            }
        }
    )+};
}

#[cfg(feature = "fft")]
impl_afft_domain!(
    Gf8B, Gf16, Gf32, Gf64, FanPaar8, FanPaar16, FanPaar32, FanPaar64
);

// ---------------------------------------------------------------------------
// Prime fields: the multiplicative transform route.

#[cfg(feature = "fft")]
macro_rules! impl_ntt_domain {
    ($($field:ty => $auto:expr),+ $(,)?) => {$(
        impl private::Sealed for $field {}

        impl ConvolutionDomain for $field {
            type Plan = NttRoute<$field>;

            const ROUTE: Route = Route::Ntt;

            const AUTO_NTT: bool = $auto;

            fn build_plan(full_size: usize, batch: usize) -> Option<Self::Plan> {
                // Pad to the FULL product size: padding to a truncation
                // length would wrap the high coefficients back into the
                // kept ones.
                let size = full_size.checked_next_power_of_two()?;
                NttRoute::new(size, batch)
            }

            fn admits_size(transform_size: usize) -> bool {
                transform_size <= NttPlan::<Self>::MAX_SIZE
            }

            fn work_bytes(
                transform_size: usize,
                batch: usize,
            ) -> Result<(usize, usize, usize), ConfigError> {
                let lane_bytes = checked_product("NTT lane bytes", batch, Self::BYTES)?;
                let block = checked_product("NTT block bytes", transform_size, lane_bytes)?;
                let operands = checked_product("NTT operand bytes", block, 2)?;
                Ok((operands, block, 0))
            }

            fn transform_rows(rows: TransformRows<'_, Self::Plan>) -> Result<(), ProductError> {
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
                    output,
                    ..
                } = rows;
                ntt_rows_convolve::<Self>(
                    left,
                    left_count,
                    right,
                    right_count,
                    batch,
                    precision,
                    plan,
                    operands,
                    products,
                    output,
                );
                Ok(())
            }
        }
    )+};
}

#[cfg(feature = "fft")]
impl_ntt_domain!(
    Goldilocks => true,
    QuadMersenne31 => true,
);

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
    for (left_row, right_row, product_row) in left_block
        .chunks_exact(row_bytes)
        .zip(right_block.chunks_exact(row_bytes))
        .zip(products.chunks_exact_mut(row_bytes))
        .map(|((left_row, right_row), product_row)| (left_row, right_row, product_row))
    {
        ops::mul_elementwise_into::<F>(product_row, left_row, right_row);
    }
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
// Mersenne31 convolution writes each coefficient into the real component of
// a `QuadMersenne31` element with a zero imaginary component (the exact
// embedding's image), convolves there, and reads back only the real
// component. The imaginary component of every input and product is zero.

#[cfg(feature = "fft")]
impl private::Sealed for Mersenne31 {}

#[cfg(feature = "fft")]
impl ConvolutionDomain for Mersenne31 {
    type Plan = NttRoute<QuadMersenne31>;

    const ROUTE: Route = Route::Embedded;

    fn build_plan(full_size: usize, batch: usize) -> Option<Self::Plan> {
        let size = full_size.checked_next_power_of_two()?;
        NttRoute::new(size, batch)
    }

    fn admits_size(transform_size: usize) -> bool {
        transform_size <= NttPlan::<QuadMersenne31>::MAX_SIZE
    }

    fn work_bytes(
        transform_size: usize,
        batch: usize,
    ) -> Result<(usize, usize, usize), ConfigError> {
        let lane_bytes = checked_product("embedded lane bytes", batch, QuadMersenne31::BYTES)?;
        let block = checked_product("embedded block bytes", transform_size, lane_bytes)?;
        let operands = checked_product("embedded operand bytes", block, 2)?;
        Ok((operands, block, 0))
    }

    fn transform_rows(rows: TransformRows<'_, Self::Plan>) -> Result<(), ProductError> {
        let TransformRows {
            left,
            left_count,
            right,
            right_count,
            batch,
            precision,
            plan: route,
            operands,
            products,
            output,
            ..
        } = rows;
        let wide_row = batch * QuadMersenne31::BYTES;
        let block = route.plan.size() * wide_row;
        let (left_block, right_block) = operands.split_at_mut(block);
        left_block.fill(0);
        right_block.fill(0);
        embed_rows(left, left_count, batch, left_block);
        embed_rows(right, right_count, batch, right_block);

        let scratch = &mut route.scratch;
        route
            .plan
            .forward_bytes_scratch(left_block, wide_row, scratch);
        route
            .plan
            .forward_bytes_scratch(right_block, wide_row, scratch);
        for (left_row, right_row, product_row) in left_block
            .chunks_exact(wide_row)
            .zip(right_block.chunks_exact(wide_row))
            .zip(products.chunks_exact_mut(wide_row))
            .map(|((left_row, right_row), product_row)| (left_row, right_row, product_row))
        {
            ops::mul_elementwise_into::<QuadMersenne31>(product_row, left_row, right_row);
        }
        route
            .plan
            .inverse_bytes_scratch(products, wide_row, scratch);

        let full = left_count + right_count - 1;
        let out_rows = full.min(precision);
        for degree in 0..out_rows {
            for lane in 0..batch {
                let source = degree * wide_row + lane * QuadMersenne31::BYTES;
                let wide =
                    QuadMersenne31::decode(&products[source..source + QuadMersenne31::BYTES]);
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
        Ok(())
    }
}

/// Write base-field lane rows into the real component of `QuadMersenne31`
/// elements, with a zero imaginary component.
///
/// Each lane is decoded through the base field before its components are
/// written, so raw aliases are reduced without a level walk or a staged
/// buffer.
#[cfg(feature = "fft")]
fn embed_rows(rows: &[u8], count: usize, batch: usize, destination: &mut [u8]) {
    let wide_row = batch * QuadMersenne31::BYTES;
    for degree in 0..count {
        for lane in 0..batch {
            let source = (degree * batch + lane) * Mersenne31::BYTES;
            let wide = Elem::<QuadMersenne31>::from_components([
                Mersenne31::decode(&rows[source..source + Mersenne31::BYTES]),
                Elem::<Mersenne31>::ZERO,
            ]);
            let target = degree * wide_row + lane * QuadMersenne31::BYTES;
            QuadMersenne31::encode(
                &mut destination[target..target + QuadMersenne31::BYTES],
                wide,
            );
        }
    }
}

/// Fields whose only prepared route is schoolbook/Karatsuba.
macro_rules! impl_karatsuba_only_domain {
    ($($field:ty),+ $(,)?) => {$(
        impl private::Sealed for $field {}

        impl ConvolutionDomain for $field {
            type Plan = NoPlan<$field>;

            const ROUTE: Route = Route::None;

            fn build_plan(_full_size: usize, _batch: usize) -> Option<Self::Plan> {
                None
            }

        }
    )+};
}

// Gf8D stays on the schoolbook/Karatsuba route: the additive transform
// loses everywhere under the field-order ceiling (see
// `bench-records/routing-gf8d-20260925.md`), so no prepared product route
// consumes its upstream kernels.
impl_karatsuba_only_domain!(Gf8D);
// Without `fft`, every other field is schoolbook/Karatsuba-only.
#[cfg(not(feature = "fft"))]
impl_karatsuba_only_domain!(
    Gf8B,
    Gf16,
    Gf32,
    Gf64,
    FanPaar8,
    FanPaar16,
    FanPaar32,
    FanPaar64,
    Goldilocks,
    Mersenne31,
    QuadMersenne31,
);

// ---------------------------------------------------------------------------
// The prepared engine.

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
    karatsuba: KaratsubaScratch,
    operands: Vec<u8>,
    products: Vec<u8>,
    conversion: Vec<u8>,
    plans: Vec<(usize, F::Plan)>,
}

impl<F: PolynomialField> ConvolutionScratch<F> {
    /// Build scratch for operands of at most `max_left` and `max_right`
    /// coefficients and batches of at most `batch_capacity` lanes.
    ///
    /// # Errors
    ///
    /// Returns [`ProductError::Config`] when one of this crate's own
    /// reservations overflows or cannot be reserved. An additive transform
    /// whose work buffers cannot be represented is an error; an NTT scratch
    /// that cannot be allocated leaves that transform route uncached, so
    /// executions fall back. Transform-plan construction panics (NTT routes)
    /// or aborts (additive-FFT routes) when the transform crate cannot
    /// allocate a plan table.
    pub fn new(
        max_left: usize,
        max_right: usize,
        batch_capacity: usize,
    ) -> Result<Self, ProductError> {
        let max_operand = max_left.max(max_right);
        let max_full = max_left
            .checked_add(max_right)
            .and_then(|sum| sum.checked_sub(1))
            .unwrap_or(0);
        let lane_bytes = |context: &'static str, count: usize| -> Result<Vec<u8>, ProductError> {
            let bytes = checked_product(context, count, F::BYTES)?;
            let mut buffer = Vec::new();
            buffer
                .try_reserve_exact(bytes)
                .map_err(|_| ConfigError::AllocationFailed {
                    context,
                    elements: bytes,
                    element_size: 1,
                })?;
            buffer.resize(bytes, 0);
            Ok(buffer)
        };
        let mut prepared = Self {
            max_left,
            max_right,
            max_batch: batch_capacity,
            lane_left: lane_bytes("prepared operand lanes", max_operand)?,
            lane_right: lane_bytes("prepared operand lanes", max_operand)?,
            lane_product: lane_bytes("prepared product lanes", max_full)?,
            karatsuba: KaratsubaScratch::new(),
            operands: Vec::new(),
            products: Vec::new(),
            conversion: Vec::new(),
            plans: Vec::new(),
        };
        // Pre-warm the Karatsuba slot vectors at the maximum geometry: the
        // depth-indexed slots grow lazily otherwise, which would make the
        // first fallback-route execution allocate. One zeroed warm-up
        // product touches every slot this capacity can reach.
        if max_full > 0 && max_operand >= super::karatsuba::KARATSUBA_BASE {
            prepared.lane_left[..max_operand * F::BYTES].fill(0);
            prepared.lane_right[..max_operand * F::BYTES].fill(0);
            prepared.lane_product[..max_full * F::BYTES].fill(0);
            super::karatsuba::karatsuba_into::<F>(
                &mut prepared.lane_product[..max_full * F::BYTES],
                &prepared.lane_left[..max_operand * F::BYTES],
                &prepared.lane_right[..max_operand * F::BYTES],
                0,
                &mut prepared.karatsuba,
            );
        }
        // Cache a transform plan for every transform size the prepared
        // maximum can request: any full product within the caps maps to one
        // of these sizes, so no execution — first or later — allocates.
        // Sizes beyond this field's route cache nothing and stay on the
        // fallback path.
        if max_full > 0 {
            let top = transform_size_of(max_full);
            let mut size = 1_usize;
            while size <= top {
                prepared.prepare_transform_size(size, batch_capacity)?;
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
    /// Returns [`ProductError::Config`] when one of this crate's own work
    /// buffers cannot be represented or reserved. An NTT scratch that cannot
    /// be allocated leaves the size uncached instead. Transform-plan
    /// construction panics (NTT routes) or aborts (additive-FFT routes) when
    /// the transform crate cannot allocate a plan table.
    pub fn prepare_transform(
        &mut self,
        full_size: usize,
        batch: usize,
    ) -> Result<(), ProductError> {
        self.prepare_transform_size(transform_size_of(full_size), batch)
    }

    fn prepare_transform_size(
        &mut self,
        transform_size: usize,
        batch: usize,
    ) -> Result<(), ProductError> {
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
        if !F::admits_size(transform_size) {
            return Ok(());
        }
        let grow = |buffer: &mut Vec<u8>, required: usize, context: &'static str| {
            if buffer.len() < required {
                buffer
                    .try_reserve_exact(required - buffer.len())
                    .map_err(|_| ConfigError::AllocationFailed {
                        context,
                        elements: required,
                        element_size: 1,
                    })?;
                buffer.resize(required, 0);
            }
            Result::<(), ProductError>::Ok(())
        };
        let plan = if F::ROUTE == Route::Afft {
            // Validate and reserve the work buffers before constructing the
            // additive plan, so a geometry that cannot be represented never
            // allocates a plan first.
            let (operands, products, conversion) = F::work_bytes(transform_size, lanes)?;
            grow(&mut self.operands, operands, "prepared transform operands")?;
            grow(&mut self.products, products, "prepared transform products")?;
            grow(
                &mut self.conversion,
                conversion,
                "prepared transform conversion",
            )?;
            let Some(plan) = F::build_plan(transform_size, lanes) else {
                return Ok(());
            };
            plan
        } else {
            // NTT routes carry their execution scratch in the plan; an
            // allocation refusal there is "no route", decided before any
            // work buffer is sized or reserved.
            let Some(plan) = F::build_plan(transform_size, lanes) else {
                return Ok(());
            };
            let (operands, products, conversion) = F::work_bytes(transform_size, lanes)?;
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
/// Route selection is the field's measured default; the forced entry point
/// is [`multiply_rows_route_into`] under `internals`. All lengths, the
/// scratch capacity, and the output size are validated before `output` is
/// touched. The constructor caches every transform size the prepared
/// maximum can request, so any execution inside the capacity — first or
/// later, transform or fallback — allocates nothing.
///
/// # Errors
///
/// Returns [`ProductError`] on a buffer-length or capacity violation, an
/// address-space overflow, or — under a forced transform route — an
/// unsupported transform size.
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
) -> Result<(), ProductError> {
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
/// Returns [`ProductError`] exactly as [`multiply_rows_into`], plus
/// [`ConfigError::ScratchTooSmall`] when a forced transform size has no
/// cached plan or workspace.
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
    let expected = |count: usize, context: &'static str| -> Result<usize, ProductError> {
        checked_product(context, count, batch)
            .and_then(|lanes| checked_product(context, lanes, F::BYTES))
            .map_err(ProductError::Config)
    };
    let left_bytes = expected(left_count, "prepared left operand rows")?;
    let right_bytes = expected(right_count, "prepared right operand rows")?;
    if left.len() != left_bytes {
        return Err(ProductError::Config(ConfigError::BufferLength {
            context: "prepared left operand rows",
            expected: left_bytes,
            actual: left.len(),
        }));
    }
    if right.len() != right_bytes {
        return Err(ProductError::Config(ConfigError::BufferLength {
            context: "prepared right operand rows",
            expected: right_bytes,
            actual: right.len(),
        }));
    }
    let Some(out_rows) = output_rows(left_count, right_count, precision) else {
        return Err(ProductError::Config(ConfigError::GeometryOverflow {
            context: "prepared product rows",
        }));
    };
    let output_bytes = expected(out_rows, "prepared output rows")?;
    if output.len() != output_bytes {
        return Err(ProductError::Config(ConfigError::BufferLength {
            context: "prepared output rows",
            expected: output_bytes,
            actual: output.len(),
        }));
    }
    if left_count > scratch.max_left || right_count > scratch.max_right {
        return Err(ProductError::Config(ConfigError::ScratchTooSmall {
            context: "prepared operand coefficient capacity",
            required: left_count.max(right_count),
            available: scratch.max_left.max(scratch.max_right),
        }));
    }
    if batch > scratch.max_batch {
        return Err(ProductError::Config(ConfigError::ScratchTooSmall {
            context: "prepared lane capacity",
            required: batch,
            available: scratch.max_batch,
        }));
    }
    if out_rows == 0 || batch == 0 {
        return Ok(());
    }
    let full = left_count + right_count - 1;

    // Route decision.
    let use_transform = match selection {
        RouteSelection::Schoolbook | RouteSelection::Karatsuba => false,
        RouteSelection::Transform => true,
        RouteSelection::Auto => auto_uses_transform::<F>(left_count, right_count, batch, full),
    };

    if use_transform {
        let transform_size = transform_size_of(full);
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
                F::work_bytes(transform_size, batch)?;
            let mut plan = scratch.plans.swap_remove(index).1;
            let mut operands = core::mem::take(&mut scratch.operands);
            let mut products = core::mem::take(&mut scratch.products);
            let mut conversion = core::mem::take(&mut scratch.conversion);
            let result = F::transform_rows(TransformRows {
                left,
                left_count,
                right,
                right_count,
                batch,
                precision,
                plan: &mut plan,
                operands: &mut operands[..operand_bytes],
                products: &mut products[..product_bytes],
                conversion: &mut conversion[..conversion_bytes],
                output,
            });
            scratch.operands = operands;
            scratch.products = products;
            scratch.conversion = conversion;
            scratch.plans.push((transform_size, plan));
            return result;
        }
        if selection == RouteSelection::Transform {
            return Err(ProductError::Config(ConfigError::ScratchTooSmall {
                context: "prepared transform plan",
                required: full,
                available: 0,
            }));
        }
        // Auto with no feasible plan for this size: fall back below.
    }

    // Fallback: schoolbook below the measured crossover, Karatsuba above,
    // lane by lane through the corrected packed kernels.
    let schoolbook = selection == RouteSelection::Schoolbook
        || left_count.min(right_count) < KARATSUBA_CROSSOVER;
    debug_assert!(left_count * F::BYTES <= scratch.lane_left.len());
    debug_assert!(right_count * F::BYTES <= scratch.lane_right.len());
    debug_assert!(full * F::BYTES <= scratch.lane_product.len());
    let full_bytes = full * F::BYTES;
    for lane in 0..batch {
        gather_lane::<F>(left, left_count, batch, lane, &mut scratch.lane_left);
        gather_lane::<F>(right, right_count, batch, lane, &mut scratch.lane_right);
        scratch.lane_product[..full_bytes].fill(0);
        if schoolbook {
            schoolbook_into::<F>(
                &mut scratch.lane_product[..full_bytes],
                &scratch.lane_left[..left_count * F::BYTES],
                &scratch.lane_right[..right_count * F::BYTES],
            );
        } else {
            karatsuba_into::<F>(
                &mut scratch.lane_product[..full_bytes],
                &scratch.lane_left[..left_count * F::BYTES],
                &scratch.lane_right[..right_count * F::BYTES],
                0,
                &mut scratch.karatsuba,
            );
        }
        scatter_lane::<F>(&scratch.lane_product, out_rows, batch, lane, output);
    }
    Ok(())
}

/// The measured Auto rule: binary fields keep their AFFT crossovers;
/// Goldilocks and `QuadMersenne31` select the NTT by shorter operand and batch
/// width, Mersenne31 selects its embedded route by the embedded crossovers.
/// Fields without a transform route stay on Karatsuba.
#[cfg(feature = "fft")]
fn auto_uses_transform<F: PolynomialField>(
    left_count: usize,
    right_count: usize,
    batch: usize,
    full: usize,
) -> bool {
    match F::ROUTE {
        Route::Afft => {
            crate::cost::select_product(crate::cost::ProductCostKey {
                left_coefficients: left_count,
                right_coefficients: right_count,
                output_coefficients: full,
                batch,
                field_order: F::ORDER,
                backend: crate::cost::BackendClass::detect::<F>(),
            }) == crate::cost::ProductBackend::Afft
        }
        Route::Ntt => {
            F::AUTO_NTT
                && crate::cost::select_ntt_product(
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
fn oneshot_ntt_convolve<F: ConvolutionDomain + fgf::HasGenerator>(
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
) -> Option<Vec<u8>> {
    let full = left_count.checked_add(right_count)?.checked_sub(1)?;
    let size = full.checked_next_power_of_two()?;
    let mut route = NttRoute::<F>::new(size, 1)?;
    let (operands_bytes, products_bytes, _) = F::work_bytes(size, 1).ok()?;
    let output_bytes = checked_product("polynomial product coefficients", full, F::BYTES).ok()?;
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
/// buffers: write each coefficient into the real component of a
/// `QuadMersenne31` lane with a zero imaginary component, convolve there,
/// and read back the real component. The imaginary component stays zero
/// because the embedding image is a subfield.
#[cfg(feature = "fft")]
fn mersenne31_oneshot_convolve(
    left: &[u8],
    left_count: usize,
    right: &[u8],
    right_count: usize,
) -> Option<Vec<u8>> {
    let full = left_count.checked_add(right_count)?.checked_sub(1)?;
    let size = full.checked_next_power_of_two()?;
    let mut route = <Mersenne31 as ConvolutionDomain>::build_plan(full, 1)?;
    let (operands_bytes, products_bytes, conversion_bytes) =
        <Mersenne31 as ConvolutionDomain>::work_bytes(size, 1).ok()?;
    let output_bytes =
        checked_product("polynomial product coefficients", full, Mersenne31::BYTES).ok()?;
    let mut operands = oneshot_buffer(operands_bytes)?;
    let mut products = oneshot_buffer(products_bytes)?;
    let mut conversion = oneshot_buffer(conversion_bytes)?;
    let mut output = oneshot_buffer(output_bytes)?;
    <Mersenne31 as ConvolutionDomain>::transform_rows(TransformRows {
        left,
        left_count,
        right,
        right_count,
        batch: 1,
        precision: full,
        plan: &mut route,
        operands: &mut operands,
        products: &mut products,
        conversion: &mut conversion,
        output: &mut output,
    })
    .ok()?;
    Some(output)
}
#[cfg(not(feature = "fft"))]
// The type parameter is unused here but keeps the call sites uniform with
// the `fft` twin above.
#[allow(clippy::extra_unused_type_parameters)]
fn auto_uses_transform<F: PolynomialField>(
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

    #[test]
    fn transform_free_domain_needs_no_work_buffers() {
        assert_eq!(<Gf8D as ConvolutionDomain>::work_bytes(8, 2), Ok((0, 0, 0)));
        let mut scratch = ConvolutionScratch::<Gf8D>::new(0, 0, 1).unwrap();
        scratch.prepare_transform_size(0, 1).unwrap();
    }

    #[test]
    #[should_panic(expected = "this field has no transform route")]
    fn transform_free_domain_rejects_transform_execution() {
        let mut plan = NoPlan::<Gf8D>::default();
        let mut empty = [];
        <Gf8D as ConvolutionDomain>::transform_rows(TransformRows {
            left: &[],
            left_count: 0,
            right: &[],
            right_count: 0,
            batch: 0,
            precision: 0,
            plan: &mut plan,
            operands: &mut empty,
            products: &mut [],
            conversion: &mut [],
            output: &mut [],
        })
        .unwrap();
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
}
