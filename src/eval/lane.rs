//! Lane-parallel Horner multipoint evaluation over the packed field kernels.
//!
//! One Horner step applied across every point at once turns multipoint
//! evaluation into a sequence of elementwise multiplies and broadcast adds
//! over [`fgf::ops`], so the multiply runs in the vectorized prime-field
//! kernels instead of the scalar per-point loop. The step count decides
//! against the subproduct tree; see `BENCHMARKS.md`.
//!
//! # Layout
//!
//! The points are packed once per call into a buffer owned by
//! [`LaneScratch`]. One accumulator buffer holds the running values: each
//! Horner step multiplies
//! it by the points in place with [`ops::mul_elementwise_assign`] and folds
//! in the next coefficient with [`ops::add_assign_scalar`], so no ping-pong
//! or broadcast buffer is needed.

use alloc::vec::Vec;

use core::marker::PhantomData;

use fgf::Elem;
use fgf::FieldBuffer;
use fgf::ops;

use crate::error::AllocationError;

/// Caller-owned reusable storage for the lane-parallel Horner route.
///
/// Holds the accumulator and the packed points. A warmed call
/// over the same point count reserves nothing.
#[derive(Debug)]
pub(crate) struct LaneScratch<F: FieldBuffer> {
    accumulator: Vec<u8>,
    points: Vec<u8>,
    field: PhantomData<F>,
}

impl<F: FieldBuffer> LaneScratch<F> {
    /// Construct empty reusable lane scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            accumulator: Vec::new(),
            points: Vec::new(),
            field: PhantomData,
        }
    }

    /// Reserve every buffer for `count` points.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when a reservation fails.
    ///
    /// # Panics
    ///
    /// Panics when the byte geometry overflows `usize`.
    pub(crate) fn ensure(&mut self, count: usize) -> Result<(), AllocationError> {
        let bytes = padded_lane_bytes::<F>(count);
        ensure_buffer(&mut self.accumulator, bytes)?;
        ensure_buffer(&mut self.points, bytes)?;
        Ok(())
    }

    /// Pack the points and run the Horner steps, leaving the packed values
    /// in the accumulator [`LaneScratch::values`] reports.
    fn horner(
        &mut self,
        coefficients: &[u8],
        coefficient_count: usize,
        points: &[Elem<F>],
    ) -> Result<(), AllocationError> {
        if points.is_empty() {
            return Ok(());
        }
        let coefficient_bytes = coefficient_count.checked_mul(F::BYTES).unwrap_or_else(|| {
            panic!("LaneScratch::horner: lane evaluation coefficients exceeds the address space")
        });
        crate::geometry::require_bytes(
            "LaneScratch::horner: coefficients",
            coefficient_bytes,
            coefficients.len(),
        );
        let lane_bytes = lane_bytes::<F>(points.len());
        let padded_bytes = padded_lane_bytes::<F>(points.len());
        self.ensure(points.len())?;
        if coefficient_count == 0 {
            self.accumulator[..lane_bytes].fill(0);
            return Ok(());
        }
        for (slot, &point) in self.points[..lane_bytes]
            .chunks_exact_mut(F::BYTES)
            .zip(points)
        {
            F::encode(slot, point);
        }
        self.points[lane_bytes..padded_bytes].fill(0);

        // Seed the leading coefficient directly into every lane (avoiding a
        // redundant multiply-by-zero pass on the first step), then fold each
        // lower coefficient across the padded vector-width buffer.
        let lead = F::decode(&coefficients[(coefficient_count - 1) * F::BYTES..][..F::BYTES]);
        for slot in self.accumulator[..padded_bytes].chunks_exact_mut(F::BYTES) {
            F::encode(slot, lead);
        }
        let accumulator = &mut self.accumulator[..padded_bytes];
        let packed_points = &self.points[..padded_bytes];
        for index in (0..coefficient_count - 1).rev() {
            let value = F::decode(&coefficients[index * F::BYTES..][..F::BYTES]);
            ops::mul_elementwise_assign::<F>(accumulator, packed_points);
            ops::add_assign_scalar::<F>(accumulator, value);
        }
        Ok(())
    }

    /// The packed accumulator holding the values after the Horner steps.
    fn values(&self, lane_bytes: usize) -> &[u8] {
        &self.accumulator[..lane_bytes]
    }
}

/// Evaluate the packed coefficients at every point into `values` as field
/// elements, reusing `scratch`.
///
/// `values` receives one value per point, in point order; an empty
/// coefficient list yields zeros and a single coefficient yields that
/// coefficient at every point. The coefficient bytes are low degree first
/// and decoded per step, so raw lane encodings are safe.
///
/// # Errors
///
/// Returns [`AllocationError`] when a reservation fails.
///
/// # Panics
///
/// Panics when a buffer length disagrees with the geometry.
pub(crate) fn evaluate_lane_into<F: FieldBuffer>(
    values: &mut [Elem<F>],
    coefficients: &[u8],
    coefficient_count: usize,
    points: &[Elem<F>],
    scratch: &mut LaneScratch<F>,
) -> Result<(), AllocationError> {
    crate::geometry::require_len("evaluate_lane_into: values", points.len(), values.len());
    scratch.horner(coefficients, coefficient_count, points)?;
    let lane_bytes = lane_bytes::<F>(points.len());
    let accumulator = scratch.values(lane_bytes);
    for (destination, source) in values.iter_mut().zip(accumulator.chunks_exact(F::BYTES)) {
        *destination = F::decode(source);
    }
    Ok(())
}

/// Evaluate the packed coefficients at every point into `values` as packed
/// canonical lanes, reusing `scratch`.
///
/// Same contract as [`evaluate_lane_into`] with the values left packed: one
/// canonical lane per point, in point order.
///
/// # Errors
///
/// Returns [`AllocationError`] when a reservation fails.
///
/// # Panics
///
/// Panics when a buffer length disagrees with the geometry.
pub(crate) fn evaluate_lane_packed_into<F: FieldBuffer>(
    values: &mut [u8],
    coefficients: &[u8],
    coefficient_count: usize,
    points: &[Elem<F>],
    scratch: &mut LaneScratch<F>,
) -> Result<(), AllocationError> {
    let lane_bytes = lane_bytes::<F>(points.len());
    crate::geometry::require_bytes(
        "evaluate_lane_packed_into: values",
        lane_bytes,
        values.len(),
    );
    scratch.horner(coefficients, coefficient_count, points)?;
    let accumulator = scratch.values(lane_bytes);
    values.copy_from_slice(accumulator);
    Ok(())
}

/// The packed byte length of `count` field lanes.
fn lane_bytes<F: FieldBuffer>(count: usize) -> usize {
    let bytes = count
        .checked_mul(F::BYTES)
        .unwrap_or_else(|| panic!("lane evaluation points exceeds the address space"));
    crate::geometry::checked_buffer_len("lane evaluation points", bytes);
    bytes
}

/// The packed byte length rounded up to a 64-byte SIMD-vector multiple when
/// `F::BYTES` divides 64, eliminating scalar remainder tails on sizes like
/// 255 or 1023 without changing the caller-visible prefix.
fn padded_lane_bytes<F: FieldBuffer>(count: usize) -> usize {
    let bytes = lane_bytes::<F>(count);
    if bytes == 0 || !64_usize.is_multiple_of(F::BYTES) {
        return bytes;
    }
    let padded = bytes.checked_add(63).map_or_else(
        || panic!("lane evaluation points exceeds the address space"),
        |n| n & !63,
    );
    crate::geometry::checked_buffer_len("lane evaluation points", padded);
    padded
}

/// Reserve a byte buffer up to `required` without shrinking it.
fn ensure_buffer(buffer: &mut Vec<u8>, required: usize) -> Result<(), AllocationError> {
    if required > buffer.len() {
        buffer
            .try_reserve_exact(required - buffer.len())
            .map_err(|_| AllocationError {
                context: "lane evaluation buffers",
                elements: required,
                element_size: 1,
            })?;
        buffer.resize(required, 0);
    }
    Ok(())
}
