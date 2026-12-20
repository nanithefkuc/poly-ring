//! Lane-parallel Horner multipoint evaluation over the packed field kernels.
//!
//! One Horner step applied across every point at once turns multipoint
//! evaluation into vectorized kernels over [`fgf::ops`]. Binary fields with
//! fused Horner kernels call [`ops::horner_lanes_into`] directly; other fields
//! use a radix-4 step over precomputed powers of the points once the
//! coefficient count is high enough, breaking the serial multiply dependency
//! chain when degree exceeds point count. The same packed-point layout also
//! runs simultaneous multi-order Horner-jet translation across all points at
//! once.

use alloc::vec::Vec;

use core::marker::PhantomData;

use fgf::Elem;
use fgf::FieldBuffer;
use fgf::FieldElem as _;
use fgf::ops;

use crate::error::AllocationError;
use crate::fields::characteristic;

/// Minimum coefficient count at which non-fused lane Horner switches to the
/// radix-4 `mul_add` schedule over precomputed powers of the points.
const RADIX4_MIN_COEFFICIENTS: usize = 16;

/// Caller-owned reusable storage for the lane-parallel Horner and Horner-jet
/// routes.
///
/// Holds the accumulator, packed points, optional radix-4 point powers, and
/// optional multi-order jet rows. A warmed call over the same point count and
/// multiplicity reserves nothing.
#[derive(Debug)]
pub(crate) struct LaneScratch<F: FieldBuffer> {
    accumulator: Vec<u8>,
    points: Vec<u8>,
    p2: Vec<u8>,
    p3: Vec<u8>,
    p4: Vec<u8>,
    jet: Vec<u8>,
    field: PhantomData<F>,
}

impl<F: FieldBuffer> LaneScratch<F> {
    /// Construct empty reusable lane scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            accumulator: Vec::new(),
            points: Vec::new(),
            p2: Vec::new(),
            p3: Vec::new(),
            p4: Vec::new(),
            jet: Vec::new(),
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
        if use_radix4_horner::<F>() {
            ensure_buffer(&mut self.p2, bytes)?;
            ensure_buffer(&mut self.p3, bytes)?;
            ensure_buffer(&mut self.p4, bytes)?;
        }
        Ok(())
    }

    /// Reserve multi-order jet rows for `count` points and `multiplicity`
    /// orders in addition to the single-order lane buffers.
    pub(crate) fn ensure_jet(
        &mut self,
        count: usize,
        multiplicity: usize,
    ) -> Result<(), AllocationError> {
        self.ensure(count)?;
        let padded_bytes = padded_lane_bytes::<F>(count);
        let jet_bytes = multiplicity.checked_mul(padded_bytes).unwrap_or_else(|| {
            panic!("LaneScratch::ensure_jet: jet buffer exceeds the address space")
        });
        crate::geometry::checked_buffer_len("LaneScratch::ensure_jet", jet_bytes);
        ensure_buffer(&mut self.jet, jet_bytes)?;
        Ok(())
    }

    /// Run Horner over `coefficients` using either caller-supplied pre-packed
    /// points (zero-padded to `padded_lane_bytes`) or packing `points`.
    fn horner(
        &mut self,
        coefficients: &[u8],
        coefficient_count: usize,
        points: &[Elem<F>],
        prepacked_points: Option<&[u8]>,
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
        let packed_points = if let Some(prepacked) = prepacked_points {
            debug_assert_eq!(prepacked.len(), padded_bytes);
            prepacked
        } else {
            pack_points::<F>(&mut self.points[..padded_bytes], lane_bytes, points);
            &self.points[..padded_bytes]
        };

        let accumulator = &mut self.accumulator[..padded_bytes];
        if characteristic::<F>() == 2 && F::BYTES <= 2 {
            ops::horner_lanes_into::<F>(accumulator, packed_points, coefficients);
        } else if use_radix4_horner::<F>() && coefficient_count >= RADIX4_MIN_COEFFICIENTS {
            horner_radix4::<F>(
                accumulator,
                packed_points,
                &mut self.p2[..padded_bytes],
                &mut self.p3[..padded_bytes],
                &mut self.p4[..padded_bytes],
                coefficients,
                coefficient_count,
            );
        } else {
            let lead = F::decode(&coefficients[(coefficient_count - 1) * F::BYTES..][..F::BYTES]);
            for slot in accumulator.chunks_exact_mut(F::BYTES) {
                F::encode(slot, lead);
            }
            for index in (0..coefficient_count - 1).rev() {
                let value = F::decode(&coefficients[index * F::BYTES..][..F::BYTES]);
                ops::mul_elementwise_assign::<F>(accumulator, packed_points);
                ops::add_assign_scalar::<F>(accumulator, value);
            }
        }
        Ok(())
    }

    /// Run simultaneous multi-order Horner-jet across all `points` in packed
    /// SIMD buffers using caller-supplied pre-packed padded points:
    /// `jet[j] = points * jet[j] + jet[j - 1]`.
    fn horner_jet(
        &mut self,
        coefficients: &[u8],
        coefficient_count: usize,
        points: &[Elem<F>],
        packed_points: &[u8],
        multiplicity: usize,
    ) -> Result<(), AllocationError> {
        if points.is_empty() || multiplicity == 0 {
            return Ok(());
        }
        let coefficient_bytes = coefficient_count.checked_mul(F::BYTES).unwrap_or_else(|| {
            panic!(
                "LaneScratch::horner_jet: lane evaluation coefficients exceeds the address space"
            )
        });
        crate::geometry::require_bytes(
            "LaneScratch::horner_jet: coefficients",
            coefficient_bytes,
            coefficients.len(),
        );
        let padded_bytes = padded_lane_bytes::<F>(points.len());
        debug_assert_eq!(packed_points.len(), padded_bytes);
        self.ensure_jet(points.len(), multiplicity)?;
        if coefficient_count == 0 {
            self.jet[..multiplicity * padded_bytes].fill(0);
            return Ok(());
        }
        let jet = &mut self.jet[..multiplicity * padded_bytes];
        jet.fill(0);

        let lead = F::decode(&coefficients[(coefficient_count - 1) * F::BYTES..][..F::BYTES]);
        for slot in jet[..padded_bytes].chunks_exact_mut(F::BYTES) {
            F::encode(slot, lead);
        }
        for step in 1..coefficient_count {
            let coefficient_index = coefficient_count - 1 - step;
            let max_order = step.min(multiplicity - 1);
            for order in (1..=max_order).rev() {
                let (head, tail) = jet.split_at_mut(order * padded_bytes);
                let lower = &head[(order - 1) * padded_bytes..];
                let current = &mut tail[..padded_bytes];
                ops::mul_elementwise_assign::<F>(current, packed_points);
                ops::add_assign::<F>(current, lower);
            }
            let value = F::decode(&coefficients[coefficient_index * F::BYTES..][..F::BYTES]);
            ops::mul_elementwise_assign::<F>(&mut jet[..padded_bytes], packed_points);
            if !value.is_zero() {
                ops::add_assign_scalar::<F>(&mut jet[..padded_bytes], value);
            }
        }
        Ok(())
    }

    /// The packed accumulator holding the values after the Horner steps.
    fn values(&self, lane_bytes: usize) -> &[u8] {
        &self.accumulator[..lane_bytes]
    }
}

/// Evaluate the packed coefficients at every point into `values` as field
/// elements, optionally reusing pre-packed padded points stored by a
/// prepared arbitrary domain.
pub(crate) fn evaluate_lane_prepacked_into<F: FieldBuffer>(
    values: &mut [Elem<F>],
    coefficients: &[u8],
    coefficient_count: usize,
    points: &[Elem<F>],
    prepacked_points: Option<&[u8]>,
    scratch: &mut LaneScratch<F>,
) -> Result<(), AllocationError> {
    crate::geometry::require_len("evaluate_lane_into: values", points.len(), values.len());
    scratch.horner(coefficients, coefficient_count, points, prepacked_points)?;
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
    packed_points: &[u8],
    scratch: &mut LaneScratch<F>,
) -> Result<(), AllocationError> {
    let lane_bytes = lane_bytes::<F>(points.len());
    crate::geometry::require_bytes(
        "evaluate_lane_packed_into: values",
        lane_bytes,
        values.len(),
    );
    scratch.horner(coefficients, coefficient_count, points, Some(packed_points))?;
    let accumulator = scratch.values(lane_bytes);
    values.copy_from_slice(accumulator);
    Ok(())
}

/// Evaluate uniform-multiplicity Hasse jets `D^[j]f(a_i)` (`j < multiplicity`)
/// simultaneously across all `points` in packed SIMD buffers, writing
/// `[point][order]` canonical lanes into `values`.
pub(crate) fn evaluate_lane_jet_packed_into<F: FieldBuffer>(
    values: &mut [u8],
    coefficients: &[u8],
    coefficient_count: usize,
    points: &[Elem<F>],
    packed_points: &[u8],
    multiplicity: usize,
    scratch: &mut LaneScratch<F>,
) -> Result<(), AllocationError> {
    let total_bytes = points
        .len()
        .checked_mul(multiplicity)
        .and_then(|elements| elements.checked_mul(F::BYTES))
        .unwrap_or_else(|| {
            panic!("evaluate_lane_jet_packed_into: output exceeds the address space")
        });
    crate::geometry::require_bytes(
        "evaluate_lane_jet_packed_into: values",
        total_bytes,
        values.len(),
    );
    if points.is_empty() || multiplicity == 0 {
        return Ok(());
    }
    scratch.horner_jet(
        coefficients,
        coefficient_count,
        points,
        packed_points,
        multiplicity,
    )?;
    let padded_bytes = padded_lane_bytes::<F>(points.len());
    for point in 0..points.len() {
        let p_off = point * F::BYTES;
        for order in 0..multiplicity {
            let source = order * padded_bytes + p_off;
            let destination = (point * multiplicity + order) * F::BYTES;
            values[destination..destination + F::BYTES]
                .copy_from_slice(&scratch.jet[source..source + F::BYTES]);
        }
    }
    Ok(())
}

/// Pack `points` into `dst`, zero-filling any SIMD alignment tail.
pub(crate) fn pack_points_padded<F: FieldBuffer>(
    points: &[Elem<F>],
) -> Result<Vec<u8>, AllocationError> {
    let lane_bytes = lane_bytes::<F>(points.len());
    let padded_bytes = padded_lane_bytes::<F>(points.len());
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(padded_bytes)
        .map_err(|_| AllocationError {
            context: "packed evaluation points",
            elements: padded_bytes,
            element_size: 1,
        })?;
    packed.resize(padded_bytes, 0);
    pack_points::<F>(&mut packed, lane_bytes, points);
    Ok(packed)
}

fn pack_points<F: FieldBuffer>(dst: &mut [u8], lane_bytes: usize, points: &[Elem<F>]) {
    for (slot, &point) in dst[..lane_bytes].chunks_exact_mut(F::BYTES).zip(points) {
        F::encode(slot, point);
    }
    dst[lane_bytes..].fill(0);
}

/// Whether `F` takes the radix-4 `mul_add` Horner schedule (32-bit odd-prime
/// fields only). Narrow binary fields use `fgf::ops::horner_lanes_into` for
/// fused GFNI Horner kernels; 64-bit fields stay on the single-pass loop.
fn use_radix4_horner<F: FieldBuffer>() -> bool {
    characteristic::<F>() != 2 && F::BYTES <= 4
}

/// Evaluate `coeffs` at packed `p1` using radix-4 `mul_add` steps over
/// `p1, p2, p3, p4`, cutting elementwise multiplies and the loop-carried
/// dependency depth by four.
fn horner_radix4<F: FieldBuffer>(
    accumulator: &mut [u8],
    p1: &[u8],
    p2: &mut [u8],
    p3: &mut [u8],
    p4: &mut [u8],
    coefficients: &[u8],
    coefficient_count: usize,
) {
    let read = |index: usize| F::decode(&coefficients[index * F::BYTES..][..F::BYTES]);
    ops::mul_elementwise_into::<F>(p2, p1, p1);
    ops::mul_elementwise_into::<F>(p3, p2, p1);
    ops::mul_elementwise_into::<F>(p4, p2, p2);

    let rem = coefficient_count % 4;
    let mut index;
    if rem == 0 {
        index = coefficient_count - 4;
        let c0 = read(index);
        for slot in accumulator.chunks_exact_mut(F::BYTES) {
            F::encode(slot, c0);
        }
        let c1 = read(index + 1);
        if !c1.is_zero() {
            ops::mul_add::<F>(accumulator, c1, p1);
        }
        let c2 = read(index + 2);
        if !c2.is_zero() {
            ops::mul_add::<F>(accumulator, c2, p2);
        }
        let c3 = read(index + 3);
        if !c3.is_zero() {
            ops::mul_add::<F>(accumulator, c3, p3);
        }
    } else {
        index = coefficient_count - rem;
        let lead = read(coefficient_count - 1);
        for slot in accumulator.chunks_exact_mut(F::BYTES) {
            F::encode(slot, lead);
        }
        for top in (index..coefficient_count - 1).rev() {
            ops::mul_elementwise_assign::<F>(accumulator, p1);
            let value = read(top);
            if !value.is_zero() {
                ops::add_assign_scalar::<F>(accumulator, value);
            }
        }
    }
    while index >= 4 {
        index -= 4;
        ops::mul_elementwise_assign::<F>(accumulator, p4);
        let c0 = read(index);
        if !c0.is_zero() {
            ops::add_assign_scalar::<F>(accumulator, c0);
        }
        let c1 = read(index + 1);
        if !c1.is_zero() {
            ops::mul_add::<F>(accumulator, c1, p1);
        }
        let c2 = read(index + 2);
        if !c2.is_zero() {
            ops::mul_add::<F>(accumulator, c2, p2);
        }
        let c3 = read(index + 3);
        if !c3.is_zero() {
            ops::mul_add::<F>(accumulator, c3, p3);
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::{Gf8B, Mersenne31};
    #[cfg(feature = "fft")]
    use crate::fields::{Gf16, Gf64, Goldilocks};
    use crate::poly::Polynomial;

    fn noise_vec<F: FieldBuffer>(len: usize, seed: u64) -> Vec<Elem<F>> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                F::decode(&state.to_le_bytes()[..F::BYTES])
            })
            .collect()
    }

    fn naive_eval<F: FieldBuffer>(coeffs: &[Elem<F>], point: Elem<F>) -> Elem<F> {
        coeffs
            .iter()
            .rev()
            .fold(Elem::<F>::ZERO, |acc, &c| acc.mul(point).add(c))
    }

    fn check_field<F: FieldBuffer>(seed: u64) {
        let mut scratch = LaneScratch::<F>::new();
        for &p_count in &[0_usize, 1, 7, 16, 33, 65] {
            let points = noise_vec::<F>(p_count, seed ^ (p_count as u64));
            let mut out = alloc::vec![Elem::<F>::ZERO; p_count];
            for c_count in 0..=40 {
                let coeffs = noise_vec::<F>(c_count, seed.wrapping_add(c_count as u64 * 17));
                let poly = Polynomial::<F>::from_coefficients(&coeffs).unwrap();
                evaluate_lane_prepacked_into(
                    &mut out,
                    poly.as_packed(),
                    poly.coefficient_count(),
                    &points,
                    None,
                    &mut scratch,
                )
                .unwrap();
                for (point, got) in points.iter().zip(&out) {
                    assert_eq!(*got, naive_eval(&coeffs, *point), "p={p_count} c={c_count}");
                }
            }
        }
    }

    #[test]
    fn lane_horner_matches_naive_across_fields_and_remainders() {
        check_field::<Gf8B>(0x101);
        check_field::<Mersenne31>(0x404);
        #[cfg(feature = "fft")]
        {
            check_field::<Gf16>(0x202);
            check_field::<Gf64>(0x303);
            check_field::<Goldilocks>(0x505);
        }
    }

    #[test]
    fn horner_jet_handles_empty_and_zero_inputs() {
        let mut scratch = LaneScratch::<Gf8B>::new();
        let packed_one = pack_points_padded::<Gf8B>(&[Elem::<Gf8B>::ONE]).expect("pack");

        evaluate_lane_jet_packed_into::<Gf8B>(&mut [], &[], 0, &[], &[], 2, &mut scratch)
            .expect("empty points");
        evaluate_lane_jet_packed_into::<Gf8B>(
            &mut [],
            &[1],
            1,
            &[Elem::<Gf8B>::ONE],
            &packed_one,
            0,
            &mut scratch,
        )
        .expect("zero multiplicity");

        scratch
            .horner_jet(&[], 0, &[], &[], 2)
            .expect("horner_jet empty points");
        scratch
            .horner_jet(&[], 0, &[Elem::<Gf8B>::ONE], &packed_one, 0)
            .expect("horner_jet zero multiplicity");
        scratch
            .horner_jet(&[], 0, &[Elem::<Gf8B>::ONE], &packed_one, 2)
            .expect("horner_jet zero coeffs");
        let padded = padded_lane_bytes::<Gf8B>(1);
        assert!(scratch.jet[..2 * padded].iter().all(|&b| b == 0));
    }
}
