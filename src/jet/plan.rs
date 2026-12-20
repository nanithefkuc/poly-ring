//! Prepared local Taylor jets: the truncated translation `f(a + T) mod T^s`.

use alloc::vec::Vec;

use crate::poly::convolution::auto_min_transform_full_size;
use crate::poly::karatsuba::karatsuba_crossover;
use crate::poly::{ConvolutionScratch, Polynomial, PolynomialField, multiply_rows_into};
use fgf::ops::{self, Coeff};
use fgf::{Elem, FieldElem};

use crate::error::AllocationError;
use crate::fields::characteristic;

/// Recursion base: at or below this many coefficients the translation runs
/// the division-free Horner-jet kernel. The fixed base bounds the quadratic
/// work of that kernel; tuning it requires measured evidence, not a global
/// fallback to Horner.
const HORNER_BASE: usize = 16;

/// A checked byte length for `count` rows of `batch` lanes.
fn rows_bytes(context: &'static str, count: usize, batch: usize, element_bytes: usize) -> usize {
    let bytes = count
        .checked_mul(batch)
        .and_then(|lanes| lanes.checked_mul(element_bytes))
        .unwrap_or_else(|| panic!("{context} exceeds the address space"));
    crate::geometry::checked_buffer_len(context, bytes);
    bytes
}

/// A prepared one-point truncated Taylor translation.
///
/// `evaluate_into` writes `D^[j]f(a)` for `j < s`: the coefficient of `T^j`
/// in `f(a + T)`, truncated at the multiplicity. The translation is
/// divide-and-conquer — split `f = f0 + X^h·f1`, translate both halves,
/// combine with the precomputed power `(a + T)^h mod T^s` — so it costs
/// quasi-linear multiplication in the field, in every characteristic, with
/// no factorial inversion anywhere. The Horner-jet kernel runs only at the
/// recursion base and in the tests, as the independent oracle.
///
/// A zero point copies the low `s` coefficients and zero-pads: translation
/// by zero is truncation. Multiplicity zero is a legal empty request.
pub struct JetPlan<F: PolynomialField> {
    point: Elem<F>,
    multiplicity: usize,
    max_coefficients: usize,
    /// `(a + T)^(2^k) mod T^s`, single-lane rows, for every split the
    /// recursion can take at the prepared capacity.
    powers: Vec<Vec<u8>>,
    prepared_point: Coeff<F>,
}

/// Reusable translation workspace.
///
/// Holds the convolution engine workspace and the per-depth row slots of the
/// recursion, sized to the plan's bounds and the lane capacity. Scratch
/// compatibility is layout only: it holds nothing derived from the point, so
/// two plans with the same geometry can share one scratch.
pub struct JetScratch<F: PolynomialField> {
    max_batch: usize,
    multiplicity: usize,
    convolution: ConvolutionScratch<F>,
    /// Three row buffers per recursion depth: the two child translations and
    /// one product temporary, each `s` rows of `max_batch` lanes.
    slots: Vec<Vec<u8>>,
    /// Single-lane input staging for the scalar entry point.
    scalar_input: Vec<u8>,
    /// Output staging for the scalar entry point.
    scalar_output: Vec<u8>,
    /// Batch input staging: the canonicalizing copy prime and padded binary
    /// batch runs evaluate through, so raw lane bytes never reach a packed
    /// kernel. A binary row without padding bits skips it.
    batch_input: Vec<u8>,
}

impl<F: PolynomialField> JetPlan<F> {
    /// Prepare the translation at `point` with multiplicity `multiplicity`
    /// for inputs of up to `max_coefficients` coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when a translation power or factor table
    /// cannot be reserved.
    pub fn new(
        point: Elem<F>,
        multiplicity: usize,
        max_coefficients: usize,
    ) -> Result<Self, AllocationError> {
        Self::new_with_scratch(point, multiplicity, max_coefficients, None)
    }

    /// Prepare a translation reusing an optional shared [`ConvolutionScratch`]
    /// for its power-table squarings.
    pub(crate) fn new_with_scratch(
        point: Elem<F>,
        multiplicity: usize,
        max_coefficients: usize,
        scratch: Option<&mut ConvolutionScratch<F>>,
    ) -> Result<Self, AllocationError> {
        let prepared_point = Coeff::<F>::new(point);
        let mut powers = Vec::new();
        if multiplicity > 0 && max_coefficients > 1 {
            powers = Self::compute_powers(point, multiplicity, max_coefficients, scratch)?;
        }
        Ok(Self {
            point,
            multiplicity,
            max_coefficients,
            powers,
            prepared_point,
        })
    }

    /// The point this plan translates at.
    #[must_use]
    pub fn point(&self) -> Elem<F> {
        self.point
    }

    /// The multiplicity (jet length) this plan produces.
    #[must_use]
    pub fn multiplicity(&self) -> usize {
        self.multiplicity
    }

    /// The coefficient capacity this plan was built for.
    #[must_use]
    pub fn max_coefficients(&self) -> usize {
        self.max_coefficients
    }

    /// Build a scratch for batches of up to `batch_capacity` lanes.
    ///
    /// `scratch(0)` is a valid empty-batch capacity; scalar execution
    /// requires at least one lane.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the workspace cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics when a work-buffer byte count is not representable.
    pub fn scratch(&self, batch_capacity: usize) -> Result<JetScratch<F>, AllocationError> {
        let lanes = batch_capacity.max(1);
        let reserve = |bytes: usize, context: &'static str| -> Result<Vec<u8>, AllocationError> {
            crate::geometry::checked_buffer_len(context, bytes);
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
        let s = self.multiplicity;
        // Every product this plan runs is `s × s` rows truncated to `s`;
        // `new_for_auto` caches every transform size `Auto` can request
        // without constructing unused small-size plans.
        let convolution =
            ConvolutionScratch::<F>::new_for_auto(s.max(1), s.max(1), batch_capacity.max(1))?;
        let levels = recursion_depth(self.max_coefficients);
        let slot_bytes = rows_bytes(
            "JetPlan::scratch: recursion slot bytes",
            s,
            batch_capacity.max(1),
            F::BYTES,
        );
        crate::geometry::checked_capacity::<Vec<u8>>(
            "JetPlan::scratch: recursion slots",
            4 * levels,
        );
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(4 * levels)
            .map_err(|_| AllocationError {
                context: "jet recursion slots",
                elements: 4 * levels,
                element_size: core::mem::size_of::<Vec<u8>>(),
            })?;
        for _ in 0..4 * levels {
            slots.push(reserve(slot_bytes, "jet recursion slot")?);
        }
        Ok(JetScratch {
            max_batch: batch_capacity,
            multiplicity: s,
            convolution,
            slots,
            scalar_input: reserve(
                rows_bytes("jet scalar input", self.max_coefficients, 1, F::BYTES),
                "jet scalar input",
            )?,
            scalar_output: reserve(
                rows_bytes("jet scalar output", s, 1, F::BYTES),
                "jet scalar output",
            )?,
            batch_input: reserve(
                rows_bytes("jet batch input", self.max_coefficients, lanes, F::BYTES),
                "jet batch input",
            )?,
        })
    }

    /// Translate scalar coefficients (low degree first) into `output`.
    ///
    /// # Panics
    ///
    /// Panics when the input exceeds the prepared coefficient bound, when
    /// `output` does not hold exactly `multiplicity` elements, or when the
    /// scratch does not match this plan. Every check runs before the scalar
    /// staging buffers are taken, so a rejected call leaves the scratch
    /// reusable.
    pub fn evaluate_into(
        &self,
        coefficients: &[Elem<F>],
        scratch: &mut JetScratch<F>,
        output: &mut [Elem<F>],
    ) {
        let count = coefficients.len();
        let input_bytes = rows_bytes("JetPlan::evaluate_into: coefficients", count, 1, F::BYTES);
        let output_bytes = output.len().checked_mul(F::BYTES).unwrap_or_else(|| {
            panic!("JetPlan::evaluate_into: output bytes exceeds the address space")
        });
        self.validate_batch(
            "JetPlan::evaluate_into",
            input_bytes,
            count,
            1,
            scratch,
            output_bytes,
        );
        assert!(
            scratch.scalar_input.len() >= input_bytes,
            "JetPlan::evaluate_into: scalar-input staging is smaller than the request"
        );
        assert!(
            scratch.scalar_output.len()
                >= rows_bytes(
                    "JetPlan::evaluate_into: scalar output",
                    self.multiplicity,
                    1,
                    F::BYTES
                ),
            "JetPlan::evaluate_into: scalar-output staging is smaller than the request"
        );
        let mut input = core::mem::take(&mut scratch.scalar_input);
        let mut staged = core::mem::take(&mut scratch.scalar_output);
        for (destination, value) in input[..input_bytes]
            .chunks_exact_mut(F::BYTES)
            .zip(coefficients)
        {
            F::encode(destination, *value);
        }
        self.evaluate_batch_into(&input[..input_bytes], count, 1, scratch, &mut staged[..]);
        for (source, destination) in staged[..self.multiplicity * F::BYTES]
            .chunks_exact(F::BYTES)
            .zip(output.iter_mut())
        {
            *destination = F::decode(source);
        }
        scratch.scalar_input = input;
        scratch.scalar_output = staged;
    }

    /// Translate coefficient-major batched lane rows into `output`.
    ///
    /// `coefficients` holds `coefficient_count` rows of `batch` lanes;
    /// `output` receives exactly `multiplicity` rows in the same layout.
    /// Trailing input rows beyond the plan's capacity are rejected, not
    /// truncated.
    ///
    /// # Panics
    ///
    /// Panics when the input exceeds the prepared coefficient bound, or for
    /// a batch, length, or scratch mismatch, before any mutation of `output`
    /// and before any staging buffer is taken.
    pub fn evaluate_batch_into(
        &self,
        coefficients: &[u8],
        coefficient_count: usize,
        batch: usize,
        scratch: &mut JetScratch<F>,
        output: &mut [u8],
    ) {
        self.validate_batch(
            "JetPlan::evaluate_batch_into",
            coefficients.len(),
            coefficient_count,
            batch,
            scratch,
            output.len(),
        );
        if self.multiplicity == 0 || batch == 0 {
            return;
        }
        // A characteristic-two row without padding bits is already canonical,
        // so the direct path needs no staging buffer: it reads the caller's
        // rows in place for zero-point truncation and the recursion alike.
        if canonical_raw_lanes::<F>() {
            self.run_translation(coefficients, coefficient_count, batch, output, scratch);
            return;
        }
        // Run through a canonicalizing copy: the caller's raw lane bytes
        // never reach a packed kernel.
        let input_bytes_total = rows_bytes(
            "JetPlan::evaluate_batch_into: batch input",
            coefficient_count,
            batch,
            F::BYTES,
        );
        let mut staged = core::mem::take(&mut scratch.batch_input);
        ops::canonicalize_into::<F>(&mut staged[..input_bytes_total], coefficients);
        self.run_translation(
            &staged[..input_bytes_total],
            coefficient_count,
            batch,
            output,
            scratch,
        );
        scratch.batch_input = staged;
    }

    /// Translate coefficient-major batched lane rows whose encodings are
    /// already canonical, without an input staging copy.
    ///
    /// Crate-internal companion of [`JetPlan::evaluate_batch_into`] for a
    /// caller that already canonicalized the rows — the remainder tree's
    /// output. It shares the same validation and the same
    /// scratch and length panics; only the canonicalizing copy is skipped.
    pub(crate) fn evaluate_canonical_batch_into(
        &self,
        coefficients: &[u8],
        coefficient_count: usize,
        batch: usize,
        scratch: &mut JetScratch<F>,
        output: &mut [u8],
    ) {
        self.validate_batch(
            "JetPlan::evaluate_batch_into",
            coefficients.len(),
            coefficient_count,
            batch,
            scratch,
            output.len(),
        );
        if self.multiplicity == 0 || batch == 0 {
            return;
        }
        self.run_translation(coefficients, coefficient_count, batch, output, scratch);
    }

    /// Validate one batch request in full, before any mutation or staging
    /// take. `operation` names the public entry point in panic messages.
    fn validate_batch(
        &self,
        operation: &'static str,
        coefficients_len: usize,
        coefficient_count: usize,
        batch: usize,
        scratch: &JetScratch<F>,
        output_len: usize,
    ) {
        assert!(
            batch <= scratch.max_batch,
            "{operation}: lane capacity needs {batch}, scratch holds {}",
            scratch.max_batch
        );
        assert!(
            scratch.multiplicity == self.multiplicity,
            "{operation}: scratch multiplicity does not match this plan"
        );
        assert!(
            coefficient_count <= self.max_coefficients,
            "{operation}: coefficients need {coefficient_count}, the plan holds {}",
            self.max_coefficients
        );
        let input_bytes = rows_bytes(operation, coefficient_count, batch, F::BYTES);
        crate::geometry::require_bytes(operation, input_bytes, coefficients_len);
        let output_bytes = rows_bytes(operation, self.multiplicity, batch, F::BYTES);
        crate::geometry::require_bytes(operation, output_bytes, output_len);

        // Staging buffers and recursion slots are part of the layout: a
        // scratch built for a different plan shape must be rejected here,
        // before `evaluate_into` takes its scalar buffers.
        let slot_bytes = rows_bytes(operation, self.multiplicity, batch, F::BYTES);
        let levels = recursion_depth(self.max_coefficients);
        assert!(
            levels == 0
                || (scratch.slots.len() >= 4 * levels && scratch.slots[0].len() >= slot_bytes),
            "{operation}: scratch recursion slots are smaller than the request"
        );
        assert!(
            scratch.batch_input.len() >= input_bytes,
            "{operation}: batch-input staging is smaller than the request"
        );
    }

    /// The translation proper, over canonical input rows.
    fn run_translation(
        &self,
        coefficients: &[u8],
        coefficient_count: usize,
        batch: usize,
        output: &mut [u8],
        scratch: &mut JetScratch<F>,
    ) {
        let row_bytes = batch * F::BYTES;
        if self.point.is_zero() {
            // Translation by zero is truncation: copy the low s rows and
            // zero-pad — no convolution at all.
            let kept = self.multiplicity.min(coefficient_count) * row_bytes;
            output[..kept].copy_from_slice(&coefficients[..kept]);
            output[kept..].fill(0);
            return;
        }
        if coefficient_count == 0 {
            // The empty polynomial translates to the empty jet.
            output.fill(0);
            return;
        }
        if coefficient_count == 1 {
            // f = c0: the jet is c0 followed by zeros.
            output[..row_bytes].copy_from_slice(&coefficients[..row_bytes]);
            output[row_bytes..].fill(0);
            return;
        }
        // A translation of a `count`-coefficient polynomial has at most
        // `count` nonzero coefficients, so the recursion below carries
        // `min(s, count)` live orders: subtree work is bounded by the
        // subtree's size, never by the full multiplicity.
        let orders = self.multiplicity.min(coefficient_count);
        self.translate(
            coefficients,
            coefficient_count,
            batch,
            output,
            0,
            orders,
            scratch,
        );
    }

    /// The divide-and-conquer translation, writing `orders` rows into
    /// `target` and zeroing any rows beyond within the target's length.
    ///
    /// `orders` is the live order count: at most the multiplicity and at
    /// most `count`, since a translation preserves length. Every product
    /// below works on `min(orders, operand coefficients)` rows, so the
    /// leaves never pay for the full multiplicity.
    #[allow(clippy::too_many_arguments)]
    fn translate(
        &self,
        coefficients: &[u8],
        count: usize,
        batch: usize,
        target: &mut [u8],
        depth: usize,
        orders: usize,
        scratch: &mut JetScratch<F>,
    ) {
        if count <= HORNER_BASE {
            self.horner_jet(coefficients, count, batch, target, orders);
            return;
        }
        let row_bytes = batch * F::BYTES;
        let orders_bytes = orders * row_bytes;
        // h = the largest power of two strictly below the length.
        let split = count
            .checked_next_power_of_two()
            .expect("count above the base")
            .checked_shr(1)
            .expect("count above the base");
        debug_assert!(split < count);
        let power = &self.powers[split.trailing_zeros() as usize];

        // Four fixed slots at this depth: the two child translations, the
        // broadcast power, and the product. Siblings never alias.
        let mut low = core::mem::take(&mut scratch.slots[4 * depth]);
        let mut high = core::mem::take(&mut scratch.slots[4 * depth + 1]);
        let mut broadcast = core::mem::take(&mut scratch.slots[4 * depth + 2]);
        let mut product = core::mem::take(&mut scratch.slots[4 * depth + 3]);

        // A translation of each half has at most the half's coefficients.
        let low_orders = orders.min(split);
        let high_orders = orders.min(count - split);
        self.translate(
            &coefficients[..split * row_bytes],
            split,
            batch,
            &mut low[..low_orders * row_bytes],
            depth + 1,
            low_orders,
            scratch,
        );
        self.translate(
            &coefficients[split * row_bytes..],
            count - split,
            batch,
            &mut high[..high_orders * row_bytes],
            depth + 1,
            high_orders,
            scratch,
        );

        // target = f0(a+T) + (a+T)^h · f1(a+T) mod T^orders. The power is
        // precomputed mod T^s; its first `orders` rows are exactly the
        // power mod T^orders, and low coefficients of a product depend only
        // on low coefficients of the operands, so the truncated operands
        // give the correct truncated product.
        for degree in 0..orders {
            for lane in 0..batch {
                let source = degree * F::BYTES;
                let destination = degree * row_bytes + lane * F::BYTES;
                broadcast[destination..destination + F::BYTES]
                    .copy_from_slice(&power[source..source + F::BYTES]);
            }
        }
        let product_rows = if high_orders == 0 { 0 } else { orders };
        multiply_rows_into::<F>(
            &mut product[..product_rows * row_bytes],
            &broadcast[..orders * row_bytes],
            orders,
            &high[..high_orders * row_bytes],
            high_orders,
            batch,
            orders,
            &mut scratch.convolution,
        )
        .expect("prepared jet product geometry");

        target[..low_orders * row_bytes].copy_from_slice(&low[..low_orders * row_bytes]);
        target[low_orders * row_bytes..orders_bytes].fill(0);
        ops::add_assign::<F>(
            &mut target[..orders_bytes],
            &product[..product_rows * row_bytes],
        );
        // Rows between the live orders and the caller's target length stay
        // zero (nonempty only at the top level, where the target is the
        // full `s`-row output).
        target[orders_bytes..].fill(0);

        scratch.slots[4 * depth] = low;
        scratch.slots[4 * depth + 1] = high;
        scratch.slots[4 * depth + 2] = broadcast;
        scratch.slots[4 * depth + 3] = product;
    }

    /// The division-free Horner jet kernel, in place over lane rows.
    ///
    /// For descending coefficients and descending orders:
    /// `jet[j] = a·jet[j] + jet[j−1]`, `jet[0] = a·jet[0] + c`. Every row
    /// operation composes `fgf` kernels with the prepared point; no
    /// multiplication instruction is re-implemented here.
    fn horner_jet(
        &self,
        coefficients: &[u8],
        count: usize,
        batch: usize,
        target: &mut [u8],
        orders: usize,
    ) {
        let row_bytes = batch * F::BYTES;
        target[..orders * row_bytes].fill(0);
        if count == 0 || orders == 0 {
            target[orders * row_bytes..].fill(0);
            return;
        }
        if batch == 1 {
            let point = self.point;
            let lead = F::decode(&coefficients[(count - 1) * F::BYTES..][..F::BYTES]);
            F::encode(&mut target[..F::BYTES], lead);
            for step in 1..count {
                let coefficient = count - 1 - step;
                let max_order = step.min(orders - 1);
                for order in (1..=max_order).rev() {
                    let prev_start = (order - 1) * F::BYTES;
                    let curr_start = order * F::BYTES;
                    let lower = F::decode(&target[prev_start..prev_start + F::BYTES]);
                    let current = F::decode(&target[curr_start..curr_start + F::BYTES]);
                    F::encode(
                        &mut target[curr_start..curr_start + F::BYTES],
                        point.mul(current).add(lower),
                    );
                }
                let head = F::decode(&target[..F::BYTES]);
                let value = F::decode(&coefficients[coefficient * F::BYTES..][..F::BYTES]);
                F::encode(&mut target[..F::BYTES], point.mul(head).add(value));
            }
            target[orders * F::BYTES..].fill(0);
            return;
        }
        let lead_start = (count - 1) * row_bytes;
        target[..row_bytes].copy_from_slice(&coefficients[lead_start..lead_start + row_bytes]);
        for step in 1..count {
            let coefficient = count - 1 - step;
            let source = coefficient * row_bytes;
            let max_order = step.min(orders - 1);
            for order in (1..=max_order).rev() {
                let (lower, current) = {
                    let (head, tail) = target.split_at_mut(order * row_bytes);
                    (&head[(order - 1) * row_bytes..], &mut tail[..row_bytes])
                };
                ops::mul_assign_with::<F>(current, &self.prepared_point);
                ops::add_assign::<F>(current, lower);
            }
            ops::mul_assign_with::<F>(&mut target[..row_bytes], &self.prepared_point);
            ops::add_assign::<F>(
                &mut target[..row_bytes],
                &coefficients[source..source + row_bytes],
            );
        }
        // Orders between `orders` and the multiplicity stay zero: a
        // translation of a `count`-coefficient polynomial has at most
        // `count` coefficients and `orders` already covers them.
        target[orders * row_bytes..].fill(0);
    }

    /// `(a + T)^(2^k) mod T^s` for every split the recursion can take.
    fn compute_powers(
        point: Elem<F>,
        multiplicity: usize,
        max_coefficients: usize,
        external_scratch: Option<&mut ConvolutionScratch<F>>,
    ) -> Result<Vec<Vec<u8>>, AllocationError> {
        let depth = recursion_depth(max_coefficients);
        let s_bytes = rows_bytes("jet translation power rows", multiplicity, 1, F::BYTES);
        let mut owned_scratch = None;
        let use_conv = if let Some(s) = &external_scratch {
            s.max_left() >= multiplicity && s.max_right() >= multiplicity && s.max_batch() >= 1
        } else {
            let min_full = auto_min_transform_full_size::<F>(1);
            let threshold = karatsuba_crossover::<F>().min(min_full.div_ceil(2));
            if multiplicity >= threshold {
                owned_scratch = Some(ConvolutionScratch::<F>::new_for_auto(
                    multiplicity,
                    multiplicity,
                    1,
                )?);
                true
            } else {
                false
            }
        };
        let mut convolution = if use_conv {
            external_scratch.or(owned_scratch.as_mut())
        } else {
            None
        };
        let mut scratch_product = zeroed(s_bytes, "jet translation power product")?;
        let mut current_poly = Polynomial::<F>::zero();
        let mut squared_poly = Polynomial::<F>::zero();
        let mut powers = Vec::new();
        powers
            .try_reserve_exact(depth)
            .map_err(|_| AllocationError {
                context: "jet translation powers",
                elements: depth,
                element_size: core::mem::size_of::<Vec<u8>>(),
            })?;
        // p_0 = a + T, truncated: coefficient row 0 is `a`, row 1 is one.
        let mut current = zeroed(s_bytes, "jet translation power rows")?;
        F::encode(&mut current[..F::BYTES], point);
        if multiplicity > 1 {
            F::encode(&mut current[F::BYTES..2 * F::BYTES], Elem::<F>::ONE);
        }
        for level in 0..depth {
            if level > 0 {
                if let Some(scratch) = convolution.as_deref_mut() {
                    multiply_rows_into::<F>(
                        &mut scratch_product,
                        &current,
                        multiplicity,
                        &current,
                        multiplicity,
                        1,
                        multiplicity,
                        scratch,
                    )?;
                    current.copy_from_slice(&scratch_product);
                } else {
                    current_poly.assign_packed(&current)?;
                    if characteristic::<F>() == 2 {
                        current_poly.square_into(&mut squared_poly)?;
                        squared_poly.truncate(multiplicity);
                    } else {
                        current_poly.multiply_truncated_into(
                            &current_poly,
                            multiplicity,
                            &mut squared_poly,
                        )?;
                    }
                    let packed = squared_poly.as_packed();
                    current[..packed.len()].copy_from_slice(packed);
                    current[packed.len()..].fill(0);
                }
            }
            // The level takes its own copy (one fallible allocation per
            // level); `current` keeps the live value for the next squaring.
            let mut level_rows = zeroed(s_bytes, "jet translation power rows")?;
            level_rows.copy_from_slice(&current);
            powers.push(level_rows);
        }
        Ok(powers)
    }
}

/// A zero-filled buffer reserved fallibly.
fn zeroed(bytes: usize, context: &'static str) -> Result<Vec<u8>, AllocationError> {
    crate::geometry::checked_buffer_len(context, bytes);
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
}

/// Whether every raw lane encoding is already canonical, so staging is a
/// byte copy: a binary row whose storage width is exactly its degree carries
/// no padding bits and every bit pattern is a field element. Prime and padded
/// binary rows alias other values and must be canonicalized first.
pub(crate) fn canonical_raw_lanes<F: PolynomialField>() -> bool {
    characteristic::<F>() == 2 && F::STORAGE_BITS == <F as fgf::Field>::DEGREE
}

/// The number of recursion levels a translation of `max_coefficients`
/// coefficients can reach.
fn recursion_depth(max_coefficients: usize) -> usize {
    if max_coefficients <= 1 {
        return 0;
    }
    // Splits reach every power of two strictly below the capacity: one
    // power (and so one recursion level) per bit below the top.
    (max_coefficients - 1).ilog2() as usize + 1
}

impl<F: PolynomialField> core::fmt::Debug for JetPlan<F> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("JetPlan")
            .field("multiplicity", &self.multiplicity)
            .field("max_coefficients", &self.max_coefficients)
            .field("power_levels", &self.powers.len())
            .finish_non_exhaustive()
    }
}

impl<F: PolynomialField> core::fmt::Debug for JetScratch<F> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("JetScratch")
            .field("max_batch", &self.max_batch)
            .field("multiplicity", &self.multiplicity)
            .field("slots", &self.slots.len())
            .finish_non_exhaustive()
    }
}
