//! Multiplicity-weighted multipoint evaluation.
//!
//! The composition: reduce the input modulo each point's weighted modulus
//! `(X − a_i)^{s_i}` through the ring's remainder tree — one descent for
//! the whole request — then translate each leaf remainder at its own point
//! with a prepared jet. The bridge `f mod (X − a)^s` followed by
//! `X = a + T` yields exactly `f(a + T) mod T^s`, so leaf `i`'s translation
//! is the vector of Hasse derivatives `D^[j]f(a_i)` for `j < s_i`, written
//! straight into the caller's output range. A remainder modulo `X − a`
//! alone would carry only the value, which is why no order above zero is
//! ever produced by a simple-point evaluator here.

use alloc::vec::Vec;

use super::lane::{
    LaneScratch, evaluate_lane_jet_packed_into, evaluate_lane_packed_into, pack_points_padded,
};
use super::multipoint::MULTIPOINT_LANE_STEP_CROSSOVER;
use crate::error::{AllocationError, RemainderError};
use crate::eval::{RemainderScratch, RemainderTree};
use crate::jet::plan::canonical_raw_lanes;
use crate::jet::{JetPlan, JetScratch};
use crate::poly::convolution::auto_min_transform_full_size;
use crate::poly::karatsuba::karatsuba_crossover;
use crate::poly::{ConvolutionScratch, Polynomial, PolynomialField};
use fgf::{Elem, FieldElem, ops};

/// Work bound (`points * coefficients * multiplicity`) at or below which
/// uniform multi-order evaluation runs simultaneous lane-parallel Horner-jet
/// instead of the remainder tree and per-point jets. Tunable via native
/// paired sweeps.
const MULTIPLICITY_HORNER_JET_STEP_CROSSOVER: usize = 524_288;

/// Largest uniform multiplicity pre-allocated for lane-parallel Horner-jet.
const MAX_LANE_JET_MULTIPLICITY: usize = 64;

/// A prepared weighted multipoint evaluation request.
///
/// Construction builds the remainder tree and per-point jets only when the
/// request exceeds the lane-parallel Horner or simultaneous Horner-jet route
/// bounds. Execution is either the lane-parallel route or a remainder descent
/// plus one prepared jet per positive-weight point, and a warmed run with
/// prepared scratch allocates nothing.
///
/// Zero multiplicities contribute empty ranges and build no jet. Repeated
/// points stay separate in caller order. There is no `W ≤ field order`
/// restriction: multiplicity is not a count of distinct field elements.
pub struct MultiplicityPlan<F: PolynomialField> {
    points: Vec<Elem<F>>,
    packed_points: Vec<u8>,
    multiplicities: Vec<usize>,
    offsets: Vec<usize>,
    max_coefficients: usize,
    total_weight: usize,
    /// Number of points with positive multiplicity.
    jet_count: usize,
    /// `Some(s)` when every point carries the same positive multiplicity `s`.
    uniform_multiplicity: Option<usize>,
    /// `None` when the request always routes to lane-parallel Horner /
    /// simultaneous Horner-jet.
    tree: Option<RemainderTree<F>>,
    /// One jet per positive-weight point, parallel to `points` (empty when
    /// `tree` is `None`).
    jets: Vec<Option<JetPlan<F>>>,
    /// Index into the distinct-multiplicity scratch slots, per point (empty
    /// when `tree` is `None`).
    jet_slot: Vec<usize>,
    /// The distinct multiplicities, in first-appearance order.
    distinct_multiplicities: Vec<usize>,
}

/// Reusable evaluation workspace.
///
/// Holds the optional remainder-tree scratch, the leaf-remainder staging
/// buffer, one jet scratch per distinct multiplicity (jet scratch is
/// layout-only — never point-dependent — so all jets sharing a multiplicity
/// share one), and the lane-parallel Horner / Horner-jet buffers.
pub struct MultiplicityScratch<F: PolynomialField> {
    max_batch: usize,
    max_coefficients: usize,
    total_weight: usize,
    /// The distinct multiplicities, first-appearance order — the jet-slot
    /// layout this scratch serves. Equal weight, capacity, and batch do
    /// not make a scratch reusable across plans with different slot maps.
    distinct_multiplicities: Vec<usize>,
    remainder_scratch: Option<RemainderScratch<F>>,
    /// `W` rows of `max_batch` lanes: the tree output, staged leaf by leaf.
    remainders: Vec<u8>,
    /// One per distinct multiplicity.
    jet_scratches: Vec<JetScratch<F>>,
    /// Scalar staging: input coefficients and output values at batch one.
    scalar_input: Vec<u8>,
    scalar_output: Vec<u8>,
    /// The lane-parallel Horner and Horner-jet buffers.
    lane: LaneScratch<F>,
}

impl<F: PolynomialField> MultiplicityPlan<F> {
    /// Prepare the request `points[i]` with weight `multiplicities[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when a construction buffer cannot be
    /// reserved.
    ///
    /// # Panics
    ///
    /// Panics when the slices disagree in length or a geometry count cannot
    /// be represented.
    pub fn new(
        points: &[Elem<F>],
        multiplicities: &[usize],
        max_coefficients: usize,
    ) -> Result<Self, AllocationError> {
        crate::geometry::require_len(
            "MultiplicityPlan::new: multiplicities",
            points.len(),
            multiplicities.len(),
        );
        let mut offsets = reserved(points.len() + 1, "multiplicity offsets")?;
        let mut total_weight = 0_usize;
        let mut jet_count = 0_usize;
        let mut distinct_multiplicities = Vec::new();
        let mut has_zero = false;
        offsets.push(0);
        for &weight in multiplicities {
            total_weight = total_weight.checked_add(weight).unwrap_or_else(|| {
                panic!("MultiplicityPlan::new: total multiplicity weight exceeds the address space")
            });
            offsets.push(total_weight);
            if weight == 0 {
                has_zero = true;
            } else {
                jet_count += 1;
                if !distinct_multiplicities.contains(&weight) {
                    distinct_multiplicities.push(weight);
                }
            }
        }
        let uniform_multiplicity = if !has_zero && distinct_multiplicities.len() == 1 {
            Some(distinct_multiplicities[0])
        } else {
            None
        };

        // Store the points once: they are the field values every modulus
        // and point comparison reads.
        let mut stored_points = reserved(points.len(), "multiplicity points")?;
        stored_points.extend_from_slice(points);
        let mut weights = reserved(multiplicities.len(), "multiplicity weights")?;
        weights.extend_from_slice(multiplicities);

        let packed_points = if uniform_multiplicity.is_some() {
            pack_points_padded::<F>(&stored_points)?
        } else {
            Vec::new()
        };

        let lane_only = match uniform_multiplicity {
            Some(1) => {
                stored_points.len().saturating_mul(max_coefficients)
                    <= MULTIPOINT_LANE_STEP_CROSSOVER
            }
            Some(s) if (2..=MAX_LANE_JET_MULTIPLICITY).contains(&s) => {
                stored_points
                    .len()
                    .saturating_mul(max_coefficients)
                    .saturating_mul(s)
                    <= MULTIPLICITY_HORNER_JET_STEP_CROSSOVER
            }
            _ => false,
        };
        if lane_only {
            return Ok(Self {
                points: stored_points,
                packed_points,
                multiplicities: weights,
                offsets,
                max_coefficients,
                total_weight,
                jet_count,
                uniform_multiplicity,
                tree: None,
                jets: Vec::new(),
                jet_slot: Vec::new(),
                distinct_multiplicities,
            });
        }

        let (tree, jets, jet_slot) = Self::build_tree_and_jets(
            &stored_points,
            &weights,
            &distinct_multiplicities,
            max_coefficients,
        )?;
        Ok(Self {
            points: stored_points,
            packed_points,
            multiplicities: weights,
            offsets,
            max_coefficients,
            total_weight,
            jet_count,
            uniform_multiplicity,
            tree: Some(tree),
            jets,
            jet_slot,
            distinct_multiplicities,
        })
    }

    /// Build the remainder tree and per-point jets sharing one
    /// [`ConvolutionScratch`] across all jet constructions.
    #[allow(clippy::type_complexity)]
    fn build_tree_and_jets(
        stored_points: &[Elem<F>],
        multiplicities: &[usize],
        distinct_multiplicities: &[usize],
        max_coefficients: usize,
    ) -> Result<(RemainderTree<F>, Vec<Option<JetPlan<F>>>, Vec<usize>), AllocationError> {
        // Weighted moduli (X − a)^s, by exponentiation through univariate
        // products; weight zero is the constant one and gets an empty range.
        let mut moduli = reserved(stored_points.len(), "weighted moduli")?;
        for (point, &weight) in stored_points.iter().zip(multiplicities) {
            moduli.push(Self::weighted_modulus(*point, weight)?);
        }
        let tree = RemainderTree::new(&moduli, max_coefficients)
            .map_err(RemainderError::into_allocation)?;

        // Share one ConvolutionScratch across all JetPlan constructions.
        let max_weight = distinct_multiplicities.iter().copied().max().unwrap_or(0);
        let min_full = auto_min_transform_full_size::<F>(1);
        let jet_threshold = karatsuba_crossover::<F>().min(min_full.div_ceil(2));
        let mut jet_conv = if max_weight > 1 && max_weight >= jet_threshold {
            Some(ConvolutionScratch::<F>::new_for_auto(
                max_weight, max_weight, 1,
            )?)
        } else {
            None
        };

        // One jet per positive weight; scratch slots keyed by distinct
        // multiplicity, first appearance order.
        let mut jets = reserved(stored_points.len(), "multiplicity jets")?;
        let mut jet_slot = reserved(stored_points.len(), "multiplicity jet slots")?;
        for (&point, &weight) in stored_points.iter().zip(multiplicities) {
            if weight == 0 {
                jets.push(None);
                jet_slot.push(usize::MAX);
                continue;
            }
            let slot = distinct_multiplicities
                .iter()
                .position(|&s| s == weight)
                .expect("positive multiplicity recorded");
            // The leaf remainder has exactly `weight` coefficients, so the
            // jet never sees more than that.
            jets.push(Some(JetPlan::new_with_scratch(
                point,
                weight,
                weight,
                jet_conv.as_mut(),
            )?));
            jet_slot.push(slot);
        }
        Ok((tree, jets, jet_slot))
    }

    /// Prepare a uniform request: every point at the same multiplicity.
    ///
    /// # Errors
    ///
    /// As [`MultiplicityPlan::new`].
    pub fn uniform(
        points: &[Elem<F>],
        multiplicity: usize,
        max_coefficients: usize,
    ) -> Result<Self, AllocationError> {
        let mut weights = reserved(points.len(), "multiplicity weights")?;
        weights.resize(points.len(), multiplicity);
        Self::new(points, &weights, max_coefficients)
    }

    /// The prepared points, in caller order.
    #[must_use]
    pub fn points(&self) -> &[Elem<F>] {
        &self.points
    }

    /// The prepared multiplicities, in caller order.
    #[must_use]
    pub fn multiplicities(&self) -> &[usize] {
        &self.multiplicities
    }

    /// Output offsets: `offsets[0] = 0`, `offsets[i+1] = offsets[i] +
    /// multiplicities[i]`. Output position `offsets[i] + j` is
    /// `D^[j]f(a_i)`.
    #[must_use]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// The number of jets: points with a positive multiplicity.
    #[must_use]
    pub fn jet_count(&self) -> usize {
        self.jet_count
    }
    /// The total output weight `W = Σ multiplicities[i]`.
    #[must_use]
    pub fn total_weight(&self) -> usize {
        self.total_weight
    }

    /// Build scratch for batches of up to `batch_capacity` lanes.
    ///
    /// `scratch(0)` is a valid empty-batch capacity; scalar execution
    /// requires at least one lane.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when a workspace cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics when a geometry count cannot be represented, or if a jet
    /// scratch cannot be built for a multiplicity this plan itself just
    /// validated — an internal invariant, never a caller input.
    pub fn scratch(
        &self,
        batch_capacity: usize,
    ) -> Result<MultiplicityScratch<F>, AllocationError> {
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
        // Validate every staging size under this plan's own name before the
        // remainder tree builds its workspace.
        let remainder_bytes = self
            .total_weight
            .checked_mul(lanes)
            .and_then(|rows| rows.checked_mul(F::BYTES))
            .unwrap_or_else(|| {
                panic!(
                    "MultiplicityPlan::scratch: leaf remainder staging exceeds the address space"
                )
            });
        crate::geometry::checked_buffer_len(
            "MultiplicityPlan::scratch: leaf remainder staging",
            remainder_bytes,
        );
        let input_bytes = self
            .max_coefficients
            .checked_mul(F::BYTES)
            .unwrap_or_else(|| {
                panic!("MultiplicityPlan::scratch: scalar input staging exceeds the address space")
            });
        crate::geometry::checked_buffer_len(
            "MultiplicityPlan::scratch: scalar input staging",
            input_bytes,
        );
        let output_bytes = self.total_weight.checked_mul(F::BYTES).unwrap_or_else(|| {
            panic!("MultiplicityPlan::scratch: scalar output staging exceeds the address space")
        });
        crate::geometry::checked_buffer_len(
            "MultiplicityPlan::scratch: scalar output staging",
            output_bytes,
        );
        let (remainder_scratch, remainders, jet_scratches) = if let Some(ref tree) = self.tree {
            let remainder_scratch = tree.scratch(batch_capacity)?;
            let mut jet_scratches = Vec::with_capacity(self.distinct_multiplicities.len());
            for &weight in &self.distinct_multiplicities {
                let jet = self
                    .jets
                    .iter()
                    .flatten()
                    .find(|jet| jet.multiplicity() == weight)
                    .expect("every distinct multiplicity has a jet");
                jet_scratches.push(jet.scratch(batch_capacity)?);
            }
            (
                Some(remainder_scratch),
                reserve(remainder_bytes, "leaf remainder staging")?,
                jet_scratches,
            )
        } else {
            (None, Vec::new(), Vec::new())
        };
        let mut lane = LaneScratch::new();
        match self.uniform_multiplicity {
            Some(s) if (2..=MAX_LANE_JET_MULTIPLICITY).contains(&s) => {
                lane.ensure_jet(self.points.len(), s)?;
            }
            _ => {
                lane.ensure(self.points.len())?;
            }
        }
        Ok(MultiplicityScratch {
            max_batch: batch_capacity,
            max_coefficients: self.max_coefficients,
            total_weight: self.total_weight,
            distinct_multiplicities: self.distinct_multiplicities.clone(),
            remainder_scratch,
            remainders,
            jet_scratches,
            scalar_input: reserve(input_bytes, "scalar input staging")?,
            scalar_output: reserve(output_bytes, "scalar output staging")?,
            lane,
        })
    }

    /// Evaluate scalar coefficients (low degree first) into `output`.
    ///
    /// # Errors
    ///
    /// As [`MultiplicityPlan::evaluate_batch_into`] at batch one.
    ///
    /// # Panics
    ///
    /// Panics when the input exceeds the plan's prepared coefficient bound,
    /// when `output` does not hold exactly `total_weight` elements, or when
    /// the scratch does not match this plan. Every check runs before the
    /// scalar staging buffers are taken, so a rejected call leaves the
    /// scratch reusable.
    pub fn evaluate_into(
        &self,
        coefficients: &[Elem<F>],
        scratch: &mut MultiplicityScratch<F>,
        output: &mut [Elem<F>],
    ) -> Result<(), AllocationError> {
        let count = coefficients.len();
        let input_bytes = count.checked_mul(F::BYTES).unwrap_or_else(|| {
            panic!("MultiplicityPlan::evaluate_into: scalar coefficients exceeds the address space")
        });
        let output_bytes = self.total_weight.checked_mul(F::BYTES).unwrap_or_else(|| {
            panic!(
                "MultiplicityPlan::evaluate_into: scalar output staging exceeds the address space"
            )
        });
        self.validate_request(
            "MultiplicityPlan::evaluate_into",
            count,
            1,
            output_bytes,
            scratch,
        );
        crate::geometry::require_len(
            "MultiplicityPlan::evaluate_into: output",
            self.total_weight,
            output.len(),
        );
        assert!(
            scratch.scalar_input.len() >= input_bytes,
            "MultiplicityPlan::evaluate_into: scalar-input staging is smaller than the request"
        );
        assert!(
            scratch.scalar_output.len() >= output_bytes,
            "MultiplicityPlan::evaluate_into: scalar-output staging is smaller than the request"
        );
        let mut input = core::mem::take(&mut scratch.scalar_input);
        let mut staged = core::mem::take(&mut scratch.scalar_output);
        for (destination, value) in input[..input_bytes]
            .chunks_exact_mut(F::BYTES)
            .zip(coefficients)
        {
            F::encode(destination, *value);
        }
        let result = self.run_evaluation(
            &input[..input_bytes],
            count,
            1,
            true,
            scratch,
            &mut staged[..],
        );
        if result.is_ok() {
            for (source, destination) in staged[..output_bytes]
                .chunks_exact(F::BYTES)
                .zip(output.iter_mut())
            {
                *destination = F::decode(source);
            }
        }
        scratch.scalar_input = input;
        scratch.scalar_output = staged;
        result
    }

    /// Evaluate coefficient-major batched lane rows into `output`.
    ///
    /// `coefficients` holds `coefficient_count` rows of `batch` lanes;
    /// `output` receives `total_weight` rows in the same layout, row
    /// `offsets[i] + j` lane `l` holding `D^[j]f_l(a_i)` for lane `l`'s
    /// polynomial.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the lane route cannot reserve its
    /// working storage.
    ///
    /// # Panics
    ///
    /// Panics when the input exceeds the plan's prepared coefficient bound,
    /// for a batch, length, or scratch mismatch, before any mutation of
    /// `output` and before any staging buffer is taken.
    pub fn evaluate_batch_into(
        &self,
        coefficients: &[u8],
        coefficient_count: usize,
        batch: usize,
        scratch: &mut MultiplicityScratch<F>,
        output: &mut [u8],
    ) -> Result<(), AllocationError> {
        let row_bytes = batch.checked_mul(F::BYTES).unwrap_or_else(|| {
            panic!("MultiplicityPlan::evaluate_batch_into: lane bytes exceeds the address space")
        });
        let input_bytes = coefficient_count.checked_mul(row_bytes).unwrap_or_else(|| {
            panic!(
                "MultiplicityPlan::evaluate_batch_into: coefficient rows exceeds the address space"
            )
        });
        let output_bytes = self.total_weight.checked_mul(row_bytes).unwrap_or_else(|| {
            panic!("MultiplicityPlan::evaluate_batch_into: output rows exceeds the address space")
        });
        self.validate_request(
            "MultiplicityPlan::evaluate_batch_into",
            coefficient_count,
            batch,
            output_bytes,
            scratch,
        );
        crate::geometry::require_bytes(
            "MultiplicityPlan::evaluate_batch_into: coefficients",
            input_bytes,
            coefficients.len(),
        );
        crate::geometry::require_bytes(
            "MultiplicityPlan::evaluate_batch_into: output",
            output_bytes,
            output.len(),
        );
        if self.total_weight == 0 || batch == 0 {
            return Ok(());
        }

        self.run_evaluation(
            coefficients,
            coefficient_count,
            batch,
            false,
            scratch,
            output,
        )
    }

    /// Validate a batch request against both the plan and the scratch, in
    /// full, before any buffer is taken or written. `operation` names the
    /// public entry point in panic messages.
    fn validate_request(
        &self,
        operation: &'static str,
        coefficient_count: usize,
        batch: usize,
        output_bytes: usize,
        scratch: &MultiplicityScratch<F>,
    ) {
        assert!(
            batch <= scratch.max_batch,
            "{operation}: lane capacity needs {batch}, scratch holds {}",
            scratch.max_batch
        );
        assert!(
            coefficient_count <= self.max_coefficients,
            "{operation}: coefficients need {coefficient_count}, the plan holds {}",
            self.max_coefficients
        );
        assert!(
            coefficient_count <= scratch.max_coefficients,
            "{operation}: coefficients need {coefficient_count}, the scratch holds {}",
            scratch.max_coefficients
        );
        // Equal weight and capacities do not make a scratch reusable: the
        // jet slots are keyed by the distinct-multiplicity layout and the
        // remainder descent by the tree geometry.
        assert!(
            scratch.total_weight == self.total_weight
                && scratch.distinct_multiplicities == self.distinct_multiplicities
                && scratch.max_coefficients == self.max_coefficients,
            "{operation}: scratch layout does not match this plan"
        );
        match (&self.tree, &scratch.remainder_scratch) {
            (Some(tree), Some(remainder_scratch)) => {
                assert!(
                    tree.matches_scratch(remainder_scratch),
                    "{operation}: remainder-tree scratch does not match this plan"
                );
                assert!(
                    scratch.remainders.len() >= output_bytes,
                    "{operation}: leaf remainder staging is smaller than the request"
                );
            }
            (None, None) => {}
            _ => panic!("{operation}: remainder-tree scratch does not match this plan"),
        }
    }

    /// The validated evaluation: lane-parallel Horner / simultaneous
    /// Horner-jet for uniform requests within the step bounds, or one
    /// remainder descent followed by one prepared jet per positive-weight
    /// point.
    fn run_evaluation(
        &self,
        coefficients: &[u8],
        coefficient_count: usize,
        batch: usize,
        canonical_input: bool,
        scratch: &mut MultiplicityScratch<F>,
        output: &mut [u8],
    ) -> Result<(), AllocationError> {
        let row_bytes = batch * F::BYTES;
        let MultiplicityScratch {
            remainder_scratch,
            remainders,
            jet_scratches,
            scalar_input,
            scalar_output,
            lane,
            ..
        } = scratch;

        let can_lane = match self.uniform_multiplicity {
            Some(1) => {
                self.tree.is_none()
                    || (batch == 1
                        && self.points.len().saturating_mul(coefficient_count)
                            <= MULTIPOINT_LANE_STEP_CROSSOVER)
            }
            Some(s) if (2..=MAX_LANE_JET_MULTIPLICITY).contains(&s) => {
                self.tree.is_none()
                    || (batch == 1
                        && self
                            .points
                            .len()
                            .saturating_mul(coefficient_count)
                            .saturating_mul(s)
                            <= MULTIPLICITY_HORNER_JET_STEP_CROSSOVER)
            }
            _ => false,
        };
        if can_lane {
            let s = self.uniform_multiplicity.expect("uniform multiplicity");
            return self.run_lane_evaluation(
                coefficients,
                coefficient_count,
                batch,
                s,
                canonical_input,
                scalar_input,
                scalar_output,
                lane,
                output,
            );
        }

        // One descent carries every lane through every weighted modulus;
        // the tree canonicalizes the raw rows on entry.
        let tree = self
            .tree
            .as_ref()
            .expect("non-lane plan has remainder tree");
        let remainder_scratch = remainder_scratch
            .as_mut()
            .expect("non-lane scratch has remainder scratch");
        let remainder_bytes = self.total_weight.checked_mul(row_bytes).unwrap_or_else(|| {
            panic!("MultiplicityPlan::run_evaluation: output rows exceeds the address space")
        });
        tree.remainders_into(
            coefficients,
            coefficient_count,
            batch,
            remainder_scratch,
            &mut remainders[..remainder_bytes],
        );

        // Translate each positive-weight leaf into its output range. The
        // leaf remainder is already the jet's input, row for row.
        for (index, jet) in self.jets.iter().enumerate() {
            let Some(jet) = jet else {
                continue;
            };
            let start = self.offsets[index] * row_bytes;
            let length = self.multiplicities[index] * row_bytes;
            let jet_scratch = &mut jet_scratches[self.jet_slot[index]];
            // The remainder tree wrote canonical rows, so the jet translates
            // them directly instead of staging them again.
            jet.evaluate_canonical_batch_into(
                &remainders[start..start + length],
                self.multiplicities[index],
                batch,
                jet_scratch,
                &mut output[start..start + length],
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_lane_evaluation(
        &self,
        coefficients: &[u8],
        coefficient_count: usize,
        batch: usize,
        multiplicity: usize,
        canonical_input: bool,
        scalar_input: &mut [u8],
        scalar_output: &mut [u8],
        lane: &mut LaneScratch<F>,
        output: &mut [u8],
    ) -> Result<(), AllocationError> {
        let single_bytes = coefficient_count * F::BYTES;
        if batch == 1 {
            let input = if canonical_input || canonical_raw_lanes::<F>() {
                coefficients
            } else {
                ops::canonicalize_into::<F>(&mut scalar_input[..single_bytes], coefficients);
                &scalar_input[..single_bytes]
            };
            return if multiplicity == 1 {
                evaluate_lane_packed_into(
                    output,
                    input,
                    coefficient_count,
                    &self.points,
                    &self.packed_points,
                    lane,
                )
            } else {
                evaluate_lane_jet_packed_into(
                    output,
                    input,
                    coefficient_count,
                    &self.points,
                    &self.packed_points,
                    multiplicity,
                    lane,
                )
            };
        }
        // Batch > 1 on a lane-only plan (no remainder tree): gather and
        // canonicalize each lane into `scalar_input`, run lane-parallel
        // evaluation into `scalar_output`, and scatter back.
        let out_rows = self.total_weight;
        for lane_index in 0..batch {
            for degree in 0..coefficient_count {
                let source = (degree * batch + lane_index) * F::BYTES;
                let destination = degree * F::BYTES;
                scalar_input[destination..destination + F::BYTES]
                    .copy_from_slice(&coefficients[source..source + F::BYTES]);
            }
            ops::canonicalize_assign::<F>(&mut scalar_input[..single_bytes]);
            if multiplicity == 1 {
                evaluate_lane_packed_into(
                    &mut scalar_output[..out_rows * F::BYTES],
                    &scalar_input[..single_bytes],
                    coefficient_count,
                    &self.points,
                    &self.packed_points,
                    lane,
                )?;
            } else {
                evaluate_lane_jet_packed_into(
                    &mut scalar_output[..out_rows * F::BYTES],
                    &scalar_input[..single_bytes],
                    coefficient_count,
                    &self.points,
                    &self.packed_points,
                    multiplicity,
                    lane,
                )?;
            }
            for row in 0..out_rows {
                let source = row * F::BYTES;
                let destination = (row * batch + lane_index) * F::BYTES;
                output[destination..destination + F::BYTES]
                    .copy_from_slice(&scalar_output[source..source + F::BYTES]);
            }
        }
        Ok(())
    }

    /// The weighted modulus `(X − a)^weight`, `1` at weight zero.
    fn weighted_modulus(point: Elem<F>, weight: usize) -> Result<Polynomial<F>, AllocationError> {
        let base = Polynomial::from_coefficients(&[point.neg(), Elem::<F>::ONE])?;
        let mut result = Polynomial::one()?;
        let mut remaining = weight;
        let mut power = base;
        while remaining > 0 {
            if remaining & 1 != 0 {
                result = result.multiply(&power)?;
            }
            remaining >>= 1;
            if remaining > 0 {
                power = power.square()?;
            }
        }
        Ok(result)
    }
}

impl<F: PolynomialField> core::fmt::Debug for MultiplicityPlan<F> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("MultiplicityPlan")
            .field("points", &self.points.len())
            .field("total_weight", &self.total_weight)
            .field("max_coefficients", &self.max_coefficients)
            .finish_non_exhaustive()
    }
}

impl<F: PolynomialField> core::fmt::Debug for MultiplicityScratch<F> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("MultiplicityScratch")
            .field("max_batch", &self.max_batch)
            .field("total_weight", &self.total_weight)
            .field("jet_scratches", &self.jet_scratches.len())
            .finish_non_exhaustive()
    }
}

/// A vector with `capacity` slots reserved fallibly.
fn reserved<T>(capacity: usize, context: &'static str) -> Result<Vec<T>, AllocationError> {
    crate::geometry::checked_capacity::<T>(context, capacity);
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(capacity)
        .map_err(|_| AllocationError {
            context,
            elements: capacity,
            element_size: core::mem::size_of::<T>(),
        })?;
    Ok(buffer)
}
