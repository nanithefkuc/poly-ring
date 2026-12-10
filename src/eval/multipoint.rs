//! Subproduct-tree multipoint evaluation and Lagrange interpolation over
//! arbitrary point sets.
//!
//! The subproduct tree of `M(X) = ∏(X − α_i)` turns multipoint evaluation
//! into a remainder descent and interpolation into a divide-and-conquer
//! combination, both `O(M(n) log n)` against the `O(n²)` of per-point Horner
//! and incremental Newton. The leaf is `X − α_i`, not `X + α_i`: only the
//! former reduces to `f(α_i)` outside characteristic two, where the two
//! coincide. Structured (subspace/coset) domains never enter this path: they
//! compose the `butterfly-fft` transform under the `fft` feature instead.

use alloc::vec::Vec;

use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};

use super::lane::{LaneScratch, evaluate_lane_into};
use super::tree::{ProductNode, TreePool};
use crate::error::{AllocationError, ArbitraryDomainError, DuplicatePointError, RemainderError};
use crate::poly::Polynomial;

/// Point count at or below which per-point Horner wins over the subproduct
/// tree (the tree's setup outweighs its asymptotic advantage). Measured; see
/// `BENCHMARKS.md`.
pub const MULTIPOINT_EVAL_CROSSOVER: usize = 16;

/// Multiply-add step count (points times coefficients) at or below which the
/// lane-parallel Horner route wins over the subproduct-tree descent.
/// Measured; see `BENCHMARKS.md`.
pub const MULTIPOINT_LANE_STEP_CROSSOVER: usize = 67_108_864;

/// Caller-owned reusable storage for subproduct-tree evaluation.
///
/// The tree nodes, the remainder-descent buffers, and their pool are all
/// recycled, so a warmed evaluation over a changed polynomial or point set
/// of the same size performs no heap allocation.
#[derive(Debug)]
pub struct MultipointScratch<F: FieldBuffer> {
    tree: TreePool<F>,
    remainders: Vec<Polynomial<F>>,
    quotient: Polynomial<F>,
    lane: LaneScratch<F>,
    scaled: Vec<Elem<F>>,
}

impl<F: FieldBuffer> MultipointScratch<F> {
    /// Construct empty reusable multipoint scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tree: TreePool::new(),
            remainders: Vec::new(),
            quotient: Polynomial::zero(),
            lane: LaneScratch::new(),
            scaled: Vec::new(),
        }
    }
}

/// Precomputed subproduct tree and barycentric weights for a fixed arbitrary
/// point set.
///
/// Built once inside [`crate::eval::EvaluationDomain::arbitrary`] so repeated
/// evaluations and interpolations reuse the tree and `1 / M'(α_i)` weights
/// without rebuilding or re-inverting.
#[derive(Clone, Debug)]
pub(crate) struct PreparedArbitrary<F: FieldBuffer> {
    tree: Vec<ProductNode<F>>,
    barycentric_weights: Vec<Elem<F>>,
}

impl<F: FieldBuffer> PreparedArbitrary<F> {
    /// Build the subproduct tree and batch-inverted barycentric weights
    /// `1 / M'(α_i)` for validated pairwise-distinct `points`.
    pub(crate) fn build(points: &[Elem<F>]) -> Result<Self, AllocationError> {
        let mut scratch = MultipointScratch::new();
        build_subproduct_tree(points, &mut scratch)?;
        let root_id = scratch
            .tree
            .nodes()
            .len()
            .checked_sub(1)
            .expect("nonempty tree");
        let master_derivative = scratch.tree.nodes()[root_id]
            .polynomial
            .formal_derivative()?;
        let mut weights: Vec<Elem<F>> = Vec::new();
        reserve_values(&mut weights, points.len(), "Lagrange barycentric weights")?;
        let mut eval_scratch = MultipointScratch::new();
        evaluate_multipoint_into(&mut weights, &master_derivative, points, &mut eval_scratch)?;

        let mut inv_scratch: Vec<Elem<F>> = Vec::new();
        reserve_values(&mut inv_scratch, points.len(), "Lagrange batch inversion")?;
        inv_scratch.resize(points.len(), Elem::<F>::ZERO);
        fgf::ops::batch_invert_assign_scratch::<F>(&mut weights, &mut inv_scratch);

        Ok(Self {
            tree: scratch.tree.tree,
            barycentric_weights: weights,
        })
    }

    /// Evaluate `polynomial` at the prepared points, reusing `self.tree` when
    /// the subproduct-tree path is selected.
    pub(crate) fn evaluate_into(
        &self,
        polynomial: &Polynomial<F>,
        points: &[Elem<F>],
        scratch: &mut MultipointScratch<F>,
        values: &mut Vec<Elem<F>>,
    ) -> Result<(), AllocationError> {
        values.clear();
        if points.len() < MULTIPOINT_EVAL_CROSSOVER {
            values.extend(
                points
                    .iter()
                    .copied()
                    .map(|point| polynomial.evaluate(point)),
            );
            return Ok(());
        }
        let steps = points.len().saturating_mul(polynomial.coefficient_count());
        if steps <= MULTIPOINT_LANE_STEP_CROSSOVER {
            reserve_values(values, points.len(), "multipoint values")?;
            values.resize(points.len(), Elem::<F>::ZERO);
            evaluate_lane_into(
                values,
                polynomial.as_packed(),
                polynomial.coefficient_count(),
                points,
                &mut scratch.lane,
            )?;
            return Ok(());
        }
        reserve_values(values, points.len(), "multipoint values")?;
        values.resize(points.len(), Elem::<F>::ZERO);
        let root_id = self.tree.len().checked_sub(1).expect("nonempty tree");
        ensure_remainder_slots(scratch, 1)?;
        let mut root = core::mem::take(&mut scratch.remainders[0]);
        root.assign_from(polynomial);
        descend_evaluate_tree(
            &self.tree,
            root_id,
            0,
            points.len(),
            &root,
            0,
            scratch,
            values,
        )?;
        scratch.remainders[0] = root;
        Ok(())
    }

    /// Interpolate the minimal-degree polynomial through `values` over this
    /// prepared support into `output`, reusing `scratch` with zero steady-state
    /// allocations.
    pub(crate) fn interpolate_into(
        &self,
        values: &[Elem<F>],
        scratch: &mut MultipointScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        let count = self.barycentric_weights.len();
        crate::geometry::require_len("interpolate_arbitrary: values", count, values.len());
        scratch.scaled.clear();
        reserve_values(&mut scratch.scaled, count, "Lagrange scaled values")?;
        for (&value, &weight) in values.iter().zip(&self.barycentric_weights) {
            scratch.scaled.push(value.mul(weight));
        }
        let root_id = self.tree.len().checked_sub(1).expect("nonempty tree");
        combine_interpolant_into(root_id, 0, count, 0, scratch, &self.tree, output)
    }
}

impl<F: FieldBuffer> Default for MultipointScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Evaluate `polynomial` at every point, dispatching by point count.
///
/// Below a measured point-count crossover this is per-point Horner; above
/// it, the lane-parallel Horner route while the multiply-add step count
/// stays at or below a measured threshold, and the subproduct-tree descent
/// beyond that. See `BENCHMARKS.md`. The routes agree exactly.
///
/// # Errors
///
/// Returns [`AllocationError`] when a lane, tree, or remainder buffer
/// cannot be reserved.
pub fn evaluate_multipoint<F: FieldBuffer>(
    polynomial: &Polynomial<F>,
    points: &[Elem<F>],
) -> Result<Vec<Elem<F>>, AllocationError> {
    let mut scratch = MultipointScratch::new();
    let mut values = Vec::new();
    evaluate_multipoint_into(&mut values, polynomial, points, &mut scratch)?;
    Ok(values)
}

/// Write the evaluations at every point into `values`, reusing `scratch`.
///
/// Below a measured point-count crossover this is per-point Horner; above
/// it, the lane-parallel Horner route while the multiply-add step count
/// stays at or below a measured threshold, and the subproduct-tree descent
/// beyond that. See `BENCHMARKS.md`. The routes agree exactly.
///
/// # Errors
///
/// Returns [`AllocationError`] when a lane, tree, or remainder buffer
/// cannot be reserved.
///
/// # Panics
///
/// The tree-root expectation holds for any point set the tree was just
/// built over.
pub fn evaluate_multipoint_into<F: FieldBuffer>(
    values: &mut Vec<Elem<F>>,
    polynomial: &Polynomial<F>,
    points: &[Elem<F>],
    scratch: &mut MultipointScratch<F>,
) -> Result<(), AllocationError> {
    values.clear();
    if points.len() < MULTIPOINT_EVAL_CROSSOVER {
        values.extend(
            points
                .iter()
                .copied()
                .map(|point| polynomial.evaluate(point)),
        );
        return Ok(());
    }
    let steps = points.len().saturating_mul(polynomial.coefficient_count());
    if steps <= MULTIPOINT_LANE_STEP_CROSSOVER {
        reserve_values(values, points.len(), "multipoint values")?;
        values.resize(points.len(), Elem::<F>::ZERO);
        evaluate_lane_into(
            values,
            polynomial.as_packed(),
            polynomial.coefficient_count(),
            points,
            &mut scratch.lane,
        )?;
        return Ok(());
    }
    build_subproduct_tree(points, scratch)?;
    reserve_values(values, points.len(), "multipoint values")?;
    values.resize(points.len(), Elem::<F>::ZERO);
    let root_id = scratch
        .tree
        .nodes()
        .len()
        .checked_sub(1)
        .expect("nonempty tree");
    // A fixed root slot, swapped out for the descent so its buffer returns
    // intact.
    ensure_remainder_slots(scratch, 1)?;
    let mut root = core::mem::take(&mut scratch.remainders[0]);
    root.assign_from(polynomial);
    descend_evaluate(root_id, 0, points.len(), &root, 0, scratch, values)?;
    scratch.remainders[0] = root;
    Ok(())
}

/// Interpolate the minimal-degree polynomial through the point/value pairs
/// by Lagrange over the subproduct tree.
///
/// Builds `M = ∏(X − α_i)`, evaluates `M'` at every point (one more
/// multipoint pass), and combines `v_i / M'(α_i) · M / (X − α_i)`
/// divide-and-conquer. Agrees with [`super::newton::interpolate_newton`]
/// exactly; the two share no code.
///
/// # Errors
///
/// Returns [`ArbitraryDomainError`] for duplicate points, or when an
/// intermediate buffer cannot be reserved.
///
/// # Panics
///
/// Panics when `values` does not match `points` in length. The tree-root
/// expectation holds for any point set the tree was just built over.
pub fn interpolate_lagrange<F: FieldBuffer>(
    points: &[Elem<F>],
    values: &[Elem<F>],
) -> Result<Polynomial<F>, ArbitraryDomainError> {
    crate::geometry::require_len("interpolate_lagrange: values", points.len(), values.len());
    if let Some((first, second)) = super::duplicate::find_duplicate::<F>(points) {
        return Err(ArbitraryDomainError::DuplicatePoint(DuplicatePointError {
            first,
            second,
        }));
    }
    let mut scratch = MultipointScratch::new();
    build_subproduct_tree(points, &mut scratch)?;
    let root_id = scratch
        .tree
        .nodes()
        .len()
        .checked_sub(1)
        .expect("nonempty tree");
    let master_derivative = scratch.tree.nodes()[root_id]
        .polynomial
        .formal_derivative()?;
    let mut denominators: Vec<Elem<F>> = Vec::new();
    reserve_values(&mut denominators, points.len(), "Lagrange denominators")?;
    let mut evaluate_scratch = MultipointScratch::new();
    evaluate_multipoint_into(
        &mut denominators,
        &master_derivative,
        points,
        &mut evaluate_scratch,
    )?;

    // Scaled values c_i = v_i / M'(α_i) via a single batch inversion;
    // duplicates were rejected above so every denominator is nonzero.
    let mut inv_scratch: Vec<Elem<F>> = Vec::new();
    reserve_values(&mut inv_scratch, points.len(), "Lagrange batch inversion")?;
    inv_scratch.resize(points.len(), Elem::<F>::ZERO);
    fgf::ops::batch_invert_assign_scratch::<F>(&mut denominators, &mut inv_scratch);

    scratch.scaled.clear();
    reserve_values(&mut scratch.scaled, values.len(), "Lagrange scaled values")?;
    for (&value, &weight) in values.iter().zip(&denominators) {
        scratch.scaled.push(value.mul(weight));
    }

    let tree = core::mem::take(&mut scratch.tree.tree);
    let root_id = tree.len().checked_sub(1).expect("nonempty tree");
    let mut combined = Polynomial::zero();
    combine_interpolant_into(
        root_id,
        0,
        points.len(),
        0,
        &mut scratch,
        &tree,
        &mut combined,
    )?;
    Ok(combined)
}

/// Build the subproduct tree of `∏(X − α_i)` over the shared topology.
///
/// The leaves are unit degree, so the shared degree-balanced split carves
/// exactly the per-count middle split this descent has always used, and a
/// point set of `n` points occupies exactly `2n − 1` pooled nodes.
fn build_subproduct_tree<F: FieldBuffer>(
    points: &[Elem<F>],
    scratch: &mut MultipointScratch<F>,
) -> Result<(), AllocationError> {
    scratch
        .tree
        .build(points.len(), &|index| index, &mut |index, destination| {
            destination.assign_coefficients(&[points[index].neg(), Elem::<F>::ONE])
        })
}

/// Descend the remainder tree, writing leaf evaluations into `values`.
///
/// Every recursion depth owns two fixed remainder slots, swapped out for
/// the recursive calls and returned intact, so a warmed descent over the
/// same geometry reuses each slot's buffer exactly.
fn descend_evaluate<F: FieldBuffer>(
    node: usize,
    low: usize,
    high: usize,
    value: &Polynomial<F>,
    depth: usize,
    scratch: &mut MultipointScratch<F>,
    values: &mut [Elem<F>],
) -> Result<(), AllocationError> {
    if high - low == 1 {
        values[low] = value.coefficient(0);
        return Ok(());
    }
    let middle = low + (high - low) / 2;
    let (left_child, right_child) = (
        scratch.tree.nodes()[node].left,
        scratch.tree.nodes()[node].right,
    );
    ensure_remainder_slots(scratch, 2 * depth + 3)?;
    let mut left = core::mem::take(&mut scratch.remainders[2 * depth + 1]);
    let mut right = core::mem::take(&mut scratch.remainders[2 * depth + 2]);
    value
        .div_rem_into(
            &scratch.tree.nodes()[left_child].polynomial,
            &mut scratch.quotient,
            &mut left,
        )
        .map_err(RemainderError::into_allocation)?;
    value
        .div_rem_into(
            &scratch.tree.nodes()[right_child].polynomial,
            &mut scratch.quotient,
            &mut right,
        )
        .map_err(RemainderError::into_allocation)?;
    descend_evaluate(left_child, low, middle, &left, depth + 1, scratch, values)?;
    descend_evaluate(
        right_child,
        middle,
        high,
        &right,
        depth + 1,
        scratch,
        values,
    )?;
    scratch.remainders[2 * depth + 1] = left;
    scratch.remainders[2 * depth + 2] = right;
    Ok(())
}

/// Ensure the fixed remainder-slot vector covers `count` slots.
fn ensure_remainder_slots<F: FieldBuffer>(
    scratch: &mut MultipointScratch<F>,
    count: usize,
) -> Result<(), AllocationError> {
    if scratch.remainders.len() < count {
        scratch
            .remainders
            .try_reserve(count - scratch.remainders.len())
            .map_err(|_| AllocationError {
                context: "multipoint remainder slots",
                elements: count,
                element_size: core::mem::size_of::<Polynomial<F>>(),
            })?;
        while scratch.remainders.len() < count {
            scratch.remainders.push(Polynomial::zero());
        }
    }
    Ok(())
}

/// Descend a precomputed remainder tree, writing leaf evaluations into `values`.
#[allow(clippy::too_many_arguments)]
fn descend_evaluate_tree<F: FieldBuffer>(
    tree: &[ProductNode<F>],
    node: usize,
    low: usize,
    high: usize,
    value: &Polynomial<F>,
    depth: usize,
    scratch: &mut MultipointScratch<F>,
    values: &mut [Elem<F>],
) -> Result<(), AllocationError> {
    if high - low == 1 {
        values[low] = value.coefficient(0);
        return Ok(());
    }
    let middle = low + (high - low) / 2;
    let (left_child, right_child) = (tree[node].left, tree[node].right);
    ensure_remainder_slots(scratch, 2 * depth + 3)?;
    let mut left = core::mem::take(&mut scratch.remainders[2 * depth + 1]);
    let mut right = core::mem::take(&mut scratch.remainders[2 * depth + 2]);
    value
        .div_rem_into(
            &tree[left_child].polynomial,
            &mut scratch.quotient,
            &mut left,
        )
        .map_err(RemainderError::into_allocation)?;
    value
        .div_rem_into(
            &tree[right_child].polynomial,
            &mut scratch.quotient,
            &mut right,
        )
        .map_err(RemainderError::into_allocation)?;
    descend_evaluate_tree(
        tree,
        left_child,
        low,
        middle,
        &left,
        depth + 1,
        scratch,
        values,
    )?;
    descend_evaluate_tree(
        tree,
        right_child,
        middle,
        high,
        &right,
        depth + 1,
        scratch,
        values,
    )?;
    scratch.remainders[2 * depth + 1] = left;
    scratch.remainders[2 * depth + 2] = right;
    Ok(())
}

/// Divide-and-conquer combination of `Σ c_i · M / (X − α_i)` into `out`,
/// reusing per-depth slots in `scratch`.
fn combine_interpolant_into<F: FieldBuffer>(
    node: usize,
    low: usize,
    high: usize,
    depth: usize,
    scratch: &mut MultipointScratch<F>,
    tree: &[ProductNode<F>],
    out: &mut Polynomial<F>,
) -> Result<(), AllocationError> {
    if high - low == 1 {
        out.set_zero();
        let coeff = scratch.scaled[low];
        if !coeff.is_zero() {
            out.set_coefficient(0, coeff)?;
        }
        return Ok(());
    }
    let middle = low + (high - low) / 2;
    let (left_child, right_child) = (tree[node].left, tree[node].right);
    ensure_remainder_slots(scratch, 2 * depth + 3)?;
    let mut left = core::mem::take(&mut scratch.remainders[2 * depth + 1]);
    let mut right = core::mem::take(&mut scratch.remainders[2 * depth + 2]);
    combine_interpolant_into(left_child, low, middle, depth + 1, scratch, tree, &mut left)?;
    combine_interpolant_into(
        right_child,
        middle,
        high,
        depth + 1,
        scratch,
        tree,
        &mut right,
    )?;
    left.multiply_into(&tree[right_child].polynomial, out)?;
    right.multiply_into(&tree[left_child].polynomial, &mut scratch.quotient)?;
    out.add_assign(&scratch.quotient)?;
    scratch.remainders[2 * depth + 1] = left;
    scratch.remainders[2 * depth + 2] = right;
    Ok(())
}

fn reserve_values<E>(
    values: &mut Vec<E>,
    capacity: usize,
    context: &'static str,
) -> Result<(), AllocationError> {
    if values.capacity() < capacity {
        values
            .try_reserve(capacity - values.len())
            .map_err(|_| AllocationError {
                context,
                elements: capacity,
                element_size: core::mem::size_of::<E>(),
            })?;
    }
    Ok(())
}
