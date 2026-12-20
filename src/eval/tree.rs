//! The shared polynomial product-tree topology.
//!
//! Both tree consumers — subproduct-tree multipoint evaluation and the
//! prepared remainder tree — carve the same object: post-order nodes holding
//! a contiguous leaf range's product, with children identified by node id.
//! This module owns that topology once: the node shape, the degree-balanced
//! split, and the recycled node pool. Consumers supply their leaves through a
//! closure that assigns into a pooled buffer, so a warm rebuild over a new
//! point set or modulus list of the same size allocates nothing.

use alloc::vec::Vec;

use fgf::FieldBuffer;

use crate::error::AllocationError;
use crate::poly::Polynomial;
use crate::poly::convolution::{
    ConvolutionScratch, auto_min_transform_full_size, multiply_rows_into,
};
use crate::poly::karatsuba::karatsuba_crossover;

/// The closure assigning one leaf's polynomial into a pooled buffer.
type LeafAssigner<'a, F> =
    &'a mut dyn FnMut(usize, &mut Polynomial<F>) -> Result<(), AllocationError>;

/// Child id marking a leaf node.
pub(super) const LEAF: usize = usize::MAX;

/// One product-tree node: the covered range's product and its child ids.
///
/// Nodes are numbered in construction (post-)order, so the root is the last
/// node and every subtree occupies a contiguous id range. `low`/`high` are
/// the covered leaf range in caller order — traversal reads them from the
/// node, so output order always follows input order.
#[derive(Clone, Debug)]
pub(super) struct ProductNode<F: FieldBuffer> {
    /// The product of every leaf coefficient range below this node.
    pub(super) polynomial: Polynomial<F>,
    /// Left child id, or [`LEAF`].
    pub(super) left: usize,
    /// Right child id, or [`LEAF`].
    pub(super) right: usize,
    /// First covered leaf index, in caller order.
    pub(super) low: usize,
    /// One past the last covered leaf index.
    pub(super) high: usize,
}

/// Recycled node storage for one product tree.
#[derive(Debug)]
pub(super) struct TreePool<F: FieldBuffer> {
    /// The current tree, post-order.
    pub(super) tree: Vec<ProductNode<F>>,
    /// Drained nodes kept for reuse.
    pool: Vec<ProductNode<F>>,
    /// Lazily prepared convolution scratch for large internal nodes.
    convolution: Option<ConvolutionScratch<F>>,
}

impl<F: FieldBuffer> TreePool<F> {
    /// Construct an empty pool.
    pub(super) const fn new() -> Self {
        Self {
            tree: Vec::new(),
            pool: Vec::new(),
            convolution: None,
        }
    }

    /// Build the product tree over `leaf_count` leaves, reusing the pool's
    /// internal convolution scratch for large nodes.
    pub(super) fn build(
        &mut self,
        leaf_count: usize,
        cumulative: &dyn Fn(usize) -> usize,
        leaf: LeafAssigner<'_, F>,
    ) -> Result<(), AllocationError> {
        let mut owned = self.convolution.take();
        let result = self.build_with_scratch(leaf_count, cumulative, leaf, &mut owned);
        self.convolution = owned;
        result
    }

    /// Build the product tree over `leaf_count` leaves using an optional
    /// caller-owned convolution scratch.
    pub(super) fn build_with_scratch(
        &mut self,
        leaf_count: usize,
        cumulative: &dyn Fn(usize) -> usize,
        leaf: LeafAssigner<'_, F>,
        convolution: &mut Option<ConvolutionScratch<F>>,
    ) -> Result<(), AllocationError> {
        if leaf_count == 0 {
            self.recycle();
            return Ok(());
        }
        let node_count = leaf_count
            .checked_mul(2)
            .and_then(|doubled| doubled.checked_sub(1))
            .unwrap_or_else(|| {
                panic!("TreePool::build: product tree nodes exceeds the address space")
            });
        let total_degree = cumulative(leaf_count);
        let max_child = total_degree.max(1);
        let min_full = auto_min_transform_full_size::<F>(1);
        let threshold = karatsuba_crossover::<F>().min(min_full.div_ceil(2));
        if leaf_count >= 2 && max_child >= threshold {
            let needs_new = match convolution {
                Some(scratch) => {
                    scratch.max_left() < max_child
                        || scratch.max_right() < max_child
                        || scratch.max_batch() < 1
                }
                None => true,
            };
            if needs_new {
                *convolution = Some(ConvolutionScratch::<F>::new_for_auto(
                    max_child, max_child, 1,
                )?);
            }
        }
        if self.tree.len() == node_count {
            // Same node count: rebuild in place. The split is re-derived from
            // the (possibly changed) degree profile, so the carved topology
            // always matches the profile that produced it.
            let mut cursor = 0_usize;
            self.rebuild_node(
                0,
                leaf_count,
                cumulative,
                leaf,
                &mut cursor,
                convolution.as_mut(),
            )?;
            debug_assert_eq!(cursor, node_count);
            return Ok(());
        }
        self.recycle();
        if self.tree.capacity() < node_count {
            self.tree
                .try_reserve(node_count - self.tree.len())
                .map_err(|_| AllocationError {
                    context: "product tree",
                    elements: node_count,
                    element_size: core::mem::size_of::<ProductNode<F>>(),
                })?;
        }
        self.build_node(0, leaf_count, cumulative, leaf, convolution.as_mut())?;
        debug_assert_eq!(self.tree.len(), node_count);
        Ok(())
    }

    /// The current tree, post-order.
    pub(super) fn nodes(&self) -> &[ProductNode<F>] {
        &self.tree
    }

    /// Recycle the current tree into the pool, zeroing node buffers.
    pub(super) fn recycle(&mut self) {
        for mut node in self.tree.drain(..) {
            node.polynomial.set_zero();
            self.pool.push(node);
        }
    }

    /// Take a zeroed node from the pool, or a fresh one.
    fn take_node(&mut self) -> ProductNode<F> {
        if let Some(mut node) = self.pool.pop() {
            node.polynomial.set_zero();
            node.left = LEAF;
            node.right = LEAF;
            return node;
        }
        ProductNode {
            polynomial: Polynomial::zero(),
            left: LEAF,
            right: LEAF,
            low: 0,
            high: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_node(
        &mut self,
        low: usize,
        high: usize,
        cumulative: &dyn Fn(usize) -> usize,
        leaf: LeafAssigner<'_, F>,
        mut convolution: Option<&mut ConvolutionScratch<F>>,
    ) -> Result<usize, AllocationError> {
        if high - low == 1 {
            let mut leaf_node = self.take_node();
            leaf(low, &mut leaf_node.polynomial)?;
            leaf_node.low = low;
            leaf_node.high = high;
            let id = self.tree.len();
            self.tree.push(leaf_node);
            return Ok(id);
        }
        let split = balanced_split(cumulative, low, high);
        let left = self.build_node(low, split, cumulative, leaf, convolution.as_deref_mut())?;
        let right = self.build_node(split, high, cumulative, leaf, convolution.as_deref_mut())?;
        let mut node = self.take_node();
        node.low = low;
        node.high = high;
        let product_id = self.tree.len();
        multiply_tree_node(
            &self.tree[left].polynomial,
            &self.tree[right].polynomial,
            &mut node.polynomial,
            convolution,
        )?;
        node.left = left;
        node.right = right;
        self.tree.push(node);
        debug_assert_eq!(product_id, self.tree.len() - 1);
        Ok(product_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn rebuild_node(
        &mut self,
        low: usize,
        high: usize,
        cumulative: &dyn Fn(usize) -> usize,
        leaf: LeafAssigner<'_, F>,
        cursor: &mut usize,
        mut convolution: Option<&mut ConvolutionScratch<F>>,
    ) -> Result<(), AllocationError> {
        if high - low == 1 {
            let node = &mut self.tree[*cursor];
            leaf(low, &mut node.polynomial)?;
            node.left = LEAF;
            node.right = LEAF;
            node.low = low;
            node.high = high;
            *cursor += 1;
            return Ok(());
        }
        let split = balanced_split(cumulative, low, high);
        self.rebuild_node(
            low,
            split,
            cumulative,
            leaf,
            cursor,
            convolution.as_deref_mut(),
        )?;
        // A subtree's root is the last node its recursion filled.
        let left = *cursor - 1;
        self.rebuild_node(
            split,
            high,
            cumulative,
            leaf,
            cursor,
            convolution.as_deref_mut(),
        )?;
        let right = *cursor - 1;
        let node = *cursor;
        *cursor += 1;
        let (children, parent) = self.tree.split_at_mut(node);
        multiply_tree_node(
            &children[left].polynomial,
            &children[right].polynomial,
            &mut parent[0].polynomial,
            convolution,
        )?;
        parent[0].left = left;
        parent[0].right = right;
        parent[0].low = low;
        parent[0].high = high;
        Ok(())
    }
}

/// Multiply two subproduct-tree nodes, routing through `convolution` when
/// available and large enough, and schoolbook otherwise.
fn multiply_tree_node<F: FieldBuffer>(
    left: &Polynomial<F>,
    right: &Polynomial<F>,
    out: &mut Polynomial<F>,
    convolution: Option<&mut ConvolutionScratch<F>>,
) -> Result<(), AllocationError> {
    let left_count = left.coefficient_count();
    let right_count = right.coefficient_count();
    if left_count == 0 || right_count == 0 {
        out.set_zero();
        return Ok(());
    }
    let min_full = auto_min_transform_full_size::<F>(1);
    let threshold = karatsuba_crossover::<F>().min(min_full.div_ceil(2));
    if left_count.min(right_count) >= threshold
        && let Some(scratch) = convolution
        && left_count <= scratch.max_left()
        && right_count <= scratch.max_right()
        && scratch.max_batch() >= 1
    {
        let full = left_count
            .checked_add(right_count)
            .and_then(|sum| sum.checked_sub(1))
            .unwrap_or_else(|| {
                panic!("TreePool: polynomial product coefficients exceed the address space")
            });
        out.set_zero();
        out.resize_coefficients(full)?;
        multiply_rows_into::<F>(
            &mut out.coefficients[..full * F::BYTES],
            left.as_packed(),
            left_count,
            right.as_packed(),
            right_count,
            1,
            full,
            scratch,
        )?;
        out.normalize();
        return Ok(());
    }
    left.multiply_into(right, out)
}

/// Split `[low, high)` at the index minimizing left/right total-degree
/// imbalance, lowest index on ties.
///
/// `cumulative` is strictly increasing over the range, so the midpoint
/// crossing can be binary-searched and only the two straddling candidates
/// need weighing. For uniform degree-one leaves this equals
/// `low + (high - low) / 2` exactly, the split the multipoint descent has
/// always used.
fn balanced_split(cumulative: &dyn Fn(usize) -> usize, low: usize, high: usize) -> usize {
    let total = u128::from(cumulative(low) as u64) + u128::from(cumulative(high) as u64);
    let imbalance =
        |index: usize| -> u128 { (2 * u128::from(cumulative(index) as u64)).abs_diff(total) };
    // Smallest split whose doubled prefix reaches the midpoint, or the last
    // split when even that stays below it.
    let mut candidate = high - 1;
    let mut lower = low + 1;
    let mut upper = high - 1;
    while lower <= upper {
        let middle = lower + (upper - lower) / 2;
        if 2 * u128::from(cumulative(middle) as u64) >= total {
            candidate = middle;
            upper = middle - 1;
        } else {
            lower = middle + 1;
        }
    }
    if candidate > low + 1 && imbalance(candidate - 1) <= imbalance(candidate) {
        candidate - 1
    } else {
        candidate
    }
}

#[cfg(test)]
mod tests {
    use fgf::{Elem, FieldBuffer, FieldElem};

    use super::{TreePool, balanced_split, multiply_tree_node};
    use crate::fields::Gf8B;
    use crate::poly::Polynomial;
    use fgf::prime::Mersenne31;

    /// Degree-one leaves split exactly at the middle: the shared builder's
    /// degree-balanced rule and the multipoint descent's per-count middle
    /// split carve identical trees, so refactoring multipoint onto the
    /// shared builder is zero behavioral drift.
    #[test]
    fn unit_degree_splits_at_the_middle() {
        for low in 0..64 {
            for high in (low + 2)..64 {
                assert_eq!(
                    balanced_split(&|index| index, low, high),
                    low + (high - low) / 2,
                    "range [{low}, {high})"
                );
            }
        }
    }

    /// A heavy leaf isolates at the first split instead of the light leaves
    /// splitting around it.
    #[test]
    fn heavy_leaf_isolates() {
        // Degrees [64, 1, 1, 1]: prefix [0, 64, 65, 66, 67].
        let prefix = [0, 64, 65, 66, 67];
        assert_eq!(balanced_split(&|index| prefix[index], 0, 4), 1);
        // Degrees [1, 1, 1, 64]: prefix [0, 1, 2, 3, 67].
        let prefix = [0, 1, 2, 3, 67];
        assert_eq!(balanced_split(&|index| prefix[index], 0, 4), 3);
        // Degrees [1, 2, 4, 8]: prefix [0, 1, 3, 7, 15]. Midpoint total 15:
        // split 3 leaves the light prefix against the degree-8 leaf.
        let prefix = [0, 1, 3, 7, 15];
        assert_eq!(balanced_split(&|index| prefix[index], 0, 4), 3);
    }

    fn exercise_tree_pool<F: FieldBuffer>() {
        let mut pool = TreePool::<F>::new();
        pool.build(0, &|index| index, &mut |_, _| Ok(()))
            .expect("empty tree");
        assert!(pool.nodes().is_empty());

        let alphas: alloc::vec::Vec<Elem<F>> = (0..128_u128)
            .map(|i| Elem::<F>::from_index(i).expect("alpha index"))
            .collect();
        let betas: alloc::vec::Vec<Elem<F>> = (128..256_u128)
            .map(|i| Elem::<F>::from_index(i).expect("beta index"))
            .collect();

        pool.build(alphas.len(), &|index| index, &mut |index, dst| {
            dst.assign_coefficients(&[alphas[index].neg(), Elem::<F>::ONE])
        })
        .expect("build 128");
        assert_eq!(pool.nodes().len(), 255);

        // Same node count triggers in-place rebuild_node through convolution.
        pool.build(betas.len(), &|index| index, &mut |index, dst| {
            dst.assign_coefficients(&[betas[index].neg(), Elem::<F>::ONE])
        })
        .expect("rebuild 128");
        assert_eq!(pool.nodes().len(), 255);

        let mut fresh = TreePool::<F>::new();
        fresh
            .build(betas.len(), &|index| index, &mut |index, dst| {
                dst.assign_coefficients(&[betas[index].neg(), Elem::<F>::ONE])
            })
            .expect("fresh 128");
        assert_eq!(pool.nodes()[254].polynomial, fresh.nodes()[254].polynomial);

        // Smaller count recycles nodes and pulls them back via take_node.
        pool.build(16, &|index| index, &mut |index, dst| {
            dst.assign_coefficients(&[betas[index].neg(), Elem::<F>::ONE])
        })
        .expect("shrink 16");
        assert_eq!(pool.nodes().len(), 31);

        let mut direct = Polynomial::<F>::one().expect("one");
        let mut leaf = Polynomial::<F>::zero();
        let mut next = Polynomial::<F>::zero();
        for &beta in &betas[..16] {
            leaf.assign_coefficients(&[beta.neg(), Elem::<F>::ONE])
                .expect("leaf");
            direct.multiply_into(&leaf, &mut next).expect("mul");
            core::mem::swap(&mut direct, &mut next);
        }
        assert_eq!(pool.nodes()[30].polynomial, direct);

        let one = Polynomial::<F>::one().expect("one");
        let mut out = one.clone();
        multiply_tree_node(&Polynomial::<F>::zero(), &one, &mut out, None).expect("zero mul");
        assert!(out.is_zero());
    }

    #[test]
    fn tree_pool_build_rebuild_recycle_and_convolution_match_direct() {
        exercise_tree_pool::<Gf8B>();
        exercise_tree_pool::<Mersenne31>();
    }
}
