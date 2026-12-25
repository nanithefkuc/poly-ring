//! The Karatsuba middle tier of the product ladder.
//!
//! Between the schoolbook base and the AFFT batched product, operands are too
//! large for the quadratic convolution but too small to amortize a transform.
//! Karatsuba splits each operand at the half-degree, forms three half-size
//! products, and recombines as
//! `z0 + X^h·(z1 − z0 − z2) + X^{2h}·z2` with
//! `z1 = (a0 + a1)(b0 + b1)`.
//!
//! The signs are carried explicitly through `fgf`'s field addition and
//! subtraction, so the tier is exact in every characteristic. In
//! characteristic two both collapse to XOR and the results are bit-identical
//! to the schoolbook tier, as before.
//!
//! The recursion operates directly on packed coefficient byte slices with
//! depth-indexed scratch slots, so the tier costs field work and no
//! per-level allocation.

use alloc::vec::Vec;

use fgf::FieldBuffer;
use fgf::FieldElem as _;
use fgf::ops;

use crate::error::AllocationError;
use crate::fields::characteristic;

use super::dense::Polynomial;

/// Operand coefficient count at or above which [`Polynomial::multiply`]
/// dispatches to Karatsuba instead of schoolbook on 1-byte binary fields
/// (see `BENCHMARKS.md`).
pub const KARATSUBA_CROSSOVER: usize = 2048;

/// Recursion base: below this shorter-operand size the recursion falls to
/// the packed schoolbook convolution. Measured; see `BENCHMARKS.md`.
pub(crate) const KARATSUBA_BASE: usize = 48;

/// Field-width, characteristic, and backend-width aware Karatsuba crossover
/// in coefficients of the shorter operand.
///
/// One-byte binary fields keep [`KARATSUBA_CROSSOVER`]; wider binary, prime,
/// and extension fields adapt to element width and SIMD lane width.
#[must_use]
pub(crate) fn karatsuba_crossover<F: FieldBuffer>() -> usize {
    crate::cost::karatsuba_crossover_for(
        characteristic::<F>(),
        F::BYTES,
        crate::cost::BackendClass::detect::<F>(),
    )
}

/// Field-width, characteristic, and backend-width aware Karatsuba recursion
/// base in coefficients of the shorter operand.
#[must_use]
pub(crate) fn karatsuba_base<F: FieldBuffer>() -> usize {
    crate::cost::karatsuba_base_for(
        characteristic::<F>(),
        F::BYTES,
        crate::cost::BackendClass::detect::<F>(),
    )
}

/// Depth-indexed scratch storage for Karatsuba recursion: two split-sum
/// operands and three product slots per recursion level, all byte buffers.
#[derive(Debug)]
pub(crate) struct KaratsubaScratch {
    sums: Vec<Vec<u8>>,
    products: Vec<Vec<u8>>,
}

impl KaratsubaScratch {
    pub(crate) const fn new() -> Self {
        Self {
            sums: Vec::new(),
            products: Vec::new(),
        }
    }

    /// Take the `index`-th sum slot, sized to `bytes` without zeroing bytes
    /// the caller is about to overwrite.
    pub(crate) fn take_sum(&mut self, index: usize, bytes: usize) -> Vec<u8> {
        while self.sums.len() <= index {
            self.sums.push(Vec::new());
        }
        let mut slot = core::mem::take(&mut self.sums[index]);
        if slot.len() < bytes {
            slot.resize(bytes, 0);
        } else {
            slot.truncate(bytes);
        }
        slot
    }

    /// Take the `index`-th product slot, sized to `bytes` without zeroing
    /// bytes the recursive call will overwrite.
    pub(crate) fn take_product(&mut self, index: usize, bytes: usize) -> Vec<u8> {
        while self.products.len() <= index {
            self.products.push(Vec::new());
        }
        let mut slot = core::mem::take(&mut self.products[index]);
        if slot.len() < bytes {
            slot.resize(bytes, 0);
        } else {
            slot.truncate(bytes);
        }
        slot
    }

    /// Pre-size every slot reachable for operands of at most `max_left` and
    /// `max_right` coefficients without running any field arithmetic.
    pub(crate) fn warm<F: FieldBuffer>(&mut self, max_left: usize, max_right: usize) {
        self.warm_with_base::<F>(max_left, max_right, karatsuba_base::<F>());
    }

    /// Pre-size every slot reachable for operands of at most `max_left` and
    /// `max_right` coefficients using an explicit recursion `base`.
    fn warm_with_base<F: FieldBuffer>(&mut self, max_left: usize, max_right: usize, base: usize) {
        debug_assert!(base >= 2);
        let bound = max_left.max(max_right);
        self.warm_depth::<F>(bound, 0, base);
    }

    fn warm_depth<F: FieldBuffer>(&mut self, count: usize, depth: usize, base: usize) {
        if count < base {
            return;
        }
        let split = count.div_ceil(2);
        let split_bytes = split * F::BYTES;
        let product_bytes = (2 * split - 1) * F::BYTES;
        let sum_a = self.take_sum(2 * depth, split_bytes);
        let sum_b = self.take_sum(2 * depth + 1, split_bytes);
        let z0 = self.take_product(3 * depth, product_bytes);
        let z2 = self.take_product(3 * depth + 1, product_bytes);
        let middle = self.take_product(3 * depth + 2, product_bytes);
        self.sums[2 * depth] = sum_a;
        self.sums[2 * depth + 1] = sum_b;
        self.products[3 * depth] = z0;
        self.products[3 * depth + 1] = z2;
        self.products[3 * depth + 2] = middle;
        self.warm_depth::<F>(split, depth + 1, base);
    }
}

/// Return the Karatsuba product of two polynomials.
///
/// Equal to the schoolbook product coefficient for coefficient; only the
/// cost differs. A zero operand gives the zero polynomial. The recursion
/// bottoms out in the packed schoolbook convolution once the shorter operand
/// falls below its measured base size.
///
/// # Errors
///
/// Returns [`AllocationError`] when the product buffer cannot be reserved.
///
/// # Panics
///
/// Panics when the product coefficient count overflows `usize`. The
/// coefficient-aligned product expectation holds for the byte-exact
/// recombination this function computes itself.
pub fn karatsuba_multiply<F: FieldBuffer>(
    a: &Polynomial<F>,
    b: &Polynomial<F>,
) -> Result<Polynomial<F>, AllocationError> {
    let left = a.coefficient_count();
    let right = b.coefficient_count();
    if left == 0 || right == 0 {
        return Ok(Polynomial::zero());
    }
    let output_count = left
        .checked_add(right)
        .and_then(|sum| sum.checked_sub(1))
        .unwrap_or_else(|| {
            panic!("karatsuba_multiply: polynomial product coefficients exceed the address space")
        });
    let mut destination = Vec::new();
    destination
        .try_reserve_exact(output_count * F::BYTES)
        .map_err(|_| AllocationError {
            context: "Karatsuba product",
            elements: output_count,
            element_size: F::BYTES,
        })?;
    destination.resize(output_count * F::BYTES, 0);
    let mut scratch = KaratsubaScratch::new();
    karatsuba_into::<F>(
        &mut destination,
        a.as_packed(),
        b.as_packed(),
        0,
        &mut scratch,
    );
    Ok(Polynomial::from_packed_canonical(destination))
}

/// Accumulate the packed schoolbook convolution `a · b` into zeroed `dst`.
pub(crate) fn schoolbook_into<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    debug_assert_eq!(dst.len() + F::BYTES, a.len() + b.len());
    for index in 0..b.len() / F::BYTES {
        let scale = F::decode(&b[index * F::BYTES..(index + 1) * F::BYTES]);
        if scale.is_zero() {
            continue;
        }
        let offset = index * F::BYTES;
        let target = &mut dst[offset..offset + a.len()];
        ops::mul_add::<F>(target, scale, a);
    }
}

/// Add `source` into `destination` at `offset`, element for element.
///
/// Only the common full-element overlap is touched: the recombination
/// deliberately writes products whose tails fall past the truncated
/// destination, and those coefficients cannot affect an in-range result.
fn add_into<F: FieldBuffer>(destination: &mut [u8], offset: usize, source: &[u8]) {
    let Some(window) = destination.get_mut(offset..) else {
        return;
    };
    let overlap = window.len().min(source.len());
    if overlap != 0 {
        ops::add_assign::<F>(&mut window[..overlap], &source[..overlap]);
    }
}

/// Subtract `source` from `destination` at `offset`, element for element.
fn sub_into<F: FieldBuffer>(destination: &mut [u8], offset: usize, source: &[u8]) {
    let Some(window) = destination.get_mut(offset..) else {
        return;
    };
    let overlap = window.len().min(source.len());
    if overlap != 0 {
        ops::sub_assign::<F>(&mut window[..overlap], &source[..overlap]);
    }
}

/// Write the Karatsuba product of packed `a` and `b` into `dst`, overwriting
/// every byte of `dst`.
pub(crate) fn karatsuba_into<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    depth: usize,
    scratch: &mut KaratsubaScratch,
) {
    karatsuba_into_with_base::<F>(dst, a, b, depth, scratch, karatsuba_base::<F>());
}

fn karatsuba_into_with_base<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    depth: usize,
    scratch: &mut KaratsubaScratch,
    base: usize,
) {
    debug_assert!(base >= 2);
    let a_count = a.len() / F::BYTES;
    let b_count = b.len() / F::BYTES;
    if a_count == 0 || b_count == 0 {
        dst.fill(0);
        return;
    }
    if a_count.min(b_count) < base {
        dst.fill(0);
        schoolbook_into::<F>(dst, a, b);
        return;
    }

    let split = a_count.max(b_count).div_ceil(2);
    let split_bytes = split * F::BYTES;
    let a_split = split_bytes.min(a.len());
    let b_split = split_bytes.min(b.len());
    let (a_low, a_high) = a.split_at(a_split);
    let (b_low, b_high) = b.split_at(b_split);

    // z0 always exists because both operands exceed the base size.
    let low_len = a_low.len() + b_low.len() - F::BYTES;
    let mut z0 = scratch.take_product(3 * depth, low_len);
    karatsuba_into_with_base::<F>(&mut z0, a_low, b_low, depth + 1, scratch, base);

    let has_high = !a_high.is_empty() && !b_high.is_empty();
    let z2 = if has_high {
        let high_len = a_high.len() + b_high.len() - F::BYTES;
        let mut z2 = scratch.take_product(3 * depth + 1, high_len);
        karatsuba_into_with_base::<F>(&mut z2, a_high, b_high, depth + 1, scratch, base);
        Some(z2)
    } else {
        None
    };

    // Split sums, copying `low` directly and zeroing only any unwritten tail.
    let mut sum_a = scratch.take_sum(2 * depth, split_bytes);
    sum_a[..a_low.len()].copy_from_slice(a_low);
    if a_low.len() < split_bytes {
        sum_a[a_low.len()..].fill(0);
    }
    add_elementwise::<F>(&mut sum_a, a_high);
    let mut sum_b = scratch.take_sum(2 * depth + 1, split_bytes);
    sum_b[..b_low.len()].copy_from_slice(b_low);
    if b_low.len() < split_bytes {
        sum_b[b_low.len()..].fill(0);
    }
    add_elementwise::<F>(&mut sum_b, b_high);

    let sums_empty = ops::is_zero::<F>(&sum_a) || ops::is_zero::<F>(&sum_b);
    let middle = if sums_empty {
        None
    } else {
        let middle_len = sum_a.len() + sum_b.len() - F::BYTES;
        let mut middle = scratch.take_product(3 * depth + 2, middle_len);
        karatsuba_into_with_base::<F>(&mut middle, &sum_a, &sum_b, depth + 1, scratch, base);
        Some(middle)
    };

    // result = z0 + X^s·(middle − z0 − z2) + X^{2s}·z2, overwriting `dst`
    // directly via copy_from_slice for z0 and zeroing only the remaining tail.
    let z0_copy = dst.len().min(z0.len());
    dst[..z0_copy].copy_from_slice(&z0[..z0_copy]);
    if z0_copy < dst.len() {
        dst[z0_copy..].fill(0);
    }
    if let Some(ref middle) = middle {
        add_into::<F>(dst, split_bytes, middle);
    }
    sub_into::<F>(dst, split_bytes, &z0);
    if let Some(ref z2) = z2 {
        sub_into::<F>(dst, split_bytes, z2);
        add_into::<F>(dst, 2 * split_bytes, z2);
    }

    scratch.products[3 * depth] = z0;
    if let Some(z2) = z2 {
        scratch.products[3 * depth + 1] = z2;
    }
    if let Some(middle) = middle {
        scratch.products[3 * depth + 2] = middle;
    }
    scratch.sums[2 * depth] = sum_a;
    scratch.sums[2 * depth + 1] = sum_b;
}

/// Add one packed operand into another (in-place field addition), matching
/// element boundaries from the start.
fn add_elementwise<F: FieldBuffer>(destination: &mut [u8], source: &[u8]) {
    // Only the common full-element prefix: operands may differ in length,
    // and the tail of the longer one is left untouched.
    let overlap = destination.len().min(source.len());
    if overlap != 0 {
        ops::add_assign::<F>(&mut destination[..overlap], &source[..overlap]);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "fft")]
    use crate::fields::Goldilocks;
    use crate::fields::{Gf8B, Mersenne31};

    #[test]
    fn out_of_range_recombination_is_ignored() {
        let mut destination = [0_u8; 1];
        add_into::<crate::fields::Gf8B>(&mut destination, 2, &[1]);
        sub_into::<crate::fields::Gf8B>(&mut destination, 2, &[1]);
        assert_eq!(destination, [0]);
    }

    fn noise_packed<F: FieldBuffer>(count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(count * F::BYTES);
        for _ in 0..count {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let elem = F::decode(&state.to_le_bytes()[..F::BYTES]);
            let start = out.len();
            out.resize(start + F::BYTES, 0);
            F::encode(&mut out[start..], elem);
        }
        out
    }

    fn check_karatsuba<F: FieldBuffer>(left_len: usize, right_len: usize, seed: u64) {
        let left = noise_packed::<F>(left_len, seed);
        let right = noise_packed::<F>(right_len, seed ^ 0xABCD);
        let full = (left_len + right_len - 1) * F::BYTES;
        let mut expected = alloc::vec![0_u8; full];
        schoolbook_into::<F>(&mut expected, &left, &right);
        let mut got = alloc::vec![0xFF_u8; full];
        let mut scratch = KaratsubaScratch::new();
        scratch.warm::<F>(left_len, right_len);
        karatsuba_into::<F>(&mut got, &left, &right, 0, &mut scratch);
        assert_eq!(got, expected, "({left_len}, {right_len})");
    }

    #[test]
    fn karatsuba_matches_schoolbook_on_asymmetric_and_canceling_splits() {
        for &(a, b) in &[(48, 48), (64, 64), (60, 120), (120, 60), (49, 130)] {
            check_karatsuba::<Gf8B>(a, b, 0x1111);
            check_karatsuba::<Mersenne31>(a, b, 0x2222);
            #[cfg(feature = "fft")]
            check_karatsuba::<Goldilocks>(a, b, 0x3333);
        }
        // Canceling sums: a_low == -a_high exercises the `sums_empty` branch
        // even when the host backend's binary recursion base exceeds 64.
        let mut a = noise_packed::<Gf8B>(64, 0x4444);
        a.copy_within(0..32, 32);
        let b = noise_packed::<Gf8B>(64, 0x5555);
        let mut expected = alloc::vec![0_u8; 127];
        schoolbook_into::<Gf8B>(&mut expected, &a, &b);
        let mut got = alloc::vec![0xAA_u8; 127];
        let mut scratch = KaratsubaScratch::new();
        scratch.warm_with_base::<Gf8B>(64, 64, 32);
        karatsuba_into_with_base::<Gf8B>(&mut got, &a, &b, 0, &mut scratch, 32);
        assert_eq!(got, expected);
    }

    #[test]
    fn karatsuba_thresholds_scale_with_backend_width() {
        use crate::cost::{BackendClass, karatsuba_base_for, karatsuba_crossover_for};

        let scalar = BackendClass::new(1, true);
        let sse = BackendClass::new(16, false);
        let narrow = BackendClass::new(32, false);
        let wide = BackendClass::new(64, false);

        assert_eq!(karatsuba_crossover_for(2, 1, narrow), KARATSUBA_CROSSOVER);
        assert_eq!(karatsuba_crossover_for(2, 2, wide), KARATSUBA_CROSSOVER);
        assert_eq!(karatsuba_crossover_for(2, 8, narrow), 512);
        assert_eq!(karatsuba_crossover_for(2, 8, wide), 512);
        assert_eq!(karatsuba_crossover_for(0x7FFF_FFFF, 4, narrow), 128);
        assert_eq!(karatsuba_crossover_for(0x7FFF_FFFF, 4, wide), 1024);
        assert_eq!(karatsuba_crossover_for(0x7FFF_FFFF, 8, narrow), 64);
        assert_eq!(karatsuba_crossover_for(0x7FFF_FFFF, 8, wide), 64);

        assert_eq!(karatsuba_base_for(2, 1, scalar), KARATSUBA_BASE);
        assert_eq!(karatsuba_base_for(2, 4, scalar), KARATSUBA_BASE);
        assert_eq!(karatsuba_base_for(0x7FFF_FFFF, 4, scalar), KARATSUBA_BASE);
        assert_eq!(karatsuba_base_for(2, 1, sse), 1024);
        assert_eq!(karatsuba_base_for(2, 4, sse), 256);
        assert_eq!(karatsuba_base_for(0x7FFF_FFFF, 4, sse), KARATSUBA_BASE);
        assert_eq!(karatsuba_base_for(2, 1, narrow), 1024);
        assert_eq!(karatsuba_base_for(2, 2, narrow), 1024);
        assert_eq!(karatsuba_base_for(2, 4, narrow), 256);
        assert_eq!(karatsuba_base_for(2, 8, narrow), 256);
        assert_eq!(karatsuba_base_for(0x7FFF_FFFF, 4, narrow), KARATSUBA_BASE);
        assert_eq!(karatsuba_base_for(2, 1, wide), 1024);
        assert_eq!(karatsuba_base_for(2, 2, wide), 1024);
        assert_eq!(karatsuba_base_for(2, 4, wide), 256);
        assert_eq!(karatsuba_base_for(2, 8, wide), 256);
        assert_eq!(karatsuba_base_for(0x7FFF_FFFF, 4, wide), 64);
    }
}
