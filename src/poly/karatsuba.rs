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

/// Field-width, characteristic, and backend-width aware truncated short-product
/// crossover in output coefficients.
#[must_use]
pub(crate) fn short_product_crossover<F: FieldBuffer>() -> usize {
    crate::cost::short_product_crossover_for(
        characteristic::<F>(),
        F::BYTES,
        crate::cost::BackendClass::detect::<F>(),
    )
}

/// Field-width, characteristic, and backend-width aware Mulders short-product
/// recursion base in output coefficients.
#[must_use]
pub(crate) fn short_product_base<F: FieldBuffer>() -> usize {
    crate::cost::short_product_base_for(
        characteristic::<F>(),
        F::BYTES,
        crate::cost::BackendClass::detect::<F>(),
    )
}

/// Mulders asymmetric split point for a truncated product of `out_count`
/// coefficients (`out_count >= 2`).
#[inline]
fn mulders_split(out_count: usize) -> usize {
    debug_assert!(out_count >= 2);
    let approx = ((u128::from(out_count as u64) * 694) / 1000) as usize;
    approx.clamp(out_count.div_ceil(2), out_count - 1)
}

/// Depth-indexed scratch storage for Karatsuba, Mulders short-product, and
/// Hanrot–Quercia–Zimmermann middle-product recursion.
#[derive(Debug)]
pub(crate) struct KaratsubaScratch {
    sums: Vec<Vec<u8>>,
    products: Vec<Vec<u8>>,
    mulders: Vec<Vec<u8>>,
    middle_ops: Vec<Vec<u8>>,
}

impl KaratsubaScratch {
    pub(crate) const fn new() -> Self {
        Self {
            sums: Vec::new(),
            products: Vec::new(),
            mulders: Vec::new(),
            middle_ops: Vec::new(),
        }
    }

    fn take_slot(slots: &mut Vec<Vec<u8>>, index: usize, bytes: usize) -> Vec<u8> {
        while slots.len() <= index {
            slots.push(Vec::new());
        }
        let mut slot = core::mem::take(&mut slots[index]);
        if slot.len() < bytes {
            slot.resize(bytes, 0);
        } else {
            slot.truncate(bytes);
        }
        slot
    }

    fn try_reserve_slot(
        slots: &mut Vec<Vec<u8>>,
        index: usize,
        bytes: usize,
        context: &'static str,
    ) -> Result<(), AllocationError> {
        if slots.len() <= index {
            let needed = index + 1 - slots.len();
            slots.try_reserve(needed).map_err(|_| AllocationError {
                context,
                elements: index + 1,
                element_size: core::mem::size_of::<Vec<u8>>(),
            })?;
            slots.resize_with(index + 1, Vec::new);
        }
        let slot = &mut slots[index];
        if slot.capacity() < bytes {
            slot.try_reserve_exact(bytes - slot.capacity())
                .map_err(|_| AllocationError {
                    context,
                    elements: bytes,
                    element_size: 1,
                })?;
        }
        if slot.len() < bytes {
            slot.resize(bytes, 0);
        } else {
            slot.truncate(bytes);
        }
        Ok(())
    }

    /// Take the `index`-th sum slot, sized to `bytes` without zeroing bytes
    /// the caller is about to overwrite.
    pub(crate) fn take_sum(&mut self, index: usize, bytes: usize) -> Vec<u8> {
        Self::take_slot(&mut self.sums, index, bytes)
    }

    /// Take the `index`-th product slot, sized to `bytes` without zeroing
    /// bytes the recursive call will overwrite.
    pub(crate) fn take_product(&mut self, index: usize, bytes: usize) -> Vec<u8> {
        Self::take_slot(&mut self.products, index, bytes)
    }

    /// Take the `index`-th Mulders short-product slot.
    fn take_mulders(&mut self, index: usize, bytes: usize) -> Vec<u8> {
        Self::take_slot(&mut self.mulders, index, bytes)
    }

    /// Take the `index`-th HQZ middle-product slot.
    fn take_middle_op(&mut self, index: usize, bytes: usize) -> Vec<u8> {
        Self::take_slot(&mut self.middle_ops, index, bytes)
    }

    /// Pre-size every Karatsuba and Mulders slot reachable for operands of
    /// at most `max_left` and `max_right` coefficients (fallible).
    pub(crate) fn try_warm<F: FieldBuffer>(
        &mut self,
        max_left: usize,
        max_right: usize,
    ) -> Result<(), AllocationError> {
        let bound = max_left.max(max_right);
        self.try_warm_with_base::<F>(bound, karatsuba_base::<F>())?;
        self.try_warm_mulders(bound, F::BYTES, short_product_base::<F>())
    }

    /// Pre-size every Karatsuba and Mulders slot for operands up to
    /// `max_left` and `max_right` coefficients.
    #[cfg(test)]
    pub(crate) fn warm<F: FieldBuffer>(&mut self, max_left: usize, max_right: usize) {
        self.try_warm::<F>(max_left, max_right)
            .expect("test Karatsuba scratch allocation");
    }

    /// Pre-size every Karatsuba slot reachable for operands up to `bound`
    /// coefficients using an explicit recursion `base`.
    fn try_warm_with_base<F: FieldBuffer>(
        &mut self,
        bound: usize,
        base: usize,
    ) -> Result<(), AllocationError> {
        debug_assert!(base >= 2);
        self.try_warm_depth(bound, 0, base, F::BYTES, F::BYTES)
    }

    /// Pre-size broadcast Karatsuba and Mulders slots for operands up to
    /// `bound` coefficients and row stride `row_bytes` (scalar stride
    /// `F::BYTES`).
    pub(crate) fn try_warm_broadcast<F: FieldBuffer>(
        &mut self,
        bound: usize,
        row_bytes: usize,
    ) -> Result<(), AllocationError> {
        let k_base = karatsuba_base::<F>();
        let s_base = short_product_base::<F>();
        self.try_warm_depth(bound, 0, k_base, row_bytes, F::BYTES)?;
        self.try_warm_mulders(bound, row_bytes, s_base)
    }

    /// Pre-size HQZ middle-product slots reachable up to order `max_n`.
    pub(crate) fn try_warm_middle<F: FieldBuffer>(
        &mut self,
        max_n: usize,
    ) -> Result<(), AllocationError> {
        self.try_warm_middle_depth(max_n, 0, karatsuba_base::<F>(), F::BYTES)
    }

    fn try_warm_depth(
        &mut self,
        count: usize,
        depth: usize,
        base: usize,
        a_row_bytes: usize,
        b_row_bytes: usize,
    ) -> Result<(), AllocationError> {
        if count < base {
            return Ok(());
        }
        let split = count.div_ceil(2);
        let sum_a_bytes = split * a_row_bytes;
        let sum_b_bytes = split * b_row_bytes;
        let product_bytes = (2 * split - 1) * a_row_bytes;
        Self::try_reserve_slot(&mut self.sums, 2 * depth, sum_a_bytes, "karatsuba sum")?;
        Self::try_reserve_slot(&mut self.sums, 2 * depth + 1, sum_b_bytes, "karatsuba sum")?;
        for offset in 0..3 {
            Self::try_reserve_slot(
                &mut self.products,
                3 * depth + offset,
                product_bytes,
                "karatsuba product",
            )?;
        }
        self.try_warm_depth(split, depth + 1, base, a_row_bytes, b_row_bytes)
    }

    fn try_warm_mulders(
        &mut self,
        out_count: usize,
        row_bytes: usize,
        s_base: usize,
    ) -> Result<(), AllocationError> {
        let mut rem = out_count;
        let mut depth = 0_usize;
        while rem >= s_base && rem >= 2 {
            let k = mulders_split(rem);
            let slot_bytes = (2 * k - 1) * row_bytes;
            Self::try_reserve_slot(&mut self.mulders, depth, slot_bytes, "mulders workspace")?;
            rem -= k;
            depth += 1;
        }
        Ok(())
    }

    fn try_warm_middle_depth(
        &mut self,
        n: usize,
        depth: usize,
        base: usize,
        elem_bytes: usize,
    ) -> Result<(), AllocationError> {
        if n < base || n < 2 {
            return Ok(());
        }
        let h = n.div_ceil(2);
        let a_bytes = (2 * h - 1) * elem_bytes;
        let h_bytes = h * elem_bytes;
        Self::try_reserve_slot(
            &mut self.middle_ops,
            4 * depth,
            a_bytes,
            "middle product workspace",
        )?;
        for offset in 1..4 {
            Self::try_reserve_slot(
                &mut self.middle_ops,
                4 * depth + offset,
                h_bytes,
                "middle product workspace",
            )?;
        }
        self.try_warm_middle_depth(h, depth + 1, base, elem_bytes)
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

/// Overwrite `dst[..out_count * F::BYTES]` with the low `out_count`
/// coefficients of `a · b` via schoolbook accumulation.
pub(crate) fn schoolbook_low_into<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    out_count: usize,
) {
    let target = &mut dst[..out_count * F::BYTES];
    target.fill(0);
    if out_count == 0 {
        return;
    }
    let a_len = (a.len() / F::BYTES).min(out_count);
    let b_len = (b.len() / F::BYTES).min(out_count);
    if a_len == 0 || b_len == 0 {
        return;
    }
    let (src, src_len, fac, fac_len) = if a_len >= b_len {
        (a, a_len, b, b_len)
    } else {
        (b, b_len, a, a_len)
    };
    for j in 0..fac_len {
        let scale = F::decode(&fac[j * F::BYTES..(j + 1) * F::BYTES]);
        if scale.is_zero() {
            continue;
        }
        let span = src_len.min(out_count - j);
        let span_bytes = span * F::BYTES;
        let offset = j * F::BYTES;
        mul_add_slice::<F>(
            &mut target[offset..offset + span_bytes],
            scale,
            &src[..span_bytes],
        );
    }
}

/// Overwrite `dst` with the full schoolbook convolution `a · b`.
pub(crate) fn schoolbook_into<F: FieldBuffer>(dst: &mut [u8], a: &[u8], b: &[u8]) {
    debug_assert_eq!(dst.len() + F::BYTES, a.len() + b.len());
    dst.fill(0);
    if a.is_empty() || b.is_empty() {
        return;
    }
    let (src, fac) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let fac_len = fac.len() / F::BYTES;
    for j in 0..fac_len {
        let scale = F::decode(&fac[j * F::BYTES..(j + 1) * F::BYTES]);
        if scale.is_zero() {
            continue;
        }
        let offset = j * F::BYTES;
        ops::mul_add::<F>(&mut dst[offset..offset + src.len()], scale, src);
    }
}

/// Overwrite `dst[..(hi - lo) * F::BYTES]` with coefficients `[lo..hi)` of
/// `a · b` via schoolbook accumulation.
pub(crate) fn schoolbook_middle_into<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    lo: usize,
    hi: usize,
) {
    if hi <= lo {
        return;
    }
    let out_len = hi - lo;
    let target = &mut dst[..out_len * F::BYTES];
    target.fill(0);
    let a_len = a.len() / F::BYTES;
    let b_len = b.len() / F::BYTES;
    if a_len == 0 || b_len == 0 {
        return;
    }
    let (src, src_len, fac, fac_len) = if a_len >= b_len {
        (a, a_len, b, b_len)
    } else {
        (b, b_len, a, a_len)
    };
    let j_limit = fac_len.min(hi);
    for j in 0..j_limit {
        let scale = F::decode(&fac[j * F::BYTES..(j + 1) * F::BYTES]);
        if scale.is_zero() {
            continue;
        }
        let i_start = lo.saturating_sub(j);
        let i_end = src_len.min(hi - j);
        if i_start >= i_end {
            continue;
        }
        let span_bytes = (i_end - i_start) * F::BYTES;
        let dst_off = (i_start + j - lo) * F::BYTES;
        let src_off = i_start * F::BYTES;
        mul_add_slice::<F>(
            &mut target[dst_off..dst_off + span_bytes],
            scale,
            &src[src_off..src_off + span_bytes],
        );
    }
}

/// Overwrite `output[..out_rows * batch * F::BYTES]` with the low `out_rows`
/// rows of multiplying coefficient-major `left` (`left_count` rows of `batch`
/// lanes) by single-lane `scalar_right` (`right_count` elements).
pub(crate) fn schoolbook_broadcast_low_into<F: FieldBuffer>(
    output: &mut [u8],
    left: &[u8],
    left_count: usize,
    scalar_right: &[u8],
    right_count: usize,
    batch: usize,
    out_rows: usize,
) {
    let row_bytes = batch * F::BYTES;
    let target = &mut output[..out_rows * row_bytes];
    target.fill(0);
    if out_rows == 0 || batch == 0 || left_count == 0 || right_count == 0 {
        return;
    }
    let l_len = left_count.min(out_rows);
    let r_len = right_count.min(out_rows);
    for j in 0..r_len {
        let scale = F::decode(&scalar_right[j * F::BYTES..(j + 1) * F::BYTES]);
        if scale.is_zero() {
            continue;
        }
        let span_bytes = l_len.min(out_rows - j) * row_bytes;
        let offset = j * row_bytes;
        mul_add_slice::<F>(
            &mut target[offset..offset + span_bytes],
            scale,
            &left[..span_bytes],
        );
    }
}

#[inline]
fn mul_add_slice<F: FieldBuffer>(dst: &mut [u8], scale: fgf::Elem<F>, src: &[u8]) {
    if src.len() == F::BYTES {
        let out_elem = &mut dst[..F::BYTES];
        F::encode(out_elem, F::decode(out_elem).add(scale.mul(F::decode(src))));
    } else {
        ops::mul_add::<F>(dst, scale, src);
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

/// Write the low `out_count` coefficients of `a · b` into `dst` using the
/// Mulders recursive short-product over Karatsuba, overwriting every byte of
/// `dst[..out_count * F::BYTES]`.
pub(crate) fn karatsuba_low_into<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    out_count: usize,
    scratch: &mut KaratsubaScratch,
) {
    karatsuba_low_into_with_bases::<F>(
        dst,
        a,
        b,
        out_count,
        0,
        scratch,
        karatsuba_base::<F>(),
        short_product_base::<F>(),
    );
}

#[allow(clippy::too_many_arguments)]
fn karatsuba_low_into_with_bases<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    out_count: usize,
    depth: usize,
    scratch: &mut KaratsubaScratch,
    k_base: usize,
    s_base: usize,
) {
    let target = &mut dst[..out_count * F::BYTES];
    if out_count == 0 {
        return;
    }
    let a_len = (a.len() / F::BYTES).min(out_count);
    let b_len = (b.len() / F::BYTES).min(out_count);
    if a_len == 0 || b_len == 0 {
        target.fill(0);
        return;
    }
    let full = a_len + b_len - 1;
    if full <= out_count {
        let full_bytes = full * F::BYTES;
        if a_len.min(b_len) < k_base {
            schoolbook_into::<F>(
                &mut target[..full_bytes],
                &a[..a_len * F::BYTES],
                &b[..b_len * F::BYTES],
            );
        } else {
            karatsuba_into_with_base::<F>(
                &mut target[..full_bytes],
                &a[..a_len * F::BYTES],
                &b[..b_len * F::BYTES],
                0,
                scratch,
                k_base,
            );
        }
        if full_bytes < target.len() {
            target[full_bytes..].fill(0);
        }
        return;
    }
    if out_count < s_base || out_count < 2 || a_len.min(b_len) < k_base {
        schoolbook_low_into::<F>(
            target,
            &a[..a_len * F::BYTES],
            &b[..b_len * F::BYTES],
            out_count,
        );
        return;
    }

    let k = mulders_split(out_count);
    let a_lo_len = a_len.min(k);
    let b_lo_len = b_len.min(k);
    let (a_lo, a_hi) = a[..a_len * F::BYTES].split_at(a_lo_len * F::BYTES);
    let (b_lo, b_hi) = b[..b_len * F::BYTES].split_at(b_lo_len * F::BYTES);
    let z0_len = a_lo_len + b_lo_len - 1;
    let rem = out_count - k;
    let rem_bytes = rem * F::BYTES;
    let mut buf = scratch.take_mulders(depth, z0_len.max(rem) * F::BYTES);

    karatsuba_into_with_base::<F>(
        &mut buf[..z0_len * F::BYTES],
        a_lo,
        b_lo,
        0,
        scratch,
        k_base,
    );
    let copy_bytes = out_count.min(z0_len) * F::BYTES;
    target[..copy_bytes].copy_from_slice(&buf[..copy_bytes]);
    if copy_bytes < target.len() {
        target[copy_bytes..].fill(0);
    }

    if !b_hi.is_empty() && rem > 0 {
        let a_r = rem.min(a_lo_len);
        let b_r = rem.min(b_len - b_lo_len);
        karatsuba_low_into_with_bases::<F>(
            &mut buf[..rem_bytes],
            &a_lo[..a_r * F::BYTES],
            &b_hi[..b_r * F::BYTES],
            rem,
            depth + 1,
            scratch,
            k_base,
            s_base,
        );
        ops::add_assign::<F>(&mut target[k * F::BYTES..], &buf[..rem_bytes]);
    }
    if !a_hi.is_empty() && rem > 0 {
        let a_r = rem.min(a_len - a_lo_len);
        let b_r = rem.min(b_lo_len);
        karatsuba_low_into_with_bases::<F>(
            &mut buf[..rem_bytes],
            &a_hi[..a_r * F::BYTES],
            &b_lo[..b_r * F::BYTES],
            rem,
            depth + 1,
            scratch,
            k_base,
            s_base,
        );
        ops::add_assign::<F>(&mut target[k * F::BYTES..], &buf[..rem_bytes]);
    }
    scratch.mulders[depth] = buf;
}

/// Write the Hanrot–Quercia–Zimmermann Karatsuba middle product `MP_n(a, b)`
/// into `dst[..n * F::BYTES]`, where `C[r] = Σ_{j=0}^{n-1} a[n - 1 + r - j] b[j]`.
///
/// Inputs shorter than `2 * n - 1` or `n` coefficients are conceptually
/// zero-padded at the high end. Exact in every characteristic.
pub(crate) fn karatsuba_middle_into<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    n: usize,
    scratch: &mut KaratsubaScratch,
) {
    karatsuba_middle_into_with_base::<F>(dst, a, b, n, 0, scratch, karatsuba_base::<F>());
}

fn write_padded<F: FieldBuffer>(
    dst: &mut [u8],
    src: &[u8],
    src_len: usize,
    pad_left: usize,
    logical_start: usize,
    len: usize,
) {
    dst[..len * F::BYTES].fill(0);
    let lo = logical_start.max(pad_left);
    let hi = (logical_start + len).min(pad_left + src_len);
    if lo < hi {
        let d_off = (lo - logical_start) * F::BYTES;
        let s_off = (lo - pad_left) * F::BYTES;
        let bytes = (hi - lo) * F::BYTES;
        dst[d_off..d_off + bytes].copy_from_slice(&src[s_off..s_off + bytes]);
    }
}

fn add_padded<F: FieldBuffer>(
    dst: &mut [u8],
    src: &[u8],
    src_len: usize,
    pad_left: usize,
    logical_start: usize,
    len: usize,
) {
    let lo = logical_start.max(pad_left);
    let hi = (logical_start + len).min(pad_left + src_len);
    if lo < hi {
        let d_off = (lo - logical_start) * F::BYTES;
        let s_off = (lo - pad_left) * F::BYTES;
        let bytes = (hi - lo) * F::BYTES;
        ops::add_assign::<F>(&mut dst[d_off..d_off + bytes], &src[s_off..s_off + bytes]);
    }
}

fn karatsuba_middle_into_with_base<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    b: &[u8],
    n: usize,
    depth: usize,
    scratch: &mut KaratsubaScratch,
    base: usize,
) {
    if n == 0 {
        return;
    }
    let a_len = (a.len() / F::BYTES).min(2 * n - 1);
    let b_len = (b.len() / F::BYTES).min(n);
    if a_len == 0 || b_len == 0 {
        dst[..n * F::BYTES].fill(0);
        return;
    }
    if n < base || n < 2 {
        schoolbook_middle_into::<F>(
            dst,
            &a[..a_len * F::BYTES],
            &b[..b_len * F::BYTES],
            n - 1,
            2 * n - 1,
        );
        return;
    }

    // Odd n = 2h - 1 virtually pads A with one zero on each side and B with
    // one zero at the high end, reducing to even order 2h and dropping the
    // final output coefficient.
    let h = n.div_ceil(2);
    let a_shift = n & 1;
    let a_sub_len = 2 * h - 1;
    let a_bytes = a_sub_len * F::BYTES;
    let h_bytes = h * F::BYTES;

    let mut a_tmp = scratch.take_middle_op(4 * depth, a_bytes);
    let mut b_tmp = scratch.take_middle_op(4 * depth + 1, h_bytes);
    let mut p1 = scratch.take_middle_op(4 * depth + 2, h_bytes);
    let mut p2 = scratch.take_middle_op(4 * depth + 3, h_bytes);

    // P0 = MP_h(A_L + A_M, B_1) into dst[0..h].
    write_padded::<F>(&mut a_tmp, a, a_len, a_shift, 0, a_sub_len);
    add_padded::<F>(&mut a_tmp, a, a_len, a_shift, h, a_sub_len);
    write_padded::<F>(&mut b_tmp, b, b_len, 0, h, h);
    karatsuba_middle_into_with_base::<F>(
        &mut dst[..h_bytes],
        &a_tmp,
        &b_tmp,
        h,
        depth + 1,
        scratch,
        base,
    );

    // P1 = MP_h(A_M + A_H, B_0) into p1.
    write_padded::<F>(&mut a_tmp, a, a_len, a_shift, h, a_sub_len);
    add_padded::<F>(&mut a_tmp, a, a_len, a_shift, 2 * h, a_sub_len);
    write_padded::<F>(&mut b_tmp, b, b_len, 0, 0, h);
    karatsuba_middle_into_with_base::<F>(&mut p1, &a_tmp, &b_tmp, h, depth + 1, scratch, base);

    // P2 = MP_h(A_M, B_0 - B_1) into p2; b_tmp currently holds B_0.
    write_padded::<F>(&mut a_tmp, a, a_len, a_shift, h, a_sub_len);
    let b1_len = b_len.saturating_sub(h);
    if b1_len > 0 {
        ops::sub_assign::<F>(
            &mut b_tmp[..b1_len * F::BYTES],
            &b[h_bytes..(h + b1_len) * F::BYTES],
        );
    }
    karatsuba_middle_into_with_base::<F>(&mut p2, &a_tmp, &b_tmp, h, depth + 1, scratch, base);

    // C[0..h] = P0 + P2, C[h..n] = P1 - P2.
    ops::add_assign::<F>(&mut dst[..h_bytes], &p2);
    let hi_len = n - h;
    let hi_bytes = hi_len * F::BYTES;
    ops::sub_into::<F>(
        &mut dst[h_bytes..n * F::BYTES],
        &p1[..hi_bytes],
        &p2[..hi_bytes],
    );

    scratch.middle_ops[4 * depth] = a_tmp;
    scratch.middle_ops[4 * depth + 1] = b_tmp;
    scratch.middle_ops[4 * depth + 2] = p1;
    scratch.middle_ops[4 * depth + 3] = p2;
}

/// Write the full Karatsuba product of coefficient-major batched `a` (`batch`
/// lanes per row) by single-lane `scalar_b`, directly without broadcasting
/// `scalar_b`.
pub(crate) fn karatsuba_broadcast_into<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    scalar_b: &[u8],
    batch: usize,
    scratch: &mut KaratsubaScratch,
) {
    karatsuba_broadcast_into_with_base::<F>(
        dst,
        a,
        scalar_b,
        batch,
        0,
        scratch,
        karatsuba_base::<F>(),
    );
}

fn karatsuba_broadcast_into_with_base<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    scalar_b: &[u8],
    batch: usize,
    depth: usize,
    scratch: &mut KaratsubaScratch,
    base: usize,
) {
    let row_bytes = batch * F::BYTES;
    let a_count = a.len() / row_bytes;
    let b_count = scalar_b.len() / F::BYTES;
    if a_count == 0 || b_count == 0 {
        dst.fill(0);
        return;
    }
    let full = a_count + b_count - 1;
    if a_count.min(b_count) < base {
        schoolbook_broadcast_low_into::<F>(dst, a, a_count, scalar_b, b_count, batch, full);
        return;
    }

    let split = a_count.max(b_count).div_ceil(2);
    let split_a_bytes = split * row_bytes;
    let split_b_bytes = split * F::BYTES;
    let a_split = split_a_bytes.min(a.len());
    let b_split = split_b_bytes.min(scalar_b.len());
    let (a_low, a_high) = a.split_at(a_split);
    let (b_low, b_high) = scalar_b.split_at(b_split);

    let a_lo_c = a_split / row_bytes;
    let b_lo_c = b_split / F::BYTES;
    let low_len = (a_lo_c + b_lo_c - 1) * row_bytes;
    let mut z0 = scratch.take_product(3 * depth, low_len);
    karatsuba_broadcast_into_with_base::<F>(&mut z0, a_low, b_low, batch, depth + 1, scratch, base);

    let has_high = !a_high.is_empty() && !b_high.is_empty();
    let z2 = if has_high {
        let a_hi_c = a_high.len() / row_bytes;
        let b_hi_c = b_high.len() / F::BYTES;
        let high_len = (a_hi_c + b_hi_c - 1) * row_bytes;
        let mut z2 = scratch.take_product(3 * depth + 1, high_len);
        karatsuba_broadcast_into_with_base::<F>(
            &mut z2,
            a_high,
            b_high,
            batch,
            depth + 1,
            scratch,
            base,
        );
        Some(z2)
    } else {
        None
    };

    let mut sum_a = scratch.take_sum(2 * depth, split_a_bytes);
    sum_a[..a_low.len()].copy_from_slice(a_low);
    if a_low.len() < split_a_bytes {
        sum_a[a_low.len()..].fill(0);
    }
    add_elementwise::<F>(&mut sum_a, a_high);

    let mut sum_b = scratch.take_sum(2 * depth + 1, split_b_bytes);
    sum_b[..b_low.len()].copy_from_slice(b_low);
    if b_low.len() < split_b_bytes {
        sum_b[b_low.len()..].fill(0);
    }
    add_elementwise::<F>(&mut sum_b, b_high);

    let sums_empty = ops::is_zero::<F>(&sum_a) || ops::is_zero::<F>(&sum_b);
    let middle = if sums_empty {
        None
    } else {
        let middle_len = (2 * split - 1) * row_bytes;
        let mut middle = scratch.take_product(3 * depth + 2, middle_len);
        karatsuba_broadcast_into_with_base::<F>(
            &mut middle,
            &sum_a,
            &sum_b,
            batch,
            depth + 1,
            scratch,
            base,
        );
        Some(middle)
    };

    let z0_copy = dst.len().min(z0.len());
    dst[..z0_copy].copy_from_slice(&z0[..z0_copy]);
    if z0_copy < dst.len() {
        dst[z0_copy..].fill(0);
    }
    if let Some(ref middle) = middle {
        add_into::<F>(dst, split_a_bytes, middle);
    }
    sub_into::<F>(dst, split_a_bytes, &z0);
    if let Some(ref z2) = z2 {
        sub_into::<F>(dst, split_a_bytes, z2);
        add_into::<F>(dst, 2 * split_a_bytes, z2);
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

/// Write the low `out_rows` rows of multiplying coefficient-major batched `a`
/// by single-lane `scalar_b` using Mulders recursion over broadcast Karatsuba.
pub(crate) fn karatsuba_broadcast_low_into<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    scalar_b: &[u8],
    batch: usize,
    out_rows: usize,
    scratch: &mut KaratsubaScratch,
) {
    karatsuba_broadcast_low_into_with_bases::<F>(
        dst,
        a,
        scalar_b,
        batch,
        out_rows,
        0,
        scratch,
        karatsuba_base::<F>(),
        short_product_base::<F>(),
    );
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn karatsuba_broadcast_low_into_with_bases<F: FieldBuffer>(
    dst: &mut [u8],
    a: &[u8],
    scalar_b: &[u8],
    batch: usize,
    out_rows: usize,
    depth: usize,
    scratch: &mut KaratsubaScratch,
    k_base: usize,
    s_base: usize,
) {
    let row_bytes = batch * F::BYTES;
    let target = &mut dst[..out_rows * row_bytes];
    if out_rows == 0 || batch == 0 {
        return;
    }
    let a_len = (a.len() / row_bytes).min(out_rows);
    let b_len = (scalar_b.len() / F::BYTES).min(out_rows);
    if a_len == 0 || b_len == 0 {
        target.fill(0);
        return;
    }
    let full = a_len + b_len - 1;
    if full <= out_rows {
        let full_bytes = full * row_bytes;
        if a_len.min(b_len) < k_base {
            schoolbook_broadcast_low_into::<F>(
                &mut target[..full_bytes],
                &a[..a_len * row_bytes],
                a_len,
                &scalar_b[..b_len * F::BYTES],
                b_len,
                batch,
                full,
            );
        } else {
            karatsuba_broadcast_into_with_base::<F>(
                &mut target[..full_bytes],
                &a[..a_len * row_bytes],
                &scalar_b[..b_len * F::BYTES],
                batch,
                0,
                scratch,
                k_base,
            );
        }
        if full_bytes < target.len() {
            target[full_bytes..].fill(0);
        }
        return;
    }
    if out_rows < s_base || out_rows < 2 || a_len.min(b_len) < k_base {
        schoolbook_broadcast_low_into::<F>(
            target,
            &a[..a_len * row_bytes],
            a_len,
            &scalar_b[..b_len * F::BYTES],
            b_len,
            batch,
            out_rows,
        );
        return;
    }

    let k = mulders_split(out_rows);
    let a_lo_len = a_len.min(k);
    let b_lo_len = b_len.min(k);
    let (a_lo, a_hi) = a[..a_len * row_bytes].split_at(a_lo_len * row_bytes);
    let (b_lo, b_hi) = scalar_b[..b_len * F::BYTES].split_at(b_lo_len * F::BYTES);
    let z0_len = a_lo_len + b_lo_len - 1;
    let rem = out_rows - k;
    let rem_bytes = rem * row_bytes;
    let mut buf = scratch.take_mulders(depth, z0_len.max(rem) * row_bytes);

    karatsuba_broadcast_into_with_base::<F>(
        &mut buf[..z0_len * row_bytes],
        a_lo,
        b_lo,
        batch,
        0,
        scratch,
        k_base,
    );
    let copy_bytes = out_rows.min(z0_len) * row_bytes;
    target[..copy_bytes].copy_from_slice(&buf[..copy_bytes]);
    if copy_bytes < target.len() {
        target[copy_bytes..].fill(0);
    }

    if !b_hi.is_empty() && rem > 0 {
        let a_r = rem.min(a_lo_len);
        let b_r = rem.min(b_len - b_lo_len);
        karatsuba_broadcast_low_into_with_bases::<F>(
            &mut buf[..rem_bytes],
            &a_lo[..a_r * row_bytes],
            &b_hi[..b_r * F::BYTES],
            batch,
            rem,
            depth + 1,
            scratch,
            k_base,
            s_base,
        );
        ops::add_assign::<F>(&mut target[k * row_bytes..], &buf[..rem_bytes]);
    }
    if !a_hi.is_empty() && rem > 0 {
        let a_r = rem.min(a_len - a_lo_len);
        let b_r = rem.min(b_lo_len);
        karatsuba_broadcast_low_into_with_bases::<F>(
            &mut buf[..rem_bytes],
            &a_hi[..a_r * row_bytes],
            &b_lo[..b_r * F::BYTES],
            batch,
            rem,
            depth + 1,
            scratch,
            k_base,
            s_base,
        );
        ops::add_assign::<F>(&mut target[k * row_bytes..], &buf[..rem_bytes]);
    }
    scratch.mulders[depth] = buf;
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
        scratch.try_warm_with_base::<Gf8B>(64, 32).unwrap();
        karatsuba_into_with_base::<Gf8B>(&mut got, &a, &b, 0, &mut scratch, 32);
        assert_eq!(got, expected);
    }

    #[test]
    fn schoolbook_low_and_middle_match_full_product() {
        fn check<F: FieldBuffer>(a_len: usize, b_len: usize, seed: u64) {
            let a = noise_packed::<F>(a_len, seed);
            let b = noise_packed::<F>(b_len, seed ^ 0xBEEF);
            let full_len = a_len + b_len - 1;
            let mut full = alloc::vec![0_u8; full_len * F::BYTES];
            schoolbook_into::<F>(&mut full, &a, &b);

            for out_count in [0_usize, 1, 7, full_len.min(a_len), full_len, full_len + 5] {
                let mut got = alloc::vec![0xAA_u8; out_count * F::BYTES];
                schoolbook_low_into::<F>(&mut got, &a, &b, out_count);
                let copy = full_len.min(out_count) * F::BYTES;
                assert_eq!(
                    &got[..copy],
                    &full[..copy],
                    "low {a_len}x{b_len}->{out_count}"
                );
                assert!(got[copy..].iter().all(|&byte| byte == 0));
            }
            for &(lo, hi) in &[
                (0, 1),
                (0, full_len),
                (a_len / 2, a_len.min(full_len)),
                (full_len - 1, full_len + 3),
                (full_len + 2, full_len + 7),
            ] {
                if hi <= lo {
                    continue;
                }
                let mut got = alloc::vec![0xAA_u8; (hi - lo) * F::BYTES];
                schoolbook_middle_into::<F>(&mut got, &a, &b, lo, hi);
                for idx in lo..hi {
                    let g_off = (idx - lo) * F::BYTES;
                    if idx < full_len {
                        assert_eq!(
                            &got[g_off..g_off + F::BYTES],
                            &full[idx * F::BYTES..(idx + 1) * F::BYTES],
                            "middle {a_len}x{b_len} [{lo}..{hi}) @ {idx}"
                        );
                    } else {
                        assert!(got[g_off..g_off + F::BYTES].iter().all(|&byte| byte == 0));
                    }
                }
            }
        }
        check::<Gf8B>(40, 19, 0x1001);
        check::<Gf8B>(19, 40, 0x1002);
        check::<Mersenne31>(35, 22, 0x1003);
        #[cfg(feature = "fft")]
        check::<Goldilocks>(25, 17, 0x1004);
    }

    #[test]
    fn mulders_low_and_hqz_middle_match_schoolbook_across_characteristics() {
        fn check_low<F: FieldBuffer>(a_len: usize, b_len: usize, out_count: usize, seed: u64) {
            let a = noise_packed::<F>(a_len, seed);
            let b = noise_packed::<F>(b_len, seed ^ 0x1234);
            let mut expected = alloc::vec![0_u8; out_count * F::BYTES];
            schoolbook_low_into::<F>(&mut expected, &a, &b, out_count);
            let mut got = alloc::vec![0xCC_u8; out_count * F::BYTES];
            let mut scratch = KaratsubaScratch::new();
            scratch
                .try_warm_with_base::<F>(a_len.max(b_len), 8)
                .unwrap();
            scratch.try_warm_mulders(out_count, F::BYTES, 12).unwrap();
            karatsuba_low_into_with_bases::<F>(&mut got, &a, &b, out_count, 0, &mut scratch, 8, 12);
            assert_eq!(got, expected, "mulders {a_len}x{b_len} mod X^{out_count}");
        }
        fn check_mid<F: FieldBuffer>(a_len: usize, b_len: usize, n: usize, seed: u64) {
            let a = noise_packed::<F>(a_len, seed);
            let b = noise_packed::<F>(b_len, seed ^ 0x5678);
            let mut expected = alloc::vec![0_u8; n * F::BYTES];
            schoolbook_middle_into::<F>(&mut expected, &a, &b, n - 1, 2 * n - 1);
            let mut got = alloc::vec![0xDD_u8; n * F::BYTES];
            let mut scratch = KaratsubaScratch::new();
            scratch.try_warm_middle_depth(n, 0, 4, F::BYTES).unwrap();
            karatsuba_middle_into_with_base::<F>(&mut got, &a, &b, n, 0, &mut scratch, 4);
            assert_eq!(got, expected, "hqz {a_len}x{b_len} n={n}");
        }

        for &(a, b, t) in &[
            (64, 64, 64),
            (63, 63, 63),
            (100, 100, 77),
            (40, 100, 64),
            (100, 40, 64),
            (20, 20, 50),
            (0, 20, 16),
        ] {
            check_low::<Gf8B>(a, b, t, 0x2001);
            check_low::<Mersenne31>(a, b, t, 0x2002);
            #[cfg(feature = "fft")]
            check_low::<Goldilocks>(a, b, t, 0x2003);
        }
        for &(a, b, n) in &[
            (31, 16, 16),
            (33, 17, 17),
            (63, 32, 32),
            (61, 31, 31),
            (40, 25, 25),
            (40, 20, 31),
            (0, 16, 16),
        ] {
            check_mid::<Gf8B>(a, b, n, 0x3001);
            check_mid::<Mersenne31>(a, b, n, 0x3002);
            #[cfg(feature = "fft")]
            check_mid::<Goldilocks>(a, b, n, 0x3003);
        }
    }

    #[test]
    fn broadcast_karatsuba_and_mulders_match_schoolbook() {
        fn check<F: FieldBuffer>(a_len: usize, b_len: usize, batch: usize, out_rows: usize) {
            let row_bytes = batch * F::BYTES;
            let a = noise_packed::<F>(a_len * batch, 0x4001);
            let b = noise_packed::<F>(b_len, 0x4002);
            let mut expected = alloc::vec![0_u8; out_rows * row_bytes];
            schoolbook_broadcast_low_into::<F>(
                &mut expected,
                &a,
                a_len,
                &b,
                b_len,
                batch,
                out_rows,
            );

            let full = a_len + b_len - 1;
            let mut scratch = KaratsubaScratch::new();
            scratch
                .try_warm_depth(a_len.max(b_len), 0, 8, row_bytes, F::BYTES)
                .unwrap();
            scratch.try_warm_mulders(out_rows, row_bytes, 12).unwrap();
            let mut got = alloc::vec![0xEE_u8; out_rows * row_bytes];
            if out_rows == full {
                karatsuba_broadcast_into_with_base::<F>(
                    &mut got,
                    &a,
                    &b,
                    batch,
                    0,
                    &mut scratch,
                    8,
                );
            } else {
                karatsuba_broadcast_low_into_with_bases::<F>(
                    &mut got,
                    &a,
                    &b,
                    batch,
                    out_rows,
                    0,
                    &mut scratch,
                    8,
                    12,
                );
            }
            assert_eq!(
                got, expected,
                "broadcast {a_len}x{b_len} b={batch} t={out_rows}"
            );
        }
        for &(a, b, batch, t) in &[
            (32, 32, 4, 63),
            (32, 32, 4, 32),
            (45, 31, 3, 40),
            (20, 45, 2, 45),
        ] {
            check::<Gf8B>(a, b, batch, t);
            check::<Mersenne31>(a, b, batch, t);
            #[cfg(feature = "fft")]
            check::<Goldilocks>(a, b, batch, t);
        }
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

    #[test]
    fn try_reserve_slot_shrinks_existing_slot() {
        let mut slots = Vec::new();
        KaratsubaScratch::try_reserve_slot(&mut slots, 0, 64, "test").unwrap();
        assert_eq!(slots[0].len(), 64);
        let cap = slots[0].capacity();
        KaratsubaScratch::try_reserve_slot(&mut slots, 0, 16, "test").unwrap();
        assert_eq!(slots[0].len(), 16);
        assert!(slots[0].capacity() >= cap);
    }

    #[test]
    fn karatsuba_low_covers_short_schoolbook_and_zero_tail() {
        fn check<F: FieldBuffer>(a_len: usize, b_len: usize, out_count: usize, seed: u64) {
            let a = noise_packed::<F>(a_len, seed);
            let b = noise_packed::<F>(b_len, seed ^ 0x5678);
            let mut expected = alloc::vec![0_u8; out_count * F::BYTES];
            schoolbook_low_into::<F>(&mut expected, &a, &b, out_count);
            let mut got = alloc::vec![0xCC_u8; out_count * F::BYTES];
            let mut scratch = KaratsubaScratch::new();
            scratch
                .try_warm_with_base::<F>(a_len.max(b_len), 8)
                .unwrap();
            scratch.try_warm_mulders(out_count, F::BYTES, 12).unwrap();
            karatsuba_low_into_with_bases::<F>(&mut got, &a, &b, out_count, 0, &mut scratch, 8, 12);
            assert_eq!(got, expected, "low {a_len}x{b_len}->{out_count}");
        }

        // `full <= out_count` with `min < k_base` and `full_bytes < target.len()`,
        // exact `full == out_count` with `min >= k_base`, and Mulders recursion
        // where `z0_len < out_count`.
        for &(a, b, out_count) in &[(5, 5, 16), (9, 8, 16), (10, 64, 64)] {
            check::<Gf8B>(a, b, out_count, 0x6101);
            check::<Mersenne31>(a, b, out_count, 0x6102);
            check::<fgf::prime::Goldilocks>(a, b, out_count, 0x6103);
        }

        // Degenerate zero-length and empty-range recursion base guards.
        let mut scratch = KaratsubaScratch::new();
        schoolbook_middle_into::<Gf8B>(&mut [], &[], &[], 5, 5);
        let mut dst = alloc::vec![0xAA_u8; 8];
        karatsuba_into_with_base::<Gf8B>(&mut dst, &[], &[1, 2, 3, 4], 0, &mut scratch, 8);
        assert!(dst.iter().all(|&b| b == 0));
        dst.fill(0xAA);
        karatsuba_into_with_base::<Gf8B>(&mut dst, &[1, 2, 3, 4], &[], 0, &mut scratch, 8);
        assert!(dst.iter().all(|&b| b == 0));
        karatsuba_low_into_with_bases::<Gf8B>(&mut [], &[], &[], 0, 0, &mut scratch, 8, 12);
        karatsuba_middle_into_with_base::<Gf8B>(&mut [], &[], &[], 0, 0, &mut scratch, 8);

        // HQZ middle product with `b_len <= h` (`b1_len == 0`).
        let a = noise_packed::<Gf8B>(33, 0x6110);
        let b = noise_packed::<Gf8B>(8, 0x6111);
        let mut expected = alloc::vec![0_u8; 17];
        schoolbook_middle_into::<Gf8B>(&mut expected, &a, &b, 16, 33);
        let mut got = alloc::vec![0xDD_u8; 17];
        scratch.try_warm_middle_depth(17, 0, 4, 1).unwrap();
        karatsuba_middle_into_with_base::<Gf8B>(&mut got, &a, &b, 17, 0, &mut scratch, 4);
        assert_eq!(got, expected);
    }

    #[test]
    fn broadcast_karatsuba_covers_edge_shapes_and_canceling_sums() {
        type Gl = fgf::prime::Goldilocks;

        fn check_full<F: FieldBuffer>(a_len: usize, b_len: usize, batch: usize, seed: u64) {
            let row_bytes = batch * F::BYTES;
            let full = if a_len == 0 || b_len == 0 {
                1
            } else {
                a_len + b_len - 1
            };
            let a = noise_packed::<F>(a_len * batch, seed);
            let b = noise_packed::<F>(b_len, seed ^ 0x7777);
            let mut expected = alloc::vec![0_u8; full * row_bytes];
            schoolbook_broadcast_low_into::<F>(&mut expected, &a, a_len, &b, b_len, batch, full);
            let mut scratch = KaratsubaScratch::new();
            scratch
                .try_warm_depth(a_len.max(b_len).max(1), 0, 8, row_bytes, F::BYTES)
                .unwrap();
            let mut got = alloc::vec![0xEE_u8; full * row_bytes];
            karatsuba_broadcast_into_with_base::<F>(&mut got, &a, &b, batch, 0, &mut scratch, 8);
            assert_eq!(got, expected, "full {a_len}x{b_len} b={batch}");
        }

        // Zero operands, asymmetric splits (`a_low.len() < split_a_bytes` and
        // `b_low.len() < split_b_bytes`), and odd equal lengths.
        for &(a, b, batch) in &[
            (0, 10, 2),
            (10, 0, 2),
            (10, 40, 2),
            (40, 10, 2),
            (33, 33, 2),
        ] {
            check_full::<Gf8B>(a, b, batch, 0x6201);
            check_full::<Mersenne31>(a, b, batch, 0x6202);
            check_full::<Gl>(a, b, batch, 0x6203);
        }

        // Canceling sums (`sum_a == 0`) in broadcast Karatsuba.
        let batch = 2;
        let mut a = noise_packed::<Gf8B>(32 * batch, 0x6301);
        a.copy_within(0..16 * batch, 16 * batch);
        let b = noise_packed::<Gf8B>(32, 0x6302);
        let mut expected = alloc::vec![0_u8; 63 * batch];
        schoolbook_broadcast_low_into::<Gf8B>(&mut expected, &a, 32, &b, 32, batch, 63);
        let mut scratch = KaratsubaScratch::new();
        scratch.try_warm_depth(32, 0, 8, batch, 1).unwrap();
        let mut got = alloc::vec![0xAA_u8; 63 * batch];
        karatsuba_broadcast_into_with_base::<Gf8B>(&mut got, &a, &b, batch, 0, &mut scratch, 8);
        assert_eq!(got, expected);

        // Public wrapper `karatsuba_broadcast_into` on Goldilocks.
        let gl_a = noise_packed::<Gl>(64 * batch, 0x6401);
        let gl_b = noise_packed::<Gl>(64, 0x6402);
        let mut gl_expected = alloc::vec![0_u8; 127 * batch * Gl::BYTES];
        schoolbook_broadcast_low_into::<Gl>(&mut gl_expected, &gl_a, 64, &gl_b, 64, batch, 127);
        let mut gl_scratch = KaratsubaScratch::new();
        gl_scratch
            .try_warm_broadcast::<Gl>(64, batch * Gl::BYTES)
            .unwrap();
        let mut gl_got = alloc::vec![0xBB_u8; 127 * batch * Gl::BYTES];
        karatsuba_broadcast_into::<Gl>(&mut gl_got, &gl_a, &gl_b, batch, &mut gl_scratch);
        assert_eq!(gl_got, gl_expected);
    }

    #[test]
    fn broadcast_karatsuba_low_covers_edge_shapes() {
        type Gl = fgf::prime::Goldilocks;

        fn check_low<F: FieldBuffer>(
            a_len: usize,
            b_len: usize,
            batch: usize,
            out_rows: usize,
            seed: u64,
        ) {
            let row_bytes = batch * F::BYTES;
            let a = noise_packed::<F>(a_len * batch, seed);
            let b = noise_packed::<F>(b_len, seed ^ 0x8888);
            let mut expected = alloc::vec![0_u8; out_rows * row_bytes];
            schoolbook_broadcast_low_into::<F>(
                &mut expected,
                &a,
                a_len,
                &b,
                b_len,
                batch,
                out_rows,
            );
            let mut scratch = KaratsubaScratch::new();
            scratch
                .try_warm_depth(
                    a_len.max(b_len).max(1),
                    0,
                    8,
                    row_bytes.max(F::BYTES),
                    F::BYTES,
                )
                .unwrap();
            scratch
                .try_warm_mulders(out_rows.max(1), row_bytes.max(F::BYTES), 12)
                .unwrap();
            let mut got = alloc::vec![0xDD_u8; out_rows * row_bytes];
            karatsuba_broadcast_low_into_with_bases::<F>(
                &mut got,
                &a,
                &b,
                batch,
                out_rows,
                0,
                &mut scratch,
                8,
                12,
            );
            assert_eq!(got, expected, "low {a_len}x{b_len} b={batch} t={out_rows}");
        }

        // `karatsuba_broadcast_low_into_with_bases` edge shapes:
        // `out_rows == 0`, `a_len == 0`, `full <= out_rows` with `min < k_base`
        // and `min >= k_base`, and Mulders `copy_bytes < target.len()`.
        for &(a, b, batch, out_rows) in &[
            (10, 10, 2, 0),
            (0, 10, 2, 16),
            (10, 0, 2, 16),
            (5, 5, 2, 16),
            (12, 12, 2, 23),
            (12, 12, 2, 30),
            (10, 64, 2, 64),
            (64, 10, 2, 64),
        ] {
            check_low::<Gf8B>(a, b, batch, out_rows, 0x6501);
            check_low::<Mersenne31>(a, b, batch, out_rows, 0x6502);
            check_low::<Gl>(a, b, batch, out_rows, 0x6503);
        }
    }
}
