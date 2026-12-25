//! Truncated power-series arithmetic: Newton inversion and series division.

use alloc::vec::Vec;

use fgf::ops;
use fgf::{Elem, FieldBuffer, FieldElem};

use crate::error::{AllocationError, SeriesError, ZeroConstantTermError};
use crate::fields::characteristic;

use super::convolution::{
    ConvolutionScratch, auto_min_transform_full_size, multiply_rows_broadcast_into,
    multiply_rows_into, try_newton_step_ntt_into,
};
use super::dense::Polynomial;
use super::karatsuba::{
    karatsuba_base, karatsuba_crossover, karatsuba_middle_into, schoolbook_low_into,
    schoolbook_middle_into,
};

impl<F: FieldBuffer> Polynomial<F> {
    /// Return `self^{-1} mod x^t` by Newton doubling.
    ///
    /// The Newton step is `b ← b·(2 − a·b) mod x^{2k}`: if `a·b ≡ 1 (mod
    /// x^k)` then writing `a·b = 1 + x^k·r` collapses the update to
    /// `b − x^k·(b·r mod x^k)`, halving the second product. Seeded from the
    /// inverse of the constant term, the inverse costs `O(M(t))` against the
    /// `O(t²)` of the linear coefficient-at-a-time solve.
    ///
    /// In characteristic two the step collapses to `b ← a·b²`, where `b²`
    /// uses Frobenius linearity.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::ZeroConstantTerm`] when the constant
    /// coefficient is zero (the series is not invertible modulo `x^t`) and
    /// [`SeriesError::Allocation`] when an intermediate buffer cannot be
    /// reserved.
    pub fn inverse_mod_x_power(&self, t: usize) -> Result<Self, SeriesError> {
        self.inverse_mod_x_power_with_scratch(t, None)
    }

    /// Power-series inverse reusing an optional caller-owned
    /// [`ConvolutionScratch`] for large precisions.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn inverse_mod_x_power_with_scratch(
        &self,
        t: usize,
        external_scratch: Option<&mut ConvolutionScratch<F>>,
    ) -> Result<Self, SeriesError> {
        if t == 0 {
            return Ok(Self::zero());
        }
        if self.is_zero() {
            return Err(SeriesError::ZeroConstantTerm(ZeroConstantTermError {
                context: "truncated power-series inversion",
            }));
        }
        let constant = self.coefficient(0);
        if constant.is_zero() {
            return Err(SeriesError::ZeroConstantTerm(ZeroConstantTermError {
                context: "truncated power-series inversion",
            }));
        }
        if t == 1 {
            return Ok(Self::constant(constant.inv())?);
        }
        let is_char2 = characteristic::<F>() == 2;
        let mut owned_scratch = None;
        let min_full = if is_char2 {
            auto_min_transform_full_size::<F>(2)
        } else {
            auto_min_transform_full_size::<F>(1)
        };
        let crossover = karatsuba_crossover::<F>().min(min_full.div_ceil(2));
        let sparse_char2 =
            is_char2 && self.coefficients().filter(|c| !c.is_zero()).count() < crossover;
        let use_conv = if sparse_char2 {
            false
        } else if let Some(s) = &external_scratch {
            s.max_left() >= t && s.max_right() >= t && s.max_batch() >= 1
        } else if is_char2 {
            let half_cap = t.div_ceil(2);
            if half_cap >= crossover {
                owned_scratch = Some(ConvolutionScratch::<F>::new_for_auto(
                    half_cap, half_cap, 2,
                )?);
                true
            } else {
                false
            }
        } else if t >= crossover {
            owned_scratch = Some(ConvolutionScratch::<F>::new_for_auto(t, t, 1)?);
            true
        } else {
            false
        };
        let mut conv = if use_conv {
            external_scratch.or(owned_scratch.as_mut())
        } else {
            None
        };
        if !is_char2 && let Some(scratch) = conv.as_deref_mut() {
            let middle_cap = t.div_ceil(2).min(min_full);
            if middle_cap >= karatsuba_base::<F>() {
                scratch.warm_middle(middle_cap)?;
            }
        }

        let mut inverse = Self::constant(constant.inv())?;
        let mut squared = Self::zero();
        let mut product = Self::zero();
        let mut correction = Self::zero();
        let mut precision = 1_usize;
        let byte_cap = if is_char2 {
            t.div_ceil(2).checked_mul(2)
        } else {
            Some(t)
        }
        .and_then(|rows| rows.checked_mul(F::BYTES))
        .unwrap_or_else(|| panic!("inverse_mod_x_power: precision bytes exceed the address space"));
        let mut work = Vec::new();
        if conv.is_some() {
            work.try_reserve_exact(byte_cap)
                .map_err(|_| AllocationError {
                    context: "series inversion workspace",
                    elements: t,
                    element_size: F::BYTES,
                })?;
            work.resize(byte_cap, 0);
        }

        while precision < t {
            let doubled = precision.saturating_mul(2).min(t);
            let a_len = self.coefficient_count().min(doubled);
            let high_len = doubled - precision;
            if is_char2 {
                // b ← a·b² mod x^{doubled}, with Frobenius squaring.
                let half_len = doubled.div_ceil(2);
                let b_half = half_len.min(inverse.coefficient_count());
                debug_assert!(b_half > 0);
                if let Some(scratch) = conv.as_deref_mut()
                    && scratch.max_batch() >= 2
                    && precision >= 2
                    && half_len <= scratch.max_left()
                    && half_len <= scratch.max_right()
                {
                    squared.set_zero();
                    squared.resize_coefficients(b_half)?;
                    for degree in 0..b_half {
                        let coeff = inverse.coefficient(degree);
                        if !coeff.is_zero() {
                            let start = degree * F::BYTES;
                            F::encode(
                                &mut squared.coefficients[start..start + F::BYTES],
                                coeff.mul(coeff),
                            );
                        }
                    }
                    let a_rows = a_len.div_ceil(2);
                    let a_row_bytes = a_rows * 2 * F::BYTES;
                    let a_interleaved: &[u8] = if a_len == a_rows * 2 {
                        &self.coefficients[..a_len * F::BYTES]
                    } else {
                        product.set_zero();
                        product.resize_coefficients(a_rows * 2)?;
                        product.coefficients[..a_len * F::BYTES]
                            .copy_from_slice(&self.coefficients[..a_len * F::BYTES]);
                        &product.coefficients[..a_row_bytes]
                    };
                    let out_rows = (a_rows + b_half - 1).min(half_len);
                    let out_bytes = out_rows * 2 * F::BYTES;
                    multiply_rows_broadcast_into::<F>(
                        &mut work[..out_bytes],
                        a_interleaved,
                        a_rows,
                        &squared.coefficients[..b_half * F::BYTES],
                        b_half,
                        2,
                        half_len,
                        scratch,
                    )?;
                    let end = doubled.min(out_rows * 2);
                    if end > precision {
                        inverse.resize_coefficients(end)?;
                        inverse.coefficients[precision * F::BYTES..end * F::BYTES]
                            .copy_from_slice(&work[precision * F::BYTES..end * F::BYTES]);
                        inverse.normalize();
                    }
                } else if let Some(scratch) = conv.as_deref_mut()
                    && half_len <= scratch.max_left()
                    && doubled <= scratch.max_right()
                {
                    squared.set_zero();
                    squared.resize_coefficients((2 * b_half - 1).min(doubled))?;
                    for degree in 0..b_half {
                        let target = 2 * degree;
                        debug_assert!(target < doubled);
                        let coeff = inverse.coefficient(degree);
                        if !coeff.is_zero() {
                            let start = target * F::BYTES;
                            F::encode(
                                &mut squared.coefficients[start..start + F::BYTES],
                                coeff.mul(coeff),
                            );
                        }
                    }
                    squared.normalize();
                    let sq_len = squared.coefficient_count();
                    let out_rows = (a_len + sq_len - 1).min(doubled);
                    let out_bytes = out_rows * F::BYTES;
                    multiply_rows_into::<F>(
                        &mut work[..out_bytes],
                        &self.coefficients[..a_len * F::BYTES],
                        a_len,
                        squared.as_packed(),
                        sq_len,
                        1,
                        doubled,
                        scratch,
                    )?;
                    inverse.assign_packed(&work[..out_bytes])?;
                } else {
                    // Direct char-2 middle-product schoolbook over [k..doubled),
                    // skipping the zero-spread buffer.
                    let mut hi = core::mem::take(&mut product);
                    hi.set_zero();
                    hi.resize_coefficients(high_len)?;
                    for j in 0..b_half {
                        let coeff = inverse.coefficient(j);
                        if coeff.is_zero() {
                            continue;
                        }
                        let sq = coeff.mul(coeff);
                        let d_start = precision.max(2 * j);
                        let d_end = doubled.min(2 * j + a_len);
                        if d_start < d_end {
                            let span = (d_end - d_start) * F::BYTES;
                            let src_off = (d_start - 2 * j) * F::BYTES;
                            let dst_off = (d_start - precision) * F::BYTES;
                            ops::mul_add::<F>(
                                &mut hi.coefficients[dst_off..dst_off + span],
                                sq,
                                &self.coefficients[src_off..src_off + span],
                            );
                        }
                    }
                    hi.normalize();
                    if !hi.is_zero() {
                        inverse.resize_coefficients(precision + hi.coefficient_count())?;
                        let start = precision * F::BYTES;
                        let len = hi.coefficients.len();
                        inverse.coefficients[start..start + len].copy_from_slice(&hi.coefficients);
                        inverse.normalize();
                    }
                    product = hi;
                }
            } else {
                // Half-length Newton: a·b = 1 + x^k·r (mod x^{doubled}),
                // b_next = b − x^k·(b·r mod x^{doubled − k}).
                let b_len = inverse.coefficient_count().min(precision);
                if let Some(scratch) = conv.as_deref_mut() {
                    if try_newton_step_ntt_into::<F>(
                        &mut work[..high_len * F::BYTES],
                        &self.coefficients[..a_len * F::BYTES],
                        a_len,
                        &inverse.coefficients[..b_len * F::BYTES],
                        b_len,
                        precision,
                        doubled,
                        scratch,
                    ) {
                        let r_end = work[..high_len * F::BYTES]
                            .chunks_exact(F::BYTES)
                            .rposition(|chunk| !F::decode(chunk).is_zero())
                            .map_or(0, |index| index + 1);
                        if r_end > 0 {
                            let len = r_end * F::BYTES;
                            ops::mul_assign::<F>(&mut work[..len], Elem::<F>::ONE.neg());
                            inverse.resize_coefficients(precision + r_end)?;
                            let start = precision * F::BYTES;
                            inverse.coefficients[start..start + len].copy_from_slice(&work[..len]);
                            inverse.normalize();
                        }
                        precision = doubled;
                        continue;
                    }
                    // Step A fallback: HQZ middle-product above Karatsuba base,
                    // schoolbook middle-product below.
                    let k_base = karatsuba_base::<F>();
                    if high_len >= k_base && precision >= k_base && high_len * 4 >= precision {
                        karatsuba_middle_into::<F>(
                            &mut work[..precision * F::BYTES],
                            &self.coefficients[F::BYTES..a_len * F::BYTES],
                            &inverse.coefficients[..b_len * F::BYTES],
                            precision,
                            scratch.karatsuba_mut(),
                        );
                    } else {
                        schoolbook_middle_into::<F>(
                            &mut work[..high_len * F::BYTES],
                            &self.coefficients[..a_len * F::BYTES],
                            &inverse.coefficients[..b_len * F::BYTES],
                            precision,
                            doubled,
                        );
                    }
                    let r_len = work[..high_len * F::BYTES]
                        .chunks_exact(F::BYTES)
                        .rposition(|chunk| !F::decode(chunk).is_zero())
                        .map_or(0, |index| index + 1);
                    if r_len == 0 {
                        precision = doubled;
                        continue;
                    }
                    let b_trunc = b_len.min(high_len);
                    let corr_rows = (b_trunc + r_len - 1).min(high_len);
                    product.set_zero();
                    product.resize_coefficients(corr_rows)?;
                    multiply_rows_into::<F>(
                        &mut product.coefficients[..corr_rows * F::BYTES],
                        &inverse.coefficients[..b_trunc * F::BYTES],
                        b_trunc,
                        &work[..r_len * F::BYTES],
                        r_len,
                        1,
                        high_len,
                        scratch,
                    )?;
                    product.normalize();
                } else {
                    correction.set_zero();
                    correction.resize_coefficients(high_len)?;
                    schoolbook_middle_into::<F>(
                        &mut correction.coefficients[..high_len * F::BYTES],
                        &self.coefficients[..a_len * F::BYTES],
                        &inverse.coefficients[..b_len * F::BYTES],
                        precision,
                        doubled,
                    );
                    correction.normalize();
                    if correction.is_zero() {
                        precision = doubled;
                        continue;
                    }
                    let b_trunc = b_len.min(high_len);
                    let corr_rows = (b_trunc + correction.coefficient_count() - 1).min(high_len);
                    product.set_zero();
                    product.resize_coefficients(corr_rows)?;
                    schoolbook_low_into::<F>(
                        &mut product.coefficients[..corr_rows * F::BYTES],
                        &inverse.coefficients[..b_trunc * F::BYTES],
                        correction.as_packed(),
                        corr_rows,
                    );
                    product.normalize();
                }
                if !product.is_zero() {
                    product.negate_assign();
                    inverse.resize_coefficients(precision + product.coefficient_count())?;
                    let start = precision * F::BYTES;
                    let len = product.coefficients.len();
                    inverse.coefficients[start..start + len].copy_from_slice(&product.coefficients);
                    inverse.normalize();
                }
            }
            precision = doubled;
        }
        inverse.truncate(t);
        Ok(inverse)
    }

    /// Return `self` with coefficients in reverse order.
    ///
    /// `reverse(p)(X) = X^{deg p} · p(1/X)`; the zero polynomial reverses to
    /// itself. This is the standard Padé helper pairing with
    /// [`Self::inverse_mod_x_power`].
    #[must_use]
    pub fn reverse(&self) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let count = self.coefficient_count();
        let mut reversed = alloc::vec![0_u8; self.coefficients.len()];
        for degree in 0..count {
            let source = degree * F::BYTES;
            let destination = (count - 1 - degree) * F::BYTES;
            reversed[destination..destination + F::BYTES]
                .copy_from_slice(&self.coefficients[source..source + F::BYTES]);
        }
        Self::from_packed_canonical(reversed)
    }
}

/// Return `a * b^{-1} mod x^t`.
///
/// # Errors
///
/// Returns [`SeriesError::ZeroConstantTerm`] when `b`'s constant coefficient
/// is zero and [`SeriesError::Allocation`] when an intermediate buffer cannot
/// be reserved.
pub fn series_divide<F: FieldBuffer>(
    a: &Polynomial<F>,
    b: &Polynomial<F>,
    t: usize,
) -> Result<Polynomial<F>, SeriesError> {
    let inverse = b.inverse_mod_x_power(t)?;
    Ok(a.multiply_truncated(&inverse, t)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    type Gf64 = fgf::FiniteField<2, 64, fgf::extension::Extension<fgf::binary::Rijndael64, 2>>;

    #[test]
    fn char2_inverse_with_interior_zeros_and_external_single_lane_scratch() {
        let precision = 1024;
        // `1 + X^64 * p(X)` has 551 nonzero coefficients (above the char-2
        // convolution crossover on every tier) while leaving `a_len = 1` at
        // early doublings and zero interior coefficients in the inverse.
        let mut coeffs = alloc::vec![Elem::<Gf64>::ZERO; 614];
        coeffs[0] = Elem::<Gf64>::ONE;
        for (i, slot) in coeffs.iter_mut().enumerate().skip(64) {
            let word = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            *slot = Gf64::decode(&word.to_le_bytes());
        }
        let unit = Polynomial::<Gf64>::from_coefficients(&coeffs).unwrap();

        let inv_auto = unit.inverse_mod_x_power(precision).unwrap();
        assert_eq!(
            unit.multiply_truncated(&inv_auto, precision).unwrap(),
            Polynomial::<Gf64>::one().unwrap()
        );
        assert!(inv_auto.coefficient(1).is_zero());

        let mut ext_scratch =
            ConvolutionScratch::<Gf64>::new_for_auto(precision, precision, 1).unwrap();
        let inv_ext = unit
            .inverse_mod_x_power_with_scratch(precision, Some(&mut ext_scratch))
            .unwrap();
        assert_eq!(inv_ext, inv_auto);
    }
}
