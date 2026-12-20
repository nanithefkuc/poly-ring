//! Truncated power-series arithmetic: Newton inversion and series division.

use alloc::vec::Vec;

use fgf::FieldBuffer;
use fgf::FieldElem;

use crate::error::{AllocationError, SeriesError, ZeroConstantTermError};
use crate::fields::characteristic;

use super::convolution::{ConvolutionScratch, auto_min_transform_full_size, multiply_rows_into};
use super::dense::Polynomial;
use super::karatsuba::karatsuba_crossover;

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
        let mut owned_scratch = None;
        let min_full = auto_min_transform_full_size::<F>(1);
        let crossover = karatsuba_crossover::<F>().min(min_full.div_ceil(2));
        let sparse_char2 = characteristic::<F>() == 2
            && self.coefficients().filter(|c| !c.is_zero()).count() < crossover;
        let use_conv = if sparse_char2 {
            false
        } else if let Some(s) = &external_scratch {
            s.max_left() >= t && s.max_right() >= t && s.max_batch() >= 1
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

        let mut inverse = Self::constant(constant.inv())?;
        let mut squared = Self::zero();
        let mut product = Self::zero();
        let mut correction = Self::zero();
        let mut precision = 1_usize;
        let byte_cap = t.checked_mul(F::BYTES).unwrap_or_else(|| {
            panic!("inverse_mod_x_power: precision bytes exceed the address space")
        });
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
            if characteristic::<F>() == 2 {
                // b ← a·b² mod x^{doubled}, with Frobenius squaring.
                let half_len = doubled.div_ceil(2).min(inverse.coefficient_count());
                debug_assert!(half_len > 0);
                squared.set_zero();
                squared.resize_coefficients((2 * half_len - 1).min(doubled))?;
                for degree in 0..half_len {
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
                if let Some(scratch) = conv.as_deref_mut() {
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
                    self.multiply_truncated_into(&squared, doubled, &mut product)?;
                    core::mem::swap(&mut inverse, &mut product);
                }
            } else {
                // Half-length Newton: a·b = 1 + x^k·r (mod x^{doubled}),
                // b_next = b − x^k·(b·r mod x^{doubled − k}).
                let b_len = inverse.coefficient_count().min(precision);
                let high_len = doubled - precision;
                if let Some(scratch) = conv.as_deref_mut() {
                    let ab_rows = (a_len + b_len - 1).min(doubled);
                    let ab_bytes = ab_rows * F::BYTES;
                    multiply_rows_into::<F>(
                        &mut work[..ab_bytes],
                        &self.coefficients[..a_len * F::BYTES],
                        a_len,
                        &inverse.coefficients[..b_len * F::BYTES],
                        b_len,
                        1,
                        doubled,
                        scratch,
                    )?;
                    if ab_rows <= precision {
                        // High error term is identically zero.
                        precision = doubled;
                        continue;
                    }
                    let r_len = (ab_rows - precision).min(high_len);
                    let b_trunc = b_len.min(high_len);
                    let corr_rows = (b_trunc + r_len - 1).min(high_len);
                    product.resize_coefficients(corr_rows)?;
                    multiply_rows_into::<F>(
                        &mut product.coefficients[..corr_rows * F::BYTES],
                        &inverse.coefficients[..b_trunc * F::BYTES],
                        b_trunc,
                        &work[precision * F::BYTES..(precision + r_len) * F::BYTES],
                        r_len,
                        1,
                        high_len,
                        scratch,
                    )?;
                    product.coefficients.truncate(corr_rows * F::BYTES);
                    product.normalize();
                } else {
                    self.multiply_truncated_into(&inverse, doubled, &mut product)?;
                    if product.coefficient_count() <= precision {
                        precision = doubled;
                        continue;
                    }
                    correction.assign_packed(&product.coefficients[precision * F::BYTES..])?;
                    inverse.multiply_truncated_into(&correction, high_len, &mut product)?;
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
