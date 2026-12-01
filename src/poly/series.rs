//! Truncated power-series arithmetic: Newton inversion and series division.

use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};

use crate::error::{SeriesError, ZeroConstantTermError};
use crate::fields::characteristic;

use super::dense::Polynomial;

impl<F: FieldBuffer> Polynomial<F> {
    /// Return `self^{-1} mod x^t` by Newton doubling.
    ///
    /// The Newton step is `b ← b·(2 − a·b) mod x^{2k}`: if `a·b ≡ 1 (mod
    /// x^k)` then the update is correct modulo `x^{2k}`, so each step doubles
    /// the correct prefix. Seeded from the inverse of the constant term, the
    /// inverse costs `O(M(t))` against the `O(t²)` of the linear
    /// coefficient-at-a-time solve.
    ///
    /// In characteristic two the step collapses to `b ← a·b²`, which is what
    /// this runs there: `2 = 0`, so `b·(2 − a·b) = b·a·b = a·b²`. The two
    /// forms agree, and the cheaper one keeps the binary cost unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::ZeroConstantTerm`] when the constant
    /// coefficient is zero (the series is not invertible modulo `x^t`) and
    /// [`SeriesError::Allocation`] when an intermediate buffer cannot be
    /// reserved.
    pub fn inverse_mod_x_power(&self, t: usize) -> Result<Self, SeriesError> {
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
        let mut inverse = Self::constant(constant.inv())?;
        let two = Self::constant(Elem::<F>::ONE.add(Elem::<F>::ONE))?;
        let mut precision = 1_usize;
        while precision < t {
            let doubled = precision.saturating_mul(2).min(t);
            if characteristic::<F>() == 2 {
                // b ← a·b², the characteristic-two collapse of the general
                // update.
                let squared = inverse.multiply_truncated(&inverse, doubled)?;
                inverse = self.multiply_truncated(&squared, doubled)?;
            } else {
                // b ← b·(2 − a·b), keeping coefficients below the doubled
                // precision throughout.
                let product = self.multiply_truncated(&inverse, doubled)?;
                let correction = two.add_scaled(Elem::<F>::ONE.neg(), &product)?;
                inverse = inverse.multiply_truncated(&correction, doubled)?;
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
        let mut reversed = self.clone();
        for degree in 0..count {
            let start = degree * F::BYTES;
            let end = start + F::BYTES;
            let destination = count - 1 - degree;
            let destination_start = destination * F::BYTES;
            let destination_end = destination_start + F::BYTES;
            let coefficient = self.coefficients[start..end].to_vec();
            reversed.coefficients[destination_start..destination_end].copy_from_slice(&coefficient);
        }
        reversed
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
