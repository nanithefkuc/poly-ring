//! Euclidean division, exact division, and modular reduction.

use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};

use crate::error::{
    AllocationError, DivisionByZeroError, DivisionError, NonExactDivisionError, RemainderError,
    XPowerDivisionError,
};
use crate::fields::characteristic;

use super::dense::Polynomial;

impl<F: FieldBuffer> Polynomial<F> {
    /// Divide by `divisor`, returning quotient and remainder.
    ///
    /// # Errors
    ///
    /// Returns [`RemainderError`] for a zero divisor or a failed
    /// reservation.
    ///
    /// # Panics
    ///
    /// The internal leading-coefficient expectations hold for every nonzero
    /// divisor; the zero divisor is rejected with an error first.
    pub fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), RemainderError> {
        let mut quotient = Self::zero();
        let mut remainder = Self::zero();
        self.div_rem_into(divisor, &mut quotient, &mut remainder)?;
        Ok((quotient, remainder))
    }

    /// Divide exactly, returning an error when the remainder is nonzero.
    ///
    /// # Errors
    ///
    /// Returns [`DivisionError`] for a zero divisor, a nonzero remainder, or
    /// a failed reservation.
    pub fn divide_exact(&self, divisor: &Self) -> Result<Self, DivisionError> {
        let mut quotient = Self::zero();
        let mut remainder = Self::zero();
        self.divide_exact_into(divisor, &mut quotient, &mut remainder)?;
        Ok(quotient)
    }

    /// Divide exactly into caller-owned `quotient` and `remainder` buffers,
    /// returning an error when the remainder is nonzero.
    ///
    /// Reuses existing buffer capacities in `quotient` and `remainder` so
    /// repeated calls perform no steady-state heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`DivisionError`] for a zero divisor, a nonzero remainder, or
    /// a failed reservation.
    pub fn divide_exact_into(
        &self,
        divisor: &Self,
        quotient: &mut Self,
        remainder: &mut Self,
    ) -> Result<(), DivisionError> {
        self.div_rem_into(divisor, quotient, remainder)?;
        if remainder.is_zero() {
            Ok(())
        } else {
            Err(DivisionError::NonExactDivision(NonExactDivisionError))
        }
    }

    /// Return a monic copy, leaving zero unchanged.
    #[must_use]
    pub fn monic(&self) -> Self {
        let Some(leading) = self.leading_coefficient() else {
            return Self::zero();
        };
        self.scaled(leading.inv())
    }

    /// Return `self mod modulus`.
    ///
    /// # Errors
    ///
    /// Returns [`RemainderError`] for a zero modulus or a failed reservation.
    pub fn remainder(&self, modulus: &Self) -> Result<Self, RemainderError> {
        let mut remainder = Self::zero();
        self.remainder_into(modulus, &mut remainder)?;
        Ok(remainder)
    }

    /// Multiply and reduce modulo `modulus`.
    ///
    /// # Errors
    ///
    /// Returns [`RemainderError`] for a zero modulus or a failed reservation.
    pub fn multiply_mod(&self, other: &Self, modulus: &Self) -> Result<Self, RemainderError> {
        self.multiply(other)?.remainder(modulus)
    }

    /// Square and reduce modulo `modulus`.
    ///
    /// # Errors
    ///
    /// Returns [`RemainderError`] for a zero modulus or a failed reservation.
    pub fn square_mod(&self, modulus: &Self) -> Result<Self, RemainderError> {
        if characteristic::<F>() == 2 {
            self.square()?.remainder(modulus)
        } else {
            self.multiply_mod(self, modulus)
        }
    }

    /// Raise to `exponent` modulo `modulus` by square-and-multiply.
    ///
    /// # Errors
    ///
    /// Returns [`RemainderError`] for a zero modulus or a failed reservation.
    pub fn pow_mod(&self, mut exponent: u128, modulus: &Self) -> Result<Self, RemainderError> {
        if modulus.is_zero() {
            return Err(RemainderError::DivisionByZero(DivisionByZeroError));
        }
        let mut result = Self::one()?.remainder(modulus)?;
        let mut base = self.remainder(modulus)?;
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = result.multiply_mod(&base, modulus)?;
            }
            exponent >>= 1;
            if exponent != 0 {
                base = base.square_mod(modulus)?;
            }
        }
        Ok(result)
    }

    /// Smallest exponent with a nonzero coefficient.
    #[must_use]
    pub fn x_valuation(&self) -> Option<usize> {
        self.coefficients()
            .position(|coefficient| !coefficient.is_zero())
    }

    /// Divide exactly by `X^power`.
    ///
    /// # Errors
    ///
    /// Returns [`XPowerDivisionError`] when the valuation is below `power`
    /// or the quotient buffer cannot be reserved.
    pub fn divide_by_x_power(&self, power: usize) -> Result<Self, XPowerDivisionError> {
        let mut quotient = Self::zero();
        self.divide_by_x_power_into(power, &mut quotient)?;
        Ok(quotient)
    }

    /// Return `scale * X^shift * self`.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the shifted buffer cannot be
    /// reserved.
    ///
    /// # Panics
    ///
    /// Panics when the shifted coefficient count or byte offset is not
    /// representable.
    pub fn scaled_shifted(&self, scale: Elem<F>, shift: usize) -> Result<Self, AllocationError> {
        let mut result = Self::zero();
        result.add_scaled_packed_at(
            "Polynomial::scaled_shifted",
            scale,
            self.as_packed(),
            shift,
        )?;
        Ok(result)
    }

    /// Write quotient and remainder into reusable output storage.
    ///
    /// # Errors
    ///
    /// Returns [`RemainderError`] for a zero divisor or a failed
    /// reservation.
    ///
    /// # Panics
    ///
    /// The internal leading-coefficient expectations hold for every nonzero
    /// divisor; the zero divisor is rejected with an error first.
    pub fn div_rem_into(
        &self,
        divisor: &Self,
        quotient: &mut Self,
        remainder: &mut Self,
    ) -> Result<(), RemainderError> {
        let Some(divisor_degree) = divisor.degree() else {
            return Err(RemainderError::DivisionByZero(DivisionByZeroError));
        };
        quotient.set_zero();
        let Some(dividend_degree) = self.degree() else {
            remainder.set_zero();
            return Ok(());
        };
        remainder.try_assign_from(self)?;
        if dividend_degree < divisor_degree {
            return Ok(());
        }
        quotient.resize_coefficients(dividend_degree - divisor_degree + 1)?;
        let divisor_leading = divisor
            .leading_coefficient()
            .expect("nonzero divisor has a leading coefficient");
        let divisor_leading_inverse = if divisor_leading.is_one() {
            Elem::<F>::ONE
        } else {
            divisor_leading.inv()
        };
        while let Some(remainder_degree) = remainder.degree() {
            if remainder_degree < divisor_degree {
                break;
            }
            let shift = remainder_degree - divisor_degree;
            let scale = remainder
                .leading_coefficient()
                .expect("nonzero remainder has a leading coefficient")
                .mul(divisor_leading_inverse);
            let start = shift * F::BYTES;
            F::encode(&mut quotient.coefficients[start..start + F::BYTES], scale);
            remainder.add_scaled_shifted_assign(scale.neg(), divisor, shift)?;
        }
        quotient.normalize();
        Ok(())
    }

    /// Write the remainder `self mod divisor` into reusable output storage
    /// without computing or storing the quotient.
    ///
    /// # Errors
    ///
    /// Returns [`RemainderError`] for a zero divisor or a failed
    /// reservation.
    ///
    /// # Panics
    ///
    /// The internal leading-coefficient expectations hold for every nonzero
    /// divisor; the zero divisor is rejected with an error first.
    pub(crate) fn remainder_into(
        &self,
        divisor: &Self,
        remainder: &mut Self,
    ) -> Result<(), RemainderError> {
        let Some(divisor_degree) = divisor.degree() else {
            return Err(RemainderError::DivisionByZero(DivisionByZeroError));
        };
        let Some(dividend_degree) = self.degree() else {
            remainder.set_zero();
            return Ok(());
        };
        remainder.try_assign_from(self)?;
        if dividend_degree < divisor_degree {
            return Ok(());
        }
        let divisor_leading = divisor
            .leading_coefficient()
            .expect("nonzero divisor has a leading coefficient");
        let divisor_leading_inverse = if divisor_leading.is_one() {
            Elem::<F>::ONE
        } else {
            divisor_leading.inv()
        };
        while let Some(remainder_degree) = remainder.degree() {
            if remainder_degree < divisor_degree {
                break;
            }
            let shift = remainder_degree - divisor_degree;
            let scale = remainder
                .leading_coefficient()
                .expect("nonzero remainder has a leading coefficient")
                .mul(divisor_leading_inverse);
            remainder.add_scaled_shifted_assign(scale.neg(), divisor, shift)?;
        }
        Ok(())
    }

    /// Divide exactly by `X^power` into reusable output storage.
    ///
    /// # Errors
    ///
    /// Returns [`XPowerDivisionError`] when the valuation is below `power`
    /// or the quotient buffer cannot be reserved.
    pub fn divide_by_x_power_into(
        &self,
        power: usize,
        out: &mut Self,
    ) -> Result<(), XPowerDivisionError> {
        if self.is_zero() || power == 0 {
            out.try_assign_from(self)?;
            return Ok(());
        }
        if self.x_valuation().is_none_or(|valuation| valuation < power) {
            return Err(XPowerDivisionError::NonExactDivision(NonExactDivisionError));
        }
        // `power <= valuation < coefficient_count`, so the offset fits.
        let byte_offset = power * F::BYTES;
        out.assign_packed(&self.coefficients[byte_offset..])?;
        Ok(())
    }
}
