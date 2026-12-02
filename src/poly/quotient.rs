//! Prepared arithmetic in polynomial quotient rings.

use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};

use crate::error::{
    AllocationError, ConstantModulusError, DivisionByZeroError, InverseError, ModulusError,
    NotInvertibleError, RemainderError,
};

use super::Polynomial;

/// A reusable plan for arithmetic modulo one positive-degree polynomial.
///
/// Construction normalizes the modulus to monic form. The plan is immutable;
/// mutable intermediate storage belongs to [`ModulusScratch`], so one plan can
/// be shared while each execution owns its workspace.
/// Construction allocates one copy of the normalized modulus and
/// precomputes nothing else; every operation reduces through ordinary
/// division by the stored modulus.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModulusPlan<F: FieldBuffer> {
    modulus: Polynomial<F>,
}

/// Reusable workspace for [`ModulusPlan`] operations.
///
/// Scratch carries no semantics between calls. Repeating an operation with
/// warmed buffers reuses their retained polynomial storage.
#[derive(Debug)]
pub struct ModulusScratch<F: FieldBuffer> {
    quotient: Polynomial<F>,
    product: Polynomial<F>,
    accumulator: Polynomial<F>,
    accumulator_next: Polynomial<F>,
    base: Polynomial<F>,
    base_next: Polynomial<F>,
    remainder: Polynomial<F>,
    r_old: Polynomial<F>,
    r: Polynomial<F>,
    s_old: Polynomial<F>,
    s: Polynomial<F>,
    cofactor_next: Polynomial<F>,
}

impl<F: FieldBuffer> ModulusPlan<F> {
    /// Prepare arithmetic modulo `modulus`.
    ///
    /// Multiplying a modulus by a nonzero field element does not change its
    /// ideal, so the stored modulus is monic.
    ///
    /// # Errors
    ///
    /// Returns [`ModulusError::ZeroModulus`] for the zero polynomial and
    /// [`ModulusError::ConstantModulus`] for a nonzero constant.
    pub fn new(modulus: &Polynomial<F>) -> Result<Self, ModulusError> {
        match modulus.degree() {
            None => Err(ModulusError::ZeroModulus(DivisionByZeroError)),
            Some(0) => Err(ModulusError::ConstantModulus(ConstantModulusError)),
            Some(_) => Ok(Self {
                modulus: modulus.monic(),
            }),
        }
    }

    /// The monic modulus defining the quotient ring.
    #[must_use]
    pub fn modulus(&self) -> &Polynomial<F> {
        &self.modulus
    }

    /// Construct empty reusable execution workspace.
    #[must_use]
    pub const fn scratch(&self) -> ModulusScratch<F> {
        ModulusScratch::new()
    }

    /// Return the canonical remainder of `value`.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when division or output growth fails.
    pub fn reduce(&self, value: &Polynomial<F>) -> Result<Polynomial<F>, AllocationError> {
        let mut scratch = self.scratch();
        let mut output = Polynomial::zero();
        self.reduce_into(value, &mut scratch, &mut output)?;
        Ok(output)
    }

    /// Overwrite `output` with the canonical remainder of `value`.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when division or output growth fails.
    pub fn reduce_into(
        &self,
        value: &Polynomial<F>,
        scratch: &mut ModulusScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        value
            .div_rem_into(&self.modulus, &mut scratch.quotient, output)
            .map_err(RemainderError::into_allocation)
    }

    /// Return `left * right` in the quotient ring.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when multiplication, reduction, or output
    /// growth fails.
    pub fn multiply(
        &self,
        left: &Polynomial<F>,
        right: &Polynomial<F>,
    ) -> Result<Polynomial<F>, AllocationError> {
        let mut scratch = self.scratch();
        let mut output = Polynomial::zero();
        self.multiply_into(left, right, &mut scratch, &mut output)?;
        Ok(output)
    }

    /// Overwrite `output` with `left * right` in the quotient ring.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when multiplication, reduction, or output
    /// growth fails.
    pub fn multiply_into(
        &self,
        left: &Polynomial<F>,
        right: &Polynomial<F>,
        scratch: &mut ModulusScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        multiply_reduce(
            &self.modulus,
            output,
            left,
            right,
            &mut scratch.product,
            &mut scratch.quotient,
        )
    }

    /// Return `value^2` in the quotient ring.
    ///
    /// # Errors
    ///
    /// As [`Self::multiply`].
    pub fn square(&self, value: &Polynomial<F>) -> Result<Polynomial<F>, AllocationError> {
        self.multiply(value, value)
    }

    /// Overwrite `output` with `value^2` in the quotient ring.
    ///
    /// # Errors
    ///
    /// As [`Self::multiply_into`].
    pub fn square_into(
        &self,
        value: &Polynomial<F>,
        scratch: &mut ModulusScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        self.multiply_into(value, value, scratch, output)
    }

    /// Return `value^exponent` in the quotient ring.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when multiplication, reduction, or output
    /// growth fails.
    pub fn pow(
        &self,
        value: &Polynomial<F>,
        exponent: u128,
    ) -> Result<Polynomial<F>, AllocationError> {
        let mut scratch = self.scratch();
        let mut output = Polynomial::zero();
        self.pow_into(value, exponent, &mut scratch, &mut output)?;
        Ok(output)
    }

    /// Overwrite `output` with `value^exponent` in the quotient ring.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when multiplication, reduction, or output
    /// growth fails.
    pub fn pow_into(
        &self,
        value: &Polynomial<F>,
        mut exponent: u128,
        scratch: &mut ModulusScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        scratch.accumulator.assign_coefficients(&[Elem::<F>::ONE])?;
        value
            .div_rem_into(&self.modulus, &mut scratch.quotient, &mut scratch.base)
            .map_err(RemainderError::into_allocation)?;
        while exponent != 0 {
            if exponent & 1 != 0 {
                multiply_reduce(
                    &self.modulus,
                    &mut scratch.accumulator_next,
                    &scratch.accumulator,
                    &scratch.base,
                    &mut scratch.product,
                    &mut scratch.quotient,
                )?;
                core::mem::swap(&mut scratch.accumulator, &mut scratch.accumulator_next);
            }
            exponent >>= 1;
            if exponent != 0 {
                multiply_reduce(
                    &self.modulus,
                    &mut scratch.base_next,
                    &scratch.base,
                    &scratch.base,
                    &mut scratch.product,
                    &mut scratch.quotient,
                )?;
                core::mem::swap(&mut scratch.base, &mut scratch.base_next);
            }
        }
        output.assign_from(&scratch.accumulator);
        Ok(())
    }

    /// Return the multiplicative inverse of `value` in the quotient ring.
    ///
    /// # Errors
    ///
    /// Returns [`InverseError::NotInvertible`] when `value` and the modulus
    /// are not coprime, or [`InverseError::Allocation`] on a storage failure.
    pub fn inverse(&self, value: &Polynomial<F>) -> Result<Polynomial<F>, InverseError> {
        let mut scratch = self.scratch();
        let mut output = Polynomial::zero();
        self.inverse_into(value, &mut scratch, &mut output)?;
        Ok(output)
    }

    /// Overwrite `output` with the multiplicative inverse of `value`.
    ///
    /// # Errors
    ///
    /// Returns [`InverseError::NotInvertible`] when `value` and the modulus
    /// are not coprime, or [`InverseError::Allocation`] on a storage failure.
    pub fn inverse_into(
        &self,
        value: &Polynomial<F>,
        scratch: &mut ModulusScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), InverseError> {
        scratch.r_old.assign_from(&self.modulus);
        value
            .div_rem_into(&self.modulus, &mut scratch.quotient, &mut scratch.r)
            .map_err(RemainderError::into_allocation)?;
        scratch.s_old.set_zero();
        scratch.s.assign_coefficients(&[Elem::<F>::ONE])?;

        while !scratch.r.is_zero() {
            scratch
                .r_old
                .div_rem_into(&scratch.r, &mut scratch.quotient, &mut scratch.remainder)
                .map_err(RemainderError::into_allocation)?;
            scratch
                .quotient
                .multiply_into(&scratch.s, &mut scratch.product)?;
            scratch.cofactor_next.assign_from(&scratch.s_old);
            scratch.cofactor_next.sub_assign(&scratch.product)?;
            core::mem::swap(&mut scratch.r_old, &mut scratch.r);
            core::mem::swap(&mut scratch.r, &mut scratch.remainder);
            core::mem::swap(&mut scratch.s_old, &mut scratch.s);
            core::mem::swap(&mut scratch.s, &mut scratch.cofactor_next);
        }

        if scratch.r_old.degree() != Some(0) {
            return Err(InverseError::NotInvertible(NotInvertibleError));
        }
        let unit = scratch.r_old.coefficient(0);
        scratch.s_old.scale_assign(unit.inv());
        scratch
            .s_old
            .div_rem_into(&self.modulus, &mut scratch.quotient, output)
            .map_err(RemainderError::into_allocation)?;
        Ok(())
    }

    /// Return `outer(inner)` in the quotient ring.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when multiplication, reduction, or output
    /// growth fails.
    pub fn compose(
        &self,
        outer: &Polynomial<F>,
        inner: &Polynomial<F>,
    ) -> Result<Polynomial<F>, AllocationError> {
        let mut scratch = self.scratch();
        let mut output = Polynomial::zero();
        self.compose_into(outer, inner, &mut scratch, &mut output)?;
        Ok(output)
    }

    /// Overwrite `output` with `outer(inner)` in the quotient ring.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when multiplication, reduction, or output
    /// growth fails.
    pub fn compose_into(
        &self,
        outer: &Polynomial<F>,
        inner: &Polynomial<F>,
        scratch: &mut ModulusScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        inner
            .div_rem_into(&self.modulus, &mut scratch.quotient, &mut scratch.base)
            .map_err(RemainderError::into_allocation)?;
        scratch.accumulator.set_zero();
        for coefficient in outer.coefficients().rev() {
            multiply_reduce(
                &self.modulus,
                &mut scratch.accumulator_next,
                &scratch.accumulator,
                &scratch.base,
                &mut scratch.product,
                &mut scratch.quotient,
            )?;
            if !coefficient.is_zero() {
                let constant = scratch.accumulator_next.coefficient(0).add(coefficient);
                scratch.accumulator_next.set_coefficient(0, constant)?;
            }
            core::mem::swap(&mut scratch.accumulator, &mut scratch.accumulator_next);
        }
        output.assign_from(&scratch.accumulator);
        Ok(())
    }
}

impl<F: FieldBuffer> ModulusScratch<F> {
    /// Construct empty reusable quotient-ring workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            quotient: Polynomial::zero(),
            product: Polynomial::zero(),
            accumulator: Polynomial::zero(),
            accumulator_next: Polynomial::zero(),
            base: Polynomial::zero(),
            base_next: Polynomial::zero(),
            remainder: Polynomial::zero(),
            r_old: Polynomial::zero(),
            r: Polynomial::zero(),
            s_old: Polynomial::zero(),
            s: Polynomial::zero(),
            cofactor_next: Polynomial::zero(),
        }
    }
}

impl<F: FieldBuffer> Default for ModulusScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

fn multiply_reduce<F: FieldBuffer>(
    modulus: &Polynomial<F>,
    output: &mut Polynomial<F>,
    left: &Polynomial<F>,
    right: &Polynomial<F>,
    product: &mut Polynomial<F>,
    quotient: &mut Polynomial<F>,
) -> Result<(), AllocationError> {
    left.multiply_into(right, product)?;
    product
        .div_rem_into(modulus, quotient, output)
        .map_err(RemainderError::into_allocation)
}
