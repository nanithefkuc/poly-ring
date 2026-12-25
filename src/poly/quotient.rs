//! Prepared arithmetic in polynomial quotient rings.

use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};

use crate::error::{
    AllocationError, ConstantModulusError, DivisionByZeroError, InverseError, ModulusError,
    NotInvertibleError, RemainderError,
};
use crate::fields::characteristic;

use super::Polynomial;
use super::convolution::{
    ConvolutionScratch, auto_min_transform_full_size, multiply_rows_into,
    try_cyclic_ntt_remainder_into,
};
use super::karatsuba::karatsuba_crossover;

/// Smallest modulus degree at which [`ModulusPlan`] precomputes a Barrett
/// reciprocal for fast modular reduction of operands below `2 * deg(m)`.
/// Tunable via native paired sweeps.
const BARRETT_MIN_DEGREE: usize = 32;

/// A reusable plan for arithmetic modulo one positive-degree polynomial.
///
/// Construction normalizes the modulus to monic form and, above the Barrett
/// degree threshold, precomputes the reversed-modulus power-series inverse so
/// repeated reductions of polynomials below degree `2 * deg(m)` replace long
/// division with two truncated products. The plan is immutable; mutable
/// intermediate storage belongs to [`ModulusScratch`], so one plan can be
/// shared while each execution owns its workspace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModulusPlan<F: FieldBuffer> {
    modulus: Polynomial<F>,
    /// `rev(modulus)^{-1} mod X^{deg(modulus)}` when `deg(modulus)` reaches
    /// [`BARRETT_MIN_DEGREE`] and reservation succeeds.
    barrett_reciprocal: Option<Polynomial<F>>,
}

/// Reusable workspace for [`ModulusPlan`] operations.
///
/// Scratch carries no semantics between calls. Repeating an operation with
/// warmed buffers reuses their retained polynomial storage.
#[derive(Debug)]
pub struct ModulusScratch<F: FieldBuffer> {
    quotient: Polynomial<F>,
    product: Polynomial<F>,
    barrett_product: Polynomial<F>,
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
    reversed: Polynomial<F>,
    rev_quotient: Polynomial<F>,
    convolution: Option<ConvolutionScratch<F>>,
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
            Some(degree) => {
                let monic = modulus.monic();
                let barrett_reciprocal = if degree >= BARRETT_MIN_DEGREE {
                    monic.reverse().inverse_mod_x_power(degree).ok()
                } else {
                    None
                };
                Ok(Self {
                    modulus: monic,
                    barrett_reciprocal,
                })
            }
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
        reduce_with_barrett(self, value, scratch, output)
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
        multiply_reduce(self, output, left, right, scratch)
    }

    /// Return `value^2` in the quotient ring.
    ///
    /// # Errors
    ///
    /// As [`Self::multiply`].
    pub fn square(&self, value: &Polynomial<F>) -> Result<Polynomial<F>, AllocationError> {
        let mut scratch = self.scratch();
        let mut output = Polynomial::zero();
        self.square_into(value, &mut scratch, &mut output)?;
        Ok(output)
    }

    /// Overwrite `output` with `value^2` in the quotient ring.
    ///
    /// In characteristic two this uses Frobenius linearity via
    /// [`Polynomial::square_into`].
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
        square_reduce(self, output, value, scratch)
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
        let mut base = core::mem::take(&mut scratch.base);
        let init = reduce_with_barrett(self, value, scratch, &mut base);
        scratch.base = base;
        init?;
        while exponent != 0 {
            if exponent & 1 != 0 {
                let accumulator = core::mem::take(&mut scratch.accumulator);
                let base = core::mem::take(&mut scratch.base);
                let mut next = core::mem::take(&mut scratch.accumulator_next);
                let result = multiply_reduce(self, &mut next, &accumulator, &base, scratch);
                scratch.accumulator = next;
                scratch.accumulator_next = accumulator;
                scratch.base = base;
                result?;
            }
            exponent >>= 1;
            if exponent != 0 {
                let base = core::mem::take(&mut scratch.base);
                let mut next = core::mem::take(&mut scratch.base_next);
                let result = square_reduce(self, &mut next, &base, scratch);
                scratch.base = next;
                scratch.base_next = base;
                result?;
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
        let mut r = core::mem::take(&mut scratch.r);
        let init = reduce_with_barrett(self, value, scratch, &mut r);
        scratch.r = r;
        init?;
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
        let s_old = core::mem::take(&mut scratch.s_old);
        let result = reduce_with_barrett(self, &s_old, scratch, output);
        scratch.s_old = s_old;
        result?;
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
        let mut base = core::mem::take(&mut scratch.base);
        let init = reduce_with_barrett(self, inner, scratch, &mut base);
        scratch.base = base;
        init?;
        scratch.accumulator.set_zero();
        for coefficient in outer.coefficients().rev() {
            let accumulator = core::mem::take(&mut scratch.accumulator);
            let base = core::mem::take(&mut scratch.base);
            let mut next = core::mem::take(&mut scratch.accumulator_next);
            let result = multiply_reduce(self, &mut next, &accumulator, &base, scratch);
            scratch.base = base;
            if let Err(err) = result {
                scratch.accumulator = accumulator;
                scratch.accumulator_next = next;
                return Err(err);
            }
            if !coefficient.is_zero() {
                let constant = next.coefficient(0).add(coefficient);
                if let Err(err) = next.set_coefficient(0, constant) {
                    scratch.accumulator = accumulator;
                    scratch.accumulator_next = next;
                    return Err(err);
                }
            }
            scratch.accumulator_next = accumulator;
            scratch.accumulator = next;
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
            barrett_product: Polynomial::zero(),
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
            reversed: Polynomial::zero(),
            rev_quotient: Polynomial::zero(),
            convolution: None,
        }
    }
}

impl<F: FieldBuffer> Default for ModulusScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Reduce `value` modulo `plan.modulus` using the precomputed Barrett
/// reciprocal when `deg(m) <= deg(value) < 2 * deg(m)`, and `div_rem_into`
/// otherwise.
fn reduce_with_barrett<F: FieldBuffer>(
    plan: &ModulusPlan<F>,
    value: &Polynomial<F>,
    scratch: &mut ModulusScratch<F>,
    output: &mut Polynomial<F>,
) -> Result<(), AllocationError> {
    let modulus_degree = plan
        .modulus
        .degree()
        .expect("ModulusPlan modulus has positive degree");
    let Some(value_degree) = value.degree() else {
        output.set_zero();
        return Ok(());
    };
    if value_degree < modulus_degree {
        output.try_assign_from(value)?;
        return Ok(());
    }
    let Some(ref reciprocal) = plan.barrett_reciprocal else {
        return value
            .div_rem_into(&plan.modulus, &mut scratch.quotient, output)
            .map_err(RemainderError::into_allocation);
    };
    if value_degree >= 2 * modulus_degree {
        return value
            .div_rem_into(&plan.modulus, &mut scratch.quotient, output)
            .map_err(RemainderError::into_allocation);
    }

    let value_len = value_degree + 1;
    let q_len = value_len - modulus_degree;
    // Reverse only the top `q_len` coefficients of `value`.
    reverse_top_into(value, value_len, q_len, &mut scratch.reversed)?;
    // rev_q = rev_top(value) * inv_rev(m) mod X^{q_len}.
    multiply_truncated_fast(
        &scratch.reversed,
        reciprocal,
        q_len,
        &mut scratch.rev_quotient,
        &mut scratch.convolution,
    )?;
    // Reverse `rev_q` with explicit length `q_len` to recover `q`.
    reverse_into(&scratch.rev_quotient, q_len, &mut scratch.quotient)?;
    // Step 2: prefer cyclic NTT wrap-around when NTT/Embedded applies; fall
    // back to truncated `q * m mod X^{modulus_degree}` subtraction.
    let q_count = scratch.quotient.coefficient_count();
    let keep = modulus_degree * F::BYTES;
    output.set_zero();
    output.resize_coefficients(modulus_degree)?;
    let used_cyclic = q_count > 0
        && scratch.convolution.as_mut().is_some_and(|conv| {
            try_cyclic_ntt_remainder_into::<F>(
                &mut output.coefficients[..keep],
                value.as_packed(),
                value_len,
                scratch.quotient.as_packed(),
                q_count,
                plan.modulus.as_packed(),
                modulus_degree,
                1,
                conv,
            )
        });
    if used_cyclic {
        output.normalize();
        return Ok(());
    }
    multiply_truncated_fast(
        &scratch.quotient,
        &plan.modulus,
        modulus_degree,
        &mut scratch.barrett_product,
        &mut scratch.convolution,
    )?;
    // output = (value - q * m) mod X^{modulus_degree}.
    output.coefficients[..keep].copy_from_slice(&value.coefficients[..keep]);
    output.normalize();
    output.sub_assign(&scratch.barrett_product)?;
    Ok(())
}

fn reverse_top_into<F: FieldBuffer>(
    source: &Polynomial<F>,
    value_len: usize,
    top_len: usize,
    destination: &mut Polynomial<F>,
) -> Result<(), AllocationError> {
    destination.set_zero();
    if top_len == 0 {
        return Ok(());
    }
    destination.resize_coefficients(top_len)?;
    let src_count = source.coefficient_count();
    for degree in 0..top_len {
        let src_degree = value_len - 1 - degree;
        if src_degree < src_count {
            let src_start = src_degree * F::BYTES;
            let dst_start = degree * F::BYTES;
            destination.coefficients[dst_start..dst_start + F::BYTES]
                .copy_from_slice(&source.coefficients[src_start..src_start + F::BYTES]);
        }
    }
    destination.normalize();
    Ok(())
}

fn reverse_into<F: FieldBuffer>(
    source: &Polynomial<F>,
    length: usize,
    destination: &mut Polynomial<F>,
) -> Result<(), AllocationError> {
    destination.set_zero();
    if length == 0 {
        return Ok(());
    }
    destination.resize_coefficients(length)?;
    let src_count = source.coefficient_count().min(length);
    for degree in 0..src_count {
        let src_start = degree * F::BYTES;
        let dst_start = (length - 1 - degree) * F::BYTES;
        destination.coefficients[dst_start..dst_start + F::BYTES]
            .copy_from_slice(&source.coefficients[src_start..src_start + F::BYTES]);
    }
    destination.normalize();
    Ok(())
}

fn multiply_truncated_fast<F: FieldBuffer>(
    left: &Polynomial<F>,
    right: &Polynomial<F>,
    precision: usize,
    out: &mut Polynomial<F>,
    convolution: &mut Option<ConvolutionScratch<F>>,
) -> Result<(), AllocationError> {
    let left_count = left.coefficient_count().min(precision);
    let right_count = right.coefficient_count().min(precision);
    if left_count == 0 || right_count == 0 || precision == 0 {
        out.set_zero();
        return Ok(());
    }
    let min_full = auto_min_transform_full_size::<F>(1);
    let threshold = karatsuba_crossover::<F>().min(min_full.div_ceil(2));
    if left_count.min(right_count) >= threshold {
        let max_side = left_count.max(right_count);
        let needs_new = match convolution {
            Some(scratch) => {
                scratch.max_left() < max_side
                    || scratch.max_right() < max_side
                    || scratch.max_batch() < 1
            }
            None => true,
        };
        if needs_new {
            *convolution = Some(ConvolutionScratch::<F>::new_for_auto(
                max_side, max_side, 1,
            )?);
        }
        let scratch = convolution.as_mut().expect("convolution scratch ready");
        let out_rows = (left_count + right_count - 1).min(precision);
        out.set_zero();
        out.resize_coefficients(out_rows)?;
        multiply_rows_into::<F>(
            &mut out.coefficients[..out_rows * F::BYTES],
            &left.coefficients[..left_count * F::BYTES],
            left_count,
            &right.coefficients[..right_count * F::BYTES],
            right_count,
            1,
            precision,
            scratch,
        )?;
        out.normalize();
        return Ok(());
    }
    left.multiply_truncated_into(right, precision, out)
}

fn multiply_reduce<F: FieldBuffer>(
    plan: &ModulusPlan<F>,
    output: &mut Polynomial<F>,
    left: &Polynomial<F>,
    right: &Polynomial<F>,
    scratch: &mut ModulusScratch<F>,
) -> Result<(), AllocationError> {
    let mut product = core::mem::take(&mut scratch.product);
    let result = multiply_fast(left, right, &mut product, &mut scratch.convolution)
        .and_then(|()| reduce_with_barrett(plan, &product, scratch, output));
    scratch.product = product;
    result
}

fn square_reduce<F: FieldBuffer>(
    plan: &ModulusPlan<F>,
    output: &mut Polynomial<F>,
    value: &Polynomial<F>,
    scratch: &mut ModulusScratch<F>,
) -> Result<(), AllocationError> {
    let mut product = core::mem::take(&mut scratch.product);
    let result = if characteristic::<F>() == 2 {
        value.square_into(&mut product)
    } else {
        multiply_fast(value, value, &mut product, &mut scratch.convolution)
    }
    .and_then(|()| reduce_with_barrett(plan, &product, scratch, output));
    scratch.product = product;
    result
}

fn multiply_fast<F: FieldBuffer>(
    left: &Polynomial<F>,
    right: &Polynomial<F>,
    out: &mut Polynomial<F>,
    convolution: &mut Option<ConvolutionScratch<F>>,
) -> Result<(), AllocationError> {
    let left_count = left.coefficient_count();
    let right_count = right.coefficient_count();
    if left_count == 0 || right_count == 0 {
        out.set_zero();
        return Ok(());
    }
    let full = left_count
        .checked_add(right_count)
        .and_then(|sum| sum.checked_sub(1))
        .unwrap_or_else(|| {
            panic!("ModulusPlan: polynomial product coefficients exceed the address space")
        });
    multiply_truncated_fast(left, right, full, out, convolution)
}
