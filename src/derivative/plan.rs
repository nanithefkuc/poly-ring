//! Prepared Hasse derivatives of one fixed order.

use alloc::vec::Vec;

use fgf::ops::{self, Coeff};
use fgf::{Elem, FieldElem};

use crate::error::AllocationError;
use crate::fields::characteristic;
use crate::poly::monomial::embed_integer;
use crate::poly::{PolynomialField, binomial_odd};

/// Checked geometry shared by the module.
fn checked_len(context: &'static str, count: usize, unit: usize) -> usize {
    count
        .checked_mul(unit)
        .unwrap_or_else(|| panic!("{context} exceeds the address space"))
}

/// The `p`-adic valuation of `n` and its unit part, for `n > 0`.
fn split_prime_power(mut n: u64, prime: u64) -> (u64, u64) {
    let mut valuation = 0_u64;
    while n.is_multiple_of(prime) {
        n /= prime;
        valuation += 1;
    }
    (valuation, n)
}

/// A prepared fixed-order Hasse derivative over whole coefficient vectors.
///
/// The derivative of order `r` maps coefficient `d` of the input to
/// coefficient `d − r` of the output with the factor `C(d, r)` taken in the
/// field's characteristic. Construction precomputes that factor sequence
/// once — parity-tested masks in characteristic two, and an incremental
/// binomial recurrence with tracked `p`-valuation elsewhere — so applying
/// the plan is a single linear pass and a warmed run allocates nothing.
///
/// Output length is `input_coefficients.saturating_sub(order)`, the
/// *coefficient count* difference, not a normalized polynomial degree: every
/// mathematically absent coefficient is written explicitly.
pub struct DerivativePlan<F: PolynomialField> {
    order: usize,
    max_coefficients: usize,
    /// The binomial factors as backend-prepared coefficients, indexed by
    /// output position. Empty in characteristic two, where the parity mask
    /// is the cheaper representation.
    factors: Vec<Coeff<F>>,
}

impl<F: PolynomialField> DerivativePlan<F> {
    /// Prepare the order-`order` derivative for inputs of up to
    /// `max_coefficients` coefficients.
    ///
    /// An order at or above the capacity is legal: it yields a plan whose
    /// output is empty for every in-capacity input.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the factor table cannot be reserved.
    pub fn new(order: usize, max_coefficients: usize) -> Result<Self, AllocationError> {
        let factors = Self::compute_factors(order, max_coefficients)?;
        Ok(Self {
            order,
            max_coefficients,
            factors,
        })
    }

    /// The order this plan applies.
    #[must_use]
    pub fn order(&self) -> usize {
        self.order
    }

    /// The coefficient capacity this plan was built for.
    #[must_use]
    pub fn max_coefficients(&self) -> usize {
        self.max_coefficients
    }
    /// The output coefficient count for an input of `input_coefficients`
    /// coefficients.
    ///
    /// # Panics
    ///
    /// Panics when the input exceeds the prepared bound — the caller knows
    /// both the input length and the plan capacity.
    #[must_use]
    pub fn output_coefficients(&self, input_coefficients: usize) -> usize {
        assert!(
            input_coefficients <= self.max_coefficients,
            "DerivativePlan::output_coefficients: input coefficients need {input_coefficients}, the plan holds {}",
            self.max_coefficients
        );
        input_coefficients.saturating_sub(self.order)
    }

    /// Apply the derivative to scalar coefficients, low degree first.
    ///
    /// # Panics
    ///
    /// Panics when the input exceeds the prepared bound, or when `output`
    /// does not hold exactly
    /// [`Self::output_coefficients`](DerivativePlan::output_coefficients)
    /// elements; `output` is untouched.
    pub fn apply_into(&self, coefficients: &[Elem<F>], output: &mut [Elem<F>]) {
        let count = coefficients.len();
        let output_count = self.output_coefficients(count);
        crate::geometry::require_len(
            "DerivativePlan::apply_into: output",
            output_count,
            output.len(),
        );
        if characteristic::<F>() == 2 {
            for (output_degree, destination) in output.iter_mut().enumerate() {
                let source = output_degree + self.order;
                *destination = if binomial_odd(source, self.order) {
                    coefficients[source]
                } else {
                    Elem::<F>::ZERO
                };
            }
        } else {
            for (output_degree, factor) in self.factors.iter().enumerate().take(output_count) {
                output[output_degree] =
                    coefficients[output_degree + self.order].mul(factor.value());
            }
        }
    }

    /// Apply the derivative to coefficient-major batched lane rows.
    ///
    /// `coefficients` holds `coefficient_count` rows of `batch` lanes; the
    /// output receives `Self::output_coefficients` rows in the same layout.
    /// Batch zero with empty buffers is a valid empty geometry.
    ///
    /// # Panics
    ///
    /// Panics when the input exceeds the prepared bound, for a mis-sized
    /// input or output buffer, or for an unrepresentable byte length;
    /// nothing is mutated.
    pub fn apply_batch_into(
        &self,
        coefficients: &[u8],
        coefficient_count: usize,
        batch: usize,
        output: &mut [u8],
    ) {
        let input_bytes = checked_len(
            "DerivativePlan::apply_batch_into: input bytes",
            checked_len(
                "DerivativePlan::apply_batch_into: input bytes",
                coefficient_count,
                batch,
            ),
            F::BYTES,
        );
        crate::geometry::require_bytes(
            "DerivativePlan::apply_batch_into: coefficients",
            input_bytes,
            coefficients.len(),
        );
        let output_count = self.output_coefficients(coefficient_count);
        let output_bytes = checked_len(
            "DerivativePlan::apply_batch_into: output bytes",
            checked_len(
                "DerivativePlan::apply_batch_into: output bytes",
                output_count,
                batch,
            ),
            F::BYTES,
        );
        crate::geometry::require_bytes(
            "DerivativePlan::apply_batch_into: output",
            output_bytes,
            output.len(),
        );
        let row_bytes = batch * F::BYTES;
        for output_degree in 0..output_count {
            let source = (output_degree + self.order) * row_bytes;
            let destination = output_degree * row_bytes;
            let (source_row, output_row) = (
                &coefficients[source..source + row_bytes],
                &mut output[destination..destination + row_bytes],
            );
            if characteristic::<F>() == 2 {
                if binomial_odd(output_degree + self.order, self.order) {
                    ops::canonicalize_into::<F>(output_row, source_row);
                } else {
                    output_row.fill(0);
                }
            } else {
                let factor = &self.factors[output_degree];
                ops::canonicalize_into::<F>(output_row, source_row);
                ops::mul_assign_with::<F>(output_row, factor);
            }
        }
    }

    /// The factor `C(j + order, order)` for every output position `j`, as
    /// prepared coefficients.
    fn compute_factors(
        order: usize,
        max_coefficients: usize,
    ) -> Result<Vec<Coeff<F>>, AllocationError> {
        let count = max_coefficients.saturating_sub(order);
        crate::geometry::checked_capacity::<Coeff<F>>("derivative factor table", count);
        let mut factors = Vec::new();
        factors
            .try_reserve_exact(count)
            .map_err(|_| AllocationError {
                context: "derivative factor table",
                elements: count,
                element_size: core::mem::size_of::<Coeff<F>>(),
            })?;
        if characteristic::<F>() == 2 || count == 0 {
            // The parity mask carries no per-position factor in
            // characteristic two; nothing to prepare.
            return Ok(factors);
        }
        let prime = characteristic::<F>();
        // C(r, r) = 1; C(j + r, r) = C(j − 1 + r, r) · (j + r) / j, with the
        // prime powers stripped from the fraction and their valuation
        // tracked: a positive total valuation is a zero factor, a zero
        // valuation leaves the accumulated unit parts to invert in one batch.
        let reserve_elems = |context: &'static str| -> Result<Vec<Elem<F>>, AllocationError> {
            let mut buffer = Vec::new();
            buffer
                .try_reserve_exact(count)
                .map_err(|_| AllocationError {
                    context,
                    elements: count,
                    element_size: core::mem::size_of::<Elem<F>>(),
                })?;
            Ok(buffer)
        };
        let mut numerators = reserve_elems("derivative factor numerators")?;
        let mut denominators = reserve_elems("derivative factor denominators")?;
        let mut inv_scratch = reserve_elems("derivative factor batch inversion")?;
        let mut numerator_unit = Elem::<F>::ONE;
        let mut denominator_unit = Elem::<F>::ONE;
        let mut valuation: i64 = 0;
        numerators.push(Elem::<F>::ONE);
        denominators.push(Elem::<F>::ONE);
        for j in 1..count {
            let (num_val, num_unit) = split_prime_power((j + order) as u64, prime);
            let (den_val, den_unit) = split_prime_power(j as u64, prime);
            valuation += num_val.cast_signed() - den_val.cast_signed();
            numerator_unit = numerator_unit.mul(embed_integer::<F>(num_unit));
            denominator_unit = denominator_unit.mul(embed_integer::<F>(den_unit));
            if valuation > 0 {
                numerators.push(Elem::<F>::ZERO);
                denominators.push(Elem::<F>::ZERO);
            } else {
                numerators.push(numerator_unit);
                denominators.push(denominator_unit);
            }
        }
        inv_scratch.resize(count, Elem::<F>::ZERO);
        ops::batch_invert_assign_scratch::<F>(&mut denominators, &mut inv_scratch);
        for (&num, &den_inv) in numerators.iter().zip(&denominators) {
            factors.push(Coeff::<F>::new(num.mul(den_inv)));
        }
        Ok(factors)
    }
}

impl<F: PolynomialField> core::fmt::Debug for DerivativePlan<F> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("DerivativePlan")
            .field("order", &self.order)
            .field("max_coefficients", &self.max_coefficients)
            .field("prepared_factors", &self.factors.len())
            .finish_non_exhaustive()
    }
}
