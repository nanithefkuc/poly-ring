//! Subspace and coset evaluation/interpolation composing `butterfly-fft`.
//!
//! Fast multipoint evaluation over a size-`2^k` additive subspace *is* the
//! additive FFT, and the transform — its novel/Cantor bases, buffers, and
//! the only SIMD `unsafe` in the L1 tier — is `butterfly-fft`'s object
//! (U2). This module owns only the packing: monomial coefficients are
//! written into transform rows, converted monomial→novel, forwarded
//! (evaluation) or inverted and converted novel→monomial (interpolation).
//! The arbitrary-point paths live in [`super::multipoint`].

use alloc::vec::Vec;

use butterfly_fft::basis::{
    conversion_scratch_elements, interpolate_bytes_scratch, monomial_to_novel_bytes_scratch,
};
use butterfly_fft::transform::TransformPlan;
use fgf::{Elem, FieldBuffer, binary::BinaryField};

use crate::error::{AllocationError, RemainderError};
use crate::poly::Polynomial;

/// Caller-owned reusable byte-row storage for transform composition.
#[derive(Debug)]
pub struct TransformScratch {
    rows: Vec<u8>,
    conversion: Vec<u8>,
}

impl TransformScratch {
    /// Construct empty reusable transform scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rows: Vec::new(),
            conversion: Vec::new(),
        }
    }
}

impl Default for TransformScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Evaluate `polynomial` at every point of the plan's subspace.
///
/// # Errors
///
/// Returns [`AllocationError`] when a row buffer cannot be reserved.
pub fn evaluate_subspace<F: BinaryField + FieldBuffer>(
    polynomial: &Polynomial<F>,
    plan: &TransformPlan<F>,
    scratch: &mut TransformScratch,
) -> Result<Vec<Elem<F>>, AllocationError> {
    let mut values = Vec::new();
    evaluate_subspace_into(&mut values, polynomial, plan, scratch)?;
    Ok(values)
}

/// Write the evaluations at every subspace point into `values`.
///
/// # Errors
///
/// Returns [`AllocationError`] when a row buffer cannot be reserved.
pub fn evaluate_subspace_into<F: BinaryField + FieldBuffer>(
    values: &mut Vec<Elem<F>>,
    polynomial: &Polynomial<F>,
    plan: &TransformPlan<F>,
    scratch: &mut TransformScratch,
) -> Result<(), AllocationError> {
    let size = plan.size();
    values.clear();
    values
        .try_reserve_exact(size)
        .map_err(|_| AllocationError {
            context: "subspace evaluations",
            elements: size,
            element_size: core::mem::size_of::<Elem<F>>(),
        })?;

    let mut reduced;
    let coefficients = if polynomial.coefficient_count() > size {
        // The vanishing polynomial is zero on the whole subspace, so
        // reducing first leaves every evaluation unchanged.
        let vanishing = Polynomial::<F>::from_coefficients(&plan.vanishing_polynomial())?;
        reduced = polynomial
            .remainder(&vanishing)
            .map_err(RemainderError::into_allocation)?;
        reduced.truncate(size);
        reduced.as_packed()
    } else {
        polynomial.as_packed()
    };

    let row_bytes = size * F::BYTES;
    ensure_len(&mut scratch.rows, row_bytes, "subspace evaluation rows")?;
    ensure_len(
        &mut scratch.conversion,
        conversion_scratch_elements(size) * F::BYTES,
        "subspace evaluation conversion",
    )?;
    scratch.rows[..row_bytes].fill(0);
    scratch.rows[..coefficients.len()].copy_from_slice(coefficients);
    monomial_to_novel_bytes_scratch::<F>(
        &mut scratch.rows[..row_bytes],
        F::BYTES,
        plan,
        &mut scratch.conversion,
    );
    plan.forward_bytes(&mut scratch.rows[..row_bytes], F::BYTES);
    values.extend(
        (0..row_bytes)
            .step_by(F::BYTES)
            .map(|start| F::decode(&scratch.rows[start..start + F::BYTES])),
    );
    Ok(())
}

/// Write the evaluations at every point of the shifted plan's coset into
/// `values`.
///
/// # Errors
///
/// Returns [`AllocationError`] when a row buffer cannot be reserved.
pub fn evaluate_coset_into<F: BinaryField + FieldBuffer>(
    values: &mut Vec<Elem<F>>,
    polynomial: &Polynomial<F>,
    plan: &TransformPlan<F>,
    scratch: &mut TransformScratch,
) -> Result<(), AllocationError> {
    let size = plan.size();
    values.clear();
    values
        .try_reserve_exact(size)
        .map_err(|_| AllocationError {
            context: "coset evaluations",
            elements: size,
            element_size: core::mem::size_of::<Elem<F>>(),
        })?;

    let mut reduced;
    let coefficients = if polynomial.coefficient_count() > size {
        let vanishing = Polynomial::<F>::from_coefficients(&plan.vanishing_polynomial())?;
        reduced = polynomial
            .remainder(&vanishing)
            .map_err(RemainderError::into_allocation)?;
        reduced.truncate(size);
        reduced.as_packed()
    } else {
        polynomial.as_packed()
    };

    let row_bytes = size * F::BYTES;
    ensure_len(&mut scratch.rows, row_bytes, "coset evaluation rows")?;
    ensure_len(
        &mut scratch.conversion,
        conversion_scratch_elements(size) * F::BYTES,
        "coset evaluation conversion",
    )?;
    scratch.rows[..row_bytes].fill(0);
    scratch.rows[..coefficients.len()].copy_from_slice(coefficients);
    monomial_to_novel_bytes_scratch::<F>(
        &mut scratch.rows[..row_bytes],
        F::BYTES,
        plan,
        &mut scratch.conversion,
    );
    plan.forward_bytes(&mut scratch.rows[..row_bytes], F::BYTES);
    values.extend(
        (0..row_bytes)
            .step_by(F::BYTES)
            .map(|start| F::decode(&scratch.rows[start..start + F::BYTES])),
    );
    Ok(())
}

/// Interpolate the degree-below-`plan.size()` polynomial through the plan's
/// points and `values`.
///
/// # Errors
///
/// Returns [`AllocationError`] when a buffer cannot be reserved.
///
/// # Panics
///
/// Panics when `values` does not match the plan size.
pub fn interpolate_subspace<F: BinaryField + FieldBuffer>(
    plan: &TransformPlan<F>,
    values: &[Elem<F>],
    scratch: &mut TransformScratch,
) -> Result<Polynomial<F>, AllocationError> {
    let mut output = Polynomial::zero();
    interpolate_subspace_into(&mut output, plan, values, scratch)?;
    Ok(output)
}

/// Write the inverse-transform interpolant through the plan's points and
/// `values` into `output`.
///
/// # Errors
///
/// Returns [`AllocationError`] when a buffer cannot be reserved.
///
/// # Panics
///
/// Panics when `values` does not match the plan size.
pub fn interpolate_subspace_into<F: BinaryField + FieldBuffer>(
    output: &mut Polynomial<F>,
    plan: &TransformPlan<F>,
    values: &[Elem<F>],
    scratch: &mut TransformScratch,
) -> Result<(), AllocationError> {
    let size = plan.size();
    crate::geometry::require_len("interpolate_subspace_into: values", size, values.len());
    let row_bytes = size * F::BYTES;
    ensure_len(&mut scratch.rows, row_bytes, "subspace interpolation rows")?;
    ensure_len(
        &mut scratch.conversion,
        conversion_scratch_elements(size) * F::BYTES,
        "subspace interpolation conversion",
    )?;
    for (start, &value) in (0..row_bytes).step_by(F::BYTES).zip(values) {
        F::encode(&mut scratch.rows[start..start + F::BYTES], value);
    }
    interpolate_bytes_scratch::<F>(
        &mut scratch.rows[..row_bytes],
        F::BYTES,
        plan,
        &mut scratch.conversion,
    );
    output.assign_packed(&scratch.rows[..row_bytes])
}

fn ensure_len(
    values: &mut Vec<u8>,
    required: usize,
    context: &'static str,
) -> Result<(), AllocationError> {
    if required > values.len() {
        values
            .try_reserve_exact(required - values.len())
            .map_err(|_| AllocationError {
                context,
                elements: required,
                element_size: 1,
            })?;
        values.resize(required, 0);
    }
    Ok(())
}
