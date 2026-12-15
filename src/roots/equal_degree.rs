//! Base-field roots by `gcd(p, X^|F| + X)` and deterministic trace splitting.
//!
//! For a nonzero polynomial this computes `gcd(p, X^|F| + X)`, obtaining the
//! square-free product of exactly its base-field linear factors.
//! Deterministic characteristic-two trace maps then split that product
//! (Cantor–Zassenhaus). No field-wide evaluation scan is used; the Chien
//! search in [`super::chien`] is the cheap scan alternative for small
//! locators, and [`crate::cost::select_base_roots`] picks between them.

use alloc::vec::Vec;

use fgf::{Elem, Field, FieldBuffer, FieldElem};

use crate::error::{AllocationError, EqualDegreeFactorizationError, RemainderError};
use crate::poly::Polynomial;

use super::BaseFieldRoots;

/// Caller-owned reusable storage for binary base-field root factorization.
///
/// Every intermediate polynomial in `gcd(p, X^|F| + X)`, the deterministic
/// trace splitting, and the factor stack is drawn from these buffers, so a
/// warmed extraction over a changed input performs no heap allocation.
#[derive(Debug)]
pub struct BinaryRootScratch<F: FieldBuffer> {
    x: Polynomial<F>,
    pow_result: Polynomial<F>,
    pow_result_next: Polynomial<F>,
    pow_base: Polynomial<F>,
    pow_base_next: Polynomial<F>,
    mul_tmp: Polynomial<F>,
    quot: Polynomial<F>,
    vanishing: Polynomial<F>,
    base_factor: Polynomial<F>,
    gcd_left: Polynomial<F>,
    gcd_right: Polynomial<F>,
    gcd_rem: Polynomial<F>,
    trace_acc: Polynomial<F>,
    trace_term: Polynomial<F>,
    trace_term_next: Polynomial<F>,
    trace_poly: Polynomial<F>,
    split_left: Polynomial<F>,
    split_right: Polynomial<F>,
    factors: Vec<Polynomial<F>>,
    pool: Vec<Polynomial<F>>,
}

impl<F: FieldBuffer> BinaryRootScratch<F> {
    /// Construct empty reusable root-factorization scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            x: Polynomial::zero(),
            pow_result: Polynomial::zero(),
            pow_result_next: Polynomial::zero(),
            pow_base: Polynomial::zero(),
            pow_base_next: Polynomial::zero(),
            mul_tmp: Polynomial::zero(),
            quot: Polynomial::zero(),
            vanishing: Polynomial::zero(),
            base_factor: Polynomial::zero(),
            gcd_left: Polynomial::zero(),
            gcd_right: Polynomial::zero(),
            gcd_rem: Polynomial::zero(),
            trace_acc: Polynomial::zero(),
            trace_term: Polynomial::zero(),
            trace_term_next: Polynomial::zero(),
            trace_poly: Polynomial::zero(),
            split_left: Polynomial::zero(),
            split_right: Polynomial::zero(),
            factors: Vec::new(),
            pool: Vec::new(),
        }
    }

    /// Retained factor-stack and buffer-pool capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.factors.capacity() + self.pool.capacity()
    }

    fn recycle_factors(&mut self) {
        while let Some(mut factor) = self.factors.pop() {
            factor.set_zero();
            self.pool.push(factor);
        }
    }
}

impl<F: FieldBuffer> Default for BinaryRootScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Return every distinct root in the polynomial's coefficient field.
///
/// Binary extension fields use `gcd(p, X^|F| - X)` followed by deterministic
/// absolute-trace splitting. Odd-characteristic fields use complete
/// finite-field factorization and retain the linear factors. Both paths return
/// the same canonical element ordering and never scan the full field.
///
/// # Errors
///
/// Returns [`AllocationError`] when supporting arithmetic or storage fails.
pub fn base_field_roots<F: FieldBuffer>(
    polynomial: &Polynomial<F>,
) -> Result<BaseFieldRoots<Elem<F>>, AllocationError> {
    let mut scratch = BinaryRootScratch::new();
    let mut roots = Vec::new();
    if base_field_roots_dispatch_into(&mut roots, polynomial, &mut scratch)? {
        Ok(BaseFieldRoots::All)
    } else {
        Ok(BaseFieldRoots::Finite(roots))
    }
}

/// Dispatch base-field root extraction across binary and odd-characteristic
/// `FieldBuffer` implementations, reusing caller scratch.
pub(super) fn base_field_roots_dispatch_into<F: FieldBuffer>(
    roots: &mut Vec<Elem<F>>,
    polynomial: &Polynomial<F>,
    scratch: &mut BinaryRootScratch<F>,
) -> Result<bool, AllocationError> {
    if F::ORDER.is_power_of_two() {
        return binary_field_roots_assuming_binary(roots, polynomial, scratch);
    }
    odd_field_roots_assuming_odd(roots, polynomial, scratch)
}

/// Base-field root extraction for odd-characteristic fields via
/// `gcd(p, X^|F| - X)` and degree-1 Cantor–Zassenhaus splitting.
fn odd_field_roots_assuming_odd<F: FieldBuffer>(
    roots: &mut Vec<Elem<F>>,
    polynomial: &Polynomial<F>,
    scratch: &mut BinaryRootScratch<F>,
) -> Result<bool, AllocationError> {
    scratch.recycle_factors();
    roots.clear();
    let Some(degree) = polynomial.degree() else {
        return Ok(true);
    };
    if degree == 0 {
        return Ok(false);
    }

    scratch
        .x
        .assign_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
    pow_x_field_order_mod(scratch, polynomial)?;
    scratch.vanishing.try_assign_from(&scratch.pow_result)?;
    scratch.vanishing.sub_assign(&scratch.x)?;
    gcd_into(
        polynomial,
        &scratch.vanishing,
        &mut scratch.base_factor,
        &mut scratch.gcd_left,
        &mut scratch.gcd_right,
        &mut scratch.gcd_rem,
        &mut scratch.quot,
    )?;
    let base_degree = scratch.base_factor.degree().unwrap_or(0);
    if base_degree == 0 {
        return Ok(false);
    }
    if base_degree == 1 {
        reserve_elements(roots, 1, "base-field roots")?;
        let linear = scratch.base_factor.coefficient(1);
        debug_assert!(!linear.is_zero());
        let root = scratch.base_factor.coefficient(0).neg().mul(linear.inv());
        roots.push(root);
        debug_assert!(polynomial.evaluate(root).is_zero());
        return Ok(false);
    }

    let factors = scratch
        .base_factor
        .equal_degree_factorization(1)
        .map_err(EqualDegreeFactorizationError::into_allocation)?;
    reserve_elements(roots, factors.len(), "base-field roots")?;
    for entry in factors {
        roots.push(entry.coefficient(0).neg());
    }
    roots.sort_unstable_by_key(|root| root.to_index());
    roots.dedup();
    debug_assert!(
        roots
            .iter()
            .all(|root| polynomial.evaluate(*root).is_zero())
    );
    Ok(false)
}

/// Write every distinct base-field root of a characteristic-two polynomial
/// into `roots`, reusing `scratch`. Returns `true` when every field element
/// is a root (the zero polynomial); otherwise `roots` holds the sorted,
/// deduplicated finite set, ordered by the canonical element index
/// ([`FieldElem::to_index`]).
///
/// The bound is the exact characteristic-two condition, not
/// `BinaryField`: it also admits residue presentations of
/// characteristic-two fields (for example a `Components` extension) that
/// have no packed binary layout.
///
/// The enumeration order is a frozen wire property: consumers map roots to
/// positions, so it is stable across runs, backends, and the Chien backend
/// that shares it. Odd-characteristic callers use [`base_field_roots`]; this
/// scratch form preserves its binary-path zero-allocation contract.
///
/// # Errors
///
/// Returns [`AllocationError`] when supporting arithmetic or storage fails.
pub fn binary_field_roots_into<
    F: FieldBuffer + Field<Characteristic = fgf::prime::PrimeCharacteristic<2>>,
>(
    roots: &mut Vec<Elem<F>>,
    polynomial: &Polynomial<F>,
    scratch: &mut BinaryRootScratch<F>,
) -> Result<bool, AllocationError> {
    binary_field_roots_assuming_binary(roots, polynomial, scratch)
}

/// Binary root extraction for a caller that has established the field's
/// characteristic-two geometry.
fn binary_field_roots_assuming_binary<F: FieldBuffer>(
    roots: &mut Vec<Elem<F>>,
    polynomial: &Polynomial<F>,
    scratch: &mut BinaryRootScratch<F>,
) -> Result<bool, AllocationError> {
    scratch.recycle_factors();
    roots.clear();
    let Some(degree) = polynomial.degree() else {
        return Ok(true);
    };
    if degree == 0 {
        return Ok(false);
    }

    scratch
        .x
        .assign_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
    pow_x_field_order_mod(scratch, polynomial)?;
    scratch.vanishing.try_assign_from(&scratch.pow_result)?;
    scratch.vanishing.add_assign(&scratch.x)?;
    // `vanishing = X^|F| + X`; addition is in characteristic two.
    gcd_into(
        polynomial,
        &scratch.vanishing,
        &mut scratch.base_factor,
        &mut scratch.gcd_left,
        &mut scratch.gcd_right,
        &mut scratch.gcd_rem,
        &mut scratch.quot,
    )?;
    let base_degree = scratch.base_factor.degree().unwrap_or(0);
    if base_degree == 0 {
        return Ok(false);
    }

    let capacity = degree.min(base_degree);
    reserve_polynomials(&mut scratch.factors, capacity, "base-field factor stack")?;
    reserve_polynomials(&mut scratch.pool, capacity, "base-field factor pool")?;
    reserve_elements(roots, capacity, "base-field roots")?;

    let mut base_factor_buffer = scratch.pool.pop().unwrap_or_default();
    base_factor_buffer.try_assign_from(&scratch.base_factor)?;
    scratch.factors.push(base_factor_buffer);

    let extension_degree = F::ORDER.trailing_zeros() as usize;
    while let Some(mut factor) = scratch.factors.pop() {
        let outcome = process_factor(&factor, extension_degree, scratch, roots);
        factor.set_zero();
        scratch.pool.push(factor);
        outcome?;
    }

    roots.sort_unstable_by_key(|root| root.to_index());
    roots.dedup();
    debug_assert!(
        roots
            .iter()
            .all(|root| polynomial.evaluate(*root).is_zero())
    );
    Ok(false)
}

fn process_factor<F: FieldBuffer>(
    factor: &Polynomial<F>,
    extension_degree: usize,
    scratch: &mut BinaryRootScratch<F>,
    roots: &mut Vec<Elem<F>>,
) -> Result<(), AllocationError> {
    let factor_degree = factor
        .degree()
        .expect("the factor stack contains only nonzero polynomials");
    if factor_degree == 1 {
        let linear = factor.coefficient(1);
        debug_assert!(!linear.is_zero());
        let root = factor.coefficient(0).mul(linear.inv());
        roots.push(root);
        return Ok(());
    }

    split_factor_into(factor, factor_degree, extension_degree, scratch)?;
    let mut right = scratch.pool.pop().unwrap_or_default();
    right.try_assign_from(&scratch.split_right)?;
    let mut left = scratch.pool.pop().unwrap_or_default();
    left.try_assign_from(&scratch.split_left)?;
    scratch.factors.push(right);
    scratch.factors.push(left);
    Ok(())
}

/// Compute `X^|F| mod polynomial` into `scratch.pow_result` by
/// square-and-multiply over reusable ping-pong buffers.
fn pow_x_field_order_mod<F: FieldBuffer>(
    scratch: &mut BinaryRootScratch<F>,
    modulus: &Polynomial<F>,
) -> Result<(), AllocationError> {
    scratch.pow_result.assign_coefficients(&[Elem::<F>::ONE])?;
    scratch
        .x
        .div_rem_into(modulus, &mut scratch.quot, &mut scratch.pow_base)
        .map_err(RemainderError::into_allocation)?;
    let mut exponent = F::ORDER;
    while exponent != 0 {
        if exponent & 1 != 0 {
            mul_mod(
                &scratch.pow_result,
                &scratch.pow_base,
                modulus,
                &mut scratch.pow_result_next,
                &mut scratch.mul_tmp,
                &mut scratch.quot,
            )?;
            core::mem::swap(&mut scratch.pow_result, &mut scratch.pow_result_next);
        }
        exponent >>= 1;
        if exponent != 0 {
            square_mod(
                &scratch.pow_base,
                modulus,
                &mut scratch.pow_base_next,
                &mut scratch.mul_tmp,
                &mut scratch.quot,
            )?;
            core::mem::swap(&mut scratch.pow_base, &mut scratch.pow_base_next);
        }
    }
    Ok(())
}

/// Split a square-free product of at least two base-field linear factors,
/// leaving the two factors in `scratch.split_left` and `scratch.split_right`.
///
/// The coordinate basis `from_index(1 << i)` for `i in 0..m` spans `GF(2^m)`
/// over `GF(2)`. For two distinct roots, nondegeneracy of the trace pairing
/// guarantees that one basis seed separates them: the seed-to-trace map of
/// the root difference is a nonzero linear functional. Thus at most `m`
/// deterministic trace attempts are required; field-element enumeration is
/// never needed, and no field generator is read.
fn split_factor_into<F: FieldBuffer>(
    factor: &Polynomial<F>,
    factor_degree: usize,
    extension_degree: usize,
    scratch: &mut BinaryRootScratch<F>,
) -> Result<(), AllocationError> {
    for basis_index in 0..extension_degree {
        let seed = Elem::<F>::from_index(1_u128 << basis_index)
            .expect("coordinate-basis index below the field order");
        trace_polynomial_into(factor, seed, extension_degree, scratch)?;
        gcd_into(
            factor,
            &scratch.trace_poly,
            &mut scratch.split_left,
            &mut scratch.gcd_left,
            &mut scratch.gcd_right,
            &mut scratch.gcd_rem,
            &mut scratch.quot,
        )?;
        let left_degree = scratch.split_left.degree().unwrap_or(0);
        if left_degree != 0 && left_degree != factor_degree {
            factor
                .div_rem_into(
                    &scratch.split_left,
                    &mut scratch.split_right,
                    &mut scratch.gcd_rem,
                )
                .map_err(RemainderError::into_allocation)?;
            debug_assert!(scratch.gcd_rem.is_zero());
            return Ok(());
        }
    }
    unreachable!("the trace basis separates distinct roots")
}

/// Compute the trace polynomial `sum_{i<m} (seed*X)^(2^i) mod modulus` into
/// `scratch.trace_poly`.
fn trace_polynomial_into<F: FieldBuffer>(
    modulus: &Polynomial<F>,
    seed: Elem<F>,
    extension_degree: usize,
    scratch: &mut BinaryRootScratch<F>,
) -> Result<(), AllocationError> {
    scratch
        .trace_poly
        .assign_coefficients(&[Elem::<F>::ZERO, seed])?;
    scratch
        .trace_poly
        .div_rem_into(modulus, &mut scratch.quot, &mut scratch.trace_term)
        .map_err(RemainderError::into_allocation)?;
    scratch.trace_acc.set_zero();
    for round in 0..extension_degree {
        scratch.trace_acc.add_assign(&scratch.trace_term)?;
        if round + 1 != extension_degree {
            square_mod(
                &scratch.trace_term,
                modulus,
                &mut scratch.trace_term_next,
                &mut scratch.mul_tmp,
                &mut scratch.quot,
            )?;
            core::mem::swap(&mut scratch.trace_term, &mut scratch.trace_term_next);
        }
    }
    scratch.trace_poly.try_assign_from(&scratch.trace_acc)?;
    Ok(())
}

fn mul_mod<F: FieldBuffer>(
    left: &Polynomial<F>,
    right: &Polynomial<F>,
    modulus: &Polynomial<F>,
    out: &mut Polynomial<F>,
    product: &mut Polynomial<F>,
    quotient: &mut Polynomial<F>,
) -> Result<(), AllocationError> {
    left.multiply_into(right, product)?;
    product
        .div_rem_into(modulus, quotient, out)
        .map_err(RemainderError::into_allocation)?;
    Ok(())
}

/// Reduce the characteristic-two square `value^2` modulo `modulus` into `out`.
fn square_mod<F: FieldBuffer>(
    value: &Polynomial<F>,
    modulus: &Polynomial<F>,
    out: &mut Polynomial<F>,
    product: &mut Polynomial<F>,
    quotient: &mut Polynomial<F>,
) -> Result<(), AllocationError> {
    value.square_into(product)?;
    product
        .div_rem_into(modulus, quotient, out)
        .map_err(RemainderError::into_allocation)?;
    Ok(())
}

fn gcd_into<F: FieldBuffer>(
    left_input: &Polynomial<F>,
    right_input: &Polynomial<F>,
    out: &mut Polynomial<F>,
    left: &mut Polynomial<F>,
    right: &mut Polynomial<F>,
    remainder: &mut Polynomial<F>,
    quotient: &mut Polynomial<F>,
) -> Result<(), AllocationError> {
    left.try_assign_from(left_input)?;
    right.try_assign_from(right_input)?;
    while !right.is_zero() {
        left.div_rem_into(right, quotient, remainder)
            .map_err(RemainderError::into_allocation)?;
        core::mem::swap(left, right);
        core::mem::swap(right, remainder);
    }
    out.try_assign_from(left)?;
    if let Some(leading) = out.leading_coefficient() {
        out.scale_assign(leading.inv());
    }
    Ok(())
}

fn reserve_polynomials<F: FieldBuffer>(
    values: &mut Vec<Polynomial<F>>,
    capacity: usize,
    context: &'static str,
) -> Result<(), AllocationError> {
    if values.capacity() < capacity {
        values
            .try_reserve(capacity - values.capacity())
            .map_err(|_| AllocationError {
                context,
                elements: capacity,
                element_size: core::mem::size_of::<Polynomial<F>>(),
            })?;
    }
    Ok(())
}

fn reserve_elements<E>(
    values: &mut Vec<E>,
    capacity: usize,
    context: &'static str,
) -> Result<(), AllocationError> {
    if values.capacity() < capacity {
        values
            .try_reserve(capacity - values.capacity())
            .map_err(|_| AllocationError {
                context,
                elements: capacity,
                element_size: core::mem::size_of::<E>(),
            })?;
    }
    Ok(())
}
