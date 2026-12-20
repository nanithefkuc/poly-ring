//! Greatest common divisors, Bézout cofactors, and the truncated Euclidean
//! algorithm.

use fgf::FieldBuffer;
use fgf::{Elem, FieldElem as _};

use crate::error::{AllocationError, RemainderError};

use super::dense::Polynomial;

/// The Bézout relation `gcd = a_cofactor * a + b_cofactor * b`.
///
/// `gcd` is monic. For nonzero inputs the cofactors are the minimal-degree
/// ones the extended Euclidean algorithm produces, so
/// `deg(a_cofactor) <= deg(b) - deg(gcd)` and
/// `deg(b_cofactor) <= deg(a) - deg(gcd)`; a zero cofactor appears only when
/// its polynomial divides the other exactly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BezoutRelation<F: FieldBuffer> {
    /// The monic greatest common divisor.
    pub gcd: Polynomial<F>,
    /// The cofactor of the first operand.
    pub a_cofactor: Polynomial<F>,
    /// The cofactor of the second operand.
    pub b_cofactor: Polynomial<F>,
}

/// One stopped step of the extended Euclidean algorithm.
///
/// `remainder = a_cofactor * a + b_cofactor * b` with
/// `deg(remainder) < stop_degree`, where `stop_degree` is the caller's
/// truncation bound. This is the Padé / key-equation primitive: run on
/// `(x^t, S(x))` with `stop_degree = t/2`, the `b_cofactor` is the connection
/// polynomial and the `remainder` the discrepancy (equivalent to
/// Berlekamp–Massey on the same sequence).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TruncatedEea<F: FieldBuffer> {
    /// The remainder at the stop, degree below `stop_degree`.
    pub remainder: Polynomial<F>,
    /// The cofactor of the first operand at the stop.
    pub a_cofactor: Polynomial<F>,
    /// The cofactor of the second operand at the stop (the connection
    /// polynomial when the first operand is a power of `x`).
    pub b_cofactor: Polynomial<F>,
}

impl<F: FieldBuffer> TruncatedEea<F> {
    /// Construct an empty triple of zero polynomials for reuse with
    /// [`truncated_eea_into`].
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            remainder: Polynomial::zero(),
            a_cofactor: Polynomial::zero(),
            b_cofactor: Polynomial::zero(),
        }
    }
}

impl<F: FieldBuffer> Default for TruncatedEea<F> {
    fn default() -> Self {
        Self::zero()
    }
}

/// Remainder and right cofactor from a stopped extended Euclidean algorithm.
///
/// Matches the `remainder` and `b_cofactor` produced by [`truncated_eea`]
/// without computing or storing the left cofactor `a_cofactor`. When the first
/// operand is `x^t` and the second is a syndrome polynomial `S`,
/// `remainder ≡ b_cofactor * S (mod x^t)` with `deg(remainder) < stop_degree`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TruncatedEeaRight<F: FieldBuffer> {
    /// The remainder at the stop, degree below `stop_degree`.
    pub remainder: Polynomial<F>,
    /// The cofactor of the second operand at the stop.
    pub b_cofactor: Polynomial<F>,
}

impl<F: FieldBuffer> TruncatedEeaRight<F> {
    /// Construct an empty pair of zero polynomials for reuse with
    /// [`truncated_eea_right_into`].
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            remainder: Polynomial::zero(),
            b_cofactor: Polynomial::zero(),
        }
    }
}

impl<F: FieldBuffer> Default for TruncatedEeaRight<F> {
    fn default() -> Self {
        Self::zero()
    }
}

/// Caller-owned reusable storage for [`truncated_eea_into`] and
/// [`truncated_eea_right_into`].
///
/// Holds the rolling Euclidean remainders, Bézout cofactors, and division /
/// product temporaries so repeated calls over similar degrees perform no heap
/// allocations. [`truncated_eea_right_into`] leaves the left-cofactor slots
/// untouched and unallocated.
#[derive(Debug)]
pub struct EeaScratch<F: FieldBuffer> {
    r_old: Polynomial<F>,
    r: Polynomial<F>,
    u_old: Polynomial<F>,
    u: Polynomial<F>,
    v_old: Polynomial<F>,
    v: Polynomial<F>,
    quotient: Polynomial<F>,
    remainder: Polynomial<F>,
    product: Polynomial<F>,
}

impl<F: FieldBuffer> EeaScratch<F> {
    /// Construct empty reusable EEA scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            r_old: Polynomial::zero(),
            r: Polynomial::zero(),
            u_old: Polynomial::zero(),
            u: Polynomial::zero(),
            v_old: Polynomial::zero(),
            v: Polynomial::zero(),
            quotient: Polynomial::zero(),
            remainder: Polynomial::zero(),
            product: Polynomial::zero(),
        }
    }
}

impl<F: FieldBuffer> Default for EeaScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: FieldBuffer> Polynomial<F> {
    /// Return the monic greatest common divisor.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when an intermediate division buffer
    /// cannot be reserved.
    pub fn gcd(&self, other: &Self) -> Result<Self, AllocationError> {
        let mut left = Self::zero();
        left.try_assign_from(self)?;
        let mut right = Self::zero();
        right.try_assign_from(other)?;
        let mut remainder = Self::zero();
        while !right.is_zero() {
            left.remainder_into(&right, &mut remainder)
                .map_err(RemainderError::into_allocation)?;
            core::mem::swap(&mut left, &mut right);
            core::mem::swap(&mut right, &mut remainder);
        }
        if let Some(leading) = left.leading_coefficient() {
            left.scale_assign(leading.inv());
        }
        Ok(left)
    }

    /// Return the monic gcd together with its Bézout cofactors.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when an intermediate division or product
    /// buffer cannot be reserved.
    ///
    /// # Panics
    ///
    /// The internal leading-coefficient expectation holds for every nonzero
    /// remainder.
    pub fn extended_gcd(&self, other: &Self) -> Result<BezoutRelation<F>, AllocationError> {
        // r_{-1} = a, r_0 = b; cofactors s (of a) and t (of b).
        let mut r_old = Self::zero();
        r_old.try_assign_from(self)?;
        let mut r = Self::zero();
        r.try_assign_from(other)?;
        let mut s_old = Self::one()?;
        let mut s = Self::zero();
        let mut t_old = Self::zero();
        let mut t = Self::one()?;
        let mut quotient = Self::zero();
        let mut remainder = Self::zero();
        let mut product = Self::zero();

        while !r.is_zero() {
            r_old
                .div_rem_into(&r, &mut quotient, &mut remainder)
                .map_err(RemainderError::into_allocation)?;
            core::mem::swap(&mut r_old, &mut r);
            core::mem::swap(&mut r, &mut remainder);
            // The Euclidean recurrence subtracts: s_next = s_old − q·s and
            // t_next = t_old − q·t.
            quotient.multiply_into(&s, &mut product)?;
            s_old.sub_assign(&product)?;
            core::mem::swap(&mut s_old, &mut s);
            quotient.multiply_into(&t, &mut product)?;
            t_old.sub_assign(&product)?;
            core::mem::swap(&mut t_old, &mut t);
        }

        if r_old.is_zero() {
            // gcd(0, 0) with cofactors that keep the identity at zero.
            return Ok(BezoutRelation {
                gcd: Self::zero(),
                a_cofactor: Self::zero(),
                b_cofactor: Self::zero(),
            });
        }
        let inverse = r_old
            .leading_coefficient()
            .expect("nonzero remainder has a leading coefficient")
            .inv();
        r_old.scale_assign(inverse);
        s_old.scale_assign(inverse);
        t_old.scale_assign(inverse);
        Ok(BezoutRelation {
            gcd: r_old,
            a_cofactor: s_old,
            b_cofactor: t_old,
        })
    }
}

/// Run the extended Euclidean algorithm, stopping at the first remainder of
/// degree below `stop_degree`.
///
/// The returned triple satisfies `remainder = a_cofactor * a + b_cofactor *
/// b` with `deg(remainder) < stop_degree`; when both inputs already qualify
/// through `b`, the result is `(b, 0, 1)`. When the first operand is `x^t`
/// and the second a power series `S`, the identity reads
/// `remainder ≡ b_cofactor * S (mod x^t)` — the Padé approximant relation
/// that solves the key equation, equivalent to Berlekamp–Massey on the
/// sequence of `S`'s coefficients.
///
/// # Errors
///
/// Returns [`AllocationError`] when an intermediate division or product
/// buffer cannot be reserved.
pub fn truncated_eea<F: FieldBuffer>(
    dividend: &Polynomial<F>,
    divisor: &Polynomial<F>,
    stop_degree: usize,
) -> Result<TruncatedEea<F>, AllocationError> {
    let mut scratch = EeaScratch::new();
    let mut out = TruncatedEea::zero();
    truncated_eea_into(dividend, divisor, stop_degree, &mut scratch, &mut out)?;
    Ok(out)
}

/// Write the stopped extended Euclidean triple into `out`, reusing `scratch`.
///
/// Same contract as [`truncated_eea`], recycling every remainder, cofactor,
/// quotient, and product buffer so repeated calls perform no steady-state heap
/// allocations.
///
/// # Errors
///
/// Returns [`AllocationError`] when an intermediate division or product
/// buffer cannot be reserved.
pub fn truncated_eea_into<F: FieldBuffer>(
    dividend: &Polynomial<F>,
    divisor: &Polynomial<F>,
    stop_degree: usize,
    scratch: &mut EeaScratch<F>,
    out: &mut TruncatedEea<F>,
) -> Result<(), AllocationError> {
    truncated_eea_core::<F, true>(dividend, divisor, stop_degree, scratch)?;
    out.remainder.try_assign_from(&scratch.r)?;
    out.a_cofactor.try_assign_from(&scratch.u)?;
    out.b_cofactor.try_assign_from(&scratch.v)?;
    Ok(())
}

/// Run the extended Euclidean algorithm, stopping at the first remainder of
/// degree below `stop_degree`, computing only the remainder and right
/// cofactor.
///
/// Matches the `remainder` and `b_cofactor` returned by [`truncated_eea`]
/// without maintaining the left cofactor `a_cofactor`.
///
/// # Errors
///
/// Returns [`AllocationError`] when an intermediate division or product
/// buffer cannot be reserved.
pub fn truncated_eea_right<F: FieldBuffer>(
    dividend: &Polynomial<F>,
    divisor: &Polynomial<F>,
    stop_degree: usize,
) -> Result<TruncatedEeaRight<F>, AllocationError> {
    let mut scratch = EeaScratch::new();
    let mut out = TruncatedEeaRight::zero();
    truncated_eea_right_into(dividend, divisor, stop_degree, &mut scratch, &mut out)?;
    Ok(out)
}

/// Write the stopped remainder and right cofactor into `out`, reusing
/// `scratch` without maintaining or allocating the left-cofactor buffers.
///
/// Same contract as [`truncated_eea_right`], recycling every remainder,
/// right cofactor, quotient, and product buffer so repeated calls perform no
/// steady-state heap allocations.
///
/// # Errors
///
/// Returns [`AllocationError`] when an intermediate division or product
/// buffer cannot be reserved.
pub fn truncated_eea_right_into<F: FieldBuffer>(
    dividend: &Polynomial<F>,
    divisor: &Polynomial<F>,
    stop_degree: usize,
    scratch: &mut EeaScratch<F>,
    out: &mut TruncatedEeaRight<F>,
) -> Result<(), AllocationError> {
    truncated_eea_core::<F, false>(dividend, divisor, stop_degree, scratch)?;
    out.remainder.try_assign_from(&scratch.r)?;
    out.b_cofactor.try_assign_from(&scratch.v)?;
    Ok(())
}

fn truncated_eea_core<F: FieldBuffer, const TRACK_LEFT: bool>(
    dividend: &Polynomial<F>,
    divisor: &Polynomial<F>,
    stop_degree: usize,
    scratch: &mut EeaScratch<F>,
) -> Result<(), AllocationError> {
    // Give all three rotating remainder buffers the same input high-water
    // capacity on the first call so subsequent calls never grow after a
    // 3-way swap regardless of iteration count.
    let max_in = dividend
        .coefficient_count()
        .max(divisor.coefficient_count());
    ensure_poly_capacity(&mut scratch.r_old, max_in)?;
    ensure_poly_capacity(&mut scratch.r, max_in)?;
    ensure_poly_capacity(&mut scratch.remainder, max_in)?;

    scratch.r_old.try_assign_from(dividend)?;
    scratch.r.try_assign_from(divisor)?;
    if TRACK_LEFT {
        scratch.u_old.set_zero();
        scratch.u_old.set_coefficient(0, Elem::<F>::ONE)?;
        scratch.u.set_zero();
    }
    scratch.v_old.set_zero();
    scratch.v.set_zero();
    scratch.v.set_coefficient(0, Elem::<F>::ONE)?;

    while scratch
        .r
        .degree()
        .is_some_and(|degree| degree >= stop_degree)
    {
        scratch
            .r_old
            .div_rem_into(&scratch.r, &mut scratch.quotient, &mut scratch.remainder)
            .map_err(RemainderError::into_allocation)?;
        core::mem::swap(&mut scratch.r_old, &mut scratch.r);
        core::mem::swap(&mut scratch.r, &mut scratch.remainder);

        if TRACK_LEFT {
            scratch
                .quotient
                .multiply_into(&scratch.u, &mut scratch.product)?;
            scratch.u_old.sub_assign(&scratch.product)?;
            core::mem::swap(&mut scratch.u_old, &mut scratch.u);
        }

        scratch
            .quotient
            .multiply_into(&scratch.v, &mut scratch.product)?;
        scratch.v_old.sub_assign(&scratch.product)?;
        core::mem::swap(&mut scratch.v_old, &mut scratch.v);
    }

    // Equalize ping-pong cofactor capacities after warming so an odd
    // iteration parity cannot trigger a one-time growth on the next call.
    if TRACK_LEFT {
        ensure_poly_capacity(&mut scratch.u_old, scratch.u.coefficient_count())?;
    }
    ensure_poly_capacity(&mut scratch.v_old, scratch.v.coefficient_count())?;
    Ok(())
}

fn ensure_poly_capacity<F: FieldBuffer>(
    poly: &mut Polynomial<F>,
    coefficient_count: usize,
) -> Result<(), AllocationError> {
    let needed_bytes = coefficient_count.saturating_mul(F::BYTES);
    if poly.retained_capacity_bytes() < needed_bytes {
        poly.resize_coefficients(coefficient_count)?;
        poly.set_zero();
    }
    Ok(())
}
