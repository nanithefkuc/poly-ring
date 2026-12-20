//! The canonical dense monomial-basis polynomial type.

use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use fgf::ops;
use fgf::{Elem, FieldBuffer, FieldElem};

use crate::error::AllocationError;
use crate::geometry::{checked_buffer_len, checked_product, try_zeroed};

/// A normalized dense monomial-basis polynomial.
///
/// Coefficients use the field's packed little-endian representation, so wide
/// fixed-scalar operations can execute directly through `fgf` without unsafe
/// casts or representation copies. Zero is represented by an empty buffer;
/// every nonzero value ends in a nonzero coefficient.
///
/// # Invariants
///
/// - The buffer length is a multiple of `F::BYTES` (one packed element per
///   coefficient, low degree first).
/// - No trailing zero coefficient survives any constructor or mutating
///   operation; the zero polynomial is the empty buffer and [`Self::degree`]
///   of it is `None`, so a nonzero constant stays distinguishable from zero.
pub struct Polynomial<F: FieldBuffer> {
    pub(crate) coefficients: Vec<u8>,
    field: PhantomData<F>,
}

impl<F: FieldBuffer> Clone for Polynomial<F> {
    fn clone(&self) -> Self {
        Self {
            coefficients: self.coefficients.clone(),
            field: PhantomData,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.coefficients.clone_from(&source.coefficients);
    }
}

impl<F: FieldBuffer> Polynomial<F> {
    /// The zero polynomial.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            coefficients: Vec::new(),
            field: PhantomData,
        }
    }

    /// Construct a polynomial from low-to-high monomial coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the packed coefficient buffer cannot
    /// be reserved.
    ///
    /// # Panics
    ///
    /// Panics when the packed coefficient byte length overflows `usize`.
    pub fn from_coefficients(coefficients: &[Elem<F>]) -> Result<Self, AllocationError> {
        let byte_len =
            checked_product("polynomial coefficient bytes", coefficients.len(), F::BYTES);
        let mut packed = try_zeroed::<u8>("polynomial coefficients", byte_len)?;
        ops::pack::<F>(&mut packed, coefficients);
        let mut polynomial = Self {
            coefficients: packed,
            field: PhantomData,
        };
        polynomial.normalize();
        Ok(polynomial)
    }

    /// Construct a constant polynomial.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when construction of the packed constant
    /// fails.
    pub fn constant(value: Elem<F>) -> Result<Self, AllocationError> {
        Self::from_coefficients(&[value])
    }

    /// The multiplicative identity polynomial.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when construction fails.
    pub fn one() -> Result<Self, AllocationError> {
        Self::constant(Elem::<F>::ONE)
    }

    /// Construct from packed field elements, or return `None` for a partial
    /// trailing element.
    ///
    /// Any bit pattern is accepted and canonicalized to field values: prime
    /// lanes are reduced modulo the characteristic, and padding bits of flat
    /// binary rows are cleared.
    #[must_use]
    pub fn from_packed(mut coefficients: Vec<u8>) -> Option<Self> {
        if !coefficients.len().is_multiple_of(F::BYTES) {
            return None;
        }
        ops::canonicalize_assign::<F>(&mut coefficients);
        normalize_bytes::<F>(&mut coefficients);
        Some(Self {
            coefficients,
            field: PhantomData,
        })
    }

    /// Construct from already-canonical packed field elements, trimming
    /// trailing zeros without re-canonicalizing.
    #[must_use]
    pub(crate) fn from_packed_canonical(mut coefficients: Vec<u8>) -> Self {
        debug_assert!(coefficients.len().is_multiple_of(F::BYTES));
        normalize_bytes::<F>(&mut coefficients);
        Self {
            coefficients,
            field: PhantomData,
        }
    }

    /// Overwrite the stored coefficients with `coefficients` (packed,
    /// coefficient-aligned), restoring the canonical representation.
    ///
    /// Any bit pattern is accepted and canonicalized to field values: prime
    /// lanes are reduced modulo the characteristic, and padding bits of flat
    /// binary rows are cleared.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the resized buffer cannot be
    /// reserved.
    ///
    /// # Panics
    ///
    /// Panics when `coefficients.len()` is not a whole number of `F::BYTES`
    /// elements: a partial trailing lane cannot name a field value. The
    /// check runs before any reservation or write, so a caught panic leaves
    /// the polynomial unchanged.
    pub fn assign_packed(&mut self, coefficients: &[u8]) -> Result<(), AllocationError> {
        assert!(
            coefficients.len().is_multiple_of(F::BYTES),
            "assign_packed: partial trailing lane"
        );
        let coefficient_count = coefficients.len() / F::BYTES;
        self.resize_coefficients(coefficient_count)?;
        ops::canonicalize_into::<F>(&mut self.coefficients[..coefficients.len()], coefficients);
        self.coefficients.truncate(coefficients.len());
        self.normalize();
        Ok(())
    }

    /// Copy a canonical polynomial into this buffer without re-canonicalizing.
    ///
    /// The source is already canonical, so this resizes, copies, and
    /// truncates without clearing padding bits or trimming trailing zeros.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the resized buffer cannot be
    /// reserved.
    pub(crate) fn try_assign_from(&mut self, source: &Self) -> Result<(), AllocationError> {
        let byte_len = source.coefficients.len();
        self.resize_coefficients(byte_len / F::BYTES)?;
        self.coefficients[..byte_len].copy_from_slice(&source.coefficients);
        self.coefficients.truncate(byte_len);
        Ok(())
    }

    /// Packed low-to-high coefficient bytes.
    #[must_use]
    pub fn as_packed(&self) -> &[u8] {
        &self.coefficients
    }

    /// Number of stored coefficients, zero for the zero polynomial.
    #[must_use]
    pub fn coefficient_count(&self) -> usize {
        self.coefficients.len() / F::BYTES
    }

    /// Degree of a nonzero polynomial.
    ///
    /// The zero polynomial has no degree; callers distinguish it with
    /// [`Self::is_zero`] rather than reading a sentinel.
    #[must_use]
    pub fn degree(&self) -> Option<usize> {
        self.coefficient_count().checked_sub(1)
    }

    /// Whether this is the zero polynomial.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }

    /// Whether this is the multiplicative identity polynomial.
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.coefficient_count() == 1 && self.coefficient(0).is_one()
    }

    /// Coefficient of `X^degree`, returning zero beyond the stored degree.
    #[must_use]
    pub fn coefficient(&self, degree: usize) -> Elem<F> {
        let Some((start, end)) = degree
            .checked_mul(F::BYTES)
            .and_then(|start| start.checked_add(F::BYTES).map(|end| (start, end)))
        else {
            return Elem::<F>::ZERO;
        };
        let Some(bytes) = self.coefficients.get(start..end) else {
            return Elem::<F>::ZERO;
        };
        F::decode(bytes)
    }

    /// Stored coefficients in low-to-high order.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn coefficients(
        &self,
    ) -> impl DoubleEndedIterator<Item = Elem<F>> + ExactSizeIterator + '_ {
        (0..self.coefficients.len())
            .step_by(F::BYTES)
            .map(|start| F::decode(&self.coefficients[start..start + F::BYTES]))
    }

    /// Leading coefficient of a nonzero polynomial.
    #[must_use]
    pub fn leading_coefficient(&self) -> Option<Elem<F>> {
        self.coefficients().next_back()
    }

    /// Set one coefficient and restore the canonical representation.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the required coefficient count cannot
    /// be reserved.
    ///
    /// # Panics
    ///
    /// Panics when `degree + 1` overflows `usize`.
    pub fn set_coefficient(
        &mut self,
        degree: usize,
        value: Elem<F>,
    ) -> Result<(), AllocationError> {
        let required = degree.checked_add(1).unwrap_or_else(|| {
            panic!("set_coefficient: polynomial coefficient count exceeds the address space")
        });
        self.resize_coefficients(required)?;
        let start = degree * F::BYTES;
        F::encode(&mut self.coefficients[start..start + F::BYTES], value);
        self.normalize();
        Ok(())
    }

    /// Discard coefficients at degrees `>= coefficient_count`.
    pub fn truncate(&mut self, coefficient_count: usize) {
        let byte_len = coefficient_count.saturating_mul(F::BYTES);
        if byte_len < self.coefficients.len() {
            self.coefficients.truncate(byte_len);
            self.normalize();
        }
    }

    /// Ensure the buffer holds at least `coefficient_count` zero coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the resized buffer cannot be
    /// reserved.
    ///
    /// # Panics
    ///
    /// Panics when the coefficient byte length overflows `usize` or exceeds
    /// the maximum `Vec` buffer length.
    pub fn resize_coefficients(&mut self, coefficient_count: usize) -> Result<(), AllocationError> {
        let byte_len = checked_product(
            "Polynomial::resize_coefficients: coefficient bytes",
            coefficient_count,
            F::BYTES,
        );
        checked_buffer_len(
            "Polynomial::resize_coefficients: coefficient bytes",
            byte_len,
        );
        if byte_len > self.coefficients.len() {
            let additional = byte_len - self.coefficients.len();
            self.coefficients
                .try_reserve_exact(additional)
                .map_err(|_| AllocationError {
                    context: "polynomial coefficients",
                    elements: byte_len,
                    element_size: 1,
                })?;
            self.coefficients.resize(byte_len, 0);
        }
        Ok(())
    }

    /// Heap capacity retained by the coefficient buffer, in bytes.
    #[must_use]
    pub fn retained_capacity_bytes(&self) -> usize {
        self.coefficients.capacity()
    }

    /// Trim trailing zero coefficients, restoring the canonical form.
    pub fn normalize(&mut self) {
        normalize_bytes::<F>(&mut self.coefficients);
    }
}

impl<F: FieldBuffer> Default for Polynomial<F> {
    fn default() -> Self {
        Self::zero()
    }
}

impl<F: FieldBuffer> PartialEq for Polynomial<F> {
    fn eq(&self, other: &Self) -> bool {
        self.coefficients == other.coefficients
    }
}

impl<F: FieldBuffer> Eq for Polynomial<F> {}

impl<F: FieldBuffer> fmt::Debug for Polynomial<F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("Polynomial")
            .field(&self.coefficients().collect::<Vec<_>>())
            .finish()
    }
}

fn normalize_bytes<F: FieldBuffer>(coefficients: &mut Vec<u8>) {
    while !coefficients.is_empty()
        && coefficients[coefficients.len() - F::BYTES..]
            .iter()
            .all(|&byte| byte == 0)
    {
        coefficients.truncate(coefficients.len() - F::BYTES);
    }
}
