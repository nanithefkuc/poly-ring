//! Checked arithmetic and allocation for coefficient-buffer geometry.
//!
//! A representable-size overflow or a `Vec` layout beyond [`MAX_VEC_BYTES`]
//! is a geometry precondition violation: it panics with the offending
//! dimension, before any buffer is reserved or written, in every feature
//! configuration. Allocation refusal for a representable request is the only
//! fallible part of a reservation and travels as [`AllocationError`].

use alloc::vec::Vec;

use crate::error::AllocationError;

/// Largest byte length a `Vec<u8>` can hold on this target.
pub(crate) const MAX_VEC_BYTES: usize = isize::MAX as usize;

/// Multiply two geometry dimensions, panicking on address-space overflow.
///
/// # Panics
///
/// Panics when the product is not representable by `usize`.
pub(crate) fn checked_product(context: &'static str, left: usize, right: usize) -> usize {
    left.checked_mul(right)
        .unwrap_or_else(|| panic!("{context} exceeds the address space"))
}

/// Require a byte length a `Vec<u8>` can actually reserve.
///
/// # Panics
///
/// Panics when the length is beyond [`MAX_VEC_BYTES`]: it is representable in
/// `usize` but cannot be a `Vec` allocation, so it is a geometry violation.
pub(crate) fn checked_buffer_len(context: &'static str, bytes: usize) {
    assert!(
        bytes <= MAX_VEC_BYTES,
        "{context} exceeds the maximum buffer length"
    );
}

/// Check that `elements` values of `T` form a representable `Vec` layout.
///
/// # Panics
///
/// Panics when the element count or its byte length is not representable.
pub(crate) fn checked_capacity<T>(context: &'static str, elements: usize) -> usize {
    let bytes = checked_product(context, elements, core::mem::size_of::<T>());
    checked_buffer_len(context, bytes);
    elements
}

/// Allocate `elements` default-initialized values without aborting on a
/// recoverable reservation failure.
pub(crate) fn try_zeroed<E: Clone + Default>(
    context: &'static str,
    elements: usize,
) -> Result<Vec<E>, AllocationError> {
    checked_capacity::<E>(context, elements);
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| AllocationError {
            context,
            elements,
            element_size: core::mem::size_of::<E>(),
        })?;
    values.resize(elements, E::default());
    Ok(values)
}

/// Panic for a caller-supplied element buffer whose length is not required.
pub(crate) fn require_len(context: &'static str, expected: usize, actual: usize) {
    assert!(
        expected == actual,
        "{context} expects {expected} elements, found {actual}"
    );
}

/// Panic for a caller-supplied byte buffer whose length is not required.
pub(crate) fn require_bytes(context: &'static str, expected: usize, actual: usize) {
    assert!(
        expected == actual,
        "{context} expects {expected} bytes, found {actual}"
    );
}
