//! Checked arithmetic and allocation for coefficient-buffer geometry.

use alloc::vec::Vec;

use crate::error::ConfigError;

/// Largest byte length a `Vec<u8>` can hold on this target.
#[cfg(feature = "fft")]
pub(crate) const MAX_VEC_BYTES: usize = isize::MAX as usize;

/// Multiply two geometry dimensions, reporting an address-space overflow.
pub(crate) fn checked_product(
    context: &'static str,
    left: usize,
    right: usize,
) -> Result<usize, ConfigError> {
    left.checked_mul(right)
        .ok_or(ConfigError::GeometryOverflow { context })
}

/// Require a byte length a `Vec<u8>` can actually reserve.
///
/// A length beyond [`MAX_VEC_BYTES`] is representable in `usize` but cannot
/// be a `Vec` allocation, so it is an allocation failure rather than an
/// arithmetic overflow.
#[cfg(feature = "fft")]
pub(crate) fn checked_buffer_len(context: &'static str, bytes: usize) -> Result<(), ConfigError> {
    if bytes > MAX_VEC_BYTES {
        return Err(ConfigError::AllocationFailed {
            context,
            elements: bytes,
            element_size: 1,
        });
    }
    Ok(())
}

/// Allocate `elements` default-initialized values without aborting on a
/// recoverable capacity or reservation failure.
pub(crate) fn try_zeroed<E: Clone + Default>(
    context: &'static str,
    elements: usize,
) -> Result<Vec<E>, ConfigError> {
    checked_product(context, elements, core::mem::size_of::<E>())?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| ConfigError::AllocationFailed {
            context,
            elements,
            element_size: core::mem::size_of::<E>(),
        })?;
    values.resize(elements, E::default());
    Ok(values)
}
