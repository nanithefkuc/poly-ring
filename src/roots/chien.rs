//! Classical Chien search: root-finding by domain scan.
//!
//! The locator `Λ(x) = Σ_j c_j x^j` is evaluated at every element of the
//! field by an incremental update: stepping the evaluation point
//! `γ^i → γ^(i+1)` multiplies the `j`-th running term by `γ^j`, so each
//! successive evaluation costs one packed elementwise multiply plus a byte
//! fold rather than a fresh Horner chain. This is the cheap path for the
//! small locators of bounded-distance decoding; the equal-degree route in
//! [`super::equal_degree`] wins for larger-degree factor extraction, and
//! [`crate::cost::select_base_roots`] picks between them. Both backends
//! produce the same root set in the same canonical order.

use alloc::vec::Vec;

use fgf::binary::BinaryField;
use fgf::ops;
use fgf::{Elem, FieldBuffer, FieldElem};

use crate::error::{ConfigError, RootError};
use crate::poly::Polynomial;

use super::BaseFieldRoots;

/// Caller-owned reusable storage for the Chien scan.
///
/// The running term vector and the fixed per-lane step factors are drawn from
/// these buffers, so a warmed scan over a changed locator performs no heap
/// allocation.
#[derive(Debug)]
pub struct ChienScratch<F: FieldBuffer> {
    state: Vec<u8>,
    step: Vec<u8>,
    fold: Vec<u8>,
    field: core::marker::PhantomData<F>,
}

impl<F: FieldBuffer> ChienScratch<F> {
    /// Construct empty reusable Chien scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Vec::new(),
            step: Vec::new(),
            fold: Vec::new(),
            field: core::marker::PhantomData,
        }
    }
}

impl<F: FieldBuffer> Default for ChienScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Return every distinct root in the polynomial's coefficient field by the
/// Chien scan.
///
/// # Errors
///
/// Returns [`RootError`] when storage cannot be reserved.
///
/// # Examples
///
/// A binary field with a selected generator admits the scan:
///
/// ```
/// use fgf::binary::Rijndael16;
/// use fgf::extension::Extension;
/// use fgf::{Elem, FieldElem, FiniteField};
/// use poly_ring::{Polynomial, chien_roots};
///
/// type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
/// let polynomial = Polynomial::<Gf16>::from_coefficients(&[
///     Elem::<Gf16>::ONE,
///     Elem::<Gf16>::ONE,
/// ])
/// .unwrap();
/// let roots = chien_roots(&polynomial).unwrap();
/// assert!(roots.as_slice().is_some());
/// ```
///
/// A prime field does not:
///
/// ```compile_fail
/// use fgf::prime::Mersenne31;
/// use poly_ring::{Polynomial, chien_roots};
///
/// // Chien search over Mersenne31 must not compile: the scan walks a binary
/// // field and requires BinaryField on top of FieldBuffer + HasGenerator.
/// let polynomial = Polynomial::<Mersenne31>::one().unwrap();
/// let _ = chien_roots(&polynomial);
/// ```
pub fn chien_roots<F: BinaryField + FieldBuffer + fgf::HasGenerator>(
    polynomial: &Polynomial<F>,
) -> Result<BaseFieldRoots<Elem<F>>, RootError> {
    let mut scratch = ChienScratch::new();
    let mut roots = Vec::new();
    if chien_roots_into(&mut roots, polynomial, &mut scratch)? {
        Ok(BaseFieldRoots::All)
    } else {
        Ok(BaseFieldRoots::Finite(roots))
    }
}

/// Write every distinct root of `polynomial` into `roots`, reusing
/// `scratch`. Returns `true` when every field element is a root (the zero
/// polynomial); otherwise `roots` holds the root set in the canonical
/// element-index order ([`fgf::FieldElem::to_index`]) — the same frozen order
/// [`crate::base_field_roots`] produces, so the two
/// backends are drop-in substitutes.
///
/// The scan visits all `|F|` elements, so it is intended for small fields
/// and short locators; [`crate::cost::select_base_roots`] encodes the
/// measured crossover against the equal-degree backend.
///
/// # Errors
///
/// Returns [`RootError`] when storage cannot be reserved.
pub fn chien_roots_into<F: BinaryField + FieldBuffer + fgf::HasGenerator>(
    roots: &mut Vec<Elem<F>>,
    polynomial: &Polynomial<F>,
    scratch: &mut ChienScratch<F>,
) -> Result<bool, RootError> {
    roots.clear();
    let coefficient_count = polynomial.coefficient_count();
    if coefficient_count == 0 {
        return Ok(true);
    }
    if coefficient_count == 1 {
        return Ok(false);
    }

    let degree = coefficient_count - 1;
    let capacity = degree.min(usize::try_from(F::ORDER).unwrap_or(usize::MAX));
    if roots.capacity() < capacity {
        roots
            .try_reserve(capacity - roots.capacity())
            .map_err(|_| ConfigError::AllocationFailed {
                context: "Chien roots",
                elements: capacity,
                element_size: core::mem::size_of::<Elem<F>>(),
            })?;
    }

    // Point zero is a root exactly when the constant term vanishes.
    if polynomial.coefficient(0).is_zero() {
        roots.push(Elem::<F>::ZERO);
    }

    let byte_len = coefficient_count * F::BYTES;
    ensure_len(&mut scratch.state, byte_len, "Chien state")?;
    ensure_len(&mut scratch.step, byte_len, "Chien steps")?;
    ensure_len(&mut scratch.fold, F::BYTES, "Chien fold")?;
    scratch.state[..byte_len].copy_from_slice(&polynomial.as_packed()[..byte_len]);
    for lane in 0..coefficient_count {
        let factor = Elem::<F>::GENERATOR.pow(lane as u128);
        let start = lane * F::BYTES;
        F::encode(&mut scratch.step[start..start + F::BYTES], factor);
    }

    // `state_j = c_j * point^j` for point = 1 = γ^0 initially; each
    // iteration evaluates the current point, then multiplies lane j by γ^j.
    let mut point = Elem::<F>::ONE;
    let nonzero_points = F::ORDER - 1;
    for _ in 0..nonzero_points {
        if packed_xor_sum_is_zero(&scratch.state[..byte_len], &mut scratch.fold[..F::BYTES]) {
            roots.push(point);
        }
        point = point.mul(Elem::<F>::GENERATOR);
        ops::mul_elementwise_assign::<F>(&mut scratch.state[..byte_len], &scratch.step[..byte_len]);
    }

    roots.sort_by_key(|root| root.to_index());
    roots.dedup();
    debug_assert!(roots.len() <= degree);
    Ok(false)
}

/// Whether the XOR sum of the packed field elements is zero.
///
/// Field addition is bytewise XOR, so the evaluation at the current point —
/// the sum of the running terms — is the bytewise fold of the buffer; the
/// point is a root exactly when that fold is zero. The fold buffer is
/// caller-owned scratch sized by the field's own lane width, so no maximum
/// element width is assumed.
fn packed_xor_sum_is_zero(bytes: &[u8], fold: &mut [u8]) -> bool {
    fold.fill(0);
    for element in bytes.chunks_exact(fold.len()) {
        for (accumulator, byte) in fold.iter_mut().zip(element) {
            *accumulator ^= byte;
        }
    }
    fold.iter().all(|byte| *byte == 0)
}

fn ensure_len(
    values: &mut Vec<u8>,
    required: usize,
    context: &'static str,
) -> Result<(), RootError> {
    if required > values.len() {
        values
            .try_reserve_exact(required - values.len())
            .map_err(|_| ConfigError::AllocationFailed {
                context,
                elements: required,
                element_size: 1,
            })?;
        values.resize(required, 0);
    }
    Ok(())
}
