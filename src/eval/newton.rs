//! Newton-basis interpolation over arbitrary point sets.
//!
//! The basis `N_i(X) = ∏_{j<i}(X − α_j)` with denominators `N_i(α_i)` is
//! built incrementally in `O(n²)`, and an interpolant is materialized by
//! one discrepancy pass in the same cost. This is the small-`n` default
//! (below [`NEWTON_INTERPOLATION_CROSSOVER`] points); the Lagrange
//! subproduct-tree path in [`super::multipoint`] takes over above it. The
//! two agree exactly and share no code.

use alloc::vec::Vec;

use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};

use crate::error::{AllocationError, ArbitraryDomainError, DuplicatePointError};
use crate::poly::Polynomial;

/// Point count at or below which incremental Newton interpolation wins over
/// the subproduct-tree Lagrange path. Measured; see `BENCHMARKS.md`.
#[allow(dead_code)]
pub const NEWTON_INTERPOLATION_CROSSOVER: usize = 8;

/// A prepared Newton basis and its denominators.
///
/// All parts depend only on the point set, so the basis is built once and
/// reused across every interpolation over the same support.
#[derive(Clone, Debug)]
pub struct NewtonBasis<F: FieldBuffer> {
    points: Vec<Elem<F>>,
    partials: Vec<Polynomial<F>>,
    denominators: Vec<Elem<F>>,
    vanishing: Polynomial<F>,
}

impl<F: FieldBuffer> NewtonBasis<F> {
    /// Build the Newton basis for `points`.
    ///
    /// # Errors
    ///
    /// Returns [`ArbitraryDomainError::DuplicatePoint`] for duplicate
    /// points, and [`ArbitraryDomainError::Allocation`] when a basis buffer
    /// cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics when the support is empty or larger than the field.
    pub fn new(points: &[Elem<F>]) -> Result<Self, ArbitraryDomainError> {
        assert!(
            !points.is_empty(),
            "NewtonBasis::new: interpolation support must be nonzero"
        );
        assert!(
            points.len() as u128 <= F::ORDER,
            "NewtonBasis::new: {} points exceed the field capacity of {} elements",
            points.len(),
            F::ORDER
        );
        let mut partials = Vec::new();
        let mut denominators = Vec::new();
        partials
            .try_reserve_exact(points.len())
            .and_then(|()| denominators.try_reserve_exact(points.len()))
            .map_err(|_| {
                ArbitraryDomainError::Allocation(AllocationError {
                    context: "Newton basis",
                    elements: points.len(),
                    element_size: core::mem::size_of::<Polynomial<F>>(),
                })
            })?;
        let mut current = Polynomial::<F>::one()?;
        for (second, &point) in points.iter().enumerate() {
            let denominator = current.evaluate(point);
            if denominator.is_zero() {
                // A zero denominator means this point repeats an earlier
                // one; recover the indices for the domain error.
                let (first, second) = super::duplicate::find_duplicate::<F>(points)
                    .unwrap_or((second.saturating_sub(1), second));
                return Err(ArbitraryDomainError::DuplicatePoint(DuplicatePointError {
                    first,
                    second,
                }));
            }
            denominators.push(denominator);
            let mut partial = Polynomial::zero();
            partial.assign_packed(current.as_packed())?;
            partials.push(partial);
            current = current.multiply_x_plus(point.neg())?;
        }
        let mut inv_scratch = Vec::new();
        inv_scratch.try_reserve_exact(points.len()).map_err(|_| {
            ArbitraryDomainError::Allocation(AllocationError {
                context: "Newton batch inversion",
                elements: points.len(),
                element_size: core::mem::size_of::<Elem<F>>(),
            })
        })?;
        inv_scratch.resize(points.len(), Elem::<F>::ZERO);
        fgf::ops::batch_invert_assign_scratch::<F>(&mut denominators, &mut inv_scratch);
        Ok(Self {
            points: points.to_vec(),
            partials,
            denominators,
            vanishing: current,
        })
    }

    /// The support points in basis order.
    #[must_use]
    pub fn points(&self) -> &[Elem<F>] {
        &self.points
    }

    /// The vanishing polynomial `∏(X − α_i)` over the support.
    #[must_use]
    pub fn vanishing(&self) -> &Polynomial<F> {
        &self.vanishing
    }

    /// The stored partial products `N_i`, low to high.
    #[must_use]
    pub fn partials(&self) -> &[Polynomial<F>] {
        &self.partials
    }

    /// Number of support points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.partials.len()
    }

    /// Whether the support is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.partials.is_empty()
    }

    /// Write the interpolant through `values` into `output`, reusing its
    /// buffer.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when an intermediate buffer cannot be
    /// reserved.
    ///
    /// # Panics
    ///
    /// Panics when `values` does not match the support length; `output` is
    /// untouched.
    pub fn interpolate_into(
        &self,
        values: &[Elem<F>],
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        crate::geometry::require_len(
            "NewtonBasis::interpolate_into: values",
            self.len(),
            values.len(),
        );
        output.set_zero();
        for (((value, point), denominator), partial) in values
            .iter()
            .copied()
            .zip(&self.points)
            .zip(&self.denominators)
            .zip(&self.partials)
        {
            let discrepancy = value.sub(output.evaluate(*point));
            let coefficient = discrepancy.mul(*denominator);
            output.add_scaled_assign(coefficient, partial)?;
        }
        Ok(())
    }
}

/// Interpolate the minimal-degree polynomial through the point/value pairs
/// by incremental Newton differences.
///
/// # Errors
///
/// Returns [`ArbitraryDomainError`] for duplicate points or an over-capacity
/// support.
///
/// # Panics
///
/// Panics for mismatched lengths or an empty support.
pub fn interpolate_newton<F: FieldBuffer>(
    points: &[Elem<F>],
    values: &[Elem<F>],
) -> Result<Polynomial<F>, ArbitraryDomainError> {
    let mut output = Polynomial::zero();
    interpolate_newton_into(&mut output, points, values)?;
    Ok(output)
}

/// Caller-owned reusable storage for incremental Newton interpolation.
///
/// Two alternating basis polynomials maintain `∏_{j<i}(X − α_j)` without
/// storing `O(n²)` partial polynomials; after warm-up (or [`Self::new`] for up
/// to `max_points` points) repeated [`interpolate_newton_scratch`] calls perform
/// zero steady-state heap allocations.
#[derive(Clone, Debug)]
pub struct NewtonScratch<F: FieldBuffer> {
    basis: Polynomial<F>,
    next_basis: Polynomial<F>,
    denominators: Vec<Elem<F>>,
    inv_scratch: Vec<Elem<F>>,
}

impl<F: FieldBuffer> NewtonScratch<F> {
    /// Construct reusable Newton scratch pre-reserved for up to
    /// `max_points` interpolation nodes.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the backing polynomial buffers cannot
    /// be reserved.
    ///
    /// # Panics
    ///
    /// Panics when `max_points + 1` or its byte size overflows `usize`.
    pub fn new(max_points: usize) -> Result<Self, AllocationError> {
        let mut basis = Polynomial::zero();
        let mut next_basis = Polynomial::zero();
        let mut denominators = Vec::new();
        let mut inv_scratch = Vec::new();
        if max_points != 0 {
            let capacity = max_points.checked_add(1).unwrap_or_else(|| {
                panic!("NewtonScratch::new: point count exceeds the address space")
            });
            basis.resize_coefficients(capacity)?;
            basis.set_zero();
            next_basis.resize_coefficients(capacity)?;
            next_basis.set_zero();
            denominators
                .try_reserve_exact(max_points)
                .and_then(|()| inv_scratch.try_reserve_exact(max_points))
                .map_err(|_| AllocationError {
                    context: "Newton batch inversion",
                    elements: max_points,
                    element_size: core::mem::size_of::<Elem<F>>(),
                })?;
        }
        Ok(Self {
            basis,
            next_basis,
            denominators,
            inv_scratch,
        })
    }
}

impl<F: FieldBuffer> Default for NewtonScratch<F> {
    fn default() -> Self {
        Self {
            basis: Polynomial::zero(),
            next_basis: Polynomial::zero(),
            denominators: Vec::new(),
            inv_scratch: Vec::new(),
        }
    }
}

/// Write the Newton interpolant through the pairs into `output`.
///
/// # Errors
///
/// Returns [`ArbitraryDomainError`] for duplicate points or an over-capacity
/// support.
///
/// # Panics
///
/// Panics for mismatched lengths or an empty support.
pub fn interpolate_newton_into<F: FieldBuffer>(
    output: &mut Polynomial<F>,
    points: &[Elem<F>],
    values: &[Elem<F>],
) -> Result<(), ArbitraryDomainError> {
    let basis = NewtonBasis::new(points)?;
    basis.interpolate_into(values, output)?;
    Ok(())
}

/// Write the Newton interpolant through `(points, values)` into `output`,
/// reusing `scratch` with zero steady-state heap allocations.
///
/// # Errors
///
/// Returns [`ArbitraryDomainError::DuplicatePoint`] when `points` contains a
/// repeated point, leaving `output` untouched, or
/// [`ArbitraryDomainError::Allocation`] when a supporting buffer cannot be
/// reserved.
///
/// # Panics
///
/// Panics when `points` is empty, `points.len()` exceeds the field capacity,
/// or `values.len() != points.len()`.
pub fn interpolate_newton_scratch<F: FieldBuffer>(
    output: &mut Polynomial<F>,
    points: &[Elem<F>],
    values: &[Elem<F>],
    scratch: &mut NewtonScratch<F>,
) -> Result<(), ArbitraryDomainError> {
    assert!(
        !points.is_empty(),
        "interpolate_newton_scratch: interpolation support must be nonzero"
    );
    assert!(
        points.len() as u128 <= F::ORDER,
        "interpolate_newton_scratch: {} points exceed the field capacity of {} elements",
        points.len(),
        F::ORDER
    );
    crate::geometry::require_len(
        "interpolate_newton_scratch: values",
        points.len(),
        values.len(),
    );
    if let Some((first, second)) = super::duplicate::find_duplicate::<F>(points) {
        return Err(ArbitraryDomainError::DuplicatePoint(DuplicatePointError {
            first,
            second,
        }));
    }

    let count = points.len();
    if scratch.denominators.capacity() < count {
        scratch
            .denominators
            .try_reserve_exact(count - scratch.denominators.len())
            .map_err(|_| AllocationError {
                context: "Newton batch inversion",
                elements: count,
                element_size: core::mem::size_of::<Elem<F>>(),
            })?;
    }
    if scratch.inv_scratch.capacity() < count {
        scratch
            .inv_scratch
            .try_reserve_exact(count - scratch.inv_scratch.len())
            .map_err(|_| AllocationError {
                context: "Newton batch inversion",
                elements: count,
                element_size: core::mem::size_of::<Elem<F>>(),
            })?;
    }
    scratch.denominators.clear();
    for (index, &point) in points.iter().enumerate() {
        let mut denominator = Elem::<F>::ONE;
        for &earlier in &points[..index] {
            denominator = denominator.mul(point.sub(earlier));
        }
        scratch.denominators.push(denominator);
    }
    scratch.inv_scratch.resize(count, Elem::<F>::ZERO);
    fgf::ops::batch_invert_assign_scratch::<F>(
        &mut scratch.denominators[..count],
        &mut scratch.inv_scratch[..count],
    );

    output.set_zero();
    scratch.basis.set_zero();
    scratch.basis.set_coefficient(0, Elem::<F>::ONE)?;
    for (index, (&point, &value)) in points.iter().zip(values).enumerate() {
        let denominator_inv = scratch.denominators[index];
        debug_assert!(!denominator_inv.is_zero());
        let discrepancy = value.sub(output.evaluate(point));
        let coefficient = discrepancy.mul(denominator_inv);
        output.add_scaled_assign(coefficient, &scratch.basis)?;
        if index + 1 < count {
            scratch.next_basis.set_zero();
            scratch
                .next_basis
                .add_scaled_shifted_assign(Elem::<F>::ONE, &scratch.basis, 1)?;
            scratch
                .next_basis
                .add_scaled_assign(point.neg(), &scratch.basis)?;
            core::mem::swap(&mut scratch.basis, &mut scratch.next_basis);
        }
    }
    Ok(())
}
