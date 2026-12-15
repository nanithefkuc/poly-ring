//! Validated arbitrary, additive-subspace, and affine-coset domains.
//!
//! One [`EvaluationDomain<F: FieldBuffer>`] type exists in every feature set,
//! with one bound. Arbitrary-point domains accept any `FieldBuffer` field.
//! Subspace and coset domains combine basis elements with the
//! characteristic-two addition, so their constructors exist only for
//! `BinaryField + FieldBuffer` fields; a non-binary field is rejected at
//! compile time rather than at construction.
//!
//! The `fft` feature selects the structured fast path: with it, a subspace or
//! coset domain carries a `butterfly-fft` plan and evaluates through the
//! transform, the constructors reject sizes beyond the field's plan cap, and
//! `transform_plan()` exposes the plan; without it, the same constructors
//! enumerate the identical points (transform index order — a frozen wire
//! property) and every operation runs the arbitrary-point paths over them.

use alloc::vec::Vec;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::bits::{BitMatrix, Ple, PleScratch};

#[cfg(feature = "fft")]
use alloc::boxed::Box;
#[cfg(feature = "fft")]
use core::any::Any;
#[cfg(feature = "fft")]
use core::panic::AssertUnwindSafe;

#[cfg(feature = "fft")]
use butterfly_fft::transform::TransformPlan;

use crate::error::{
    AllocationError, ArbitraryDomainError, DependentBasisError, DuplicatePointError,
    SubspaceDomainError,
};
use crate::eval::multipoint::{MultipointScratch, PreparedArbitrary};
#[cfg(feature = "fft")]
use crate::eval::transform::TransformScratch;
use crate::poly::Polynomial;

/// Evaluation implementation selected by a validated domain.
///
/// Unstable: reachable only through `internals`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluationBackend {
    /// Scalar Horner evaluation at arbitrary points.
    Horner,
    /// Subproduct-tree evaluation at arbitrary points.
    SubproductTree,
    /// butterfly-fft evaluation over an additive subspace.
    ButterflyFftAdditive,
    /// butterfly-fft evaluation over an affine coset.
    ButterflyFftAffineCoset,
}

/// Type-erased structured execution for one subspace or coset domain.
///
/// The public domain is bounded by `FieldBuffer`, while the concrete plan
/// requires `BinaryField`; erasing through this private trait keeps
/// `EvaluationDomain<F>` well formed for prime fields without exposing the
/// plan's bound. The supertraits preserve the domain's `Send`, `Sync`, and
/// `Debug` contract.
#[cfg(feature = "fft")]
trait StructuredPlan<F: FieldBuffer>: core::fmt::Debug + Send + Sync {
    /// Write the transform evaluations for `affine` into `values`.
    fn evaluate_into(
        &self,
        affine: bool,
        values: &mut Vec<Elem<F>>,
        polynomial: &Polynomial<F>,
        scratch: &mut TransformScratch,
    ) -> Result<(), AllocationError>;

    /// Write the transform interpolant into `output`.
    fn interpolate_into(
        &self,
        output: &mut Polynomial<F>,
        values: &[Elem<F>],
        scratch: &mut TransformScratch,
    ) -> Result<(), AllocationError>;

    /// Clone the plan behind the same erased interface.
    fn clone_box(&self) -> Box<dyn StructuredPlan<F>>;

    /// Downcast target for `EvaluationDomain::transform_plan`.
    fn as_any(&self) -> &dyn Any;

    /// Monic vanishing polynomial `∏(X − α_i)` over the structured domain.
    fn vanishing_polynomial(&self) -> Result<Polynomial<F>, AllocationError>;
}

#[cfg(feature = "fft")]
impl<F: BinaryField + FieldBuffer> StructuredPlan<F> for TransformPlan<F> {
    fn evaluate_into(
        &self,
        affine: bool,
        values: &mut Vec<Elem<F>>,
        polynomial: &Polynomial<F>,
        scratch: &mut TransformScratch,
    ) -> Result<(), AllocationError> {
        if affine {
            crate::eval::transform::evaluate_coset_into(values, polynomial, self, scratch)
        } else {
            crate::eval::transform::evaluate_subspace_into(values, polynomial, self, scratch)
        }
    }

    fn interpolate_into(
        &self,
        output: &mut Polynomial<F>,
        values: &[Elem<F>],
        scratch: &mut TransformScratch,
    ) -> Result<(), AllocationError> {
        crate::eval::transform::interpolate_subspace_into(output, self, values, scratch)
    }

    fn clone_box(&self) -> Box<dyn StructuredPlan<F>> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn vanishing_polynomial(&self) -> Result<Polynomial<F>, AllocationError> {
        Polynomial::<F>::from_coefficients(&self.vanishing_polynomial())
    }
}

/// The execution state of a subspace or coset domain under `fft`.
///
/// The plan is immutable after construction: no method exposes it mutably,
/// so an unwinding caller cannot observe or leave a partially mutated plan.
/// That invariance is what `AssertUnwindSafe` records here.
#[cfg(feature = "fft")]
struct Structured<F: FieldBuffer> {
    affine: bool,
    plan: AssertUnwindSafe<Box<dyn StructuredPlan<F>>>,
}

#[cfg(feature = "fft")]
impl<F: FieldBuffer> Structured<F> {
    #[allow(dead_code)]
    fn backend(&self, _points: usize) -> EvaluationBackend {
        if self.affine {
            EvaluationBackend::ButterflyFftAffineCoset
        } else {
            EvaluationBackend::ButterflyFftAdditive
        }
    }

    fn evaluate_into(
        &self,
        polynomial: &Polynomial<F>,
        scratch: &mut DomainScratch<F>,
        values: &mut Vec<Elem<F>>,
    ) -> Result<(), AllocationError> {
        self.plan
            .0
            .evaluate_into(self.affine, values, polynomial, &mut scratch.transform)
    }

    fn interpolate_into(
        &self,
        values: &[Elem<F>],
        scratch: &mut DomainScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        self.plan
            .0
            .interpolate_into(output, values, &mut scratch.transform)
    }

    fn vanishing_polynomial(&self) -> Result<Polynomial<F>, AllocationError> {
        self.plan.0.vanishing_polynomial()
    }
}

#[cfg(feature = "fft")]
impl<F: FieldBuffer> Clone for Structured<F> {
    fn clone(&self) -> Self {
        Self {
            affine: self.affine,
            plan: AssertUnwindSafe(self.plan.0.clone_box()),
        }
    }
}

#[cfg(feature = "fft")]
impl<F: FieldBuffer> core::fmt::Debug for Structured<F> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Structured")
            .field("affine", &self.affine)
            .field("plan", &self.plan.0)
            .finish()
    }
}

#[cfg(feature = "fft")]
#[derive(Clone, Debug)]
enum DomainKind<F: FieldBuffer> {
    Arbitrary(PreparedArbitrary<F>),
    Structured(Structured<F>),
}

#[cfg(not(feature = "fft"))]
#[derive(Clone, Debug)]
enum DomainKind<F: FieldBuffer> {
    Arbitrary(PreparedArbitrary<F>),
}

/// Build the domain kind for arbitrary points.
fn arbitrary_kind<F: FieldBuffer>(points: &[Elem<F>]) -> Result<DomainKind<F>, AllocationError> {
    Ok(DomainKind::Arbitrary(PreparedArbitrary::build(points)?))
}

#[cfg(feature = "fft")]
impl<F: FieldBuffer> DomainKind<F> {
    #[allow(dead_code)]
    fn backend(&self, points: usize) -> EvaluationBackend {
        match self {
            Self::Arbitrary(_) => arbitrary_backend(points),
            Self::Structured(structured) => structured.backend(points),
        }
    }

    fn evaluate_into(
        &self,
        polynomial: &Polynomial<F>,
        points: &[Elem<F>],
        scratch: &mut DomainScratch<F>,
        values: &mut Vec<Elem<F>>,
    ) -> Result<(), AllocationError> {
        match self {
            Self::Arbitrary(prepared) => {
                prepared.evaluate_into(polynomial, points, &mut scratch.multipoint, values)
            }
            Self::Structured(structured) => structured.evaluate_into(polynomial, scratch, values),
        }
    }

    fn interpolate_into(
        &self,
        values: &[Elem<F>],
        _points: &[Elem<F>],
        scratch: &mut DomainScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        match self {
            Self::Arbitrary(prepared) => {
                prepared.interpolate_into(values, &mut scratch.multipoint, output)
            }
            Self::Structured(structured) => structured.interpolate_into(values, scratch, output),
        }
    }

    fn vanishing_polynomial(&self) -> Result<Polynomial<F>, AllocationError> {
        match self {
            Self::Arbitrary(prepared) => prepared.vanishing_polynomial(),
            Self::Structured(structured) => structured.vanishing_polynomial(),
        }
    }
}

#[cfg(not(feature = "fft"))]
impl<F: FieldBuffer> DomainKind<F> {
    #[allow(dead_code)]
    fn backend(&self, points: usize) -> EvaluationBackend {
        match self {
            Self::Arbitrary(_) => arbitrary_backend(points),
        }
    }

    fn evaluate_into(
        &self,
        polynomial: &Polynomial<F>,
        points: &[Elem<F>],
        scratch: &mut DomainScratch<F>,
        values: &mut Vec<Elem<F>>,
    ) -> Result<(), AllocationError> {
        match self {
            Self::Arbitrary(prepared) => {
                prepared.evaluate_into(polynomial, points, &mut scratch.multipoint, values)
            }
        }
    }

    fn interpolate_into(
        &self,
        values: &[Elem<F>],
        _points: &[Elem<F>],
        scratch: &mut DomainScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        match self {
            Self::Arbitrary(prepared) => {
                prepared.interpolate_into(values, &mut scratch.multipoint, output)
            }
        }
    }

    fn vanishing_polynomial(&self) -> Result<Polynomial<F>, AllocationError> {
        match self {
            Self::Arbitrary(prepared) => prepared.vanishing_polynomial(),
        }
    }
}

/// Distinct evaluation points with an optional butterfly-fft execution plan.
///
/// The type and its `FieldBuffer` bound are identical in every feature set.
/// With the `fft` feature a subspace or coset domain carries a
/// `butterfly-fft` plan; without it, every operation runs the
/// arbitrary-point paths over the enumerated points.
#[derive(Clone, Debug)]
pub struct EvaluationDomain<F: FieldBuffer> {
    points: Vec<Elem<F>>,
    kind: DomainKind<F>,
}

impl<F: FieldBuffer> EvaluationDomain<F> {
    /// Construct a domain from arbitrary distinct points.
    ///
    /// # Errors
    ///
    /// Returns [`ArbitraryDomainError::DuplicatePoint`] for duplicate
    /// points.
    ///
    /// # Panics
    ///
    /// Panics when the support is empty or larger than the field.
    pub fn arbitrary(points: Vec<Elem<F>>) -> Result<Self, ArbitraryDomainError> {
        validate_points::<F>(&points)?;
        let kind = arbitrary_kind::<F>(&points)?;
        Ok(Self { points, kind })
    }

    /// Evaluation points in transform order.
    #[must_use]
    pub fn points(&self) -> &[Elem<F>] {
        &self.points
    }

    /// Number of evaluation points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the domain contains no points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Evaluate `polynomial` at every point of the domain.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when a supporting buffer cannot be
    /// reserved.
    pub fn evaluate(
        &self,
        polynomial: &Polynomial<F>,
        scratch: &mut DomainScratch<F>,
    ) -> Result<Vec<Elem<F>>, AllocationError> {
        let mut values = Vec::new();
        self.evaluate_into(polynomial, scratch, &mut values)?;
        Ok(values)
    }

    /// Interpolate the minimal-degree polynomial through this domain's
    /// points and `values`.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when a supporting buffer cannot be
    /// reserved.
    ///
    /// # Panics
    ///
    /// Panics when `values` does not match the domain length.
    pub fn interpolate(
        &self,
        values: &[Elem<F>],
        scratch: &mut DomainScratch<F>,
    ) -> Result<Polynomial<F>, AllocationError> {
        let mut output = Polynomial::zero();
        self.interpolate_into(values, scratch, &mut output)?;
        Ok(output)
    }

    /// Write the evaluations at every point into `values`.
    ///
    /// Dispatches on the domain kind: transform paths for subspace and
    /// coset domains, Horner or the subproduct tree for arbitrary ones.
    /// Every backend produces the values in point order.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when a supporting buffer cannot be
    /// reserved.
    pub fn evaluate_into(
        &self,
        polynomial: &Polynomial<F>,
        scratch: &mut DomainScratch<F>,
        values: &mut Vec<Elem<F>>,
    ) -> Result<(), AllocationError> {
        self.kind
            .evaluate_into(polynomial, &self.points, scratch, values)
    }

    /// Write the interpolant through this domain's points and `values` into
    /// `output`.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when a supporting buffer cannot be
    /// reserved.
    ///
    /// # Panics
    ///
    /// Panics when `values` does not match the domain length.
    pub fn interpolate_into(
        &self,
        values: &[Elem<F>],
        scratch: &mut DomainScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), AllocationError> {
        self.kind
            .interpolate_into(values, &self.points, scratch, output)
    }

    /// Monic vanishing polynomial `∏(X − α_i)` over this domain's points.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the polynomial buffer cannot be
    /// reserved.
    pub fn vanishing_polynomial(&self) -> Result<Polynomial<F>, AllocationError> {
        self.kind.vanishing_polynomial()
    }
}

impl<F: BinaryField + FieldBuffer> EvaluationDomain<F> {
    /// Construct the default bit-basis additive subspace of `size` points.
    ///
    /// Under the default basis, point `i` is the field element whose stable
    /// representation holds the value `i`.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the point buffer cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics when `size` is zero, not a power of two, exceeds the field, or
    /// — when the `fft` feature is enabled — exceeds the field's plan cap.
    ///
    /// # Examples
    ///
    /// A binary field admits an additive subspace:
    ///
    /// ```
    /// use fgf::binary::Rijndael16;
    /// use fgf::extension::Extension;
    /// use fgf::FiniteField;
    /// use poly_ring::eval::EvaluationDomain;
    ///
    /// type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
    /// let domain = EvaluationDomain::<Gf16>::additive_subspace(8).unwrap();
    /// assert_eq!(domain.len(), 8);
    /// ```
    ///
    /// A prime field does not:
    ///
    /// ```compile_fail
    /// use fgf::prime::Goldilocks;
    /// use poly_ring::eval::EvaluationDomain;
    ///
    /// // A Goldilocks additive subspace must not compile: the geometry is
    /// // characteristic-two addition, so the constructor requires BinaryField.
    /// let _ = EvaluationDomain::<Goldilocks>::additive_subspace(8);
    /// ```
    pub fn additive_subspace(size: usize) -> Result<Self, AllocationError> {
        let operation = "EvaluationDomain::additive_subspace";
        let log_size = validate_subspace_size::<F>(operation, size);
        let basis = default_bit_basis::<F>(log_size);
        check_transform_cap::<F>(operation, size);
        let points = enumerate_subspace::<F>(&basis, size)?;
        let kind = structured_kind::<F>(size, &basis, Elem::<F>::ZERO, false, &points)?;
        Ok(Self { points, kind })
    }

    /// Construct an additive subspace from an explicit ordered basis prefix.
    ///
    /// Point `i` of the domain is the XOR of `basis[j]` over the set bits
    /// `j` of `i` — the order the `butterfly-fft` plan produces.
    ///
    /// # Errors
    ///
    /// Returns [`SubspaceDomainError::DependentBasis`] when the supplied
    /// basis elements are GF(2)-dependent, and
    /// [`SubspaceDomainError::Allocation`] when the point buffer cannot be
    /// reserved.
    ///
    /// # Panics
    ///
    /// Panics when `size` is zero, not a power of two, exceeds the field or
    /// — when the `fft` feature is enabled — the field's plan cap, and when
    /// the basis prefix is shorter than `log2(size)`. Also panics if
    /// `butterfly-fft` rejects a basis that this crate's independence check
    /// accepted.
    ///
    /// # Allocation
    ///
    /// The basis independence check is GF(2) elimination through `gfm`,
    /// whose working buffers are allocated without a fallible path:
    /// allocation failure aborts.
    pub fn additive_subspace_with_basis(
        size: usize,
        basis: &[Elem<F>],
    ) -> Result<Self, SubspaceDomainError> {
        let operation = "EvaluationDomain::additive_subspace_with_basis";
        validate_basis::<F>(operation, size, basis)?;
        check_transform_cap::<F>(operation, size);
        let points = enumerate_subspace::<F>(basis, size)?;
        let kind = structured_kind::<F>(size, basis, Elem::<F>::ZERO, false, &points)?;
        Ok(Self { points, kind })
    }

    /// Construct a default bit-basis affine coset `shift + V`.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when the point buffer cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics when `size` is zero, not a power of two, exceeds the field, or
    /// — when the `fft` feature is enabled — exceeds the field's plan cap.
    pub fn affine_coset(size: usize, shift: Elem<F>) -> Result<Self, AllocationError> {
        let operation = "EvaluationDomain::affine_coset";
        let log_size = validate_subspace_size::<F>(operation, size);
        let basis = default_bit_basis::<F>(log_size);
        check_transform_cap::<F>(operation, size);
        let mut points = enumerate_subspace::<F>(&basis, size)?;
        for point in &mut points {
            *point = fgf::FieldElem::add(shift, *point);
        }
        let kind = structured_kind::<F>(size, &basis, shift, true, &points)?;
        Ok(Self { points, kind })
    }

    /// Construct an affine coset `shift + span(basis[..log_size(size)])`
    /// from an explicit ordered basis prefix.
    ///
    /// # Errors
    ///
    /// Returns [`SubspaceDomainError::DependentBasis`] when the supplied
    /// basis elements are GF(2)-dependent, and
    /// [`SubspaceDomainError::Allocation`] when the point buffer cannot be
    /// reserved.
    ///
    /// # Panics
    ///
    /// Panics when `size` is zero, not a power of two, exceeds the field or
    /// its plan cap, and when the basis prefix is shorter than
    /// `log2(size)`. Also panics if `butterfly-fft` rejects a basis that
    /// this crate's independence check accepted.
    ///
    /// # Allocation
    ///
    /// The basis independence check is GF(2) elimination through `gfm`,
    /// whose working buffers are allocated without a fallible path:
    /// allocation failure aborts.
    pub fn affine_coset_with_basis(
        size: usize,
        basis: &[Elem<F>],
        shift: Elem<F>,
    ) -> Result<Self, SubspaceDomainError> {
        let operation = "EvaluationDomain::affine_coset_with_basis";
        validate_basis::<F>(operation, size, basis)?;
        check_transform_cap::<F>(operation, size);
        let mut points = enumerate_subspace::<F>(basis, size)?;
        for point in &mut points {
            *point = fgf::FieldElem::add(shift, *point);
        }
        let kind = structured_kind::<F>(size, basis, shift, true, &points)?;
        Ok(Self { points, kind })
    }
}

#[cfg(feature = "fft")]
impl<F: BinaryField + FieldBuffer> EvaluationDomain<F> {
    /// The butterfly-fft plan for subspace and coset domains.
    #[must_use]
    pub fn transform_plan(&self) -> Option<&TransformPlan<F>> {
        match &self.kind {
            DomainKind::Arbitrary(_) => None,
            DomainKind::Structured(structured) => structured
                .plan
                .0
                .as_any()
                .downcast_ref::<TransformPlan<F>>(),
        }
    }
}

/// Caller-owned reusable storage for domain evaluation and interpolation.
#[derive(Debug)]
pub struct DomainScratch<F: FieldBuffer> {
    multipoint: MultipointScratch<F>,
    #[cfg(feature = "fft")]
    transform: TransformScratch,
}

impl<F: FieldBuffer> DomainScratch<F> {
    /// Construct empty reusable domain scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            multipoint: MultipointScratch::new(),
            #[cfg(feature = "fft")]
            transform: TransformScratch::new(),
        }
    }
}

impl<F: FieldBuffer> Default for DomainScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Evaluation backend selected by `domain` and build configuration.
///
/// Unstable: this reports measured routing, not an execution contract, and
/// is reachable only through `internals`.
#[allow(dead_code)]
#[must_use]
pub fn evaluation_backend<F: FieldBuffer>(domain: &EvaluationDomain<F>) -> EvaluationBackend {
    domain.kind.backend(domain.points.len())
}

#[allow(dead_code)]
fn arbitrary_backend(points: usize) -> EvaluationBackend {
    if points >= crate::eval::multipoint::MULTIPOINT_EVAL_CROSSOVER {
        EvaluationBackend::SubproductTree
    } else {
        EvaluationBackend::Horner
    }
}

/// Validate an arbitrary support: nonempty, within field capacity,
/// pairwise distinct.
fn validate_points<F: FieldBuffer>(points: &[Elem<F>]) -> Result<(), ArbitraryDomainError> {
    assert!(
        !points.is_empty(),
        "EvaluationDomain::arbitrary: points must be nonempty"
    );
    assert!(
        points.len() as u128 <= F::ORDER,
        "EvaluationDomain::arbitrary: {} points exceed the field capacity of {} elements",
        points.len(),
        F::ORDER
    );
    if let Some((first, second)) = crate::eval::duplicate::find_duplicate::<F>(points) {
        return Err(ArbitraryDomainError::DuplicatePoint(DuplicatePointError {
            first,
            second,
        }));
    }
    Ok(())
}

/// Validate a subspace size: a power of two within the field capacity.
///
/// # Panics
///
/// Panics when the size is zero, not a power of two, or beyond the field.
fn validate_subspace_size<F: FieldBuffer>(operation: &'static str, size: usize) -> u32 {
    assert!(
        size != 0 && size.is_power_of_two(),
        "{operation}: subspace size {size} is not a power of two"
    );
    assert!(
        size as u128 <= F::ORDER,
        "{operation}: subspace size {size} exceeds the field capacity of {} elements",
        F::ORDER
    );
    size.trailing_zeros()
}

/// Validate an explicit basis prefix for a subspace of `size` points:
/// a long enough prefix and GF(2)-independent elements.
///
/// The caller's `BinaryField + FieldBuffer` bound makes the additive
/// geometry well-formed; only the size and the basis remain to check.
///
/// # Panics
///
/// Panics when the size is zero, not a power of two, beyond the field, or
/// when the basis prefix is shorter than `log2(size)`.
fn validate_basis<F: BinaryField + FieldBuffer>(
    operation: &'static str,
    size: usize,
    basis: &[Elem<F>],
) -> Result<(), SubspaceDomainError> {
    let log_size = validate_subspace_size::<F>(operation, size) as usize;
    assert!(
        basis.len() >= log_size,
        "{operation}: subspace basis holds {} elements, needs {log_size}",
        basis.len()
    );
    // GF(2) independence: one bit row per basis element, laid out in the
    // field's coordinate word (`to_index`, bit `c` of the row is coordinate
    // `c`), then a `gfm::bits` rank. A rank below the requested dimension
    // means the basis prefix is dependent.
    let columns = F::DEGREE as usize;
    let row_bytes = columns.div_ceil(8);
    let mut data = Vec::with_capacity(log_size * row_bytes);
    for &element in &basis[..log_size] {
        data.extend_from_slice(&element.to_index().to_le_bytes()[..row_bytes]);
    }
    let matrix = BitMatrix::from_rows(log_size, columns, &data)
        .expect("a 128-bit field degree keeps the GF(2) basis matrix addressable");
    let mut scratch = PleScratch::new();
    if Ple::decompose(matrix, &mut scratch).rank() != log_size {
        return Err(SubspaceDomainError::DependentBasis(DependentBasisError {
            size,
        }));
    }
    Ok(())
}

/// Reject a power-of-two size beyond the field's transform plan cap before
/// the constructors reserve any points.
///
/// The cap belongs to the `fft` build's `butterfly-fft` plan; without that
/// feature every power-of-two size within the field is representable.
///
/// # Panics
///
/// Panics when `size` exceeds the transform plan cap.
#[cfg(feature = "fft")]
fn check_transform_cap<F: BinaryField + FieldBuffer>(operation: &'static str, size: usize) {
    let cap = TransformPlan::<F>::MAX_SIZE;
    assert!(
        size <= cap,
        "{operation}: subspace size {size} exceeds the transform plan cap {cap}"
    );
}

#[cfg(not(feature = "fft"))]
fn check_transform_cap<F: BinaryField + FieldBuffer>(_operation: &'static str, _size: usize) {}

/// Build the structured execution state for a size and basis that passed
/// [`check_transform_cap`] and `validate_basis`; both callers run those
/// checks first.
#[cfg(feature = "fft")]
#[allow(clippy::unnecessary_wraps)]
fn structured_kind<F: BinaryField + FieldBuffer>(
    size: usize,
    basis: &[Elem<F>],
    shift: Elem<F>,
    affine: bool,
    _points: &[Elem<F>],
) -> Result<DomainKind<F>, AllocationError> {
    let plan = if affine {
        TransformPlan::<F>::with_basis_and_shift(size, basis, shift)
    } else {
        TransformPlan::<F>::with_basis(size, basis)
    }
    .expect("validate_basis proved the basis independent");
    Ok(DomainKind::Structured(Structured {
        affine,
        plan: AssertUnwindSafe(Box::new(plan)),
    }))
}

/// Build the transform-free execution state for a structured domain.
///
/// Without `fft` there is no plan: every operation runs the arbitrary-point
/// paths over the enumerated points, so the domain is stored as
/// `DomainKind::Arbitrary`.
#[cfg(not(feature = "fft"))]
fn structured_kind<F: BinaryField + FieldBuffer>(
    _size: usize,
    _basis: &[Elem<F>],
    _shift: Elem<F>,
    _affine: bool,
    points: &[Elem<F>],
) -> Result<DomainKind<F>, AllocationError> {
    arbitrary_kind::<F>(points)
}

/// The default bit basis `β_j = element with presentation index 1 << j`.
fn default_bit_basis<F: FieldBuffer>(log_size: u32) -> Vec<Elem<F>> {
    (0..log_size)
        .map(|bit| Elem::<F>::from_index(1_u128 << bit).expect("basis index below the field order"))
        .collect()
}

/// The subspace points for `basis` in transform index order.
fn enumerate_subspace<F: FieldBuffer>(
    basis: &[Elem<F>],
    size: usize,
) -> Result<Vec<Elem<F>>, AllocationError> {
    let mut points = Vec::new();
    points
        .try_reserve_exact(size)
        .map_err(|_| AllocationError {
            context: "subspace points",
            elements: size,
            element_size: core::mem::size_of::<Elem<F>>(),
        })?;
    for index in 0..size {
        let mut element = Elem::<F>::ZERO;
        let mut remaining = index;
        while remaining != 0 {
            let bit = remaining.trailing_zeros() as usize;
            element = element.add(basis[bit]);
            remaining &= remaining - 1;
        }
        points.push(element);
    }
    Ok(points)
}
