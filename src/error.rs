//! One error type per recoverable condition, all at the crate root.
//!
//! The umbrella error classification decides the form of every broken
//! contract. Caller-supplied geometry, buffer lengths, scratch capacities,
//! overlap, and representable-size overflows panic with the operation name in
//! the message. Data-dependent outcomes are values. A reservation poly-ring
//! makes itself stays fallible through [`AllocationError`], the one shared
//! allocation-refusal type.
//!
//! Every type implements `Display` manually with inline-captured arguments
//! and [`core::error::Error`]. No error describes a zero field-element result:
//! `inv(0) == 0` is a total-function convention inherited from `fgf`.

use core::fmt;

/// Storage for a validated geometry could not be reserved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationError {
    /// Name of the storage that could not reserve.
    pub context: &'static str,
    /// Number of elements the reservation needed.
    pub elements: usize,
    /// Size of one element in bytes.
    pub element_size: usize,
}

impl fmt::Display for AllocationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} could not reserve {} elements of {} bytes",
            self.context, self.elements, self.element_size
        )
    }
}

/// The divisor or modulus is the zero polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DivisionByZeroError;

impl fmt::Display for DivisionByZeroError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("polynomial division by zero")
    }
}

/// A division expected to have zero remainder did not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonExactDivisionError;

impl fmt::Display for NonExactDivisionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("polynomial division was not exact")
    }
}

/// A quotient ring was requested for a nonzero constant modulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstantModulusError;

impl fmt::Display for ConstantModulusError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a polynomial quotient requires a positive-degree modulus")
    }
}

/// A residue has no multiplicative inverse modulo the plan's modulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotInvertibleError;

impl fmt::Display for NotInvertibleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("polynomial is not invertible modulo the modulus")
    }
}

/// A truncated power-series inversion was requested for a polynomial whose
/// constant coefficient is zero (not invertible modulo `x^t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroConstantTermError {
    /// Name of the operation that required a unit constant term.
    pub context: &'static str,
}

impl fmt::Display for ZeroConstantTermError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} requires a nonzero constant coefficient",
            self.context
        )
    }
}

/// The zero polynomial has no finite irreducible factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroPolynomialError;

impl fmt::Display for ZeroPolynomialError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("the zero polynomial has no finite factorization")
    }
}

/// Equal-degree factorization requires a positive irreducible degree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroFactorDegreeError;

impl fmt::Display for ZeroFactorDegreeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("equal-degree factorization requires a positive degree")
    }
}

/// The input to a distinct- or equal-degree stage has repeated factors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotSquareFreeError;

impl fmt::Display for NotSquareFreeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("factorization stage requires a square-free polynomial")
    }
}

/// The input contains an irreducible factor of a different degree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotEqualDegreeError {
    /// Degree requested for every irreducible factor.
    pub factor_degree: usize,
}

impl fmt::Display for NotEqualDegreeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "polynomial contains an irreducible factor whose degree is not {}",
            self.factor_degree
        )
    }
}

/// An internal factorization identity failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactorizationInvariantError {
    /// Static description of the violated identity.
    pub reason: &'static str,
}

impl fmt::Display for FactorizationInvariantError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "polynomial factorization invariant failed: {}",
            self.reason
        )
    }
}

/// An internal root-extraction identity failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootInvariantError {
    /// Static description of the violated identity.
    pub reason: &'static str,
}

impl fmt::Display for RootInvariantError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "polynomial root-extraction invariant failed: {}",
            self.reason
        )
    }
}

/// The requested size exceeds what the field's transform plan represents.
///
/// This is a data-dependent outcome of the requested size, not a caller
/// buffer geometry: the route reports it so callers can choose a smaller
/// domain or a transform-free product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanCapacityError {
    /// Rejected size, in elements or points.
    pub size: usize,
    /// Largest size the field admits.
    pub cap: usize,
}

impl fmt::Display for PlanCapacityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "size {} exceeds the field's plan cap {}",
            self.size, self.cap
        )
    }
}

/// Two evaluation points are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DuplicatePointError {
    /// Index of the first occurrence.
    pub first: usize,
    /// Index of the duplicate occurrence.
    pub second: usize,
}

impl fmt::Display for DuplicatePointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "evaluation points at indices {} and {} are equal",
            self.first, self.second
        )
    }
}

/// A claimed additive subspace or coset size is not a power of two, or the
/// supplied basis prefix is too short or dependent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotSubspaceError {
    /// The size that is not a subspace size.
    pub size: usize,
    /// Smallest power-of-two bound the size exceeds, when it is too large.
    pub limit: usize,
}

impl fmt::Display for NotSubspaceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "size {} is not a subspace size (limit {})",
            self.size, self.limit
        )
    }
}

/// A requested point set is larger than the field that must hold it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldCapacityError {
    /// Number of requested points.
    pub points: usize,
    /// Number of elements in the field.
    pub field_order: u128,
}

impl fmt::Display for FieldCapacityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} points exceed the field capacity of {} elements",
            self.points, self.field_order
        )
    }
}

/// A caller-provided extraction resource limit was reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLimitError {
    /// Name of the bounded resource.
    pub resource: &'static str,
    /// Amount required to continue extraction.
    pub required: usize,
    /// Configured maximum.
    pub limit: usize,
}

impl fmt::Display for ResourceLimitError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} requires {}, exceeding the root-extraction limit {}",
            self.resource, self.required, self.limit
        )
    }
}

/// The zero bivariate polynomial has every bounded polynomial as a root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroBivariatePolynomialError;

impl fmt::Display for ZeroBivariatePolynomialError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("the zero bivariate polynomial has every polynomial as a root")
    }
}

/// A polynomial passed to the linearized solver carries a coefficient at a
/// degree that is not a power of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotLinearizedError {
    /// The offending degree.
    pub degree: usize,
}

impl fmt::Display for NotLinearizedError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "coefficient at degree {} is not at a power-of-two degree",
            self.degree
        )
    }
}

/// An input polynomial exceeded a plan's prepared coefficient bound.
///
/// A prepared plan has a fixed coefficient capacity; the input polynomial is
/// data, so exceeding it is a value, not a caller geometry violation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoefficientCapacityError {
    /// Maximum coefficient count the plan was built for.
    pub maximum: usize,
    /// Coefficient count the caller supplied.
    pub actual: usize,
}

impl fmt::Display for CoefficientCapacityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} coefficients exceed the prepared maximum of {}",
            self.actual, self.maximum
        )
    }
}

impl CoefficientCapacityError {
    /// Treat a bound violation as an internal invariant violation.
    ///
    /// Callers use this only where the input length was already bounded by
    /// the same preparation; a violation there is a bug.
    pub(crate) fn into_allocation(self) -> AllocationError {
        unreachable!(
            "a prepared plan rejected an in-capacity input of {} coefficients",
            self.actual
        )
    }
}

/// Failure during polynomial division.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DivisionError {
    /// The divisor is the zero polynomial.
    DivisionByZero(DivisionByZeroError),
    /// An exact division had a nonzero remainder.
    NonExactDivision(NonExactDivisionError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for DivisionError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl DivisionError {
    /// Keep the allocation refusal and treat a data outcome as an internal
    /// invariant violation.
    ///
    /// Callers use this only where the divisor is known nonzero by
    /// construction; a data outcome there is a bug, not a caller condition.
    pub(crate) fn into_allocation(self) -> AllocationError {
        match self {
            Self::Allocation(error) => error,
            Self::DivisionByZero(_) | Self::NonExactDivision(_) => {
                unreachable!("a known-nonzero divisor produced a division outcome")
            }
        }
    }
}

impl fmt::Display for DivisionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DivisionByZero(error) => error.fmt(formatter),
            Self::NonExactDivision(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while constructing a quotient-ring plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ModulusError {
    /// The modulus is the zero polynomial.
    ZeroModulus(DivisionByZeroError),
    /// The modulus is a nonzero constant.
    ConstantModulus(ConstantModulusError),
}

impl fmt::Display for ModulusError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroModulus(error) => error.fmt(formatter),
            Self::ConstantModulus(error) => error.fmt(formatter),
        }
    }
}

/// Failure while composing modulo a caller-supplied modulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ComposeModError {
    /// The modulus is the zero polynomial or a nonzero constant.
    Modulus(ModulusError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<ModulusError> for ComposeModError {
    fn from(error: ModulusError) -> Self {
        Self::Modulus(error)
    }
}

impl From<AllocationError> for ComposeModError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl fmt::Display for ComposeModError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Modulus(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while inverting a residue in a quotient ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InverseError {
    /// The residue and the modulus are not coprime.
    NotInvertible(NotInvertibleError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for InverseError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl From<DivisionError> for InverseError {
    fn from(error: DivisionError) -> Self {
        Self::Allocation(error.into_allocation())
    }
}

impl fmt::Display for InverseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotInvertible(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure during truncated power-series inversion or division.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SeriesError {
    /// The series' constant coefficient is zero.
    ZeroConstantTerm(ZeroConstantTermError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for SeriesError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl SeriesError {
    /// Keep the allocation refusal and treat a data outcome as an internal
    /// invariant violation.
    ///
    /// Callers use this only where the series' constant term is known
    /// nonzero by construction.
    pub(crate) fn into_allocation(self) -> AllocationError {
        match self {
            Self::Allocation(error) => error,
            Self::ZeroConstantTerm(_) => {
                unreachable!("a unit constant term produced a series outcome")
            }
        }
    }
}

impl fmt::Display for SeriesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroConstantTerm(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure during finite-field polynomial factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FactorizationError {
    /// The zero polynomial has no finite factorization.
    ZeroPolynomial(ZeroPolynomialError),
    /// Equal-degree factorization requires a positive degree.
    ZeroFactorDegree(ZeroFactorDegreeError),
    /// A distinct- or equal-degree stage requires square-free input.
    NotSquareFree(NotSquareFreeError),
    /// The input contains an irreducible factor of a different degree.
    NotEqualDegree(NotEqualDegreeError),
    /// An internal factorization identity failed.
    Invariant(FactorizationInvariantError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for FactorizationError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl fmt::Display for FactorizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroPolynomial(error) => error.fmt(formatter),
            Self::ZeroFactorDegree(error) => error.fmt(formatter),
            Self::NotSquareFree(error) => error.fmt(formatter),
            Self::NotEqualDegree(error) => error.fmt(formatter),
            Self::Invariant(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while isolating roots over the coefficient field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RootError {
    /// The zero bivariate polynomial has every bounded polynomial as a root.
    ZeroBivariatePolynomial(ZeroBivariatePolynomialError),
    /// The input is not a linearized polynomial.
    NotLinearized(NotLinearizedError),
    /// A caller-provided extraction resource limit was reached.
    ResourceLimit(ResourceLimitError),
    /// An internal root-extraction identity failed.
    Invariant(RootInvariantError),
    /// A supporting polynomial division had a zero divisor.
    DivisionByZero(DivisionByZeroError),
    /// A supporting exact division had a nonzero remainder.
    NonExactDivision(NonExactDivisionError),
    /// A requested transform size exceeds the field's plan cap.
    PlanCapacity(PlanCapacityError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<ProductError> for RootError {
    fn from(error: ProductError) -> Self {
        match error {
            ProductError::PlanCapacity(error) => Self::PlanCapacity(error),
            ProductError::Allocation(error) => Self::Allocation(error),
        }
    }
}

impl From<AllocationError> for RootError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl From<DivisionError> for RootError {
    fn from(error: DivisionError) -> Self {
        match error {
            DivisionError::DivisionByZero(error) => Self::DivisionByZero(error),
            DivisionError::NonExactDivision(error) => Self::NonExactDivision(error),
            DivisionError::Allocation(error) => Self::Allocation(error),
        }
    }
}

impl From<FactorizationError> for RootError {
    fn from(error: FactorizationError) -> Self {
        match error {
            FactorizationError::Allocation(error) => Self::Allocation(error),
            FactorizationError::Invariant(error) => Self::Invariant(RootInvariantError {
                reason: error.reason,
            }),
            FactorizationError::ZeroPolynomial(_) => Self::Invariant(RootInvariantError {
                reason: "a zero polynomial reached the root factorization",
            }),
            FactorizationError::ZeroFactorDegree(_) => Self::Invariant(RootInvariantError {
                reason: "a zero factor degree reached the root factorization",
            }),
            FactorizationError::NotSquareFree(_) => Self::Invariant(RootInvariantError {
                reason: "a repeated factor reached the root factorization",
            }),
            FactorizationError::NotEqualDegree(error) => Self::Invariant(RootInvariantError {
                reason: match error.factor_degree {
                    0 => "a zero factor degree reached the root factorization",
                    _ => "a mixed-degree factor reached the root factorization",
                },
            }),
        }
    }
}

impl fmt::Display for RootError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroBivariatePolynomial(error) => error.fmt(formatter),
            Self::NotLinearized(error) => error.fmt(formatter),
            Self::ResourceLimit(error) => error.fmt(formatter),
            Self::Invariant(error) => error.fmt(formatter),
            Self::DivisionByZero(error) => error.fmt(formatter),
            Self::NonExactDivision(error) => error.fmt(formatter),
            Self::PlanCapacity(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while constructing an arbitrary-point domain or Newton basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArbitraryDomainError {
    /// Two points are equal.
    DuplicatePoint(DuplicatePointError),
    /// The point set is larger than the field.
    FieldCapacity(FieldCapacityError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for ArbitraryDomainError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl ArbitraryDomainError {
    /// Keep the allocation refusal and treat a data outcome as an internal
    /// invariant violation.
    ///
    /// Callers use this only after the same point set passed these checks;
    /// a data outcome there is a bug, not a caller condition.
    pub(crate) fn into_allocation(self) -> AllocationError {
        match self {
            Self::Allocation(error) => error,
            Self::DuplicatePoint(_) | Self::FieldCapacity(_) => {
                unreachable!("a validated point set produced a domain outcome")
            }
        }
    }
}

impl fmt::Display for ArbitraryDomainError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicatePoint(error) => error.fmt(formatter),
            Self::FieldCapacity(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while constructing an additive-subspace or affine-coset domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SubspaceDomainError {
    /// The size is not a subspace size or the basis is too short or dependent.
    NotSubspace(NotSubspaceError),
    /// The point set is larger than the field.
    FieldCapacity(FieldCapacityError),
    /// The size exceeds the field's transform plan cap.
    PlanCapacity(PlanCapacityError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for SubspaceDomainError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl fmt::Display for SubspaceDomainError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSubspace(error) => error.fmt(formatter),
            Self::FieldCapacity(error) => error.fmt(formatter),
            Self::PlanCapacity(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while constructing or running a Hermite interpolation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HermiteError {
    /// Two distinct entries carry the same point and both weights are
    /// positive, so their interpolation constraints conflict.
    DuplicatePoint(DuplicatePointError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for HermiteError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl fmt::Display for HermiteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicatePoint(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while evaluating a prepared multiplicity plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MultiplicityError {
    /// The input polynomial exceeds the plan's prepared coefficient bound.
    CoefficientCapacity(CoefficientCapacityError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<CoefficientCapacityError> for MultiplicityError {
    fn from(error: CoefficientCapacityError) -> Self {
        Self::CoefficientCapacity(error)
    }
}

impl From<AllocationError> for MultiplicityError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl fmt::Display for MultiplicityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoefficientCapacity(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure during a batched polynomial product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProductError {
    /// The requested transform size exceeds the field's plan cap.
    PlanCapacity(PlanCapacityError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for ProductError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl ProductError {
    /// Treat a plan-capacity outcome as an internal invariant violation.
    ///
    /// Callers use this only for products the selected route already
    /// admitted.
    pub(crate) fn into_allocation(self) -> AllocationError {
        match self {
            Self::Allocation(error) => error,
            Self::PlanCapacity(error) => {
                unreachable!(
                    "an admitted transform size {} exceeded the cap {}",
                    error.size, error.cap
                )
            }
        }
    }
}

impl fmt::Display for ProductError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PlanCapacity(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

macro_rules! impl_error {
    ($($type:ty),* $(,)?) => {$(
        impl core::error::Error for $type {}
    )*};
}

impl_error!(
    AllocationError,
    DivisionByZeroError,
    NonExactDivisionError,
    ConstantModulusError,
    NotInvertibleError,
    ZeroConstantTermError,
    ZeroPolynomialError,
    ZeroFactorDegreeError,
    NotSquareFreeError,
    NotEqualDegreeError,
    FactorizationInvariantError,
    RootInvariantError,
    PlanCapacityError,
    DuplicatePointError,
    NotSubspaceError,
    FieldCapacityError,
    ResourceLimitError,
    ZeroBivariatePolynomialError,
    NotLinearizedError,
    CoefficientCapacityError,
    DivisionError,
    ModulusError,
    ComposeModError,
    InverseError,
    SeriesError,
    FactorizationError,
    RootError,
    ArbitraryDomainError,
    SubspaceDomainError,
    HermiteError,
    MultiplicityError,
    ProductError,
);

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn single_condition_errors_render_their_payloads() {
        let allocation = AllocationError {
            context: "polynomial coefficients",
            elements: 64,
            element_size: 1,
        };
        assert!(format!("{allocation}").contains("polynomial coefficients"));
        assert!(format!("{allocation}").contains("64"));

        let duplicate = DuplicatePointError {
            first: 1,
            second: 4,
        };
        let rendered = format!("{duplicate}");
        assert!(rendered.contains('1') && rendered.contains('4'));

        let plan = PlanCapacityError { size: 64, cap: 32 };
        assert!(format!("{plan}").contains("64") && format!("{plan}").contains("32"));

        let limit = ResourceLimitError {
            resource: "work items",
            required: 7,
            limit: 2,
        };
        let rendered = format!("{limit}");
        assert!(rendered.contains("work items") && rendered.contains('7'));

        assert_eq!(DivisionByZeroError, DivisionByZeroError);
        assert_ne!(
            format!("{DivisionByZeroError}"),
            format!("{}", NonExactDivisionError)
        );
    }

    #[test]
    fn family_enums_preserve_the_condition() {
        let allocation = AllocationError {
            context: "buffer",
            elements: 2,
            element_size: 1,
        };
        assert_eq!(
            DivisionError::from(allocation),
            DivisionError::Allocation(allocation)
        );
        assert_eq!(
            PolynomialDivision::zero(),
            DivisionError::DivisionByZero(DivisionByZeroError)
        );
        assert!(format!("{}", PolynomialDivision::zero()).contains("division by zero"));
        assert_eq!(
            FactorizationError::from(allocation),
            FactorizationError::Allocation(allocation)
        );
        assert_eq!(
            RootError::from(allocation),
            RootError::Allocation(allocation)
        );
        assert_eq!(
            RootError::from(DivisionError::NonExactDivision(NonExactDivisionError)),
            RootError::NonExactDivision(NonExactDivisionError)
        );
    }

    struct PolynomialDivision;

    impl PolynomialDivision {
        fn zero() -> DivisionError {
            DivisionError::DivisionByZero(DivisionByZeroError)
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn every_condition_renders_and_converts() {
        let allocation = AllocationError {
            context: "probe",
            elements: 3,
            element_size: 2,
        };
        let render = |error: &dyn fmt::Display| {
            let _ = format!("{error}");
        };
        // Single-condition structs.
        render(&allocation);
        render(&DivisionByZeroError);
        render(&NonExactDivisionError);
        render(&ConstantModulusError);
        render(&NotInvertibleError);
        render(&ZeroConstantTermError { context: "series" });
        render(&ZeroPolynomialError);
        render(&ZeroFactorDegreeError);
        render(&NotSquareFreeError);
        render(&NotEqualDegreeError { factor_degree: 5 });
        render(&FactorizationInvariantError { reason: "probe" });
        render(&RootInvariantError { reason: "probe" });
        render(&PlanCapacityError { size: 8, cap: 4 });
        render(&DuplicatePointError {
            first: 0,
            second: 1,
        });
        render(&NotSubspaceError { size: 3, limit: 4 });
        render(&FieldCapacityError {
            points: 9,
            field_order: 8,
        });
        render(&ResourceLimitError {
            resource: "probe",
            required: 2,
            limit: 1,
        });
        render(&ZeroBivariatePolynomialError);
        render(&NotLinearizedError { degree: 3 });
        render(&CoefficientCapacityError {
            maximum: 2,
            actual: 3,
        });

        // Operation-family enums, every variant.
        let division = [
            DivisionError::DivisionByZero(DivisionByZeroError),
            DivisionError::NonExactDivision(NonExactDivisionError),
            DivisionError::Allocation(allocation),
        ];
        for error in &division {
            render(error);
        }
        let modulus = [
            ModulusError::ZeroModulus(DivisionByZeroError),
            ModulusError::ConstantModulus(ConstantModulusError),
        ];
        for error in &modulus {
            render(error);
        }
        let compose = [
            ComposeModError::Modulus(ModulusError::ZeroModulus(DivisionByZeroError)),
            ComposeModError::Allocation(allocation),
        ];
        for error in &compose {
            render(error);
        }
        let inverse = [
            InverseError::NotInvertible(NotInvertibleError),
            InverseError::Allocation(allocation),
        ];
        for error in &inverse {
            render(error);
        }
        let series = [
            SeriesError::ZeroConstantTerm(ZeroConstantTermError { context: "series" }),
            SeriesError::Allocation(allocation),
        ];
        for error in &series {
            render(error);
        }
        let factorization = [
            FactorizationError::ZeroPolynomial(ZeroPolynomialError),
            FactorizationError::ZeroFactorDegree(ZeroFactorDegreeError),
            FactorizationError::NotSquareFree(NotSquareFreeError),
            FactorizationError::NotEqualDegree(NotEqualDegreeError { factor_degree: 2 }),
            FactorizationError::Invariant(FactorizationInvariantError { reason: "probe" }),
            FactorizationError::Allocation(allocation),
        ];
        for error in &factorization {
            render(error);
        }
        let roots = [
            RootError::ZeroBivariatePolynomial(ZeroBivariatePolynomialError),
            RootError::NotLinearized(NotLinearizedError { degree: 3 }),
            RootError::ResourceLimit(ResourceLimitError {
                resource: "probe",
                required: 2,
                limit: 1,
            }),
            RootError::Invariant(RootInvariantError { reason: "probe" }),
            RootError::DivisionByZero(DivisionByZeroError),
            RootError::NonExactDivision(NonExactDivisionError),
            RootError::PlanCapacity(PlanCapacityError { size: 8, cap: 4 }),
            RootError::Allocation(allocation),
        ];
        for error in &roots {
            render(error);
        }
        let arbitrary = [
            ArbitraryDomainError::DuplicatePoint(DuplicatePointError {
                first: 0,
                second: 1,
            }),
            ArbitraryDomainError::FieldCapacity(FieldCapacityError {
                points: 9,
                field_order: 8,
            }),
            ArbitraryDomainError::Allocation(allocation),
        ];
        for error in &arbitrary {
            render(error);
        }
        let subspace = [
            SubspaceDomainError::NotSubspace(NotSubspaceError { size: 3, limit: 4 }),
            SubspaceDomainError::FieldCapacity(FieldCapacityError {
                points: 9,
                field_order: 8,
            }),
            SubspaceDomainError::PlanCapacity(PlanCapacityError { size: 8, cap: 4 }),
            SubspaceDomainError::Allocation(allocation),
        ];
        for error in &subspace {
            render(error);
        }
        let hermite = [
            HermiteError::DuplicatePoint(DuplicatePointError {
                first: 0,
                second: 1,
            }),
            HermiteError::Allocation(allocation),
        ];
        for error in &hermite {
            render(error);
        }
        let multiplicity = [
            MultiplicityError::CoefficientCapacity(CoefficientCapacityError {
                maximum: 2,
                actual: 3,
            }),
            MultiplicityError::Allocation(allocation),
        ];
        for error in &multiplicity {
            render(error);
        }
        let product = [
            ProductError::PlanCapacity(PlanCapacityError { size: 8, cap: 4 }),
            ProductError::Allocation(allocation),
        ];
        for error in &product {
            render(error);
        }

        // Conversions preserve the cause.
        assert_eq!(
            FactorizationError::from(allocation),
            FactorizationError::Allocation(allocation)
        );
        assert_eq!(
            RootError::from(allocation),
            RootError::Allocation(allocation)
        );
        assert_eq!(
            RootError::from(DivisionError::DivisionByZero(DivisionByZeroError)),
            RootError::DivisionByZero(DivisionByZeroError)
        );
        assert_eq!(
            RootError::from(DivisionError::NonExactDivision(NonExactDivisionError)),
            RootError::NonExactDivision(NonExactDivisionError)
        );
        assert_eq!(
            RootError::from(DivisionError::Allocation(allocation)),
            RootError::Allocation(allocation)
        );
        assert_eq!(
            InverseError::from(DivisionError::Allocation(allocation)),
            InverseError::Allocation(allocation)
        );
        assert_eq!(
            RootError::from(ProductError::PlanCapacity(PlanCapacityError {
                size: 8,
                cap: 4
            })),
            RootError::PlanCapacity(PlanCapacityError { size: 8, cap: 4 })
        );
        assert_eq!(
            RootError::from(ProductError::Allocation(allocation)),
            RootError::Allocation(allocation)
        );
        assert_eq!(
            RootError::from(FactorizationError::Allocation(allocation)),
            RootError::Allocation(allocation)
        );
        assert_eq!(
            RootError::from(FactorizationError::Invariant(FactorizationInvariantError {
                reason: "probe"
            })),
            RootError::Invariant(RootInvariantError { reason: "probe" })
        );
        assert_eq!(
            ComposeModError::from(ModulusError::ConstantModulus(ConstantModulusError)),
            ComposeModError::Modulus(ModulusError::ConstantModulus(ConstantModulusError))
        );
        assert_eq!(
            ComposeModError::from(allocation),
            ComposeModError::Allocation(allocation)
        );
    }

    #[test]
    fn errors_expose_no_hidden_source_chain() {
        let errors: alloc::vec::Vec<alloc::boxed::Box<dyn core::error::Error>> = alloc::vec![
            alloc::boxed::Box::new(AllocationError {
                context: "buffer",
                elements: 2,
                element_size: 1,
            }),
            alloc::boxed::Box::new(DivisionByZeroError),
            alloc::boxed::Box::new(DivisionError::NonExactDivision(NonExactDivisionError)),
            alloc::boxed::Box::new(FactorizationError::ZeroPolynomial(ZeroPolynomialError)),
            alloc::boxed::Box::new(RootError::NotLinearized(NotLinearizedError { degree: 3 })),
            alloc::boxed::Box::new(HermiteError::Allocation(AllocationError {
                context: "buffer",
                elements: 2,
                element_size: 1,
            })),
        ];
        for error in &errors {
            assert!(error.source().is_none());
        }
    }
}
