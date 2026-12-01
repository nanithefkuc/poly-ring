//! One error type per recoverable condition, all at the crate root.
//!
//! The umbrella error classification decides the form of every broken
//! contract. Caller-supplied geometry, buffer lengths, scratch capacities,
//! overlap, caller-knowable capacity limits, and representable-size
//! overflows panic with the operation name in the message. Data-dependent
//! outcomes are values. A reservation poly-ring makes itself stays fallible
//! through [`AllocationError`], the one shared allocation-refusal type.
//!
//! Operation-family enums name exactly the conditions that operation can
//! return: a data outcome plus [`AllocationError`]. Internal identities are
//! never public errors; they are assertions in the implementation.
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

/// A claimed additive-subspace or affine-coset basis is GF(2)-dependent.
///
/// Size, basis-prefix length, field capacity, and transform capacity are
/// caller-known geometry and panic; only dependence of the supplied elements
/// is a data outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DependentBasisError {
    /// The claimed number of subspace points.
    pub size: usize,
}

impl fmt::Display for DependentBasisError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the basis for an additive subspace of size {} is dependent",
            self.size
        )
    }
}

/// The requested size exceeds what the field's transform plan represents.
///
/// This is a caller policy outcome: a forced [`crate::poly::ProductStrategy`]
/// route reports it so callers can choose a smaller size or a
/// transform-free product.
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

/// Failure while reducing modulo a caller-supplied modulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RemainderError {
    /// The modulus is the zero polynomial.
    DivisionByZero(DivisionByZeroError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for RemainderError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl RemainderError {
    /// Keep the allocation refusal and treat a data outcome as an internal
    /// invariant violation.
    ///
    /// Callers use this only where the modulus is known nonzero by
    /// construction; a data outcome there is a bug, not a caller condition.
    pub(crate) fn into_allocation(self) -> AllocationError {
        match self {
            Self::Allocation(error) => error,
            Self::DivisionByZero(_) => {
                unreachable!("a known-nonzero modulus produced a remainder outcome")
            }
        }
    }
}

impl fmt::Display for RemainderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DivisionByZero(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while dividing exactly by a power of `X`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum XPowerDivisionError {
    /// The valuation is below the requested power.
    NonExactDivision(NonExactDivisionError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for XPowerDivisionError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl XPowerDivisionError {
    /// Keep the allocation refusal and treat a data outcome as an internal
    /// invariant violation.
    ///
    /// Callers use this only where the valuation is known high enough.
    pub(crate) fn into_allocation(self) -> AllocationError {
        match self {
            Self::Allocation(error) => error,
            Self::NonExactDivision(_) => {
                unreachable!("a validated X-power division produced a data outcome")
            }
        }
    }
}

impl fmt::Display for XPowerDivisionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonExactDivision(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure during exact polynomial division.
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

impl From<RemainderError> for DivisionError {
    fn from(error: RemainderError) -> Self {
        match error {
            RemainderError::DivisionByZero(error) => Self::DivisionByZero(error),
            RemainderError::Allocation(error) => Self::Allocation(error),
        }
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

/// Failure while decomposing a nonzero polynomial into square-free factors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SquareFreeFactorizationError {
    /// The input is the zero polynomial.
    ZeroPolynomial(ZeroPolynomialError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for SquareFreeFactorizationError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl SquareFreeFactorizationError {
    /// Widen to the complete-factorization error.
    pub(crate) fn into_factorization(self) -> FactorizationError {
        match self {
            Self::ZeroPolynomial(error) => FactorizationError::ZeroPolynomial(error),
            Self::Allocation(error) => FactorizationError::Allocation(error),
        }
    }
}

impl fmt::Display for SquareFreeFactorizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroPolynomial(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while grouping a square-free polynomial by factor degree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DistinctDegreeFactorizationError {
    /// The input is the zero polynomial.
    ZeroPolynomial(ZeroPolynomialError),
    /// The input has a repeated irreducible factor.
    NotSquareFree(NotSquareFreeError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for DistinctDegreeFactorizationError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl DistinctDegreeFactorizationError {
    /// Keep the allocation refusal and treat a data outcome as an internal
    /// invariant violation.
    ///
    /// Callers use this only where the input is known nonzero and
    /// square-free.
    pub(crate) fn into_allocation(self) -> AllocationError {
        match self {
            Self::Allocation(error) => error,
            Self::ZeroPolynomial(_) | Self::NotSquareFree(_) => {
                unreachable!("a validated distinct-degree input produced a data outcome")
            }
        }
    }

    /// Widen to the equal-degree error.
    pub(crate) fn into_equal_degree(self) -> EqualDegreeFactorizationError {
        match self {
            Self::ZeroPolynomial(error) => EqualDegreeFactorizationError::ZeroPolynomial(error),
            Self::NotSquareFree(error) => EqualDegreeFactorizationError::NotSquareFree(error),
            Self::Allocation(error) => EqualDegreeFactorizationError::Allocation(error),
        }
    }
}

impl fmt::Display for DistinctDegreeFactorizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroPolynomial(error) => error.fmt(formatter),
            Self::NotSquareFree(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while splitting a square-free equal-degree product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EqualDegreeFactorizationError {
    /// The input is the zero polynomial.
    ZeroPolynomial(ZeroPolynomialError),
    /// The input has a repeated irreducible factor.
    NotSquareFree(NotSquareFreeError),
    /// The input has an irreducible factor of another degree.
    NotEqualDegree(NotEqualDegreeError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for EqualDegreeFactorizationError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl EqualDegreeFactorizationError {
    /// Keep the allocation refusal and treat a data outcome as an internal
    /// invariant violation.
    ///
    /// Callers use this only where the input and degree were already
    /// validated.
    pub(crate) fn into_allocation(self) -> AllocationError {
        match self {
            Self::Allocation(error) => error,
            Self::ZeroPolynomial(_) | Self::NotSquareFree(_) | Self::NotEqualDegree(_) => {
                unreachable!("a validated equal-degree input produced a data outcome")
            }
        }
    }
}

impl fmt::Display for EqualDegreeFactorizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroPolynomial(error) => error.fmt(formatter),
            Self::NotSquareFree(error) => error.fmt(formatter),
            Self::NotEqualDegree(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure during complete finite-field polynomial factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FactorizationError {
    /// The input is the zero polynomial.
    ZeroPolynomial(ZeroPolynomialError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for FactorizationError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl FactorizationError {
    /// Keep the allocation refusal and treat a data outcome as an internal
    /// invariant violation.
    ///
    /// Callers use this only where the input is known nonzero.
    pub(crate) fn into_allocation(self) -> AllocationError {
        match self {
            Self::Allocation(error) => error,
            Self::ZeroPolynomial(_) => {
                unreachable!("a nonzero input reached complete factorization")
            }
        }
    }
}

impl fmt::Display for FactorizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroPolynomial(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while solving an affine 2-linearized polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LinearizedRootError {
    /// A coefficient sits at a non-power-of-two degree.
    NotLinearized(NotLinearizedError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for LinearizedRootError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl fmt::Display for LinearizedRootError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotLinearized(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure during Roth–Ruckenstein power-series root lifting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RothRuckensteinError {
    /// The row set is empty or has no nonzero coefficient.
    ZeroBivariatePolynomial(ZeroBivariatePolynomialError),
    /// A caller-provided extraction limit was reached.
    ResourceLimit(ResourceLimitError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for RothRuckensteinError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl From<ResourceLimitError> for RothRuckensteinError {
    fn from(error: ResourceLimitError) -> Self {
        Self::ResourceLimit(error)
    }
}

#[cfg(feature = "fft")]
impl RothRuckensteinError {
    /// Widen to the Alekhnovich error, which admits the same conditions.
    pub(crate) fn into_alekhnovich(self) -> AlekhnovichError {
        match self {
            Self::ZeroBivariatePolynomial(error) => {
                AlekhnovichError::ZeroBivariatePolynomial(error)
            }
            Self::ResourceLimit(error) => AlekhnovichError::ResourceLimit(error),
            Self::Allocation(error) => AlekhnovichError::Allocation(error),
        }
    }
}

impl fmt::Display for RothRuckensteinError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroBivariatePolynomial(error) => error.fmt(formatter),
            Self::ResourceLimit(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure during Alekhnovich power-series root lifting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AlekhnovichError {
    /// The row set is empty or has no nonzero coefficient.
    ZeroBivariatePolynomial(ZeroBivariatePolynomialError),
    /// A caller-provided extraction limit was reached.
    ResourceLimit(ResourceLimitError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
}

impl From<AllocationError> for AlekhnovichError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl From<ResourceLimitError> for AlekhnovichError {
    fn from(error: ResourceLimitError) -> Self {
        Self::ResourceLimit(error)
    }
}

impl fmt::Display for AlekhnovichError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroBivariatePolynomial(error) => error.fmt(formatter),
            Self::ResourceLimit(error) => error.fmt(formatter),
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
            Self::DuplicatePoint(_) => {
                unreachable!("a validated point set produced a domain outcome")
            }
        }
    }
}

impl fmt::Display for ArbitraryDomainError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicatePoint(error) => error.fmt(formatter),
            Self::Allocation(error) => error.fmt(formatter),
        }
    }
}

/// Failure while constructing an additive-subspace or affine-coset domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SubspaceDomainError {
    /// The supplied basis elements are GF(2)-dependent.
    DependentBasis(DependentBasisError),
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
            Self::DependentBasis(error) => error.fmt(formatter),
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

/// Failure during a batched polynomial product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProductError {
    /// A forced transform route cannot represent the requested size.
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
    /// Keep the allocation refusal and treat a plan-capacity outcome as an
    /// internal invariant violation.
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
    NotSquareFreeError,
    NotEqualDegreeError,
    DependentBasisError,
    PlanCapacityError,
    DuplicatePointError,
    ResourceLimitError,
    ZeroBivariatePolynomialError,
    NotLinearizedError,
    RemainderError,
    XPowerDivisionError,
    DivisionError,
    ModulusError,
    ComposeModError,
    InverseError,
    SeriesError,
    SquareFreeFactorizationError,
    DistinctDegreeFactorizationError,
    EqualDegreeFactorizationError,
    FactorizationError,
    LinearizedRootError,
    RothRuckensteinError,
    AlekhnovichError,
    ArbitraryDomainError,
    SubspaceDomainError,
    HermiteError,
    ProductError,
);

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn data_errors_render_their_payloads() {
        let allocation = AllocationError {
            context: "polynomial coefficients",
            elements: 64,
            element_size: 1,
        };
        assert_eq!(
            format!("{allocation}"),
            "polynomial coefficients could not reserve 64 elements of 1 bytes"
        );
        assert_eq!(
            format!(
                "{}",
                DuplicatePointError {
                    first: 1,
                    second: 4,
                }
            ),
            "evaluation points at indices 1 and 4 are equal"
        );
        assert_eq!(
            format!("{}", DependentBasisError { size: 8 }),
            "the basis for an additive subspace of size 8 is dependent"
        );
        assert_eq!(
            format!("{}", PlanCapacityError { size: 64, cap: 32 }),
            "size 64 exceeds the field's plan cap 32"
        );
        assert_eq!(
            format!(
                "{}",
                ResourceLimitError {
                    resource: "work items",
                    required: 7,
                    limit: 2,
                }
            ),
            "work items requires 7, exceeding the root-extraction limit 2"
        );
        assert_eq!(
            format!("{}", ZeroConstantTermError { context: "series" }),
            "series requires a nonzero constant coefficient"
        );
        assert_eq!(
            format!("{}", NotLinearizedError { degree: 3 }),
            "coefficient at degree 3 is not at a power-of-two degree"
        );
        assert_eq!(
            format!("{}", NotEqualDegreeError { factor_degree: 5 }),
            "polynomial contains an irreducible factor whose degree is not 5"
        );
        assert_eq!(
            format!("{}", RemainderError::DivisionByZero(DivisionByZeroError)),
            "polynomial division by zero"
        );
        assert_eq!(
            format!(
                "{}",
                XPowerDivisionError::NonExactDivision(NonExactDivisionError)
            ),
            "polynomial division was not exact"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn family_enums_render_each_condition_exactly() {
        let allocation = AllocationError {
            context: "buffer",
            elements: 2,
            element_size: 1,
        };
        let limit = ResourceLimitError {
            resource: "budget",
            required: 3,
            limit: 2,
        };
        let duplicate = DuplicatePointError {
            first: 0,
            second: 1,
        };
        let not_equal = NotEqualDegreeError { factor_degree: 2 };
        let plan = PlanCapacityError { size: 4, cap: 2 };
        let not_linearized = NotLinearizedError { degree: 3 };
        let dependent = DependentBasisError { size: 8 };

        let allocation_text = "buffer could not reserve 2 elements of 1 bytes";
        let zero_text = "polynomial division by zero";
        let non_exact_text = "polynomial division was not exact";
        let limit_text = "budget requires 3, exceeding the root-extraction limit 2";
        let duplicate_text = "evaluation points at indices 0 and 1 are equal";
        let not_equal_text = "polynomial contains an irreducible factor whose degree is not 2";
        let plan_text = "size 4 exceeds the field's plan cap 2";
        let not_linearized_text = "coefficient at degree 3 is not at a power-of-two degree";
        let dependent_text = "the basis for an additive subspace of size 8 is dependent";

        assert_eq!(
            format!("{}", DivisionError::DivisionByZero(DivisionByZeroError)),
            zero_text
        );
        assert_eq!(
            format!("{}", DivisionError::NonExactDivision(NonExactDivisionError)),
            non_exact_text
        );
        assert_eq!(
            format!("{}", DivisionError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!("{}", RemainderError::DivisionByZero(DivisionByZeroError)),
            zero_text
        );
        assert_eq!(
            format!("{}", RemainderError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!(
                "{}",
                XPowerDivisionError::NonExactDivision(NonExactDivisionError)
            ),
            non_exact_text
        );
        assert_eq!(
            format!("{}", XPowerDivisionError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!("{}", ModulusError::ZeroModulus(DivisionByZeroError)),
            zero_text
        );
        assert_eq!(
            format!("{}", ModulusError::ConstantModulus(ConstantModulusError)),
            "a polynomial quotient requires a positive-degree modulus"
        );
        assert_eq!(
            format!(
                "{}",
                ComposeModError::Modulus(ModulusError::ConstantModulus(ConstantModulusError))
            ),
            "a polynomial quotient requires a positive-degree modulus"
        );
        assert_eq!(
            format!("{}", ComposeModError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!("{}", InverseError::NotInvertible(NotInvertibleError)),
            "polynomial is not invertible modulo the modulus"
        );
        assert_eq!(
            format!("{}", InverseError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!(
                "{}",
                SeriesError::ZeroConstantTerm(ZeroConstantTermError { context: "series" })
            ),
            "series requires a nonzero constant coefficient"
        );
        assert_eq!(
            format!("{}", SeriesError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!(
                "{}",
                SquareFreeFactorizationError::ZeroPolynomial(ZeroPolynomialError)
            ),
            "the zero polynomial has no finite factorization"
        );
        assert_eq!(
            format!("{}", SquareFreeFactorizationError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!(
                "{}",
                DistinctDegreeFactorizationError::ZeroPolynomial(ZeroPolynomialError)
            ),
            "the zero polynomial has no finite factorization"
        );
        assert_eq!(
            format!(
                "{}",
                DistinctDegreeFactorizationError::NotSquareFree(NotSquareFreeError)
            ),
            "factorization stage requires a square-free polynomial"
        );
        assert_eq!(
            format!(
                "{}",
                DistinctDegreeFactorizationError::Allocation(allocation)
            ),
            allocation_text
        );
        assert_eq!(
            format!(
                "{}",
                EqualDegreeFactorizationError::ZeroPolynomial(ZeroPolynomialError)
            ),
            "the zero polynomial has no finite factorization"
        );
        assert_eq!(
            format!(
                "{}",
                EqualDegreeFactorizationError::NotSquareFree(NotSquareFreeError)
            ),
            "factorization stage requires a square-free polynomial"
        );
        assert_eq!(
            format!(
                "{}",
                EqualDegreeFactorizationError::NotEqualDegree(not_equal)
            ),
            not_equal_text
        );
        assert_eq!(
            format!("{}", EqualDegreeFactorizationError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!(
                "{}",
                FactorizationError::ZeroPolynomial(ZeroPolynomialError)
            ),
            "the zero polynomial has no finite factorization"
        );
        assert_eq!(
            format!("{}", FactorizationError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!("{}", LinearizedRootError::NotLinearized(not_linearized)),
            not_linearized_text
        );
        assert_eq!(
            format!("{}", LinearizedRootError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!(
                "{}",
                RothRuckensteinError::ZeroBivariatePolynomial(ZeroBivariatePolynomialError)
            ),
            "the zero bivariate polynomial has every polynomial as a root"
        );
        assert_eq!(
            format!("{}", RothRuckensteinError::ResourceLimit(limit)),
            limit_text
        );
        assert_eq!(
            format!("{}", RothRuckensteinError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!(
                "{}",
                AlekhnovichError::ZeroBivariatePolynomial(ZeroBivariatePolynomialError)
            ),
            "the zero bivariate polynomial has every polynomial as a root"
        );
        assert_eq!(
            format!("{}", AlekhnovichError::ResourceLimit(limit)),
            limit_text
        );
        assert_eq!(
            format!("{}", AlekhnovichError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!("{}", ArbitraryDomainError::DuplicatePoint(duplicate)),
            duplicate_text
        );
        assert_eq!(
            format!("{}", ArbitraryDomainError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!("{}", SubspaceDomainError::DependentBasis(dependent)),
            dependent_text
        );
        assert_eq!(
            format!("{}", SubspaceDomainError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(
            format!("{}", HermiteError::DuplicatePoint(duplicate)),
            duplicate_text
        );
        assert_eq!(
            format!("{}", HermiteError::Allocation(allocation)),
            allocation_text
        );
        assert_eq!(format!("{}", ProductError::PlanCapacity(plan)), plan_text);
        assert_eq!(
            format!("{}", ProductError::Allocation(allocation)),
            allocation_text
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
            alloc::boxed::Box::new(LinearizedRootError::NotLinearized(NotLinearizedError {
                degree: 3
            })),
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

    #[test]
    fn every_condition_renders_its_contract() {
        let limit = ResourceLimitError {
            resource: "budget",
            required: 3,
            limit: 2,
        };
        let duplicate = DuplicatePointError {
            first: 0,
            second: 1,
        };
        let not_equal = NotEqualDegreeError { factor_degree: 2 };
        let plan = PlanCapacityError { size: 4, cap: 2 };
        let not_linearized = NotLinearizedError { degree: 3 };
        let dependent = DependentBasisError { size: 8 };

        assert_eq!(
            format!("{ConstantModulusError}"),
            "a polynomial quotient requires a positive-degree modulus"
        );
        assert_eq!(
            format!("{NotInvertibleError}"),
            "polynomial is not invertible modulo the modulus"
        );
        assert_eq!(
            format!("{ZeroPolynomialError}"),
            "the zero polynomial has no finite factorization"
        );
        assert_eq!(
            format!("{NotSquareFreeError}"),
            "factorization stage requires a square-free polynomial"
        );
        assert_eq!(
            format!("{ZeroBivariatePolynomialError}"),
            "the zero bivariate polynomial has every polynomial as a root"
        );
        assert_eq!(
            format!("{NonExactDivisionError}"),
            "polynomial division was not exact"
        );
        assert_eq!(
            format!("{not_equal}"),
            "polynomial contains an irreducible factor whose degree is not 2"
        );
        assert_eq!(format!("{plan}"), "size 4 exceeds the field's plan cap 2");
        assert_eq!(
            format!("{duplicate}"),
            "evaluation points at indices 0 and 1 are equal"
        );
        assert_eq!(
            format!("{not_linearized}"),
            "coefficient at degree 3 is not at a power-of-two degree"
        );
        assert_eq!(
            format!("{dependent}"),
            "the basis for an additive subspace of size 8 is dependent"
        );
        assert_eq!(
            format!("{limit}"),
            "budget requires 3, exceeding the root-extraction limit 2"
        );
    }
}
