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

/// Failure while dividing exactly by a power of `X`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum XPowerDivisionError {
    /// The valuation is below the requested power.
    NonExactDivision(NonExactDivisionError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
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

/// Failure while constructing a quotient-ring plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ModulusError {
    /// The modulus is the zero polynomial.
    ZeroModulus(DivisionByZeroError),
    /// The modulus is a nonzero constant.
    ConstantModulus(ConstantModulusError),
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

/// Failure while inverting a residue in a quotient ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InverseError {
    /// The residue and the modulus are not coprime.
    NotInvertible(NotInvertibleError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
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

/// Failure while decomposing a nonzero polynomial into square-free factors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SquareFreeFactorizationError {
    /// The input is the zero polynomial.
    ZeroPolynomial(ZeroPolynomialError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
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

/// Failure during complete finite-field polynomial factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FactorizationError {
    /// The input is the zero polynomial.
    ZeroPolynomial(ZeroPolynomialError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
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

/// Failure while solving an affine 2-linearized polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LinearizedRootError {
    /// A coefficient sits at a non-power-of-two degree.
    NotLinearized(NotLinearizedError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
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

impl From<ResourceLimitError> for AlekhnovichError {
    fn from(error: ResourceLimitError) -> Self {
        Self::ResourceLimit(error)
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

/// Failure while constructing an additive-subspace or affine-coset domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SubspaceDomainError {
    /// The supplied basis elements are GF(2)-dependent.
    DependentBasis(DependentBasisError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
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

/// Failure during a batched polynomial product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProductError {
    /// A forced transform route cannot represent the requested size.
    PlanCapacity(PlanCapacityError),
    /// A supporting buffer could not be reserved.
    Allocation(AllocationError),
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

/// Generate one operation-family error's `From<AllocationError>` and
/// `Display` forwarding from a single shared expansion.
///
/// Every family routes an inner condition's rendering to that condition;
/// the `display` arm covers an enum with no allocation variant.
macro_rules! impl_family_error {
    ($type:ty: $($variant:ident),+ $(,)?) => {
        impl From<AllocationError> for $type {
            fn from(error: AllocationError) -> Self {
                Self::Allocation(error)
            }
        }

        impl fmt::Display for $type {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $(Self::$variant(error) => error.fmt(formatter),)+
                }
            }
        }
    };
    (display $type:ty: $($variant:ident),+ $(,)?) => {
        impl fmt::Display for $type {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $(Self::$variant(error) => error.fmt(formatter),)+
                }
            }
        }
    };
}

impl_family_error!(RemainderError: DivisionByZero, Allocation);
impl_family_error!(XPowerDivisionError: NonExactDivision, Allocation);
impl_family_error!(DivisionError: DivisionByZero, NonExactDivision, Allocation);
impl_family_error!(display ModulusError: ZeroModulus, ConstantModulus);
impl_family_error!(ComposeModError: Modulus, Allocation);
impl_family_error!(InverseError: NotInvertible, Allocation);
impl_family_error!(SeriesError: ZeroConstantTerm, Allocation);
impl_family_error!(SquareFreeFactorizationError: ZeroPolynomial, Allocation);
impl_family_error!(
    DistinctDegreeFactorizationError: ZeroPolynomial, NotSquareFree, Allocation
);
impl_family_error!(
    EqualDegreeFactorizationError: ZeroPolynomial, NotSquareFree, NotEqualDegree, Allocation
);
impl_family_error!(FactorizationError: ZeroPolynomial, Allocation);
impl_family_error!(LinearizedRootError: NotLinearized, Allocation);
impl_family_error!(
    RothRuckensteinError: ZeroBivariatePolynomial, ResourceLimit, Allocation
);
impl_family_error!(
    AlekhnovichError: ZeroBivariatePolynomial, ResourceLimit, Allocation
);
impl_family_error!(ArbitraryDomainError: DuplicatePoint, Allocation);
impl_family_error!(SubspaceDomainError: DependentBasis, Allocation);
impl_family_error!(HermiteError: DuplicatePoint, Allocation);
impl_family_error!(ProductError: PlanCapacity, Allocation);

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
