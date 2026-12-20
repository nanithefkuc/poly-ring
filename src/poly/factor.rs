//! Square-free, distinct-degree, and equal-degree factorization.

use alloc::vec::Vec;

use fgf::FieldBuffer;
use fgf::{Elem, Field, FieldElem};

use crate::error::{
    AllocationError, DistinctDegreeFactorizationError, DivisionError,
    EqualDegreeFactorizationError, FactorizationError, NotEqualDegreeError, NotSquareFreeError,
    RemainderError, SquareFreeFactorizationError, ZeroPolynomialError,
};
use crate::fields::characteristic;
use crate::geometry::try_zeroed;

use super::Polynomial;

/// One monic square-free factor and its multiplicity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SquareFreeFactor<F: FieldBuffer> {
    /// The monic square-free factor.
    pub factor: Polynomial<F>,
    /// Its positive multiplicity in the input polynomial.
    pub multiplicity: usize,
}

/// The product of all monic irreducible factors of one degree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistinctDegreeFactor<F: FieldBuffer> {
    /// The monic product of the irreducible factors.
    pub factor: Polynomial<F>,
    /// Degree of every irreducible factor in `factor`.
    pub factor_degree: usize,
}

/// One monic irreducible factor and its multiplicity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IrreducibleFactor<F: FieldBuffer> {
    /// The monic irreducible factor.
    pub factor: Polynomial<F>,
    /// Its positive multiplicity in the input polynomial.
    pub multiplicity: usize,
}

impl<F: FieldBuffer> Polynomial<F> {
    /// Decompose a nonzero polynomial into monic square-free factors.
    ///
    /// The factors are ordered by increasing multiplicity. A nonzero constant
    /// has no factors. The input's leading coefficient is omitted because it
    /// is a unit in the coefficient field.
    ///
    /// # Errors
    ///
    /// Returns [`SquareFreeFactorizationError::ZeroPolynomial`] for zero and
    /// [`SquareFreeFactorizationError::Allocation`] when a supporting buffer
    /// cannot be reserved.
    pub fn square_free_factorization(
        &self,
    ) -> Result<Vec<SquareFreeFactor<F>>, SquareFreeFactorizationError> {
        if self.is_zero() {
            return Err(SquareFreeFactorizationError::ZeroPolynomial(
                ZeroPolynomialError,
            ));
        }
        let mut factors = Vec::new();
        square_free_recursive(&self.monic(), 1, &mut factors)?;
        factors.sort_by_key(|entry| entry.multiplicity);
        Ok(factors)
    }

    /// Group a monic square-free polynomial by irreducible-factor degree.
    ///
    /// Each returned factor is monic and the groups are ordered by increasing
    /// irreducible degree. A nonzero constant has no groups.
    ///
    /// # Errors
    ///
    /// Returns [`DistinctDegreeFactorizationError::ZeroPolynomial`] for zero,
    /// [`DistinctDegreeFactorizationError::NotSquareFree`] when the input has
    /// a repeated irreducible factor, and
    /// [`DistinctDegreeFactorizationError::Allocation`] when a supporting
    /// buffer cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics when a factor index or multiplicity is not representable.
    pub fn distinct_degree_factorization(
        &self,
    ) -> Result<Vec<DistinctDegreeFactor<F>>, DistinctDegreeFactorizationError> {
        if self.is_zero() {
            return Err(DistinctDegreeFactorizationError::ZeroPolynomial(
                ZeroPolynomialError,
            ));
        }
        let mut remaining = self.monic();
        if remaining.degree().is_none_or(|degree| degree == 0) {
            return Ok(Vec::new());
        }
        ensure_square_free(&remaining)?;

        let x = Self::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
        let mut frobenius = x.clone();
        let mut groups = Vec::new();
        let mut factor_degree = 1_usize;

        while remaining
            .degree()
            .is_some_and(|degree| factor_degree <= degree / 2)
        {
            frobenius = frobenius
                .pow_mod(F::ORDER, &remaining)
                .map_err(RemainderError::into_allocation)?;
            let x_mod = x
                .remainder(&remaining)
                .map_err(RemainderError::into_allocation)?;
            let difference = frobenius.sub(&x_mod)?;
            let factor = remaining.gcd(&difference)?;
            if !factor.is_one() {
                push_group(&mut groups, factor.clone(), factor_degree)?;
                remaining = remaining
                    .divide_exact(&factor)
                    .map_err(DivisionError::into_allocation)?;
                if remaining.is_one() {
                    break;
                }
                frobenius = frobenius
                    .remainder(&remaining)
                    .map_err(RemainderError::into_allocation)?;
            }
            factor_degree = factor_degree.checked_add(1).unwrap_or_else(|| {
                panic!(
                    "distinct_degree_factorization: distinct-degree factor index exceeds the address space"
                )
            });
        }

        if !remaining.is_one() {
            let degree = remaining
                .degree()
                .expect("a nonzero remaining distinct-degree factor has a degree");
            push_group(&mut groups, remaining, degree)?;
        }
        Ok(groups)
    }

    /// Split a square-free product of irreducibles of one degree.
    ///
    /// The returned factors are monic and sorted by their canonical packed
    /// coefficient representation. The algorithm uses absolute traces in
    /// characteristic two and quadratic characters in odd characteristic.
    /// Odd characteristics try up to 64 fixed pseudo-random
    /// Cantor–Zassenhaus candidates from a fixed-seed LCG and then run an
    /// exhaustive deterministic sweep; the stream restarts from the fixed
    /// seed at every split, so there is no per-input success probability.
    /// Characteristic two sweeps a bounded coordinate-basis set that always
    /// contains a separator. Every split terminates after at most 64
    /// pseudo-random draws plus one exhaustive sweep, whose worst case grows
    /// as the field order raised to the factor degree.
    ///
    /// # Errors
    ///
    /// Returns [`EqualDegreeFactorizationError::ZeroPolynomial`] for zero,
    /// [`EqualDegreeFactorizationError::NotSquareFree`] for repeated factors,
    /// [`EqualDegreeFactorizationError::NotEqualDegree`] when an irreducible
    /// factor has a different degree, and
    /// [`EqualDegreeFactorizationError::Allocation`] when a supporting
    /// buffer cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics when `factor_degree` is zero.
    pub fn equal_degree_factorization(
        &self,
        factor_degree: usize,
    ) -> Result<Vec<Polynomial<F>>, EqualDegreeFactorizationError> {
        assert!(
            factor_degree != 0,
            "Polynomial::equal_degree_factorization: factor degree must be positive"
        );
        if self.is_zero() {
            return Err(EqualDegreeFactorizationError::ZeroPolynomial(
                ZeroPolynomialError,
            ));
        }
        let monic = self.monic();
        if monic.is_one() {
            return Ok(Vec::new());
        }

        let groups = monic
            .distinct_degree_factorization()
            .map_err(DistinctDegreeFactorizationError::into_equal_degree)?;
        if groups.len() != 1
            || groups[0].factor_degree != factor_degree
            || groups[0].factor != monic
        {
            return Err(EqualDegreeFactorizationError::NotEqualDegree(
                NotEqualDegreeError { factor_degree },
            ));
        }

        equal_degree_factorization_unchecked(monic, factor_degree)
    }

    /// Factor a nonzero polynomial into monic irreducible factors.
    ///
    /// The input's leading coefficient is omitted because it is a unit in the
    /// coefficient field. Factors are sorted by their canonical packed
    /// coefficient representation, then by multiplicity. A nonzero constant
    /// has no factors.
    ///
    /// # Errors
    ///
    /// Returns [`FactorizationError::ZeroPolynomial`] for zero, or propagates
    /// checked arithmetic and allocation failures.
    pub fn factor(&self) -> Result<Vec<IrreducibleFactor<F>>, FactorizationError> {
        let square_free = self
            .square_free_factorization()
            .map_err(SquareFreeFactorizationError::into_factorization)?;
        let mut output = Vec::new();
        for component in square_free {
            for group in component
                .factor
                .distinct_degree_factorization()
                .map_err(DistinctDegreeFactorizationError::into_allocation)?
            {
                for factor in
                    equal_degree_factorization_unchecked(group.factor, group.factor_degree)
                        .map_err(EqualDegreeFactorizationError::into_allocation)?
                {
                    reserve_one(&mut output, "irreducible factors")?;
                    output.push(IrreducibleFactor {
                        factor,
                        multiplicity: component.multiplicity,
                    });
                }
            }
        }
        output.sort_by(|left, right| {
            left.factor
                .as_packed()
                .cmp(right.factor.as_packed())
                .then_with(|| left.multiplicity.cmp(&right.multiplicity))
        });
        Ok(output)
    }

    /// Whether this polynomial is irreducible over its coefficient field.
    ///
    /// Zero and nonzero constants are not irreducible. The result is
    /// independent of the polynomial's nonzero leading coefficient.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] when supporting polynomial arithmetic or
    /// storage fails.
    pub fn is_irreducible(&self) -> Result<bool, AllocationError> {
        let Some(degree) = self.degree() else {
            return Ok(false);
        };
        if degree == 0 {
            return Ok(false);
        }
        let monic = self.monic();
        let derivative = monic.formal_derivative()?;
        if derivative.is_zero() || !monic.gcd(&derivative)?.is_one() {
            return Ok(false);
        }
        let groups = monic
            .distinct_degree_factorization()
            .map_err(DistinctDegreeFactorizationError::into_allocation)?;
        Ok(groups.len() == 1 && groups[0].factor_degree == degree && groups[0].factor == monic)
    }
}

fn equal_degree_factorization_unchecked<F: FieldBuffer>(
    monic: Polynomial<F>,
    factor_degree: usize,
) -> Result<Vec<Polynomial<F>>, EqualDegreeFactorizationError> {
    let input_degree = monic
        .degree()
        .expect("a validated equal-degree input is nonzero");
    let factor_count = input_degree / factor_degree;
    let mut pending = Vec::new();
    let mut output = Vec::new();
    reserve_polynomials(&mut pending, factor_count, "equal-degree factor stack")?;
    reserve_polynomials(&mut output, factor_count, "equal-degree factors")?;
    pending.push(monic);

    while let Some(factor) = pending.pop() {
        let degree = factor
            .degree()
            .expect("the equal-degree factor stack contains only nonzero polynomials");
        if degree == factor_degree {
            output.push(factor);
            continue;
        }
        let (left, right) = split_equal_degree(&factor, factor_degree)?;
        pending.push(right);
        pending.push(left);
    }

    output.sort_by(|left, right| left.as_packed().cmp(right.as_packed()));
    Ok(output)
}

fn square_free_recursive<F: FieldBuffer>(
    polynomial: &Polynomial<F>,
    multiplicity_scale: usize,
    output: &mut Vec<SquareFreeFactor<F>>,
) -> Result<(), SquareFreeFactorizationError> {
    if polynomial.degree().is_none_or(|degree| degree == 0) {
        return Ok(());
    }
    let derivative = polynomial.formal_derivative()?;
    if derivative.is_zero() {
        let root = characteristic_root(polynomial)?;
        let scale = multiplicity_scale
            .checked_mul(characteristic_usize::<F>())
            .unwrap_or_else(|| {
                panic!("square_free_factorization: square-free factor multiplicity exceeds the address space")
            });
        return square_free_recursive(&root, scale, output);
    }

    let mut repeated = polynomial.gcd(&derivative)?;
    let mut residual = polynomial
        .divide_exact(&repeated)
        .map_err(DivisionError::into_allocation)?;
    let mut multiplicity = 1_usize;
    while !residual.is_one() {
        let shared = residual.gcd(&repeated)?;
        let factor = residual
            .divide_exact(&shared)
            .map_err(DivisionError::into_allocation)?;
        if !factor.is_one() {
            let full_multiplicity =
                multiplicity
                    .checked_mul(multiplicity_scale)
                    .unwrap_or_else(|| {
                        panic!("square_free_factorization: square-free factor multiplicity exceeds the address space")
                    });
            push_square_free(output, factor, full_multiplicity)?;
        }
        residual = shared;
        repeated = repeated
            .divide_exact(&residual)
            .map_err(DivisionError::into_allocation)?;
        multiplicity = multiplicity.checked_add(1).unwrap_or_else(|| {
            panic!("square_free_factorization: square-free factor multiplicity exceeds the address space")
        });
    }

    if !repeated.is_one() {
        let root = characteristic_root(&repeated)?;
        let scale = multiplicity_scale
            .checked_mul(characteristic_usize::<F>())
            .unwrap_or_else(|| {
                panic!("square_free_factorization: square-free factor multiplicity exceeds the address space")
            });
        square_free_recursive(&root, scale, output)?;
    }
    Ok(())
}

fn characteristic_root<F: FieldBuffer>(
    polynomial: &Polynomial<F>,
) -> Result<Polynomial<F>, SquareFreeFactorizationError> {
    let characteristic = characteristic::<F>();
    let step = characteristic_usize::<F>();
    let degree = polynomial
        .degree()
        .expect("a characteristic root was requested for a nonzero polynomial");
    let count = degree / step + 1;
    let mut coefficients = try_zeroed::<Elem<F>>("characteristic-root coefficients", count)?;
    // The exponent stays in `u128` end to end: `ORDER / p` can exceed the
    // `u64` range, and `pow` takes the full ordinal range.
    let root_exponent = F::ORDER / u128::from(characteristic);
    for source_degree in 0..=degree {
        let coefficient = polynomial.coefficient(source_degree);
        if source_degree.is_multiple_of(step) {
            coefficients[source_degree / step] = coefficient.pow(root_exponent);
        } else {
            debug_assert!(coefficient.is_zero());
        }
    }
    Ok(Polynomial::from_coefficients(&coefficients)?)
}

fn ensure_square_free<F: FieldBuffer>(
    polynomial: &Polynomial<F>,
) -> Result<(), DistinctDegreeFactorizationError> {
    let derivative = polynomial.formal_derivative()?;
    if derivative.is_zero() || !polynomial.gcd(&derivative)?.is_one() {
        Err(DistinctDegreeFactorizationError::NotSquareFree(
            NotSquareFreeError,
        ))
    } else {
        Ok(())
    }
}

/// Pseudo-random Cantor–Zassenhaus draws before the exhaustive sweep.
const PSEUDORANDOM_DRAWS: usize = 64;

/// A split of one equal-degree factor: the proper divisor and its exact
/// cofactor.
type Split<F> = (Polynomial<F>, Polynomial<F>);

fn split_equal_degree<F: FieldBuffer>(
    factor: &Polynomial<F>,
    irreducible_degree: usize,
) -> Result<Split<F>, EqualDegreeFactorizationError> {
    if characteristic::<F>() == 2 {
        split_binary_equal_degree(factor, irreducible_degree)
    } else {
        split_odd_equal_degree(factor, irreducible_degree)
    }
}

/// Try one candidate against `factor`: a direct common divisor first, then
/// the characteristic's splitting trace or character. Returns `None` when
/// the candidate separates nothing.
fn split_with_candidate<F: FieldBuffer>(
    factor: &Polynomial<F>,
    candidate: &Polynomial<F>,
    irreducible_degree: usize,
) -> Result<Option<Split<F>>, EqualDegreeFactorizationError> {
    let factor_degree = factor
        .degree()
        .expect("equal-degree splitting received a nonzero factor");
    let direct = factor.gcd(candidate)?;
    if is_proper_factor(&direct, factor_degree) {
        let quotient = factor
            .divide_exact(&direct)
            .map_err(DivisionError::into_allocation)?;
        return Ok(Some((direct, quotient)));
    }

    let separator = if characteristic::<F>() == 2 {
        absolute_trace(candidate, factor, irreducible_degree)?
    } else {
        quadratic_character(candidate, factor, irreducible_degree)?.sub(&Polynomial::one()?)?
    };
    let divisor = factor.gcd(&separator)?;
    if is_proper_factor(&divisor, factor_degree) {
        let quotient = factor
            .divide_exact(&divisor)
            .map_err(DivisionError::into_allocation)?;
        return Ok(Some((divisor, quotient)));
    }
    Ok(None)
}

/// Split over a binary field by sweeping the bounded trace-basis set.
///
/// The candidates are `from_index(1 << i) · X^k` for `i < F::DEGREE` and
/// `1 <= k < factor degree`. The coordinate unit vectors span the
/// coefficient field over GF(2), so these monomials span the whole
/// quotient algebra `F[X]/(factor)` up to constants. Constants are never
/// candidates: a constant's absolute trace is the same on every
/// equal-degree component, so a constant candidate separates nothing. For
/// two distinct irreducible components the difference of their
/// absolute-trace functionals is a nonzero linear functional, and a
/// spanning set cannot lie inside its kernel, so some candidate
/// separates that pair: the sweep splits within `F::DEGREE · degree`
/// candidates and never needs a fallback.
fn split_binary_equal_degree<F: FieldBuffer>(
    factor: &Polynomial<F>,
    irreducible_degree: usize,
) -> Result<Split<F>, EqualDegreeFactorizationError> {
    let factor_degree = factor
        .degree()
        .expect("equal-degree splitting received a nonzero factor");
    let extension_degree = usize::try_from(F::DEGREE).expect("field extension degree fits usize");
    for monomial_degree in 1..factor_degree {
        for unit in 0..extension_degree {
            let candidate = basis_monomial::<F>(unit, monomial_degree)?;
            if let Some(split) = split_with_candidate(factor, &candidate, irreducible_degree)? {
                return Ok(split);
            }
        }
    }
    unreachable!("the trace basis exhausts only after separating every equal-degree factor")
}

/// The monomial `from_index(1 << unit) · X^degree`.
fn basis_monomial<F: FieldBuffer>(
    unit: usize,
    monomial_degree: usize,
) -> Result<Polynomial<F>, EqualDegreeFactorizationError> {
    let mut coefficients = try_zeroed::<Elem<F>>("factorization candidate", monomial_degree + 1)?;
    coefficients[monomial_degree] =
        Elem::<F>::from_index(1_u128 << unit).expect("a unit index below the field order");
    Ok(Polynomial::from_coefficients(&coefficients)?)
}

/// Split over an odd-characteristic field: up to 64 fixed pseudo-random
/// Cantor–Zassenhaus candidates, then the exhaustive digit-reversed sweep.
///
/// Each draw is a pseudo-random polynomial of degree below the factor
/// degree, its coefficients read from a fixed-seed LCG over the whole
/// element index range. The stream restarts from a fixed seed for every
/// split, so the draws are the same sequence for every input and no
/// per-input success probability holds. The exhaustive digit-reversed
/// sweep then runs as a deterministic fallback: it contains every monic
/// candidate of degree at most the irreducible degree, hence each
/// irreducible factor itself, so it always splits; its worst case grows as
/// the field order raised to the factor degree.
fn split_odd_equal_degree<F: FieldBuffer>(
    factor: &Polynomial<F>,
    irreducible_degree: usize,
) -> Result<Split<F>, EqualDegreeFactorizationError> {
    if let Some(split) = pseudorandom_split(factor, irreducible_degree)? {
        return Ok(split);
    }
    split_by_sweep(factor, irreducible_degree)
}

/// The bounded pseudo-random Cantor–Zassenhaus stage over an
/// odd-characteristic field: at most [`PSEUDORANDOM_DRAWS`] candidates
/// read from a fresh fixed-seed stream. Returns `None` when every draw
/// separates nothing, handing the split to the exhaustive sweep.
fn pseudorandom_split<F: FieldBuffer>(
    factor: &Polynomial<F>,
    irreducible_degree: usize,
) -> Result<Option<Split<F>>, EqualDegreeFactorizationError> {
    let factor_degree = factor
        .degree()
        .expect("equal-degree splitting received a nonzero factor");
    let mut stream = CandidateStream::new();
    for _ in 0..PSEUDORANDOM_DRAWS {
        let candidate = stream_candidate::<F>(&mut stream, factor_degree)?;
        if let Some(split) = split_with_candidate(factor, &candidate, irreducible_degree)? {
            return Ok(Some(split));
        }
    }
    Ok(None)
}

/// The exhaustive digit-reversed fallback sweep over an odd-characteristic
/// field.
///
/// Every monic candidate of degree at most the factor degree, in
/// digit-reversed index order, runs against [`split_with_candidate`]. The
/// sweep contains each irreducible factor itself, so it always splits;
/// its worst case grows as the field order raised to the factor degree,
/// which is why the bounded pseudo-random stage runs first.
fn split_by_sweep<F: FieldBuffer>(
    factor: &Polynomial<F>,
    irreducible_degree: usize,
) -> Result<Split<F>, EqualDegreeFactorizationError> {
    let factor_degree = factor
        .degree()
        .expect("equal-degree splitting received a nonzero factor");
    let mut digits = try_zeroed::<u128>("factorization candidate digits", factor_degree)?;
    loop {
        for candidate_degree in 1..=factor_degree {
            let candidate = candidate_polynomial::<F>(&digits, candidate_degree)?;
            if let Some(split) = split_with_candidate(factor, &candidate, irreducible_degree)? {
                return Ok(split);
            }
        }
        assert!(
            increment_digits(&mut digits, F::ORDER),
            "the complete candidate set contains an equal-degree separator"
        );
    }
}

/// The next pseudo-random candidate: `coefficient_count` coefficients read
/// from the stream, so the degree stays below the factor degree.
fn stream_candidate<F: FieldBuffer>(
    stream: &mut CandidateStream,
    coefficient_count: usize,
) -> Result<Polynomial<F>, EqualDegreeFactorizationError> {
    let mut coefficients = try_zeroed::<Elem<F>>("factorization candidate", coefficient_count)?;
    for coefficient in &mut coefficients {
        *coefficient = stream.element::<F>();
    }
    Ok(Polynomial::from_coefficients(&coefficients)?)
}

/// Fixed-seed pseudo-random candidate stream for Cantor–Zassenhaus splits.
///
/// A 128-bit LCG in the shape of `fgf`'s `noise` generator: the same
/// multiplier and increment, widened to the element index range so every
/// draw ranges over the whole field. A candidate stream confined to any
/// Frobenius-stable substructure — a base-field line, base-field
/// coefficients — cannot separate conjugate-twisted factor pairs; draws
/// over the full index range are not so confined.
struct CandidateStream(u128);

impl CandidateStream {
    const SEED: u128 = 1;
    const MULTIPLIER: u128 = 6_364_136_223_846_793_005;
    const INCREMENT: u128 = 1_442_695_040_888_963_407;

    fn new() -> Self {
        Self(Self::SEED)
    }

    fn element<F: FieldBuffer>(&mut self) -> Elem<F> {
        self.0 = self
            .0
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(Self::INCREMENT);
        Elem::<F>::from_index(self.0 % F::ORDER).expect("a residue below the field order")
    }
}

fn candidate_polynomial<F: FieldBuffer>(
    digits: &[u128],
    degree: usize,
) -> Result<Polynomial<F>, EqualDegreeFactorizationError> {
    let mut coefficients = try_zeroed::<Elem<F>>("factorization candidate", degree + 1)?;
    for (coefficient, &digit) in coefficients[..degree].iter_mut().zip(digits) {
        *coefficient = digit_element::<F>(digit);
    }
    coefficients[degree] = Elem::<F>::ONE;
    Ok(Polynomial::from_coefficients(&coefficients)?)
}

/// The candidate element named by a digit below the field order in the
/// exhaustive fallback sweep.
///
/// The digit is read as the little-endian base-characteristic numeral it
/// names and re-read with its digits reversed before
/// [`FieldElem::from_index`]. Plain index order would spend the entire
/// prime-subfield prefix of the fallback inside the base field, and a
/// base-field-rational input splits into Frobenius-conjugate factor pairs
/// that no base-field candidate separates: the fallback would stall for
/// base-field-order many rounds. The reversal is a bijection of the index
/// range, so the candidate set is unchanged and the fallback reaches
/// outside the base field immediately. Candidate enumeration never reads a
/// field generator and works over every presentation.
fn digit_element<F: FieldBuffer>(digit: u128) -> Elem<F> {
    let characteristic = u128::from(characteristic::<F>());
    let degree = <F as Field>::DEGREE;
    let mut reversed = 0_u128;
    let mut rest = digit;
    for _ in 0..degree {
        let low = rest % characteristic;
        rest /= characteristic;
        reversed = reversed * characteristic + low;
    }
    Elem::<F>::from_index(reversed).expect("reversed digit below the field order")
}

fn increment_digits(digits: &mut [u128], radix: u128) -> bool {
    for digit in digits {
        *digit += 1;
        if *digit != radix {
            return true;
        }
        *digit = 0;
    }
    false
}

fn absolute_trace<F: FieldBuffer>(
    candidate: &Polynomial<F>,
    modulus: &Polynomial<F>,
    irreducible_degree: usize,
) -> Result<Polynomial<F>, EqualDegreeFactorizationError> {
    let rounds = usize::try_from(F::ORDER.trailing_zeros())
        .ok()
        .and_then(|extension| extension.checked_mul(irreducible_degree))
        .unwrap_or_else(|| {
            panic!("absolute_trace: absolute-trace rounds exceeds the address space")
        });
    let mut term = candidate
        .remainder(modulus)
        .map_err(RemainderError::into_allocation)?;
    let mut trace = Polynomial::zero();
    for _ in 0..rounds {
        trace.add_assign(&term)?;
        term = term
            .square_mod(modulus)
            .map_err(RemainderError::into_allocation)?;
    }
    Ok(trace)
}

fn quadratic_character<F: FieldBuffer>(
    candidate: &Polynomial<F>,
    modulus: &Polynomial<F>,
    irreducible_degree: usize,
) -> Result<Polynomial<F>, EqualDegreeFactorizationError> {
    let half_base_order = (F::ORDER - 1) / 2;
    let mut term = candidate
        .pow_mod(half_base_order, modulus)
        .map_err(RemainderError::into_allocation)?;
    let mut character = term.clone();
    for _ in 1..irreducible_degree {
        term = term
            .pow_mod(F::ORDER, modulus)
            .map_err(RemainderError::into_allocation)?;
        character = character
            .multiply_mod(&term, modulus)
            .map_err(RemainderError::into_allocation)?;
    }
    Ok(character)
}

fn is_proper_factor<F: FieldBuffer>(factor: &Polynomial<F>, parent_degree: usize) -> bool {
    factor
        .degree()
        .is_some_and(|degree| degree != 0 && degree != parent_degree)
}

/// The characteristic narrowed to `usize` through a checked conversion, so
/// a 32-bit target rejects rather than truncates.
fn characteristic_usize<F: Field>() -> usize {
    usize::try_from(characteristic::<F>()).unwrap_or_else(|_| {
        panic!("characteristic_usize: field characteristic exceeds the address space")
    })
}

fn push_square_free<F: FieldBuffer>(
    output: &mut Vec<SquareFreeFactor<F>>,
    factor: Polynomial<F>,
    multiplicity: usize,
) -> Result<(), SquareFreeFactorizationError> {
    reserve_one(output, "square-free factors")?;
    output.push(SquareFreeFactor {
        factor,
        multiplicity,
    });
    Ok(())
}

fn push_group<F: FieldBuffer>(
    output: &mut Vec<DistinctDegreeFactor<F>>,
    factor: Polynomial<F>,
    factor_degree: usize,
) -> Result<(), DistinctDegreeFactorizationError> {
    reserve_one(output, "distinct-degree factors")?;
    output.push(DistinctDegreeFactor {
        factor,
        factor_degree,
    });
    Ok(())
}

fn reserve_polynomials<F: FieldBuffer>(
    values: &mut Vec<Polynomial<F>>,
    capacity: usize,
    context: &'static str,
) -> Result<(), AllocationError> {
    if values.capacity() < capacity {
        let additional = capacity - values.capacity();
        crate::geometry::checked_capacity::<Polynomial<F>>(context, capacity);
        values
            .try_reserve_exact(additional)
            .map_err(|_| AllocationError {
                context,
                elements: capacity,
                element_size: core::mem::size_of::<Polynomial<F>>(),
            })?;
    }
    Ok(())
}

fn reserve_one<T>(values: &mut Vec<T>, context: &'static str) -> Result<(), AllocationError> {
    let elements = values.len().saturating_add(1);
    crate::geometry::checked_capacity::<T>(context, elements);
    values.try_reserve(1).map_err(|_| AllocationError {
        context,
        elements,
        element_size: core::mem::size_of::<T>(),
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use fgf::FiniteField;
    use fgf::extension::{Components, Extension, ExtensionSpec, Relation};

    /// Test-local GF(49) = GF(7)[t]/(t² − 3): a small odd-characteristic
    /// extension whose Frobenius map negates `t`, so base-field-rational
    /// inputs split into conjugate pairs that no base-field candidate
    /// separates.
    struct SweepFieldSpec;
    impl ExtensionSpec<2> for SweepFieldSpec {
        type Base = FiniteField<7, 1>;
        type Storage = Components;
        const NAME: &'static str = "GF(49) factor sweep";
        // `t^2 - 3`: constant coefficient `4 = -3` first, then the linear
        // coefficient.
        const RELATION: Relation = Relation::from_coordinates(&[4, 0]);
    }

    /// GF(49) over [`SweepFieldSpec`]; elements are named by their
    /// presentation index `a + 7·b` for `a + b·t`.
    type SweepField = FiniteField<7, 2, Extension<SweepFieldSpec, 2>>;

    fn element(index: u128) -> Elem<SweepField> {
        Elem::<SweepField>::from_index(index).expect("index below the field order")
    }

    /// Both halves of a split, in the canonical packed order the public
    /// surface sorts by.
    fn sorted_split(split: Split<SweepField>) -> [Polynomial<SweepField>; 2] {
        let (left, right) = split;
        let mut pair = [left, right];
        pair.sort_by(|left, right| left.as_packed().cmp(right.as_packed()));
        pair
    }

    #[test]
    fn increment_digits_carries_between_digits() {
        let mut digits = [6_u128, 1];
        assert!(increment_digits(&mut digits, 7));
        assert_eq!(digits, [0, 2]);
        let mut digits = [1_u128];
        assert!(increment_digits(&mut digits, 3));
        assert_eq!(digits, [2]);
    }

    #[test]
    fn increment_digits_wraps_at_the_radix_end() {
        let mut digits = [6_u128, 6];
        assert!(!increment_digits(&mut digits, 7));
        assert_eq!(digits, [0, 0]);
        let mut digits = [2_u128];
        assert!(!increment_digits(&mut digits, 3));
        assert_eq!(digits, [0]);
    }

    /// The sweep on a base-field-rational quadratic reaches outside the
    /// base field and returns the exact conjugate-twisted linear pair.
    #[test]
    fn sweep_separates_conjugate_twisted_linear_pair() {
        // 3 is a quadratic nonresidue mod 7, so Frobenius negates `t` and
        // the roots `3 + 5·t` and `3 − 5·t` of `X² + X + 4` are conjugate;
        // no candidate with base-field coefficients separates them.
        let first = element(3 + 5 * 7);
        let second = element(3 + 2 * 7);
        let polynomial = Polynomial::<SweepField>::one()
            .expect("one")
            .multiply_x_plus(first.neg())
            .expect("linear factor")
            .multiply_x_plus(second.neg())
            .expect("linear factor");
        let expected = [
            Polynomial::<SweepField>::from_coefficients(&[first.neg(), Elem::<SweepField>::ONE])
                .expect("linear factor"),
            Polynomial::<SweepField>::from_coefficients(&[second.neg(), Elem::<SweepField>::ONE])
                .expect("linear factor"),
        ];
        let split = split_by_sweep::<SweepField>(&polynomial, 1).expect("the sweep splits");
        assert_eq!(sorted_split(split), expected);
    }

    /// The sweep on a product of two irreducible quadratics returns the
    /// exact pair, so an irreducible-degree-two sweep terminates in the
    /// equal-degree stage.
    #[test]
    fn sweep_separates_pair_of_irreducible_quadratics() {
        // `X² + (1 + t)` and `X² + (3 + t)` have no root in GF(49).
        let first = Polynomial::<SweepField>::from_coefficients(&[
            element(1 + 7),
            Elem::<SweepField>::ZERO,
            Elem::<SweepField>::ONE,
        ])
        .expect("quadratic");
        let second = Polynomial::<SweepField>::from_coefficients(&[
            element(3 + 7),
            Elem::<SweepField>::ZERO,
            Elem::<SweepField>::ONE,
        ])
        .expect("quadratic");
        assert!(first.is_irreducible().expect("irreducibility"));
        assert!(second.is_irreducible().expect("irreducibility"));
        let polynomial = first.multiply(&second).expect("square-free product");
        let split = split_by_sweep::<SweepField>(&polynomial, 2).expect("the sweep splits");
        assert_eq!(sorted_split(split), [first, second]);
    }

    /// The fixed 64-draw pseudo-random stage separates the regression
    /// pairs, so the exhaustive sweep stays dormant for them. A change
    /// that starves the stream of separators fails here instead of
    /// falling into the sweep.
    #[test]
    fn pseudorandom_stage_separates_the_regression_pairs() {
        let first = element(3 + 5 * 7);
        let second = element(3 + 2 * 7);
        let linear_pair = Polynomial::<SweepField>::one()
            .expect("one")
            .multiply_x_plus(first.neg())
            .expect("linear factor")
            .multiply_x_plus(second.neg())
            .expect("linear factor");
        let first_quadratic = Polynomial::<SweepField>::from_coefficients(&[
            element(1 + 7),
            Elem::<SweepField>::ZERO,
            Elem::<SweepField>::ONE,
        ])
        .expect("quadratic");
        let second_quadratic = Polynomial::<SweepField>::from_coefficients(&[
            element(3 + 7),
            Elem::<SweepField>::ZERO,
            Elem::<SweepField>::ONE,
        ])
        .expect("quadratic");
        let quadratic_pair = first_quadratic
            .multiply(&second_quadratic)
            .expect("square-free product");

        assert!(
            pseudorandom_split::<SweepField>(&linear_pair, 1)
                .expect("pseudo-random split")
                .is_some()
        );
        assert!(
            pseudorandom_split::<SweepField>(&quadratic_pair, 2)
                .expect("pseudo-random split")
                .is_some()
        );
    }
}
