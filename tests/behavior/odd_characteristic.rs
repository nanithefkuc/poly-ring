//! Odd-characteristic behavior against independent oracles.
//!
//! Every generic operation here also exists for binary fields, where
//! addition and subtraction coincide. These instantiations pin the
//! sign-carrying paths — Newton denominators, root signs, and Hasse
//! factors — that characteristic two cannot distinguish.

use crate::fields::{Goldilocks, Mersenne31, QuadGoldilocks, QuadMersenne31, characteristic};
use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};
use poly_ring::{
    DuplicatePointError, derivative::DerivativePlan, eval::DomainScratch, eval::EvaluationDomain,
    eval::NewtonBasis, eval::interpolate_lagrange, eval::interpolate_newton, poly::Polynomial,
    poly::PolynomialField, poly::binomial, roots::BaseFieldRoots, roots::base_field_roots,
};

use crate::oracles;

const M31_P: u128 = 2_147_483_647;

fn m31(value: u32) -> Elem<Mersenne31> {
    Elem::<Mersenne31>::from_raw(value)
}

fn gld(value: u64) -> Elem<Goldilocks> {
    Elem::<Goldilocks>::from_raw(value)
}

/// Newton and Lagrange interpolation reproduce the values at every support
/// point, agree with each other, and the Newton vanishing polynomial
/// vanishes over the support. The support must contain a negated pair and
/// a zero: a Newton basis whose duplicate detection confuses `a` with
/// `−a` builds a wrong interpolation over odd characteristics.
fn assert_interpolation_signs<F: PolynomialField>(points: &[Elem<F>], seed: u64) {
    let values = oracles::noise::<F>(points.len(), seed);
    let newton = interpolate_newton::<F>(points, &values).expect("newton");
    let lagrange = interpolate_lagrange::<F>(points, &values).expect("lagrange");
    assert_eq!(newton, lagrange);
    for (point, value) in points.iter().zip(&values) {
        assert_eq!(newton.evaluate(*point), *value);
    }
    let basis = NewtonBasis::<F>::new(points).expect("basis");
    for point in points {
        assert!(basis.vanishing().evaluate(*point).is_zero());
    }
}

#[test]
fn interpolation_carries_signs_over_mersenne31() {
    // 5 and −5 are distinct points, and 0 is legal last support.
    let points = [m31(5), m31(5).neg(), m31(3), m31(123_456_789), m31(0)];
    assert_interpolation_signs::<Mersenne31>(&points, 0x0DD_0001);

    // A negated pair is not a duplicate, and a true duplicate still is.
    let negated = [m31(7), m31(7).neg()];
    assert!(NewtonBasis::<Mersenne31>::new(&negated).is_ok());
    assert!(matches!(
        NewtonBasis::<Mersenne31>::new(&[m31(7), m31(7)]),
        Err(poly_ring::ArbitraryDomainError::DuplicatePoint(
            DuplicatePointError {
                first: 0,
                second: 1
            }
        ))
    ));
}

#[test]
fn interpolation_carries_signs_over_goldilocks() {
    let points = [gld(5), gld(5).neg(), gld(3), gld(1 << 40), gld(0)];
    assert_interpolation_signs::<Goldilocks>(&points, 0x0DD_0002);
}

/// Planted linear factors `X − r` are recovered as roots, in canonical key
/// order, and every extracted root annihilates the polynomial.
fn assert_planted_roots<F: PolynomialField>(planted: &[Elem<F>]) {
    let mut polynomial = Polynomial::<F>::one().expect("one");
    for root in planted {
        polynomial = polynomial
            .multiply_x_plus(root.neg())
            .expect("linear factor");
    }
    let roots = base_field_roots(&polynomial)
        .expect("roots")
        .into_finite()
        .expect("finite root set");
    assert_eq!(roots.as_slice(), planted);
    for root in &roots {
        assert!(polynomial.evaluate(*root).is_zero());
    }
}

#[test]
fn base_field_roots_carry_signs_over_mersenne31() {
    let mut planted = [m31(2), m31(9), m31(1 << 20), m31(M31_P as u32 - 1)];
    planted.sort_by_key(|root| root.to_raw());
    assert_planted_roots::<Mersenne31>(&planted);
}

#[test]
fn base_field_roots_carry_signs_over_goldilocks() {
    let mut planted = [gld(2), gld(9), gld(1 << 40)];
    planted.sort_by_key(|root| root.to_raw());
    assert_planted_roots::<Goldilocks>(&planted);
}

/// The Hasse derivative and its point evaluation match the binomial
/// definition `D^[s]f(x) = Σ_d C(d, s)·c_d·x^(d−s)` computed coefficient by
/// coefficient. The definition is exact in every characteristic; the
/// multiplicity-≥-characteristic vanishing case needs a small odd
/// characteristic, which no `fgf` prime field provides.
fn assert_hasse_matches_binomials<F: PolynomialField>(point: Elem<F>, seed: u64) {
    let order = 3;
    let polynomial = oracles::noise_poly::<F>(12, seed);
    let plan = DerivativePlan::<F>::new(order, 12).expect("plan");
    let coefficients: Vec<Elem<F>> = (0..12)
        .map(|degree| polynomial.coefficient(degree))
        .collect();
    let mut output = vec![Elem::<F>::ZERO; 9];
    plan.apply_into(&coefficients, &mut output)
        .expect("derivative");
    for (output_degree, slot) in output.iter().enumerate() {
        let source = output_degree + order;
        let expected = coefficients[source].mul(binomial::<F>(source, order));
        assert_eq!(*slot, expected);
    }

    let mut expected = Elem::<F>::ZERO;
    let mut power = Elem::<F>::ONE;
    for (degree, coefficient) in coefficients.iter().enumerate().skip(order) {
        expected = expected.add(coefficient.mul(binomial::<F>(degree, order)).mul(power));
        power = power.mul(point);
    }
    assert_eq!(polynomial.evaluate_hasse(point, order), expected);
}

#[test]
fn hasse_derivatives_match_binomials_over_mersenne31() {
    assert_hasse_matches_binomials::<Mersenne31>(m31(123_456), 0x0DD_0003);
}

#[test]
fn hasse_derivatives_match_binomials_over_goldilocks() {
    assert_hasse_matches_binomials::<Goldilocks>(gld(123_456), 0x0DD_0004);
}

// ---------------------------------------------------------------------------
// Equal-degree splitting termination regressions.
// ---------------------------------------------------------------------------

/// Assert that the two planted linear roots of `(X − first)(X − second)`
/// are recovered exactly, including pairs that no candidate confined to
/// the base-field coefficient line can separate: the digit-reversed sweep
/// must reach candidates whose coefficients leave the base field.
fn assert_two_linear_roots_recover<F: FieldBuffer>(first: Elem<F>, second: Elem<F>) {
    let polynomial = Polynomial::<F>::one()
        .expect("one")
        .multiply_x_plus(first.neg())
        .expect("linear factor")
        .multiply_x_plus(second.neg())
        .expect("linear factor");
    let BaseFieldRoots::Finite(found) = base_field_roots(&polynomial).expect("roots") else {
        panic!("a nonzero polynomial vanished everywhere");
    };
    let mut expected = vec![first, second];
    expected.sort_by_key(|root| root.to_index());
    assert_eq!(found, expected, "the planted root pair was not recovered");
    for root in &found {
        assert!(polynomial.evaluate(*root).is_zero());
    }
}

/// For `t² = n` with `n` a quadratic non-residue, Frobenius maps
/// `t → −t`, and for `r1`, `r2 = −σ(r1)` every candidate on the line
/// `x + c·t` carries the same quadratic character at both roots: the
/// line-by-line sweep never separates the pair.
#[test]
fn twisted_conjugate_pair_splits_over_quad_mersenne31() {
    let p = u128::from(characteristic::<QuadMersenne31>());
    let first = Elem::<QuadMersenne31>::from_index(3 + 5 * p).expect("index below the order");
    let second = first.pow(p).neg();
    assert_two_linear_roots_recover(first, second);
}

#[test]
fn twisted_conjugate_pair_splits_over_quad_goldilocks() {
    let p = u128::from(characteristic::<QuadGoldilocks>());
    let first = Elem::<QuadGoldilocks>::from_index(3 + 5 * p).expect("index below the order");
    let second = first.pow(p).neg();
    assert_two_linear_roots_recover(first, second);
}

/// Roots `a·t` and `b·t` with `a = ⌊p/2⌋`,
/// `b = a − 1`. Every `x + c·t` candidate evaluates to a scalar multiple
/// of `t` at both roots, and the quadratic character of `u·t` is
/// independent of `u`, so the line never separates the pair either.
#[test]
fn t_line_pair_splits_over_quad_goldilocks() {
    let p = u128::from(characteristic::<QuadGoldilocks>());
    let a = p / 2;
    let first = Elem::<QuadGoldilocks>::from_index(a * p).expect("index below the order");
    let second = Elem::<QuadGoldilocks>::from_index((a - 1) * p).expect("index below the order");
    assert_two_linear_roots_recover(first, second);
}

/// An arbitrary-point prime-field domain evaluates through the scalar path
/// with Horner agreement and interpolates back to the input polynomial.
fn assert_prime_domain_round_trip<F: PolynomialField>(points: &[Elem<F>], seed: u64) {
    let polynomial = oracles::noise_poly::<F>(points.len() - 1, seed);
    let domain = EvaluationDomain::<F>::arbitrary(points.to_vec()).expect("domain");
    let mut scratch = DomainScratch::<F>::new();
    let values = domain
        .evaluate(&polynomial, &mut scratch)
        .expect("evaluate");
    for (point, value) in points.iter().zip(&values) {
        assert_eq!(*value, polynomial.evaluate(*point));
    }
    let interpolant = domain
        .interpolate(&values, &mut scratch)
        .expect("interpolate");
    assert_eq!(interpolant, polynomial);
}

#[test]
fn arbitrary_domain_agrees_with_horner_over_mersenne31() {
    let points = [
        m31(0),
        m31(1),
        m31(5),
        m31(5).neg(),
        m31(123),
        m31(1 << 20),
        m31(77),
        m31(3),
    ];
    assert_prime_domain_round_trip::<Mersenne31>(&points, 0x0DD_0003);
}

#[test]
fn arbitrary_domain_agrees_with_horner_over_goldilocks() {
    let points = [
        gld(0),
        gld(1),
        gld(5),
        gld(5).neg(),
        gld(123),
        gld(1 << 40),
        gld(77),
        gld(3),
    ];
    assert_prime_domain_round_trip::<Goldilocks>(&points, 0x0DD_0004);
}
