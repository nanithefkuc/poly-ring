//! The public polynomial surface against the naive oracles.

use crate::fields::{
    FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf8B, Gf12, Gf16, Gf32, Gf64, Goldilocks,
    Mersenne31, QuadMersenne31,
};
use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::internals::karatsuba_multiply;
use poly_ring::{
    DivisionByZeroError, DivisionError, NonExactDivisionError, RemainderError, XPowerDivisionError,
    poly::Polynomial, poly::binomial,
};

use crate::oracles;
use oracles::{naive_div_rem, naive_evaluate, naive_gcd_ext, naive_multiply, noise, noise_poly};

#[test]
fn product_coefficient_matches_full_product() {
    fn check<F: FieldBuffer>() {
        let one = Elem::<F>::ONE;
        let zero = Elem::<F>::ZERO;
        let long = Polynomial::from_coefficients(&[one, zero, one, zero, zero, one]).unwrap();
        let short = Polynomial::from_coefficients(&[one, zero, one.neg()]).unwrap();
        let empty = Polynomial::zero();
        let constant = Polynomial::constant(one).unwrap();
        let dense_left = noise_poly::<F>(16, 0x5EED_0001);
        let dense_right = noise_poly::<F>(8, 0x5EED_0002);
        for (left, right) in [
            (&long, &short),
            (&short, &long),
            (&long, &constant),
            (&long, &empty),
            (&empty, &long),
            (&dense_left, &dense_right),
        ] {
            let full = left.multiply(right).unwrap();
            assert_eq!(full, naive_multiply(left, right));
            let end = left.coefficient_count() + right.coefficient_count();
            for degree in (0..=end).chain([usize::MAX]) {
                assert!(
                    left.product_coefficient(right, degree) == full.coefficient(degree),
                    "{}: degree {degree} for {} × {} coefficients",
                    core::any::type_name::<F>(),
                    left.coefficient_count(),
                    right.coefficient_count(),
                );
            }
        }
    }

    check::<Gf8B>();
    check::<Gf16>();
    check::<Mersenne31>();
    check::<Goldilocks>();
}

fn assert_ring_identities<F: FieldBuffer>() {
    let p = oracles::noise_poly::<F>(11, 0x5EED_0001);
    let q = oracles::noise_poly::<F>(7, 0x5EED_0002);
    let scale = noise::<F>(1, 0x5EED_0003)[0];

    // Product tiers: schoolbook, Karatsuba, and the naive convolution are
    // byte-identical.
    let schoolbook = p
        .multiply_truncated(&q, p.coefficient_count() + q.coefficient_count())
        .expect("schoolbook product");
    let dispatched = p.multiply(&q).expect("dispatched product");
    assert_eq!(schoolbook, naive_multiply(&p, &q));
    assert_eq!(dispatched, naive_multiply(&p, &q));
    let karatsuba = karatsuba_multiply(&p, &q).expect("karatsuba product");
    assert_eq!(karatsuba, naive_multiply(&p, &q));

    // Additive identities at random points.
    let sum = p.add(&q).expect("sum");
    let axpy = p.add_scaled(scale, &q).expect("axpy");
    for seed in 0..5 {
        let point = noise::<F>(1, 0x7000 + seed)[0];
        assert_eq!(
            sum.evaluate(point),
            naive_evaluate(&p, point).add(naive_evaluate(&q, point))
        );
        assert_eq!(
            axpy.evaluate(point),
            naive_evaluate(&p, point).add(scale.mul(naive_evaluate(&q, point)))
        );
        assert_eq!(
            dispatched.evaluate(point),
            naive_evaluate(&p, point).mul(naive_evaluate(&q, point))
        );
        assert_eq!(
            p.shifted(3).expect("shift").evaluate(point),
            point.pow(3).mul(naive_evaluate(&p, point))
        );
    }

    // Division identity: a = q·b + r with deg r < deg b, against the naive
    // multiply for the check.
    let (quotient, remainder) = p.div_rem(&q).expect("division");
    assert!(
        remainder
            .degree()
            .is_none_or(|degree| degree < q.degree().unwrap_or(0))
            || q.is_zero(),
        "remainder degree must fall below the divisor"
    );
    let reconstructed = naive_multiply(&quotient, &q);
    assert_eq!(reconstructed.add(&remainder).expect("reconstruction"), p);

    // Exact division round trip.
    let product = p.multiply(&q).expect("product");
    assert_eq!(product.divide_exact(&p).expect("exact"), q);
    assert_eq!(product.divide_exact(&q).expect("exact"), p);
    assert_eq!(
        p.divide_exact(&q),
        Err(DivisionError::NonExactDivision(NonExactDivisionError))
    );

    // gcd cases: g | a, g | b, and the fixed extremes.
    let common = Polynomial::from_coefficients(&[scale, Elem::<F>::ONE]).expect("common factor");
    let left = common
        .multiply(&oracles::noise_poly::<F>(5, 0x5EED_0010))
        .expect("left");
    let right = common
        .multiply(&oracles::noise_poly::<F>(3, 0x5EED_0011))
        .expect("right");
    let g = left.gcd(&right).expect("gcd");
    assert!(g.degree().is_some_and(|degree| degree >= 1));
    assert!(left.div_rem(&g).expect("div").1.is_zero());
    assert!(right.div_rem(&g).expect("div").1.is_zero());
    assert_eq!(p.gcd(&Polynomial::zero()).expect("gcd"), p.monic());
    assert_eq!(p.gcd(&p).expect("gcd"), p.monic());

    // Extended gcd: Bézout identity via the naive multiply, cofactor bounds,
    // and agreement with the naive extended Euclid.
    let relation = p.extended_gcd(&q).expect("extended gcd");
    let identity = naive_multiply(&relation.a_cofactor, &p)
        .add(&naive_multiply(&relation.b_cofactor, &q))
        .expect("bézout");
    assert_eq!(identity, relation.gcd);
    assert!(relation.gcd.is_zero() || relation.gcd.monic() == relation.gcd);
    let bound = |coefficient: &Polynomial<F>, limit: Option<usize>| {
        coefficient
            .degree()
            .is_none_or(|degree| limit.is_some_and(|limit| degree <= limit))
    };
    let gcd_degree = relation.gcd.degree().unwrap_or(0);
    assert!(bound(
        &relation.a_cofactor,
        q.degree().and_then(|degree| degree.checked_sub(gcd_degree))
    ));
    assert!(bound(
        &relation.b_cofactor,
        p.degree().and_then(|degree| degree.checked_sub(gcd_degree))
    ));
    let (naive_g, naive_s, naive_t) = naive_gcd_ext(&p, &q);
    assert_eq!(
        (relation.gcd, relation.a_cofactor, relation.b_cofactor),
        (naive_g, naive_s, naive_t)
    );

    // Square equals the naive self-product in every characteristic.
    let squared = p.square().expect("square");
    assert_eq!(squared, naive_multiply(&p, &p));

    // Formal derivative of X^7: coefficient C(7, 1), taken in the field's
    // characteristic.
    let mut powers = vec![Elem::<F>::ZERO; 8];
    powers[7] = Elem::<F>::ONE;
    let x7 = Polynomial::<F>::from_coefficients(&powers).expect("X^7");
    let derivative = x7.formal_derivative().expect("derivative");
    assert_eq!(derivative.coefficient(6), binomial::<F>(7, 1));
    assert_eq!(derivative.coefficient_count(), 7);

    // Canonical form: no constructor or mutating op leaves a high zero.
    let mut truncated = product.clone();
    truncated.truncate(3);
    assert!(
        truncated.is_zero()
            || truncated.coefficient(truncated.degree().unwrap()).is_one()
            || !truncated.coefficient(truncated.degree().unwrap()).is_zero()
    );
    let zeroed = oracles::noise_poly::<F>(4, 0x5EED_0020).scaled(Elem::<F>::ZERO);
    assert!(zeroed.is_zero() && zeroed.coefficient_count() == 0);
}

#[test]
fn ring_identities_hold_across_every_field() {
    assert_ring_identities::<Gf8B>();
    assert_ring_identities::<Gf8B>();
    assert_ring_identities::<Gf16>();
    assert_ring_identities::<Gf32>();
    assert_ring_identities::<Gf64>();
    assert_ring_identities::<FanPaar8>();
    assert_ring_identities::<FanPaar16>();
    assert_ring_identities::<FanPaar32>();
    assert_ring_identities::<FanPaar64>();
    assert_ring_identities::<Goldilocks>();
    assert_ring_identities::<Mersenne31>();
}

#[test]
fn zero_and_unit_edges() {
    let zero = Polynomial::<Gf16>::zero();
    let one = Polynomial::<Gf16>::one().expect("one");
    let p = noise_poly::<Gf16>(4, 0x5EED_0030);

    assert_eq!(zero.degree(), None);
    assert_eq!(zero.monic(), zero);
    assert_eq!(zero.multiply(&p).expect("product"), zero);
    assert_eq!(p.multiply(&zero).expect("product"), zero);
    assert_eq!(one.multiply(&p).expect("product"), p);
    assert_eq!(
        p.div_rem(&zero),
        Err(RemainderError::DivisionByZero(DivisionByZeroError))
    );
    assert_eq!(
        p.divide_exact(&zero),
        Err(DivisionError::DivisionByZero(DivisionByZeroError))
    );
    assert_eq!(p.remainder(&one).expect("remainder"), zero);
    // deg a < deg b: quotient zero, remainder a.
    let small = noise_poly::<Gf16>(2, 0x5EED_0031);
    let (quotient, remainder) = small.div_rem(&p).expect("division");
    assert_eq!(quotient, zero);
    assert_eq!(remainder, small);
    // pow_mod with zero modulus is the explicit zero-divisor error (U6).
    assert_eq!(
        one.pow_mod(1, &zero),
        Err(RemainderError::DivisionByZero(DivisionByZeroError))
    );
    // inv(0) == 0 is inherited, never inferred as a root or pivot.
    assert!(Elem::<Gf16>::ZERO.inv().is_zero());
    let zero_leading = Polynomial::<Gf16>::from_coefficients(&[
        Elem::<Gf16>::ONE,
        Elem::<Gf16>::ZERO,
        Elem::<Gf16>::ZERO,
    ])
    .expect("x");
    assert!(zero_leading.coefficient(2).is_zero());
}

#[test]
fn karatsuba_matches_schoolbook_at_every_size_bucket() {
    for len in [16, 17, 31, 47, 48, 49, 64, 96, 128, 200, 300] {
        let left = noise_poly::<Gf8B>(len, 0x5EED_0040);
        let right = noise_poly::<Gf8B>(len.saturating_sub(1).max(1), 0x5EED_0041);
        let schoolbook = naive_multiply(&left, &right);
        assert_eq!(
            karatsuba_multiply(&left, &right).expect("karatsuba"),
            schoolbook,
            "karatsuba mismatch at operand length {len}"
        );
    }
}

#[test]
fn division_error_paths_preserve_state() {
    let dividend = noise_poly::<Gf16>(6, 0x5EED_0050);
    let _divisor = noise_poly::<Gf16>(2, 0x5EED_0051);
    let mut quotient = Polynomial::<Gf16>::one().expect("one");
    let mut remainder = noise_poly::<Gf16>(3, 0x5EED_0052);

    // Division by zero into reusable outputs leaves them untouched.
    let quotient_before = quotient.clone();
    let remainder_before = remainder.clone();
    assert_eq!(
        dividend.div_rem_into(&Polynomial::zero(), &mut quotient, &mut remainder),
        Err(RemainderError::DivisionByZero(DivisionByZeroError))
    );
    assert_eq!(quotient, quotient_before);
    assert_eq!(remainder, remainder_before);

    // A non-exact X-power division leaves the output untouched.
    let value = Polynomial::<Gf16>::from_coefficients(&[
        Elem::<Gf16>::ONE,
        Elem::<Gf16>::ZERO,
        Elem::<Gf16>::ONE,
    ])
    .expect("1 + X^2");
    let mut out = Polynomial::<Gf16>::one().expect("one");
    let out_before = out.clone();
    assert_eq!(
        value.divide_by_x_power_into(1, &mut out),
        Err(XPowerDivisionError::NonExactDivision(NonExactDivisionError))
    );
    assert_eq!(out, out_before);
}

/// A flat degree-12 field stores each element in a `u16` word with bits at
/// and above the degree as padding. Ingress masks those dirty bits, so a
/// padded lane names the same coefficient as its clean encoding.
#[test]
fn padded_binary_ingress_masks_dirty_padding_bits() {
    let clean = Polynomial::<Gf12>::from_coefficients(&[
        Elem::<Gf12>::from_raw(0x012),
        Elem::<Gf12>::from_raw(0x345),
        Elem::<Gf12>::from_raw(0x0AB),
    ])
    .expect("built");
    let mut dirty = clean.as_packed().to_vec();
    for lane in dirty.as_chunks_mut::<{ Gf12::BYTES }>().0 {
        lane[1] |= 0xF0;
    }

    let rebuilt = Polynomial::<Gf12>::from_packed(dirty.clone()).expect("aligned");
    assert_eq!(rebuilt, clean);
    assert_eq!(rebuilt.degree(), clean.degree());

    let mut assigned = Polynomial::<Gf12>::zero();
    assigned.assign_packed(&dirty).expect("assign packed");
    assert_eq!(assigned, clean);
    assert_eq!(assigned.as_packed(), clean.as_packed());

    // A trailing lane holding only padding bits is zero and is dropped.
    let mut zero_padded = clean.as_packed().to_vec();
    zero_padded.extend_from_slice(&[0x00, 0xF0]);
    let normalized = Polynomial::<Gf12>::from_packed(zero_padded).expect("aligned");
    assert_eq!(normalized, clean);
    assert_eq!(normalized.degree(), clean.degree());
}

/// A partial trailing lane is rejected before the destination is touched:
/// the panic precedes every reservation and write, so a caught panic leaves
/// the polynomial's canonical coefficients unchanged.
#[test]
fn assign_packed_rejects_a_partial_lane_without_mutating() {
    let mut polynomial = Polynomial::<Gf12>::from_coefficients(&[
        Elem::<Gf12>::from_raw(0x007),
        Elem::<Gf12>::from_raw(0x001),
    ])
    .expect("built");
    let before = polynomial.clone();
    let partial = [0x02_u8, 0x00, 0x03];

    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        polynomial.assign_packed(&partial).expect("unreachable");
    }))
    .expect_err("a partial trailing lane must panic");
    let message = panic
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .expect("panic carries a message");
    assert!(message.contains("assign_packed"), "message: {message}");

    assert_eq!(polynomial, before);
    assert_eq!(polynomial.as_packed(), before.as_packed());
}

#[test]
fn packed_buffer_round_trips() {
    let p = noise_poly::<Gf8B>(9, 0x5EED_0060);
    let packed = p.as_packed().to_vec();
    let rebuilt = Polynomial::<Gf8B>::from_packed(packed).expect("aligned");
    assert_eq!(rebuilt, p);
    // A partial trailing element is rejected: only possible with multi-byte
    // elements, so use a 2-byte field.
    let wide = noise_poly::<Gf16>(5, 0x5EED_0061);
    let mut ragged = wide.as_packed().to_vec();
    ragged.push(0);
    assert!(Polynomial::<Gf16>::from_packed(ragged).is_none());
    // A trailing zero coefficient never survives construction.
    let mut padded = p.as_packed().to_vec();
    padded.extend_from_slice(&[0; 2]);
    let normalized = Polynomial::<Gf8B>::from_packed(padded).expect("aligned");
    assert_eq!(normalized, p);
}

// ---------------------------------------------------------------------------
// Odd characteristic
//
// Every identity below is false under the characteristic-two shortcuts the
// ring used to take: XOR recombination, `+a` elimination, coefficient
// spreading, and parity binomials.

#[test]
fn prime_products_match_independent_schoolbook() {
    fn check<F: FieldBuffer>() {
        for (left_len, right_len) in [(1, 1), (2, 3), (7, 5), (48, 48), (97, 60), (300, 211)] {
            let left = noise_poly::<F>(left_len, 0x5EED_0100 + left_len as u64);
            let right = noise_poly::<F>(right_len, 0x5EED_0200 + right_len as u64);
            let expected = naive_multiply(&left, &right);
            assert_eq!(left.multiply(&right).expect("dispatched"), expected);
            assert_eq!(
                karatsuba_multiply(&left, &right).expect("karatsuba"),
                expected,
                "karatsuba mismatch over {} at {left_len}x{right_len}",
                F::NAME
            );
            assert_eq!(
                left.multiply_truncated(&right, left_len + right_len)
                    .expect("schoolbook"),
                expected
            );
        }
    }
    check::<Mersenne31>();
    check::<Goldilocks>();
    check::<QuadMersenne31>();
}

#[test]
fn prime_karatsuba_cancels_the_middle_term() {
    // The Karatsuba middle is `z1 = (a0+a1)(b0+b1) − z0 − z2`. Dropping the
    // two subtractions (the characteristic-two form) leaves `z0 + z2` in the
    // middle block, which this catches on any operand above the recursion
    // base. A monomial pair makes the expected product exact by hand.
    let count = 200;
    let mut left = vec![Elem::<Mersenne31>::ZERO; count];
    let mut right = vec![Elem::<Mersenne31>::ZERO; count];
    left[0] = Elem::<Mersenne31>::ONE;
    left[count - 1] = Elem::<Mersenne31>::ONE;
    right[0] = Elem::<Mersenne31>::ONE;
    right[count - 1] = Elem::<Mersenne31>::ONE;
    let left = Polynomial::<Mersenne31>::from_coefficients(&left).expect("left");
    let right = Polynomial::<Mersenne31>::from_coefficients(&right).expect("right");
    let product = karatsuba_multiply(&left, &right).expect("karatsuba");
    // (1 + X^199)^2 = 1 + 2·X^199 + X^398, and the middle coefficient is two,
    // not zero.
    assert_eq!(product.coefficient(0), Elem::<Mersenne31>::ONE);
    assert_eq!(
        product.coefficient(count - 1),
        Elem::<Mersenne31>::ONE.add(Elem::<Mersenne31>::ONE)
    );
    assert_eq!(product.coefficient(2 * count - 2), Elem::<Mersenne31>::ONE);
    assert_eq!(product, naive_multiply(&left, &right));
}

#[test]
fn prime_square_and_binomial_expansion() {
    // (1 + X)^2 = 1 + 2X + X^2. Coefficient spreading would give 1 + X^2.
    let one = Elem::<Mersenne31>::ONE;
    let two = one.add(one);
    let base = Polynomial::<Mersenne31>::from_coefficients(&[one, one]).expect("1 + X");
    let expected = Polynomial::<Mersenne31>::from_coefficients(&[one, two, one]).expect("expected");
    assert_eq!(base.square().expect("square"), expected);
    assert_eq!(base.multiply(&base).expect("product"), expected);
    let mut reused = Polynomial::<Mersenne31>::one().expect("one");
    base.square_into(&mut reused).expect("square into");
    assert_eq!(reused, expected);
}

#[test]
fn prime_division_satisfies_the_euclidean_identity() {
    fn check<F: FieldBuffer>() {
        for (dividend_len, divisor_len) in [(9, 4), (17, 17), (64, 5), (3, 9)] {
            let dividend = noise_poly::<F>(dividend_len, 0x5EED_0300 + dividend_len as u64);
            let divisor = noise_poly::<F>(divisor_len, 0x5EED_0400 + divisor_len as u64);
            let divisor_degree = divisor.degree().expect("nonzero divisor");
            let (quotient, remainder) = dividend.div_rem(&divisor).expect("division");
            assert!(remainder.degree().is_none_or(|d| d < divisor_degree));
            assert_eq!(
                quotient
                    .multiply(&divisor)
                    .expect("q·g")
                    .add(&remainder)
                    .expect("q·g + r"),
                dividend
            );
            assert_eq!(
                (quotient.clone(), remainder.clone()),
                naive_div_rem(&dividend, &divisor)
            );

            // The reusable entry point agrees coefficient for coefficient.
            let mut reused_quotient = Polynomial::<F>::one().expect("one");
            let mut reused_remainder = noise_poly::<F>(5, 0x5EED_0500);
            dividend
                .div_rem_into(&divisor, &mut reused_quotient, &mut reused_remainder)
                .expect("division into");
            assert_eq!(reused_quotient, quotient);
            assert_eq!(reused_remainder, remainder);
        }
    }
    check::<Mersenne31>();
    check::<Goldilocks>();
    check::<QuadMersenne31>();
    check::<Gf16>();
}

#[test]
fn noncanonical_prime_ingress_is_canonicalized() {
    // A raw lane holding `p` is the field's zero and a raw `p + 3` is three.
    // Storing either verbatim would feed `fgf`'s packed prime kernels a lane
    // they are not defined on, so every ingress point folds it first.
    const MODULUS: u32 = 0x7FFF_FFFF;
    let packed = [MODULUS + 3, 1, MODULUS]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let canonical = Polynomial::<Mersenne31>::from_coefficients(&[
        Elem::<Mersenne31>::from_raw(3),
        Elem::<Mersenne31>::ONE,
    ])
    .expect("canonical");

    let from_packed = Polynomial::<Mersenne31>::from_packed(packed.clone()).expect("aligned");
    assert_eq!(from_packed.coefficient_count(), 2);
    assert_eq!(from_packed.as_packed(), canonical.as_packed());
    let mut assigned_packed = Polynomial::<Mersenne31>::zero();
    assigned_packed
        .assign_packed(&packed)
        .expect("assign packed");
    assert_eq!(assigned_packed.as_packed(), canonical.as_packed());

    // Products over the canonicalized storage stay exact.
    assert_eq!(
        from_packed.multiply(&canonical).expect("product"),
        naive_multiply(&canonical, &canonical)
    );
}

#[test]
fn binomial_follows_the_characteristic_not_the_order() {
    const P: usize = 0x7FFF_FFFF;
    let zero = Elem::<Mersenne31>::ZERO;
    let one = Elem::<Mersenne31>::ONE;
    // Lucas over base-p digits, without materializing a degree-p polynomial.
    assert_eq!(binomial::<Mersenne31>(P, 1), zero);
    assert_eq!(binomial::<Mersenne31>(P, P), one);
    assert_eq!(binomial::<Mersenne31>(P + 1, 1), one);
    assert_eq!(binomial::<Mersenne31>(P + 1, 2), zero);
    assert_eq!(binomial::<Mersenne31>(5, 6), zero);

    // Small coefficients agree with the integers.
    for (upper, lower, expected) in [(0, 0, 1_u64), (4, 2, 6), (6, 3, 20), (10, 5, 252)] {
        let mut embedded = zero;
        for _ in 0..expected {
            embedded = embedded.add(one);
        }
        assert_eq!(binomial::<Mersenne31>(upper, lower), embedded);
    }

    // The extension inherits the base characteristic, not `p²`.
    assert_eq!(
        binomial::<QuadMersenne31>(P, 1),
        Elem::<QuadMersenne31>::ZERO
    );

    // Characteristic two stays the parity rule.
    assert_eq!(binomial::<Gf8B>(4, 2), Elem::<Gf8B>::ZERO);
    assert_eq!(binomial::<Gf8B>(5, 1), Elem::<Gf8B>::ONE);
}

#[test]
fn prime_hasse_derivatives_are_not_repeated_derivatives() {
    // f = 1 + 2X + 3X^2 + 4X^3. D^[2]f = C(2,2)·3 + C(3,2)·4·X = 3 + 12X,
    // while the twice-repeated formal derivative is 6 + 24X.
    let value = |n: u64| {
        let mut element = Elem::<Mersenne31>::ZERO;
        for _ in 0..n {
            element = element.add(Elem::<Mersenne31>::ONE);
        }
        element
    };
    let f = Polynomial::<Mersenne31>::from_coefficients(&[value(1), value(2), value(3), value(4)])
        .expect("f");
    let second = f.hasse_derivative(2).expect("D^[2]");
    assert_eq!(
        second,
        Polynomial::<Mersenne31>::from_coefficients(&[value(3), value(12)]).expect("expected")
    );
    assert_ne!(
        second,
        f.formal_derivative()
            .expect("f'")
            .formal_derivative()
            .expect("f''")
    );
    // Evaluation agrees with the derivative polynomial at the same point.
    for point in [value(0), value(1), value(2), value(7)] {
        assert_eq!(f.evaluate_hasse(point, 2), second.evaluate(point));
        assert_eq!(f.evaluate_hasse(point, 0), f.evaluate(point));
    }
}
