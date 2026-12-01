// `as_chunks::<F::BYTES>()` needs a const generic depending on a
// type parameter, which Rust rejects in const argument position.
#![allow(clippy::chunks_exact_to_as_chunks)]

//! Every `FieldBuffer` presentation through the prepared plans.
//!
//! The measured transform presentations keep their exact-type routes; all
//! other presentations get schoolbook and Karatsuba products and no
//! transform. The fixtures cover flat binary rows with dirty padding,
//! `Normal` and `Cantor` bases, a generic prime residue, `Components`
//! extensions up to 24-byte lanes, and the Hasse plans over a flat binary
//! field and an odd-characteristic extension.

use crate::fields::{
    CubicPrime41, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf8B, Gf8Cantor, Gf8D, Gf8Normal,
    Gf12, Gf16, Gf32, Gf49, Gf64, Goldilocks, Mersenne31, QuadGoldilocks, QuadMersenne31,
};
use crate::oracles;
use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::{
    DerivativePlan, HermitePlan, JetPlan, MultiplicityPlan, Polynomial, PolynomialField,
};

#[cfg(feature = "internals")]
use poly_ring::{
    ConfigError, ConvolutionScratch, ProductError,
    internals::{ProductRoute, multiply_rows_route_into},
    multiply_rows_into,
};

/// Whether this build has transform routes at all.
const FFT: bool = cfg!(feature = "fft");

fn pack_rows<F: FieldBuffer>(coefficients: &[Elem<F>], batch: usize) -> Vec<u8> {
    let mut rows = vec![0_u8; coefficients.len() * batch * F::BYTES];
    for (degree, coefficient) in coefficients.iter().enumerate() {
        for lane in 0..batch {
            let offset = (degree * batch + lane) * F::BYTES;
            F::encode(&mut rows[offset..offset + F::BYTES], *coefficient);
        }
    }
    rows
}

fn lane_polynomial<F: FieldBuffer>(
    output: &[u8],
    rows: usize,
    batch: usize,
    lane: usize,
) -> Polynomial<F> {
    let coefficients: Vec<Elem<F>> = (0..rows)
        .map(|degree| {
            let offset = (degree * batch + lane) * F::BYTES;
            F::decode(&output[offset..offset + F::BYTES])
        })
        .collect();
    Polynomial::from_coefficients(&coefficients).expect("a lane polynomial")
}

fn expected_product<F: FieldBuffer>(left: &[Elem<F>], right: &[Elem<F>]) -> Polynomial<F> {
    let left = Polynomial::from_coefficients(left).expect("left polynomial");
    let right = Polynomial::from_coefficients(right).expect("right polynomial");
    oracles::naive_multiply(&left, &right)
}

#[cfg(feature = "internals")]
fn check_route<F: PolynomialField>(has_transform: bool) {
    let left = oracles::noise::<F>(6, 0xA801);
    let right = oracles::noise::<F>(5, 0xA802);
    let full = left.len() + right.len() - 1;
    let batch = 2;
    let left_rows = pack_rows(&left, batch);
    let right_rows = pack_rows(&right, batch);
    let expected = expected_product(&left, &right);

    let mut scratch =
        ConvolutionScratch::<F>::new(left.len(), right.len(), batch).expect("scratch");
    scratch.prepare_transform(full, batch).expect("prepare");

    // The automatic route, whichever family it selects, is exact.
    let mut output = vec![0_u8; full * batch * F::BYTES];
    multiply_rows_into(
        &mut output,
        &left_rows,
        left.len(),
        &right_rows,
        right.len(),
        batch,
        full,
        &mut scratch,
    )
    .expect("automatic product");
    for lane in 0..batch {
        assert_eq!(
            lane_polynomial::<F>(&output, full, batch, lane),
            expected,
            "automatic route diverged on {}",
            core::any::type_name::<F>()
        );
    }

    // Both fallback routes are exact for every presentation.
    for route in [ProductRoute::Schoolbook, ProductRoute::Karatsuba] {
        let mut fallback = vec![0_u8; full * batch * F::BYTES];
        multiply_rows_route_into::<F>(
            &mut fallback,
            &left_rows,
            left.len(),
            &right_rows,
            right.len(),
            batch,
            full,
            route,
            &mut scratch,
        )
        .expect("fallback product");
        for lane in 0..batch {
            assert_eq!(
                lane_polynomial::<F>(&fallback, full, batch, lane),
                expected,
                "{route:?} diverged on {}",
                core::any::type_name::<F>()
            );
        }
    }

    // The forced transform route reports whether the exact type still has
    // its measured fast path; every other presentation gets the documented
    // no-route error.
    let mut transform = vec![0_u8; full * batch * F::BYTES];
    let result = multiply_rows_route_into::<F>(
        &mut transform,
        &left_rows,
        left.len(),
        &right_rows,
        right.len(),
        batch,
        full,
        ProductRoute::Transform,
        &mut scratch,
    );
    if has_transform {
        result.expect("measured transform route");
        for lane in 0..batch {
            assert_eq!(
                lane_polynomial::<F>(&transform, full, batch, lane),
                expected,
                "transform route diverged on {}",
                core::any::type_name::<F>()
            );
        }
    } else {
        assert_eq!(
            result.map(|_| ()),
            Err(ProductError::Config(ConfigError::ScratchTooSmall {
                context: "prepared transform plan",
                required: full,
                available: 0,
            })),
            "a transform-free presentation must report no route on {}",
            core::any::type_name::<F>()
        );
    }
}

/// The twelve 1.0.0 fields keep their routes: every measured transform
/// presentation still reaches its fast path, and Gf8D stays fallback-only.
#[cfg(feature = "internals")]
#[test]
fn legacy_fields_keep_their_measured_routes() {
    check_route::<Gf8B>(FFT);
    check_route::<Gf16>(FFT);
    check_route::<Gf32>(FFT);
    check_route::<Gf64>(FFT);
    check_route::<FanPaar8>(FFT);
    check_route::<FanPaar16>(FFT);
    check_route::<FanPaar32>(FFT);
    check_route::<FanPaar64>(FFT);
    check_route::<Goldilocks>(FFT);
    check_route::<QuadMersenne31>(FFT);
    check_route::<Mersenne31>(FFT);
    check_route::<Gf8D>(false);
}

/// Newly admitted presentations use schoolbook and Karatsuba products and
/// report no transform.
#[cfg(feature = "internals")]
#[test]
fn newly_admitted_presentations_have_no_transform_route() {
    check_route::<Gf12>(false);
    check_route::<Gf8Normal>(false);
    check_route::<Gf8Cantor>(false);
    check_route::<Gf49>(false);
    check_route::<QuadGoldilocks>(false);
    check_route::<CubicPrime41>(false);
}

/// Flat binary rows whose high nibble is dirty still multiply by value:
/// every fallback route reaches the same product as canonical rows.
#[cfg(feature = "internals")]
#[test]
fn dirty_binary_padding_canonicalizes_through_the_fallback_routes() {
    assert_eq!(Gf12::BYTES, 2);
    let left = oracles::noise::<Gf12>(7, 0xA901);
    let right = oracles::noise::<Gf12>(6, 0xA902);
    let full = left.len() + right.len() - 1;
    let batch = 2;
    let expected = expected_product(&left, &right);

    let dirty = |coefficients: &[Elem<Gf12>]| {
        let mut rows = pack_rows(coefficients, batch);
        for row in rows.chunks_exact_mut(Gf12::BYTES) {
            let word = u16::from_le_bytes([row[0], row[1]]);
            row.copy_from_slice(&(word | 0xF000).to_le_bytes());
        }
        rows
    };
    let left_rows = dirty(&left);
    let right_rows = dirty(&right);

    let mut scratch =
        ConvolutionScratch::<Gf12>::new(left.len(), right.len(), batch).expect("scratch");
    scratch.prepare_transform(full, batch).expect("prepare");
    for route in [
        ProductRoute::Auto,
        ProductRoute::Schoolbook,
        ProductRoute::Karatsuba,
    ] {
        let mut output = vec![0_u8; full * batch * Gf12::BYTES];
        multiply_rows_route_into::<Gf12>(
            &mut output,
            &left_rows,
            left.len(),
            &right_rows,
            right.len(),
            batch,
            full,
            route,
            &mut scratch,
        )
        .expect("fallback product");
        for lane in 0..batch {
            assert_eq!(
                lane_polynomial::<Gf12>(&output, full, batch, lane),
                expected,
                "{route:?} leaked a padding bit"
            );
        }
    }

    // The same dirty rows under a forced transform are the no-route error,
    // never a partially transformed product.
    let mut transform = vec![0_u8; full * batch * Gf12::BYTES];
    assert_eq!(
        multiply_rows_route_into::<Gf12>(
            &mut transform,
            &left_rows,
            left.len(),
            &right_rows,
            right.len(),
            batch,
            full,
            ProductRoute::Transform,
            &mut scratch,
        )
        .map(|_| ()),
        Err(ProductError::Config(ConfigError::ScratchTooSmall {
            context: "prepared transform plan",
            required: full,
            available: 0,
        }))
    );
    assert!(transform.iter().all(|byte| *byte == 0));
}

/// Hermite, multiplicity, jet, and derivative plans on a flat binary field
/// and an odd-characteristic `Components` extension, against the naive
/// Horner-jet and Pascal-derivative oracles.
fn check_hasse_plans<F: PolynomialField>() {
    let points: Vec<Elem<F>> = (0..4_u128)
        .map(|index| Elem::<F>::from_index(index).expect("index below the field order"))
        .collect();
    let coefficients = oracles::noise::<F>(6, 0xAA01);
    let expected = Polynomial::from_coefficients(&coefficients).expect("expected polynomial");

    // Hermite: three orders at each of the first two points.
    let weights = [3_usize, 3];
    let plan = HermitePlan::<F>::new(&points[..2], &weights).expect("hermite plan");
    let mut jets = Vec::new();
    for (&point, &weight) in points[..2].iter().zip(&weights) {
        jets.extend(oracles::naive_hasse_jet(&coefficients, point, weight));
    }
    assert_eq!(plan.interpolate(&jets).expect("interpolate"), expected);

    // Multiplicity-weighted evaluation concatenates the same jets.
    let multiplicities = [1_usize, 2, 3, 1];
    let plan = MultiplicityPlan::<F>::new(&points, &multiplicities, 10).expect("multiplicity plan");
    let mut scratch = plan.scratch(1).expect("multiplicity scratch");
    let mut values = vec![Elem::<F>::ZERO; plan.total_weight()];
    plan.evaluate_into(&coefficients, &mut scratch, &mut values)
        .expect("weighted evaluation");
    let mut oracle = Vec::new();
    for (&point, &multiplicity) in points.iter().zip(&multiplicities) {
        oracle.extend(oracles::naive_hasse_jet(&coefficients, point, multiplicity));
    }
    assert_eq!(values, oracle);

    // One truncated Taylor translation at a nonzero point.
    let plan = JetPlan::<F>::new(points[2], 4, 6).expect("jet plan");
    let mut scratch = plan.scratch(1).expect("jet scratch");
    let mut jet = vec![Elem::<F>::ZERO; plan.multiplicity()];
    plan.evaluate_into(&coefficients, &mut scratch, &mut jet)
        .expect("jet");
    assert_eq!(jet, oracles::naive_hasse_jet(&coefficients, points[2], 4));

    // The fixed order-two Hasse derivative.
    let plan = DerivativePlan::<F>::new(2, 6).expect("derivative plan");
    let mut derivative = vec![Elem::<F>::ZERO; plan.output_coefficients(6).expect("output")];
    plan.apply_into(&coefficients, &mut derivative)
        .expect("derivative");
    assert_eq!(
        derivative,
        oracles::naive_hasse_derivative(&coefficients, 2)
    );
}

#[test]
fn hasse_plans_cover_newly_admitted_presentations() {
    check_hasse_plans::<Gf12>();
    check_hasse_plans::<Gf49>();
}
