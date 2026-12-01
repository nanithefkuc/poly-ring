// `as_chunks::<F::BYTES>()` needs a const generic depending on a
// type parameter, which Rust rejects in const argument position.
#![allow(clippy::chunks_exact_to_as_chunks)]

//! Every `FieldBuffer` presentation through the prepared plans.
//!
//! The measured transform presentations keep their exact-type routes; all
//! other presentations get schoolbook and Karatsuba products and no
//! transform. The fixtures cover flat binary rows with dirty padding,
//! `Normal` and `Cantor` bases, generic prime residues, `Components`
//! extensions up to 24-byte lanes, and the Hasse plans over a flat binary
//! field and an odd-characteristic extension. Lane inputs differ per lane
//! and outputs are compared as raw bytes against independently encoded
//! oracle products, so dirty padding and lane order cannot hide.

use crate::fields::{
    CubicPrime41, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf8B, Gf8Cantor, Gf8D, Gf8Normal,
    Gf12, Gf16, Gf32, Gf32Components, Gf49, Gf64, Goldilocks, Mersenne31, Prime41, QuadGoldilocks,
    QuadMersenne31,
};
use crate::oracles;
use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::{
    derivative::DerivativePlan, eval::HermitePlan, eval::MultiplicityPlan, jet::JetPlan,
    poly::Polynomial, poly::PolynomialField,
};

#[cfg(feature = "internals")]
use poly_ring::{
    internals::{ProductRoute, multiply_rows_route_into},
    poly::ConvolutionScratch,
    poly::multiply_rows_into,
};

/// Whether this build has transform routes at all.
const FFT: bool = cfg!(feature = "fft");

/// Run `operation`, require it to panic, and require the panic message to
/// contain `fragment`.
#[allow(dead_code)]
fn panics_with(fragment: &str, operation: impl FnOnce()) {
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation))
        .expect_err("operation must panic");
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert!(
        message.contains(fragment),
        "panic message {message:?} lacks {fragment:?}"
    );
}

/// Lanes in every packed-row case.
const LANES: usize = 2;

/// Operand counts above the prepared fallback's 2048-coefficient Karatsuba
/// crossover.
const LONG_LEFT: usize = 2052;
const LONG_RIGHT: usize = 2048;

/// One distinct noise polynomial per lane.
fn distinct_lanes<F: FieldBuffer>(count: usize, seed: u64) -> Vec<Vec<Elem<F>>> {
    (0..LANES)
        .map(|lane| oracles::noise::<F>(count, seed + lane as u64))
        .collect()
}

/// Pack per-lane coefficient vectors into coefficient-major rows: lane `l`'s
/// coefficient `d` at `(d * batch + l) * F::BYTES`.
fn pack_lane_rows<F: FieldBuffer>(lanes: &[Vec<Elem<F>>], count: usize) -> Vec<u8> {
    let batch = lanes.len();
    let mut rows = vec![0_u8; count * batch * F::BYTES];
    for (lane, coefficients) in lanes.iter().enumerate() {
        assert_eq!(coefficients.len(), count, "a lane has every coefficient");
        for (degree, coefficient) in coefficients.iter().enumerate() {
            let offset = (degree * batch + lane) * F::BYTES;
            F::encode(&mut rows[offset..offset + F::BYTES], *coefficient);
        }
    }
    rows
}

/// The naive oracle product of each lane's two operand vectors.
fn expected_products<F: FieldBuffer>(
    left: &[Vec<Elem<F>>],
    right: &[Vec<Elem<F>>],
) -> Vec<Polynomial<F>> {
    left.iter()
        .zip(right)
        .map(|(left, right)| expected_product(left, right))
        .collect()
}

fn expected_product<F: FieldBuffer>(left: &[Elem<F>], right: &[Elem<F>]) -> Polynomial<F> {
    let left = Polynomial::from_coefficients(left).expect("left polynomial");
    let right = Polynomial::from_coefficients(right).expect("right polynomial");
    oracles::naive_multiply(&left, &right)
}

/// Canonical coefficient-major bytes of the oracle products.
fn encoded_rows<F: FieldBuffer>(products: &[Polynomial<F>], rows: usize) -> Vec<u8> {
    let batch = products.len();
    let mut encoded = vec![0_u8; rows * batch * F::BYTES];
    for (lane, product) in products.iter().enumerate() {
        for (degree, coefficient) in product.coefficients().take(rows).enumerate() {
            let offset = (degree * batch + lane) * F::BYTES;
            F::encode(&mut encoded[offset..offset + F::BYTES], coefficient);
        }
    }
    encoded
}

/// Run `Auto`, `Schoolbook`, `Karatsuba`, and the forced transform over the
/// same packed rows, comparing raw output bytes with the oracle encoding.
///
/// Distinct lanes and raw-byte comparison keep dirty padding and lane-order
/// regressions visible. A rejected forced transform must leave its
/// sentinel-filled destination untouched.
#[cfg(feature = "internals")]
fn check_products<F: PolynomialField>(
    left_rows: &[u8],
    left: &[Vec<Elem<F>>],
    right_rows: &[u8],
    right: &[Vec<Elem<F>>],
    has_transform: bool,
) {
    let batch = left.len();
    assert_eq!(right.len(), batch);
    assert_eq!(batch, LANES);
    let left_count = left[0].len();
    let right_count = right[0].len();
    let full = left_count + right_count - 1;
    let expected = encoded_rows(&expected_products(left, right), full);
    let type_name = core::any::type_name::<F>();

    let mut scratch =
        ConvolutionScratch::<F>::new(left_count, right_count, batch).expect("scratch");
    scratch.prepare_transform(full, batch).expect("prepare");

    let mut output = vec![0_u8; full * batch * F::BYTES];
    multiply_rows_into::<F>(
        &mut output,
        left_rows,
        left_count,
        right_rows,
        right_count,
        batch,
        full,
        &mut scratch,
    )
    .expect("automatic product");
    assert_eq!(output, expected, "Auto diverged on {type_name}");

    for route in [ProductRoute::Schoolbook, ProductRoute::Karatsuba] {
        let mut output = vec![0_u8; full * batch * F::BYTES];
        multiply_rows_route_into::<F>(
            &mut output,
            left_rows,
            left_count,
            right_rows,
            right_count,
            batch,
            full,
            route,
            &mut scratch,
        )
        .expect("fallback product");
        assert_eq!(output, expected, "{route:?} diverged on {type_name}");
    }

    // The forced transform either reaches the measured fast path or reports
    // the documented no-route error. Either way the destination bytes are
    // accounted for: the sentinel must survive a rejection.
    let sentinel = 0xA5_u8;
    let mut transform = vec![sentinel; full * batch * F::BYTES];
    if has_transform {
        multiply_rows_route_into::<F>(
            &mut transform,
            left_rows,
            left_count,
            right_rows,
            right_count,
            batch,
            full,
            ProductRoute::Transform,
            &mut scratch,
        )
        .expect("measured transform route");
        assert_eq!(transform, expected, "Transform diverged on {type_name}");
    } else {
        panics_with("prepared plan", || {
            let _ = multiply_rows_route_into::<F>(
                &mut transform,
                left_rows,
                left_count,
                right_rows,
                right_count,
                batch,
                full,
                ProductRoute::Transform,
                &mut scratch,
            );
        });
        assert!(
            transform.iter().all(|byte| *byte == sentinel),
            "a rejected transform touched its destination on {type_name}"
        );
    }
}

/// Small oracle-backed product case: routes are exercised at a size every
/// presentation supports.
#[cfg(feature = "internals")]
fn check_route<F: PolynomialField>(has_transform: bool) {
    let left = distinct_lanes::<F>(6, 0xA801);
    let right = distinct_lanes::<F>(5, 0xA802);
    check_products(
        &pack_lane_rows(&left, 6),
        &left,
        &pack_lane_rows(&right, 5),
        &right,
        has_transform,
    );
}

/// Above-crossover product case: the shorter operand reaches 2048
/// coefficients, so `Auto` and `Karatsuba` run the recursive Karatsuba tier
/// rather than the schoolbook base.
#[cfg(feature = "internals")]
fn check_long_fallback<F: PolynomialField>(dirty: fn(&mut [u8])) {
    let left = distinct_lanes::<F>(LONG_LEFT, 0xB801);
    let right = distinct_lanes::<F>(LONG_RIGHT, 0xB802);
    let mut left_rows = pack_lane_rows(&left, LONG_LEFT);
    let mut right_rows = pack_lane_rows(&right, LONG_RIGHT);
    dirty(&mut left_rows);
    dirty(&mut right_rows);
    check_products(&left_rows, &left, &right_rows, &right, false);
}

fn leave_clean(_rows: &mut [u8]) {}

/// Dirty the padded high nibble of every two-byte GF(2^12) lane.
fn dirty_gf12(rows: &mut [u8]) {
    assert_eq!(Gf12::BYTES, 2);
    for lane in rows.chunks_exact_mut(Gf12::BYTES) {
        let word = u16::from_le_bytes([lane[0], lane[1]]);
        lane.copy_from_slice(&(word | 0xF000).to_le_bytes());
    }
}

/// Alias every generic prime residue: add the characteristic once, so the
/// raw word is `canonical + p` and must be reduced on entry.
fn alias_prime41(rows: &mut [u8]) {
    const CHARACTERISTIC: u64 = 2_199_023_255_617;
    assert_eq!(Prime41::BYTES, 8);
    for lane in rows.chunks_exact_mut(Prime41::BYTES) {
        let word = u64::from_le_bytes(lane.try_into().expect("an eight-byte lane"));
        lane.copy_from_slice(&(word + CHARACTERISTIC).to_le_bytes());
    }
}

/// Dirty the padding bits of every GF(2) component of a `Components` row.
///
/// Each of the five components occupies its own eight-byte base lane, whose
/// canonical GF(2) word is 0 or 1.
fn dirty_gf32_components(rows: &mut [u8]) {
    const COMPONENT_BYTES: usize = 8;
    assert_eq!(Gf32Components::BYTES, 5 * COMPONENT_BYTES);
    for element in rows.chunks_exact_mut(Gf32Components::BYTES) {
        for component in element.chunks_exact_mut(COMPONENT_BYTES) {
            let word =
                u64::from_le_bytes(component.try_into().expect("an eight-byte component lane"));
            component.copy_from_slice(&(word | 0xFFFF_FFFF_FFFF_FFFE).to_le_bytes());
        }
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
    check_route::<Prime41>(false);
    check_route::<Gf32Components>(false);
}

/// Above the crossover, `Auto`, `Schoolbook`, and `Karatsuba` all agree with
/// the naive oracle byte for byte: Gf12 with dirty padding, a wide cubic
/// `Components` field, GF(49), and the Normal and Cantor bases of GF(2^8).
#[cfg(feature = "internals")]
#[test]
fn admitted_presentations_run_prepared_karatsuba_above_the_crossover() {
    check_long_fallback::<Gf12>(dirty_gf12);
    check_long_fallback::<CubicPrime41>(leave_clean);
    check_long_fallback::<Gf49>(leave_clean);
    check_long_fallback::<Gf8Normal>(leave_clean);
    check_long_fallback::<Gf8Cantor>(leave_clean);
}

/// A generic prime residue with aliased rows and a characteristic-two
/// `Components` presentation with dirty component padding both multiply by
/// value through the prepared engine.
#[cfg(feature = "internals")]
#[test]
fn aliased_prime_and_dirty_components_rows_multiply_by_value() {
    let left = distinct_lanes::<Prime41>(7, 0xC801);
    let right = distinct_lanes::<Prime41>(6, 0xC802);
    let mut left_rows = pack_lane_rows(&left, 7);
    let mut right_rows = pack_lane_rows(&right, 6);
    alias_prime41(&mut left_rows);
    alias_prime41(&mut right_rows);
    check_products(&left_rows, &left, &right_rows, &right, false);

    let left = distinct_lanes::<Gf32Components>(7, 0xC803);
    let right = distinct_lanes::<Gf32Components>(6, 0xC804);
    let mut left_rows = pack_lane_rows(&left, 7);
    let mut right_rows = pack_lane_rows(&right, 6);
    dirty_gf32_components(&mut left_rows);
    dirty_gf32_components(&mut right_rows);
    check_products(&left_rows, &left, &right_rows, &right, false);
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
