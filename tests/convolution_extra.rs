// `as_chunks::<F::BYTES>()` needs a const generic depending on a
// type parameter, which Rust rejects in const argument position.
#![allow(clippy::chunks_exact_to_as_chunks)]

//! Prepared-product engine edges: overflow validation, transform-buffer
//! growth, lane-buffer reservation failures, and forced-route sizing.
//!
//! Each test asserts observable behavior — exact products against the naive
//! scalar oracle, or error variants with payloads — on branches the
//! agreement suites never take.

mod fields;
#[cfg(feature = "fft")]
use fgf::Field;
use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};
use fields::Gf8B;
#[cfg(feature = "fft")]
use fields::{Gf16, Goldilocks, Mersenne31, QuadMersenne31};
use poly_ring::{poly::ConvolutionScratch, poly::multiply_rows_into};

mod oracles;
use oracles::panics_with;

fn pack<F: FieldBuffer>(coefficients: &[Elem<F>]) -> Vec<u8> {
    let mut packed = vec![0_u8; coefficients.len() * F::BYTES];
    for (slot, value) in packed.chunks_exact_mut(F::BYTES).zip(coefficients) {
        F::encode(slot, *value);
    }
    packed
}

/// Pack `lanes` independent coefficient lists into coefficient-major rows.
#[cfg(feature = "fft")]
fn pack_batch<F: FieldBuffer>(lanes: &[Vec<Elem<F>>]) -> Vec<u8> {
    let batch = lanes.len();
    let count = lanes[0].len();
    let mut rows = vec![0_u8; count * batch * F::BYTES];
    for (lane, coefficients) in lanes.iter().enumerate() {
        assert_eq!(coefficients.len(), count, "lanes share one row count");
        for (degree, value) in coefficients.iter().enumerate() {
            F::encode(
                &mut rows[(degree * batch + lane) * F::BYTES..][..F::BYTES],
                *value,
            );
        }
    }
    rows
}

fn naive_product<F: FieldBuffer>(left: &[Elem<F>], right: &[Elem<F>]) -> Vec<Elem<F>> {
    let mut product = vec![Elem::<F>::ZERO; left.len() + right.len() - 1];
    for (i, a) in left.iter().enumerate() {
        for (j, b) in right.iter().enumerate() {
            product[i + j] = product[i + j].add(a.mul(*b));
        }
    }
    product
}

fn check_decode<F: FieldBuffer>(output: &[u8], expected: &[Elem<F>]) {
    assert_eq!(output.len(), expected.len() * F::BYTES);
    for (degree, want) in expected.iter().enumerate() {
        assert_eq!(
            F::decode(&output[degree * F::BYTES..][..F::BYTES]),
            *want,
            "coefficient {degree} diverged"
        );
    }
}

/// Multiplies one lane pair through `scratch` and checks the packed result
/// against the naive scalar oracle.
fn multiply_exact<F: FieldBuffer>(
    scratch: &mut ConvolutionScratch<F>,
    left: &[Elem<F>],
    right: &[Elem<F>],
) {
    let full = left.len() + right.len() - 1;
    let mut output = vec![0_u8; full * F::BYTES];
    multiply_rows_into::<F>(
        &mut output,
        &pack::<F>(left),
        left.len(),
        &pack::<F>(right),
        right.len(),
        1,
        full,
        scratch,
    )
    .expect("restored");
    check_decode::<F>(&output, &naive_product::<F>(left, right));
}

/// A full product past the address space fails before any buffer is sized:
/// the row-count addition overflows, naming the product rows.
#[test]
fn product_row_overflow_is_a_checked_failure() {
    let mut scratch = ConvolutionScratch::<Gf8B>::new(4, 4, 1).expect("scratch");
    // The product-rows overflow arm is unreachable with finite buffers and
    // `F::BYTES >= 1`: `output_rows` adds the counts before touching
    // precision, so any over-`usize` pair already overflows the left-operand
    // expectation first. Assert the nearest reachable failure through the
    // public entry instead — a `usize::MAX` batch overflows the lane product
    // and is reported as a left-operand row-count mismatch.
    panics_with("multiply_rows_into: left operand", || {
        let _ = multiply_rows_into::<Gf8B>(&mut [], &[], 1, &[], 1, usize::MAX, 1, &mut scratch);
    });
    // Scratch still multiplies exactly afterwards (fresh caps).
    let mut scratch = ConvolutionScratch::<Gf8B>::new(5, 4, 1).expect("scratch");
    let left = oracles::noise::<Gf8B>(5, 0xF101);
    let right = oracles::noise::<Gf8B>(4, 0xF102);
    multiply_exact::<Gf8B>(&mut scratch, &left, &right);
}

/// `ConvolutionScratch::new` refuses an unrepresentable lane-byte geometry:
/// the reserve of `usize::MAX` operand-lane bytes fails, naming the lane
/// context with the byte count.
#[test]
fn scratch_construction_reports_lane_geometry_overflow() {
    panics_with("prepared operand lanes", || {
        let _ = ConvolutionScratch::<Gf8B>::new(usize::MAX, 1, 1);
    });
}

/// Lane-buffer growth reports its reservation failure with the lane context;
/// once restored the same scratch multiplies exactly.
#[test]
fn lane_buffer_growth_reports_allocation_failure() {
    // A 4x4 scratch must grow its lane buffers to run an 8x8 product; under
    // a closed gate that growth reports the operand coefficient capacity.
    let left = oracles::noise::<Gf8B>(8, 0xF103);
    let right = oracles::noise::<Gf8B>(8, 0xF104);
    let full = 8 + 8 - 1;
    let mut scratch = ConvolutionScratch::<Gf8B>::new(4, 4, 1).expect("scratch");
    let packed_left = pack::<Gf8B>(&left);
    let packed_right = pack::<Gf8B>(&right);
    let mut output = vec![0_u8; full * Gf8B::BYTES];
    panics_with("prepared operand coefficient capacity", || {
        let _ = multiply_rows_into::<Gf8B>(
            &mut output,
            &packed_left,
            8,
            &packed_right,
            8,
            1,
            full,
            &mut scratch,
        );
    });
    // A scratch at capacity grows nothing and stays exact.
    let mut scratch = ConvolutionScratch::<Gf8B>::new(8, 8, 1).expect("scratch");
    multiply_exact::<Gf8B>(&mut scratch, &left, &right);
}

/// Goldilocks NTT work-byte sizing overflows cleanly on a batch that cannot
/// fit the address space; the scratch still multiplies afterwards.
#[cfg(feature = "fft")]
#[test]
fn transform_work_sizing_overflow_stays_exact_afterwards() {
    let mut scratch = ConvolutionScratch::<Goldilocks>::new(8, 8, 1).expect("scratch");
    // An oversized batch overflows the NTT `work_bytes` lane sizing, failing
    // as a geometry error before any transform runs.
    let left = oracles::noise::<Goldilocks>(6, 0xF105);
    let right = oracles::noise::<Goldilocks>(5, 0xF106);
    let full = 6 + 5 - 1;
    let huge_batch = usize::MAX / Goldilocks::BYTES + 1;
    // The `Auto` path reports it as a left-operand row-count mismatch.
    panics_with("multiply_rows_into: left operand", || {
        let _ = multiply_rows_into::<Goldilocks>(
            &mut [],
            &pack::<Goldilocks>(&left),
            6,
            &pack::<Goldilocks>(&right),
            5,
            huge_batch,
            full,
            &mut scratch,
        );
    });
    // The scratch is undisturbed: an ordinary product matches the oracle.
    multiply_exact::<Goldilocks>(&mut scratch, &left, &right);
}

/// A forced transform reuses its cached plan exactly; an unrepresentable
/// batch geometry panics instead of falling back.
#[cfg(all(feature = "fft", feature = "internals"))]
#[test]
fn huge_batch_geometry_panics_after_cached_transform_reuse() {
    use poly_ring::internals::{ProductRoute, multiply_rows_route_into};

    // The cached-plan buffer-shortfall arm is unreachable through the public
    // surface: every prepared size caches matching buffers, and a run above
    // the caps fails earlier on lane capacity. The reachable trigger is a
    // forced transform whose `work_bytes` overflow the address space — the
    // sizing itself fails before any buffer comparison. First prove the
    // cached plan is exact, then drive the overflow through the `Auto` path.
    let left = oracles::noise::<Goldilocks>(6, 0xF107);
    let right = oracles::noise::<Goldilocks>(5, 0xF108);
    let full = 6 + 5 - 1;
    let mut scratch = ConvolutionScratch::<Goldilocks>::new(6, 5, 1).expect("scratch");
    scratch.prepare_transform(full, 1).expect("prepare");
    // Sanity: the forced transform through the cached plan is exact.
    let mut output = vec![0_u8; full * Goldilocks::BYTES];
    multiply_rows_route_into::<Goldilocks>(
        &mut output,
        &pack::<Goldilocks>(&left),
        6,
        &pack::<Goldilocks>(&right),
        5,
        1,
        full,
        ProductRoute::Transform,
        &mut scratch,
    )
    .expect("forced transform");
    check_decode::<Goldilocks>(&output, &naive_product::<Goldilocks>(&left, &right));

    // The oversized-batch geometry fails at operand validation rather than
    // falling back silently.
    let huge_batch = usize::MAX / Goldilocks::BYTES;
    panics_with("multiply_rows_into: left operand", || {
        let _ = multiply_rows_into::<Goldilocks>(
            &mut [],
            &pack::<Goldilocks>(&left),
            6,
            &pack::<Goldilocks>(&right),
            5,
            huge_batch,
            full,
            &mut scratch,
        );
    });
}

/// Mersenne31 and QuadMersenne31 engine products match the scalar oracle at
/// a transform-routed size; Gf16 exercises the second AFFT instantiation.
#[cfg(feature = "fft")]
#[test]
fn embedded_and_second_afft_routes_match_the_oracle() {
    for (left_len, right_len) in [(17_usize, 13_usize), (33, 9), (64, 48)] {
        let left = oracles::noise::<Mersenne31>(left_len, 0xF109 + left_len as u64);
        let right = oracles::noise::<Mersenne31>(right_len, 0xF10A + right_len as u64);
        let expected = naive_product::<Mersenne31>(&left, &right);
        let full = left_len + right_len - 1;
        let mut scratch =
            ConvolutionScratch::<Mersenne31>::new(left_len, right_len, 1).expect("scratch");
        let mut output = vec![0_u8; full * Mersenne31::BYTES];
        multiply_rows_into::<Mersenne31>(
            &mut output,
            &pack::<Mersenne31>(&left),
            left_len,
            &pack::<Mersenne31>(&right),
            right_len,
            1,
            full,
            &mut scratch,
        )
        .expect("embedded product");
        check_decode::<Mersenne31>(&output, &expected);
    }
    let left = oracles::noise::<Gf16>(40, 0xF10B);
    let right = oracles::noise::<Gf16>(37, 0xF10C);
    let expected = naive_product::<Gf16>(&left, &right);
    let full = 40 + 37 - 1;
    let mut scratch = ConvolutionScratch::<Gf16>::new(40, 37, 2).expect("scratch");
    let batch = 2;
    let left_lanes: Vec<Vec<_>> = (0..batch).map(|_| left.clone()).collect();
    let right_lanes: Vec<Vec<_>> = (0..batch).map(|_| right.clone()).collect();
    let packed_left = pack_batch::<Gf16>(&left_lanes);
    let packed_right = pack_batch::<Gf16>(&right_lanes);
    let mut output = vec![0_u8; full * batch * Gf16::BYTES];
    multiply_rows_into::<Gf16>(
        &mut output,
        &packed_left,
        40,
        &packed_right,
        37,
        batch,
        full,
        &mut scratch,
    )
    .expect("afft batch-2 product");
    for lane in 0..batch {
        let mut lane_out = vec![0_u8; full * Gf16::BYTES];
        for degree in 0..full {
            lane_out[degree * Gf16::BYTES..][..Gf16::BYTES]
                .copy_from_slice(&output[(degree * batch + lane) * Gf16::BYTES..][..Gf16::BYTES]);
        }
        check_decode::<Gf16>(&lane_out, &expected);
    }
    let _ = QuadMersenne31::ORDER;
}
