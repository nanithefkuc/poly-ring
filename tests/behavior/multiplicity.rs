//! Weighted multipoint evaluation against the division-free Horner-jet
//! oracle: structurally unrelated to the production path (scalar element
//! loops only, no binomials, no translation powers, no remainder tree).

use crate::oracles::panics_with;
use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};

use crate::fields::{Gf8B, Gf16, Goldilocks, Mersenne31, QuadMersenne31};
use poly_ring::eval::MultiplicityPlan;
use proptest::prelude::*;
use proptest::test_runner::RngSeed;

/// The independent oracle: Taylor translation by the Horner recurrence on
/// jets, one scalar element operation at a time.
fn horner_jet<F: FieldBuffer>(
    coefficients: &[Elem<F>],
    point: Elem<F>,
    multiplicity: usize,
) -> Vec<Elem<F>> {
    let mut jet = vec![Elem::<F>::ZERO; multiplicity];
    if multiplicity == 0 {
        return jet;
    }
    for &coefficient in coefficients.iter().rev() {
        for order in (1..multiplicity).rev() {
            jet[order] = point.mul(jet[order]).add(jet[order - 1]);
        }
        jet[0] = point.mul(jet[0]).add(coefficient);
    }
    jet
}

/// The full request oracle: every point's jet, concatenated in caller order.
fn horner_weighted<F: FieldBuffer>(
    coefficients: &[Elem<F>],
    points: &[Elem<F>],
    multiplicities: &[usize],
) -> Vec<Elem<F>> {
    let mut expected = Vec::new();
    for (point, &multiplicity) in points.iter().zip(multiplicities) {
        expected.extend(horner_jet::<F>(coefficients, *point, multiplicity));
    }
    expected
}

fn noise<F: FieldBuffer>(len: usize, seed: u64) -> Vec<Elem<F>> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bytes = state.to_le_bytes();
            F::decode(&bytes[..F::BYTES])
        })
        .collect()
}

fn check_request<F: poly_ring::poly::PolynomialField>(
    coefficients: &[Elem<F>],
    points: &[Elem<F>],
    multiplicities: &[usize],
) {
    let plan =
        MultiplicityPlan::<F>::new(points, multiplicities, coefficients.len() + 8).expect("plan");
    let mut scratch = plan.scratch(1).expect("scratch");
    let mut output = vec![Elem::<F>::ZERO; plan.total_weight()];
    plan.evaluate_into(coefficients, &mut scratch, &mut output)
        .expect("evaluate");
    assert_eq!(
        output,
        horner_weighted::<F>(coefficients, points, multiplicities)
    );
}

/// One point's jet through the production `MultiplicityPlan`: the same
/// request the properties make, so generated inputs cross the real
/// remainder-tree and translation paths, not only the oracle.
fn production_jet<F: poly_ring::poly::PolynomialField>(
    coefficients: &[Elem<F>],
    point: Elem<F>,
    multiplicity: usize,
) -> Vec<Elem<F>> {
    let plan =
        MultiplicityPlan::<F>::new(&[point], &[multiplicity], coefficients.len()).expect("plan");
    let mut scratch = plan.scratch(1).expect("scratch");
    let mut output = vec![Elem::<F>::ZERO; plan.total_weight()];
    plan.evaluate_into(coefficients, &mut scratch, &mut output)
        .expect("evaluate");
    output
}

fn small_points<F: FieldBuffer>(count: usize) -> Vec<Elem<F>> {
    // Small canonical representatives as distinct points, by field value.
    (0..count)
        .map(|index| {
            let mut current = Elem::<F>::ONE;
            for _ in 0..index {
                current = current.add(Elem::<F>::ONE);
            }
            current
        })
        .collect()
}

#[test]
fn weighted_tree_matches_the_oracle_across_fields() {
    fn check<F: poly_ring::poly::PolynomialField>() {
        for seed in 0..4 {
            let coefficients = noise::<F>(17 + 9 * seed, 0x5EED_0000 + seed as u64);
            let points = small_points::<F>(5);
            check_request::<F>(&coefficients, &points, &[1, 2, 3, 5, 8]);
            check_request::<F>(&coefficients, &points[..3], &[4, 1, 2]);
        }
    }
    check::<Gf8B>();
    check::<Gf16>();
    check::<Mersenne31>();
    check::<Goldilocks>();
    check::<QuadMersenne31>();
}

#[test]
fn offsets_and_ordering_follow_the_caller() {
    let points = small_points::<Mersenne31>(4);
    let multiplicities = [2, 0, 3, 1];
    let coefficients = noise::<Mersenne31>(9, 0x5EED_0100);
    let plan = MultiplicityPlan::<Mersenne31>::new(&points, &multiplicities, 16).expect("plan");
    assert_eq!(plan.points(), points.as_slice());
    assert_eq!(plan.multiplicities(), multiplicities.as_slice());
    let offsets = plan.offsets().to_vec();
    assert_eq!(offsets, &[0, 2, 2, 5, 6]);
    assert_eq!(plan.total_weight(), 6);
    assert_eq!(plan.jet_count(), 3);
    let mut scratch = plan.scratch(1).expect("scratch");
    let mut output = vec![mersenne_zero(); 6];
    plan.evaluate_into(&coefficients, &mut scratch, &mut output)
        .expect("evaluate");
    let expected = horner_weighted::<Mersenne31>(&coefficients, &points, &multiplicities);
    assert_eq!(output, expected);
    // Output position offsets[i] + j is D^[j]f(a_i) for the ORIGINAL point
    // order, zero weights included as empty ranges.
    for (index, value) in output.iter().enumerate() {
        let point = points
            .iter()
            .enumerate()
            .rev()
            .find(|(candidate, _)| offsets[*candidate] <= index)
            .map(|(candidate, _)| candidate)
            .unwrap_or(0);
        let j = index - offsets[point];
        assert_eq!(
            *value,
            horner_weighted::<Mersenne31>(&coefficients, &points, &multiplicities)[index],
            "position {index} is point {point} order {j}"
        );
    }
}

fn mersenne_zero() -> Elem<Mersenne31> {
    Elem::<Mersenne31>::ZERO
}

#[test]
fn degenerate_requests_hold_their_contracts() {
    let points = small_points::<Gf8B>(3);
    let coefficients = noise::<Gf8B>(6, 0x5EED_0200);

    // All-zero weights: empty output, valid request.
    check_request::<Gf8B>(&coefficients, &points, &[0, 0, 0]);
    // Zero polynomial.
    check_request::<Gf8B>(&[], &points, &[2, 1, 4]);
    // Degree far below the total weight.
    check_request::<Gf8B>(&coefficients[..2], &points, &[4, 4, 4]);
    // Multiplicity far above the degree.
    check_request::<Gf8B>(&coefficients[..3], &points[..1], &[11]);
    // Multiplicity above the characteristic, over a prime field: 11 > 2 is
    // nothing special, and 11-th Hasse derivatives exist at every point.
    let prime_points = small_points::<Mersenne31>(2);
    let prime_coefficients = noise::<Mersenne31>(4, 0x5EED_0201);
    check_request::<Mersenne31>(&prime_coefficients, &prime_points, &[7, 11]);
    // Repeated points stay separate, in caller order.
    let repeated = [prime_points[0], prime_points[1], prime_points[0]];
    check_request::<Mersenne31>(&prime_coefficients, &repeated, &[1, 2, 3]);
    // Skewed weights: one heavy leaf beside light ones.
    check_request::<Mersenne31>(&prime_coefficients, &prime_points, &[1, 9]);
    // Empty request.
    check_request::<Mersenne31>(&prime_coefficients, &[], &[]);
    // Uniform construction takes the same validated path.
    let plan = MultiplicityPlan::<Mersenne31>::uniform(&prime_points, 3, 12).expect("uniform");
    let mut scratch = plan.scratch(1).expect("scratch");
    let mut output = vec![mersenne_zero(); 6];
    plan.evaluate_into(&prime_coefficients, &mut scratch, &mut output)
        .expect("evaluate");
    assert_eq!(
        output,
        horner_weighted::<Mersenne31>(&prime_coefficients, &prime_points, &[3, 3])
    );
}

#[test]
fn scalar_and_batch_lanes_agree_for_distinct_polynomials() {
    fn check<F: poly_ring::poly::PolynomialField>() {
        let batch = 4_usize;
        let count = 13_usize;
        let lanes: Vec<Vec<Elem<F>>> = (0..batch)
            .map(|lane| noise::<F>(count, 0x5EED_0300 + lane as u64))
            .collect();
        let points = small_points::<F>(3);
        let multiplicities = [1, 3, 2];
        let plan = MultiplicityPlan::<F>::new(&points, &multiplicities, count).expect("plan");
        let mut scratch = plan.scratch(batch).expect("scratch");
        let weight = plan.total_weight();

        let mut packed = vec![0_u8; count * batch * F::BYTES];
        for (lane, coefficients) in lanes.iter().enumerate() {
            for (degree, value) in coefficients.iter().enumerate() {
                let offset = (degree * batch + lane) * F::BYTES;
                F::encode(&mut packed[offset..offset + F::BYTES], *value);
            }
        }
        let mut batched = vec![0_u8; weight * batch * F::BYTES];
        plan.evaluate_batch_into(&packed, count, batch, &mut scratch, &mut batched)
            .expect("batch evaluate");

        // Each lane must equal its own scalar evaluation, and adjacent lanes
        // hold genuinely different polynomials so a lane-stride bug cannot
        // pass by accident.
        for (lane, coefficients) in lanes.iter().enumerate() {
            let mut scalar = vec![Elem::<F>::ZERO; weight];
            plan.evaluate_into(coefficients, &mut scratch, &mut scalar)
                .expect("scalar evaluate");
            for (row, expected) in scalar.iter().enumerate() {
                let offset = (row * batch + lane) * F::BYTES;
                assert_eq!(F::decode(&batched[offset..offset + F::BYTES]), *expected);
            }
        }
        assert_ne!(lanes[0], lanes[1]);
    }
    check::<Gf8B>();
    check::<Mersenne31>();
    check::<Goldilocks>();
}

#[test]
fn noncanonical_prime_lanes_evaluate_their_field_values() {
    const MODULUS: u32 = 0x7FFF_FFFF;
    // Point zero isolates the truncation path: the leaf remainder is the low
    // multiplicity coefficients, copied straight out of the tree.
    let points = [Elem::<Mersenne31>::ZERO];
    let plan = MultiplicityPlan::<Mersenne31>::new(&points, &[2], 2).expect("plan");
    let mut scratch = plan.scratch(2).expect("scratch");

    // Two coefficient rows, two lanes, written as literal aliased lanes:
    // row 0 is lane values `p` and `p + 9`, row 1 is `p + 5` and `p`.
    let raw_words = [[MODULUS, MODULUS + 9], [MODULUS + 5, MODULUS]];
    let clean_words = [[0_u32, 9], [5, 0]];
    let mut raw = Vec::new();
    let mut clean = Vec::new();
    for (raw_row, clean_row) in raw_words.iter().zip(&clean_words) {
        for lane in 0..2 {
            raw.extend_from_slice(&raw_row[lane].to_le_bytes());
            clean.extend_from_slice(&clean_row[lane].to_le_bytes());
        }
    }
    let mut raw_output = vec![0_u8; 2 * 2 * Mersenne31::BYTES];
    let mut clean_output = vec![0_u8; 2 * 2 * Mersenne31::BYTES];
    plan.evaluate_batch_into(&raw, 2, 2, &mut scratch, &mut raw_output)
        .expect("raw evaluate");
    plan.evaluate_batch_into(&clean, 2, 2, &mut scratch, &mut clean_output)
        .expect("clean evaluate");
    assert_eq!(raw_output, clean_output);

    // The clean answer: row 0 is lane 0's 0 and lane 1's 9; row 1 is lane
    // 0's 5 and lane 1's 0.
    let expected = [[0_u32, 9], [5, 0]];
    for (row, lane_values) in expected.iter().enumerate() {
        for (lane, want) in lane_values.iter().enumerate() {
            let offset = (row * 2 + lane) * Mersenne31::BYTES;
            assert_eq!(
                <Mersenne31 as fgf::FieldBuffer>::decode(
                    &raw_output[offset..offset + Mersenne31::BYTES]
                ),
                Elem::<Mersenne31>::from_raw(*want)
            );
        }
    }
}

#[test]
fn rejections_leave_scratch_reusable() {
    let points = small_points::<Gf8B>(2);
    let coefficients = noise::<Gf8B>(5, 0x5EED_0400);
    let plan = MultiplicityPlan::<Gf8B>::new(&points, &[2, 2], 8).expect("plan");
    let mut scratch = plan.scratch(2).expect("scratch");

    // Mismatched request lengths.
    panics_with("MultiplicityPlan::new: multiplicities", || {
        let _ = MultiplicityPlan::<Gf8B>::new(&points, &[2], 8);
    });
    // Capacity violations.
    let small_plan = MultiplicityPlan::<Gf8B>::new(&points, &[2, 2], 4).unwrap();
    let mut four = [Elem::<Gf8B>::ZERO; 4];
    panics_with("coefficients need", || {
        let _ = small_plan.evaluate_into(&coefficients, &mut scratch, &mut four);
    });
    let mut short = [Elem::<Gf8B>::ZERO; 3];
    panics_with("MultiplicityPlan::evaluate_into: output", || {
        let _ = plan.evaluate_into(&coefficients, &mut scratch, &mut short);
    });
    // Batch beyond capacity.
    let packed = vec![0_u8; 5 * 4 * Gf8B::BYTES];
    let mut batched = vec![0_u8; 4 * 4 * Gf8B::BYTES];
    panics_with("lane capacity", || {
        let _ = plan.evaluate_batch_into(&packed, 5, 4, &mut scratch, &mut batched);
    });
    // Destination sentinels survive a wrong-length output.
    let mut sentinel = vec![0xAB_u8; 5 * 2 * Gf8B::BYTES];
    panics_with("evaluate_batch_into: output", || {
        let _ = plan.evaluate_batch_into(&packed[..5 * 2], 5, 2, &mut scratch, &mut sentinel);
    });
    assert!(sentinel.iter().all(|byte| *byte == 0xAB));

    // A valid run immediately after the errors proves the scratch is intact.
    let mut output = vec![Elem::<Gf8B>::ZERO; 4];
    plan.evaluate_into(&coefficients, &mut scratch, &mut output)
        .expect("evaluate");
    assert_eq!(
        output,
        horner_weighted::<Gf8B>(&coefficients, &points, &[2, 2])
    );
}

/// The lane-parallel Horner route over all-unity weights at batch one
/// agrees with the weighted remainder descent over doubled weights (whose
/// value rows are the same evaluations) and with the scalar oracle.
#[test]
fn single_weight_lane_route_matches_the_descent_and_the_oracle() {
    fn check<F: poly_ring::poly::PolynomialField>() {
        for seed in 0..3 {
            let coefficients = noise::<F>(11 + 5 * seed, 0x5EED_0500 + seed as u64);
            let points = small_points::<F>(6);
            let ones = [1_usize; 6];
            let twos = [2_usize; 6];

            let lane_plan = MultiplicityPlan::<F>::new(&points, &ones, 24).expect("lane plan");
            let mut lane_scratch = lane_plan.scratch(1).expect("lane scratch");
            let mut lane_output = vec![Elem::<F>::ZERO; lane_plan.total_weight()];
            lane_plan
                .evaluate_into(&coefficients, &mut lane_scratch, &mut lane_output)
                .expect("lane evaluation");

            let descent_plan =
                MultiplicityPlan::<F>::new(&points, &twos, 11 + 5 * seed).expect("descent plan");
            let mut descent_scratch = descent_plan.scratch(1).expect("descent scratch");
            let mut descent_output = vec![Elem::<F>::ZERO; descent_plan.total_weight()];
            descent_plan
                .evaluate_into(&coefficients, &mut descent_scratch, &mut descent_output)
                .expect("descent evaluation");

            let expected = horner_weighted::<F>(&coefficients, &points, &ones);
            assert_eq!(lane_plan.total_weight(), 6);
            assert_eq!(lane_plan.offsets(), &[0, 1, 2, 3, 4, 5, 6]);
            assert_eq!(lane_plan.points(), points.as_slice());
            assert_eq!(lane_plan.multiplicities(), ones.as_slice());
            assert_eq!(lane_plan.jet_count(), 6);
            assert_eq!(lane_output, expected);
            // The doubled-weight descent reports each evaluation as the
            // value row of its jet: output row `2 * i` is `f(a_i)`.
            for (index, value) in lane_output.iter().enumerate() {
                assert_eq!(*value, descent_output[2 * index], "point {index}");
            }
        }
    }
    check::<Gf8B>();
    check::<Goldilocks>();
    check::<Mersenne31>();
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 32,
        rng_seed: RngSeed::Fixed(0x5EED_C0FF_EE01_0001),
        ..ProptestConfig::default()
    })]

    #[test]
    fn product_rule_holds_over_mersenne31(seed in any::<u64>()) {
        // D^[r](f·g) = Σ_j D^[j]f · D^[r−j]g — the Leibniz rule for Hasse
        // derivatives. Every jet comes from a production MultiplicityPlan
        // and is first checked against the Horner-jet oracle, so the rule
        // is proven of what the crate returns, not only of the oracle.
        let f = noise::<Mersenne31>(9, seed);
        let g = noise::<Mersenne31>(7, seed ^ 0x5EED);
        let point = noise::<Mersenne31>(1, seed ^ 0xBEEF)[0];
        let product: Vec<Elem::<Mersenne31>> = {
            let mut coefficients = vec![mersenne_zero(); f.len() + g.len()];
            for (i, a) in f.iter().enumerate() {
                for (j, b) in g.iter().enumerate() {
                    coefficients[i + j] = coefficients[i + j].add(a.mul(*b));
                }
            }
            coefficients
        };
        for r in [0_usize, 1, 2, 5, 9] {
            let jet_f = production_jet::<Mersenne31>(&f, point, r + 1);
            let jet_g = production_jet::<Mersenne31>(&g, point, r + 1);
            let jet_product = production_jet::<Mersenne31>(&product, point, r + 1);
            prop_assert_eq!(jet_f.as_slice(), horner_jet::<Mersenne31>(&f, point, r + 1));
            prop_assert_eq!(jet_g.as_slice(), horner_jet::<Mersenne31>(&g, point, r + 1));
            prop_assert_eq!(
                jet_product.as_slice(),
                horner_jet::<Mersenne31>(&product, point, r + 1)
            );
            let mut total = mersenne_zero();
            for j in 0..=r {
                total = total.add(jet_f[j].mul(jet_g[r - j]));
            }
            prop_assert_eq!(jet_product[r], total);
        }
    }

    #[test]
    fn taylor_identity_holds_over_gf16(seed in any::<u64>()) {
        // Σ_j D^[j]f(a)·h^j equals f(a + h): the jets and the shifted value
        // come from one production plan over both points, the jets are
        // checked against the Horner-jet oracle, and the sum against the
        // oracle's scalar Horner evaluation of f at a + h.
        let f = noise::<Gf16>(11, seed);
        let a = noise::<Gf16>(1, seed ^ 0x1111)[0];
        let h = noise::<Gf16>(1, seed ^ 0x2222)[0];
        let shifted = a.add(h);
        let plan = MultiplicityPlan::<Gf16>::new(&[a, shifted], &[f.len(), 1], f.len())
            .expect("plan");
        let mut scratch = plan.scratch(1).expect("scratch");
        let mut output = vec![Elem::<Gf16>::ZERO; plan.total_weight()];
        plan.evaluate_into(&f, &mut scratch, &mut output)
            .expect("evaluate");
        let jet = &output[..f.len()];
        let value_at_shifted = output[f.len()];
        let oracle_jet = horner_jet::<Gf16>(&f, a, f.len());
        prop_assert_eq!(jet, oracle_jet.as_slice());
        // f(a + h) = Σ_j D^[j]f(a) · h^j.
        let mut value = Elem::<Gf16>::ZERO;
        for (j, derivative) in jet.iter().enumerate() {
            value = value.add(derivative.mul(h.pow(j as u128)));
        }
        prop_assert_eq!(value, value_at_shifted);
        let mut direct = Elem::<Gf16>::ZERO;
        for coefficient in f.iter().rev() {
            direct = direct.mul(shifted).add(*coefficient);
        }
        prop_assert_eq!(value, direct);
    }

    #[test]
    fn generated_requests_match_the_oracle_above_the_jet_horner_base(
        seed in any::<u64>(),
        coefficient_count in 1_usize..=48,
        multiplicity in 17_usize..=40,
    ) {
        // Multiplicity above the jet's recursion base of 16 drives the
        // divide-and-conquer translation path; the polynomial, the points,
        // and the neighbouring weights are all generated, and the whole
        // request goes through check_request — production plan against the
        // Horner-jet oracle — over a binary and a prime field.
        fn check<F: poly_ring::poly::PolynomialField>(seed: u64, count: usize, multiplicity: usize) {
            let coefficients = noise::<F>(count, seed);
            let points = noise::<F>(3, seed ^ 0x600D);
            check_request::<F>(&coefficients, &points, &[multiplicity, 1, multiplicity - 16]);
        }
        check::<Gf16>(seed, coefficient_count, multiplicity);
        check::<Mersenne31>(seed, coefficient_count, multiplicity);
    }
}

#[test]
fn uniform_lane_jet_and_batch_routes_match_oracle() {
    fn check<F: poly_ring::poly::PolynomialField>(seed: u64) {
        let points = small_points::<F>(32);
        for &s in &[1_usize, 2, 4, 8, 16] {
            for &count in &[1_usize, 17, 64] {
                let plan = MultiplicityPlan::<F>::uniform(&points, s, count).expect("plan");
                assert_eq!(plan.jet_count(), points.len());
                let mut scratch = plan.scratch(4).expect("scratch");
                let coeffs = noise::<F>(count, seed + s as u64 * 100 + count as u64);
                let mut output = vec![Elem::<F>::ZERO; plan.total_weight()];
                plan.evaluate_into(&coeffs, &mut scratch, &mut output)
                    .expect("eval");
                assert_eq!(
                    output,
                    horner_weighted::<F>(&coeffs, &points, &vec![s; points.len()]),
                    "s={s} count={count} over {}",
                    F::NAME
                );

                // Batch > 1 over lane-only uniform plan.
                let batch = 4;
                let lanes: Vec<Vec<Elem<F>>> = (0..batch)
                    .map(|l| noise::<F>(count, seed + 0x9000 + l as u64))
                    .collect();
                let mut packed = vec![0_u8; count * batch * F::BYTES];
                for (l, c) in lanes.iter().enumerate() {
                    for (d, v) in c.iter().enumerate() {
                        let off = (d * batch + l) * F::BYTES;
                        F::encode(&mut packed[off..off + F::BYTES], *v);
                    }
                }
                let mut batched = vec![0_u8; plan.total_weight() * batch * F::BYTES];
                plan.evaluate_batch_into(&packed, count, batch, &mut scratch, &mut batched)
                    .expect("batch eval");
                for (l, c) in lanes.iter().enumerate() {
                    let expected = horner_weighted::<F>(c, &points, &vec![s; points.len()]);
                    for (row, want) in expected.iter().enumerate() {
                        let off = (row * batch + l) * F::BYTES;
                        assert_eq!(F::decode(&batched[off..off + F::BYTES]), *want);
                    }
                }
            }
        }
    }
    check::<Gf8B>(0xA100);
    check::<Gf16>(0xA200);
    check::<Mersenne31>(0xA300);
    check::<Goldilocks>(0xA400);
}

#[test]
fn multiplicity_lane_jet_fallback_empty_and_high_weight_jet_conv() {
    let points_16 = small_points::<Mersenne31>(16);
    // 16 * 32_768 * 2 > 524_288 builds the tree; small evaluates hit lane-jet fallback.
    let tree_plan =
        MultiplicityPlan::<Mersenne31>::uniform(&points_16, 2, 32_768).expect("tree plan");
    let mut tree_scratch = tree_plan.scratch(1).expect("tree scratch");
    let coeffs_8 = noise::<Mersenne31>(8, 0xB100);
    let mut out_scalar = vec![Elem::<Mersenne31>::ZERO; tree_plan.total_weight()];
    tree_plan
        .evaluate_into(&coeffs_8, &mut tree_scratch, &mut out_scalar)
        .expect("lane-jet fallback");
    let expected_8 = horner_weighted::<Mersenne31>(&coeffs_8, &points_16, &[2; 16]);
    assert_eq!(out_scalar, expected_8);

    // Non-canonical batch == 1 input exercises canonicalize_into on the lane-jet fallback.
    let mut packed_8 = vec![0_u8; coeffs_8.len() * Mersenne31::BYTES];
    for (slot, &c) in packed_8
        .as_chunks_mut::<{ Mersenne31::BYTES }>()
        .0
        .iter_mut()
        .zip(coeffs_8.iter())
    {
        Mersenne31::encode(slot, c);
    }
    let mut out_batch = vec![0_u8; tree_plan.total_weight() * Mersenne31::BYTES];
    tree_plan
        .evaluate_batch_into(
            &packed_8,
            coeffs_8.len(),
            1,
            &mut tree_scratch,
            &mut out_batch,
        )
        .expect("batch=1 lane-jet fallback");
    for (i, slot) in out_batch
        .as_chunks::<{ Mersenne31::BYTES }>()
        .0
        .iter()
        .enumerate()
    {
        assert_eq!(Mersenne31::decode(slot), expected_8[i]);
    }

    // Zero coefficients on a lane-jet plan.
    let mut out_zero = vec![Elem::<Mersenne31>::ONE; tree_plan.total_weight()];
    tree_plan
        .evaluate_into(&[], &mut tree_scratch, &mut out_zero)
        .expect("zero coeffs");
    assert!(out_zero.iter().all(|v| v.is_zero()));

    // Empty point set on a lane-jet plan.
    let empty_plan = MultiplicityPlan::<Mersenne31>::uniform(&[], 2, 16).expect("empty plan");
    let mut empty_scratch = empty_plan.scratch(1).expect("empty scratch");
    empty_plan
        .evaluate_into(&[], &mut empty_scratch, &mut [])
        .expect("empty eval");

    // Radix-4 lane Horner with rem == 0 (20 coeffs) and rem != 0 (21 coeffs) and zero entries.
    let radix_plan = MultiplicityPlan::<Mersenne31>::uniform(&points_16, 1, 32).expect("radix");
    let mut radix_scratch = radix_plan.scratch(1).expect("radix scratch");
    let mut c20 = noise::<Mersenne31>(20, 0xB200);
    for idx in [1, 2, 3, 16, 17, 18, 19] {
        c20[idx] = Elem::<Mersenne31>::ZERO;
    }
    let mut out_r = vec![Elem::<Mersenne31>::ZERO; 16];
    radix_plan
        .evaluate_into(&c20, &mut radix_scratch, &mut out_r)
        .expect("radix 20");
    assert_eq!(
        out_r,
        horner_weighted::<Mersenne31>(&c20, &points_16, &[1; 16])
    );
    let mut c21 = noise::<Mersenne31>(21, 0xB201);
    for idx in [0, 1, 2, 3, 16, 17, 18, 19] {
        c21[idx] = Elem::<Mersenne31>::ZERO;
    }
    radix_plan
        .evaluate_into(&c21, &mut radix_scratch, &mut out_r)
        .expect("radix 21");
    assert_eq!(
        out_r,
        horner_weighted::<Mersenne31>(&c21, &points_16, &[1; 16])
    );

    // High-weight uniform Goldilocks plan triggers shared jet_conv construction (65 >= 64).
    let points_2 = small_points::<Goldilocks>(2);
    let high_plan = MultiplicityPlan::<Goldilocks>::uniform(&points_2, 65, 130).expect("high jet");
    let mut high_scratch = high_plan.scratch(1).expect("high scratch");
    let high_coeffs = noise::<Goldilocks>(10, 0xB300);
    let mut high_out = vec![Elem::<Goldilocks>::ZERO; high_plan.total_weight()];
    high_plan
        .evaluate_into(&high_coeffs, &mut high_scratch, &mut high_out)
        .expect("high eval");
    assert_eq!(
        high_out,
        horner_weighted::<Goldilocks>(&high_coeffs, &points_2, &[65, 65])
    );
}

#[test]
fn tree_backed_uniform_plan_takes_lane_fast_path_for_short_input() {
    let points_16 = small_points::<Gf8B>(16);
    // 16 * 20_000 * 2 = 640_000 > 524_288 builds the tree; 4-coeff eval takes the lane path.
    let tree_plan = MultiplicityPlan::<Gf8B>::uniform(&points_16, 2, 20_000).expect("tree plan");
    let mut tree_scratch = tree_plan.scratch(1).expect("tree scratch");
    let lane_plan = MultiplicityPlan::<Gf8B>::uniform(&points_16, 2, 16).expect("lane plan");
    let mut lane_scratch = lane_plan.scratch(1).expect("lane scratch");

    let coeffs = noise::<Gf8B>(4, 0xB400);
    let mut got = vec![Elem::<Gf8B>::ZERO; tree_plan.total_weight()];
    let mut want = vec![Elem::<Gf8B>::ZERO; lane_plan.total_weight()];
    tree_plan
        .evaluate_into(&coeffs, &mut tree_scratch, &mut got)
        .expect("tree lane eval");
    lane_plan
        .evaluate_into(&coeffs, &mut lane_scratch, &mut want)
        .expect("lane eval");
    assert_eq!(got, want);
}
