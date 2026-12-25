//! Steady-state zero allocation for every `*_into` / scratch-owning path,
//! proven under a counting global allocator (U5).

mod fields;
use fgf::FieldBuffer;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use fgf::{Elem, FieldElem};
use fields::{Gf8B, Gf12, Gf16, Goldilocks, Mersenne31};
use poly_ring::{
    eval::DomainScratch, eval::EvaluationDomain, eval::MultiplicityPlan, eval::MultipointScratch,
    eval::NewtonScratch, eval::RemainderTree, eval::interpolate_newton,
    eval::interpolate_newton_scratch, poly::ConvolutionScratch, poly::EeaScratch, poly::Polynomial,
    poly::TruncatedEea, poly::multiply_rows_into, poly::truncated_eea, poly::truncated_eea_into,
    roots::BinaryRootScratch, roots::ChienScratch, roots::RothRuckensteinLimits,
    roots::RothRuckensteinScratch,
};

struct CountingAllocator;

// Parallel tests count allocations independently.
thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            ALLOCATIONS.with(|count| {
                if let Some(current) = count.get() {
                    count.set(Some(current + 1));
                }
            });
        }
        pointer
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_allocations<F>(mut operation: F) -> usize
where
    F: FnMut(),
{
    ALLOCATIONS.set(Some(0));
    operation();
    ALLOCATIONS.replace(None).unwrap()
}

fn noise<F: fgf::FieldBuffer>(len: usize, seed: u64) -> Polynomial<F> {
    let mut state = seed;
    let coefficients: Vec<Elem<F>> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bytes = state.to_le_bytes();
            F::decode(&bytes[..F::BYTES])
        })
        .collect();
    Polynomial::from_coefficients(&coefficients).expect("noise polynomial")
}

#[test]
fn product_coefficient_does_not_allocate() {
    fn check<F: FieldBuffer>() {
        let left = noise::<F>(16, 0x51);
        let right = noise::<F>(8, 0x52);
        assert_eq!(
            count_allocations(|| {
                for degree in (0..=23).chain([usize::MAX]) {
                    std::hint::black_box(left.product_coefficient(&right, degree));
                }
            }),
            0,
            "{}",
            core::any::type_name::<F>(),
        );
    }

    check::<Gf16>();
    check::<Mersenne31>();
}

#[test]
fn steady_state_paths_do_not_allocate() {
    let left = noise::<Gf8B>(64, 0x51);
    let right = noise::<Gf8B>(48, 0x52);
    let divisor = noise::<Gf8B>(16, 0x53);
    let mut product = Polynomial::<Gf8B>::zero();
    let mut quotient = Polynomial::<Gf8B>::zero();
    let mut remainder = Polynomial::<Gf8B>::zero();
    let mut square = Polynomial::<Gf8B>::zero();

    // Warm every buffer.
    left.multiply_truncated_into(&right, 111, &mut product)
        .unwrap();
    left.div_rem_into(&divisor, &mut quotient, &mut remainder)
        .unwrap();
    left.square_into(&mut square).unwrap();

    assert_eq!(
        count_allocations(|| {
            left.multiply_truncated_into(&right, 111, &mut product)
                .unwrap();
            left.div_rem_into(&divisor, &mut quotient, &mut remainder)
                .unwrap();
            left.square_into(&mut square).unwrap();
        }),
        0,
        "steady-state product/division/square must not allocate"
    );

    // Root extraction paths. Two warm-up rounds: the equal-degree route
    // ping-pongs two buffer pairs, so the steady state starts on the third
    // call (the same convention gs-engine's decode-allocation tests use).
    let locator = noise::<Gf16>(9, 0x61);
    let mut chien_scratch = ChienScratch::new();
    let mut field_scratch = BinaryRootScratch::new();
    let mut roots = Vec::new();
    for _ in 0..2 {
        poly_ring::roots::chien_roots_into(&mut roots, &locator, &mut chien_scratch).unwrap();
        poly_ring::roots::binary_field_roots_into(&mut roots, &locator, &mut field_scratch)
            .unwrap();
    }
    let chien_count = count_allocations(|| {
        poly_ring::roots::chien_roots_into(&mut roots, &locator, &mut chien_scratch).unwrap();
    });
    let equal_degree_count = count_allocations(|| {
        poly_ring::roots::binary_field_roots_into(&mut roots, &locator, &mut field_scratch)
            .unwrap();
    });
    assert_eq!(chien_count, 0, "warmed Chien scan must not allocate");
    assert_eq!(
        equal_degree_count, 0,
        "warmed equal-degree factorization must not allocate"
    );

    // Multipoint evaluation over a fixed point set.
    let points: Vec<Elem<Gf16>> = (1..=40)
        .map(|exponent| Elem::<Gf16>::GENERATOR.pow(exponent as u128))
        .collect();
    let mut multipoint = MultipointScratch::new();
    let mut values = Vec::new();
    // Warm to convergence: whatever route the step count selects, buffer
    // capacities migrate to their steady-state slots over the first
    // rounds.
    for _ in 0..3 {
        poly_ring::eval::evaluate_multipoint_into(&mut values, &locator, &points, &mut multipoint)
            .unwrap();
    }
    assert_eq!(
        count_allocations(|| {
            poly_ring::eval::evaluate_multipoint_into(
                &mut values,
                &locator,
                &points,
                &mut multipoint,
            )
            .unwrap();
        }),
        0,
        "warmed multipoint evaluation must not allocate"
    );

    // Domain evaluation over a subspace (transform path under `fft`).
    let domain = EvaluationDomain::<Gf16>::additive_subspace(32).unwrap();
    let mut domain_scratch = DomainScratch::new();
    let mut domain_values = Vec::new();
    domain
        .evaluate_into(&locator, &mut domain_scratch, &mut domain_values)
        .unwrap();
    assert_eq!(
        count_allocations(|| {
            domain
                .evaluate_into(&locator, &mut domain_scratch, &mut domain_values)
                .unwrap();
        }),
        0,
        "warmed domain evaluation must not allocate"
    );

    // Roth–Ruckenstein lifting over a fixed geometry.
    let rows = vec![
        noise::<Gf8B>(6, 0x71),
        noise::<Gf8B>(4, 0x72),
        noise::<Gf8B>(3, 0x73),
    ];
    let mut lift_scratch = RothRuckensteinScratch::new();
    let mut lifted = Vec::new();
    // Two warm-up rounds: the lifted base-field factorization ping-pongs
    // buffer pairs internally, so its steady state starts on the third
    // call.
    for _ in 0..2 {
        poly_ring::roots::roth_ruckenstein_roots_into(
            &mut lifted,
            &rows,
            3,
            RothRuckensteinLimits::new(100_000, 256),
            &mut lift_scratch,
        )
        .unwrap();
    }
    assert_eq!(
        count_allocations(|| {
            poly_ring::roots::roth_ruckenstein_roots_into(
                &mut lifted,
                &rows,
                3,
                RothRuckensteinLimits::new(100_000, 256),
                &mut lift_scratch,
            )
            .unwrap();
        }),
        0,
        "warmed Roth–Ruckenstein extraction must not allocate"
    );
}

#[cfg(feature = "fft")]
#[test]
fn afft_product_scratch_reuse_does_not_allocate() {
    use poly_ring::{
        poly::PolynomialProductScratch, poly::ProductStrategy, poly::multiply_batch_truncated_into,
    };

    let left = noise::<Gf16>(80, 0x81);
    let right = noise::<Gf16>(70, 0x82);
    let mut scratch = PolynomialProductScratch::new();
    let mut output = Vec::new();
    multiply_batch_truncated_into(
        &mut output,
        &[(&left, &right); 4].map(|(left, right)| (left, right)),
        149,
        ProductStrategy::Afft,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(
        count_allocations(|| {
            multiply_batch_truncated_into(
                &mut output,
                &[(&left, &right); 4].map(|(left, right)| (left, right)),
                149,
                ProductStrategy::Afft,
                &mut scratch,
            )
            .unwrap();
        }),
        0,
        "warmed AFFT batches must not allocate"
    );
}

/// The prepared Mersenne31 embedded route (Auto, batch four): the warm-up
/// runs uncounted, and the counted steady-state `multiply_rows_into` run
/// allocates nothing, since the scratch already holds the cached plan and
/// work buffers. The operands sit above the embedded batch-four crossover.
#[cfg(feature = "fft")]
#[test]
fn m31_convolved_rows_are_steady_state_zero_alloc() {
    let left = noise::<Mersenne31>(1024, 0xA1);
    let right = noise::<Mersenne31>(1024, 0xA2);
    let left_count = left.coefficient_count();
    let right_count = right.coefficient_count();
    let batch = 4;
    let full = left_count + right_count - 1;

    let fan_out = |polynomial: &Polynomial<Mersenne31>, count: usize| {
        let mut rows = vec![0_u8; count * batch * Mersenne31::BYTES];
        for degree in 0..count {
            for lane in 0..batch {
                let source = degree * Mersenne31::BYTES;
                let target = (degree * batch + lane) * Mersenne31::BYTES;
                rows[target..target + Mersenne31::BYTES]
                    .copy_from_slice(&polynomial.as_packed()[source..source + Mersenne31::BYTES]);
            }
        }
        rows
    };
    let left_rows = fan_out(&left, left_count);
    let right_rows = fan_out(&right, right_count);
    let mut output = vec![0_u8; full * batch * Mersenne31::BYTES];
    let mut scratch =
        poly_ring::poly::ConvolutionScratch::<Mersenne31>::new(left_count, right_count, batch)
            .expect("scratch");
    poly_ring::poly::multiply_rows_into(
        &mut output,
        &left_rows,
        left_count,
        &right_rows,
        right_count,
        batch,
        full,
        &mut scratch,
    )
    .expect("warm product");
    assert_eq!(
        count_allocations(|| {
            poly_ring::poly::multiply_rows_into(
                &mut output,
                &left_rows,
                left_count,
                &right_rows,
                right_count,
                batch,
                full,
                &mut scratch,
            )
            .expect("counted product");
        }),
        0,
        "warmed embedded Mersenne31 products must not allocate"
    );
}

#[test]
fn truncated_eea_reports_its_cost_honestly() {
    // The truncated EEA is the allocating form; this test pins that it
    // completes and satisfies its identity, not its allocation profile.
    let a = noise::<Gf8B>(20, 0x91);
    let b = noise::<Gf8B>(14, 0x92);
    let step = truncated_eea(&a, &b, 4).expect("truncated eea");
    let identity = step
        .a_cofactor
        .multiply(&a)
        .expect("u·a")
        .add(&step.b_cofactor.multiply(&b).expect("v·b"))
        .expect("sum");
    assert_eq!(identity, step.remainder);
}

// ---------------------------------------------------------------------------
// Weighted multipoint evaluation: first call and steady state.
//
// The plan, scratch, and output buffers are the same machinery the
// multiplicity suites warm; here the counting allocator proves both regimes
// allocation-free across zero → dense → short coefficient transitions,
// binary and prime fields, batch 1 and 8, scalar and packed paths.

fn noise_values<F: fgf::FieldBuffer>(len: usize, seed: u64) -> Vec<Elem<F>> {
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

fn multiplicity_points<F: fgf::FieldBuffer>(count: usize) -> Vec<Elem<F>> {
    (0..count)
        .map(|index| {
            let mut value = Elem::<F>::ONE;
            for _ in 0..index {
                value = value.add(Elem::<F>::ONE);
            }
            value
        })
        .collect()
}

fn assert_zero_alloc<F>(plan: &MultiplicityPlan<F>, batch: usize, max_count: usize, seeds: [u64; 3])
where
    F: poly_ring::poly::PolynomialField,
{
    let weight = plan.total_weight();
    let mut scratch = plan.scratch(batch).expect("scratch");
    let row_bytes = batch * F::BYTES;
    let mut packed = vec![0_u8; max_count * row_bytes];
    let mut output = vec![0_u8; weight * row_bytes];

    let write_input = |packed: &mut [u8], coefficients: &[Elem<F>]| {
        for (degree, value) in coefficients.iter().enumerate() {
            for lane in 0..batch {
                let offset = (degree * batch + lane) * F::BYTES;
                F::encode(&mut packed[offset..offset + F::BYTES], *value);
            }
        }
    };

    // Warm-up outside the counted region: initializes runtime dispatch and
    // any first-touch state, and proves the geometry runs at all.
    let warm = noise_values::<F>(max_count, seeds[0]);
    write_input(&mut packed, &warm);
    plan.evaluate_batch_into(&packed, max_count, batch, &mut scratch, &mut output)
        .expect("warm-up evaluation");

    for (seed, count) in [
        (seeds[0], max_count),
        (seeds[1], 1),
        (seeds[2], max_count / 2),
    ] {
        // zero → dense → short coefficient transitions, outputs compared.
        let coefficients = noise_values::<F>(count, seed);
        for byte in packed.iter_mut() {
            *byte = 0;
        }
        write_input(&mut packed, &coefficients);
        for byte in output.iter_mut() {
            *byte = 0xAA;
        }
        let allocations = count_allocations(|| {
            plan.evaluate_batch_into(
                &packed[..count * row_bytes],
                count,
                batch,
                &mut scratch,
                &mut output,
            )
            .expect("counted evaluation");
        });
        assert_eq!(allocations, 0, "evaluation must not allocate");

        // The scalar path must be equally allocation-free.
        if batch == 1 {
            let mut scalar_scratch = plan.scratch(1).expect("scalar scratch");
            let mut scalar_output = vec![Elem::<F>::ZERO; weight];
            let coefficients_vec: Vec<Elem<F>> = coefficients.clone();
            let allocations = count_allocations(|| {
                plan.evaluate_into(&coefficients_vec, &mut scalar_scratch, &mut scalar_output)
                    .expect("scalar evaluation");
            });
            assert_eq!(allocations, 0, "scalar evaluation must not allocate");
            // And it agrees with the batch run, row for row.
            for row in 0..weight {
                assert_eq!(
                    F::decode(&output[row * F::BYTES..][..F::BYTES]),
                    scalar_output[row]
                );
            }
        }
    }
}

#[test]
fn weighted_evaluation_is_steady_state_zero_alloc() {
    fn run<F: poly_ring::poly::PolynomialField>() {
        let plan = MultiplicityPlan::<F>::new(&multiplicity_points::<F>(4), &[1, 2, 4, 3], 97)
            .expect("plan");
        assert_zero_alloc::<F>(&plan, 1, 97, [0x5EED_1000, 0x5EED_1001, 0x5EED_1002]);
        assert_zero_alloc::<F>(&plan, 8, 97, [0x5EED_2000, 0x5EED_2001, 0x5EED_2002]);
    }
    run::<Gf8B>();
    run::<Goldilocks>();
}

/// First-call counting: every coefficient set is evaluated by a freshly
/// built scratch's **first** call, with no warm-up anywhere in between —
/// the constructors pre-cache their transform plans, so even the first
/// call must allocate nothing. The scalar lane gets its own fresh scratch.
fn assert_first_call_zero_alloc<F>(
    plan: &MultiplicityPlan<F>,
    batch: usize,
    max_count: usize,
    seeds: [u64; 2],
) where
    F: poly_ring::poly::PolynomialField,
{
    let weight = plan.total_weight();
    let row_bytes = batch * F::BYTES;
    let mut packed = vec![0_u8; max_count * row_bytes];
    let mut output = vec![0_u8; weight * row_bytes];

    let write_input = |packed: &mut [u8], coefficients: &[Elem<F>]| {
        for (degree, value) in coefficients.iter().enumerate() {
            for lane in 0..batch {
                let offset = (degree * batch + lane) * F::BYTES;
                F::encode(&mut packed[offset..offset + F::BYTES], *value);
            }
        }
    };

    // zero → dense → short, each from its own fresh scratch.
    let zero = vec![Elem::<F>::ZERO; max_count];
    let dense = noise_values::<F>(max_count, seeds[0]);
    let short = noise_values::<F>(1, seeds[1]);
    for (label, coefficients) in [("zero", &zero), ("dense", &dense), ("short", &short)] {
        let count = coefficients.len();
        for byte in packed.iter_mut() {
            *byte = 0;
        }
        write_input(&mut packed, coefficients);
        for byte in output.iter_mut() {
            *byte = 0xAA;
        }

        let mut scratch = plan.scratch(batch).expect("scratch");
        let allocations = count_allocations(|| {
            plan.evaluate_batch_into(
                &packed[..count * row_bytes],
                count,
                batch,
                &mut scratch,
                &mut output,
            )
            .expect("first batch evaluation");
        });
        assert_eq!(
            allocations, 0,
            "first batch call ({label}) must not allocate"
        );

        let mut scalar_scratch = plan.scratch(1).expect("scalar scratch");
        let coefficients_vec = coefficients.clone();
        let mut scalar_output = vec![Elem::<F>::ZERO; weight];
        let allocations = count_allocations(|| {
            plan.evaluate_into(&coefficients_vec, &mut scalar_scratch, &mut scalar_output)
                .expect("first scalar evaluation");
        });
        assert_eq!(
            allocations, 0,
            "first scalar call ({label}) must not allocate"
        );

        // The first-call lanes agree with each other, row for row (lane 0).
        for row in 0..weight {
            assert_eq!(
                F::decode(&output[row * row_bytes..][..F::BYTES]),
                scalar_output[row]
            );
        }
    }
}

#[test]
fn first_call_from_a_fresh_scratch_is_zero_alloc() {
    fn run<F: poly_ring::poly::PolynomialField>() {
        let plan = MultiplicityPlan::<F>::new(&multiplicity_points::<F>(4), &[1, 2, 4, 3], 97)
            .expect("plan");
        assert_first_call_zero_alloc::<F>(&plan, 1, 97, [0x5EED_3000, 0x5EED_3001]);
        assert_first_call_zero_alloc::<F>(&plan, 8, 97, [0x5EED_4000, 0x5EED_4001]);
    }
    run::<Gf8B>();
    run::<Mersenne31>();
}

/// Warmed lane-parallel Horner evaluation. The multipoint surface routes
/// above the per-point crossover and below the lane step crossover; the
/// single-weight multiplicity plan at batch one routes through the lane
/// evaluator. Both scratches hold their lane buffers from construction, so
/// the counted calls allocate nothing.
#[test]
fn lane_routes_are_steady_state_zero_alloc() {
    fn check_multipoint<F: fgf::FieldBuffer>() {
        let points = multiplicity_points::<F>(40);
        let polynomial = noise::<F>(20, 0x5EED_5000);
        let mut scratch = MultipointScratch::new();
        let mut values = Vec::new();
        poly_ring::eval::evaluate_multipoint_into(&mut values, &polynomial, &points, &mut scratch)
            .unwrap();
        assert_eq!(
            count_allocations(|| {
                poly_ring::eval::evaluate_multipoint_into(
                    &mut values,
                    &polynomial,
                    &points,
                    &mut scratch,
                )
                .unwrap();
            }),
            0,
            "warmed lane-route evaluation must not allocate"
        );
    }
    check_multipoint::<Gf8B>();
    check_multipoint::<Goldilocks>();

    fn check_weighted<F: poly_ring::poly::PolynomialField>() {
        let points = multiplicity_points::<F>(4);
        let plan = MultiplicityPlan::<F>::new(&points, &[1, 1, 1, 1], 97).expect("plan");
        let mut scratch = plan.scratch(1).expect("scratch");
        let coefficients = noise_values::<F>(12, 0x5EED_5100);
        let mut output = vec![Elem::<F>::ZERO; plan.total_weight()];
        plan.evaluate_into(&coefficients, &mut scratch, &mut output)
            .expect("warm-up evaluation");
        assert_eq!(
            count_allocations(|| {
                plan.evaluate_into(&coefficients, &mut scratch, &mut output)
                    .expect("counted evaluation");
            }),
            0,
            "warmed weighted lane route must not allocate"
        );
    }
    check_weighted::<Gf8B>();
    check_weighted::<Goldilocks>();
}

/// Warmed bulk row ingress: with the same nonzero row geometry, the
/// second `assign_y_coefficients_packed` reuses the row vector and every
/// row buffer, so the counted call allocates nothing. The first, shape-
/// establishing call is outside the counted region.
#[test]
fn packed_row_assignment_reuses_row_buffers() {
    use poly_ring::poly::BivariatePolynomial;

    let element = Mersenne31::BYTES;
    let row_bytes = 3 * element;
    let mut packed = vec![0_u8; 2 * row_bytes];
    for lane in 0..2 {
        for coefficient in 0..3 {
            let offset = lane * row_bytes + coefficient * element;
            <Mersenne31 as fgf::FieldBuffer>::encode(
                &mut packed[offset..offset + element],
                m31_from(coefficient as u64 + 1),
            );
        }
    }

    let mut q = BivariatePolynomial::<Mersenne31>::zero();
    q.assign_y_coefficients_packed([&packed[..row_bytes], &packed[row_bytes..]].into_iter())
        .expect("warm assignment");

    let allocations = count_allocations(|| {
        q.assign_y_coefficients_packed([&packed[..row_bytes], &packed[row_bytes..]].into_iter())
            .expect("counted assignment");
    });
    assert_eq!(allocations, 0, "warmed packed assignment must not allocate");
}

/// Warmed remainder-tree descent over short dividends under an oversized
/// declared capacity: mixed modulus degrees including a constant and two
/// heavies, batch one and a batched lane count, nothing allocated after the
/// plan and scratch are built.
#[test]
fn short_dividend_descents_do_not_allocate() {
    fn run<F: poly_ring::poly::PolynomialField>() {
        let short = noise_values::<F>(5, 0x5EED_D000);
        let mut heavy_small = noise_values::<F>(33, 0x5EED_D001);
        heavy_small.push(Elem::<F>::ONE);
        let mut heavy_large = noise_values::<F>(40, 0x5EED_D002);
        heavy_large.push(Elem::<F>::ONE);
        let quadratic = [Elem::<F>::ZERO, Elem::<F>::ZERO, Elem::<F>::ONE];
        let linear = [Elem::<F>::ZERO, Elem::<F>::ONE];
        let constant = [Elem::<F>::ONE];

        let mut moduli: Vec<Polynomial<F>> = vec![
            Polynomial::from_coefficients(&heavy_small).expect("modulus"),
            Polynomial::from_coefficients(&linear).expect("modulus"),
            Polynomial::from_coefficients(&constant).expect("modulus"),
            Polynomial::from_coefficients(&quadratic).expect("modulus"),
            Polynomial::from_coefficients(&heavy_large).expect("modulus"),
        ];
        // Many linears push the descent several levels deep, so the short
        // dividend is shorter than the tree itself, level by level.
        for index in 0..64 {
            let point = noise_values::<F>(1, 0x5EED_D100 + index as u64);
            moduli
                .push(Polynomial::from_coefficients(&[point[0], Elem::<F>::ONE]).expect("modulus"));
        }
        let capacity = 512_usize;
        let tree = RemainderTree::new(&moduli, capacity).expect("tree");

        for batch in [1_usize, 8] {
            let count = short.len();
            let row_bytes = batch * F::BYTES;
            let mut scratch = tree.scratch(batch).expect("scratch");
            let mut packed = vec![0_u8; count * row_bytes];
            let mut output =
                vec![0_u8; tree.leaf_offsets().last().copied().unwrap_or(0) * row_bytes];
            let fill = |packed: &mut [u8], lanes: &[Vec<Elem<F>>]| {
                for (lane, coefficients) in lanes.iter().enumerate() {
                    for (degree, value) in coefficients.iter().enumerate() {
                        let offset = (degree * batch + lane) * F::BYTES;
                        F::encode(&mut packed[offset..offset + F::BYTES], *value);
                    }
                }
            };

            // Warm-up outside the counted region, same shape as the counted
            // calls. Distinct lane contents per run.
            let lanes: Vec<Vec<Elem<F>>> = (0..batch)
                .map(|lane| noise_values::<F>(count, 0x5EED_D200 + lane as u64))
                .collect();
            fill(&mut packed, &lanes);
            tree.remainders_into(&packed, count, batch, &mut scratch, &mut output);

            let lanes: Vec<Vec<Elem<F>>> = (0..batch)
                .map(|lane| noise_values::<F>(count, 0x5EED_D300 + lane as u64))
                .collect();
            fill(&mut packed, &lanes);
            let allocations = count_allocations(|| {
                tree.remainders_into(&packed, count, batch, &mut scratch, &mut output);
            });
            assert_eq!(
                allocations, 0,
                "warmed short-dividend descent must not allocate"
            );
        }
    }
    run::<Gf8B>();
    run::<Mersenne31>();
}

/// Wrap `value` in the M31 element type.
fn m31_from(value: u64) -> Elem<Mersenne31> {
    Elem::<Mersenne31>::from_raw(value as u32)
}

/// A cloned affine coset domain keeps the transform plan; the warmed clone
/// evaluates and interpolates without a heap allocation. Without `fft`,
/// coset interpolation runs the allocating Lagrange path by design.
#[cfg(feature = "fft")]
#[test]
fn warmed_cloned_coset_paths_do_not_allocate() {
    let locator = noise::<Gf16>(9, 0x61);
    let coset = EvaluationDomain::<Gf16>::affine_coset(32, Elem::<Gf16>::ONE).unwrap();
    let coset = coset.clone();
    let mut scratch = DomainScratch::new();
    let mut values = Vec::new();
    let mut interpolant = Polynomial::<Gf16>::zero();
    for _ in 0..2 {
        coset
            .evaluate_into(&locator, &mut scratch, &mut values)
            .unwrap();
        coset
            .interpolate_into(&values, &mut scratch, &mut interpolant)
            .unwrap();
    }
    assert_eq!(
        count_allocations(|| {
            coset
                .evaluate_into(&locator, &mut scratch, &mut values)
                .unwrap();
            coset
                .interpolate_into(&values, &mut scratch, &mut interpolant)
                .unwrap();
        }),
        0,
        "warmed cloned coset evaluation and interpolation must not allocate"
    );
}

/// A newly admitted flat binary field with padded lanes: the first prepared
/// product on a fresh scratch reaches the recursive Karatsuba tier (the
/// shorter operand is 2048 coefficients, at the crossover) and allocates
/// nothing.
#[test]
fn newly_admitted_field_prepared_karatsuba_first_call_is_zero_alloc() {
    let left = noise::<Gf12>(2052, 0x61);
    let right = noise::<Gf12>(2048, 0x62);
    let left_count = left.coefficient_count();
    let right_count = right.coefficient_count();
    assert_eq!((left_count, right_count), (2052, 2048));
    let full = left_count + right_count - 1;
    let left_rows = left.as_packed();
    let right_rows = right.as_packed();
    let mut scratch =
        ConvolutionScratch::<Gf12>::new(left_count, right_count, 1).expect("prepared scratch");
    let mut output = vec![0_u8; full * Gf12::BYTES];

    assert_eq!(
        count_allocations(|| {
            multiply_rows_into(
                &mut output,
                left_rows,
                left_count,
                right_rows,
                right_count,
                1,
                full,
                &mut scratch,
            )
            .expect("first product");
        }),
        0,
        "the first prepared Karatsuba product on a fresh scratch must not allocate"
    );
}

#[test]
fn arbitrary_domain_interpolate_into_is_zero_alloc_steady_state() {
    let points_gf8: Vec<Elem<Gf8B>> = (1..=255_u8).map(Elem::<Gf8B>::from_raw).collect();
    let domain_gf8 = EvaluationDomain::<Gf8B>::arbitrary(points_gf8).expect("gf8 arbitrary domain");
    let poly_gf8 = noise::<Gf8B>(64, 0x71);
    let mut scratch_gf8 = DomainScratch::<Gf8B>::new();
    let values_gf8 = domain_gf8
        .evaluate(&poly_gf8, &mut scratch_gf8)
        .expect("eval gf8");
    let mut out_gf8 = Polynomial::<Gf8B>::zero();
    domain_gf8
        .interpolate_into(&values_gf8, &mut scratch_gf8, &mut out_gf8)
        .expect("warm interpolate gf8");
    assert_eq!(out_gf8, poly_gf8);
    assert_eq!(
        count_allocations(|| {
            domain_gf8
                .interpolate_into(&values_gf8, &mut scratch_gf8, &mut out_gf8)
                .expect("steady interpolate gf8");
        }),
        0,
        "steady-state arbitrary domain interpolate_into (GF8) must not allocate"
    );
    assert_eq!(out_gf8, poly_gf8);

    let points_m31: Vec<Elem<Mersenne31>> =
        (1..=65_u32).map(Elem::<Mersenne31>::from_raw).collect();
    let domain_m31 =
        EvaluationDomain::<Mersenne31>::arbitrary(points_m31).expect("m31 arbitrary domain");
    let poly_m31 = noise::<Mersenne31>(40, 0x72);
    let mut scratch_m31 = DomainScratch::<Mersenne31>::new();
    let values_m31 = domain_m31
        .evaluate(&poly_m31, &mut scratch_m31)
        .expect("eval m31");
    let mut out_m31 = Polynomial::<Mersenne31>::zero();
    domain_m31
        .interpolate_into(&values_m31, &mut scratch_m31, &mut out_m31)
        .expect("warm interpolate m31");
    assert_eq!(out_m31, poly_m31);
    assert_eq!(
        count_allocations(|| {
            domain_m31
                .interpolate_into(&values_m31, &mut scratch_m31, &mut out_m31)
                .expect("steady interpolate m31");
        }),
        0,
        "steady-state arbitrary domain interpolate_into (M31) must not allocate"
    );
    assert_eq!(out_m31, poly_m31);
}

#[test]
fn truncated_eea_into_and_divide_exact_into_are_zero_alloc_steady_state() {
    let dividend = noise::<Gf16>(65, 0x81);
    let divisor = noise::<Gf16>(48, 0x82);
    let expected = truncated_eea(&dividend, &divisor, 16).expect("reference eea");

    let mut scratch = EeaScratch::<Gf16>::new();
    let mut out = TruncatedEea::<Gf16>::zero();
    truncated_eea_into(&dividend, &divisor, 16, &mut scratch, &mut out).expect("warm eea");
    assert_eq!(out, expected);

    assert_eq!(
        count_allocations(|| {
            truncated_eea_into(&dividend, &divisor, 16, &mut scratch, &mut out)
                .expect("steady eea");
        }),
        0,
        "steady-state truncated_eea_into must not allocate"
    );
    assert_eq!(out, expected);

    let factor_a = noise::<Mersenne31>(30, 0x83);
    let factor_b = noise::<Mersenne31>(25, 0x84);
    let product = factor_a.multiply(&factor_b).expect("product");
    let mut quotient = Polynomial::<Mersenne31>::zero();
    let mut remainder = Polynomial::<Mersenne31>::zero();
    product
        .divide_exact_into(&factor_b, &mut quotient, &mut remainder)
        .expect("warm divide_exact_into");
    assert_eq!(quotient, factor_a);
    assert!(remainder.is_zero());

    assert_eq!(
        count_allocations(|| {
            product
                .divide_exact_into(&factor_b, &mut quotient, &mut remainder)
                .expect("steady divide_exact_into");
        }),
        0,
        "steady-state divide_exact_into must not allocate"
    );
    assert_eq!(quotient, factor_a);
    assert!(remainder.is_zero());
}

#[test]
fn newton_scratch_is_zero_alloc_steady_state() {
    fn check<F: FieldBuffer>(seed: u64) {
        let len = 8;
        let points: Vec<Elem<F>> = (0..len)
            .map(|idx| {
                noise::<F>(1, seed + idx as u64 + 1)
                    .evaluate(Elem::<F>::ZERO)
                    .add(Elem::<F>::from_index(idx as u128 + 1).expect("point"))
            })
            .collect();
        let values_a: Vec<Elem<F>> = (0..len)
            .map(|idx| noise::<F>(1, seed + 100 + idx as u64).coefficient(0))
            .collect();
        let values_b: Vec<Elem<F>> = (0..len)
            .map(|idx| noise::<F>(1, seed + 200 + idx as u64).coefficient(0))
            .collect();

        // Resolve the process-wide field backend cache outside the counted region
        // (`fgf`'s LazyLock may read `SIMD_BACKEND` once per process).
        let _ = std::hint::black_box(fgf::backend_for::<F>());

        let mut scratch = NewtonScratch::<F>::new(len).expect("newton scratch");
        let mut output = Polynomial::<F>::zero();
        output.resize_coefficients(len).expect("output reserve");
        output.set_zero();

        assert_eq!(
            count_allocations(|| {
                interpolate_newton_scratch(&mut output, &points, &values_a, &mut scratch)
                    .expect("first scratch newton");
            }),
            0,
            "pre-reserved NewtonScratch must not allocate ({})",
            core::any::type_name::<F>(),
        );
        assert_eq!(
            output,
            interpolate_newton(&points, &values_a).expect("ref a")
        );

        assert_eq!(
            count_allocations(|| {
                interpolate_newton_scratch(&mut output, &points, &values_b, &mut scratch)
                    .expect("second scratch newton");
            }),
            0,
            "reused NewtonScratch must not allocate ({})",
            core::any::type_name::<F>(),
        );
        assert_eq!(
            output,
            interpolate_newton(&points, &values_b).expect("ref b")
        );
    }

    check::<Gf16>(0x91);
    check::<Mersenne31>(0x92);
}

#[test]
fn truncated_eea_right_into_is_zero_alloc_steady_state() {
    let dividend = noise::<Gf16>(65, 0x93);
    let divisor = noise::<Gf16>(48, 0x94);
    let full = truncated_eea(&dividend, &divisor, 16).expect("reference eea");

    let mut scratch = EeaScratch::<Gf16>::new();
    let mut out = poly_ring::poly::TruncatedEeaRight::<Gf16>::zero();
    poly_ring::poly::truncated_eea_right_into(&dividend, &divisor, 16, &mut scratch, &mut out)
        .expect("warm right eea");
    assert_eq!(out.remainder, full.remainder);
    assert_eq!(out.b_cofactor, full.b_cofactor);

    assert_eq!(
        count_allocations(|| {
            poly_ring::poly::truncated_eea_right_into(
                &dividend,
                &divisor,
                16,
                &mut scratch,
                &mut out,
            )
            .expect("steady right eea");
        }),
        0,
        "steady-state truncated_eea_right_into must not allocate"
    );
    assert_eq!(out.remainder, full.remainder);
    assert_eq!(out.b_cofactor, full.b_cofactor);
}

#[test]
fn uniform_lane_and_lane_jet_multiplicity_plans_are_zero_alloc_steady_state() {
    fn check<F: poly_ring::poly::PolynomialField>() {
        let points = multiplicity_points::<F>(32);
        for &s in &[1_usize, 4] {
            let plan = MultiplicityPlan::<F>::uniform(&points, s, 64).expect("plan");
            let mut scratch = plan.scratch(4).expect("scratch");
            let coeffs = noise_values::<F>(64, 0x9500 + s as u64);
            let mut output = vec![Elem::<F>::ZERO; plan.total_weight()];
            plan.evaluate_into(&coeffs, &mut scratch, &mut output)
                .expect("warm scalar");
            assert_eq!(
                count_allocations(|| {
                    plan.evaluate_into(&coeffs, &mut scratch, &mut output)
                        .expect("steady scalar");
                }),
                0,
                "steady-state uniform s={s} scalar must not allocate"
            );
            let batch = 4;
            let packed = vec![0_u8; 64 * batch * F::BYTES];
            let mut batched = vec![0_u8; plan.total_weight() * batch * F::BYTES];
            plan.evaluate_batch_into(&packed, 64, batch, &mut scratch, &mut batched)
                .expect("warm batch");
            assert_eq!(
                count_allocations(|| {
                    plan.evaluate_batch_into(&packed, 64, batch, &mut scratch, &mut batched)
                        .expect("steady batch");
                }),
                0,
                "steady-state uniform s={s} batch must not allocate"
            );
        }
    }
    check::<Gf8B>();
    check::<Goldilocks>();
}

#[test]
fn barrett_modulus_plan_is_zero_alloc_steady_state() {
    let mut modulus = noise::<Mersenne31>(34, 0x9600);
    modulus
        .set_coefficient(33, Elem::<Mersenne31>::ONE)
        .expect("monic");
    let plan = poly_ring::poly::ModulusPlan::new(&modulus).expect("plan");
    let mut scratch = plan.scratch();
    let left = noise::<Mersenne31>(33, 0x9601);
    let right = noise::<Mersenne31>(33, 0x9602);
    let mut out = Polynomial::<Mersenne31>::zero();

    plan.multiply_into(&left, &right, &mut scratch, &mut out)
        .expect("warm mul");
    plan.square_into(&left, &mut scratch, &mut out)
        .expect("warm sq");
    plan.pow_into(&left, 7, &mut scratch, &mut out)
        .expect("warm pow");
    assert_eq!(
        count_allocations(|| {
            plan.multiply_into(&left, &right, &mut scratch, &mut out)
                .expect("mul");
            plan.square_into(&left, &mut scratch, &mut out).expect("sq");
            plan.pow_into(&left, 7, &mut scratch, &mut out)
                .expect("pow");
        }),
        0,
        "steady-state Barrett ModulusPlan operations must not allocate"
    );
}

#[test]
fn wave2_truncated_and_batched_paths_are_zero_alloc() {
    // Small-wide batched schoolbook: first call and steady state.
    let count = 16;
    let batch = 32;
    let full = 2 * count - 1;
    let left = vec![1_u8; count * batch * Gf8B::BYTES];
    let right = vec![2_u8; count * batch * Gf8B::BYTES];
    let mut output = vec![0_u8; full * batch * Gf8B::BYTES];
    let mut scratch = ConvolutionScratch::<Gf8B>::new(count, count, batch).expect("scratch");
    assert_eq!(
        count_allocations(|| {
            multiply_rows_into::<Gf8B>(
                &mut output,
                &left,
                count,
                &right,
                count,
                batch,
                full,
                &mut scratch,
            )
            .expect("small-wide first call");
        }),
        0,
        "first-call small-wide batched schoolbook must not allocate"
    );

    // Truncated Mulders short-product: first call and steady state.
    let m_count = 3200;
    let m_left = vec![1_u8; m_count * Gf8B::BYTES];
    let m_right = vec![3_u8; m_count * Gf8B::BYTES];
    let mut m_out = vec![0_u8; m_count * Gf8B::BYTES];
    let mut m_scratch = ConvolutionScratch::<Gf8B>::new(m_count, m_count, 1).expect("mulders");
    assert_eq!(
        count_allocations(|| {
            multiply_rows_into::<Gf8B>(
                &mut m_out,
                &m_left,
                m_count,
                &m_right,
                m_count,
                1,
                m_count,
                &mut m_scratch,
            )
            .expect("mulders first call");
        }),
        0,
        "first-call Mulders truncated product must not allocate"
    );

    // RemainderTree cyclic NTT + broadcast path: first call and steady state.
    let degree = 256;
    let mut modulus = noise::<Goldilocks>(degree + 1, 0x9F00);
    modulus
        .set_coefficient(degree, Elem::<Goldilocks>::ONE)
        .expect("monic");
    let tree = RemainderTree::<Goldilocks>::new(&[modulus], 2 * degree).expect("tree");
    let r_batch = 4;
    let mut r_scratch = tree.scratch(r_batch).expect("r_scratch");
    let r_in = vec![1_u8; (2 * degree) * r_batch * Goldilocks::BYTES];
    let mut r_out = vec![0_u8; degree * r_batch * Goldilocks::BYTES];
    assert_eq!(
        count_allocations(|| {
            tree.remainders_into(&r_in, 2 * degree, r_batch, &mut r_scratch, &mut r_out);
        }),
        0,
        "first-call cyclic NTT + broadcast remainder must not allocate"
    );
    assert_eq!(
        count_allocations(|| {
            tree.remainders_into(&r_in, 2 * degree, r_batch, &mut r_scratch, &mut r_out);
        }),
        0,
        "steady-state cyclic NTT + broadcast remainder must not allocate"
    );

    // JetPlan broadcast path: first call and steady state.
    let j_plan =
        poly_ring::jet::JetPlan::<Goldilocks>::new(Elem::<Goldilocks>::from_raw(5), 64, 64)
            .expect("jet plan");
    let j_batch = 4;
    let mut j_scratch = j_plan.scratch(j_batch).expect("jet scratch");
    let j_in = vec![1_u8; 64 * j_batch * Goldilocks::BYTES];
    let mut j_out = vec![0_u8; 64 * j_batch * Goldilocks::BYTES];
    assert_eq!(
        count_allocations(|| {
            j_plan.evaluate_batch_into(&j_in, 64, j_batch, &mut j_scratch, &mut j_out);
        }),
        0,
        "first-call JetPlan broadcast must not allocate"
    );
    assert_eq!(
        count_allocations(|| {
            j_plan.evaluate_batch_into(&j_in, 64, j_batch, &mut j_scratch, &mut j_out);
        }),
        0,
        "steady-state JetPlan broadcast must not allocate"
    );
}
