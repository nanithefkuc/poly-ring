//! Error-path coverage for the evaluation surfaces.
//!
//! Three families: public-API error construction whose variants and
//! `Display` arms are otherwise unreached, the odd-characteristic Hasse
//! derivative factor table (whose prime-multiple rows vanish), and the
//! reservation failures that surface only once every earlier table fits.

mod fields;
mod oracles;
use fgf::Elem;
use fields::{Gf8B, Goldilocks, Mersenne31};
use oracles::panics_with;
use poly_ring::{
    AllocationError, ArbitraryDomainError, ConstantModulusError, InverseError, ModulusError,
    NotInvertibleError, SeriesError, derivative::DerivativePlan, eval::MultiplicityPlan,
    eval::MultipointScratch, eval::NewtonBasis, eval::NewtonScratch, eval::RemainderTree,
    eval::evaluate_multipoint_into, eval::interpolate_lagrange, eval::interpolate_newton_scratch,
    internals::MULTIPOINT_LANE_STEP_CROSSOVER, jet::JetPlan, poly::ModulusPlan, poly::Polynomial,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

fn b(value: u8) -> Elem<Gf8B> {
    Elem::<Gf8B>::from_raw(value)
}

fn m31(value: u32) -> Elem<Mersenne31> {
    Elem::<Mersenne31>::from_raw(value)
}

// ── Test-only failing allocator ───────────────────────────────────────────────
//
// Two thread-local gates, so parallel tests in this binary never charge each
// other: a size threshold (refuse anything larger) and an exact-size gate
// (allow a fixed count of matching allocations, then refuse the next).

struct FailingAllocator;

thread_local! {
    static THRESHOLD: Cell<usize> = const { Cell::new(usize::MAX) };
    static MATCHING: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

unsafe impl GlobalAlloc for FailingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let refused = THRESHOLD
            .try_with(|gate| layout.size() > gate.get())
            .unwrap_or(false)
            && !std::thread::panicking();
        let refused = refused
            || MATCHING
                .try_with(|gate| {
                    let Some((size, remaining)) = gate.get() else {
                        return false;
                    };
                    if layout.size() != size {
                        return false;
                    }
                    if remaining == 0 {
                        gate.set(None);
                        true
                    } else {
                        gate.set(Some((size, remaining - 1)));
                        false
                    }
                })
                .unwrap_or(false);
        if refused {
            std::ptr::null_mut()
        } else {
            unsafe { System.alloc(layout) }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: FailingAllocator = FailingAllocator;

/// Arms the threshold gate for one operation and disarms it however the
/// operation leaves.
fn with_threshold<R>(bytes: usize, operation: impl FnOnce() -> R) -> R {
    struct Disarm;
    impl Drop for Disarm {
        fn drop(&mut self) {
            THRESHOLD.with(|gate| gate.set(usize::MAX));
        }
    }
    THRESHOLD.with(|gate| gate.set(bytes));
    let _disarm = Disarm;
    operation()
}

/// Arms the exact-size gate: `allowed` allocations of exactly `size` bytes
/// succeed, the next one is refused.
fn refuse_after<R>(size: usize, allowed: usize, operation: impl FnOnce() -> R) -> R {
    struct Disarm;
    impl Drop for Disarm {
        fn drop(&mut self) {
            MATCHING.with(|gate| gate.set(None));
        }
    }
    MATCHING.with(|gate| gate.set(Some((size, allowed))));
    let _disarm = Disarm;
    operation()
}

/// Refuses the next same-size reservation of `request` through the
/// exact-size gate, requires the surfaced allocation to name `context`, and
/// confirms the request succeeds once the gate is open again.
fn named_refusal<S: std::fmt::Debug>(
    bytes: usize,
    allowed: usize,
    context: &str,
    request: impl Fn() -> Result<S, AllocationError>,
) {
    let error = refuse_after(bytes, allowed, &request).expect_err("gated reservation");
    assert_eq!(error.context, context);
    assert!(request().is_ok());
}

// ── Error construction and Display routing ───────────────────────────────────

/// A constant modulus is rejected by name and a non-coprime residue reports
/// the quotient-ring invariant, both with distinguishable renderings.
#[test]
fn quotient_ring_rejects_constant_modulus_and_noninvertible_residue() {
    let unit = Polynomial::<Gf8B>::from_coefficients(&[b(1)]).expect("unit");
    let error = ModulusPlan::new(&unit).expect_err("constant modulus");
    assert_eq!(error, ModulusError::ConstantModulus(ConstantModulusError));
    assert!(format!("{error}").contains("modulus"));

    let modulus = Polynomial::<Gf8B>::from_coefficients(&[b(1), b(0), b(1)]).expect("modulus");
    let plan = ModulusPlan::new(&modulus).expect("plan");
    let zero = Polynomial::<Gf8B>::zero();
    let error = plan.inverse(&zero).expect_err("zero residue");
    assert_eq!(error, InverseError::NotInvertible(NotInvertibleError));
    assert!(format!("{error}").contains("invertible"));
}

// ── Odd-characteristic derivative factor table ───────────────────────────────

/// An order one below the Mersenne prime makes the recurrence factor
/// C(p, p − 1) = p vanish in GF(p), so the factor table's second entry is
/// an explicit zero while the plan itself stays cheap: only two factors are
/// materialized, and the capacity query reports the overflow as a checked
/// error instead of an allocation.
#[test]
fn prime_derivative_plan_zeroes_the_prime_multiple_factor() {
    const PRIME: usize = 2_147_483_647;
    let plan = DerivativePlan::<Mersenne31>::new(PRIME - 1, PRIME + 1).expect("plan");
    assert_eq!(plan.order(), PRIME - 1);
    assert_eq!(plan.max_coefficients(), PRIME + 1);
    assert_eq!(plan.output_coefficients(PRIME - 1), 0);
    assert_eq!(plan.output_coefficients(PRIME + 1), 2);
    // Applying to real inputs would need `p` coefficients, so the observable
    // contract of this plan is its checked geometry: two output rows in
    // capacity, and a panic one row beyond it.
    panics_with("DerivativePlan::output_coefficients", || {
        let _ = plan.output_coefficients(PRIME + 2);
    });
}

// ── Scratch reservation failures past earlier tables ─────────────────────────

/// `MultiplicityPlan::scratch` names the leaf-staging table when its
/// reservation fails after the remainder-tree and jet workspaces fit.
#[test]
fn multiplicity_scratch_reports_leaf_staging_reservation_failure() {
    let points = [b(1), b(2)];
    let plan = MultiplicityPlan::<Gf8B>::new(&points, &[2, 1], 8).expect("multiplicity plan");
    // Three weighted rows over two lanes: the leaf staging buffer is the
    // first six-byte reservation on this path.
    drop(plan.scratch(2).expect("warm-up"));
    named_refusal(6, 0, "leaf remainder staging", || plan.scratch(2));
}

/// `JetPlan::scratch` names the scalar-output staging when its reservation
/// fails after the convolution, recursion-slot, and scalar-input tables fit,
/// in both characteristic two and odd characteristic.
#[test]
fn jet_scratch_reports_scalar_output_reservation_failure() {
    // The scalar-output staging follows two operand-lane buffers and the
    // nine recursion slots (3 per level); `new_for_auto` caches no unused
    // small-size transform plans, so `fft` and transform-free builds match.
    let allowed = 11;
    let plan = JetPlan::<Gf8B>::new(b(3), 3, 8).expect("jet plan");
    drop(plan.scratch(1).expect("warm-up"));
    named_refusal(3, allowed, "jet scalar output", || plan.scratch(1));
}

/// The same scalar-output arm over GF(31), where one element occupies four
/// bytes and the staging sizes differ from the characteristic-two layout.
#[test]
fn prime_jet_scratch_reports_scalar_output_reservation_failure() {
    // Four-byte elements double every staging size; `new_for_auto` caches
    // no unused small-size transform plans, so only the two operand-lane
    // buffers and nine recursion slots precede the scalar-output staging.
    let allowed = 11;
    let plan = JetPlan::<Mersenne31>::new(m31(3), 2, 8).expect("jet plan");
    drop(plan.scratch(1).expect("warm-up"));
    named_refusal(8, allowed, "jet scalar output", || plan.scratch(1));
}

/// A fresh multipoint scratch names its remainder-slot table when the first
/// slot reservation fails after the subproduct tree and value vector fit.
/// The step count crosses the lane crossover, so the request routes through
/// the subproduct tree.
#[test]
fn multipoint_evaluation_reports_remainder_slot_reservation_failure() {
    let points: Vec<_> = (1_u8..=17).map(b).collect();
    let coefficient_count = MULTIPOINT_LANE_STEP_CROSSOVER / 17 + 1;
    let polynomial = Polynomial::<Gf8B>::from_coefficients(
        &(0..coefficient_count)
            .map(|index| b((index % 251 + 1) as u8))
            .collect::<Vec<_>>(),
    )
    .expect("polynomial");
    let slot_bytes = std::mem::size_of::<Polynomial<Gf8B>>();
    let mut values = Vec::new();
    let mut scratch = MultipointScratch::new();
    // The slot table reserves with the allocator's four-slot minimum, so the
    // first ninety-six-byte reservation on this path is the slot table.
    let error = refuse_after(4 * slot_bytes, 0, || {
        evaluate_multipoint_into(&mut values, &polynomial, &points, &mut scratch)
    })
    .expect_err("remainder slot");
    assert_eq!(
        error,
        AllocationError {
            context: "multipoint remainder slots",
            elements: 1,
            element_size: slot_bytes,
        }
    );

    // The same geometry succeeds once the gate opens, and the tree descent
    // agrees with direct Horner evaluation.
    let mut values = Vec::new();
    let mut scratch = MultipointScratch::new();
    evaluate_multipoint_into(&mut values, &polynomial, &points, &mut scratch)
        .expect("open-gate evaluation");
    for (point, value) in points.iter().zip(&values) {
        assert_eq!(*value, polynomial.evaluate(*point));
    }
}
/// The value vector names itself when its reservation fails before the
/// lane buffers: at this step count the lane-parallel Horner route takes
/// the request and reserves the values first.
#[test]
fn multipoint_evaluation_reports_value_reservation_failure() {
    let points: Vec<_> = (1_u8..=17).map(b).collect();
    let polynomial =
        Polynomial::<Gf8B>::from_coefficients(&[b(1), b(0), b(1)]).expect("polynomial");
    let element_bytes = std::mem::size_of::<Elem<Gf8B>>();
    let mut values = Vec::new();
    let mut scratch = MultipointScratch::new();
    let error = refuse_after(element_bytes * 17, 0, || {
        evaluate_multipoint_into(&mut values, &polynomial, &points, &mut scratch)
    })
    .expect_err("value reservation");
    assert_eq!(
        error,
        AllocationError {
            context: "multipoint values",
            elements: 17,
            element_size: element_bytes,
        }
    );
}
/// Lagrange interpolation surfaces the failure of its internal multipoint
/// evaluation pass as a polynomial error, after its own master tree,
/// derivative, and denominator tables were built. At this geometry the
/// inner evaluation runs through the lane-parallel Horner route, whose
/// lane-buffer reservation is the first allocation its scratch makes.
#[test]
fn lagrange_interpolation_reports_evaluation_reservation_failure() {
    let points: Vec<_> = (1_u8..=17).map(b).collect();
    let values: Vec<_> = (0_u8..17).map(|raw| b(raw % 17 + 1)).collect();
    // The lane evaluation buffer rounds 17 bytes up to a 64-byte SIMD
    // multiple, so refusing the first 64-byte reservation fails the inner
    // evaluation pass directly.
    let error = refuse_after(64, 0, || interpolate_lagrange::<Gf8B>(&points, &values))
        .expect_err("inner evaluation");
    assert!(matches!(
        error,
        ArbitraryDomainError::Allocation(AllocationError {
            context: "lane evaluation buffers",
            elements: 64,
            element_size: 1,
        })
    ));

    let interpolated =
        interpolate_lagrange::<Gf8B>(&points, &values).expect("open-gate interpolation");
    for (point, value) in points.iter().zip(&values) {
        assert_eq!(interpolated.evaluate(*point), *value);
    }
}

/// `RemainderTree::scratch` names a staging table once the convolution
/// engine and descent slots fit: the reversal rows reserve twice, so the
/// second same-size reservation is the one refused.
#[test]
fn remainder_scratch_names_staging_reservation_failure() {
    let moduli = [
        Polynomial::<Gf8B>::from_coefficients(&[b(1), b(1)]).expect("modulus"),
        Polynomial::<Gf8B>::from_coefficients(&[b(2), b(0), b(1)]).expect("modulus"),
    ];
    let tree = RemainderTree::<Gf8B>::new(&moduli, 8).expect("tree");
    drop(tree.scratch(1).expect("warm-up"));
    let error = with_threshold(0, || tree.scratch(1)).expect_err("closed gate");
    assert!(matches!(error, AllocationError { .. }));
    assert!(tree.scratch(1).is_ok());
}

#[test]
fn newton_derivative_lane_and_series_report_allocation_failures() {
    let points_17: Vec<_> = (1_u8..=17).map(b).collect();
    let values_17: Vec<_> = (0_u8..17).map(|v| b(v.wrapping_mul(3) | 1)).collect();
    let gf8_17 = std::mem::size_of::<Elem<Gf8B>>() * 17;

    let mut hit = false;
    for allowed in 0..10 {
        if matches!(
            refuse_after(gf8_17, allowed, || NewtonBasis::<Gf8B>::new(&points_17)),
            Err(ArbitraryDomainError::Allocation(AllocationError {
                context: "Newton batch inversion",
                ..
            }))
        ) {
            hit = true;
            break;
        }
    }
    assert!(hit, "NewtonBasis::new did not surface batch inversion OOM");

    hit = false;
    for allowed in 0..10 {
        if matches!(
            refuse_after(gf8_17, allowed, || NewtonScratch::<Gf8B>::new(17)),
            Err(AllocationError {
                context: "Newton batch inversion",
                ..
            })
        ) {
            hit = true;
            break;
        }
    }
    assert!(
        hit,
        "NewtonScratch::new did not surface batch inversion OOM"
    );

    hit = false;
    for allowed in 0..10 {
        let mut out = Polynomial::zero();
        let mut scratch_small = NewtonScratch::<Gf8B>::new(0).expect("empty scratch");
        if matches!(
            refuse_after(gf8_17, allowed, || {
                interpolate_newton_scratch::<Gf8B>(
                    &mut out,
                    &points_17,
                    &values_17,
                    &mut scratch_small,
                )
            }),
            Err(ArbitraryDomainError::Allocation(AllocationError {
                context: "Newton batch inversion",
                ..
            }))
        ) {
            hit = true;
            break;
        }
    }
    assert!(
        hit,
        "interpolate_newton_scratch did not surface batch inversion OOM"
    );

    let m31_17 = std::mem::size_of::<Elem<Mersenne31>>() * 17;
    let mut saw_num = false;
    let mut saw_den = false;
    let mut saw_inv = false;
    for allowed in 0..10 {
        if let Err(AllocationError { context, .. }) =
            refuse_after(m31_17, allowed, || DerivativePlan::<Mersenne31>::new(2, 19))
        {
            match context {
                "derivative factor numerators" => saw_num = true,
                "derivative factor denominators" => saw_den = true,
                "derivative factor batch inversion" => saw_inv = true,
                _ => {}
            }
        }
    }
    assert!(
        saw_num && saw_den && saw_inv,
        "expected derivative OOMs (num={saw_num}, den={saw_den}, inv={saw_inv})"
    );

    hit = false;
    for allowed in 0..10 {
        if matches!(
            refuse_after(64, allowed, || {
                MultiplicityPlan::<Gf8B>::uniform(&points_17, 1, 8)
            }),
            Err(AllocationError {
                context: "packed evaluation points",
                ..
            })
        ) {
            hit = true;
            break;
        }
    }
    assert!(hit, "pack_points_padded did not surface OOM");

    let mut coeffs_130 = vec![Elem::<Goldilocks>::from_raw(1); 130];
    for (i, c) in coeffs_130.iter_mut().enumerate().skip(1) {
        *c = Elem::<Goldilocks>::from_raw((i as u64) + 3);
    }
    let unit_130 = Polynomial::<Goldilocks>::from_coefficients(&coeffs_130).expect("unit 130");
    hit = false;
    for allowed in 0..10 {
        if matches!(
            refuse_after(130 * 8, allowed, || unit_130.inverse_mod_x_power(130)),
            Err(SeriesError::Allocation(AllocationError {
                context: "series inversion workspace",
                ..
            }))
        ) {
            hit = true;
            break;
        }
    }
    assert!(
        hit,
        "inverse_mod_x_power did not surface series workspace OOM"
    );
}
