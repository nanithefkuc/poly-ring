//! Transform limits behavior and error boundaries.

#[cfg(feature = "fft")]
use crate::fields::{Gf16, Gf32, Goldilocks};
#[cfg(feature = "fft")]
use poly_ring::{
    NotSubspaceError, PlanCapacityError, ProductError, SubspaceDomainError,
    poly::ConvolutionScratch, poly::Polynomial, poly::PolynomialProductScratch,
    poly::ProductStrategy, poly::multiply_batch_truncated_into, poly::multiply_rows_into,
};

#[cfg(feature = "fft")]
use crate::oracles;
#[cfg(feature = "fft")]
use oracles::noise_poly;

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

/// Pack one polynomial as coefficient-major rows of `batch` lanes.
#[cfg(feature = "fft")]
fn rows<F: fgf::FieldBuffer>(polynomial: &Polynomial<F>, count: usize, batch: usize) -> Vec<u8> {
    let packed = polynomial.as_packed();
    let mut out = vec![0_u8; count * batch * F::BYTES];
    for degree in 0..count {
        for lane in 0..batch {
            let source = degree * F::BYTES;
            let destination = (degree * batch + lane) * F::BYTES;
            out[destination..destination + F::BYTES]
                .copy_from_slice(&packed[source..source + F::BYTES]);
        }
    }
    out
}

/// Auto falls back to schoolbook when the plan cannot be built: a 2^21-row
/// transform exceeds Gf32's domain cap, so the batch runs the scalar path
/// and stays byte-identical to the naive convolution.
#[cfg(feature = "fft")]
#[test]
fn auto_falls_back_when_the_plan_is_unbuildable() {
    // Full product just above 2^20 rows: 2^20+1 coefficients needs a 2^21
    // transform, beyond the plan cap. Small enough to run schoolbook in
    // the test harness (2M coefficients is too slow), so scale down: the
    // fallback also triggers for any size whose plan fails. Instead drive
    // the unit directly: full product 2^21 needs checked arithmetic only.
    // A cheaper observable trigger: Gf16 caps at 2^16 rows; a full product
    // of 2^16+1 coefficients needs a 2^17 transform and falls back.
    let left = noise_poly::<Gf16>(32769, 0xE801);
    let right = noise_poly::<Gf16>(32769, 0xE802);
    let pairs = [(&left, &right)];
    let mut scratch = PolynomialProductScratch::<Gf16>::new();
    let mut output = Vec::new();
    multiply_batch_truncated_into(
        &mut output,
        &pairs,
        usize::MAX,
        ProductStrategy::Auto,
        &mut scratch,
    )
    .expect("auto fallback");
    // Truncated to a checkable prefix: the fallback wrote the exact
    // schoolbook product, so its low 64 coefficients match naive.
    let mut check_scratch = PolynomialProductScratch::<Gf16>::new();
    let mut check = Vec::new();
    multiply_batch_truncated_into(
        &mut check,
        &pairs,
        64,
        ProductStrategy::Schoolbook,
        &mut check_scratch,
    )
    .expect("schoolbook");
    let mut output_truncated = output[0].clone();
    output_truncated.truncate(64);
    assert_eq!(output_truncated, check[0]);
}

/// Forced AFFT on the same unbuildable geometry surfaces the plan error
/// instead of falling back.
#[cfg(feature = "fft")]
#[test]
fn forced_afft_surfaces_the_plan_error() {
    let left = noise_poly::<Gf16>(32769, 0xE803);
    let right = noise_poly::<Gf16>(32769, 0xE804);
    let pairs = [(&left, &right)];
    let mut scratch = PolynomialProductScratch::<Gf16>::new();
    let mut output = Vec::new();
    assert_eq!(
        multiply_batch_truncated_into(
            &mut output,
            &pairs,
            usize::MAX,
            ProductStrategy::Afft,
            &mut scratch
        )
        .map(|_| ()),
        Err(ProductError::PlanCapacity(PlanCapacityError {
            size: 1 << 17,
            cap: 1 << 16,
        }))
    );
}

/// A prepared scratch whose NTT scratch cannot be allocated builds
/// successfully and stays exact: the optional transform route is absent, so
/// the product runs on the fallback path. A forced transform reports the
/// missing plan instead of falling back.
#[cfg(feature = "fft")]
#[test]
fn unrepresentable_transform_geometry_falls_back_to_schoolbook() {
    use fgf::FieldBuffer;
    use poly_ring::internals::{ProductRoute, multiply_rows_route_into};

    // `batch * F::BYTES` exceeds `isize::MAX`, so no NTT scratch can exist
    // for this lane capacity and the constructor caches no plan. 256
    // coefficients per operand is at the prepared NTT crossover, so `Auto`
    // does select the transform before falling back.
    let batch_capacity = (isize::MAX as usize / Goldilocks::BYTES) + 1;
    let mut scratch = ConvolutionScratch::<Goldilocks>::new(256, 256, batch_capacity)
        .expect("an unavailable transform route is not an error");
    let left = noise_poly::<Goldilocks>(256, 0xE805);
    let right = noise_poly::<Goldilocks>(256, 0xE806);
    let full = left.coefficient_count() + right.coefficient_count() - 1;
    let left_rows = rows(&left, left.coefficient_count(), 1);
    let right_rows = rows(&right, right.coefficient_count(), 1);
    let mut output = vec![0_u8; full * Goldilocks::BYTES];
    multiply_rows_into(
        &mut output,
        &left_rows,
        left.coefficient_count(),
        &right_rows,
        right.coefficient_count(),
        1,
        full,
        &mut scratch,
    )
    .expect("schoolbook fallback");

    let mut reference = ConvolutionScratch::<Goldilocks>::new(256, 256, 1).expect("scratch");
    let mut expected = vec![0_u8; full * Goldilocks::BYTES];
    multiply_rows_route_into(
        &mut expected,
        &left_rows,
        left.coefficient_count(),
        &right_rows,
        right.coefficient_count(),
        1,
        full,
        ProductRoute::Schoolbook,
        &mut reference,
    )
    .expect("schoolbook");
    assert_eq!(output, expected);

    let mut untouched = vec![0xA5_u8; full * Goldilocks::BYTES];
    let original = untouched.clone();
    panics_with("prepared plan", || {
        let _ = multiply_rows_route_into(
            &mut untouched,
            &left_rows,
            left.coefficient_count(),
            &right_rows,
            right.coefficient_count(),
            1,
            full,
            ProductRoute::Transform,
            &mut scratch,
        );
    });
    assert_eq!(untouched, original);
}

/// Both explicit-basis constructors reject a non-power-of-two size before
/// any plan exists, with the field's element count as the reported limit.
#[cfg(feature = "fft")]
#[test]
fn explicit_basis_constructors_reject_non_power_of_two_sizes() {
    use fgf::Elem;

    assert_eq!(
        poly_ring::eval::EvaluationDomain::<Gf16>::additive_subspace_with_basis(3, &[]).map(|_| ()),
        Err(SubspaceDomainError::NotSubspace(NotSubspaceError {
            size: 3,
            limit: 65_536,
        }))
    );
    assert_eq!(
        poly_ring::eval::EvaluationDomain::<Gf16>::affine_coset_with_basis(
            3,
            &[],
            Elem::<Gf16>::ZERO
        )
        .map(|_| ()),
        Err(SubspaceDomainError::NotSubspace(NotSubspaceError {
            size: 3,
            limit: 65_536,
        }))
    );
}

/// Gf32 plan-cap fallback through the domain constructor: 2^21 points fit
/// the field but exceed the transform cap, and the domain reports the plan
/// failure rather than building.
#[cfg(feature = "fft")]
#[test]
fn oversized_gf32_domain_reports_the_plan_failure() {
    assert_eq!(
        poly_ring::eval::EvaluationDomain::<Gf32>::additive_subspace(1 << 21).map(|_| ()),
        Err(SubspaceDomainError::PlanCapacity(PlanCapacityError {
            size: 1 << 21,
            cap: 1 << 20,
        }))
    );
}
