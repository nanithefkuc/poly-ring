//! Transform composition branches: coset evaluation, long-polynomial
//! reduction, and interpolation error paths.
//!
//! The agreement suites evaluate short polynomials on subspaces; every test
//! here takes a branch they never reach — coset domains, inputs longer than
//! the plan (vanishing reduction), `into` reuse, and interpolation length
//! validation — each against independent Horner evaluation.

#[cfg(feature = "fft")]
use crate::fields::{Gf8B, Gf16};
#[cfg(feature = "fft")]
use butterfly_fft::transform::TransformPlan;
#[cfg(feature = "fft")]
use fgf::Elem;
#[cfg(feature = "fft")]
use fgf::FieldBuffer;
#[cfg(feature = "fft")]
use poly_ring::{eval::TransformScratch, eval::evaluate_coset_into, poly::Polynomial};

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

#[cfg(feature = "fft")]
fn check_subspace_long_reduction() {
    let plan = TransformPlan::<Gf16>::new(16);
    let mut scratch = TransformScratch::new();
    // Longer than the plan: the vanishing reduction runs first, and the
    // values still match Horner at every plan point.
    let polynomial = noise_poly::<Gf16>(40, 0xF101);
    let values =
        poly_ring::eval::evaluate_subspace(&polynomial, &plan, &mut scratch).expect("evaluate");
    assert_eq!(values.len(), 16);
    for (index, value) in values.iter().enumerate() {
        assert_eq!(*value, polynomial.evaluate(plan.point_element(index)));
    }
    // The `into` form reuses the scratch and the output vector.
    let mut reused = vec![Elem::<Gf16>::ZERO; 3];
    poly_ring::eval::evaluate_subspace_into(&mut reused, &polynomial, &plan, &mut scratch)
        .expect("into");
    assert_eq!(reused, values);
    let _ = TransformScratch::default();
}

/// A polynomial longer than the subspace is reduced by the vanishing
/// polynomial first; the `into` form reuses buffers and agrees.
#[cfg(feature = "fft")]
#[test]
fn long_polynomial_reduces_before_subspace_evaluation() {
    check_subspace_long_reduction();
}

/// Coset evaluation matches Horner at every shifted plan point, for short
/// and over-length inputs alike.
#[cfg(feature = "fft")]
#[test]
fn coset_evaluation_matches_horner_at_shifted_points() {
    use poly_ring::eval::EvaluationDomain;

    let shift = Elem::<Gf16>::GENERATOR.pow(3);
    let domain = EvaluationDomain::<Gf16>::affine_coset(16, shift).expect("coset domain");
    let plan = domain.transform_plan().expect("plan");
    let coset_points = domain.points().to_vec();
    let mut scratch = TransformScratch::new();
    for (seed, len) in [(0xF102_u64, 7_usize), (0xF103, 40)] {
        let polynomial = noise_poly::<Gf16>(len, seed);
        let mut values = Vec::new();
        evaluate_coset_into(&mut values, &polynomial, plan, &mut scratch).expect("coset");
        assert_eq!(values.len(), 16);
        for (value, point) in values.iter().zip(&coset_points) {
            assert_eq!(*value, polynomial.evaluate(*point));
        }
    }
}

/// Coset domains evaluate and interpolate through the domain facade,
/// agreeing with the direct transform calls.
#[cfg(feature = "fft")]
#[test]
fn coset_domain_matches_direct_transform_calls() {
    use poly_ring::{eval::DomainScratch, eval::EvaluationDomain};

    let domain = EvaluationDomain::<Gf16>::affine_coset(16, Elem::<Gf16>::GENERATOR.pow(5))
        .expect("coset domain");
    assert!(domain.transform_plan().is_some());
    let polynomial = noise_poly::<Gf16>(10, 0xF104);
    let mut scratch = DomainScratch::new();
    let mut values = Vec::new();
    domain
        .evaluate_into(&polynomial, &mut scratch, &mut values)
        .expect("evaluate");
    assert_eq!(values.len(), 16);
    for (value, point) in values.iter().zip(domain.points()) {
        assert_eq!(*value, polynomial.evaluate(*point));
    }
    // Interpolation through the coset inverts evaluation below the size.
    let mut output = Polynomial::zero();
    domain
        .interpolate_into(&values, &mut scratch, &mut output)
        .expect("interpolate");
    assert!(output.degree().is_none_or(|degree| degree < 16));
    for (value, point) in values.iter().zip(domain.points()) {
        assert_eq!(output.evaluate(*point), *value);
    }
}

/// Subspace domains with an explicit basis evaluate through the transform,
/// and interpolation inverts evaluation.
#[cfg(feature = "fft")]
#[test]
fn explicit_basis_domain_evaluates_through_transform() {
    use poly_ring::{eval::DomainScratch, eval::EvaluationDomain};

    let basis: Vec<Elem<Gf8B>> = (0..3)
        .map(|bit| Gf8B::decode(&(1_u128 << bit).to_le_bytes()[..Gf8B::BYTES]))
        .collect();
    let domain = EvaluationDomain::<Gf8B>::additive_subspace_with_basis(8, &basis).expect("domain");
    assert!(domain.transform_plan().is_some());
    let polynomial = noise_poly::<Gf8B>(5, 0xF105);
    let mut scratch = DomainScratch::new();
    let mut values = Vec::new();
    domain
        .evaluate_into(&polynomial, &mut scratch, &mut values)
        .expect("evaluate");
    assert_eq!(values.len(), 8);
    for (value, point) in values.iter().zip(domain.points()) {
        assert_eq!(*value, polynomial.evaluate(*point));
    }
    // Short interpolant inverts: interpolate then re-evaluate is identity.
    let mut output = Polynomial::zero();
    domain
        .interpolate_into(&values, &mut scratch, &mut output)
        .expect("interpolate");
    let mut round_trip = Vec::new();
    domain
        .evaluate_into(&output, &mut scratch, &mut round_trip)
        .expect("re-evaluate");
    assert_eq!(round_trip, values);
}

/// Interpolation rejects a value vector that does not match the plan size,
/// on both the direct and facade paths.
#[cfg(feature = "fft")]
#[test]
fn interpolation_rejects_short_value_vectors() {
    use poly_ring::{eval::DomainScratch, eval::EvaluationDomain};

    let plan = TransformPlan::<Gf16>::new(16);
    let mut scratch = TransformScratch::new();
    panics_with("interpolate_subspace_into", || {
        let _ =
            poly_ring::eval::interpolate_subspace(&plan, &[Elem::<Gf16>::ZERO; 7], &mut scratch);
    });
    let domain = EvaluationDomain::<Gf16>::additive_subspace(16).expect("domain");
    let mut domain_scratch = DomainScratch::new();
    let mut output = Polynomial::zero();
    panics_with("interpolate_subspace_into", || {
        let _ = domain.interpolate_into(&[Elem::<Gf16>::ZERO; 7], &mut domain_scratch, &mut output);
    });
}
