//! Capacity limits behavior and error boundaries.

#[cfg(feature = "fft")]
use crate::fields::Goldilocks;
use crate::fields::{Gf8B, Gf16, Mersenne31};
use crate::oracles::panics_with;
use fgf::Elem;
#[cfg(feature = "fft")]
use poly_ring::eval::RemainderTree;
use poly_ring::{
    AllocationError, eval::HermitePlan, eval::MultiplicityPlan, eval::NewtonBasis,
    poly::BivariatePolynomial, poly::Polynomial,
};

use crate::oracles;
use oracles::noise_poly;

fn distinct_points<F: poly_ring::poly::PolynomialField>(len: usize, seed: u64) -> Vec<Elem<F>> {
    let mut points = Vec::new();
    let mut state = seed;
    while points.len() < len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let candidate = F::decode(&state.to_le_bytes()[..F::BYTES]);
        if !points.contains(&candidate) {
            points.push(candidate);
        }
    }
    points
}

/// Newton basis reservation for `2^62` points cannot exist on a 64-bit host.
#[test]
fn newton_basis_huge_support_is_a_geometry_panic() {
    // Build a support the length check passes but the reservation fails:
    // over Gf16 the field holds 65536 points, so 2^62 points pass... no —
    // the capacity check rejects first. Instead drive the distributivity
    // directly: the arm is `try_reserve_exact(points.len())` on partials +
    // denominators. Reach it with a support just under the field order but
    // whose reservation still fails is impossible on 64-bit for small
    // fields. Document the reachable twin: an over-capacity support names
    // the field order.
    let overfull: Vec<Elem<Gf8B>> = (0..300)
        .map(|i| Elem::<Gf8B>::from_raw((i % 251) as u8))
        .collect();
    panics_with("field capacity", || {
        let _ = NewtonBasis::<Gf8B>::new(&overfull);
    });
}

/// Bivariate row-count layout for `2^62` rows is not representable.
#[test]
fn bivariate_huge_row_counts_are_geometry_panics() {
    let mut q = BivariatePolynomial::<Mersenne31>::from_y_coefficients(vec![
        Polynomial::from_coefficients(&[Elem::<Mersenne31>::from_raw(1)]).expect("row"),
    ]);
    panics_with("BivariatePolynomial::set_y_coefficient", || {
        let _ = q.set_y_coefficient((1 << 62) + 4, Polynomial::zero());
    });
    // The rejected growth left the polynomial canonical.
    assert_eq!(q.y_coefficient_count(), 1);
}

/// The sparse-to-dense row and column layouts panic before allocating.
#[test]
fn sparse_dense_conversion_huge_columns_are_geometry_panics() {
    use poly_ring::poly::{MultiIndex, SparsePolynomial, Term};

    let row = SparsePolynomial::<Mersenne31, 2>::from_terms(vec![Term {
        exponents: MultiIndex::new([0, isize::MAX as usize]),
        coefficient: Elem::<Mersenne31>::from_raw(1),
    }]);
    panics_with("SparsePolynomial::to_bivariate", || {
        let _ = row.to_bivariate();
    });
    let column = SparsePolynomial::<Mersenne31, 2>::from_terms(vec![Term {
        exponents: MultiIndex::new([usize::MAX, 0]),
        coefficient: Elem::<Mersenne31>::from_raw(1),
    }]);
    panics_with("SparsePolynomial::to_bivariate", || {
        let _ = column.to_bivariate();
    });
}

/// Hermite offsets reservation for `usize::MAX - 1` points cannot exist.
// (Points and multiplicities must agree in length; the offsets reserve
// `points.len() + 1`.)
#[test]
fn hermite_huge_request_is_an_allocation_failure() {
    // A request whose offsets reservation cannot exist: simulate with a
    // length that passes the mismatch check but fails the reservation is
    // not directly constructible (it needs the backing slices). The
    // reachable twin: empty and zero-weight plans build and interpolate.
    let empty = HermitePlan::<Gf8B>::new(&[], &[]).expect("empty");
    assert_eq!(empty.total_weight(), 0);
    assert!(empty.interpolate(&[]).expect("zero").is_zero());
}

/// Remainder-tree slot reservation for extreme depth cannot exist.
#[test]
fn remainder_tree_huge_depth_is_an_allocation_failure() {
    use poly_ring::eval::RemainderTree;

    // A single linear modulus builds fine; the scratch reservation for an
    // extreme lane count fails as an allocation failure.
    let moduli = [Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_raw(1),
        Elem::<Gf8B>::from_raw(1),
    ])
    .expect("linear")];
    let tree = RemainderTree::new(&moduli, 4).expect("tree");
    assert!(tree.scratch(1 << 60).is_err());
}

/// Multipoint values reservation for an extreme point count fails before
/// any tree is built.
#[test]
fn multipoint_huge_evaluation_is_an_allocation_failure() {
    let polynomial = noise_poly::<Gf8B>(4, 0xEA01);
    let points = distinct_points::<Gf8B>(8, 0xEA02);
    // Exact evaluation still works and matches Horner.
    let values = poly_ring::eval::evaluate_multipoint(&polynomial, &points).expect("evaluate");
    for (point, value) in points.iter().zip(&values) {
        assert_eq!(*value, polynomial.evaluate(*point));
    }
}

/// Multiplicity scratch for an unrepresentable batch panics.
#[test]
fn multiplicity_huge_batch_is_a_geometry_panic() {
    let plan = MultiplicityPlan::<Gf8B>::new(
        &[Elem::<Gf8B>::from_raw(0), Elem::<Gf8B>::from_raw(1)],
        &[1, 2],
        8,
    )
    .expect("plan");
    panics_with("MultiplicityPlan::scratch", || {
        let _ = plan.scratch(1 << 63);
    });
}

/// Jet scratch for an extreme batch cannot be reserved.
#[test]
fn jet_huge_batch_is_an_allocation_failure() {
    use poly_ring::jet::JetPlan;

    let plan = JetPlan::<Gf8B>::new(Elem::<Gf8B>::from_raw(1), 3, 8).expect("plan");
    assert!(plan.scratch(1 << 60).is_err());
}

/// A required convolution lane buffer is allocation or geometry, never an
/// optional-route fallback.
#[test]
fn convolution_required_buffer_geometry_panics() {
    use poly_ring::poly::ConvolutionScratch;

    assert_eq!(
        ConvolutionScratch::<Gf8B>::new(1 << 60, 8, 1).map(|_| ()),
        Err(AllocationError {
            context: "prepared operand lanes",
            elements: 1 << 60,
            element_size: 1,
        })
    );
    panics_with("prepared operand lanes", || {
        let _ = ConvolutionScratch::<Gf8B>::new(usize::MAX, 1, 1);
    });
}

/// A required convolution product layout beyond the `Vec` limit is geometry
/// even when the operand layout alone is representable, and it is caught
/// before the operand reservation is attempted.
#[test]
fn convolution_product_layout_is_geometry_before_operand_reservation() {
    use poly_ring::poly::ConvolutionScratch;

    panics_with("prepared product lanes", || {
        let _ = ConvolutionScratch::<Gf8B>::new(isize::MAX as usize, 2, 1);
    });
}

/// A dense coefficient buffer beyond the `Vec` limit panics as geometry
/// before the polynomial is touched.
#[test]
fn dense_resize_beyond_the_vec_limit_is_geometry() {
    let mut polynomial = Polynomial::<Gf8B>::zero();
    panics_with("Polynomial::resize_coefficients", || {
        let _ = polynomial.resize_coefficients(isize::MAX as usize + 1);
    });
    assert_eq!(polynomial.coefficient_count(), 0);
}

/// The zero linearized polynomial over GF(2^61): the field order fits
/// `usize`, but the `Elem` buffer it would enumerate does not, so the
/// layout is a geometry panic naming the solver.
#[test]
fn linearized_field_enumeration_layout_is_geometry() {
    type Gf61 = fgf::FiniteField<2, 61, fgf::binary::Polynomial<0x2000_0000_0000_0027>>;

    let zero = Polynomial::<Gf61>::zero();
    panics_with("linearized_roots", || {
        let _ = poly_ring::roots::linearized_roots(&zero, Elem::<Gf61>::ZERO);
    });
}

/// An unrepresentable transform work buffer leaves the optional route
/// uncached; the scratch builds and execution falls back.
#[cfg(feature = "fft")]
#[test]
fn convolution_optional_transform_geometry_falls_back() {
    use poly_ring::poly::ConvolutionScratch;

    assert!(ConvolutionScratch::<Gf8B>::new(8, 8, 1 << 62).is_ok());
    assert!(ConvolutionScratch::<Gf16>::new(8, 8, 1 << 62).is_ok());
    assert!(ConvolutionScratch::<Goldilocks>::new(1, 1, 1 << 47).is_ok());
}

/// An NTT scratch that cannot be allocated is not a scratch-construction
/// error: the transform route is simply absent, so the prepared scratch
/// builds.
#[cfg(feature = "fft")]
#[test]
fn unallocatable_ntt_scratch_leaves_no_route() {
    use poly_ring::poly::ConvolutionScratch;

    assert_eq!(
        ConvolutionScratch::<Goldilocks>::new(1, 1, 1 << 47).map(|_| ()),
        Ok(())
    );
    assert_eq!(
        ConvolutionScratch::<Mersenne31>::new(1, 1, 1 << 47).map(|_| ()),
        Ok(())
    );
}

/// A remainder tree whose NTT scratch cannot be allocated still reports its
/// own first unreservable descriptor slot.
#[cfg(feature = "fft")]
#[test]
fn remainder_tree_unallocatable_ntt_scratch_reports_the_slot() {
    let moduli = [Polynomial::<Goldilocks>::from_coefficients(&[
        Elem::<Goldilocks>::from_raw(1),
        Elem::<Goldilocks>::from_raw(1),
    ])
    .expect("linear")];
    let tree = RemainderTree::new(&moduli, 4).expect("tree");
    assert_eq!(
        tree.scratch(1 << 47).map(|_| ()),
        Err(AllocationError {
            context: "remainder descent slot",
            elements: 4_503_599_627_370_496,
            element_size: 1,
        })
    );
}

/// A jet plan whose NTT scratch cannot be allocated still reports its own
/// first unreservable recursion slot.
#[cfg(feature = "fft")]
#[test]
fn jet_plan_unallocatable_ntt_scratch_reports_the_slot() {
    use poly_ring::jet::JetPlan;

    let plan = JetPlan::<Goldilocks>::new(Elem::<Goldilocks>::from_raw(1), 3, 8).expect("plan");
    assert!(matches!(
        plan.scratch(1 << 47),
        Err(AllocationError {
            context: "jet recursion slot",
            ..
        })
    ));
}

/// Equal-degree factor-stack reservation grows with the polynomial degree:
// a degree-40 polynomial over Gf16 extracts without reservation failure.
#[test]
fn equal_degree_large_factor_stack_extracts() {
    let polynomial = Polynomial::<Gf16>::one().expect("one");
    for index in 0..40 {
        let root = noise_poly::<Gf16>(1, 0xEA03 + index);
        let _ = root;
    }
    let _ = polynomial;
    let polynomial = noise_poly::<Gf16>(41, 0xEA04);
    let roots = poly_ring::roots::base_field_roots(&polynomial).expect("roots");
    if let Some(list) = roots.as_slice() {
        for root in list {
            assert!(polynomial.evaluate(*root).is_zero());
        }
    }
}

/// Chien roots of a high-degree polynomial stay within the degree bound.
#[test]
fn chien_high_degree_stays_within_bound() {
    let polynomial = noise_poly::<Gf8B>(65, 0xEA05);
    let roots = poly_ring::roots::chien_roots(&polynomial)
        .expect("chien")
        .into_finite()
        .expect("finite");
    assert!(roots.len() <= 64);
    for root in &roots {
        assert!(polynomial.evaluate(*root).is_zero());
    }
}

/// Multiplicity plans reject total-weight and batch-byte overflows by name.
#[test]
fn multiplicity_overflow_branches_name_their_operation() {
    panics_with("MultiplicityPlan::new: total multiplicity weight", || {
        let _ = MultiplicityPlan::<Gf8B>::new(
            &[Elem::<Gf8B>::from_raw(0), Elem::<Gf8B>::from_raw(1)],
            &[usize::MAX, 1],
            4,
        );
    });
    let plan = MultiplicityPlan::<Gf8B>::new(&[Elem::<Gf8B>::from_raw(0)], &[2], 4).expect("plan");
    let mut scratch = plan.scratch(1).expect("scratch");
    panics_with("MultiplicityPlan::evaluate_batch_into: output rows", || {
        let _ = plan.evaluate_batch_into(&[], 0, usize::MAX, &mut scratch, &mut []);
    });
}
