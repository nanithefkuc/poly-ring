//! Prepared polynomial quotient-ring behavior.

use crate::fields::Mersenne31;
use fgf::Elem;
use poly_ring::{
    ComposeModError, ConstantModulusError, DivisionByZeroError, InverseError, ModulusError,
    NotInvertibleError, poly::ModulusPlan, poly::ModulusScratch, poly::Polynomial,
};

fn m31(value: u32) -> Elem<Mersenne31> {
    Elem::<Mersenne31>::from_raw(value)
}

fn polynomial(coefficients: &[u32]) -> Polynomial<Mersenne31> {
    Polynomial::from_coefficients(&coefficients.iter().copied().map(m31).collect::<Vec<_>>())
        .expect("polynomial")
}

#[test]
fn prepared_arithmetic_matches_direct_reduction() {
    let modulus = polynomial(&[1, 0, 0, 1]);
    let plan = ModulusPlan::new(&modulus).expect("plan");
    let left = polynomial(&[3, 4, 5, 6]);
    let right = polynomial(&[7, 8, 9]);

    assert_eq!(plan.modulus(), &modulus);
    assert_eq!(
        plan.reduce(&left).expect("reduce"),
        left.remainder(&modulus).unwrap()
    );
    assert_eq!(
        plan.multiply(&left, &right).expect("multiply"),
        left.multiply(&right).unwrap().remainder(&modulus).unwrap()
    );
    assert_eq!(
        plan.square(&left).expect("square"),
        left.square().unwrap().remainder(&modulus).unwrap()
    );

    let mut expected = Polynomial::<Mersenne31>::one().expect("one");
    for _ in 0..9 {
        expected = expected
            .multiply(&left)
            .unwrap()
            .remainder(&modulus)
            .unwrap();
    }
    assert_eq!(plan.pow(&left, 9).expect("power"), expected);
    assert!(plan.pow(&left, 0).expect("unit power").is_one());
}

#[test]
fn quotient_inverse_obeys_the_multiplicative_identity() {
    let modulus = polynomial(&[1, 0, 1]);
    let plan = ModulusPlan::new(&modulus).expect("plan");
    let value = polynomial(&[0, 1]);
    let inverse = plan.inverse(&value).expect("inverse");
    assert!(plan.multiply(&value, &inverse).expect("identity").is_one());

    let factor = polynomial(&[1, 1]);
    let reducible_modulus = factor.multiply(&polynomial(&[2, 1])).unwrap();
    let reducible_plan = ModulusPlan::new(&reducible_modulus).expect("plan");
    assert_eq!(
        reducible_plan.inverse(&factor),
        Err(InverseError::NotInvertible(NotInvertibleError))
    );
}

#[test]
fn prepared_modular_composition_matches_full_composition() {
    let modulus = polynomial(&[2, 0, 0, 1]);
    let outer = polynomial(&[1, 2, 3, 4]);
    let inner = polynomial(&[5, 1, 1]);
    let plan = ModulusPlan::new(&modulus).expect("plan");
    let expected = outer.compose(&inner).unwrap().remainder(&modulus).unwrap();

    assert_eq!(plan.compose(&outer, &inner).expect("compose"), expected);
    assert_eq!(
        outer.compose_mod(&inner, &modulus).expect("compose mod"),
        expected
    );

    let mut scratch = ModulusScratch::new();
    let mut output = Polynomial::zero();
    plan.compose_into(&outer, &inner, &mut scratch, &mut output)
        .expect("compose into");
    assert_eq!(output, expected);
    plan.compose_into(&outer, &inner, &mut scratch, &mut output)
        .expect("repeat compose");
    assert_eq!(output, expected);
}

#[test]
fn quotient_plan_rejects_degenerate_moduli() {
    assert_eq!(
        ModulusPlan::<Mersenne31>::new(&Polynomial::zero()),
        Err(ModulusError::ZeroModulus(DivisionByZeroError))
    );
    assert_eq!(
        ModulusPlan::new(&polynomial(&[7])),
        Err(ModulusError::ConstantModulus(ConstantModulusError))
    );
}

/// `compose_mod` reports a degenerate modulus through the composition
/// family and leaves both operands unchanged.
#[test]
fn compose_mod_reports_a_degenerate_modulus() {
    let outer = polynomial(&[1, 2, 3]);
    let inner = polynomial(&[4, 5]);
    assert_eq!(
        outer.compose_mod(&inner, &Polynomial::zero()),
        Err(ComposeModError::Modulus(ModulusError::ZeroModulus(
            DivisionByZeroError
        )))
    );
    assert_eq!(
        outer.compose_mod(&inner, &polynomial(&[7])),
        Err(ComposeModError::Modulus(ModulusError::ConstantModulus(
            ConstantModulusError
        )))
    );
    assert_eq!(outer.coefficient_count(), 3);
    assert_eq!(inner.coefficient_count(), 2);
}

#[test]
fn general_composition_agrees_after_evaluation() {
    let outer = polynomial(&[3, 1, 4, 1]);
    let inner = polynomial(&[5, 9, 2]);
    let composed = outer.compose(&inner).expect("compose");
    let point = m31(6);
    assert_eq!(
        composed.evaluate(point),
        outer.evaluate(inner.evaluate(point))
    );
}

#[test]
fn barrett_modulus_plan_matches_direct_division_across_fields() {
    fn check<F: fgf::FieldBuffer>(seed: u64) {
        for degree in [32_usize, 47, 70] {
            let mut modulus = crate::oracles::noise_poly::<F>(degree + 1, seed + degree as u64);
            modulus
                .set_coefficient(degree, fgf::FieldElem::ONE)
                .expect("monic");
            let plan = ModulusPlan::new(&modulus).expect("plan");
            let mut scratch = ModulusScratch::new();
            let left = crate::oracles::noise_poly::<F>(degree + 5, seed + 100);
            let right = crate::oracles::noise_poly::<F>(degree - 1, seed + 200);
            let huge = crate::oracles::noise_poly::<F>(2 * degree + 11, seed + 300);

            assert_eq!(
                plan.reduce(&left).expect("reduce"),
                left.remainder(&modulus).expect("direct")
            );
            assert_eq!(
                plan.reduce(&huge).expect("reduce huge"),
                huge.remainder(&modulus).expect("direct huge")
            );
            let mut out = Polynomial::zero();
            plan.multiply_into(&left, &right, &mut scratch, &mut out)
                .expect("mul");
            assert_eq!(
                out,
                left.multiply(&right)
                    .expect("prod")
                    .remainder(&modulus)
                    .expect("rem")
            );
            plan.square_into(&left, &mut scratch, &mut out)
                .expect("square");
            assert_eq!(
                out,
                left.multiply(&left)
                    .expect("sq")
                    .remainder(&modulus)
                    .expect("rem")
            );
            let mut pow_out = Polynomial::zero();
            plan.pow_into(&left, 13, &mut scratch, &mut pow_out)
                .expect("pow");
            assert_eq!(pow_out, left.pow_mod(13, &modulus).expect("pow_mod"));
            let outer = crate::oracles::noise_poly::<F>(5, seed + 400);
            let mut comp_out = Polynomial::zero();
            plan.compose_into(&outer, &right, &mut scratch, &mut comp_out)
                .expect("compose");
            assert_eq!(
                comp_out,
                outer
                    .compose(&right)
                    .expect("comp")
                    .remainder(&modulus)
                    .expect("rem")
            );
        }
    }
    check::<Mersenne31>(0x7000);
    check::<crate::fields::Goldilocks>(0x7100);
    check::<crate::fields::Gf8B>(0x7200);
    check::<crate::fields::Gf16>(0x7300);
}

#[test]
fn char2_square_into_matches_multiply_across_packed_thresholds() {
    fn check<F: fgf::FieldBuffer>(seed: u64) {
        for count in [1_usize, 2, 7, 8, 15, 16, 17, 33, 64] {
            let p = crate::oracles::noise_poly::<F>(count, seed + count as u64);
            let mut squared = Polynomial::zero();
            let mut expected = Polynomial::zero();
            p.square_into(&mut squared).expect("square_into");
            p.multiply_into(&p, &mut expected).expect("multiply_into");
            assert_eq!(squared, expected, "count={count} over {}", F::NAME);
        }
    }
    check::<crate::fields::Gf8B>(0x8100);
    check::<crate::fields::Gf16>(0x8200);
    check::<crate::fields::Gf64>(0x8300);
}

#[test]
fn barrett_modulus_plan_hits_cyclic_ntt_monic_fold_and_sub_power_degrees() {
    fn check<F: fgf::FieldBuffer>(degrees: &[usize], seed: u64) {
        for &degree in degrees {
            let mut modulus = crate::oracles::noise_poly::<F>(degree + 1, seed + degree as u64);
            modulus
                .set_coefficient(degree, fgf::FieldElem::ONE)
                .expect("monic");
            let plan = ModulusPlan::new(&modulus).expect("plan");
            let mut scratch = ModulusScratch::new();
            let mut out = Polynomial::zero();
            // Exercise both L == 2m and L < 2m.
            for &val_len in &[2 * degree, 2 * degree - 17, degree + 1] {
                let value = crate::oracles::noise_poly::<F>(val_len, seed ^ (val_len as u64));
                plan.reduce_into(&value, &mut scratch, &mut out)
                    .expect("reduce_into");
                assert_eq!(
                    out,
                    value.remainder(&modulus).expect("direct remainder"),
                    "{} deg={degree} len={val_len}",
                    F::NAME
                );
            }
        }
    }
    check::<crate::fields::Goldilocks>(&[256, 300], 0x9100);
    check::<crate::fields::QuadMersenne31>(&[256, 300], 0x9200);
    check::<Mersenne31>(&[1024, 1100], 0x9300);
    check::<crate::fields::Gf16>(&[256, 300], 0x9400);
}
