//! Presentation-generic invariants over the fields 1.0.0 served and the
//! presentations `fgf` 4.x added: flat binary fields of every degree,
//! normal and Cantor bases, generic prime residues, and `Components`
//! extension rows up to 24-byte lanes.
//!
//! The ordering contract: root and candidate ordering keys are the
//! presentation index ([`fgf::FieldElem::to_index`]). For every field 1.0.0
//! supported, the index induces the same order as the retired
//! little-endian packed key, so the frozen wire order is unchanged.

use crate::fields::{
    CubicPrime41, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf8B, Gf8Cantor, Gf8D, Gf8Normal,
    Gf12, Gf16, Gf32, Gf49, Gf64, Goldilocks, Mersenne31, QuadGoldilocks, QuadMersenne31,
};
use crate::oracles;
use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::{
    eval::evaluate_multipoint, eval::interpolate_lagrange, poly::Polynomial, roots::BaseFieldRoots,
    roots::base_field_roots, roots::linearized_roots,
};

// ---------------------------------------------------------------------------
// Ordering key: to_index versus the retired little-endian packed key.
// ---------------------------------------------------------------------------

/// The retired ordering key of `element`: the canonical packed bytes,
/// zero-extended to 16 bytes, read as a little-endian integer.
fn legacy_element_key<F: FieldBuffer>(element: Elem<F>) -> u128 {
    let mut bytes = [0_u8; 16];
    F::encode(&mut bytes[..F::BYTES], element);
    u128::from_le_bytes(bytes)
}

/// Deterministic index sample: every element of a small field, plus a
/// fixed-seed LCG spread over the whole order.
fn sample_indices(order: u128) -> Vec<u128> {
    let mut indices: Vec<u128> = (0..order.min(256)).collect();
    let mut state = 0x9E37_79B9_7F4A_7C15_u128;
    for _ in 0..512 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        indices.push(state % order);
    }
    indices
}

fn assert_index_ordering_matches_legacy_key<F: FieldBuffer>() {
    let elements: Vec<Elem<F>> = sample_indices(F::ORDER)
        .into_iter()
        .map(|index| Elem::<F>::from_index(index).expect("sample index below the field order"))
        .collect();
    let mut by_index = elements.clone();
    by_index.sort_by_key(|element| element.to_index());
    let mut by_legacy = elements;
    by_legacy.sort_by_key(|element| legacy_element_key::<F>(*element));
    assert_eq!(by_index, by_legacy, "ordering changed for the field");
}

#[test]
fn to_index_matches_the_legacy_little_endian_key_on_every_legacy_field() {
    assert_index_ordering_matches_legacy_key::<Gf8B>();
    assert_index_ordering_matches_legacy_key::<Gf8D>();
    assert_index_ordering_matches_legacy_key::<Gf16>();
    assert_index_ordering_matches_legacy_key::<Gf32>();
    assert_index_ordering_matches_legacy_key::<Gf64>();
    assert_index_ordering_matches_legacy_key::<FanPaar8>();
    assert_index_ordering_matches_legacy_key::<FanPaar16>();
    assert_index_ordering_matches_legacy_key::<FanPaar32>();
    assert_index_ordering_matches_legacy_key::<FanPaar64>();
    assert_index_ordering_matches_legacy_key::<Mersenne31>();
    assert_index_ordering_matches_legacy_key::<Goldilocks>();
    assert_index_ordering_matches_legacy_key::<QuadMersenne31>();
}

// ---------------------------------------------------------------------------
// Ring fixtures over the newly admitted presentations.
// ---------------------------------------------------------------------------

fn assert_ring_division_gcd<F: FieldBuffer>() {
    for seed in [0x21_u64, 0x55, 0x97] {
        let left = oracles::noise_poly::<F>(6, seed);
        let right = oracles::noise_poly::<F>(4, seed ^ 0xA5);
        if left.is_zero() || right.is_zero() {
            continue;
        }
        let product = left.multiply(&right).expect("product");
        assert_eq!(product, oracles::naive_multiply(&left, &right));

        let (quotient, remainder) = left.div_rem(&right).expect("division");
        let (naive_quotient, naive_remainder) = oracles::naive_div_rem(&left, &right);
        assert_eq!(quotient, naive_quotient);
        assert_eq!(remainder, naive_remainder);

        let common = left.gcd(&right).expect("gcd");
        let (naive_gcd, _, _) = oracles::naive_gcd_ext(&left, &right);
        assert_eq!(common, naive_gcd);
    }
}

fn assert_factorization_reconstructs<F: FieldBuffer>() {
    for seed in [0x3C_u64, 0x71, 0xB2] {
        let input = oracles::noise_poly::<F>(9, seed);
        if input.is_zero() {
            continue;
        }
        let monic_input = input.monic();
        let factors = monic_input.factor().expect("factorization");
        assert!(!factors.is_empty());
        let mut product = Polynomial::one().expect("one");
        for entry in &factors {
            assert!(entry.multiplicity >= 1);
            assert!(
                entry.factor.is_irreducible().expect("irreducibility check"),
                "a returned factor was reducible"
            );
            for _ in 0..entry.multiplicity {
                product = product.multiply(&entry.factor).expect("product");
            }
        }
        assert_eq!(product, monic_input, "factor product lost the input");
    }
}

fn assert_base_field_roots_planted<F: FieldBuffer>() {
    // Plant distinct roots `r` through the linear factor `X + (-r)`. The
    // indices stay below every order here: `ORDER - 2` is a valid element
    // of each.
    let planted: Vec<Elem<F>> = [1_u128, 5, 17, F::ORDER - 2]
        .into_iter()
        .map(|index| Elem::<F>::from_index(index).expect("index below the field order"))
        .collect();
    let mut polynomial = Polynomial::<F>::one().expect("one");
    for root in &planted {
        polynomial = polynomial.multiply_x_plus(root.neg()).expect("X + root");
    }
    let BaseFieldRoots::Finite(found) = base_field_roots(&polynomial).expect("roots") else {
        panic!("a nonzero polynomial vanished everywhere");
    };
    let mut expected = planted;
    expected.sort_by_key(|root| root.to_index());
    assert_eq!(found, expected, "the planted root set was not recovered");
    for root in &found {
        assert!(polynomial.evaluate(*root).is_zero());
    }
}

fn assert_base_field_roots_exhaustive<F: FieldBuffer>() {
    for seed in [0x3D_u64, 0x88] {
        let polynomial = oracles::noise_poly::<F>(6, seed);
        if polynomial.is_zero() {
            continue;
        }
        let brute_force: Vec<Elem<F>> = (0..F::ORDER)
            .map(|index| Elem::<F>::from_index(index).expect("index below the field order"))
            .filter(|point| polynomial.evaluate(*point).is_zero())
            .collect();
        let BaseFieldRoots::Finite(found) = base_field_roots(&polynomial).expect("roots") else {
            panic!("a nonzero polynomial vanished everywhere");
        };
        assert_eq!(found, brute_force, "a root was missed or invented");
    }
}

fn assert_evaluation_interpolation_round_trip<F: FieldBuffer>() {
    for seed in [0x44_u64, 0xC1] {
        let polynomial = oracles::noise_poly::<F>(8, seed);
        if polynomial.is_zero() {
            continue;
        }
        let points: Vec<Elem<F>> = (0_u128..9)
            .map(|index| Elem::<F>::from_index(index).expect("index"))
            .collect();
        let values = evaluate_multipoint(&polynomial, &points).expect("evaluation");
        for (point, value) in points.iter().zip(&values) {
            assert_eq!(&polynomial.evaluate(*point), value);
        }
        let interpolant = interpolate_lagrange(&points, &values).expect("interpolation");
        assert_eq!(interpolant, polynomial);
    }
}

/// Build a 2-linearized polynomial with nonzero coefficients at degrees
/// one, two, and four, plus an affine constant planted as `L(r)` for the
/// first low-order element with a nonzero image, so the linearized
/// equation `L(x) = affine` has the planted root `r` instead of possibly
/// reporting no affine roots.
fn linearized_input<F: FieldBuffer>(seed: u64) -> (Polynomial<F>, Elem<F>) {
    let noise = oracles::noise::<F>(5, seed);
    let mut coefficients = vec![Elem::<F>::ZERO; 5];
    coefficients[1] = if noise[1].is_zero() {
        Elem::<F>::ONE
    } else {
        noise[1]
    };
    coefficients[2] = noise[2];
    coefficients[4] = if noise[4].is_zero() {
        Elem::<F>::ONE
    } else {
        noise[4]
    };
    let polynomial = Polynomial::from_coefficients(&coefficients).expect("linearized");
    let planted = (1..=8_u128)
        .map(|index| Elem::<F>::from_index(index).expect("index below the field order"))
        .find(|point| !polynomial.evaluate(*point).is_zero())
        .expect("a low-order element with a nonzero linearized image");
    let affine = polynomial.evaluate(planted);
    (polynomial, affine)
}

fn assert_linearized_roots_exhaustive<F: fgf::binary::BinaryField + FieldBuffer>() {
    for seed in [0x6E_u64, 0xD1] {
        let (linearized, affine) = linearized_input::<F>(seed);
        let brute_force: Vec<Elem<F>> = (0..F::ORDER)
            .map(|index| Elem::<F>::from_index(index).expect("index below the field order"))
            .filter(|point| {
                let value = linearized.evaluate(*point).add(affine);
                value.is_zero()
            })
            .collect();
        let found = linearized_roots(&linearized, affine).expect("linearized roots");
        assert_eq!(found, brute_force, "the root space diverged");
        assert!(found.len().is_power_of_two());
    }
}

#[test]
fn ring_division_gcd_hold_on_new_presentations() {
    assert_ring_division_gcd::<Gf12>();
    assert_ring_division_gcd::<Gf8Normal>();
    assert_ring_division_gcd::<Gf8Cantor>();
    assert_ring_division_gcd::<Gf49>();
    assert_ring_division_gcd::<QuadGoldilocks>();
    assert_ring_division_gcd::<CubicPrime41>();
}

#[test]
fn factorization_reconstructs_the_input_on_new_presentations() {
    assert_factorization_reconstructs::<Gf12>();
    assert_factorization_reconstructs::<Gf8Normal>();
    assert_factorization_reconstructs::<Gf8Cantor>();
    assert_factorization_reconstructs::<Gf49>();
    assert_factorization_reconstructs::<QuadGoldilocks>();
    assert_factorization_reconstructs::<CubicPrime41>();
}

#[test]
fn base_field_roots_recover_planted_roots_on_new_presentations() {
    assert_base_field_roots_planted::<Gf12>();
    assert_base_field_roots_planted::<Gf8Normal>();
    assert_base_field_roots_planted::<Gf8Cantor>();
    assert_base_field_roots_planted::<Gf49>();
    assert_base_field_roots_planted::<QuadGoldilocks>();
    assert_base_field_roots_planted::<CubicPrime41>();
}

#[test]
fn base_field_roots_agree_with_brute_force_on_small_new_fields() {
    assert_base_field_roots_exhaustive::<Gf12>();
    assert_base_field_roots_exhaustive::<Gf8Normal>();
    assert_base_field_roots_exhaustive::<Gf8Cantor>();
    assert_base_field_roots_exhaustive::<Gf49>();
}

#[test]
fn evaluation_and_interpolation_round_trip_on_new_presentations() {
    assert_evaluation_interpolation_round_trip::<Gf12>();
    assert_evaluation_interpolation_round_trip::<Gf8Normal>();
    assert_evaluation_interpolation_round_trip::<Gf8Cantor>();
    assert_evaluation_interpolation_round_trip::<Gf49>();
    assert_evaluation_interpolation_round_trip::<QuadGoldilocks>();
    assert_evaluation_interpolation_round_trip::<CubicPrime41>();
}

#[test]
fn binary_only_apis_hold_on_new_binary_presentations() {
    assert_linearized_roots_exhaustive::<Gf12>();
    assert_linearized_roots_exhaustive::<Gf8Normal>();
    assert_linearized_roots_exhaustive::<Gf8Cantor>();
}
