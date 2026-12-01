//! Linearized-solver edges: brute-force agreement across presentations,
//! inconsistent affine systems, multi-dimensional kernels, and the
//! enumeration/error boundaries.
//!
//! Enumeration overflow is typed: `Gf64` has order `2^64`, which does not
//! fit `usize`, so the zero linearized polynomial returns
//! `ConfigError::GeometryOverflow` instead of enumerating the field. The
//! allocator-gated refusal of the root vector is covered in
//! `alloc_resistance.rs`.

use crate::fields::{Gf8B, Gf8Normal, Gf12, Gf16, Gf64};
use fgf::Elem;
use fgf::Field;
use fgf::FieldBuffer;
use fgf::FieldElem;
use fgf::binary::BinaryField;
use poly_ring::{NotLinearizedError, RootError, poly::Polynomial, roots::linearized_roots};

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

fn b(value: u8) -> Elem<Gf8B> {
    Elem::<Gf8B>::from_raw(value)
}

/// The zero linearized polynomial with a nonzero affine constant has no
/// roots (the inconsistent-system path returns empty without allocating
/// the root vector).
#[test]
fn zero_linearized_nonzero_affine_returns_empty() {
    assert!(
        linearized_roots(&Polynomial::<Gf8B>::zero(), b(3))
            .expect("empty")
            .is_empty()
    );
}

/// The zero linearized polynomial over GF(2^64) cannot enumerate the field:
/// its order `2^64` does not fit `usize`, so the solver reports the typed
/// geometry overflow.
#[test]
fn zero_linearized_over_gf64_reports_geometry_overflow() {
    panics_with("linearized roots of the zero polynomial", || {
        let _ = linearized_roots(&Polynomial::<Gf64>::zero(), Elem::<Gf64>::ZERO);
    });
}

/// The zero linearized polynomial with zero affine constant enumerates
/// every field element in canonical key order.
#[test]
fn zero_linearized_zero_affine_enumerates_full_field() {
    let all = linearized_roots(&Polynomial::<Gf8B>::zero(), b(0)).expect("all");
    assert_eq!(all.len(), Gf8B::ORDER as usize);
    let mut sorted = all.clone();
    sorted.sort_by_key(|root| root.to_index());
    sorted.dedup();
    assert_eq!(all, sorted);
    assert_eq!(
        poly_ring::roots::chien_roots(&Polynomial::<Gf8B>::zero()).expect("chien"),
        poly_ring::roots::BaseFieldRoots::All
    );
}

/// `X^2 + X`: kernel is the binary line; the solver returns the two
/// roots in canonical order and agrees with the Chien oracle.
#[test]
fn trace_kernel_roots_agree_and_verify() {
    let linearized = Polynomial::<Gf8B>::from_coefficients(&[b(0), b(1), b(1)]).expect("trace");
    let roots = linearized_roots(&linearized, b(0)).expect("roots");
    let scanned = poly_ring::roots::chien_roots(&linearized)
        .expect("chien")
        .into_finite()
        .expect("finite");
    assert_eq!(roots, scanned);
    assert_eq!(roots.len(), 2);
    for root in &roots {
        let mut val = b(0);
        val = val.add(root.mul(b(1)));
        val = val.add(root.square().mul(b(1)));
        assert!(val.is_zero());
    }
}

/// `X^4 + X^2 + X` has a non-trivial GF(2)-kernel over Gf8B; the
/// solver enumerates every coset root and agrees with the Chien scan
/// on the ordinary polynomial view.
#[test]
fn degree_4_linearized_verified_against_chien() {
    let mut coefficients = vec![b(0); 5];
    coefficients[1] = b(1);
    coefficients[2] = b(1);
    coefficients[4] = b(1);
    let linearized = Polynomial::<Gf8B>::from_coefficients(&coefficients).expect("L");
    for affine in [b(0), b(3), b(0x1f), b(0x7a)] {
        let roots = linearized_roots(&linearized, affine).expect("roots");
        let shifted = {
            let mut s = linearized.clone();
            s.set_coefficient(0, affine).expect("const");
            s
        };
        let chien = poly_ring::roots::chien_roots(&shifted)
            .expect("chien")
            .into_finite()
            .expect("finite");
        assert_eq!(roots.len(), chien.len());
        for root in &roots {
            assert!(chien.contains(root));
        }
    }
}

/// Over Gf16, `X^8 + X^4 + X^2 + X` is 2-linearized; its root set over
/// several affine cosets matches the Chien scan (`to_index` order).
#[test]
fn g16_varying_affine_constant_matches_chien() {
    let mut coefficients = vec![Elem::<Gf16>::from_raw(0); 9];
    coefficients[1] = Elem::<Gf16>::from_raw(1);
    coefficients[2] = Elem::<Gf16>::from_raw(1);
    coefficients[4] = Elem::<Gf16>::from_raw(1);
    coefficients[8] = Elem::<Gf16>::from_raw(1);
    let linearized = Polynomial::<Gf16>::from_coefficients(&coefficients).expect("L");
    for affine in [
        Elem::<Gf16>::from_raw(0),
        Elem::<Gf16>::from_raw(5),
        Elem::<Gf16>::from_raw(0x13),
        Elem::<Gf16>::from_raw(0x81),
    ] {
        let roots = linearized_roots(&linearized, affine).expect("roots");
        let shifted = {
            let mut s = linearized.clone();
            s.set_coefficient(0, affine).expect("const");
            s
        };
        let chien = poly_ring::roots::chien_roots(&shifted)
            .expect("chien")
            .into_finite()
            .expect("finite");
        assert_eq!(roots, chien);
    }
}

/// Every returned root from an inconsistent affine coset is empty (the
/// solver's eliminator detects the contradiction).
#[test]
fn inconsistent_affine_coset_returns_empty() {
    // L(X) = X^2 + X; the affine constant 0x20 is outside its image.
    let linearized = Polynomial::<Gf8B>::from_coefficients(&[b(0), b(1), b(1)]).expect("trace");
    let roots = linearized_roots(&linearized, b(0x20)).expect("empty");
    assert!(roots.is_empty());
    let shifted = {
        let mut s = linearized.clone();
        s.set_coefficient(0, b(0x20)).expect("const");
        s
    };
    assert_eq!(
        poly_ring::roots::chien_roots(&shifted)
            .expect("chien")
            .into_finite(),
        Some(Vec::new())
    );
}

/// A coefficient at a non-power-of-two degree is rejected with the
/// offending degree in the payload. Degree zero is also rejected.
#[test]
fn non_linearized_coefficient_names_the_offending_degree() {
    assert_eq!(
        linearized_roots(
            &Polynomial::<Gf8B>::from_coefficients(&[b(1)]).expect("const"),
            b(0)
        )
        .map(|_| ()),
        Err(RootError::NotLinearized(NotLinearizedError { degree: 0 }))
    );
    assert_eq!(
        linearized_roots(
            &Polynomial::<Gf8B>::from_coefficients(&[b(0), b(1), b(0), b(1)]).expect("cubic"),
            b(0)
        )
        .map(|_| ()),
        Err(RootError::NotLinearized(NotLinearizedError { degree: 3 }))
    );
}

/// Every root of `L(X) + affine`, by scanning the whole field.
fn brute_force<F: BinaryField + FieldBuffer>(
    linearized: &Polynomial<F>,
    affine: Elem<F>,
) -> Vec<Elem<F>> {
    (0..F::ORDER)
        .map(|index| Elem::<F>::from_index(index).expect("index below the field order"))
        .filter(|point| linearized.evaluate(*point).add(affine).is_zero())
        .collect()
}

/// `X^4 + X` has the GF(4) kernel (dimension two); its image covers a
/// quarter of the field, so inconsistent shifts exist.
fn check_brute_force<F: BinaryField + FieldBuffer>(affine_count: u128) {
    let mut coefficients = vec![Elem::<F>::ZERO; 5];
    coefficients[1] = Elem::<F>::ONE;
    coefficients[4] = Elem::<F>::ONE;
    let linearized = Polynomial::<F>::from_coefficients(&coefficients).expect("X^4 + X");

    let kernel = brute_force(&linearized, Elem::<F>::ZERO);
    assert_eq!(kernel.len(), 4, "X^4 + X has a GF(4) kernel");
    assert_eq!(
        linearized_roots(&linearized, Elem::<F>::ZERO).expect("roots"),
        kernel
    );

    let mut saw_inconsistent = false;
    for index in 0..affine_count {
        let affine = Elem::<F>::from_index(index).expect("affine index below the field order");
        let expected = brute_force(&linearized, affine);
        saw_inconsistent |= expected.is_empty();
        assert_eq!(
            linearized_roots(&linearized, affine).expect("roots"),
            expected,
            "affine index {index}"
        );
    }
    assert!(saw_inconsistent, "X^4 + X is not surjective");

    // Sample right-hand sides across the whole field: image values L(x) at
    // 64 evenly spaced elements, once unshifted and once in the one-shifted
    // coset.
    let stride = (F::ORDER / 64).max(1);
    let mut index = 0_u128;
    while index < F::ORDER {
        let point = Elem::<F>::from_index(index).expect("sample index below the field order");
        let image = linearized.evaluate(point);
        for (label, shift) in [("zero", Elem::<F>::ZERO), ("one", Elem::<F>::ONE)] {
            let affine = image.add(shift);
            let expected = brute_force(&linearized, affine);
            assert_eq!(
                linearized_roots(&linearized, affine).expect("roots"),
                expected,
                "right-hand side L({index}) + {label}"
            );
        }
        index += stride;
    }
}

/// The `gfm::bits`-backed solver agrees with a full-field scan on a
/// polynomial GF(2^8), the flat degree-12 field, and a normal-basis
/// GF(2^8), including inconsistent systems and a dimension-two kernel.
#[test]
fn roots_agree_with_brute_force_across_presentations() {
    check_brute_force::<Gf8B>(Gf8B::ORDER);
    check_brute_force::<Gf8Normal>(Gf8Normal::ORDER);
    check_brute_force::<Gf12>(32);
}
