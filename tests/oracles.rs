//! Naive reference implementations, written once and never optimized.
//!
//! These are the oracles the suite leans on: structurally unrelated to every
//! dispatched path in the crate (scalar element loops over `fgf::FieldElem`
//! only), deliberately slow, and shared by the per-surface test files.

#![allow(dead_code)]

use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};
use poly_ring::poly::Polynomial;

/// Fixed-seed LCG coefficients in `fgf`'s `noise` shape.
///
/// The 64-bit LCG constants drive a 128-bit state and every element is
/// drawn as `from_index(state % F::ORDER)`, so each coordinate lane
/// participates: copying 8 LCG bytes into wider lanes left the upper
/// coordinates of extension elements permanently zero.
pub fn noise<F: FieldBuffer>(len: usize, seed: u64) -> Vec<Elem<F>> {
    let mut state = u128::from(seed);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            Elem::<F>::from_index(state % F::ORDER).expect("a residue below the field order")
        })
        .collect()
}

/// A noise polynomial with a nonzero constant coefficient (a unit).
pub fn noise_unit<F: FieldBuffer>(len: usize, seed: u64) -> Polynomial<F> {
    let mut coefficients = noise::<F>(len, seed);
    if coefficients.is_empty() || coefficients[0].is_zero() {
        coefficients[0] = Elem::<F>::ONE;
    }
    Polynomial::from_coefficients(&coefficients).expect("noise polynomial")
}

/// A plain noise polynomial (possibly zero constant).
pub fn noise_poly<F: FieldBuffer>(len: usize, seed: u64) -> Polynomial<F> {
    Polynomial::from_coefficients(&noise::<F>(len, seed)).expect("noise polynomial")
}

/// Naive per-coefficient convolution over scalar elements.
pub fn naive_multiply<F: FieldBuffer>(
    left: &Polynomial<F>,
    right: &Polynomial<F>,
) -> Polynomial<F> {
    let mut product = vec![Elem::<F>::ZERO; left.coefficient_count() + right.coefficient_count()];
    for (i, a) in left.coefficients().enumerate() {
        for (j, b) in right.coefficients().enumerate() {
            product[i + j] = product[i + j].add(a.mul(b));
        }
    }
    Polynomial::from_coefficients(&product).expect("naive product")
}

/// Naive Horner evaluation.
pub fn naive_evaluate<F: FieldBuffer>(polynomial: &Polynomial<F>, point: Elem<F>) -> Elem<F> {
    let mut value = Elem::<F>::ZERO;
    for coefficient in polynomial.coefficients().rev() {
        value = value.mul(point).add(coefficient);
    }
    value
}

/// Long division by hand over scalar coefficients: repeatedly cancel the
/// leading term.
pub fn naive_div_rem<F: FieldBuffer>(
    dividend: &Polynomial<F>,
    divisor: &Polynomial<F>,
) -> (Polynomial<F>, Polynomial<F>) {
    let mut quotient = vec![Elem::<F>::ZERO; dividend.coefficient_count()];
    let mut remainder: Vec<Elem<F>> = dividend.coefficients().collect();
    let divisor_degree = divisor.degree().expect("nonzero divisor");
    let divisor_leading = divisor.coefficient(divisor_degree);
    while remainder.len() > divisor_degree && remainder.iter().any(|c| !c.is_zero()) {
        let degree = remainder.len() - 1;
        let factor = remainder[degree].mul(divisor_leading.inv());
        quotient[degree - divisor_degree] = factor;
        for (offset, coefficient) in divisor.coefficients().enumerate() {
            if !coefficient.is_zero() {
                let index = degree - divisor_degree + offset;
                remainder[index] = remainder[index].sub(factor.mul(coefficient));
            }
        }
        while remainder
            .last()
            .is_some_and(|coefficient| coefficient.is_zero())
        {
            remainder.pop();
        }
    }
    (
        Polynomial::from_coefficients(&quotient).expect("naive quotient"),
        Polynomial::from_coefficients(&remainder).expect("naive remainder"),
    )
}

/// Plain textbook extended Euclid over scalar coefficient vectors.
pub fn naive_gcd_ext<F: FieldBuffer>(
    a: &Polynomial<F>,
    b: &Polynomial<F>,
) -> (Polynomial<F>, Polynomial<F>, Polynomial<F>) {
    let to_vec = |p: &Polynomial<F>| -> Vec<Elem<F>> { p.coefficients().collect() };
    let from_vec = |v: &[Elem<F>]| -> Polynomial<F> {
        Polynomial::from_coefficients(v).expect("naive cofactor")
    };
    let mut r_old = to_vec(a);
    let mut r = to_vec(b);
    let mut s_old = vec![Elem::<F>::ONE];
    let mut s = vec![];
    let mut t_old = vec![];
    let mut t = vec![Elem::<F>::ONE];

    let trim = |v: &mut Vec<Elem<F>>| {
        while v.last().is_some_and(|coefficient| coefficient.is_zero()) {
            v.pop();
        }
    };
    while !r.is_empty() {
        // r_old = q * r + rem, computed by hand.
        let mut rem = r_old.clone();
        let mut q = vec![Elem::<F>::ZERO; r_old.len().max(1)];
        let r_degree = r.len() - 1;
        let r_leading = r[r_degree];
        while rem.len() > r_degree {
            let degree = rem.len() - 1;
            let factor = rem[degree].mul(r_leading.inv());
            q[degree - r_degree] = factor;
            for (offset, coefficient) in r.iter().enumerate() {
                rem[degree - r_degree + offset] =
                    rem[degree - r_degree + offset].sub(factor.mul(*coefficient));
            }
            trim(&mut rem);
            if rem.len() <= r_degree {
                break;
            }
        }
        trim(&mut q);
        r_old = r;
        r = rem;
        // s_next = s_old − q * s and t_next = t_old − q * t, all by hand.
        // The signs are explicit so the oracle is exact in every
        // characteristic; in characteristic two they collapse to XOR.
        let mut qs = vec![Elem::<F>::ZERO; q.len() + s.len()];
        for (i, q_coefficient) in q.iter().enumerate() {
            for (j, s_coefficient) in s.iter().enumerate() {
                qs[i + j] = qs[i + j].add(q_coefficient.mul(*s_coefficient));
            }
        }
        trim(&mut qs);
        let mut s_next = s_old.clone();
        for (index, coefficient) in qs.iter().enumerate() {
            while s_next.len() <= index {
                s_next.push(Elem::<F>::ZERO);
            }
            s_next[index] = s_next[index].sub(*coefficient);
        }
        trim(&mut s_next);
        let mut qt = vec![Elem::<F>::ZERO; q.len() + t.len()];
        for (i, q_coefficient) in q.iter().enumerate() {
            for (j, t_coefficient) in t.iter().enumerate() {
                qt[i + j] = qt[i + j].add(q_coefficient.mul(*t_coefficient));
            }
        }
        trim(&mut qt);
        let mut t_next = t_old.clone();
        for (index, coefficient) in qt.iter().enumerate() {
            while t_next.len() <= index {
                t_next.push(Elem::<F>::ZERO);
            }
            t_next[index] = t_next[index].sub(*coefficient);
        }
        trim(&mut t_next);
        s_old = s;
        s = s_next;
        t_old = t;
        t = t_next;
    }
    let leading = r_old.last().copied();
    let scale = match leading {
        Some(value) if !value.is_zero() => value.inv(),
        _ => Elem::<F>::ONE,
    };
    let scale_vec = |v: &mut Vec<Elem<F>>| {
        for coefficient in v.iter_mut() {
            *coefficient = coefficient.mul(scale);
        }
        trim(v);
    };
    scale_vec(&mut r_old);
    scale_vec(&mut s_old);
    scale_vec(&mut t_old);
    (from_vec(&r_old), from_vec(&s_old), from_vec(&t_old))
}

/// Full-domain Chien-style scan by plain Horner: every field element of a
/// GF(2^8) field.
pub fn naive_roots_small_field<F: FieldBuffer>(polynomial: &Polynomial<F>) -> Vec<Elem<F>> {
    let mut roots = Vec::new();
    for key in 0..F::ORDER {
        let bytes = key.to_le_bytes();
        let element = F::decode(&bytes[..F::BYTES]);
        if naive_evaluate(polynomial, element).is_zero() {
            roots.push(element);
        }
    }
    roots
}

/// Reference Berlekamp–Massey over a scalar sequence, never optimized.
///
/// Returns the minimal connection polynomial `C(x) = 1 + c_1 x + … + c_L x^L`
/// (constant term one) and its degree `L`.
pub fn reference_berlekamp_massey<F: FieldBuffer>(sequence: &[Elem<F>]) -> (Vec<Elem<F>>, usize) {
    let mut c = vec![Elem::<F>::ONE];
    let mut b = vec![Elem::<F>::ONE];
    let mut l = 0_usize;
    let mut m = 1_usize;
    let mut bb = Elem::<F>::ONE;
    for n in 0..sequence.len() {
        let mut discrepancy = sequence[n];
        for i in 1..=l {
            discrepancy = discrepancy.add(c[i].mul(sequence[n - i]));
        }
        if discrepancy.is_zero() {
            m += 1;
        } else if 2 * l <= n {
            let t = c.clone();
            while c.len() < b.len() + m {
                c.push(Elem::<F>::ZERO);
            }
            for (index, coefficient) in b.iter().enumerate() {
                c[index + m] = c[index + m].sub(discrepancy.mul(bb.inv()).mul(*coefficient));
            }
            l = n + 1 - l;
            b = t;
            bb = discrepancy;
            m = 1;
        } else {
            while c.len() < b.len() + m {
                c.push(Elem::<F>::ZERO);
            }
            for (index, coefficient) in b.iter().enumerate() {
                c[index + m] = c[index + m].sub(discrepancy.mul(bb.inv()).mul(*coefficient));
            }
            m += 1;
        }
    }
    c.truncate(l + 1);
    (c, l)
}

/// Linear schoolbook series inverse: solve one coefficient at a time.
pub fn naive_series_inverse<F: FieldBuffer>(polynomial: &Polynomial<F>, t: usize) -> Polynomial<F> {
    if t == 0 {
        return Polynomial::zero();
    }
    let mut coefficients = vec![Elem::<F>::ZERO; t];
    coefficients[0] = polynomial.coefficient(0).inv();
    for degree in 1..t {
        let mut discrepancy = Elem::<F>::ZERO;
        for j in 1..=degree {
            discrepancy = discrepancy.add(polynomial.coefficient(j).mul(coefficients[degree - j]));
        }
        coefficients[degree] = discrepancy.neg().mul(coefficients[0]);
    }
    Polynomial::from_coefficients(&coefficients).expect("naive series inverse")
}

/// Naive Hasse jets by the Horner recurrence on a shifted basis.
///
/// Writes `D^[j] f(point)` for `j < multiplicity` with one scalar
/// multiply-add per slot and no binomial table, so it is structurally
/// unrelated to the prepared translation.
pub fn naive_hasse_jet<F: FieldBuffer>(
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

/// Naive order-`order` Hasse derivative by an integer Pascal triangle.
///
/// Builds `C(n, order)` row by row over the field before multiplying the
/// coefficients, so Lucas' theorem and the production binomial path are not
/// consulted.
pub fn naive_hasse_derivative<F: FieldBuffer>(
    coefficients: &[Elem<F>],
    order: usize,
) -> Vec<Elem<F>> {
    if coefficients.len() <= order {
        return Vec::new();
    }
    let max = coefficients.len() - 1;
    let mut pascal = vec![vec![Elem::<F>::ZERO; max + 1]; max + 1];
    pascal[0][0] = Elem::<F>::ONE;
    for n in 1..=max {
        pascal[n][0] = Elem::<F>::ONE;
        for k in 1..=n {
            pascal[n][k] = pascal[n - 1][k - 1].add(pascal[n - 1][k]);
        }
    }
    (order..=max)
        .map(|n| coefficients[n].mul(pascal[n][order]))
        .collect()
}

/// Run `operation`, require it to panic, and require the panic message to
/// contain the operation-specific `fragment`.
pub fn panics_with(fragment: &str, operation: impl FnOnce()) {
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
