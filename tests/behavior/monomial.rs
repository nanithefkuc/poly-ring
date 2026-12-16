//! Direct behavior of `MultiIndex::checked_sub` and `MonomialOrder::compare`.

use core::cmp::Ordering;

use crate::fields::Mersenne31;
use fgf::Elem;
use poly_ring::poly::{BivariatePolynomial, MonomialOrder, MultiIndex, Polynomial};

fn assert_antisymmetric<const N: usize>(
    order: &MonomialOrder<N>,
    a: &MultiIndex<N>,
    b: &MultiIndex<N>,
    expected: Ordering,
) {
    assert_eq!(order.compare(a, b), expected);
    assert_eq!(order.compare(b, a), expected.reverse());
    assert_eq!(order.compare(a, a), Ordering::Equal);
    assert_eq!(order.compare(b, b), Ordering::Equal);
}

/// `MultiIndex::checked_sub` handles `N = 0`, exact self-subtraction to zeros,
/// partial differences, underflow in any coordinate, and `checked_add` round-trips.
#[test]
fn checked_sub_contracts_and_boundaries() {
    let zero_arity = MultiIndex::<0>::new([]);
    assert_eq!(zero_arity.checked_sub(&zero_arity), Some(zero_arity));

    let a = MultiIndex::new([5, 4, 9]);
    let b = MultiIndex::new([2, 4, 1]);
    let diff = a.checked_sub(&b).expect("componentwise >= holds");
    assert_eq!(diff, MultiIndex::new([3, 0, 8]));
    assert_eq!(diff.checked_add(&b), Some(a));

    assert_eq!(a.checked_sub(&a), Some(MultiIndex::new([0, 0, 0])));
    assert_eq!(a.checked_sub(&MultiIndex::new([0, 0, 0])), Some(a));

    // Underflow in the first, middle, or last coordinate returns None.
    assert_eq!(
        MultiIndex::new([0, 5, 5]).checked_sub(&MultiIndex::new([1, 0, 0])),
        None
    );
    assert_eq!(
        MultiIndex::new([5, 2, 5]).checked_sub(&MultiIndex::new([0, 3, 0])),
        None
    );
    assert_eq!(
        MultiIndex::new([5, 5, 0]).checked_sub(&MultiIndex::new([0, 0, 1])),
        None
    );

    // Address-space boundary exponents subtract cleanly when >= and fail when <.
    let edge = MultiIndex::new([usize::MAX, 10]);
    assert_eq!(
        edge.checked_sub(&MultiIndex::new([usize::MAX, 0])),
        Some(MultiIndex::new([0, 10]))
    );
    assert_eq!(
        MultiIndex::new([usize::MAX - 1, 10]).checked_sub(&MultiIndex::new([usize::MAX, 10])),
        None
    );
}

/// `MonomialOrder::compare` agrees across `Lex`, `GradedLex`, and `N = 0`,
/// including `u128` total-degree boundaries beyond `usize::MAX`.
#[test]
fn monomial_order_compare_lex_and_graded_lex() {
    let empty = MultiIndex::<0>::new([]);
    assert_eq!(
        MonomialOrder::<0>::Lex.compare(&empty, &empty),
        Ordering::Equal
    );
    assert_eq!(
        MonomialOrder::<0>::GradedLex.compare(&empty, &empty),
        Ordering::Equal
    );
    assert_eq!(
        MonomialOrder::<0>::Weighted([]).compare(&empty, &empty),
        Ordering::Equal
    );

    // Lex: variable 0 dominates regardless of remaining coordinates.
    let lex = MonomialOrder::<3>::Lex;
    assert_antisymmetric(
        &lex,
        &MultiIndex::new([2, 0, 0]),
        &MultiIndex::new([1, 99, 99]),
        Ordering::Greater,
    );
    assert_antisymmetric(
        &lex,
        &MultiIndex::new([2, 3, 0]),
        &MultiIndex::new([2, 2, 99]),
        Ordering::Greater,
    );
    assert_antisymmetric(
        &lex,
        &MultiIndex::new([2, 3, 4]),
        &MultiIndex::new([2, 3, 1]),
        Ordering::Greater,
    );

    // GradedLex: total degree dominates, then lex from variable 0.
    let glex = MonomialOrder::<3>::GradedLex;
    assert_antisymmetric(
        &glex,
        &MultiIndex::new([0, 0, 4]),
        &MultiIndex::new([3, 0, 0]),
        Ordering::Greater,
    );
    assert_antisymmetric(
        &glex,
        &MultiIndex::new([2, 1, 0]),
        &MultiIndex::new([1, 2, 0]),
        Ordering::Greater,
    );
    assert_antisymmetric(
        &glex,
        &MultiIndex::new([2, 0, 1]),
        &MultiIndex::new([0, 3, 0]),
        Ordering::Greater,
    );

    // Total degrees above usize::MAX are compared exactly in u128.
    let glex2 = MonomialOrder::<2>::GradedLex;
    assert_antisymmetric(
        &glex2,
        &MultiIndex::new([usize::MAX, 1]),
        &MultiIndex::new([usize::MAX, 0]),
        Ordering::Greater,
    );
    assert_antisymmetric(
        &glex2,
        &MultiIndex::new([usize::MAX, 1]),
        &MultiIndex::new([1, usize::MAX]),
        Ordering::Greater,
    );
}

/// `MonomialOrder::Weighted` handles zero weights, reverse tie-breaking matching
/// `WeightedTerm`, and `u128`-overflowing dot products via exact `(carries, low)`.
#[test]
fn monomial_order_compare_weighted_ties_zero_weights_and_overflow() {
    // Distinct weighted totals.
    let weighted = MonomialOrder::Weighted([2, 3, 5]);
    assert_antisymmetric(
        &weighted,
        &MultiIndex::new([0, 0, 2]), // 10
        &MultiIndex::new([3, 1, 0]), // 9
        Ordering::Greater,
    );

    // Equal weighted totals (dot product 6) break ties from variable N - 1 down to 0.
    let chain = [
        MultiIndex::new([6, 0, 0]), // var2=0, var1=0
        MultiIndex::new([0, 3, 0]), // var2=0, var1=3
        MultiIndex::new([3, 0, 1]), // var2=1, var1=0
        MultiIndex::new([1, 1, 1]), // var2=1, var1=1
    ];
    let tie_order = MonomialOrder::Weighted([1, 2, 3]);
    for (i, low) in chain.iter().enumerate() {
        for (j, high) in chain.iter().enumerate() {
            assert_eq!(tie_order.compare(low, high), i.cmp(&j));
        }
    }

    // Zero weights: all-zero weights rank purely by reverse lexicographic tie-break.
    let all_zero = MonomialOrder::Weighted([0, 0]);
    assert_antisymmetric(
        &all_zero,
        &MultiIndex::new([0, 1]),
        &MultiIndex::new([99, 0]),
        Ordering::Greater,
    );
    assert_antisymmetric(
        &all_zero,
        &MultiIndex::new([5, 2]),
        &MultiIndex::new([3, 2]),
        Ordering::Greater,
    );

    // Partial zero weights ignore zero-weighted coordinates in the dot product
    // while still consulting them in the reverse tie-break.
    let partial_zero = MonomialOrder::Weighted([1, 0]);
    assert_antisymmetric(
        &partial_zero,
        &MultiIndex::new([2, 0]),
        &MultiIndex::new([1, 100]),
        Ordering::Greater,
    );
    assert_antisymmetric(
        &partial_zero,
        &MultiIndex::new([2, 5]),
        &MultiIndex::new([2, 1]),
        Ordering::Greater,
    );

    let mid_weight = MonomialOrder::Weighted([0, 2, 0]);
    assert_antisymmetric(
        &mid_weight,
        &MultiIndex::new([0, 1, 1]),
        &MultiIndex::new([5, 1, 0]),
        Ordering::Greater,
    );

    // Exact match with WeightedTerm / BivariatePolynomial::weighted_leading_term
    // across a grid for [1, y_weight].
    for y_weight in [0_usize, 1, 2, 5] {
        let order = MonomialOrder::Weighted([1, y_weight]);
        for x1 in 0..=4_usize {
            for y1 in 0..=4_usize {
                for x2 in 0..=4_usize {
                    for y2 in 0..=4_usize {
                        let a = MultiIndex::new([x1, y1]);
                        let b = MultiIndex::new([x2, y2]);
                        let wd1 = (x1 as u128) + (y1 as u128) * (y_weight as u128);
                        let wd2 = (x2 as u128) + (y2 as u128) * (y_weight as u128);
                        let expected = (wd1, y1, x1).cmp(&(wd2, y2, x2));
                        assert_eq!(order.compare(&a, &b), expected);
                    }
                }
            }
        }
        let bivar = BivariatePolynomial::<Mersenne31>::from_y_coefficients(vec![
            Polynomial::from_coefficients(&[
                Elem::<Mersenne31>::from_raw(0),
                Elem::<Mersenne31>::from_raw(0),
                Elem::<Mersenne31>::from_raw(1),
            ])
            .expect("row0"),
            Polynomial::from_coefficients(&[Elem::<Mersenne31>::from_raw(1)]).expect("row1"),
        ]);
        let wt = bivar.weighted_leading_term(y_weight).expect("nonzero");
        let lt_idx = MultiIndex::new([wt.x_degree, wt.y_degree]);
        let other_idx = MultiIndex::new([2, 0]);
        assert!(!order.compare(&lt_idx, &other_idx).is_lt());
    }

    // Overflowing dot products beyond u128 compare exact (carries, low) pairs
    // without saturating and still break ties on equal overflowing totals.
    let max = usize::MAX;
    let w2 = MonomialOrder::Weighted([max, max]);
    assert_antisymmetric(
        &w2,
        &MultiIndex::new([max, 5]),
        &MultiIndex::new([max - 2, 6]),
        Ordering::Greater,
    );

    let w3 = MonomialOrder::Weighted([max, max, max]);
    assert_antisymmetric(
        &w3,
        &MultiIndex::new([max, max, 0]),
        &MultiIndex::new([max, max - 2, 1]),
        Ordering::Greater,
    );
    // Crossing a second carry boundary (carries = 2, small low vs carries = 1, huge low).
    assert_antisymmetric(
        &w3,
        &MultiIndex::new([max, max, 2]),
        &MultiIndex::new([max, max, 0]),
        Ordering::Greater,
    );
    // Identical overflowing dot products tie in (carries, low) and break by var N - 1.
    assert_antisymmetric(
        &w3,
        &MultiIndex::new([max, 2, max]),
        &MultiIndex::new([max, max, 2]),
        Ordering::Greater,
    );

    let w4 = MonomialOrder::Weighted([max, max, max, max]);
    assert_antisymmetric(
        &w4,
        &MultiIndex::new([max, max, max, max]),
        &MultiIndex::new([max, max, max, max - 1]),
        Ordering::Greater,
    );
}

/// Every order induces a strict total order on a mixed sample of 3-variable monomials.
#[test]
fn monomial_order_compare_is_transitive() {
    let samples = [
        MultiIndex::new([0, 0, 0]),
        MultiIndex::new([3, 0, 0]),
        MultiIndex::new([0, 3, 0]),
        MultiIndex::new([0, 0, 3]),
        MultiIndex::new([1, 1, 1]),
        MultiIndex::new([2, 1, 0]),
        MultiIndex::new([1, 0, 2]),
        MultiIndex::new([0, 2, 1]),
    ];
    let orders = [
        MonomialOrder::Lex,
        MonomialOrder::GradedLex,
        MonomialOrder::Weighted([1, 2, 3]),
        MonomialOrder::Weighted([0, 3, 1]),
    ];
    for order in orders {
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| order.compare(a, b));
        for (i, a) in sorted.iter().enumerate() {
            for (j, b) in sorted.iter().enumerate() {
                assert_eq!(order.compare(a, b), i.cmp(&j));
            }
        }
    }
}
