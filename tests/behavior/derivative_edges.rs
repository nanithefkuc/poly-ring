// `as_chunks::<F::BYTES>()` needs a const generic depending on a
// type parameter, which Rust rejects in const argument position.
#![allow(clippy::chunks_exact_to_as_chunks)]

//! Prepared Hasse derivatives: characteristic-two rows, accessors, and the
//! documented capacity errors.
//!
//! The existing jet fixtures exercise the odd-characteristic scalar path;
//! the parity-mask path, the batched rows, and every capacity rejection
//! live here, each against hand-expanded binomial values.

use crate::fields::{Gf8B, Gf12, Mersenne31};
use fgf::{Elem, FieldBuffer};
use poly_ring::{DerivativePlan, HasseError};

fn m31(value: u32) -> Elem<Mersenne31> {
    Elem::<Mersenne31>::from_raw(value)
}

fn gf8b(value: u8) -> Elem<Gf8B> {
    Elem::<Gf8B>::from_raw(value)
}

/// `D^[1](1 + X + X² + X³) = [1, 0, 1]` over Gf8B: `C(1,1) = C(3,1) = 1`
/// while `C(2,1) = 0` — the parity mask, not the integer binomial.
#[test]
fn binary_scalar_derivative_applies_the_parity_mask() {
    let plan = DerivativePlan::<Gf8B>::new(1, 8).expect("plan");
    assert_eq!(plan.order(), 1);
    assert_eq!(plan.max_coefficients(), 8);
    assert_eq!(plan.output_coefficients(4).expect("output"), 3);
    let input = [gf8b(1), gf8b(1), gf8b(1), gf8b(1)];
    let mut output = [gf8b(0); 3];
    plan.apply_into(&input, &mut output).expect("apply");
    assert_eq!(output, [gf8b(1), gf8b(0), gf8b(1)]);
}

/// An order at the capacity is legal and yields empty outputs, while an
/// input beyond the capacity names the bound and the actual count.
#[test]
fn capacity_contracts_hold() {
    let plan = DerivativePlan::<Mersenne31>::new(8, 8).expect("plan");
    assert_eq!(plan.output_coefficients(8).expect("output"), 0);
    assert_eq!(plan.output_coefficients(3).expect("output"), 0);
    assert_eq!(
        plan.output_coefficients(9).map(|_| ()),
        Err(HasseError::CoefficientCapacityExceeded {
            maximum: 8,
            actual: 9
        })
    );

    let input = [m31(1); 9];
    let mut output = [m31(0); 1];
    assert_eq!(
        plan.apply_into(&input, &mut output).map(|_| ()),
        Err(HasseError::CoefficientCapacityExceeded {
            maximum: 8,
            actual: 9
        })
    );

    // A short output is rejected before any write happens.
    let plan = DerivativePlan::<Mersenne31>::new(2, 8).expect("plan");
    let input = [m31(1), m31(2), m31(3), m31(4)];
    let mut output = [m31(0); 1];
    assert_eq!(
        plan.apply_into(&input, &mut output).map(|_| ()),
        Err(HasseError::LengthMismatch {
            argument: "derivative output",
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(output, [m31(0)]);
}

/// Batched rows over Gf8B: lane 0 holds `[1,1,1,1]`, lane 1 holds
/// `[1,0,1,0]`; the order-1 outputs are `[1,0,1]` and `[0,0,0]`.
#[test]
fn binary_batch_rows_match_the_scalar_parity_rule() {
    let plan = DerivativePlan::<Gf8B>::new(1, 4).expect("plan");
    let lanes: [[u8; 4]; 2] = [[1, 1, 1, 1], [1, 0, 1, 0]];
    let mut packed = [0_u8; 8];
    for (degree, slot) in packed.chunks_exact_mut(2).enumerate() {
        for (lane, row) in lanes.iter().enumerate() {
            <Gf8B as fgf::FieldBuffer>::encode(&mut slot[lane..lane + 1], gf8b(row[degree]));
        }
    }
    let mut output = [0_u8; 6];
    plan.apply_batch_into(&packed, 4, 2, &mut output)
        .expect("batch");
    let expected: [[u8; 3]; 2] = [[1, 0, 1], [0, 0, 0]];
    for (degree, slot) in output.as_chunks::<2>().0.iter().enumerate() {
        for (lane, row) in expected.iter().enumerate() {
            assert_eq!(
                <Gf8B as fgf::FieldBuffer>::decode(&slot[lane..lane + 1]),
                gf8b(row[degree])
            );
        }
    }
}

/// A flat degree-12 row carries padding bits in its top lane. The binary
/// parity branch copies rows straight to the output, so the copy is
/// canonicalized: dirty input and clean input produce identical bytes.
#[test]
fn binary_batch_derivative_masks_dirty_padding_bits() {
    let plan = DerivativePlan::<Gf12>::new(1, 6).expect("plan");
    let count = 6;
    let batch = 2;
    let mut clean = vec![0_u8; count * batch * Gf12::BYTES];
    for degree in 0..count {
        for lane in 0..batch {
            let offset = (degree * batch + lane) * Gf12::BYTES;
            let value = Elem::<Gf12>::from_raw(((0x101 * degree + 0x37 * lane) & 0x0FFF) as u16);
            Gf12::encode(&mut clean[offset..offset + Gf12::BYTES], value);
        }
    }
    let mut dirty = clean.clone();
    for lane in dirty.as_chunks_mut::<{ Gf12::BYTES }>().0 {
        lane[1] |= 0xF0;
    }

    let output_count = plan.output_coefficients(count).expect("output");
    let mut clean_output = vec![0_u8; output_count * batch * Gf12::BYTES];
    let mut dirty_output = clean_output.clone();
    plan.apply_batch_into(&clean, count, batch, &mut clean_output)
        .expect("clean");
    plan.apply_batch_into(&dirty, count, batch, &mut dirty_output)
        .expect("dirty");
    assert_eq!(dirty_output, clean_output);
}

/// Batched length and capacity rejections name the offending buffer.
#[test]
fn batch_geometry_errors_name_the_buffer() {
    let plan = DerivativePlan::<Gf8B>::new(1, 4).expect("plan");
    let mut output = [0_u8; 6];

    // Three bytes cannot hold four one-lane rows.
    assert_eq!(
        plan.apply_batch_into(&[0_u8; 3], 4, 1, &mut output)
            .map(|_| ()),
        Err(HasseError::LengthMismatch {
            argument: "derivative coefficients",
            expected: 4,
            actual: 3
        })
    );
    // Five rows exceed the prepared capacity of four.
    assert_eq!(
        plan.apply_batch_into(&[0_u8; 5], 5, 1, &mut output)
            .map(|_| ()),
        Err(HasseError::CoefficientCapacityExceeded {
            maximum: 4,
            actual: 5
        })
    );
    // Two output bytes cannot hold three one-lane rows.
    assert_eq!(
        plan.apply_batch_into(&[0_u8; 4], 4, 1, &mut output[..2])
            .map(|_| ()),
        Err(HasseError::LengthMismatch {
            argument: "derivative output",
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(output, [0_u8; 6]);
}
