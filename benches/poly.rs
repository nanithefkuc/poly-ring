//! Product, division, gcd/EEA, series, root, and evaluation benchmarks.

#[path = "../tests/fields/mod.rs"]
mod fields;

use core::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::Elem;
use fields::{Gf8B, Gf16};
use poly_ring::poly::Polynomial;

fn noise_poly<F: fgf::FieldBuffer + fgf::HasGenerator>(len: usize, seed: u64) -> Polynomial<F> {
    // Fixed-seed LCG in fgf's noise shape: deterministic coefficients.
    let mut state = seed;
    let coefficients: Vec<Elem<F>> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bytes = state.to_le_bytes();
            F::decode(&bytes[..F::BYTES])
        })
        .collect();
    Polynomial::from_coefficients(&coefficients).expect("bench polynomial")
}

fn multiply(c: &mut Criterion) {
    let mut group = c.benchmark_group("multiply");
    for len in [16_usize, 64, 256, 1024, 2048] {
        let left: Polynomial<Gf8B> = noise_poly(len, 0x5EED_0001);
        let right: Polynomial<Gf8B> = noise_poly(len, 0x5EED_0002);
        group.bench_function(format!("schoolbook/{len}"), |b| {
            b.iter(|| {
                left.multiply_truncated(&right, 2 * len - 1)
                    .expect("product")
            })
        });
        group.bench_function(format!("karatsuba/{len}"), |b| {
            b.iter(|| poly_ring::internals::karatsuba_multiply(&left, &right).expect("product"))
        });
    }
    group.finish();
}

fn product_coefficient(c: &mut Criterion) {
    let left = noise_poly::<Gf16>(16, 0x5EED_0001);
    let right = noise_poly::<Gf16>(8, 0x5EED_0002);
    let degree = 12;
    let mut prefix = Polynomial::zero();
    left.multiply_truncated_into(&right, degree + 1, &mut prefix)
        .expect("prefix product");
    let expected = left.multiply(&right).expect("product").coefficient(degree);
    assert_eq!(left.product_coefficient(&right, degree), expected);
    assert_eq!(prefix.coefficient(degree), expected);
    eprintln!(
        "product coefficient: Gf16 backend {:?}",
        fgf::backend_for::<Gf16>()
    );

    let mut group = c.benchmark_group("product_coefficient/16x8/degree12");
    group.bench_function("diagonal", |b| {
        b.iter(|| black_box(&left).product_coefficient(black_box(&right), black_box(degree)))
    });
    group.bench_function("full", |b| {
        b.iter(|| {
            black_box(&left)
                .multiply(black_box(&right))
                .expect("product")
                .coefficient(black_box(degree))
        })
    });
    group.bench_function("reusable_prefix", |b| {
        b.iter(|| {
            black_box(&left)
                .multiply_truncated_into(black_box(&right), black_box(degree) + 1, &mut prefix)
                .expect("prefix product");
            prefix.coefficient(black_box(degree))
        })
    });
    group.finish();
}

fn divide_and_gcd(c: &mut Criterion) {
    let mut group = c.benchmark_group("divide");
    let dividend: Polynomial<Gf16> = noise_poly(256, 0x5EED_0003);
    let divisor: Polynomial<Gf16> = noise_poly(64, 0x5EED_0004);
    group.bench_function("div_rem/256x64", |b| {
        b.iter(|| dividend.div_rem(&divisor).expect("division"))
    });
    group.finish();

    let mut group = c.benchmark_group("gcd");
    let left: Polynomial<Gf16> = noise_poly(200, 0x5EED_0005);
    let right: Polynomial<Gf16> = noise_poly(150, 0x5EED_0006);
    group.bench_function("plain/200x150", |bencher| {
        bencher.iter(|| left.gcd(&right).expect("gcd"))
    });
    group.bench_function("ext/200x150", |bencher| {
        bencher.iter(|| left.extended_gcd(&right).expect("extended gcd"))
    });
    group.finish();
}

fn series(c: &mut Criterion) {
    let mut group = c.benchmark_group("series");
    let mut unit = noise_poly::<Gf16>(512, 0x5EED_0007);
    unit.set_coefficient(0, Elem::<Gf16>::ONE)
        .expect("unit constant");
    group.bench_function("inverse_mod_x/512", |b| {
        b.iter(|| unit.inverse_mod_x_power(512).expect("inverse"))
    });
    group.finish();
}

criterion_group!(
    benches,
    multiply,
    product_coefficient,
    divide_and_gcd,
    series
);
criterion_main!(benches);
