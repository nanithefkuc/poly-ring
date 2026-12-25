//! Product, division, gcd/EEA, series, root, and evaluation benchmarks.

#[path = "../tests/fields/mod.rs"]
mod fields;

use core::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::Elem;
use fields::{Gf8B, Gf16, Goldilocks, Mersenne31};
use poly_ring::poly::{ModulusPlan, ModulusScratch, Polynomial};

const MUL_LEFT_DOMAIN: u64 = 0x243F_6A88_85A3_08D3;
const MUL_RIGHT_DOMAIN: u64 = 0x1319_8A2E_0370_7344;
const PC_LEFT_DOMAIN: u64 = 0xA409_3822_299F_31D0;
const PC_RIGHT_DOMAIN: u64 = 0x082E_FA98_EC4E_6C89;
const DIV_NUM_DOMAIN: u64 = 0x4528_21E6_38D0_1377;
const DIV_DEN_DOMAIN: u64 = 0xBE54_66CF_34E9_0C6C;
const GCD_LEFT_DOMAIN: u64 = 0xC0AC_29B7_C97C_50DD;
const GCD_RIGHT_DOMAIN: u64 = 0x3F84_D5B5_B547_0917;
const SERIES_UNIT_DOMAIN: u64 = 0x9216_D5D9_8979_FB1B;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn mix_seed(mut domain: u64, salt: u64) -> u64 {
    let mut s = salt;
    domain ^= splitmix64(&mut s);
    splitmix64(&mut domain)
}

fn fill_bytes(state: &mut u64, dst: &mut [u8]) {
    for chunk in dst.chunks_mut(8) {
        let word = splitmix64(state).to_le_bytes();
        chunk.copy_from_slice(&word[..chunk.len()]);
    }
}

fn noise_poly<F: fgf::FieldBuffer + fgf::HasGenerator>(len: usize, seed: u64) -> Polynomial<F> {
    let mut state = mix_seed(seed, len as u64);
    let mut raw = vec![0_u8; F::BYTES];
    let coefficients: Vec<Elem<F>> = (0..len)
        .map(|_| {
            fill_bytes(&mut state, &mut raw);
            F::decode(&raw)
        })
        .collect();
    Polynomial::from_coefficients(&coefficients).expect("bench polynomial")
}

fn multiply(c: &mut Criterion) {
    let mut group = c.benchmark_group("multiply");
    for len in [16_usize, 64, 256, 1024, 2048] {
        let left: Polynomial<Gf8B> = noise_poly(len, mix_seed(MUL_LEFT_DOMAIN, len as u64));
        let right: Polynomial<Gf8B> = noise_poly(len, mix_seed(MUL_RIGHT_DOMAIN, len as u64));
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
    let left = noise_poly::<Gf16>(16, PC_LEFT_DOMAIN);
    let right = noise_poly::<Gf16>(8, PC_RIGHT_DOMAIN);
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
    let dividend: Polynomial<Gf16> = noise_poly(256, DIV_NUM_DOMAIN);
    let divisor: Polynomial<Gf16> = noise_poly(64, DIV_DEN_DOMAIN);
    group.bench_function("div_rem/256x64", |b| {
        b.iter(|| dividend.div_rem(&divisor).expect("division"))
    });
    group.finish();

    let mut group = c.benchmark_group("gcd");
    let left: Polynomial<Gf16> = noise_poly(200, GCD_LEFT_DOMAIN);
    let right: Polynomial<Gf16> = noise_poly(150, GCD_RIGHT_DOMAIN);
    group.bench_function("plain/200x150", |bencher| {
        bencher.iter(|| left.gcd(&right).expect("gcd"))
    });
    group.bench_function("ext/200x150", |bencher| {
        bencher.iter(|| left.extended_gcd(&right).expect("extended gcd"))
    });
    group.finish();
}

fn series_for<F: fgf::FieldBuffer + fgf::HasGenerator>(c: &mut Criterion, name: &str) {
    let mut group = c.benchmark_group(format!("series/{name}"));
    for t in [64_usize, 256, 512, 1024, 2048] {
        let mut unit = noise_poly::<F>(t, mix_seed(SERIES_UNIT_DOMAIN, t as u64));
        unit.set_coefficient(0, Elem::<F>::ONE)
            .expect("unit constant");
        group.bench_function(format!("inverse_mod_x/{t}"), |b| {
            b.iter(|| unit.inverse_mod_x_power(black_box(t)).expect("inverse"))
        });
    }
    group.finish();
}

fn series(c: &mut Criterion) {
    let mut group = c.benchmark_group("series");
    let mut unit = noise_poly::<Gf16>(512, SERIES_UNIT_DOMAIN);
    unit.set_coefficient(0, Elem::<Gf16>::ONE)
        .expect("unit constant");
    group.bench_function("inverse_mod_x/512", |b| {
        b.iter(|| unit.inverse_mod_x_power(512).expect("inverse"))
    });
    group.finish();
    series_for::<Gf16>(c, "gf16");
    series_for::<Mersenne31>(c, "mersenne31");
    series_for::<Goldilocks>(c, "goldilocks");
}

fn quotient_for<F: fgf::FieldBuffer + fgf::HasGenerator>(c: &mut Criterion, name: &str) {
    let mut group = c.benchmark_group(format!("quotient/{name}"));
    for deg in [64_usize, 256, 1024] {
        let mut modulus = noise_poly::<F>(deg + 1, mix_seed(DIV_DEN_DOMAIN, deg as u64));
        modulus
            .set_coefficient(deg, Elem::<F>::ONE)
            .expect("monic modulus");
        let left = noise_poly::<F>(deg, mix_seed(MUL_LEFT_DOMAIN, deg as u64));
        let right = noise_poly::<F>(deg, mix_seed(MUL_RIGHT_DOMAIN, deg as u64));
        let plan = ModulusPlan::new(&modulus).expect("plan");
        let mut scratch = ModulusScratch::new();
        let mut out = Polynomial::zero();
        plan.multiply_into(&left, &right, &mut scratch, &mut out)
            .expect("warm barrett_mul");
        group.bench_function(format!("barrett_mul/{deg}"), |b| {
            b.iter(|| {
                plan.multiply_into(
                    black_box(&left),
                    black_box(&right),
                    black_box(&mut scratch),
                    black_box(&mut out),
                )
                .expect("barrett_mul")
            })
        });
    }
    group.finish();
}

fn quotient(c: &mut Criterion) {
    quotient_for::<Gf16>(c, "gf16");
    quotient_for::<Mersenne31>(c, "mersenne31");
    quotient_for::<Goldilocks>(c, "goldilocks");
}

criterion_group!(
    benches,
    multiply,
    product_coefficient,
    divide_and_gcd,
    series,
    quotient
);
criterion_main!(benches);
