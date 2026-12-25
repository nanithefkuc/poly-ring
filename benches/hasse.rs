//! Hasse panel: plan construction, scratch construction, and steady-state
//! weighted evaluation, separated.
//!
//! Fields: Gf8B, Gf16, Mersenne31, Goldilocks, QuadMersenne31. Point
//! counts 16, 64, 256, 1024, skipped — never silently shrunk — where the
//! count exceeds the field's element count (Gf8B tops out at 256, so its
//! 1024-point geometry does not run); uniform multiplicities 1, 2, 4, 8,
//! 16, 64; input degree counts around W/2, W, and 2W; plus a nonuniform
//! [1, 2, 4, 8]-repeat panel and a single heavy leaf. Inputs use every
//! coefficient; outputs are consumed through Criterion's black_box.

#[path = "../tests/fields/mod.rs"]
mod fields;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fgf::FieldBuffer;
use fgf::{Elem, FieldElem};
use fields::{Gf8B, Gf16, Goldilocks, Mersenne31, QuadMersenne31};
use poly_ring::eval::MultiplicityPlan;
use std::hint::black_box;

const HASSE_COEFF_DOMAIN: u64 = 0x243F_6A88_85A3_08D3;
const HASSE_POINTS_DOMAIN: u64 = 0x1319_8A2E_0370_7344;
const HASSE_NONUNIFORM_DOMAIN: u64 = 0xA409_3822_299F_31D0;
const HASSE_HEAVY_DOMAIN: u64 = 0x082E_FA98_EC4E_6C89;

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

fn noise<F: FieldBuffer + fgf::HasGenerator>(len: usize, seed: u64) -> Vec<Elem<F>> {
    let mut state = mix_seed(seed, len as u64);
    let mut raw = vec![0_u8; F::BYTES];
    (0..len)
        .map(|_| {
            fill_bytes(&mut state, &mut raw);
            F::decode(&raw)
        })
        .collect()
}

fn points<F: FieldBuffer + fgf::HasGenerator>(count: usize) -> Vec<Elem<F>> {
    // Deterministic distinct points from SplitMix64, canonicalized; the
    // stream is extended until `count` distinct values are gathered, so
    // every labelled count is the count actually measured.
    let mut state = mix_seed(HASSE_POINTS_DOMAIN, count as u64);
    let mut raw = vec![0_u8; F::BYTES];
    let mut distinct = Vec::with_capacity(count);
    while distinct.len() < count {
        fill_bytes(&mut state, &mut raw);
        let value = F::decode(&raw).add(Elem::<F>::ZERO);
        if !distinct.contains(&value) {
            distinct.push(value);
        }
    }
    distinct
}

fn panel<F: poly_ring::poly::PolynomialField + fgf::HasGenerator>(
    criterion: &mut Criterion,
    name: &str,
) {
    let mut group = criterion.benchmark_group(format!("hasse/{name}"));

    for point_count in [16_usize, 64, 256, 1024] {
        // Distinct points cannot exceed the field's element count; skip —
        // never silently shrink — geometries the field cannot supply
        // (Gf8B's 1024-point panel).
        if point_count as u128 > F::ORDER {
            continue;
        }
        let point_set = points::<F>(point_count);
        assert_eq!(
            point_set.len(),
            point_count,
            "the SplitMix64 stream must supply every count below the field's order"
        );
        let Some(&first) = point_set.first() else {
            continue;
        };
        for multiplicity in [1_usize, 2, 4, 8, 16, 64] {
            let plan = MultiplicityPlan::<F>::uniform(&point_set, multiplicity, 2 * 1024 * 64)
                .expect("plan");
            let weight = plan.total_weight();

            group.bench_with_input(
                BenchmarkId::new(
                    format!("construct/points={point_count}/s={multiplicity}"),
                    "plan",
                ),
                &weight,
                |bench, _| {
                    bench.iter(|| {
                        black_box(
                            MultiplicityPlan::<F>::uniform(
                                black_box(&point_set),
                                black_box(multiplicity),
                                black_box(2 * 1024 * 64),
                            )
                            .expect("plan"),
                        )
                    });
                },
            );

            let mut scratch = plan.scratch(1).expect("scratch");
            group.bench_with_input(
                BenchmarkId::new(
                    format!("construct/points={point_count}/s={multiplicity}"),
                    "scratch",
                ),
                &weight,
                |bench, _| {
                    bench.iter(|| black_box(plan.scratch(black_box(1)).expect("scratch")));
                },
            );

            for factor in [2_usize, 1, 3] {
                let count = (weight * factor / 2).max(1);
                let coeff_salt = (point_count as u64).rotate_left(32)
                    ^ (multiplicity as u64).rotate_left(16)
                    ^ (count as u64);
                let coefficients = noise::<F>(count, mix_seed(HASSE_COEFF_DOMAIN, coeff_salt));
                let mut output = vec![first; weight];
                group.throughput(Throughput::Elements(count as u64 + weight as u64));
                group.bench_with_input(
                    BenchmarkId::new(
                        format!("evaluate/points={point_count}/s={multiplicity}/D={count}"),
                        "scalar",
                    ),
                    &count,
                    |bench, _| {
                        bench.iter(|| {
                            plan.evaluate_into(
                                black_box(&coefficients),
                                black_box(&mut scratch),
                                black_box(&mut output),
                            )
                            .expect("evaluate");
                        });
                    },
                );
                // Black-box the outputs so the run cannot be elided.
                black_box(&output);
            }
        }
    }

    // Nonuniform [1, 2, 4, 8] repeats and one heavy single leaf.
    let point_set = points::<F>(64);
    let weights: Vec<usize> = (0..64).map(|index| [1, 2, 4, 8][index % 4]).collect();
    let plan = MultiplicityPlan::<F>::new(&point_set, &weights, 4096).expect("nonuniform plan");
    let mut scratch = plan.scratch(1).expect("scratch");
    let coefficients = noise::<F>(plan.total_weight(), HASSE_NONUNIFORM_DOMAIN);
    let mut output = vec![point_set[0]; plan.total_weight()];
    group.bench_function("evaluate/nonuniform-[1,2,4,8]x16/D=W", |bench| {
        bench.iter(|| {
            plan.evaluate_into(
                black_box(&coefficients),
                black_box(&mut scratch),
                black_box(&mut output),
            )
            .expect("evaluate");
        });
    });

    let mut heavy = vec![1_usize; 63];
    heavy.push(64);
    let plan = MultiplicityPlan::<F>::new(&point_set, &heavy, 4096).expect("heavy plan");
    let mut scratch = plan.scratch(1).expect("scratch");
    let coefficients = noise::<F>(plan.total_weight(), HASSE_HEAVY_DOMAIN);
    let mut output = vec![point_set[0]; plan.total_weight()];
    group.bench_function("evaluate/heavy-leaf-s=64/D=W", |bench| {
        bench.iter(|| {
            plan.evaluate_into(
                black_box(&coefficients),
                black_box(&mut scratch),
                black_box(&mut output),
            )
            .expect("evaluate");
        });
    });

    group.finish();
}

fn batched_panel<F: poly_ring::poly::PolynomialField + fgf::HasGenerator>(
    criterion: &mut Criterion,
    name: &str,
) {
    let mut group = criterion.benchmark_group(format!("hasse_batch/{name}"));
    for point_count in [64_usize, 256] {
        if point_count as u128 > F::ORDER {
            continue;
        }
        let point_set = points::<F>(point_count);
        for multiplicity in [4_usize, 16] {
            let plan = MultiplicityPlan::<F>::uniform(&point_set, multiplicity, 2 * 1024 * 64)
                .expect("plan");
            let weight = plan.total_weight();
            let count = weight;
            for batch in [1_usize, 4, 8, 16] {
                let mut scratch = plan.scratch(batch).expect("scratch");
                let row_bytes = batch * F::BYTES;
                let mut input = vec![0_u8; count * row_bytes];
                let mut state = mix_seed(
                    HASSE_COEFF_DOMAIN,
                    (point_count as u64)
                        ^ (multiplicity as u64).rotate_left(16)
                        ^ (batch as u64).rotate_left(32),
                );
                let mut raw = vec![0_u8; F::BYTES];
                for degree in 0..count {
                    for lane in 0..batch {
                        fill_bytes(&mut state, &mut raw);
                        let off = (degree * batch + lane) * F::BYTES;
                        F::encode(&mut input[off..off + F::BYTES], F::decode(&raw));
                    }
                }
                let mut output = vec![0_u8; weight * row_bytes];
                group.throughput(Throughput::Elements(
                    (count as u64 + weight as u64) * batch as u64,
                ));
                group.bench_with_input(
                    BenchmarkId::new(
                        format!("evaluate/points={point_count}/s={multiplicity}"),
                        format!("batch={batch}"),
                    ),
                    &batch,
                    |bench, _| {
                        bench.iter(|| {
                            plan.evaluate_batch_into(
                                black_box(&input),
                                black_box(count),
                                black_box(batch),
                                black_box(&mut scratch),
                                black_box(&mut output),
                            )
                            .expect("evaluate_batch");
                        });
                    },
                );
                black_box(&output);
            }
        }
    }
    group.finish();
}

fn criterion_config(c: &mut Criterion) {
    panel::<Gf8B>(c, "gf8b");
    panel::<Gf16>(c, "gf16");
    panel::<Mersenne31>(c, "mersenne31");
    panel::<Goldilocks>(c, "goldilocks");
    panel::<QuadMersenne31>(c, "quad-mersenne31");
    batched_panel::<Gf8B>(c, "gf8b");
    batched_panel::<Gf16>(c, "gf16");
    batched_panel::<Mersenne31>(c, "mersenne31");
    batched_panel::<Goldilocks>(c, "goldilocks");
    batched_panel::<QuadMersenne31>(c, "quad-mersenne31");
}

criterion_group!(benches, criterion_config);
criterion_main!(benches);
