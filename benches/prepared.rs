//! Prepared product benchmarks: `multiply_rows_into` across routes, sizes,
//! batches, and fields, with scratch construction separated from
//! steady-state execution.
//!
//! Full product sizes 64 through 65536 by powers of two, batch sizes 1, 4,
//! and 16. Fields: Gf8B, Gf16, Gf8D, Mersenne31, Goldilocks, QuadMersenne31.
//! Mathematically unsupported forced transforms are labelled and omitted,
//! never faked: under `internals`, the forced transform route runs only for
//! the fields whose multiplicative (or embedded) domain covers the size.
//!
//! `prepared_tuning_*` compares automatic, schoolbook (where bounded),
//! Karatsuba, and transform routes over binary and prime fields. Inputs and
//! scratch stay outside the timed region, and every route is checked before
//! timing.
//! `oneshot_tuning_*` compares public one-shot dispatch with forced
//! schoolbook, Karatsuba, and AFFT over the same geometries. Inputs stay
//! outside the timed region, and dispatch is checked before timing.
//!
//! Run with `cargo bench --bench prepared --features internals`.

#[path = "../tests/fields/mod.rs"]
mod fields;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fgf::FieldBuffer;
use fields::{Gf8B, Gf8D, Gf16, Gf32, Gf64, Goldilocks, Mersenne31, QuadMersenne31};
use poly_ring::poly::PolynomialField;

#[cfg(feature = "internals")]
use poly_ring::internals::{ProductRoute, karatsuba_multiply, multiply_rows_route_into};
#[cfg(feature = "fft")]
use poly_ring::poly::{PolynomialProductScratch, ProductStrategy, multiply_batch_truncated_into};
use poly_ring::{poly::ConvolutionScratch, poly::Polynomial, poly::multiply_rows_into};

const PANEL_LEFT_DOMAIN: u64 = 0x243F_6A88_85A3_08D3;
const PANEL_RIGHT_DOMAIN: u64 = 0x1319_8A2E_0370_7344;
const TUNING_LEFT_DOMAIN: u64 = 0xA409_3822_299F_31D0;
const TUNING_RIGHT_DOMAIN: u64 = 0x082E_FA98_EC4E_6C89;
const ONESHOT_LEFT_DOMAIN: u64 = 0x4528_21E6_38D0_1377;
const ONESHOT_RIGHT_DOMAIN: u64 = 0xBE54_66CF_34E9_0C6C;
const BIN_TUNING_LEFT_DOMAIN: u64 = 0xC0AC_29B7_C97C_50DD;
const BIN_TUNING_RIGHT_DOMAIN: u64 = 0x3F84_D5B5_B547_0917;
const BIN_ONESHOT_LEFT_DOMAIN: u64 = 0x9216_D5D9_8979_FB1B;
const BIN_ONESHOT_RIGHT_DOMAIN: u64 = 0xD131_0BA6_98DF_B5AC;

const SCHOOLBOOK_BENCH_CAP: usize = 4096;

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

fn noise<F: FieldBuffer + fgf::HasGenerator>(len: usize, seed: u64) -> Vec<u8> {
    let mut state = mix_seed(seed, len as u64);
    let mut buffer = vec![0_u8; len * F::BYTES];
    let mut raw = vec![0_u8; F::BYTES];
    for degree in 0..len {
        fill_bytes(&mut state, &mut raw);
        F::encode(
            &mut buffer[degree * F::BYTES..(degree + 1) * F::BYTES],
            F::decode(&raw),
        );
    }
    buffer
}

fn lanes<F: FieldBuffer + fgf::HasGenerator>(count: usize, batch: usize, seed: u64) -> Vec<u8> {
    let mut buffer = vec![0_u8; count * batch * F::BYTES];
    for lane in 0..batch {
        let lane_seed = mix_seed(seed, lane as u64);
        let coefficients = noise::<F>(count, lane_seed);
        for degree in 0..count {
            let offset = (degree * batch + lane) * F::BYTES;
            buffer[offset..offset + F::BYTES]
                .copy_from_slice(&coefficients[degree * F::BYTES..(degree + 1) * F::BYTES]);
        }
    }
    buffer
}

fn panel<F: PolynomialField + fgf::HasGenerator>(
    criterion: &mut Criterion,
    name: &str,
    transform_cap: usize,
) {
    let mut group = criterion.benchmark_group(format!("prepared/{name}"));

    for size in [64_usize, 256, 1024, 4096, 16384, 65536] {
        for batch in [1_usize, 4, 16] {
            let left = lanes::<F>(size, batch, mix_seed(PANEL_LEFT_DOMAIN, size as u64));
            let right = lanes::<F>(size, batch, mix_seed(PANEL_RIGHT_DOMAIN, size as u64));
            let full = 2 * size - 1;
            let mut output = vec![0_u8; full * batch * F::BYTES];

            group.throughput(Throughput::Elements(
                (size as u64) * (size as u64) * batch as u64,
            ));
            let geometry = format!("size={size}/batch={batch}");

            // Scratch construction, including the transform-plan cache.
            group.bench_with_input(
                BenchmarkId::new("construct-scratch", &geometry),
                &(),
                |bench, _| {
                    bench.iter(|| {
                        let mut scratch =
                            ConvolutionScratch::<F>::new(size, size, batch).expect("scratch");
                        scratch
                            .prepare_transform(2 * size - 1, batch)
                            .expect("prepare");
                        scratch
                    });
                },
            );

            let mut scratch = ConvolutionScratch::<F>::new(size, size, batch).expect("scratch");
            scratch
                .prepare_transform(2 * size - 1, batch)
                .expect("prepare");

            group.bench_with_input(
                BenchmarkId::new("execute/auto", &geometry),
                &(),
                |bench, _| {
                    bench.iter(|| {
                        multiply_rows_into::<F>(
                            &mut output,
                            &left,
                            size,
                            &right,
                            size,
                            batch,
                            full,
                            &mut scratch,
                        )
                        .expect("product");
                    });
                },
            );

            // Forced reference modes: the same measurement under an explicit
            // route, so an Auto switch is always a comparison, not a guess.
            #[cfg(feature = "internals")]
            {
                if size <= SCHOOLBOOK_BENCH_CAP {
                    group.bench_with_input(
                        BenchmarkId::new("execute/schoolbook", &geometry),
                        &(),
                        |bench, _| {
                            bench.iter(|| {
                                multiply_rows_route_into(
                                    &mut output,
                                    &left,
                                    size,
                                    &right,
                                    size,
                                    batch,
                                    full,
                                    ProductRoute::Schoolbook,
                                    &mut scratch,
                                )
                                .expect("product");
                            });
                        },
                    );
                }
                group.bench_with_input(
                    BenchmarkId::new("execute/karatsuba", &geometry),
                    &(),
                    |bench, _| {
                        bench.iter(|| {
                            multiply_rows_route_into(
                                &mut output,
                                &left,
                                size,
                                &right,
                                size,
                                batch,
                                full,
                                ProductRoute::Karatsuba,
                                &mut scratch,
                            )
                            .expect("product");
                        });
                    },
                );
                // The forced transform route is labelled and omitted beyond
                // the field's domain cap (e.g. Gf8B caps at 256 points),
                // never faked and never silently rerouted.
                let transformable = full
                    .checked_next_power_of_two()
                    .is_some_and(|size| size <= transform_cap);
                if transformable {
                    group.bench_with_input(
                        BenchmarkId::new("execute/transform", &geometry),
                        &(),
                        |bench, _| {
                            bench.iter(|| {
                                multiply_rows_route_into(
                                    &mut output,
                                    &left,
                                    size,
                                    &right,
                                    size,
                                    batch,
                                    full,
                                    ProductRoute::Transform,
                                    &mut scratch,
                                )
                                .expect("product");
                            });
                        },
                    );
                }
            }
        }
    }
    group.finish();
}

fn prepared(c: &mut Criterion) {
    // Gf8B/Gf16: the additive transform domain is the field itself.
    panel::<Gf8B>(c, "gf8b", 256);
    panel::<Gf16>(c, "gf16", 65_536);
    // Gf8D: the karatsuba-only baseline panel. No transform arm runs here;
    // the route was measured and rejected (see the campaign record).
    panel::<Gf8D>(c, "gf8d", 0);
    // Mersenne31 (embedded), Goldilocks, QuadMersenne31: the multiplicative
    // route covers every measured size (2^32 | p² − 1 shapes hold to 2^20).
    panel::<Mersenne31>(c, "mersenne31", 1 << 20);
    panel::<Goldilocks>(c, "goldilocks", 1 << 20);
    panel::<QuadMersenne31>(c, "quad-mersenne31", 1 << 20);
}

/// Internal tuning groups: Auto versus forced Karatsuba and forced Transform
/// (`internals`) over equal and asymmetric products. Inputs and scratch stay
/// outside the timed region, and every route is checked before timing. Not a
/// public record panel — internal A/B evidence for the route selectors.
fn prepared_tuning<F: PolynomialField + fgf::HasGenerator>(criterion: &mut Criterion, name: &str) {
    let mut group = criterion.benchmark_group(format!("prepared_tuning/{name}"));

    let equal: Vec<(usize, usize)> = [
        64_usize, 96, 128, 160, 192, 256, 320, 384, 448, 512, 640, 768, 1024,
    ]
    .into_iter()
    .map(|len| (len, len))
    .collect();
    let geometries: Vec<(usize, usize)> = equal
        .into_iter()
        .chain([(128, 512), (256, 1024), (512, 2048)])
        .collect();

    for (left_len, right_len) in geometries {
        for batch in [1_usize, 4, 16] {
            let geom_salt = (left_len as u64).rotate_left(32) ^ (right_len as u64);
            let left = lanes::<F>(left_len, batch, mix_seed(TUNING_LEFT_DOMAIN, geom_salt));
            let right = lanes::<F>(right_len, batch, mix_seed(TUNING_RIGHT_DOMAIN, geom_salt));
            let full = left_len + right_len - 1;

            let mut auto_output = vec![0_u8; full * batch * F::BYTES];
            #[cfg(feature = "internals")]
            let mut karatsuba_output = auto_output.clone();
            #[cfg(feature = "internals")]
            let mut transform_output = auto_output.clone();

            // Scratch and inputs built outside the timer.
            let mut scratch =
                ConvolutionScratch::<F>::new(left_len, right_len, batch).expect("scratch");
            scratch.prepare_transform(full, batch).expect("prepare");

            multiply_rows_into::<F>(
                &mut auto_output,
                &left,
                left_len,
                &right,
                right_len,
                batch,
                full,
                &mut scratch,
            )
            .expect("product");

            #[cfg(feature = "internals")]
            {
                let mut run_forced = |output: &mut Vec<u8>, route: ProductRoute| {
                    multiply_rows_route_into(
                        output,
                        &left,
                        left_len,
                        &right,
                        right_len,
                        batch,
                        full,
                        route,
                        &mut scratch,
                    )
                    .expect("product");
                };
                run_forced(&mut karatsuba_output, ProductRoute::Karatsuba);
                run_forced(&mut transform_output, ProductRoute::Transform);

                // Correctness before timing: every route byte-identical.
                assert_eq!(
                    karatsuba_output, auto_output,
                    "karatsuba must match auto at {left_len}x{right_len}/batch={batch}"
                );
                assert_eq!(
                    transform_output, auto_output,
                    "transform must match auto at {left_len}x{right_len}/batch={batch}"
                );
            }

            let geometry = format!("{left_len}x{right_len}/batch={batch}");
            group.throughput(Throughput::Elements(
                (left_len as u64) * (right_len as u64) * batch as u64,
            ));

            group.bench_with_input(
                BenchmarkId::new("execute/auto", &geometry),
                &(),
                |bench, _| {
                    bench.iter(|| {
                        multiply_rows_into::<F>(
                            &mut auto_output,
                            &left,
                            left_len,
                            &right,
                            right_len,
                            batch,
                            full,
                            &mut scratch,
                        )
                        .expect("product");
                    });
                },
            );

            #[cfg(feature = "internals")]
            {
                group.bench_with_input(
                    BenchmarkId::new("execute/karatsuba", &geometry),
                    &(),
                    |bench, _| {
                        bench.iter(|| {
                            multiply_rows_route_into(
                                &mut karatsuba_output,
                                &left,
                                left_len,
                                &right,
                                right_len,
                                batch,
                                full,
                                ProductRoute::Karatsuba,
                                &mut scratch,
                            )
                            .expect("product");
                        });
                    },
                );
                group.bench_with_input(
                    BenchmarkId::new("execute/transform", &geometry),
                    &(),
                    |bench, _| {
                        bench.iter(|| {
                            multiply_rows_route_into(
                                &mut transform_output,
                                &left,
                                left_len,
                                &right,
                                right_len,
                                batch,
                                full,
                                ProductRoute::Transform,
                                &mut scratch,
                            )
                            .expect("product");
                        });
                    },
                );
            }
        }
    }
    group.finish();
}

fn prepared_tuning_goldilocks(criterion: &mut Criterion) {
    prepared_tuning::<Goldilocks>(criterion, "goldilocks");
}

fn prepared_tuning_quadmersenne31(criterion: &mut Criterion) {
    prepared_tuning::<QuadMersenne31>(criterion, "quad-mersenne31");
}

fn prepared_tuning_mersenne31(criterion: &mut Criterion) {
    prepared_tuning::<Mersenne31>(criterion, "mersenne31");
}

/// One-shot product tuning: public [`Polynomial::multiply`] dispatch against
/// forced Karatsuba over equal and asymmetric geometries. The dispatch arm
/// pays the one-shot plan build per call, which is exactly the cost the
/// selector must beat. Not a public record panel — internal A/B evidence
/// for the one-shot selectors.
fn oneshot_tuning<F: PolynomialField + fgf::HasGenerator>(
    criterion: &mut Criterion,
    name: &str,
    sizes: &[usize],
    asymmetric: (usize, usize),
) {
    let mut group = criterion.benchmark_group(format!("oneshot_tuning/{name}"));

    let mut geometries: Vec<(usize, usize)> = sizes.iter().map(|len| (*len, *len)).collect();
    geometries.push(asymmetric);

    for (left_len, right_len) in geometries {
        let geom_salt = (left_len as u64).rotate_left(32) ^ (right_len as u64);
        let left = Polynomial::<F>::from_packed(noise::<F>(
            left_len,
            mix_seed(ONESHOT_LEFT_DOMAIN, geom_salt),
        ))
        .expect("left");
        let right = Polynomial::<F>::from_packed(noise::<F>(
            right_len,
            mix_seed(ONESHOT_RIGHT_DOMAIN, geom_salt),
        ))
        .expect("right");

        // Correctness before timing: dispatch agrees with Karatsuba.
        #[cfg(feature = "internals")]
        assert_eq!(
            left.multiply(&right).expect("dispatch"),
            karatsuba_multiply(&left, &right).expect("karatsuba"),
            "dispatch must match karatsuba at {left_len}x{right_len}"
        );

        let geometry = format!("{left_len}x{right_len}");
        group.throughput(Throughput::Elements((left_len as u64) * (right_len as u64)));

        group.bench_with_input(BenchmarkId::new("dispatch", &geometry), &(), |bench, _| {
            bench.iter(|| left.multiply(&right).expect("product"));
        });

        #[cfg(feature = "internals")]
        group.bench_with_input(BenchmarkId::new("karatsuba", &geometry), &(), |bench, _| {
            bench.iter(|| karatsuba_multiply(&left, &right).expect("product"));
        });
    }
    group.finish();
}

fn oneshot_tuning_goldilocks(criterion: &mut Criterion) {
    oneshot_tuning::<Goldilocks>(
        criterion,
        "goldilocks",
        &[64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 1024],
        (192, 768),
    );
}

fn oneshot_tuning_quadmersenne31(criterion: &mut Criterion) {
    oneshot_tuning::<QuadMersenne31>(
        criterion,
        "quad-mersenne31",
        &[64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 1024],
        (192, 768),
    );
}

fn oneshot_tuning_mersenne31(criterion: &mut Criterion) {
    oneshot_tuning::<Mersenne31>(
        criterion,
        "mersenne31",
        &[
            256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288,
        ],
        (768, 3072),
    );
}

fn prepared_tuning_binary_field<F: PolynomialField + fgf::HasGenerator>(
    criterion: &mut Criterion,
    name: &str,
    transform_cap: usize,
) {
    let mut group = criterion.benchmark_group(format!("prepared_tuning_binary/{name}"));
    for size in [64_usize, 128, 256, 512, 1024, 2048, 4096, 8192, 16384] {
        for batch in [1_usize, 4, 8, 16] {
            let geom_salt = (size as u64).rotate_left(16) ^ (batch as u64);
            let left = lanes::<F>(size, batch, mix_seed(BIN_TUNING_LEFT_DOMAIN, geom_salt));
            let right = lanes::<F>(size, batch, mix_seed(BIN_TUNING_RIGHT_DOMAIN, geom_salt));
            let full = 2 * size - 1;
            let transformable = full
                .checked_next_power_of_two()
                .is_some_and(|n| n <= transform_cap);

            let mut auto_output = vec![0_u8; full * batch * F::BYTES];
            let mut scratch = ConvolutionScratch::<F>::new(size, size, batch).expect("scratch");
            scratch.prepare_transform(full, batch).expect("prepare");
            multiply_rows_into::<F>(
                &mut auto_output,
                &left,
                size,
                &right,
                size,
                batch,
                full,
                &mut scratch,
            )
            .expect("product");

            #[cfg(feature = "internals")]
            let mut schoolbook_output = if size <= SCHOOLBOOK_BENCH_CAP {
                let mut out = vec![0_u8; auto_output.len()];
                multiply_rows_route_into(
                    &mut out,
                    &left,
                    size,
                    &right,
                    size,
                    batch,
                    full,
                    ProductRoute::Schoolbook,
                    &mut scratch,
                )
                .expect("product");
                assert_eq!(
                    out, auto_output,
                    "schoolbook must match auto at {name}/size={size}/batch={batch}"
                );
                Some(out)
            } else {
                None
            };

            #[cfg(feature = "internals")]
            let mut karatsuba_output = {
                let mut out = vec![0_u8; auto_output.len()];
                multiply_rows_route_into(
                    &mut out,
                    &left,
                    size,
                    &right,
                    size,
                    batch,
                    full,
                    ProductRoute::Karatsuba,
                    &mut scratch,
                )
                .expect("product");
                assert_eq!(
                    out, auto_output,
                    "karatsuba must match auto at {name}/size={size}/batch={batch}"
                );
                out
            };

            #[cfg(feature = "internals")]
            let mut transform_output = if transformable {
                let mut out = vec![0_u8; auto_output.len()];
                multiply_rows_route_into(
                    &mut out,
                    &left,
                    size,
                    &right,
                    size,
                    batch,
                    full,
                    ProductRoute::Transform,
                    &mut scratch,
                )
                .expect("product");
                assert_eq!(
                    out, auto_output,
                    "transform must match auto at {name}/size={size}/batch={batch}"
                );
                Some(out)
            } else {
                None
            };

            let _ = transformable;
            let geometry = format!("size={size}/batch={batch}");
            group.throughput(Throughput::Elements(
                (size as u64) * (size as u64) * batch as u64,
            ));

            group.bench_with_input(
                BenchmarkId::new("execute/auto", &geometry),
                &(),
                |bench, _| {
                    bench.iter(|| {
                        multiply_rows_into::<F>(
                            &mut auto_output,
                            &left,
                            size,
                            &right,
                            size,
                            batch,
                            full,
                            &mut scratch,
                        )
                        .expect("product");
                    });
                },
            );

            #[cfg(feature = "internals")]
            {
                if let Some(ref mut out) = schoolbook_output {
                    group.bench_with_input(
                        BenchmarkId::new("execute/schoolbook", &geometry),
                        &(),
                        |bench, _| {
                            bench.iter(|| {
                                multiply_rows_route_into(
                                    out,
                                    &left,
                                    size,
                                    &right,
                                    size,
                                    batch,
                                    full,
                                    ProductRoute::Schoolbook,
                                    &mut scratch,
                                )
                                .expect("product");
                            });
                        },
                    );
                }
                group.bench_with_input(
                    BenchmarkId::new("execute/karatsuba", &geometry),
                    &(),
                    |bench, _| {
                        bench.iter(|| {
                            multiply_rows_route_into(
                                &mut karatsuba_output,
                                &left,
                                size,
                                &right,
                                size,
                                batch,
                                full,
                                ProductRoute::Karatsuba,
                                &mut scratch,
                            )
                            .expect("product");
                        });
                    },
                );
                if let Some(ref mut out) = transform_output {
                    group.bench_with_input(
                        BenchmarkId::new("execute/transform", &geometry),
                        &(),
                        |bench, _| {
                            bench.iter(|| {
                                multiply_rows_route_into(
                                    out,
                                    &left,
                                    size,
                                    &right,
                                    size,
                                    batch,
                                    full,
                                    ProductRoute::Transform,
                                    &mut scratch,
                                )
                                .expect("product");
                            });
                        },
                    );
                }
            }
        }
    }
    group.finish();
}

fn prepared_tuning_binary(criterion: &mut Criterion) {
    prepared_tuning_binary_field::<Gf8B>(criterion, "gf8b", 0);
    prepared_tuning_binary_field::<Gf8D>(criterion, "gf8d", 0);
    prepared_tuning_binary_field::<Gf16>(criterion, "gf16", 65_536);
    prepared_tuning_binary_field::<Gf32>(criterion, "gf32", 1 << 20);
    prepared_tuning_binary_field::<Gf64>(criterion, "gf64", 1 << 20);
}

fn oneshot_tuning_binary_field<
    F: PolynomialField + fgf::binary::BinaryField + fgf::HasGenerator,
>(
    criterion: &mut Criterion,
    name: &str,
    transform_cap: usize,
) {
    let mut group = criterion.benchmark_group(format!("oneshot_tuning_binary/{name}"));
    for size in [64_usize, 128, 256, 512, 1024, 2048, 4096, 8192, 16384] {
        let left = Polynomial::<F>::from_packed(noise::<F>(
            size,
            mix_seed(BIN_ONESHOT_LEFT_DOMAIN, size as u64),
        ))
        .expect("left");
        let right = Polynomial::<F>::from_packed(noise::<F>(
            size,
            mix_seed(BIN_ONESHOT_RIGHT_DOMAIN, size as u64),
        ))
        .expect("right");
        let full = 2 * size - 1;
        let expected = left.multiply(&right).expect("dispatch");
        if size <= SCHOOLBOOK_BENCH_CAP {
            assert_eq!(
                left.multiply_truncated(&right, full).expect("schoolbook"),
                expected,
                "schoolbook must match dispatch at {name}/size={size}"
            );
        }
        #[cfg(feature = "internals")]
        assert_eq!(
            karatsuba_multiply(&left, &right).expect("karatsuba"),
            expected,
            "karatsuba must match dispatch at {name}/size={size}"
        );
        #[cfg(feature = "fft")]
        let transformable = full
            .checked_next_power_of_two()
            .is_some_and(|n| n <= transform_cap);
        #[cfg(not(feature = "fft"))]
        let _ = transform_cap;
        #[cfg(feature = "fft")]
        if transformable {
            let mut out = Vec::new();
            let mut scratch = PolynomialProductScratch::new();
            multiply_batch_truncated_into(
                &mut out,
                &[(&left, &right)],
                full,
                ProductStrategy::Afft,
                &mut scratch,
            )
            .expect("afft");
            assert_eq!(
                out[0], expected,
                "afft must match dispatch at {name}/size={size}"
            );
        }

        let geometry = format!("size={size}");
        group.throughput(Throughput::Elements((size as u64) * (size as u64)));

        group.bench_with_input(BenchmarkId::new("dispatch", &geometry), &(), |bench, _| {
            bench.iter(|| left.multiply(&right).expect("product"));
        });
        if size <= SCHOOLBOOK_BENCH_CAP {
            group.bench_with_input(
                BenchmarkId::new("schoolbook", &geometry),
                &(),
                |bench, _| {
                    bench.iter(|| left.multiply_truncated(&right, full).expect("product"));
                },
            );
        }
        #[cfg(feature = "internals")]
        group.bench_with_input(BenchmarkId::new("karatsuba", &geometry), &(), |bench, _| {
            bench.iter(|| karatsuba_multiply(&left, &right).expect("product"));
        });
        #[cfg(feature = "fft")]
        if transformable {
            group.bench_with_input(BenchmarkId::new("afft", &geometry), &(), |bench, _| {
                bench.iter(|| {
                    let mut out = Vec::new();
                    let mut scratch = PolynomialProductScratch::new();
                    multiply_batch_truncated_into(
                        &mut out,
                        &[(&left, &right)],
                        full,
                        ProductStrategy::Afft,
                        &mut scratch,
                    )
                    .expect("product");
                    out
                });
            });
        }
    }
    group.finish();
}

fn oneshot_tuning_binary(criterion: &mut Criterion) {
    oneshot_tuning_binary_field::<Gf8B>(criterion, "gf8b", 0);
    oneshot_tuning_binary_field::<Gf8D>(criterion, "gf8d", 0);
    oneshot_tuning_binary_field::<Gf16>(criterion, "gf16", 65_536);
    oneshot_tuning_binary_field::<Gf32>(criterion, "gf32", 1 << 20);
    oneshot_tuning_binary_field::<Gf64>(criterion, "gf64", 1 << 20);
}

const TRUNC_LEFT_DOMAIN: u64 = 0x517C_C1B7_2722_0A95;
const TRUNC_RIGHT_DOMAIN: u64 = 0x2545_F491_4F6C_DD1D;
const WIDE_LEFT_DOMAIN: u64 = 0x94D0_49BB_1331_11EB;
const WIDE_RIGHT_DOMAIN: u64 = 0xBF58_476D_1CE4_E5B9;

fn prepared_truncated_field<F: PolynomialField + fgf::HasGenerator>(
    criterion: &mut Criterion,
    name: &str,
    transform_cap: usize,
) {
    let mut group = criterion.benchmark_group(format!("prepared_truncated/{name}"));
    for size in [64_usize, 256, 512, 1024, 2048, 3072, 4096, 8192] {
        for batch in [1_usize, 4, 16] {
            let salt = (size as u64).rotate_left(16) ^ (batch as u64);
            let left = lanes::<F>(size, batch, mix_seed(TRUNC_LEFT_DOMAIN, salt));
            let right = lanes::<F>(size, batch, mix_seed(TRUNC_RIGHT_DOMAIN, salt));
            let precision = size;
            let full = 2 * size - 1;
            let mut auto_output = vec![0_u8; precision * batch * F::BYTES];
            let mut scratch = ConvolutionScratch::<F>::new(size, size, batch).expect("scratch");
            scratch.prepare_transform(full, batch).expect("prepare");
            multiply_rows_into::<F>(
                &mut auto_output,
                &left,
                size,
                &right,
                size,
                batch,
                precision,
                &mut scratch,
            )
            .expect("auto");

            let geometry = format!("size={size}/batch={batch}");
            group.throughput(Throughput::Elements(
                (size as u64) * (size as u64) * batch as u64,
            ));
            group.bench_with_input(
                BenchmarkId::new("execute/auto", &geometry),
                &(),
                |bench, _| {
                    bench.iter(|| {
                        multiply_rows_into::<F>(
                            &mut auto_output,
                            &left,
                            size,
                            &right,
                            size,
                            batch,
                            precision,
                            &mut scratch,
                        )
                        .expect("auto");
                    });
                },
            );

            #[cfg(feature = "internals")]
            {
                if size <= SCHOOLBOOK_BENCH_CAP {
                    let mut out = vec![0_u8; auto_output.len()];
                    multiply_rows_route_into(
                        &mut out,
                        &left,
                        size,
                        &right,
                        size,
                        batch,
                        precision,
                        ProductRoute::Schoolbook,
                        &mut scratch,
                    )
                    .expect("schoolbook");
                    assert_eq!(out, auto_output);
                    group.bench_with_input(
                        BenchmarkId::new("execute/schoolbook", &geometry),
                        &(),
                        |bench, _| {
                            bench.iter(|| {
                                multiply_rows_route_into(
                                    &mut out,
                                    &left,
                                    size,
                                    &right,
                                    size,
                                    batch,
                                    precision,
                                    ProductRoute::Schoolbook,
                                    &mut scratch,
                                )
                                .expect("schoolbook");
                            });
                        },
                    );
                }
                let mut k_out = vec![0_u8; auto_output.len()];
                multiply_rows_route_into(
                    &mut k_out,
                    &left,
                    size,
                    &right,
                    size,
                    batch,
                    precision,
                    ProductRoute::Karatsuba,
                    &mut scratch,
                )
                .expect("karatsuba");
                assert_eq!(k_out, auto_output);
                group.bench_with_input(
                    BenchmarkId::new("execute/karatsuba", &geometry),
                    &(),
                    |bench, _| {
                        bench.iter(|| {
                            multiply_rows_route_into(
                                &mut k_out,
                                &left,
                                size,
                                &right,
                                size,
                                batch,
                                precision,
                                ProductRoute::Karatsuba,
                                &mut scratch,
                            )
                            .expect("karatsuba");
                        });
                    },
                );
                let transformable = full
                    .checked_next_power_of_two()
                    .is_some_and(|n| n <= transform_cap);
                if transformable {
                    let mut t_out = vec![0_u8; auto_output.len()];
                    multiply_rows_route_into(
                        &mut t_out,
                        &left,
                        size,
                        &right,
                        size,
                        batch,
                        precision,
                        ProductRoute::Transform,
                        &mut scratch,
                    )
                    .expect("transform");
                    assert_eq!(t_out, auto_output);
                    group.bench_with_input(
                        BenchmarkId::new("execute/transform", &geometry),
                        &(),
                        |bench, _| {
                            bench.iter(|| {
                                multiply_rows_route_into(
                                    &mut t_out,
                                    &left,
                                    size,
                                    &right,
                                    size,
                                    batch,
                                    precision,
                                    ProductRoute::Transform,
                                    &mut scratch,
                                )
                                .expect("transform");
                            });
                        },
                    );
                }
            }
        }
    }
    group.finish();
}

fn prepared_truncated(criterion: &mut Criterion) {
    prepared_truncated_field::<Gf8B>(criterion, "gf8b", 0);
    prepared_truncated_field::<Gf16>(criterion, "gf16", 65_536);
    prepared_truncated_field::<Mersenne31>(criterion, "mersenne31", 1 << 20);
    prepared_truncated_field::<Goldilocks>(criterion, "goldilocks", 1 << 20);
    prepared_truncated_field::<QuadMersenne31>(criterion, "quad-mersenne31", 1 << 20);
}

fn prepared_small_wide_field<F: PolynomialField + fgf::HasGenerator>(
    criterion: &mut Criterion,
    name: &str,
) {
    let mut group = criterion.benchmark_group(format!("prepared_small_wide/{name}"));
    for size in [8_usize, 16, 32, 64] {
        for batch in [4_usize, 8, 16, 32, 64] {
            let salt = (size as u64).rotate_left(16) ^ (batch as u64);
            let left = lanes::<F>(size, batch, mix_seed(WIDE_LEFT_DOMAIN, salt));
            let right = lanes::<F>(size, batch, mix_seed(WIDE_RIGHT_DOMAIN, salt));
            let full = 2 * size - 1;
            let mut output = vec![0_u8; full * batch * F::BYTES];
            let mut scratch = ConvolutionScratch::<F>::new(size, size, batch).expect("scratch");
            let geometry = format!("size={size}/batch={batch}");
            group.throughput(Throughput::Elements(
                (size as u64) * (size as u64) * batch as u64,
            ));
            group.bench_with_input(
                BenchmarkId::new("execute/auto", &geometry),
                &(),
                |bench, _| {
                    bench.iter(|| {
                        multiply_rows_into::<F>(
                            &mut output,
                            &left,
                            size,
                            &right,
                            size,
                            batch,
                            full,
                            &mut scratch,
                        )
                        .expect("auto");
                    });
                },
            );
        }
    }
    group.finish();
}

fn prepared_small_wide(criterion: &mut Criterion) {
    prepared_small_wide_field::<Gf8B>(criterion, "gf8b");
    prepared_small_wide_field::<Gf16>(criterion, "gf16");
    prepared_small_wide_field::<Mersenne31>(criterion, "mersenne31");
    prepared_small_wide_field::<Goldilocks>(criterion, "goldilocks");
    prepared_small_wide_field::<QuadMersenne31>(criterion, "quad-mersenne31");
}

criterion_group!(
    benches,
    prepared,
    prepared_tuning_goldilocks,
    prepared_tuning_quadmersenne31,
    prepared_tuning_mersenne31,
    prepared_tuning_binary,
    oneshot_tuning_goldilocks,
    oneshot_tuning_quadmersenne31,
    oneshot_tuning_mersenne31,
    oneshot_tuning_binary,
    prepared_truncated,
    prepared_small_wide
);
criterion_main!(benches);
