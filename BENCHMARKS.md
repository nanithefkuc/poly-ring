# Benchmarks

Paired values are **Willow Cove / Golden Cove**. Units are in the headers.

## Environment

| Host | CPU | OS | Rust | Pinned CPU |
| --- | --- | --- | --- | ---: |
| Willow Cove | Intel Core i5-1135G7 | Arch Linux, Linux 7.2.7-arch1-1 | 1.100.1 | 3 |
| Golden Cove | Intel Core i7-12700K | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 | 8, isolated |

| Setting | Value |
| --- | --- |
| Crate | `poly-ring` 2.5.0 |
| Dependencies | `fgf` 4.5.1, `gfm` 2.3.0, `butterfly-fft` 2.1.0, Criterion 0.8.2 |
| Competitors | `ark-ff`/`ark-poly` 0.6.0, `lambdaworks-math` 0.13.1, `winter-math` 0.13.1 |
| Build | `--all-features`, thin LTO, one codegen unit, no custom `RUSTFLAGS` |
| Execution | `RAYON_NUM_THREADS=1`, `setarch -R`, pinned to `ETALE_CORE` under an exclusive benchmark lock |
| Backends | `--all-features` resolves to AVX-512 (`v4x`) on Willow Cove and AVX2/GFNI (`v3_gfni_crypto` / `v3`) on Golden Cove |
| Sampling | 10 Criterion samples per case; 0.05 s warmup, 0.1 s requested measurement window |
| Aggregation | Interleaved ABBA paired runs (3 pairs for `poly`/`prepared`/`competitors`, 2–3 pairs for `hasse`, 3 rounds for `NTT boundaries`); per-case median |

## Dense arithmetic

Operands are coefficient counts. Inputs are prepared outside timing. Full
products include allocation and destruction; reusable-prefix extraction
reuses a prewarmed destination.

| Field | Operation | Geometry | Time (µs) |
| --- | --- | --- | ---: |
| `Gf8B` | `multiply_truncated` | 16 × 16 | 0.197/0.100 |
| `Gf8B` | `multiply_truncated` | 64 × 64 | 0.734/0.376 |
| `Gf8B` | `multiply_truncated` | 256 × 256 | 3.51/1.91 |
| `Gf8B` | `multiply_truncated` | 1,024 × 1,024 | 30.4/21.7 |
| `Gf8B` | `karatsuba_multiply` | 2,048 × 2,048 | 60.6/34.0 |
| `Gf16` | `div_rem` | 256 × 64 | 8.14/4.41 |
| `Gf16` | `gcd` | 200 × 150 | 21.8/12.9 |
| `Gf16` | `extended_gcd` | 200 × 150 | 66.9/34.7 |
| `Gf16` | `inverse_mod_x_power` | precision 512 | 23.3/14.1 |
| `Gf16` (coefficient extraction) | `product_coefficient` | 16 × 8, degree 12 | 0.0620/0.0280 |
| `Gf16` (coefficient extraction) | `multiply` + `coefficient` | 16 × 8, degree 12 | 0.198/0.121 |
| `Gf16` (coefficient extraction) | `multiply_truncated_into` + `coefficient` | 16 × 8, degree 12 | 0.302/0.168 |

## Batched products

`multiply_rows_into` uses coefficient-major rows of `n` coefficients per
operand and one polynomial per lane. Product timings reuse prepared
`ConvolutionScratch` and output; construction includes transform preparation.

| Field | n | Construction, 1 lane (µs) | Product, 1 lane (µs) | Product, 16 lanes (µs) |
| --- | ---: | ---: | ---: | ---: |
| `Gf8B` | 64 | 5.21/2.81 | 0.669/0.375 | 11.7/6.31 |
| `Gf8B` | 256 | 7.63/3.94 | 3.18/2.31 | 55.3/38.6 |
| `Gf8B` | 1,024 | 8.35/4.40 | 27.2/18.0 | 471/277 |
| `Gf8B` | 4,096 | 9.55/5.34 | 122/68.2 | 2,033/1,110 |
| `Gf8B` | 65,536 | 24.1/16.1 | 2,057/1,127 | 34,080/18,500 |
| `Gf16` | 64 | 7.21/3.68 | 1.06/0.715 | 18.4/12.3 |
| `Gf16` | 256 | 15.4/7.87 | 5.92/3.85 | 93.9/64.6 |
| `Gf16` | 1,024 | 31.5/16.2 | 47.2/39.1 | 803/628 |
| `Gf16` | 4,096 | 73.2/37.4 | 1,048/685 | 4,925/2,151 |
| `Gf16` | 65,536 | 406/220 | 52,376/31,726 | 847,813/506,452 |
| `Gf8D` | 64 | 0.268/0.148 | 0.667/0.389 | 11.8/6.52 |
| `Gf8D` | 256 | 0.719/0.406 | 3.02/2.42 | 70.2/39.7 |
| `Gf8D` | 1,024 | 1.24/0.690 | 24.5/17.7 | 410/292 |
| `Gf8D` | 4,096 | 2.77/1.57 | 122/68.5 | 2,024/1,127 |
| `Gf8D` | 65,536 | 17.4/12.4 | 2,048/1,149 | 34,015/18,792 |
| `Mersenne31` | 64 | 12.6/6.24 | 1.08/0.892 | 18.8/14.8 |
| `Mersenne31` | 256 | 22.2/11.1 | 12.4/8.82 | 222/151 |
| `Mersenne31` | 1,024 | 47.0/24.4 | 205/99.5 | 706/461 |
| `Mersenne31` | 4,096 | 139/74.5 | 859/437 | 3,460/2,350 |
| `Mersenne31` | 65,536 | 8,004/4,675 | 15,611/8,786 | 88,821/55,107 |
| `Goldilocks` | 64 | 10.5/5.43 | 3.56/3.29 | 22.0/20.3 |
| `Goldilocks` | 256 | 18.6/9.84 | 24.3/14.9 | 118/108 |
| `Goldilocks` | 1,024 | 40.0/21.9 | 105/68.0 | 593/529 |
| `Goldilocks` | 4,096 | 125/71.8 | 541/375 | 2,984/2,685 |
| `Goldilocks` | 65,536 | 2,403/1,208 | 11,899/8,386 | 81,967/63,470 |
| `QuadMersenne31` | 64 | 10.9/5.39 | 2.92/2.40 | 24.0/16.4 |
| `QuadMersenne31` | 256 | 20.2/10.2 | 41.9/20.1 | 128/85.5 |
| `QuadMersenne31` | 1,024 | 44.9/23.5 | 176/85.2 | 636/420 |
| `QuadMersenne31` | 4,096 | 143/77.6 | 745/379 | 3,144/2,195 |
| `QuadMersenne31` | 65,536 | 2,681/1,307 | 14,940/7,952 | 84,738/52,514 |

## Weighted evaluation

`MultiplicityPlan::evaluate_into` reuses plan, scratch, and output. For
uniform multiplicity, `P` is the number of distinct points, `s` the
multiplicity, and the input has `D = P·s` coefficients. Plan construction
uses capacity 131,072; scratch is constructed separately.

| Field | P | s | Plan (ms) | Evaluation (µs) |
| --- | ---: | ---: | ---: | ---: |
| `Gf8B` | 64 | 1 | 0.000241/0.000129 | 0.143/0.0700 |
| `Gf8B` | 64 | 4 | 0.606/0.447 | 19.9/9.08 |
| `Gf8B` | 256 | 4 | 0.446/0.267 | 121/65.4 |
| `Gf8B` | 256 | 16 | 0.796/0.459 | 491/259 |
| `Gf16` | 64 | 1 | 0.000236/0.000133 | 0.678/0.447 |
| `Gf16` | 64 | 4 | 1.33/0.916 | 22.2/11.6 |
| `Gf16` | 256 | 4 | 4.26/3.11 | 185/111 |
| `Gf16` | 256 | 16 | 4.45/2.84 | 1,051/592 |
| `Mersenne31` | 64 | 1 | 0.000244/0.000137 | 1.34/0.876 |
| `Mersenne31` | 64 | 4 | 11.0/10.6 | 23.1/17.0 |
| `Mersenne31` | 256 | 4 | 43.3/41.5 | 758/511 |
| `Mersenne31` | 256 | 16 | 165/158 | 7,978/4,202 |
| `Goldilocks` | 64 | 1 | 0.000251/0.000151 | 3.50/3.67 |
| `Goldilocks` | 64 | 4 | 53.1/63.2 | 63.5/66.6 |
| `Goldilocks` | 256 | 4 | 209/246 | 1,513/1,147 |
| `Goldilocks` | 256 | 16 | 793/935 | 9,088/6,650 |
| `QuadMersenne31` | 64 | 1 | 0.000259/0.000131 | 4.89/2.34 |
| `QuadMersenne31` | 64 | 4 | 41.2/40.6 | 82.0/41.2 |
| `QuadMersenne31` | 256 | 4 | 161/159 | 1,884/1,043 |
| `QuadMersenne31` | 256 | 16 | 612/604 | 11,507/6,126 |

Nonuniform weights use 64 distinct points and `D =` total weight;
prepared execution only.

| Field | Repeating `[1, 2, 4, 8]`, W=240 (µs) | 63 unit weights + one weight 64, W=127 (µs) |
| --- | ---: | ---: |
| `Gf8B` | 58.1/30.0 | 24.1/12.4 |
| `Gf16` | 91.1/52.2 | 38.3/22.1 |
| `Mersenne31` | 133/65.4 | 56.9/26.6 |
| `Goldilocks` | 202/171 | 65.3/50.8 |
| `QuadMersenne31` | 238/149 | 80.9/46.1 |

## NTT boundaries

Public automatic products around the shorter-operand NTT thresholds. Prepared
execution reuses scratch and output; allocating multiplication includes
one-shot preparation. All rows are the median of three candidate runs.

| Field | Public path | Operands | Lanes | NTT threshold | Time (µs) |
| --- | --- | --- | ---: | ---: | ---: |
| `Goldilocks` | `multiply_rows_into` | 192 × 192 | 1 | 256 | 20.8/18.4 |
| `Goldilocks` | `multiply_rows_into` | 256 × 256 | 1 | 256 | 23.5/14.8 |
| `Goldilocks` | `multiply_rows_into` | 96 × 96 | 4 | 128 | 27.6/24.6 |
| `Goldilocks` | `multiply_rows_into` | 128 × 128 | 4 | 128 | 25.1/13.6 |
| `Goldilocks` | `multiply_rows_into` | 64 × 64 | 16 | 64 | 21.7/20.1 |
| `Goldilocks` | `Polynomial::multiply` | 256 × 256 | 1 | 512 | 30.8/30.8 |
| `Goldilocks` | `Polynomial::multiply` | 384 × 384 | 1 | 512 | 61.6/56.4 |
| `Goldilocks` | `Polynomial::multiply` | 448 × 448 | 1 | 512 | 80.9/73.8 |
| `Goldilocks` | `Polynomial::multiply` | 512 × 512 | 1 | 512 | 54.1/34.4 |
| `QuadMersenne31` | `multiply_rows_into` | 256 × 256 | 1 | 256 | 42.3/19.9 |
| `QuadMersenne31` | `multiply_rows_into` | 128 × 128 | 4 | 128 | 27.1/12.8 |
| `QuadMersenne31` | `multiply_rows_into` | 64 × 64 | 16 | 64 | 24.0/16.1 |
| `QuadMersenne31` | `Polynomial::multiply` | 1,024 × 1,024 | 1 | 1,024 | 186/90.5 |
| `Mersenne31` | `multiply_rows_into` | 1,024 × 1,024 | 1 | 1,024 | 210/99.7 |
| `Mersenne31` | `multiply_rows_into` | 1,024 × 1,024 | 4 | 1,024 | 348/165 |
| `Mersenne31` | `multiply_rows_into` | 512 × 512 | 16 | 512 | 331/210 |
| `Mersenne31` | `Polynomial::multiply` | 4,096 × 4,096 | 1 | 4,096 | 913/462 |

## Competitors

All competitors are dev-only: `ark-ff`/`ark-poly` 0.6.0,
`lambdaworks-math` 0.13.1, and `winter-math` 0.13.1. Each arm checks
its output before timing.

### Ring operations

Matched **element width, not field**: `poly-ring` uses `Gf64`; the other
libraries use Goldilocks. `-` means no matching API.

| Geometry | Operation | poly-ring (µs) | ark-poly (µs) | lambdaworks (µs) |
| --- | --- | ---: | ---: | ---: |
| 64 × 64 | multiply, automatic | 8.19/4.28 | 8.92/4.21 | 14.8/6.74 |
| 256 × 256 | multiply, automatic | 69.5/39.6 | 53.9/31.0 | 233/101 |
| 1,024 × 1,024 | multiply, automatic | 804/404 | 405/242 | 3,706/1,599 |
| 4,096 × 4,096 | multiply, automatic | 7,270/3,655 | 2,028/1,259 | 59,223/25,548 |
| 512 × 128 | `div_rem` | 107/57.4 | 297/164 | 1,696/885 |
| 400 × 300 | `extended_gcd` | 918/501 | - | 5,504/2,837 |
| degree 4096, 1 point | Horner evaluation | 380/199 | 20.8/12.1 | 30.0/18.3 |
| 64 points | Lagrange interpolation | 221/109 | - | 2,074/964 |

### Multiplication over Goldilocks

Same prime and coefficients across libraries, with exact output agreement.

| Operands | poly-ring (µs) | ark-poly (µs) | lambdaworks (µs) |
| --- | ---: | ---: | ---: |
| 64 × 64 | 3.33/3.32 | 8.91/4.18 | 14.4/6.72 |
| 256 × 256 | 31.1/30.9 | 49.5/27.5 | 220/102 |
| 1,024 × 1,024 | 113/72.6 | 402/241 | 3,489/1,614 |
| 4,096 × 4,096 | 590/395 | 2,069/1,277 | 55,436/25,752 |

### Goldilocks Hasse evaluation

Multiplicity one, with a reused `MultiplicityPlan`, scratch, and output.

| Points | Degree | poly-ring (µs) | ark-poly (µs) | lambdaworks (µs) | winter-math (µs) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 0.398/0.302 | 1.22/0.639 | 1.77/0.991 | 1.21/0.554 |
| 16 | 64 | 1.46/1.12 | 5.14/2.92 | 7.53/4.42 | 5.51/2.88 |
| 16 | 256 | 5.71/4.40 | 20.9/12.1 | 30.2/18.2 | 22.4/12.3 |
| 16 | 1,024 | 22.7/17.5 | 124/77.0 | 121/73.0 | 90.0/49.5 |
| 64 | 16 | 0.954/0.945 | 4.88/2.55 | 7.07/3.95 | 4.80/2.19 |
| 64 | 64 | 3.55/3.66 | 20.6/11.7 | 30.1/17.7 | 22.0/11.5 |
| 64 | 256 | 14.0/14.3 | 126/78.7 | 121/72.7 | 89.6/49.1 |
| 64 | 1,024 | 55.9/58.7 | 631/401 | 485/292 | 360/198 |
| 256 | 16 | 3.65/3.72 | 19.5/10.2 | 28.2/15.8 | 19.2/8.73 |
| 256 | 64 | 13.6/14.4 | 125/78.3 | 120/70.6 | 87.3/45.8 |
| 256 | 256 | 53.8/58.7 | 636/405 | 484/291 | 358/196 |
| 256 | 1,024 | 216/228 | 2,593/1,663 | 1,939/1,167 | 1,440/790 |
| 1,024 | 16 | 15.0/15.2 | 127/77.9 | 113/63.1 | 76.7/34.8 |
| 1,024 | 64 | 54.2/57.7 | 631/404 | 481/283 | 352/183 |
| 1,024 | 256 | 214/230 | 2,593/1,663 | 1,932/1,164 | 1,433/783 |
| 1,024 | 1,024 | 894/942 | 10,405/6,661 | 7,736/4,669 | 5,759/3,192 |

There is no direct weighted Hasse-jet comparator among these libraries.
The following 64-point, degree-64 baselines compose per-order derivatives;
one-shot includes preparation, while prepared execution reuses it. All jets
were checked for exact equality.

| Multiplicity | Form | poly-ring (µs) | ark-poly (µs) | lambdaworks (µs) | winter-math (µs) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2 | one-shot | 9.78/8.50 | 125/64.7 | 121/62.9 | 105/50.1 |
| 4 | one-shot | 16.2/17.2 | 494/248 | 465/224 | 433/199 |
| 8 | one-shot | 31.3/33.7 | 1,815/859 | 1,726/804 | 1,663/754 |
| 16 | one-shot | 59.7/62.4 | 6,110/2,843 | 5,935/2,735 | 5,813/2,636 |
| 2 | prepared | 8.24/8.34 | 61.5/36.8 | 61.2/36.4 | 44.8/23.5 |
| 4 | prepared | 16.0/17.0 | 151/89.9 | 121/71.6 | 88.2/46.7 |
| 8 | prepared | 29.9/34.1 | 321/196 | 234/139 | 171/89.3 |
| 16 | prepared | 57.3/63.4 | 608/376 | 437/259 | 319/166 |

## Reproduction

From the crate root, on each host (with an exclusive benchmark lock and
`ETALE_CORE` set to the isolated core ID):

```sh
export RAYON_NUM_THREADS=1
for run in 1 2 3; do
    printf '%s\n' poly competitors prepared hasse | shuf | while read -r target; do
        taskset -c "$ETALE_CORE" setarch -R cargo bench --all-features --bench "$target" -- \
            --noplot --sample-size 10 --warm-up-time 0.05 \
            --measurement-time 0.1 --save-baseline "public-r${run}"
    done
done
```

For the NTT boundary rows, run three rounds on each host:

```sh
for run in 1 2 3; do
    taskset -c "$ETALE_CORE" setarch -R cargo bench --all-features --bench prepared -- \
        --noplot --sample-size 10 --warm-up-time 0.05 \
        --measurement-time 0.1 --save-baseline "boundary-r${run}" \
        '(prepared_tuning/(goldilocks|quad-mersenne31|mersenne31)/execute/auto|oneshot_tuning/(goldilocks|quad-mersenne31|mersenne31)/dispatch)'
done
```

Values use Criterion's `median.point_estimate` from
`target/criterion/**/<baseline>/estimates.json`, aggregated as specified
above. Criterion extends slow measurement windows. Small cases are timer-
and scheduling-sensitive; construction allocates fresh scratch. Targets
also contain internal tuning cases, whose timings are not published here.
