# `poly-ring` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root and
owns zero `unsafe`: architecture-specific kernels live upstream in `fgf`, `gfm`,
and `butterfly-fft`. The attribute covers `src/` and its in-module tests; `benches/`
contains no `unsafe` either.

The sole surviving `unsafe` residue in the repository is the trait-mandated
`GlobalAlloc` surface of test-only allocators used to prove steady-state
zero-allocation guarantees and fallible-reservation (`try_reserve`) error
handling. Every test allocator forwards unchanged pointers and layouts to
`std::alloc::System`, uses thread-local gating so sibling tests are unaffected,
and never refuses while unwinding so assertion failures remain visible. Any new
`unsafe` requires a per-item `#[allow(unsafe_code)]`, an adjacent `SINCE–THUS`
safety proof, and an entry here.

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`, `tests/remainder.rs`: `CountingAllocator` (`GlobalAlloc`) | Test-only allocation counters proving steady-state zero allocation for `*_into` and scratch-owning paths. Unchanged pointers and layouts forward to `std::alloc::System`; only the gated thread increments the counter; null results are not counted. |
| `tests/behavior/alloc_resistance.rs`, `tests/bivariate_coverage.rs`, `tests/equal_degree_edges2.rs`, `tests/eval_error_coverage.rs`, `tests/eval_instantiations.rs`, `tests/factor_coverage.rs`, `tests/lift_edges2.rs`: `FailingAllocator` (`GlobalAlloc`) | Test-only refusal gates for fallible-reservation paths. Refuse only when the thread-local gate triggers and never while unwinding; otherwise forward unchanged to `std::alloc::System`. |
| `tests/factor_instantiations.rs`: `GatedAllocator`, `tests/afft_routes_extra.rs` & `tests/bivariate_extra.rs`: `Gate`, `tests/convolution_coverage.rs`: `SmallAllocationFloor` (`GlobalAlloc`) | Test-only size/count refusal gates for targeted `try_reserve` failure branches. Forward unchanged to `std::alloc::System` outside the active thread-local refusal gate and never refuse while unwinding. |

`MIRI` is empty: the library owns no `unsafe`, so `just validate miri` reports
and skips.
