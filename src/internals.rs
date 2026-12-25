//! Unstable implementation details for benchmarks and experiments.
//!
//! This module changes without compatibility guarantees. Stable public APIs do
//! do not depend on it. It carries the measured crossover constants, backend
//! classes, pure strategy selectors, and the evaluation-backend query that are
//! deliberately absent from the stable surface.

#[cfg(feature = "fft")]
pub use crate::cost::product_crossover;
pub use crate::cost::{
    BackendClass, BaseRootBackend, BaseRootCostKey, NTT_ONESHOT_EMBEDDED_CROSSOVER,
    NTT_ONESHOT_PRODUCT_CROSSOVER, NTT_ONESHOT_QM31_CROSSOVER, NTT_PREPARED_BATCH4_CROSSOVER,
    NTT_PREPARED_BATCH16_CROSSOVER, NTT_PREPARED_EMBEDDED_BATCH4_CROSSOVER,
    NTT_PREPARED_EMBEDDED_BATCH16_CROSSOVER, NTT_PREPARED_EMBEDDED_CROSSOVER,
    NTT_PREPARED_PRODUCT_CROSSOVER, NttProductBackend, ProductBackend, ProductCostKey,
    RootLiftingBackend, RootLiftingCostKey, chien_equal_degree_crossover,
    ntt_prepared_product_crossover, ntt_prepared_product_crossover_embedded, select_base_roots,
    select_ntt_product, select_product, select_root_lifting,
};
pub use crate::eval::domain::{EvaluationBackend, evaluation_backend};
pub use crate::eval::multipoint::{MULTIPOINT_EVAL_CROSSOVER, MULTIPOINT_LANE_STEP_CROSSOVER};
pub use crate::eval::newton::NEWTON_INTERPOLATION_CROSSOVER;
#[cfg(feature = "fft")]
pub use crate::poly::afft::substitute_y_affine_rows_truncated_into;
#[cfg(feature = "fft")]
pub use crate::poly::afft::{
    AFFT_BATCH4_CROSSOVER, AFFT_BATCH8_CROSSOVER, AFFT_BATCH16_CROSSOVER,
    AFFT_BATCH16_WIDE_CROSSOVER, AFFT_PRODUCT_CROSSOVER, SCALAR_AFFT_BATCH4_CROSSOVER,
    SCALAR_AFFT_BATCH8_CROSSOVER, SCALAR_AFFT_BATCH16_CROSSOVER, SCALAR_AFFT_PRODUCT_CROSSOVER,
};
pub use crate::poly::convolution::{ProductRoute, multiply_rows_route_into};
pub use crate::poly::karatsuba::{KARATSUBA_CROSSOVER, karatsuba_multiply};
pub use crate::poly::ring::binomial_odd;
#[cfg(feature = "fft")]
pub use crate::roots::lift::DEFAULT_ROTH_RUCKENSTEIN_CROSSOVER;
