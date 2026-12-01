//! Polynomial roots: binary Chien search, factorization-backed base-field
//! extraction, linearized solving, and power-series lifting.

mod base;
mod chien;
pub(crate) mod equal_degree;
pub(crate) mod lift;
mod linearized;

pub use base::BaseFieldRoots;
pub use chien::{ChienScratch, chien_roots, chien_roots_into};
pub use equal_degree::{BinaryRootScratch, base_field_roots, binary_field_roots_into};
#[cfg(feature = "fft")]
pub use lift::{
    AffineRootFamily, AlekhnovichLimits, AlekhnovichScratch, alekhnovich_roots,
    alekhnovich_roots_into,
};
pub use lift::{
    RothRuckensteinLimits, RothRuckensteinScratch, roth_ruckenstein_roots,
    roth_ruckenstein_roots_into,
};
pub use linearized::linearized_roots;
