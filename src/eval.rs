//! Evaluation, interpolation, and the point-set domain abstraction.

pub(crate) mod domain;
mod duplicate;
mod hermite;
mod lane;
mod multiplicity;
pub(crate) mod multipoint;
pub(crate) mod newton;
mod remainder;
#[cfg(feature = "fft")]
mod transform;
pub(crate) mod tree;

pub use domain::{DomainScratch, EvaluationDomain};
pub use hermite::HermitePlan;
pub use multiplicity::{MultiplicityPlan, MultiplicityScratch};
pub use multipoint::{
    MultipointScratch, evaluate_multipoint, evaluate_multipoint_into, interpolate_lagrange,
};
pub use newton::{
    NewtonBasis, NewtonScratch, interpolate_newton, interpolate_newton_into,
    interpolate_newton_scratch,
};
pub use remainder::{RemainderScratch, RemainderTree};
#[cfg(feature = "fft")]
pub use transform::{
    TransformScratch, evaluate_coset_into, evaluate_subspace, evaluate_subspace_into,
    interpolate_subspace, interpolate_subspace_into,
};
