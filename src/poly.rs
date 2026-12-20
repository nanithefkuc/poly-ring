//! Dense univariate polynomials over `fgf` fields.

#[cfg(feature = "fft")]
pub(crate) mod afft;
mod bivariate;
pub(crate) mod convolution;
mod dense;
mod divide;
mod factor;
mod gcd;
pub(crate) mod karatsuba;
pub(crate) mod monomial;
mod multivariate;
mod quotient;
pub(crate) mod ring;
mod series;

#[cfg(feature = "fft")]
pub(crate) use afft::substitute_y_affine_rows_truncated_into;
#[cfg(feature = "fft")]
pub use afft::{PolynomialProductScratch, ProductStrategy, multiply_batch_truncated_into};
pub use bivariate::{BivariatePolynomial, WeightedTerm};
pub use convolution::{ConvolutionScratch, PolynomialField, multiply_rows_into};
pub use dense::Polynomial;
pub use factor::{DistinctDegreeFactor, IrreducibleFactor, SquareFreeFactor};
pub use gcd::{
    BezoutRelation, EeaScratch, TruncatedEea, TruncatedEeaRight, truncated_eea, truncated_eea_into,
    truncated_eea_right, truncated_eea_right_into,
};
pub use monomial::{MonomialOrder, MultiIndex, Term};
pub use multivariate::SparsePolynomial;
pub use quotient::{ModulusPlan, ModulusScratch};
pub use ring::binomial;
pub(crate) use ring::binomial_odd;
pub use series::series_divide;
