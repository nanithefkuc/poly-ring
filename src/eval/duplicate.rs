//! Duplicate-point detection shared by the evaluation and interpolation paths.

use fgf::{Elem, FieldBuffer};

/// Find the first pair of equal points, if any.
pub(crate) fn find_duplicate<F: FieldBuffer>(points: &[Elem<F>]) -> Option<(usize, usize)> {
    for second in 1..points.len() {
        if let Some(first) = points[..second]
            .iter()
            .position(|point| point == &points[second])
        {
            return Some((first, second));
        }
    }
    None
}
