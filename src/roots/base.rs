//! The base-field root result type shared by the search backends.

use alloc::vec::Vec;

/// The roots of a univariate polynomial over its coefficient field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BaseFieldRoots<E> {
    /// The zero polynomial vanishes at every field element.
    All,
    /// A sorted, deduplicated finite root list.
    Finite(Vec<E>),
}

impl<E> BaseFieldRoots<E> {
    /// Borrow the finite root list, or return `None` for the zero polynomial.
    #[must_use]
    pub fn as_slice(&self) -> Option<&[E]> {
        match self {
            Self::All => None,
            Self::Finite(roots) => Some(roots),
        }
    }

    /// Consume the result, returning `None` when every field element is a root.
    #[must_use]
    pub fn into_finite(self) -> Option<Vec<E>> {
        match self {
            Self::All => None,
            Self::Finite(roots) => Some(roots),
        }
    }
}
