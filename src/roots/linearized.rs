//! Standalone solver for 2-linearized and affine polynomials.
//!
//! A 2-linearized polynomial `L(X) = Σ_k a_k X^(2^k)` is GF(2)-linear: its
//! root set is an affine GF(2)-subspace of the field, found directly by
//! solving the associated linear system instead of scanning or splitting.
//! The solver evaluates `L` on the coordinate basis `from_index(1 << i)`,
//! reads each image's GF(2) coordinates straight off its presentation index
//! (`to_index`), and solves the resulting system with [`gfm::bits::Ple`]:
//! one decomposition yields a particular solution and a right-kernel basis,
//! whose affine span is the root set.

use alloc::vec::Vec;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::bits::{BitMatrix, Ple, PleScratch, SolveScratch};

use crate::error::{ConfigError, RootError};
use crate::poly::Polynomial;

/// Return every root of the affine 2-linearized polynomial
/// `L(X) + affine`, where `L` is given in ordinary polynomial form with
/// nonzero coefficients only at power-of-two degrees and a zero constant
/// term.
///
/// The roots are returned in the canonical element-index order
/// ([`fgf::FieldElem::to_index`]) — the same frozen order the Chien and
/// equal-degree backends produce, and
/// the solver agrees with [`super::chien::chien_roots`] on every affine
/// input.
///
/// The root set is an affine GF(2)-subspace of dimension at most
/// `log2(|F|)`. When `L` is the zero polynomial and `affine` is zero, every
/// field element is a root and the full finite list is returned — the
/// solver is intended for the small fields and short linearized degrees the
/// decoders use, so callers over wide fields keep the linearized degree
/// small.
///
/// # Errors
///
/// Returns [`RootError::NotLinearized`] when a coefficient sits at degree
/// zero or at a non-power-of-two degree, and [`RootError`] when storage
/// cannot be reserved.
///
/// # Panics
///
/// Panics when an internally constructed presentation index is not below the
/// field order, which the coordinate basis and the solved system structure
/// make unreachable for a validated binary field.
pub fn linearized_roots<F: BinaryField + FieldBuffer>(
    linearized: &Polynomial<F>,
    affine: Elem<F>,
) -> Result<Vec<Elem<F>>, RootError> {
    let extension_degree = F::DEGREE as usize;
    for degree in 0..linearized.coefficient_count() {
        if !linearized.coefficient(degree).is_zero() && !degree.is_power_of_two() {
            return Err(RootError::NotLinearized { degree });
        }
    }
    if linearized.is_zero() {
        if affine.is_zero() {
            return enumerate_field::<F>();
        }
        return Ok(Vec::new());
    }

    let basis = coordinate_basis::<F>(extension_degree);
    let matrix = system_matrix(linearized, &basis, extension_degree)?;
    let rhs = affine_rhs(affine, extension_degree)?;
    let mut solution =
        BitMatrix::zeros(extension_degree, 1).map_err(|_| ConfigError::GeometryOverflow {
            context: "linearized solution",
        })?;
    let mut decomposition_scratch = PleScratch::new();
    let decomposition = Ple::decompose(matrix, &mut decomposition_scratch);
    let mut solve_scratch = SolveScratch::new();
    // An inconsistent system means the affine constant lies outside the
    // image of L: the equation has no solution and the root set is empty.
    if decomposition
        .solve_into(&rhs, &mut solution, &mut solve_scratch)
        .is_err()
    {
        return Ok(Vec::new());
    }
    let particular = particular_solution(&solution, extension_degree);
    let kernel = kernel_vectors(&decomposition, extension_degree)?;

    // Enumerate the affine root space particular ⊕ ker(L).
    let combination_count = 1_usize << kernel.len();
    let mut roots = Vec::new();
    roots.try_reserve_exact(combination_count).map_err(|_| {
        RootError::from(ConfigError::AllocationFailed {
            context: "linearized roots",
            elements: combination_count,
            element_size: core::mem::size_of::<Elem<F>>(),
        })
    })?;
    for ordinal in 0..combination_count {
        let mut solution = particular;
        let mut digits = ordinal;
        for &basis_vector in &kernel {
            if digits & 1 != 0 {
                solution ^= basis_vector;
            }
            digits >>= 1;
        }
        // The solution mask reads directly as the presentation index of the
        // root in the coordinate basis.
        roots.push(Elem::<F>::from_index(solution).expect("solution bits below the field order"));
    }

    roots.sort_by_key(|root| root.to_index());
    roots.dedup();
    Ok(roots)
}

/// The coordinate basis of GF(2^degree) over GF(2): the element whose
/// presentation index is `1 << i` carries coordinate `i` alone, so the
/// coordinates of any element in this basis are exactly the bits of its
/// `to_index`.
fn coordinate_basis<F: FieldBuffer>(degree: usize) -> Vec<Elem<F>> {
    (0..degree)
        .map(|index| {
            Elem::<F>::from_index(1_u128 << index)
                .expect("coordinate-basis index below the field order")
        })
        .collect()
}

/// The GF(2) system whose column `j` is the coordinate vector of
/// `L(basis[j])`, laid out row-major in `gfm::bits` bit order: element `c`
/// of a row is bit `c % 8` of byte `c / 8`.
fn system_matrix<F: FieldBuffer>(
    linearized: &Polynomial<F>,
    basis: &[Elem<F>],
    degree: usize,
) -> Result<BitMatrix, ConfigError> {
    let row_bytes = degree.div_ceil(8);
    let mut data = Vec::new();
    data.try_reserve_exact(degree * row_bytes)
        .map_err(|_| ConfigError::AllocationFailed {
            context: "linearized system matrix",
            elements: degree * row_bytes,
            element_size: 1,
        })?;
    data.resize(degree * row_bytes, 0);
    for (column, &basis_element) in basis.iter().enumerate() {
        let image = evaluate_linearized(linearized, basis_element).to_index();
        for row in 0..degree {
            if (image >> row) & 1 != 0 {
                data[row * row_bytes + column / 8] |= 1 << (column % 8);
            }
        }
    }
    BitMatrix::from_rows(degree, degree, &data).map_err(|_| ConfigError::GeometryOverflow {
        context: "linearized system matrix",
    })
}

/// The affine constant as a one-column right-hand side.
fn affine_rhs<F: FieldBuffer>(affine: Elem<F>, degree: usize) -> Result<BitMatrix, ConfigError> {
    let coordinates = affine.to_index();
    let mut data = Vec::new();
    data.try_reserve_exact(degree)
        .map_err(|_| ConfigError::AllocationFailed {
            context: "linearized right-hand side",
            elements: degree,
            element_size: 1,
        })?;
    for row in 0..degree {
        data.push(((coordinates >> row) & 1) as u8);
    }
    BitMatrix::from_rows(degree, 1, &data).map_err(|_| ConfigError::GeometryOverflow {
        context: "linearized right-hand side",
    })
}

/// The solver's one-column output as a presentation-index bitmask.
fn particular_solution(solution: &BitMatrix, degree: usize) -> u128 {
    let mut vector = 0_u128;
    for row in 0..degree {
        if solution.get(row, 0) {
            vector |= 1_u128 << row;
        }
    }
    vector
}

/// The right-kernel basis as presentation-index bitmasks, one per output
/// column of `right_kernel_into`.
fn kernel_vectors(decomposition: &Ple, degree: usize) -> Result<Vec<u128>, ConfigError> {
    let dimension = degree - decomposition.rank();
    let mut kernel: Vec<u128> = Vec::new();
    kernel
        .try_reserve_exact(dimension)
        .map_err(|_| ConfigError::AllocationFailed {
            context: "linearized kernel basis",
            elements: dimension,
            element_size: core::mem::size_of::<u128>(),
        })?;
    if dimension != 0 {
        let mut matrix =
            BitMatrix::zeros(degree, dimension).map_err(|_| ConfigError::GeometryOverflow {
                context: "linearized kernel basis",
            })?;
        decomposition.right_kernel_into(&mut matrix);
        for column in 0..dimension {
            let mut vector = 0_u128;
            for row in 0..degree {
                if matrix.get(row, column) {
                    vector |= 1_u128 << row;
                }
            }
            kernel.push(vector);
        }
    }
    Ok(kernel)
}

/// Every field element in canonical key order.
fn enumerate_field<F: FieldBuffer>() -> Result<Vec<Elem<F>>, RootError> {
    let order = usize::try_from(F::ORDER).map_err(|_| {
        RootError::from(ConfigError::GeometryOverflow {
            context: "linearized roots of the zero polynomial",
        })
    })?;
    let mut all = Vec::new();
    all.try_reserve_exact(order).map_err(|_| {
        RootError::from(ConfigError::AllocationFailed {
            context: "linearized roots of the zero polynomial",
            elements: order,
            element_size: core::mem::size_of::<Elem<F>>(),
        })
    })?;
    for key in 0..F::ORDER {
        all.push(Elem::<F>::from_index(key).expect("enumerated index below the field order"));
    }
    Ok(all)
}

/// Evaluate `L(point)` for a 2-linearized polynomial.
fn evaluate_linearized<F: FieldBuffer>(linearized: &Polynomial<F>, point: Elem<F>) -> Elem<F> {
    let mut value = Elem::<F>::ZERO;
    let mut power = point;
    let mut degree = 1_usize;
    while degree < linearized.coefficient_count() {
        let coefficient = linearized.coefficient(degree);
        if !coefficient.is_zero() {
            value = value.add(coefficient.mul(power));
        }
        power = power.square();
        degree *= 2;
    }
    value
}
