// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Python extension `digitopo._core`: NumPy boolean arrays in, NumPy boolean arrays out.

use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Copies an array in C order and checks its dimension.
fn read(mask: &PyReadonlyArrayDyn<'_, bool>) -> PyResult<(Vec<bool>, Vec<usize>)> {
    let shape = mask.shape().to_vec();
    if !(2..=4).contains(&shape.len()) {
        return Err(PyValueError::new_err("expected a 2D, 3D or 4D boolean array"));
    }
    Ok((mask.as_array().iter().copied().collect(), shape))
}

fn write<'py>(py: Python<'py>, data: Vec<bool>, shape: &[usize]) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    PyArray1::from_vec(py, data).reshape(shape)
}

/// Boolean mask of the simple points of `mask`.
#[pyfunction]
fn simple_points<'py>(py: Python<'py>, mask: PyReadonlyArrayDyn<'py, bool>) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let (image, shape) = read(&mask)?;
    let result = py.detach(|| crate::simple_points(&image, &shape));
    write(py, result, &shape)
}

/// Sequential homotopic thinning; points set in `keep` are never removed.
#[pyfunction]
#[pyo3(signature = (mask, keep=None))]
fn thin<'py>(
    py: Python<'py>,
    mask: PyReadonlyArrayDyn<'py, bool>,
    keep: Option<PyReadonlyArrayDyn<'py, bool>>,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let (image, shape) = read(&mask)?;
    let keep = match keep {
        Some(keep) => {
            let (data, keep_shape) = read(&keep)?;
            if keep_shape != shape {
                return Err(PyValueError::new_err("keep must have the shape of mask"));
            }
            Some(data)
        }
        None => None,
    };
    let result = py.detach(|| crate::thin(&image, &shape, keep.as_deref()));
    write(py, result, &shape)
}

/// Euler characteristic of the union of the closed pixels (voxels) of `mask`.
#[pyfunction]
fn euler_characteristic(mask: PyReadonlyArrayDyn<'_, bool>) -> PyResult<i64> {
    let (image, shape) = read(&mask)?;
    Ok(crate::euler_characteristic(&image, &shape))
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(simple_points, module)?)?;
    module.add_function(wrap_pyfunction!(thin, module)?)?;
    module.add_function(wrap_pyfunction!(euler_characteristic, module)?)?;
    Ok(())
}
