// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Python extension `digitopo._core`.
//!
//! The functions are private (leading underscore): the Python package checks
//! the arguments (dtype, dimension, connectivity, shapes) and converts the
//! priority before calling them.

use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::Adjacency;

type Mask<'py> = PyReadonlyArrayDyn<'py, bool>;
type Output<'py, T> = PyResult<Bound<'py, PyArrayDyn<T>>>;

/// Data and shape of an array; C-contiguous arrays (what the package passes)
/// are read without a copy.
fn read<'a>(mask: &'a Mask<'_>) -> (std::borrow::Cow<'a, [bool]>, Vec<usize>) {
    let data = match mask.as_slice() {
        Ok(slice) => std::borrow::Cow::Borrowed(slice),
        Err(_) => std::borrow::Cow::Owned(mask.as_array().iter().copied().collect()),
    };
    (data, mask.shape().to_vec())
}

fn adjacency(shape: &[usize], connectivity: u32) -> PyResult<Adjacency> {
    Adjacency::from_connectivity(shape.len(), connectivity).ok_or_else(|| {
        PyValueError::new_err(format!(
            "connectivity {connectivity} is not defined in {}D",
            shape.len()
        ))
    })
}

fn write<'py, T: numpy::Element>(py: Python<'py>, data: Vec<T>, shape: &[usize]) -> Output<'py, T> {
    PyArray1::from_vec(py, data).reshape(shape)
}

/// Runs `function(image, shape, adjacency)` without the GIL and returns an array.
fn per_point<'py, T: numpy::Element + Send>(
    py: Python<'py>,
    mask: Mask<'py>,
    connectivity: u32,
    function: fn(&[bool], &[usize], Adjacency) -> Vec<T>,
) -> Output<'py, T> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(&shape, connectivity)?;
    let result = py.detach(|| function(&image, &shape, adjacency));
    write(py, result, &shape)
}

#[pyfunction]
fn _simple_points<'py>(py: Python<'py>, mask: Mask<'py>, connectivity: u32) -> Output<'py, bool> {
    per_point(py, mask, connectivity, crate::simple_points)
}

#[pyfunction]
fn _point_types<'py>(py: Python<'py>, mask: Mask<'py>, connectivity: u32) -> Output<'py, u8> {
    per_point(py, mask, connectivity, crate::numbers::point_types)
}

#[pyfunction]
fn _end_points<'py>(py: Python<'py>, mask: Mask<'py>, connectivity: u32) -> Output<'py, bool> {
    per_point(py, mask, connectivity, crate::numbers::end_points)
}

#[pyfunction]
fn _curve_points<'py>(py: Python<'py>, mask: Mask<'py>, connectivity: u32) -> Output<'py, bool> {
    per_point(py, mask, connectivity, crate::numbers::curve_points)
}

#[pyfunction]
fn _junction_points<'py>(py: Python<'py>, mask: Mask<'py>, connectivity: u32) -> Output<'py, bool> {
    per_point(py, mask, connectivity, crate::numbers::junction_points)
}

#[pyfunction]
fn _topological_numbers<'py>(
    py: Python<'py>,
    mask: Mask<'py>,
    connectivity: u32,
) -> PyResult<(Bound<'py, PyArrayDyn<u8>>, Bound<'py, PyArrayDyn<u8>>)> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(&shape, connectivity)?;
    let (t, t_bar) = py.detach(|| crate::numbers::topological_numbers(&image, &shape, adjacency));
    Ok((write(py, t, &shape)?, write(py, t_bar, &shape)?))
}

#[pyfunction]
fn _point_classes_3d<'py>(py: Python<'py>, mask: Mask<'py>) -> Output<'py, u8> {
    let (image, shape) = read(&mask);
    let result = py.detach(|| crate::numbers::point_classes_3d(&image, &shape));
    write(py, result, &shape)
}

#[pyfunction]
fn _euler_characteristic(py: Python<'_>, mask: Mask<'_>, connectivity: u32) -> PyResult<i64> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(&shape, connectivity)?;
    Ok(py.detach(|| crate::euler::euler_characteristic(&image, &shape, adjacency)))
}

#[pyfunction]
fn _topology(py: Python<'_>, mask: Mask<'_>, connectivity: u32) -> PyResult<(i64, i64, i64, i64)> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(&shape, connectivity)?;
    Ok(py.detach(|| crate::euler::topology(&image, &shape, adjacency)))
}

#[pyfunction]
fn _squared_distance<'py>(py: Python<'py>, mask: Mask<'py>) -> Output<'py, i64> {
    let (image, shape) = read(&mask);
    let result = py.detach(|| crate::distance::squared_distance(&image, &shape));
    write(py, result, &shape)
}

type Skeleton = fn(&[bool], &[usize], Adjacency, Option<&[i32]>, Option<&[bool]>) -> Vec<bool>;

fn skeleton<'py>(
    py: Python<'py>,
    function: Skeleton,
    mask: Mask<'py>,
    connectivity: u32,
    priority: Option<PyReadonlyArrayDyn<'py, i32>>,
    inhibit: Option<Mask<'py>>,
) -> Output<'py, bool> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(&shape, connectivity)?;
    let priority = priority.as_ref().map(|p| match p.as_slice() {
        Ok(slice) => std::borrow::Cow::Borrowed(slice),
        Err(_) => std::borrow::Cow::Owned(p.as_array().iter().copied().collect::<Vec<i32>>()),
    });
    let inhibit = inhibit.as_ref().map(|i| read(i).0);
    let result = py.detach(|| {
        function(
            &image,
            &shape,
            adjacency,
            priority.as_deref(),
            inhibit.as_deref(),
        )
    });
    write(py, result, &shape)
}

#[pyfunction]
#[pyo3(signature = (mask, connectivity, priority=None, inhibit=None))]
fn _ultimate_skeleton<'py>(
    py: Python<'py>,
    mask: Mask<'py>,
    connectivity: u32,
    priority: Option<PyReadonlyArrayDyn<'py, i32>>,
    inhibit: Option<Mask<'py>>,
) -> Output<'py, bool> {
    skeleton(
        py,
        crate::skeleton::ultimate_skeleton,
        mask,
        connectivity,
        priority,
        inhibit,
    )
}

#[pyfunction]
#[pyo3(signature = (mask, connectivity, priority=None, inhibit=None))]
fn _curvilinear_skeleton<'py>(
    py: Python<'py>,
    mask: Mask<'py>,
    connectivity: u32,
    priority: Option<PyReadonlyArrayDyn<'py, i32>>,
    inhibit: Option<Mask<'py>>,
) -> Output<'py, bool> {
    skeleton(
        py,
        crate::skeleton::curvilinear_skeleton,
        mask,
        connectivity,
        priority,
        inhibit,
    )
}

fn read_u8<'a>(array: &'a PyReadonlyArrayDyn<'_, u8>) -> (std::borrow::Cow<'a, [u8]>, Vec<usize>) {
    let data = match array.as_slice() {
        Ok(slice) => std::borrow::Cow::Borrowed(slice),
        Err(_) => std::borrow::Cow::Owned(array.as_array().iter().copied().collect()),
    };
    (data, array.shape().to_vec())
}

#[pyfunction]
fn _topological_watershed<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    connectivity: u32,
) -> Output<'py, u8> {
    let (data, shape) = read_u8(&image);
    let result = py.detach(|| crate::watershed::topological_watershed(&data, &shape, connectivity));
    write(py, result, &shape)
}

#[pyfunction]
fn _watershed_lines<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    markers: Mask<'py>,
    connectivity: u32,
) -> Output<'py, bool> {
    let (data, shape) = read_u8(&image);
    let (markers, _) = read(&markers);
    let result =
        py.detach(|| crate::watershed::watershed_lines(&data, &markers, &shape, connectivity));
    write(py, result, &shape)
}

#[pyfunction]
#[pyo3(signature = (mask, kind, symmetric, max_steps, inhibit=None))]
fn _parallel_skeleton<'py>(
    py: Python<'py>,
    mask: Mask<'py>,
    kind: u8,
    symmetric: bool,
    max_steps: i64,
    inhibit: Option<Mask<'py>>,
) -> Output<'py, bool> {
    use crate::skeleton::ParallelShape;
    let (image, shape) = read(&mask);
    let inhibit = inhibit.as_ref().map(|i| read(i).0);
    let kind = match kind {
        0 => ParallelShape::Ultimate,
        1 => ParallelShape::Curvilinear,
        _ => ParallelShape::Surface,
    };
    let steps = (max_steps >= 0).then_some(max_steps as usize);
    let result = py.detach(|| {
        crate::skeleton::parallel_skeleton(
            &image,
            &shape,
            kind,
            symmetric,
            steps,
            inhibit.as_deref(),
        )
    });
    match result {
        Some(result) => write(py, result, &shape),
        None => Err(PyValueError::new_err(
            "this combination of shape and symmetry is not provided",
        )),
    }
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_simple_points, module)?)?;
    module.add_function(wrap_pyfunction!(_topological_numbers, module)?)?;
    module.add_function(wrap_pyfunction!(_point_types, module)?)?;
    module.add_function(wrap_pyfunction!(_point_classes_3d, module)?)?;
    module.add_function(wrap_pyfunction!(_end_points, module)?)?;
    module.add_function(wrap_pyfunction!(_curve_points, module)?)?;
    module.add_function(wrap_pyfunction!(_junction_points, module)?)?;
    module.add_function(wrap_pyfunction!(_euler_characteristic, module)?)?;
    module.add_function(wrap_pyfunction!(_topology, module)?)?;
    module.add_function(wrap_pyfunction!(_squared_distance, module)?)?;
    module.add_function(wrap_pyfunction!(_ultimate_skeleton, module)?)?;
    module.add_function(wrap_pyfunction!(_curvilinear_skeleton, module)?)?;
    module.add_function(wrap_pyfunction!(_topological_watershed, module)?)?;
    module.add_function(wrap_pyfunction!(_watershed_lines, module)?)?;
    module.add_function(wrap_pyfunction!(_parallel_skeleton, module)?)?;
    Ok(())
}
