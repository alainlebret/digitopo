// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Python extension `digitopo._core`.
//!
//! The functions are private (leading underscore): the Python package checks
//! the arguments (dtype, dimension, connectivity, shapes) and converts the
//! priority before calling them.

use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::Adjacency;

type Mask<'py> = PyReadonlyArrayDyn<'py, bool>;
type Output<'py, T> = PyResult<Bound<'py, PyArrayDyn<T>>>;

/// Data (in C order) and shape of an array, copied while the GIL is held.
///
/// The core runs with the GIL released (`py.detach`): reading the caller's
/// buffer there would let another Python thread change it during the call, a
/// data race. The copy costs one byte per point for masks and uint8 images,
/// little against the working memory of the operators. A Fortran-ordered or
/// strided array is read in logical (C) order, never as its raw memory.
fn owned<T: numpy::Element + Copy>(array: &PyReadonlyArrayDyn<'_, T>) -> (Vec<T>, Vec<usize>) {
    let data = match array.as_slice() {
        Ok(slice) if array.is_c_contiguous() => slice.to_vec(),
        _ => array.as_array().iter().copied().collect(),
    };
    (data, array.shape().to_vec())
}

/// Data and shape of a mask (see [`owned`]).
fn read(mask: &Mask<'_>) -> (Vec<bool>, Vec<usize>) {
    owned(mask)
}

fn adjacency(py: Python<'_>, shape: &[usize], connectivity: u32) -> PyResult<Adjacency> {
    Adjacency::from_connectivity(shape.len(), connectivity).ok_or_else(|| {
        raise(
            py,
            crate::Error::Connectivity {
                connectivity,
                dim: shape.len(),
            },
        )
    })
}

fn write<'py, T: numpy::Element>(py: Python<'py>, data: Vec<T>, shape: &[usize]) -> Output<'py, T> {
    PyArray1::from_vec(py, data).reshape(shape)
}

/// A function of the core applied to every point of an image.
type PerPoint<T> = fn(&[bool], &[usize], Adjacency) -> crate::Result<Vec<T>>;

/// Runs `function(image, shape, adjacency)` without the GIL and returns an array.
fn per_point<'py, T: numpy::Element + Send>(
    py: Python<'py>,
    mask: Mask<'py>,
    connectivity: u32,
    function: PerPoint<T>,
) -> Output<'py, T> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(py, &shape, connectivity)?;
    let result = py
        .detach(|| function(&image, &shape, adjacency))
        .map_err(|e| raise(py, e))?;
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

/// (T, T bar) of `_topological_numbers`.
type NumbersPair<'py> = (Bound<'py, PyArrayDyn<u8>>, Bound<'py, PyArrayDyn<u8>>);

#[pyfunction]
fn _topological_numbers<'py>(
    py: Python<'py>,
    mask: Mask<'py>,
    connectivity: u32,
) -> PyResult<NumbersPair<'py>> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(py, &shape, connectivity)?;
    let (t, t_bar) = py
        .detach(|| crate::numbers::topological_numbers(&image, &shape, adjacency))
        .map_err(|e| raise(py, e))?;
    Ok((write(py, t, &shape)?, write(py, t_bar, &shape)?))
}

#[pyfunction]
fn _point_classes_3d<'py>(py: Python<'py>, mask: Mask<'py>) -> Output<'py, u8> {
    let (image, shape) = read(&mask);
    let result = py
        .detach(|| crate::numbers::point_classes_3d(&image, &shape))
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

#[pyfunction]
fn _euler_characteristic(py: Python<'_>, mask: Mask<'_>, connectivity: u32) -> PyResult<i64> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(py, &shape, connectivity)?;
    py.detach(|| crate::euler::euler_characteristic(&image, &shape, adjacency))
        .map_err(|e| raise(py, e))
}

#[pyfunction]
fn _topology(py: Python<'_>, mask: Mask<'_>, connectivity: u32) -> PyResult<(i64, i64, i64, i64)> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(py, &shape, connectivity)?;
    py.detach(|| crate::euler::topology(&image, &shape, adjacency))
        .map_err(|e| raise(py, e))
}

#[pyfunction]
fn _squared_distance<'py>(py: Python<'py>, mask: Mask<'py>) -> Output<'py, i64> {
    let (image, shape) = read(&mask);
    let result = py
        .detach(|| crate::distance::squared_distance(&image, &shape))
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

/// A `digitopo.DigitopoError` (pink26 raises `Pink26Error` in the same cases).
/// `digitopo.DigitopoError` (a ValueError) for an error of the Rust core.
fn raise(py: Python<'_>, error: crate::Error) -> PyErr {
    digitopo_error(py, &error.to_string())
}

fn digitopo_error(py: Python<'_>, message: &str) -> PyErr {
    let error = py
        .import("digitopo._checks")
        .and_then(|module| module.getattr("DigitopoError"))
        .and_then(|class| class.call1((message,)));
    match error {
        Ok(error) => PyErr::from_value(error),
        Err(error) => error,
    }
}

#[pyfunction]
fn _distance_map<'py>(py: Python<'py>, mask: Mask<'py>, kind: u32) -> Output<'py, i32> {
    use crate::distance::DistanceKind;
    let (image, shape) = read(&mask);
    let kind = DistanceKind::from_code(kind)
        .filter(|k| k.accepts(shape.len()))
        .ok_or_else(|| digitopo_error(py, &format!("distance kind {kind} does not apply")))?;
    let result = py
        .detach(|| crate::distance::distance_map(&image, &shape, kind))
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

/// The Python exception of a Pink file error, as pink26's binding raises it:
/// a message that is not UTF-8 gives the UnicodeDecodeError of its decoding.
fn pink_error(py: Python<'_>, error: crate::io::PinkError) -> PyErr {
    use crate::io::ErrorKind;
    let message = match String::from_utf8(error.message) {
        Ok(message) => message,
        Err(bytes) => {
            let decoded = PyBytes::new(py, bytes.as_bytes()).call_method1("decode", ("utf-8",));
            return match decoded {
                Err(error) => error,
                Ok(text) => PyValueError::new_err(text.to_string()),
            };
        }
    };
    match error.kind {
        ErrorKind::InvalidArgument => PyValueError::new_err(message),
        ErrorKind::NoMemory => PyMemoryError::new_err(message),
        ErrorKind::Format | ErrorKind::Unsupported | ErrorKind::Overflow => {
            digitopo_error(py, &message)
        }
    }
}

/// Parses the bytes of a Pink PGM file into a new array.
#[pyfunction]
fn _read_pink_bytes<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyBytes>,
) -> PyResult<Bound<'py, PyAny>> {
    use crate::io::Pixels;
    let bytes = data.as_bytes();
    let image = py
        .detach(|| crate::io::read_pink(bytes))
        .map_err(|error| pink_error(py, error))?;
    let shape = &image.shape;
    Ok(match image.pixels {
        Pixels::U8(values) => write(py, values, shape)?.into_any(),
        Pixels::I32(values) => write(py, values, shape)?.into_any(),
        Pixels::F32(values) => write(py, values, shape)?.into_any(),
        Pixels::F64(values) => write(py, values, shape)?.into_any(),
    })
}

fn pink_bytes<'py, T: numpy::Element + crate::io::Sample + Sync>(
    py: Python<'py>,
    array: &Bound<'py, PyArrayDyn<T>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (values, shape) = owned(&array.readonly());
    let bytes = py
        .detach(|| crate::io::write_pink(&shape, &values))
        .map_err(|error| pink_error(py, error))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Serializes a 2D or 3D array as the bytes of a Pink PGM file.
#[pyfunction]
fn _write_pink_bytes<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    if let Ok(a) = array.cast::<PyArrayDyn<u8>>() {
        pink_bytes(py, a)
    } else if let Ok(a) = array.cast::<PyArrayDyn<i32>>() {
        pink_bytes(py, a)
    } else if let Ok(a) = array.cast::<PyArrayDyn<f32>>() {
        pink_bytes(py, a)
    } else if let Ok(a) = array.cast::<PyArrayDyn<f64>>() {
        pink_bytes(py, a)
    } else {
        Err(PyTypeError::new_err(
            "unsupported dtype: expected uint8, int32, float32 or float64",
        ))
    }
}

type Skeleton =
    fn(&[bool], &[usize], Adjacency, Option<&[i32]>, Option<&[bool]>) -> crate::Result<Vec<bool>>;

fn skeleton<'py>(
    py: Python<'py>,
    function: Skeleton,
    mask: Mask<'py>,
    connectivity: u32,
    priority: Option<PyReadonlyArrayDyn<'py, i32>>,
    inhibit: Option<Mask<'py>>,
) -> Output<'py, bool> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(py, &shape, connectivity)?;
    let priority = priority.as_ref().map(|p| owned(p).0);
    let inhibit = inhibit.as_ref().map(|i| read(i).0);
    let result = py
        .detach(|| {
            function(
                &image,
                &shape,
                adjacency,
                priority.as_deref(),
                inhibit.as_deref(),
            )
        })
        .map_err(|e| raise(py, e))?;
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

/// Data and shape of a uint8 image (see [`owned`]).
fn read_u8(array: &PyReadonlyArrayDyn<'_, u8>) -> (Vec<u8>, Vec<usize>) {
    owned(array)
}

#[pyfunction]
fn _topological_watershed<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    connectivity: u32,
) -> Output<'py, u8> {
    let (data, shape) = read_u8(&image);
    let result = py
        .detach(|| crate::watershed::topological_watershed(&data, &shape, connectivity))
        .map_err(|e| raise(py, e))?;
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
    let result = py
        .detach(|| crate::watershed::watershed_lines(&data, &markers, &shape, connectivity))
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

#[pyfunction]
fn _watershed_basins<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    markers: Mask<'py>,
    connectivity: u32,
) -> Output<'py, u32> {
    let (data, shape) = read_u8(&image);
    let (markers, _) = read(&markers);
    let result = py
        .detach(|| crate::watershed::watershed_basins(&data, &markers, &shape, connectivity))
        .map_err(|e| raise(py, e))?;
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
    let result = py
        .detach(|| {
            crate::skeleton::parallel_skeleton(
                &image,
                &shape,
                kind,
                symmetric,
                steps,
                inhibit.as_deref(),
            )
        })
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

/// A negative `max_steps` runs until stability.
fn steps(max_steps: i64) -> Option<usize> {
    (max_steps >= 0).then_some(max_steps as usize)
}

#[pyfunction]
fn _zhang_wang_thinning<'py>(
    py: Python<'py>,
    mask: Mask<'py>,
    max_steps: i64,
) -> Output<'py, bool> {
    let (image, shape) = read(&mask);
    let result = py
        .detach(|| crate::parallel2d::zhang_wang(&image, &shape, steps(max_steps)))
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

#[pyfunction]
fn _guo_hall_thinning<'py>(
    py: Python<'py>,
    mask: Mask<'py>,
    variant: u8,
    max_steps: i64,
) -> Output<'py, bool> {
    let (image, shape) = read(&mask);
    let result = py
        .detach(|| crate::parallel2d::guo_hall(&image, &shape, variant, steps(max_steps)))
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

type Gray<'py> = PyReadonlyArrayDyn<'py, u8>;

/// Data of an optional uint8 array (the condition image).
fn read_condition(condition: &Option<Gray<'_>>) -> Option<Vec<u8>> {
    condition.as_ref().map(|c| read_u8(c).0)
}

type GraySteps = fn(&[u8], &[usize], u32, Option<&[u8]>, Option<u64>) -> crate::Result<Vec<u8>>;

/// Thinning or thickening; a negative `max_steps` runs until stability.
fn gray_steps<'py>(
    py: Python<'py>,
    function: GraySteps,
    image: Gray<'py>,
    connectivity: u32,
    condition: Option<Gray<'py>>,
    max_steps: i64,
) -> Output<'py, u8> {
    let (data, shape) = read_u8(&image);
    let condition = read_condition(&condition);
    let steps = (max_steps >= 0).then_some(max_steps as u64);
    let result = py
        .detach(|| function(&data, &shape, connectivity, condition.as_deref(), steps))
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

#[pyfunction]
#[pyo3(signature = (image, connectivity, condition, max_steps))]
fn _homotopic_thinning<'py>(
    py: Python<'py>,
    image: Gray<'py>,
    connectivity: u32,
    condition: Option<Gray<'py>>,
    max_steps: i64,
) -> Output<'py, u8> {
    let function = crate::grayscale::homotopic_thinning;
    gray_steps(py, function, image, connectivity, condition, max_steps)
}

#[pyfunction]
#[pyo3(signature = (image, connectivity, condition, max_steps))]
fn _homotopic_thickening<'py>(
    py: Python<'py>,
    image: Gray<'py>,
    connectivity: u32,
    condition: Option<Gray<'py>>,
    max_steps: i64,
) -> Output<'py, u8> {
    let function = crate::grayscale::homotopic_thickening;
    gray_steps(py, function, image, connectivity, condition, max_steps)
}

#[pyfunction]
#[pyo3(signature = (image, connectivity, condition))]
fn _homotopic_kernel<'py>(
    py: Python<'py>,
    image: Gray<'py>,
    connectivity: u32,
    condition: Option<Gray<'py>>,
) -> Output<'py, u8> {
    let (data, shape) = read_u8(&image);
    let condition = read_condition(&condition);
    let result = py
        .detach(|| {
            crate::grayscale::homotopic_kernel(&data, &shape, connectivity, condition.as_deref())
        })
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

#[pyfunction]
#[pyo3(signature = (image, lambda_, condition))]
fn _lambda_kernel<'py>(
    py: Python<'py>,
    image: Gray<'py>,
    lambda_: u8,
    condition: Option<Gray<'py>>,
) -> Output<'py, u8> {
    let (data, shape) = read_u8(&image);
    let condition = read_condition(&condition);
    let result = py
        .detach(|| crate::grayscale::lambda_kernel(&data, &shape, lambda_, condition.as_deref()))
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

#[pyfunction]
fn _watershed_labels<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    labels: PyReadonlyArrayDyn<'py, u32>,
    connectivity: u32,
) -> Output<'py, u32> {
    let (data, shape) = read_u8(&image);
    let (labels, _) = owned(&labels);
    let result = py
        .detach(|| crate::watershed::watershed_labels(&data, &labels, &shape, connectivity))
        .map_err(|e| raise(py, e))?;
    write(py, result, &shape)
}

/// (points, counts per branch, kinds, lengths, labels, components made of
/// junction points only) of `_branches`.
type BranchArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArrayDyn<i32>>,
    u32,
);

/// Branches of a skeleton: (points, counts per branch, kinds, lengths,
/// labels, components made of junction points only).
#[pyfunction]
fn _branches<'py>(
    py: Python<'py>,
    mask: Mask<'py>,
    connectivity: u32,
    spacing: Vec<f64>,
) -> PyResult<BranchArrays<'py>> {
    let (image, shape) = read(&mask);
    let adjacency = adjacency(py, &shape, connectivity)?;
    // The core checks the spacing (one positive value per axis).
    let b = py
        .detach(|| crate::measure::branches(&image, &shape, adjacency, &spacing))
        .map_err(|e| raise(py, e))?;
    let points: Vec<i64> = b.points.iter().map(|&p| p as i64).collect();
    let counts: Vec<i64> = b.offsets.windows(2).map(|w| (w[1] - w[0]) as i64).collect();
    let kinds: Vec<u8> = b.kinds.iter().map(|&k| k as u8).collect();
    Ok((
        PyArray1::from_vec(py, points),
        PyArray1::from_vec(py, counts),
        PyArray1::from_vec(py, kinds),
        PyArray1::from_vec(py, b.lengths),
        write(py, b.labels, &shape)?,
        b.bare_junctions,
    ))
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // The single source of the version is Cargo.toml.
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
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
    module.add_function(wrap_pyfunction!(_distance_map, module)?)?;
    module.add_function(wrap_pyfunction!(_read_pink_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(_write_pink_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(_zhang_wang_thinning, module)?)?;
    module.add_function(wrap_pyfunction!(_guo_hall_thinning, module)?)?;
    module.add_function(wrap_pyfunction!(_ultimate_skeleton, module)?)?;
    module.add_function(wrap_pyfunction!(_curvilinear_skeleton, module)?)?;
    module.add_function(wrap_pyfunction!(_topological_watershed, module)?)?;
    module.add_function(wrap_pyfunction!(_watershed_lines, module)?)?;
    module.add_function(wrap_pyfunction!(_watershed_basins, module)?)?;
    module.add_function(wrap_pyfunction!(_parallel_skeleton, module)?)?;
    module.add_function(wrap_pyfunction!(_branches, module)?)?;
    module.add_function(wrap_pyfunction!(_watershed_labels, module)?)?;
    module.add_function(wrap_pyfunction!(_homotopic_thinning, module)?)?;
    module.add_function(wrap_pyfunction!(_homotopic_thickening, module)?)?;
    module.add_function(wrap_pyfunction!(_homotopic_kernel, module)?)?;
    module.add_function(wrap_pyfunction!(_lambda_kernel, module)?)?;
    Ok(())
}
