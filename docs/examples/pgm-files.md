# Pink PGM files

Pink and pink26 store images in an extension of the PGM format, for 2D and
3D images of `uint8`, `int32`, `float32` or `float64` pixels.
`digitopo.io.read` and `digitopo.io.write` read and write these files as
NumPy arrays. The parsing and the encoding are done in Rust. `read`
accepts the files that pink26 accepts and gives the same arrays; `write`
writes the same bytes as pink26.

Arrays use the NumPy axis order: a 2D image is `(rows, columns)`, a 3D
image is `(depth, rows, columns)`.

| dtype of the array | Format written | Read back as |
| :--- | :--- | :--- |
| `uint8` | P5 | `uint8` |
| `bool` | P5, `False` as 0 and `True` as 255 | `uint8` |
| `int32` | P8 | `int32` |
| `float32` | P9 | `float32` |
| `float64` | PC | `float64` |

`read` also accepts the other formats of pink26 (P2, P7, PB, PA, PD); see
[Design of the API](../API.md).

The code below is taken from
[`docs/examples/scripts/pgm_files.py`](scripts/pgm_files.py), which makes
the figure. The whole script is at the end of the page.

## Writing and reading

```python
--8<-- "docs/examples/scripts/pgm_files.py:write"
```

```text
shape.pgm     bool     -> P5 -> uint8    shape (48, 64), size 3085 bytes
skeleton.pgm  uint8    -> P5 -> uint8    shape (48, 64), size 3085 bytes
distance.pgm  int32    -> P8 -> int32    shape (48, 64), size 12308 bytes
volume.pgm    float32  -> P9 -> float32  shape (4, 5, 6), size 491 bytes
```

The files start with a short text header, followed by the raw pixels,
little-endian: for `shape.pgm`, the 13 bytes `P5`, `64 48` (columns,
rows), `255`, each on its own line, then 48 x 64 bytes. A 3D header gives
the columns, the rows and the depth, in this order.

## Checking the round trip

```python
--8<-- "docs/examples/scripts/pgm_files.py:check"
```

```text
bool values read back: [0, 255]
int32 identical: True
float32 identical: True
```

A `bool` image comes back as `uint8` with the values 0 and 255; convert it
with `image != 0` if needed. The other dtypes come back unchanged.

![Three images read back from PGM files: a shape (uint8, 0 and 255), its skeleton (uint8, 0 and 1) and its distance map (int32)](../figures/pgm-files.png)

!!! note "Errors"
    `read` raises `FileNotFoundError` (an `OSError`) when the file does not
    exist, and `DigitopoError` when the content is malformed, truncated or
    unsupported (for example 16-bit pixels). `write` raises `TypeError` for
    an unsupported dtype and `ValueError` for an array that is not 2D or
    3D.

??? note "The whole script"

    ```python
    --8<-- "docs/examples/scripts/pgm_files.py"
    ```
