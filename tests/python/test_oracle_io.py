# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Comparison of digitopo.io with pink26: same bytes written, same arrays read,
same errors on malformed files. Skipped without pink26.

The parsers are compared on the bytes of the files through the private
bindings (``_read_pink_bytes``, ``_write_pink_bytes``) of both libraries,
and through the public functions on files of a temporary directory.
"""

import sys

import numpy as np
import pytest

import digitopo
from digitopo import _core, io

pink26 = pytest.importorskip("pink26")

DTYPES = [np.uint8, np.int32, np.float32, np.float64]
SHAPES = [(1, 1), (1, 7), (6, 1), (5, 9), (1, 1, 1), (3, 4, 5), (2, 1, 6)]


def sample(dtype, shape, seed=0):
    """Values that use every byte: extremes, signs, NaN and infinities for reals."""
    rng = np.random.default_rng(seed)
    if dtype == np.uint8:
        return rng.integers(0, 256, shape).astype(np.uint8)
    if dtype == np.int32:
        values = rng.integers(-(2**31), 2**31, shape, dtype=np.int64).astype(np.int32)
        values.flat[: min(values.size, 3)] = [-(2**31), 2**31 - 1, 0][: min(values.size, 3)]
        return values
    values = (rng.standard_normal(shape) * 10.0 ** rng.integers(-30, 30, shape)).astype(dtype)
    special = np.array([np.nan, -np.inf, np.inf, -0.0], dtype=dtype)
    values.flat[: min(values.size, 4)] = special[: min(values.size, 4)]
    return values


def outcome(read, data):
    try:
        array = read(data)
    except (pink26.Pink26Error, digitopo.DigitopoError) as error:
        return ("DigitopoError", str(error))
    except Exception as error:  # noqa: BLE001 - the type is what is compared
        return (type(error).__name__, str(error))
    return ("array", array.dtype.str, array.shape, array.tobytes())


def same_read(data):
    """Both readers give the same array (bit for bit) or the same error."""
    expected = outcome(pink26._core._read_pink_bytes, data)
    assert outcome(_core._read_pink_bytes, data) == expected, data[:200]
    return expected


# ---- Writing ---------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_write_gives_the_bytes_of_pink26(tmp_path, dtype, shape):
    image = sample(dtype, shape)
    ours, theirs = tmp_path / "ours.pgm", tmp_path / "theirs.pgm"
    io.write(ours, image)
    pink26.io.write(str(theirs), image)
    assert ours.read_bytes() == theirs.read_bytes()
    assert _core._write_pink_bytes(image) == pink26._core._write_pink_bytes(image)


@pytest.mark.parametrize("dtype", DTYPES)
def test_round_trips_both_ways(tmp_path, dtype):
    for shape in SHAPES:
        image = sample(dtype, shape, seed=len(shape))
        path = tmp_path / "image.pgm"
        io.write(path, image)
        by_pink26 = pink26.io.read(str(path))
        pink26.io.write(str(path), image)
        by_digitopo = io.read(path)
        for array in (by_pink26, by_digitopo):
            assert array.dtype == image.dtype and array.shape == image.shape
            assert array.tobytes() == image.tobytes()  # NaN and -0.0 included


def test_bool_and_non_contiguous_arrays(tmp_path):
    base = sample(np.float64, (6, 8, 10), seed=3)
    mask = base > 0
    cases = [
        mask,
        mask[:, ::2, :],
        mask[0].T,
        base[:, ::-1, 1::3],
        np.asfortranarray(base),
        sample(np.int32, (9, 12))[::2, ::3],
        sample(np.uint8, (9, 12)).T,
    ]
    readonly = sample(np.float32, (4, 5))
    readonly.flags.writeable = False
    cases.append(readonly)
    for image in cases:
        ours, theirs = tmp_path / "ours.pgm", tmp_path / "theirs.pgm"
        io.write(ours, image)
        pink26.io.write(str(theirs), image)
        assert ours.read_bytes() == theirs.read_bytes()
    io.write(tmp_path / "mask.pgm", mask)
    read = io.read(tmp_path / "mask.pgm")
    assert read.dtype == np.uint8 and set(np.unique(read)) <= {0, 255}
    np.testing.assert_array_equal(read == 255, mask)


def write_outcome(write, path, image):
    try:
        write(path, image)
    except (pink26.Pink26Error, digitopo.DigitopoError) as error:
        return ("DigitopoError", str(error))
    except Exception as error:  # noqa: BLE001
        return (type(error).__name__, str(error))
    return ("written", path.read_bytes())


@pytest.mark.parametrize(
    "image",
    [
        np.zeros(5, dtype=np.uint8),
        np.zeros((2, 2, 2, 2), dtype=np.uint8),
        np.uint8(3),
        np.zeros((3, 3), dtype=np.int64),
        np.zeros((3, 3), dtype=np.int16),
        np.zeros((3, 3), dtype=np.uint32),
        np.zeros((3, 3), dtype=np.float16),
        np.zeros((3, 3), dtype=np.complex128),
        np.zeros((3, 3), dtype=">i4"),
        np.zeros((3, 3), dtype=">f8"),
        np.zeros((3, 3), dtype=object),
        [[1, 2], [3, 4]],
        np.zeros((0, 3), dtype=np.uint8),
        np.zeros((3, 0), dtype=np.float32),
        np.zeros((2, 3, 0), dtype=np.int32),
        np.zeros((0, 4), dtype=bool),
    ],
)
def test_write_errors_match_pink26(tmp_path, image):
    expected = write_outcome(lambda p, a: pink26.io.write(str(p), a), tmp_path / "a.pgm", image)
    assert expected[0] != "written"
    assert write_outcome(io.write, tmp_path / "b.pgm", image) == expected


def test_missing_file_and_directory(tmp_path):
    for read in (io.read, lambda p: pink26.io.read(str(p))):
        with pytest.raises(FileNotFoundError):
            read(tmp_path / "missing.pgm")
        with pytest.raises(OSError):
            read(tmp_path)
    with pytest.raises(OSError):
        io.write(tmp_path / "missing" / "image.pgm", np.zeros((2, 2), dtype=np.uint8))


# ---- Reading valid files ----------------------------------------------------


def ascii_file(magic, shape, words, max_value=b"255", separator=b" "):
    dims = b" ".join(str(n).encode() for n in reversed(shape))
    return magic + b"\n" + dims + b"\n" + max_value + b"\n" + separator.join(words) + b"\n"


def valid_files():
    """Files that pink26 reads, in every format and with header variations."""
    for dtype in DTYPES:
        for shape in SHAPES:
            yield pink26._core._write_pink_bytes(sample(dtype, shape))
    raw = pink26._core._write_pink_bytes(sample(np.uint8, (3, 4)))
    header, data = raw[: raw.index(b"255\n") + 4], raw[raw.index(b"255\n") + 4 :]
    yield b"P7" + raw[2:]  # Pink's old magic for 3D bytes
    yield b"P5\n#xdim 0.5\n#ydim 2\n#zdim -1\n# a comment\n4 3\n255\n" + data
    yield b"P5\r\n4 3\r\n255\r\n" + data
    yield b"  P5 \t\n \v4\t 3 \f\n 255 \n" + data
    yield header + data + b"trailing bytes"
    yield b"P5\n4 3 1\n255\n" + data  # a 3D image of one plane
    yield b"P5\n4 3\n+255\n" + data
    yield b"P5\n+4 0003\n255\n" + data
    yield b"P5\x00junk\n4 3\n255\n" + data  # NUL: the line ends for C
    yield b"P5\n4 3\x00 7 7\n255\n" + data
    yield b"P8\n2 1\nanything\n" + b"\x01\x00\x00\x80\xff\xff\xff\xff"
    yield b"P9\n1 1\n\n" + b"\x00\x00\xc0\x7f"
    rng = np.random.default_rng(5)
    values = rng.integers(0, 256, 12)
    yield ascii_file(b"P2", (3, 4), [str(v).encode() for v in values])
    yield ascii_file(b"P2", (3, 4), [str(v % 8).encode() for v in values], max_value=b"7")
    yield ascii_file(b"P2", (2, 2), [b"+1", b"-0", b"007", b"1\x00junk"], separator=b"\t\n\r ")
    yield ascii_file(b"P2", (1, 2), [b"1", b"2", b"3", b"extra"])
    yield ascii_file(b"PB", (2, 3), [b"-2147483648", b"2147483647", b"0", b"-1", b"+5", b"12"])
    yield ascii_file(b"PB", (1, 1), [b"7"]).rstrip(b"\n")  # no final newline
    reals = [b"1.5", b"-0", b"1e-300", b"1e300", b"-.5E+3", b"7.", b"0x1.8p1", b"0X.8P-2",
             b"inf", b"-Infinity", b"nan", b"-NaN", b"nan()", b"nan(0x123)", b"nan(42)",
             b"nan(017)", b"1e-400", b"3.4028235677973366e38", b"1.401298464324817e-45",
             b"0x1p-149", b"0x1.fffffep127", b"0x1.ffffffp127", b"2.5e-324", b"0x1p-1075",
             b"0x1.0000000000001p-1075", b"0x1.fffffffffffff8p1023", b"0x" + b"f" * 60,
             b"9" * 62, b"0." + b"0" * 50 + b"1", b"0x" + b"0" * 40 + b"1p0"]
    for magic in (b"PA", b"PD"):
        yield ascii_file(magic, (1, len(reals)), reals)


def test_valid_files_give_the_arrays_of_pink26(tmp_path):
    count = 0
    for data in valid_files():
        result = same_read(data)
        assert result[0] == "array", (data[:80], result)
        count += 1
    path = tmp_path / "image.pgm"
    for data in list(valid_files())[:12]:
        path.write_bytes(data)
        np.testing.assert_array_equal(io.read(path), pink26.io.read(str(path)))
    assert count > 40


# ---- Reading malformed files -------------------------------------------------

MALFORMED = [
    b"",
    b"\n",
    b"P5",
    b"P5\n",
    b"P5\n2 2",
    b"P5\n2 2\n",
    b"P5\n2 2\n255",
    b"P5\n2 2\n255\n",
    b"P5\n2 2\n255\nabc",
    b"P\n2 2\n255\nabcd",
    b"P55\n2 2\n255\nabcd",
    b"p5\n2 2\n255\nabcd",
    b"X5\n2 2\n255\nabcd",
    b"P6\n2 2\n255\nabcd",
    b"P1\n2 2\n1\n0 1 0 1\n",
    b"P5 junk\n2 2\n255\nabcd",
    b"P5\n\n2 2\n255\nabcd",
    b"P5\n2\n255\nabcd",
    b"P5\n2 2 2 2\n255\nabcdabcdabcdabcd",
    b"P5\n2 x\n255\nabcd",
    b"P5\n2 0\n255\nabcd",
    b"P5\n2 -2\n255\nabcd",
    b"P5\n2 2.0\n255\nabcd",
    b"P5\n2 0x2\n255\nabcd",
    b"P5\n2 99999999999999999999\n255\n",
    b"P5\n9223372036854775807 2\n255\n",
    b"P8\n4611686018427387904 1\n0\n",
    b"P5\n3037000500 3037000500\n255\n",
    b"P5\n2 2\n256\nabcd",
    b"P5\n2 2\n65535\nabcdefgh",
    b"P5\n2 2\n0\nabcd",
    b"P5\n2 2\n-1\nabcd",
    b"P5\n2 2\n\nabcd",
    b"P5\n2 2\n255 255\nabcd",
    b"P5\n2 2\nx\nabcd",
    b"P8\n2 2\n0\nabcdabcdabcdabc",
    b"PC\n1 1\n0\nabcdefg",
    b"P2\n2 2\n255\n1 2 3\n",
    b"P2\n2 2\n255\n1 2 3 256\n",
    b"P2\n2 2\n7\n1 2 3 8\n",
    b"P2\n2 2\n255\n1 2 3 -1\n",
    b"P2\n2 2\n255\n1 2 3 4.0\n",
    b"P2\n2 1\n255\n\x00 2\n",
    b"P2\n4 1\n255\n1 2\n",
    b"PB\n2 1\n0\n2147483648 0\n",
    b"PB\n2 1\n0\n0 -2147483649\n",
    b"PB\n1 1\n0\n99999999999999999999\n",
    b"PB\n1 1\n0\n" + b"1" * 63 + b"\n",
    b"PB\n1 1\n0\n" + b"0" * 62 + b"1\n",
    b"PB\n1 1\n0\n" + b"0" * 63 + b"1\n",
    b"PD\n1 1\n0\n1e\n",
    b"PD\n1 1\n0\n.e1\n",
    b"PD\n1 1\n0\n0x\n",
    b"PD\n1 1\n0\n0x.p1\n",
    b"PD\n1 1\n0\n0x1p\n",
    b"PD\n1 1\n0\ninfinit\n",
    b"PD\n1 1\n0\nnan(\n",
    b"PD\n1 1\n0\nnan(1))\n",
    b"PD\n1 1\n0\nnan(1)x\n",
    b"PD\n1 1\n0\n1,5\n",
    b"PA\n2 1\n0\n1.0 one\n",
    b"P5\n" + b" " * 4097 + b"2 2\n255\nabcd",
    b"P5\n" + b"#" * 4096 + b"\n2 2\n255\nabcd",
    b"P5\n" + b"#" * 4097 + b"\n2 2\n255\nabcd",
    b"\xff\xfe\n2 2\n255\nabcd",
    b"P5\n2 \xe9\n255\nabcd",
    b"P2\n1 1\n255\n\xff\n",
    b"P\xc3\xa9\n2 2\n255\nabcd",
    b"0123456789abcdefghij\n",
]


@pytest.mark.parametrize("data", MALFORMED)
def test_malformed_files_raise_the_errors_of_pink26(data):
    expected = same_read(data)
    if data not in (b"P5\n" + b"#" * 4096 + b"\n2 2\n255\nabcd", b"PB\n1 1\n0\n" + b"0" * 62 + b"1\n"):
        assert expected[0] != "array", data


def test_malformed_files_through_read(tmp_path):
    path = tmp_path / "bad.pgm"
    for data in MALFORMED[:20]:
        path.write_bytes(data)
        expected = outcome(lambda p: pink26.io.read(str(p)), path)
        assert outcome(io.read, path) == expected


def test_every_truncation_of_valid_files():
    for data in list(valid_files())[::3]:
        for end in range(len(data) + 1):
            same_read(data[:end])


def test_random_corruptions():
    rng = np.random.default_rng(2026)
    interesting = list(b" \t\n\r\v\f\x00#+-.0123456789eEpPxXinfa()PBCD5789\xff")
    files = list(valid_files())
    for trial in range(4000):
        data = bytearray(files[trial % len(files)][:120])
        for _ in range(rng.integers(1, 4)):
            position = int(rng.integers(0, len(data)))
            if rng.random() < 0.8:
                data[position] = interesting[int(rng.integers(0, len(interesting)))]
            else:
                data[position] = int(rng.integers(0, 256))
        same_read(bytes(data))


def random_real_word(rng):
    """Words near the grammar of strtod: valid and invalid numbers."""
    pieces = [b"", b"+", b"-"]
    word = pieces[rng.integers(0, 3)]
    form = rng.integers(0, 6)
    digits = lambda alphabet, n: bytes(alphabet[rng.integers(0, len(alphabet))] for _ in range(n))  # noqa: E731
    if form <= 2:
        word += digits(b"0123456789", rng.integers(0, 25))
        if rng.random() < 0.6:
            word += b"." + digits(b"0123456789", rng.integers(0, 25))
        if rng.random() < 0.5:
            word += b"eE"[rng.integers(0, 2):][:1] + pieces[rng.integers(0, 3)]
            word += digits(b"0123456789", rng.integers(0, 4))
    elif form == 3:
        word += b"0" + b"xX"[rng.integers(0, 2):][:1] + digits(b"0123456789abcdefABCDEF", rng.integers(0, 20))
        if rng.random() < 0.5:
            word += b"." + digits(b"0123456789abcdef", rng.integers(0, 16))
        if rng.random() < 0.7:
            word += b"pP"[rng.integers(0, 2):][:1] + pieces[rng.integers(0, 3)]
            word += digits(b"0123456789", rng.integers(0, 5))
    elif form == 4:
        word += [b"inf", b"INF", b"infinity", b"Infinity", b"infin", b"nan", b"NaN"][rng.integers(0, 7)]
        if rng.random() < 0.5:
            word += b"(" + digits(b"0123456789abcdefxX_-.", rng.integers(0, 22)) + b")"
    else:
        word += digits(b"0123456789.eEpPxX+-infa()_", rng.integers(1, 12))
    return word or b"0"


@pytest.mark.parametrize("magic", [b"PA", b"PD"])
def test_ascii_reals_match_strtod(magic):
    rng = np.random.default_rng(int.from_bytes(magic, "big"))
    for _ in range(3000):
        same_read(ascii_file(magic, (1, 1), [random_real_word(rng)]))


@pytest.mark.skipif(sys.platform != "darwin", reason="NaN payloads follow the host's libc")
def test_nan_payloads():
    words = [b"nan(123)", b"nan(0x123)", b"nan(0X1f)", b"nan(017)", b"nan(08)", b"nan(abc)",
             b"nan(1.5)", b"nan(-1)", b"nan(0xFFFFFFFFFFFFFFFF)", b"nan(0x8000000000000)",
             b"nan(18446744073709551615)", b"nan(18446744073709551616)", b"-nan(5)", b"nan(_)"]
    for magic in (b"PA", b"PD"):
        for word in words:
            same_read(ascii_file(magic, (1, 1), [word]))
