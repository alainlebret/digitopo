// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Pink's PGM format: the rules of pink26's reader and writer.
//!
//! A file is a text header, then the pixels:
//!
//! ```text
//! P8                  magic number: the pixel type and the encoding
//! #xdim 0.5           comment lines (voxel sizes, ignored here)
//! 640 480 32          rs cs (2D) or rs cs ds (3D): columns, rows, planes
//! 4294967295          maximum value (checked for 8-bit data only)
//! <pixels>            raw little-endian, or blank-separated ASCII values
//! ```
//!
//! | Magic | Pixels | Encoding |
//! | :--- | :--- | :--- |
//! | P2, P5, P7 | `u8` | ASCII, raw, raw (Pink's old 3D variant) |
//! | PB, P8 | `i32` | ASCII, raw |
//! | PA, P9 | `f32` | ASCII, raw |
//! | PD, PC | `f64` | ASCII, raw |
//!
//! The reader accepts what pink26's `p26_read_pink_mem` accepts and refuses
//! the rest with the same kind of error and the same message, including the
//! C string semantics of pink26 (a NUL byte ends a header line or an ASCII
//! value) and the numbers of C's `strtoll` and `strtod` (hexadecimal floats,
//! `inf`, `nan(...)` with the payload of macOS's libc). The writer produces
//! the bytes of pink26's `p26_write_pink_mem`: P5, P8, P9 or PC, no comment.

use std::fmt::Write as _;

/// Why a buffer could not be read or written (pink26's status codes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// Malformed or truncated content (`P26_E_FORMAT`).
    Format,
    /// A valid file that pink26 does not handle, such as 16-bit data (`P26_E_UNSUPPORTED`).
    Unsupported,
    /// A size that does not fit (`P26_E_OVERFLOW`).
    Overflow,
    /// A wrong argument, such as an empty axis (`P26_E_INVALID_ARG`).
    InvalidArgument,
    /// The pixels cannot be allocated (`P26_E_NOMEM`).
    NoMemory,
}

/// An error and pink26's message. The message holds bytes of the file (a
/// bad magic number, an invalid value), so it may not be UTF-8.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinkError {
    pub kind: ErrorKind,
    pub message: Vec<u8>,
}

fn fail<T>(kind: ErrorKind, message: impl Into<Vec<u8>>) -> Result<T, PinkError> {
    Err(PinkError {
        kind,
        message: message.into(),
    })
}

/// The pixels of an image.
#[derive(Clone, Debug, PartialEq)]
pub enum Pixels {
    U8(Vec<u8>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

/// An image read from a Pink file; `shape` is in NumPy order
/// (`[rows, columns]` or `[planes, rows, columns]`).
#[derive(Clone, Debug, PartialEq)]
pub struct PinkImage {
    pub shape: Vec<usize>,
    pub pixels: Pixels,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Type {
    U8,
    I32,
    F32,
    F64,
}

impl Type {
    fn size(self) -> u64 {
        match self {
            Type::U8 => 1,
            Type::I32 | Type::F32 => 4,
            Type::F64 => 8,
        }
    }
}

/// Longest header line, terminator excluded (pink26's P26_MAX_HEADER_LINE).
const MAX_HEADER_LINE: usize = 4096;
/// Room for one ASCII value, terminating NUL included.
const ASCII_VALUE_CAPACITY: usize = 64;
/// Largest maximum value of 8-bit data.
const MAX_U8_VALUE: i64 = 255;
/// pink26's limit on the number of pixels and bytes (PTRDIFF_MAX).
const SIZE_LIMIT: u64 = i64::MAX as u64;

/// C's isspace in the C locale.
fn is_blank(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c)
}

/// The bytes before the first NUL: what C sees of a buffer as a string.
fn c_string(bytes: &[u8]) -> &[u8] {
    match bytes.iter().position(|&b| b == 0) {
        Some(end) => &bytes[..end],
        None => bytes,
    }
}

/// A message with the bytes of the file in it.
fn message(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Cursor<'a> {
    /// The next header line, without its '\n' and its leading and trailing
    /// blanks, cut at its first NUL.
    fn header_line(&mut self, what: &str) -> Result<&'a [u8], PinkError> {
        let start = self.position;
        let Some(length) = self.bytes[start..].iter().position(|&b| b == b'\n') else {
            return fail(
                ErrorKind::Format,
                format!("truncated header: no line for {what}"),
            );
        };
        if length > MAX_HEADER_LINE {
            return fail(
                ErrorKind::Format,
                format!("header line for {what} longer than {MAX_HEADER_LINE} bytes"),
            );
        }
        let end = start + length;
        let mut line = &self.bytes[start..end];
        while let [rest @ .., last] = line
            && is_blank(*last)
        {
            line = rest;
        }
        while let [first, rest @ ..] = line
            && is_blank(*first)
        {
            line = rest;
        }
        self.position = end + 1;
        Ok(c_string(line))
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.position
    }
}

fn words(line: &[u8]) -> Vec<&[u8]> {
    line.split(|&b| is_blank(b))
        .filter(|w| !w.is_empty())
        .collect()
}

/// C's strtoll in base 10, on a whole word: `[+-]digits`, within `i64`.
fn parse_integer(text: &[u8]) -> Option<i64> {
    let (negative, digits) = match text {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        _ => (false, text),
    };
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut magnitude: u64 = 0;
    for &d in digits {
        magnitude = magnitude.checked_mul(10)?.checked_add((d - b'0') as u64)?;
    }
    if negative {
        (magnitude <= 1 << 63).then(|| (magnitude as i64).wrapping_neg())
    } else {
        i64::try_from(magnitude).ok()
    }
}

/// C's strtod in the C locale, on a whole word (the word is refused if
/// strtod stops before its end). Decimal numbers are rounded correctly, as
/// macOS's and glibc's strtod do.
fn parse_real(text: &[u8]) -> Option<f64> {
    let (negative, body) = match text {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        _ => (false, text),
    };
    let value = if body.len() >= 3 && body[..3].eq_ignore_ascii_case(b"inf") {
        let rest = &body[3..];
        (rest.is_empty() || rest.eq_ignore_ascii_case(b"inity")).then_some(f64::INFINITY)?
    } else if body.len() >= 3 && body[..3].eq_ignore_ascii_case(b"nan") {
        parse_nan(&body[3..])?
    } else if body.len() >= 2 && body[0] == b'0' && (body[1] | 0x20) == b'x' {
        parse_hex_float(&body[2..])?
    } else {
        parse_decimal(body)?
    };
    Some(if negative { -value } else { value })
}

/// `digits [. digits] [e [+-] digits]` with at least one digit.
fn parse_decimal(body: &[u8]) -> Option<f64> {
    let mut k = 0;
    let digits = |k: &mut usize| {
        let start = *k;
        while *k < body.len() && body[*k].is_ascii_digit() {
            *k += 1;
        }
        *k - start
    };
    let mut count = digits(&mut k);
    if k < body.len() && body[k] == b'.' {
        k += 1;
        count += digits(&mut k);
    }
    if count == 0 {
        return None;
    }
    if k < body.len() && (body[k] | 0x20) == b'e' {
        k += 1;
        if k < body.len() && (body[k] == b'+' || body[k] == b'-') {
            k += 1;
        }
        if digits(&mut k) == 0 {
            return None;
        }
    }
    if k != body.len() {
        return None;
    }
    // The grammar is the one of Rust's parser, which rounds correctly.
    std::str::from_utf8(body).ok()?.parse().ok()
}

/// After "nan": nothing, or "(...)" with a payload. pink26 calls the strtod
/// of the host, so the rules are those of its libc:
/// * macOS: anything up to the first ')', which must end the word; the
///   payload is read like nan(3): "0x" then hexadecimal digits, "0" then
///   octal digits, or decimal digits (anything else gives 0; a value above
///   64 bits wraps modulo 2^64, as the libc's accumulation does);
/// * glibc: letters, digits and '_' up to ')'; the payload is read by
///   strtoull in base 0 (a value above 64 bits gives 2^64 - 1, anything
///   that is not a whole number gives 0).
///
/// The NaN is quiet and keeps the low 51 bits of the payload.
fn parse_nan(rest: &[u8]) -> Option<f64> {
    let payload = match rest {
        [] => 0,
        #[cfg(target_os = "macos")]
        [b'(', inner @ .., b')'] if !inner.contains(&b')') => {
            let (digits, radix) = match inner {
                [b'0', b'x', rest @ ..] => (rest, 16),
                [b'0', rest @ ..] => (rest, 8),
                _ => (inner, 10),
            };
            wrapping_number(digits, radix).unwrap_or(0)
        }
        #[cfg(not(target_os = "macos"))]
        [b'(', inner @ .., b')']
            if inner
                .iter()
                .all(|&c| c.is_ascii_alphanumeric() || c == b'_') =>
        {
            let (digits, radix) = match inner {
                [b'0', b'x' | b'X', rest @ ..]
                    if rest.first().is_some_and(u8::is_ascii_hexdigit) =>
                {
                    (rest, 16)
                }
                [b'0', ..] => (inner, 8),
                _ => (inner, 10),
            };
            whole_number(digits, radix)
                .unwrap_or(Some(u64::MAX))
                .unwrap_or(0)
        }
        _ => return None,
    };
    Some(f64::from_bits(
        0x7ff8_0000_0000_0000 | (payload & 0x0007_ffff_ffff_ffff),
    ))
}

/// The value of `digits` in base `radix`: `Some(Some(v))`, `Some(None)` if
/// a digit is invalid, `None` if the value does not fit in 64 bits.
#[cfg(not(target_os = "macos"))]
fn whole_number(digits: &[u8], radix: u32) -> Option<Option<u64>> {
    if !digits.iter().all(|&c| (c as char).is_digit(radix)) {
        return Some(None);
    }
    let mut value: u64 = 0;
    for &c in digits {
        let d = (c as char).to_digit(radix).unwrap() as u64;
        value = value.checked_mul(radix as u64)?.checked_add(d)?;
    }
    Some(Some(value))
}

/// The value of `digits` in base `radix` modulo 2^64, `None` if a digit is
/// invalid (the payload rule of macOS's nan(3)).
#[cfg(target_os = "macos")]
fn wrapping_number(digits: &[u8], radix: u32) -> Option<u64> {
    digits.iter().try_fold(0u64, |value, &c| {
        let d = (c as char).to_digit(radix)?;
        Some(
            value
                .wrapping_mul(u64::from(radix))
                .wrapping_add(u64::from(d)),
        )
    })
}

/// After "0x": `hexdigits [. hexdigits] [p [+-] digits]`, at least one
/// hexadecimal digit, rounded to nearest even (subnormals included).
fn parse_hex_float(body: &[u8]) -> Option<f64> {
    let mut mantissa: u128 = 0;
    let mut sticky = false;
    let mut shift: i64 = 0; // value = mantissa * 2^shift (+ sticky bits)
    let mut count = 0;
    let mut k = 0;
    let mut fraction = false;
    while k < body.len() {
        let c = body[k];
        if c == b'.' && !fraction {
            fraction = true;
        } else if let Some(d) = (c as char).to_digit(16) {
            count += 1;
            if mantissa >> 120 == 0 {
                mantissa = mantissa << 4 | d as u128;
                if fraction {
                    shift -= 4;
                }
            } else {
                sticky |= d != 0;
                if !fraction {
                    shift += 4;
                }
            }
        } else {
            break;
        }
        k += 1;
    }
    if count == 0 {
        return None;
    }
    if k < body.len() {
        if (body[k] | 0x20) != b'p' {
            return None;
        }
        k += 1;
        let negative = match body.get(k) {
            Some(b'-') => {
                k += 1;
                true
            }
            Some(b'+') => {
                k += 1;
                false
            }
            _ => false,
        };
        let start = k;
        let mut exponent: i64 = 0;
        while k < body.len() && body[k].is_ascii_digit() {
            exponent = (exponent * 10 + (body[k] - b'0') as i64).min(1 << 40);
            k += 1;
        }
        if k == start || k != body.len() {
            return None;
        }
        shift += if negative { -exponent } else { exponent };
    }
    Some(round_to_f64(mantissa, sticky, shift))
}

/// The double nearest to (mantissa + sticky bits) * 2^shift, ties to even.
fn round_to_f64(mantissa: u128, sticky: bool, shift: i64) -> f64 {
    if mantissa == 0 {
        return 0.0;
    }
    let bits = 128 - mantissa.leading_zeros() as i64;
    let exponent = bits - 1 + shift; // of the leading bit
    if exponent > 1023 {
        return f64::INFINITY;
    }
    // Bits kept: 53 for a normal number, fewer for a subnormal one.
    let keep = if exponent >= -1022 {
        53
    } else {
        exponent + 1075
    };
    if keep <= 0 {
        // Below half of the smallest subnormal, or exactly half (tie to 0).
        let above_half = keep == 0 && (!mantissa.is_power_of_two() || sticky);
        return if above_half { f64::from_bits(1) } else { 0.0 };
    }
    let drop = bits - keep;
    let mut kept = if drop <= 0 {
        mantissa << (-drop)
    } else {
        let kept = mantissa >> drop;
        let rest = mantissa & ((1u128 << drop) - 1);
        let half = 1u128 << (drop - 1);
        let up = rest > half || (rest == half && (sticky || kept & 1 == 1));
        kept + up as u128
    };
    if keep < 53 {
        // Subnormal: the field is the value in units of 2^-1074 (a carry
        // to 2^52 gives the smallest normal number, as it should).
        return f64::from_bits(kept as u64);
    }
    let mut exponent = exponent;
    if kept == 1 << 53 {
        kept >>= 1;
        exponent += 1;
        if exponent > 1023 {
            return f64::INFINITY;
        }
    }
    f64::from_bits(((exponent + 1023) as u64) << 52 | (kept as u64 & ((1 << 52) - 1)))
}

/// Parses the bytes of a Pink file (pink26's `p26_read_pink_mem`).
pub fn read_pink(bytes: &[u8]) -> Result<PinkImage, PinkError> {
    let mut cursor = Cursor { bytes, position: 0 };

    // Magic number.
    let line = cursor.header_line("the magic number")?;
    let (kind, ascii) = match line {
        [b'P', code] => match code {
            b'2' => (Type::U8, true),
            b'5' | b'7' => (Type::U8, false),
            b'8' => (Type::I32, false),
            b'B' => (Type::I32, true),
            b'9' => (Type::F32, false),
            b'A' => (Type::F32, true),
            b'C' => (Type::F64, false),
            b'D' => (Type::F64, true),
            _ => return bad_magic(line),
        },
        _ => return bad_magic(line),
    };

    // Comment lines, then the dimensions "rs cs [ds]" (reversed: NumPy order).
    let line = loop {
        let line = cursor.header_line("dimensions")?;
        if line.first() != Some(&b'#') {
            break line;
        }
    };
    let dimensions = words(line);
    if dimensions.len() > 3 {
        return fail(
            ErrorKind::Unsupported,
            "multi-band images are not supported",
        );
    }
    if dimensions.len() < 2 {
        return fail(ErrorKind::Format, "dimension line needs 2 or 3 values");
    }
    let mut sizes = Vec::with_capacity(3);
    for word in &dimensions {
        match parse_integer(word) {
            Some(size) if size > 0 => sizes.push(size as u64),
            _ => {
                return fail(
                    ErrorKind::Format,
                    message(&[b"invalid dimension '", word, b"'"]),
                );
            }
        }
    }
    sizes.reverse();

    // Maximum value: checked for 8-bit data only.
    let line = cursor.header_line("the maximum value")?;
    let mut max_value = MAX_U8_VALUE;
    if kind == Type::U8 {
        let value = match words(line)[..] {
            [word] => parse_integer(word),
            _ => None,
        };
        let Some(value) = value else {
            return fail(ErrorKind::Format, "invalid maximum value line");
        };
        if value > MAX_U8_VALUE {
            return fail(
                ErrorKind::Unsupported,
                format!("maximum value {value}: only 8-bit data is supported"),
            );
        }
        if value <= 0 {
            return fail(
                ErrorKind::Format,
                format!("maximum value {value} must be positive"),
            );
        }
        max_value = value;
    }

    // Sizes (p26_checked_count), then the data must be there.
    let mut pixels: u64 = 1;
    for (axis, &size) in sizes.iter().enumerate() {
        if pixels > SIZE_LIMIT / size {
            return fail(
                ErrorKind::Overflow,
                format!("image has too many pixels (shape[{axis}] = {size})"),
            );
        }
        pixels *= size;
    }
    if pixels > SIZE_LIMIT / kind.size() {
        return fail(
            ErrorKind::Overflow,
            "image size in bytes exceeds the addressable limit",
        );
    }
    let byte_count = pixels * kind.size();
    let remaining = cursor.remaining();
    if ascii && pixels > remaining as u64 {
        return fail(
            ErrorKind::Format,
            format!("truncated data: {pixels} values announced, only {remaining} bytes left"),
        );
    }
    if !ascii && byte_count > remaining as u64 {
        return fail(
            ErrorKind::Format,
            format!("truncated data: {byte_count} bytes expected, only {remaining} present"),
        );
    }
    let count = pixels as usize;
    let shape: Vec<usize> = sizes.iter().map(|&s| s as usize).collect();
    let data = &bytes[cursor.position..];
    let pixels = if ascii {
        read_ascii(&mut cursor, kind, count, max_value)?
    } else {
        match kind {
            Type::U8 => Pixels::U8(data[..count].to_vec()),
            Type::I32 => Pixels::I32(decode(data, count, i32::from_le_bytes)?),
            Type::F32 => Pixels::F32(decode(data, count, f32::from_le_bytes)?),
            Type::F64 => Pixels::F64(decode(data, count, f64::from_le_bytes)?),
        }
    };
    Ok(PinkImage { shape, pixels })
}

fn bad_magic<T>(line: &[u8]) -> Result<T, PinkError> {
    let shown = &line[..line.len().min(16)]; // "%.16s"
    fail(
        ErrorKind::Format,
        message(&[b"bad magic number '", shown, b"'"]),
    )
}

/// A vector of `count` values, or pink26's allocation failure.
fn allocate<T>(count: usize) -> Result<Vec<T>, PinkError> {
    let mut values = Vec::new();
    if values.try_reserve_exact(count).is_err() {
        return fail(ErrorKind::NoMemory, "cannot allocate the pixels");
    }
    Ok(values)
}

fn decode<T, const N: usize>(
    data: &[u8],
    count: usize,
    from_le_bytes: fn([u8; N]) -> T,
) -> Result<Vec<T>, PinkError> {
    let mut values = allocate(count)?;
    // `count * N` bytes: whole chunks of N bytes, no remainder.
    let (chunks, _) = data[..count * N].as_chunks::<N>();
    values.extend(chunks.iter().map(|&chunk| from_le_bytes(chunk)));
    Ok(values)
}

/// The next blank-separated value of the data (value `i`), cut at its first NUL.
fn next_word<'a>(bytes: &'a [u8], k: &mut usize, i: usize) -> Result<&'a [u8], PinkError> {
    while *k < bytes.len() && is_blank(bytes[*k]) {
        *k += 1;
    }
    let start = *k;
    while *k < bytes.len() && !is_blank(bytes[*k]) {
        if *k - start + 1 >= ASCII_VALUE_CAPACITY {
            return fail(ErrorKind::Format, format!("ASCII value {i} is too long"));
        }
        *k += 1;
    }
    if *k == start {
        return fail(
            ErrorKind::Format,
            format!("truncated ASCII data: missing value {i}"),
        );
    }
    Ok(c_string(&bytes[start..*k]))
}

fn ascii_integer(word: &[u8], i: usize) -> Result<i64, PinkError> {
    parse_integer(word).map_or_else(
        || {
            let index = i.to_string();
            fail(
                ErrorKind::Format,
                message(&[b"invalid integer '", word, b"' at value ", index.as_bytes()]),
            )
        },
        Ok,
    )
}

fn ascii_real(word: &[u8], i: usize) -> Result<f64, PinkError> {
    parse_real(word).map_or_else(
        || {
            let index = i.to_string();
            fail(
                ErrorKind::Format,
                message(&[b"invalid number '", word, b"' at value ", index.as_bytes()]),
            )
        },
        Ok,
    )
}

/// The `count` values of an ASCII file (pink26's decode_ascii).
fn read_ascii(
    cursor: &mut Cursor<'_>,
    kind: Type,
    count: usize,
    max_value: i64,
) -> Result<Pixels, PinkError> {
    let (bytes, k) = (cursor.bytes, &mut cursor.position);
    Ok(match kind {
        Type::U8 => {
            let mut values = allocate(count)?;
            for i in 0..count {
                let value = ascii_integer(next_word(bytes, k, i)?, i)?;
                if !(0..=max_value).contains(&value) {
                    return fail(
                        ErrorKind::Format,
                        format!("value {value} at index {i} outside 0..{max_value}"),
                    );
                }
                values.push(value as u8);
            }
            Pixels::U8(values)
        }
        Type::I32 => {
            let mut values = allocate(count)?;
            for i in 0..count {
                let value = ascii_integer(next_word(bytes, k, i)?, i)?;
                let Ok(value) = i32::try_from(value) else {
                    return fail(
                        ErrorKind::Format,
                        format!("value {value} at index {i} does not fit in int32"),
                    );
                };
                values.push(value);
            }
            Pixels::I32(values)
        }
        Type::F32 => {
            let mut values = allocate(count)?;
            for i in 0..count {
                // pink26 converts the double of strtod to float.
                values.push(ascii_real(next_word(bytes, k, i)?, i)? as f32);
            }
            Pixels::F32(values)
        }
        Type::F64 => {
            let mut values = allocate(count)?;
            for i in 0..count {
                values.push(ascii_real(next_word(bytes, k, i)?, i)?);
            }
            Pixels::F64(values)
        }
    })
}

/// A pixel type that pink26 writes.
pub trait Sample: Copy {
    /// Magic number and maximum value of Pink's writerawimage.
    const MAGIC: &'static str;
    const MAX_VALUE: &'static str;
    fn append_le(values: &[Self], out: &mut Vec<u8>);
}

macro_rules! sample {
    ($t:ty, $magic:literal, $max:literal) => {
        impl Sample for $t {
            const MAGIC: &'static str = $magic;
            const MAX_VALUE: &'static str = $max;
            fn append_le(values: &[Self], out: &mut Vec<u8>) {
                for v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    };
}

sample!(u8, "P5", "255");
sample!(i32, "P8", "4294967295");
sample!(f32, "P9", "0");
sample!(f64, "PC", "0");

/// The bytes of the Pink file of an image (pink26's `p26_write_pink_mem`):
/// shape in NumPy order, 2D or 3D, no empty axis.
pub fn write_pink<T: Sample>(shape: &[usize], values: &[T]) -> Result<Vec<u8>, PinkError> {
    if shape.len() != 2 && shape.len() != 3 {
        return fail(
            ErrorKind::InvalidArgument,
            format!("ndim must be 2 or 3, got {}", shape.len()),
        );
    }
    let mut pixels: u64 = 1;
    for (axis, &size) in shape.iter().enumerate() {
        if size == 0 {
            return fail(
                ErrorKind::InvalidArgument,
                format!("shape[{axis}] = 0 must be positive"),
            );
        }
        if pixels > SIZE_LIMIT / size as u64 {
            return fail(
                ErrorKind::Overflow,
                format!("image has too many pixels (shape[{axis}] = {size})"),
            );
        }
        pixels *= size as u64;
    }
    if values.len() as u64 != pixels {
        return fail(
            ErrorKind::InvalidArgument,
            format!("{} values for a shape of {pixels} pixels", values.len()),
        );
    }
    let mut header = format!("{}\n", T::MAGIC);
    let (rs, cs) = (shape[shape.len() - 1], shape[shape.len() - 2]);
    if shape.len() == 2 {
        let _ = writeln!(header, "{rs} {cs}");
    } else {
        let _ = writeln!(header, "{rs} {cs} {}", shape[0]);
    }
    let _ = writeln!(header, "{}", T::MAX_VALUE);
    let mut out = Vec::new();
    if out
        .try_reserve_exact(header.len() + std::mem::size_of_val(values))
        .is_err()
    {
        return fail(ErrorKind::NoMemory, "cannot allocate the output");
    }
    out.extend_from_slice(header.as_bytes());
    T::append_le(values, &mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_of_every_type() {
        let shape = [2, 3];
        let bytes = write_pink(&shape, &[1u8, 2, 3, 4, 5, 255]).unwrap();
        assert!(bytes.starts_with(b"P5\n3 2\n255\n"));
        assert_eq!(
            read_pink(&bytes).unwrap().pixels,
            Pixels::U8(vec![1, 2, 3, 4, 5, 255])
        );
        let values = [-1i32, i32::MIN, i32::MAX, 0, 7, 8];
        let bytes = write_pink(&[1, 2, 3], &values).unwrap();
        assert!(bytes.starts_with(b"P8\n3 2 1\n4294967295\n"));
        let image = read_pink(&bytes).unwrap();
        assert_eq!(image.shape, vec![1, 2, 3]);
        assert_eq!(image.pixels, Pixels::I32(values.to_vec()));
    }

    #[test]
    fn integers_and_reals_follow_c() {
        assert_eq!(parse_integer(b"+12"), Some(12));
        assert_eq!(parse_integer(b"-9223372036854775808"), Some(i64::MIN));
        assert_eq!(parse_integer(b"9223372036854775808"), None);
        assert_eq!(parse_integer(b"1x"), None);
        assert_eq!(parse_real(b"0x1.8p1"), Some(3.0));
        assert_eq!(parse_real(b"0X1P-1074"), Some(f64::from_bits(1)));
        assert_eq!(parse_real(b"0x1p-1075"), Some(0.0));
        assert_eq!(parse_real(b"0x3p-1076"), Some(f64::from_bits(1)));
        assert_eq!(parse_real(b"0x1.fffffffffffff8p1023"), Some(f64::INFINITY));
        assert_eq!(parse_real(b"-INFINITY"), Some(f64::NEG_INFINITY));
        assert_eq!(parse_real(b"infinit"), None);
        assert_eq!(parse_real(b"1e"), None);
        assert_eq!(parse_real(b".5"), Some(0.5));
        assert_eq!(
            parse_real(b"nan(0x123)").map(f64::to_bits),
            Some(0x7ff8_0000_0000_0123)
        );
        assert_eq!(parse_real(b"nan(1))"), None);
    }

    #[test]
    fn errors_have_pink26_messages() {
        let error = read_pink(b"P5\n2 2\n255\nab").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Format);
        assert_eq!(
            error.message,
            b"truncated data: 4 bytes expected, only 2 present"
        );
        let error = read_pink(b"P5\n2 1 1 1\n255\n").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported);
        assert_eq!(
            read_pink(b"Q5\n").unwrap_err().message,
            b"bad magic number 'Q5'"
        );
    }
}
