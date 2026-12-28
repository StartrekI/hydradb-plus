//! Cypher's type conversions as Neo4j 5 runs them, on Java 21: the text a
//! float prints as (`Double.toString`), and how text parses as an integer
//! (`Long.parseLong`, then `BigDecimal`), a float (`Double.parseDouble`) or
//! a boolean. Each follows the Java rule exactly, so a converted value never
//! differs from Neo4j's.

/// Java's `String.trim()`: the code points up to U+0020 at either end, and
/// nothing else (not U+00A0, say).
pub(crate) fn java_trim(text: &str) -> &str {
    text.trim_matches(|c: char| c <= ' ')
}

/// `Double.toString` (Java 19+, which Neo4j 5.26 runs on Java 21): the
/// shortest decimal that rounds to `x`, or of one or two digits the closest
/// when one digit is enough; plain from 10^-3 up to 10^7, else `d.dddE±n`.
pub(crate) fn java_double_string(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    // `{:e}` is the shortest digits that round-trip, the closest of them,
    // as Java chooses; `{:.1e}` the correctly rounded two digits.
    let scientific = |text: String| -> (String, i32) {
        let (mantissa, exponent) = text.split_once('e').expect("{:e} has an exponent");
        let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
        (
            digits,
            exponent.parse().expect("{:e} exponent is an integer"),
        )
    };
    let (digits, exponent) = scientific(format!("{:e}", x.abs()));
    let (mut digits, exponent) = if digits.len() == 1 {
        scientific(format!("{:.1e}", x.abs()))
    } else {
        (digits, exponent)
    };
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    let sign = if x < 0.0 { "-" } else { "" };
    if (-3..7).contains(&exponent) {
        if exponent >= 0 {
            let integer_len = exponent as usize + 1;
            let (integer, fraction) = if digits.len() > integer_len {
                (digits[..integer_len].to_string(), &digits[integer_len..])
            } else {
                (format!("{digits:0<integer_len$}"), "0")
            };
            format!("{sign}{integer}.{fraction}")
        } else {
            let zeros = "0".repeat((-exponent - 1) as usize);
            format!("{sign}0.{zeros}{digits}")
        }
    } else {
        let (first, rest) = digits.split_at(1);
        let rest = if rest.is_empty() { "0" } else { rest };
        format!("{sign}{first}.{rest}E{exponent}")
    }
}

/// `Character.digit(c, 10)`: a Unicode decimal digit (general category Nd),
/// as Java 21 knows them (Unicode 15.0).
fn decimal_digit(c: char) -> Option<u32> {
    let c = u32::from(c);
    let block = DIGIT_ZEROS
        .partition_point(|&zero| zero <= c)
        .checked_sub(1)?;
    let value = c - DIGIT_ZEROS[block];
    (value < 10).then_some(value)
}

/// The zero of each run of ten Nd digits in Unicode 15.0 (generated with
/// Python 3.12's `unicodedata`, also Unicode 15.0; every run is contiguous).
const DIGIT_ZEROS: [u32; ZERO_COUNT] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
    0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0,
    0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950,
    0x1fbf0,
];
const ZERO_COUNT: usize = 68;

/// `toInteger(text)`'s outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IntegerText {
    Value(i64),
    /// A number outside the 64-bit range: Neo4j's TypeError.
    TooLarge,
    /// Not a number: null.
    NotANumber,
}

/// `toInteger(text)` as Neo4j's `CypherFunctions`: the text as a `long`
/// (`Long.parseLong`), else as a `BigDecimal` truncated toward zero
/// when the whole value is in range, a TypeError when it is not, and null
/// when it is no number. Exact: `0.99999999999999999999` is 0, never a
/// double's 1. Neither parser trims: `" 12 "` is null (unlike `toFloat`).
pub(crate) fn integer_of_text(text: &str) -> IntegerText {
    let (negative, unsigned) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    // Significand digits (the point dropped), how many follow the point, and
    // the exponent, each digit any Unicode decimal digit.
    let mut digits = Vec::new();
    let mut fraction_len: i64 = 0;
    let mut seen_point = false;
    let mut chars = unsigned.chars().peekable();
    while let Some(&c) = chars.peek() {
        if let Some(digit) = decimal_digit(c) {
            digits.push(digit as u8);
            fraction_len += i64::from(seen_point);
        } else if c == '.' && !seen_point {
            seen_point = true;
        } else {
            break;
        }
        chars.next();
    }
    if digits.is_empty() {
        return IntegerText::NotANumber;
    }
    let mut exponent: i64 = 0;
    if let Some(&c) = chars.peek() {
        if c != 'e' && c != 'E' {
            return IntegerText::NotANumber;
        }
        chars.next();
        let exponent_negative = match chars.peek() {
            Some('-') => {
                chars.next();
                true
            }
            Some('+') => {
                chars.next();
                false
            }
            _ => false,
        };
        let mut any = false;
        for c in chars.by_ref() {
            let Some(digit) = decimal_digit(c) else {
                return IntegerText::NotANumber;
            };
            any = true;
            exponent = match exponent
                .checked_mul(10)
                .and_then(|e| e.checked_add(i64::from(digit)))
            {
                Some(exponent) => exponent,
                None => return IntegerText::NotANumber,
            };
        }
        if !any {
            return IntegerText::NotANumber;
        }
        if exponent_negative {
            exponent = -exponent;
        }
    }
    // BigDecimal keeps its scale in an int: past it, NumberFormatException.
    let scale = fraction_len - exponent;
    if i32::try_from(scale).is_err() {
        return IntegerText::NotANumber;
    }
    let first_nonzero = digits.iter().position(|&d| d != 0);
    let Some(first_nonzero) = first_nonzero else {
        return IntegerText::Value(0);
    };
    let significant = &digits[first_nonzero..];
    // Digits left of the point once the exponent is applied.
    let integer_len = significant.len() as i64 - scale;
    if integer_len <= 0 {
        return IntegerText::Value(0);
    }
    if integer_len > 19 {
        return IntegerText::TooLarge;
    }
    let integer_len = integer_len as usize;
    let mut integer: u128 = 0;
    for index in 0..integer_len {
        integer = integer * 10 + u128::from(*significant.get(index).unwrap_or(&0));
    }
    let fraction_nonzero = significant.iter().skip(integer_len).any(|&d| d != 0);
    // The whole value against the range, as `compareTo(MAX_LONG)` does.
    let limit = if negative {
        1u128 << 63
    } else {
        (1u128 << 63) - 1
    };
    if integer > limit || (integer == limit && fraction_nonzero) {
        return IntegerText::TooLarge;
    }
    IntegerText::Value(if negative {
        (integer as i128).wrapping_neg() as i64
    } else {
        integer as i64
    })
}

/// `toFloat(text)` as `Double.parseDouble`: the trimmed text, an optional
/// sign, then `NaN`, `Infinity`, a decimal or a hexadecimal (`0x1.8p3`)
/// number, either with an optional `f`/`F`/`d`/`D`; ASCII digits only. Too
/// large is infinite, too small zero; anything else null.
pub(crate) fn float_of_text(text: &str) -> Option<f64> {
    let text = java_trim(text);
    let (negative, unsigned) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let magnitude = match unsigned {
        "NaN" => f64::NAN,
        "Infinity" => f64::INFINITY,
        _ => {
            let body = unsigned
                .strip_suffix(['f', 'F', 'd', 'D'])
                .unwrap_or(unsigned);
            match body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
                Some(hex) => hex_float(hex)?,
                None => decimal_float(body)?,
            }
        }
    };
    Some(if negative { -magnitude } else { magnitude })
}

/// A decimal `digits [. digits] [e [sign] digits]`, at least one digit
/// before the exponent, read with Rust's correctly rounded parser once the
/// grammar is Java's (Rust's also takes `inf` and `nan`).
fn decimal_float(body: &str) -> Option<f64> {
    let bytes = body.as_bytes();
    let mut index = 0;
    let mut digits = 0;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        index += 1;
        digits += 1;
    }
    if index < bytes.len() && bytes[index] == b'.' {
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if index < bytes.len() && (bytes[index] == b'e' || bytes[index] == b'E') {
        index += 1;
        if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
            index += 1;
        }
        let start = index;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if index == start {
            return None;
        }
    }
    if index != bytes.len() {
        return None;
    }
    body.parse().ok()
}

/// A hexadecimal significand `h [. h] p [sign] digits` (the binary exponent
/// is required), rounded to the nearest double, ties to even, subnormals
/// included.
fn hex_float(hex: &str) -> Option<f64> {
    let (significand, exponent) = hex.split_once(['p', 'P'])?;
    let exponent_digits = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
    if exponent_digits.is_empty() || !exponent_digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // Saturated: past a few thousand the result is infinite or zero anyway.
    let mut binary_exponent: i64 = exponent_digits.bytes().fold(0i64, |e, b| {
        e.saturating_mul(10)
            .saturating_add(i64::from(b - b'0'))
            .min(1 << 40)
    });
    if exponent.starts_with('-') {
        binary_exponent = -binary_exponent;
    }
    let (integer, fraction) = significand.split_once('.').unwrap_or((significand, ""));
    if integer.is_empty() && fraction.is_empty() {
        return None;
    }
    let mut mantissa: u128 = 0;
    let mut sticky = false;
    for (index, c) in integer.chars().chain(fraction.chars()).enumerate() {
        let digit = c.to_digit(16)?;
        if mantissa >> 120 == 0 {
            mantissa = mantissa * 16 + u128::from(digit);
        } else {
            // A digit past the 120 bits kept: it shifts the value, and only
            // matters to rounding if it is not zero.
            sticky |= digit != 0;
            binary_exponent += 4;
        }
        if index >= integer.len() {
            binary_exponent -= 4;
        }
    }
    if mantissa == 0 {
        return Some(0.0);
    }
    // value = mantissa * 2^binary_exponent, in [2^top, 2^(top+1)).
    let bits = i64::from(128 - mantissa.leading_zeros());
    let top = binary_exponent + bits - 1;
    if top > 1023 {
        return Some(f64::INFINITY);
    }
    // Bits of precision the result has: 53, fewer when subnormal.
    let precision = if top >= -1022 { 53 } else { top + 1075 };
    let shift = bits - precision;
    let kept = if shift <= 0 {
        mantissa << (-shift) as u32
    } else {
        let dropped_high = |n: i64| if n >= 128 { 0 } else { mantissa >> n as u32 };
        let kept = dropped_high(shift);
        let half = dropped_high(shift - 1) & 1 == 1;
        let below_half =
            shift - 1 > 0 && (shift > 128 || mantissa & ((1u128 << (shift - 1) as u32) - 1) != 0);
        if half && (below_half || sticky || kept & 1 == 1) {
            kept + 1
        } else {
            kept
        }
    };
    if top >= -1022 {
        // kept is 53 bits, or 2^53 when rounding carried into the next power.
        let (kept, top) = if kept >> 53 != 0 {
            (kept >> 1, top + 1)
        } else {
            (kept, top)
        };
        if top > 1023 {
            return Some(f64::INFINITY);
        }
        Some(f64::from_bits(
            ((top + 1023) as u64) << 52 | (kept as u64 & ((1 << 52) - 1)),
        ))
    } else {
        // In units of 2^-1074; 2^52 of them is the smallest normal, whose
        // bits are the same.
        Some(f64::from_bits(kept as u64))
    }
}

/// `toBoolean(text)`: `"true"` or `"false"` once trimmed, in any case
/// (`equalsIgnoreCase`, so `"falſe"` too), else null.
pub(crate) fn boolean_of_text(text: &str) -> Option<bool> {
    let text = java_trim(text);
    let equal_ignoring_case = |target: &str| {
        text.chars().count() == target.len()
            && text.chars().zip(target.chars()).all(|(a, b)| {
                a == b || {
                    let upper = |c: char| {
                        let mut upper = c.to_uppercase();
                        match (upper.next(), upper.next()) {
                            (Some(single), None) => single,
                            _ => c,
                        }
                    };
                    let lower = |c: char| {
                        let mut lower = c.to_lowercase();
                        match (lower.next(), lower.next()) {
                            (Some(single), None) => single,
                            _ => c,
                        }
                    };
                    upper(a) == upper(b) || lower(upper(a)) == lower(upper(b))
                }
            })
    };
    if equal_ignoring_case("true") {
        Some(true)
    } else if equal_ignoring_case("false") {
        Some(false)
    } else {
        None
    }
}

/// `Math.round(double)` as Neo4j's `round(x)` returns it: half up toward
/// positive infinity, exactly (0.49999999999999994 is 0), saturated to the
/// 64-bit range (`round(1e300)` is 2^63 - 1 as a float), NaN and the
/// infinities unchanged, and never negative zero (`round(-0.4)` is 0.0).
pub(crate) fn java_round(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return x;
    }
    let bits = x.to_bits() as i64;
    let biased_exponent = (bits >> 52) & 0x7ff;
    // 52 - 1 + 1023: the shift that leaves one fraction bit for rounding.
    let shift = (52 - 1 + 1023) - biased_exponent;
    let rounded = if shift & -64 == 0 {
        let mut r = (bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;
        if bits < 0 {
            r = -r;
        }
        ((r >> shift) + 1) >> 1
    } else {
        // Integral already (|x| >= 2^52), or below 0.5 in magnitude.
        x as i64
    };
    rounded as f64
}

/// `java.math.RoundingMode`, by its exact (upper-case) name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoundingMode {
    Up,
    Down,
    Ceiling,
    Floor,
    HalfUp,
    HalfDown,
    HalfEven,
    Unnecessary,
}

impl RoundingMode {
    pub(crate) fn from_java_name(name: &str) -> Option<Self> {
        Some(match name {
            "UP" => Self::Up,
            "DOWN" => Self::Down,
            "CEILING" => Self::Ceiling,
            "FLOOR" => Self::Floor,
            "HALF_UP" => Self::HalfUp,
            "HALF_DOWN" => Self::HalfDown,
            "HALF_EVEN" => Self::HalfEven,
            "UNNECESSARY" => Self::Unnecessary,
            _ => return None,
        })
    }
}

/// `BigDecimal.valueOf(x).setScale(scale, mode).doubleValue()`: `x` as the
/// decimal Java prints for it (`1.005`, not the binary 1.00499…), rounded to
/// `scale` places (tens for a negative scale), then the nearest double.
/// `None` where `UNNECESSARY` would have to round. Zero is +0.0, as a
/// `BigDecimal` has no negative zero.
pub(crate) fn java_round_decimal(x: f64, scale: i32, mode: RoundingMode) -> Option<f64> {
    if x.is_nan() || x.is_infinite() {
        return Some(x);
    }
    if x == 0.0 {
        return Some(0.0);
    }
    // The printed decimal as integer digits times 10^exponent.
    let text = java_double_string(x.abs());
    let (mantissa, mut exponent) = match text.split_once('E') {
        Some((mantissa, exponent)) => (mantissa.to_string(), exponent.parse::<i64>().ok()?),
        None => (text.clone(), 0),
    };
    let (integer, fraction) = mantissa.split_once('.').unwrap_or((&mantissa, ""));
    let mut digits: Vec<u8> = integer
        .bytes()
        .chain(fraction.bytes())
        .map(|b| b - b'0')
        .collect();
    exponent -= fraction.len() as i64;
    // Digits to drop so the last kept one is at 10^-scale.
    let drop = -i64::from(scale) - exponent;
    if drop <= 0 {
        return Some(x);
    }
    let negative = x < 0.0;
    let drop = drop as usize;
    let (kept, dropped): (Vec<u8>, Vec<u8>) = if drop >= digits.len() {
        let mut dropped = vec![0; drop - digits.len()];
        dropped.append(&mut digits);
        (Vec::new(), dropped)
    } else {
        let dropped = digits.split_off(digits.len() - drop);
        (digits, dropped)
    };
    let first = dropped.first().copied().unwrap_or(0);
    let rest_nonzero = dropped.iter().skip(1).any(|&d| d != 0);
    let any_dropped = first != 0 || rest_nonzero;
    let last_odd = kept.last().is_some_and(|d| d % 2 == 1);
    let away_from_zero = match mode {
        RoundingMode::Up => any_dropped,
        RoundingMode::Down => false,
        RoundingMode::Ceiling => any_dropped && !negative,
        RoundingMode::Floor => any_dropped && negative,
        RoundingMode::HalfUp => first >= 5,
        RoundingMode::HalfDown => first > 5 || (first == 5 && rest_nonzero),
        RoundingMode::HalfEven => first > 5 || (first == 5 && (rest_nonzero || last_odd)),
        RoundingMode::Unnecessary => {
            if any_dropped {
                return None;
            }
            false
        }
    };
    let mut kept = kept;
    if away_from_zero {
        // Add one to the last kept digit, carrying.
        let mut index = kept.len();
        loop {
            if index == 0 {
                kept.insert(0, 1);
                break;
            }
            index -= 1;
            if kept[index] == 9 {
                kept[index] = 0;
            } else {
                kept[index] += 1;
                break;
            }
        }
    }
    if kept.iter().all(|&d| d == 0) {
        return Some(0.0);
    }
    let digits: String = kept.iter().map(|d| char::from(b'0' + d)).collect();
    let value: f64 = format!("{digits}e{}", exponent + drop as i64)
        .parse()
        .ok()?;
    Some(if negative { -value } else { value })
}

/// `Character.isWhitespace` (Java 21, Unicode 15.0), which Neo4j's `trim`,
/// `ltrim` and `rtrim` remove: the space, line and paragraph separators but
/// the no-break ones (U+00A0, U+2007, U+202F), and the ASCII controls
/// U+0009–U+000D and U+001C–U+001F. Not U+0085, unlike Rust's whitespace.
pub(crate) fn java_is_whitespace(c: char) -> bool {
    matches!(
        u32::from(c),
        0x09..=0x0d | 0x1c..=0x20 | 0x1680 | 0x2000..=0x2006 | 0x2008..=0x200a | 0x2028 | 0x2029
            | 0x205f | 0x3000
    )
}

/// Neo4j's `splitNonRegex` over non-empty delimiters: from each offset the
/// delimiter found first cuts (the earlier in the list on a tie), and every
/// piece is kept, empty ones included. The `split` function handles an empty
/// text, empty delimiters and a delimiter equal to the whole text first.
pub(crate) fn split_by_any(text: &str, delimiters: &[&str]) -> Vec<String> {
    let delimiters: Vec<&str> = delimiters
        .iter()
        .copied()
        .filter(|d| !d.is_empty())
        .collect();
    if delimiters.is_empty() {
        return vec![text.to_string()];
    }
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut index = 0;
    while index < text.len() {
        match delimiters.iter().find(|d| text[index..].starts_with(**d)) {
            Some(delimiter) => {
                pieces.push(text[start..index].to_string());
                index += delimiter.len();
                start = index;
            }
            None => index += text[index..].chars().next().map_or(1, char::len_utf8),
        }
    }
    pieces.push(text[start..].to_string());
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_as_java_does() {
        for (value, text) in [
            (1e6, "1000000.0"),
            (1e7, "1.0E7"),
            (12345678.9, "1.23456789E7"),
            (0.001, "0.001"),
            (0.0001, "1.0E-4"),
            (1.5e-10, "1.5E-10"),
            (-2.5e30, "-2.5E30"),
            (100.0, "100.0"),
            (123456.789, "123456.789"),
            (9999999.0, "9999999.0"),
            (5e-324, "4.9E-324"),
            (f64::MAX, "1.7976931348623157E308"),
            (1e20, "1.0E20"),
            (0.1 + 0.2, "0.30000000000000004"),
            (-0.0, "-0.0"),
            (0.0, "0.0"),
            (0.002, "0.002"),
            (30000000.0, "3.0E7"),
            (f64::INFINITY, "Infinity"),
            (f64::NEG_INFINITY, "-Infinity"),
            (f64::NAN, "NaN"),
            (1.0, "1.0"),
            (0.5, "0.5"),
        ] {
            assert_eq!(java_double_string(value), text, "{value:e}");
        }
    }

    #[test]
    fn text_parses_as_neo4j_integers() {
        use IntegerText::*;
        for (text, expected) in [
            ("12", Value(12)),
            (" 12 ", NotANumber),
            ("12\n", NotANumber),
            ("+5", Value(5)),
            ("-5", Value(-5)),
            ("12.7", Value(12)),
            ("-12.7", Value(-12)),
            ("1e3", Value(1000)),
            ("5.", Value(5)),
            (".5", Value(0)),
            ("0.99999999999999999999", Value(0)),
            ("9223372036854775807", Value(i64::MAX)),
            ("-9223372036854775808", Value(i64::MIN)),
            ("9223372036854775807.5", TooLarge),
            ("-9223372036854775808.5", TooLarge),
            ("9223372036854775808", TooLarge),
            ("-9223372036854775809", TooLarge),
            ("1e19", TooLarge),
            ("99999999999999999999.5", TooLarge),
            ("0e99999", Value(0)),
            ("١٢", Value(12)),
            ("１２", Value(12)),
            ("0x1F", NotANumber),
            ("1_000", NotANumber),
            ("", NotANumber),
            (" ", NotANumber),
            ("\u{a0}12", NotANumber),
            ("1e", NotANumber),
            ("e3", NotANumber),
            ("1..2", NotANumber),
            ("²", NotANumber),
            ("1e99999999999", NotANumber),
        ] {
            assert_eq!(integer_of_text(text), expected, "{text:?}");
        }
    }

    #[test]
    fn text_parses_as_java_doubles() {
        let same = |text: &str, expected: Option<f64>| {
            let got = float_of_text(text);
            assert!(
                match (got, expected) {
                    (Some(a), Some(b)) => a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    (None, None) => true,
                    _ => false,
                },
                "{text:?}: {got:?} against {expected:?}"
            );
        };
        same("1e400", Some(f64::INFINITY));
        same("-1e400", Some(f64::NEG_INFINITY));
        same("1e-400", Some(0.0));
        same("NaN", Some(f64::NAN));
        same("Infinity", Some(f64::INFINITY));
        same("-Infinity", Some(f64::NEG_INFINITY));
        same("inf", None);
        same("nan", None);
        same("infinity", None);
        same("1.5f", Some(1.5));
        same("1.5d", Some(1.5));
        same(" 2.5 ", Some(2.5));
        same("+.5", Some(0.5));
        same("5.", Some(5.0));
        same("1E3", Some(1000.0));
        same("", None);
        same(".", None);
        same("1,5", None);
        same("١٢", None);
        same("0x1p3", Some(8.0));
        same("0x1.8p1", Some(3.0));
        same("0X.8P1D", Some(1.0));
        same("0x1p-1074", Some(5e-324));
        same("0x1p-1075", Some(0.0));
        same("0x1.8p-1075", Some(5e-324));
        same("0x1.fffffffffffffp1023", Some(f64::MAX));
        same("0x1.fffffffffffff8p1023", Some(f64::INFINITY));
        same("0x1.0000000000000800000000001p0", Some(1.0 + f64::EPSILON));
        same("0x1.00000000000008p0", Some(1.0));
        same("0x1.00000000000018p0", Some(1.0 + 2.0 * f64::EPSILON));
        same("0x1p", None);
        same("0x1", None);
        same("0xp1", None);
    }

    #[test]
    fn booleans_ignore_case_as_java() {
        assert_eq!(boolean_of_text("TRUE"), Some(true));
        assert_eq!(boolean_of_text(" false "), Some(false));
        assert_eq!(boolean_of_text("falſe"), Some(false));
        assert_eq!(boolean_of_text("yes"), None);
        assert_eq!(boolean_of_text("\u{a0}true"), None);
    }

    #[test]
    // The inputs are the literals given to Neo4j, digit for digit.
    #[allow(clippy::excessive_precision)]
    fn rounding_as_java() {
        for (value, expected) in [
            (2.5_f64, 3.0_f64),
            (-2.5, -2.0),
            (0.49999999999999994, 0.0),
            (-0.4, 0.0),
            (-0.5, 0.0),
            (-1.5, -1.0),
            (1e300, 9.223372036854776e18),
            (-1e300, -9.223372036854776e18),
            (4503599627370497.0, 4503599627370497.0),
            (-2.5000000001, -3.0),
        ] {
            let got = java_round(value);
            assert!(
                got.to_bits() == expected.to_bits(),
                "round({value:e}) = {got:e}"
            );
        }
        assert!(java_round(f64::INFINITY).is_infinite() && java_round(f64::NAN).is_nan());
        use RoundingMode::*;
        for (value, scale, mode, expected) in [
            (1.005, 2, HalfUp, Some(1.01)),
            (-1.005, 2, HalfUp, Some(-1.01)),
            (2.675, 2, HalfUp, Some(2.68)),
            (2.345, 2, HalfUp, Some(2.35)),
            (0.125, 2, HalfEven, Some(0.12)),
            (0.375, 2, HalfEven, Some(0.38)),
            (5.55, 1, HalfUp, Some(5.6)),
            (2.5, 0, HalfEven, Some(2.0)),
            (3.5, 0, HalfEven, Some(4.0)),
            (2.5, 0, HalfDown, Some(2.0)),
            (-2.5, 0, HalfUp, Some(-3.0)),
            (-2.5, 0, Ceiling, Some(-2.0)),
            (-2.5, 0, Floor, Some(-3.0)),
            (2.1, 0, Up, Some(3.0)),
            (-2.9, 0, Down, Some(-2.0)),
            (0.5, 0, HalfDown, Some(0.0)),
            (-0.001, 2, HalfUp, Some(0.0)),
            (-0.0, 2, HalfUp, Some(0.0)),
            (123456789.987654321, 3, HalfUp, Some(123456789.988)),
            (1e22, 2, HalfUp, Some(1e22)),
            (1e-320, 400, HalfUp, Some(1e-320)),
            (f64::MAX, 0, HalfUp, Some(f64::MAX)),
            (123.456, -1, HalfUp, Some(120.0)),
            (999.5, 0, HalfUp, Some(1000.0)),
            (2.5, 0, Unnecessary, None),
            (2.0, 0, Unnecessary, Some(2.0)),
        ] {
            let got = java_round_decimal(value, scale, mode);
            assert!(
                match (got, expected) {
                    (Some(a), Some(b)) => a.to_bits() == b.to_bits(),
                    (None, None) => true,
                    _ => false,
                },
                "round({value}, {scale}, {mode:?}) = {got:?}"
            );
        }
    }

    #[test]
    fn whitespace_and_split_as_neo4j() {
        let trim = |text: &str| text.trim_matches(java_is_whitespace).to_string();
        assert_eq!(trim("\t x \n"), "x");
        assert_eq!(trim("\u{2003}x\u{2003}"), "x");
        assert_eq!(trim("\u{1f}x\u{1f}"), "x");
        assert_eq!(trim("\u{3000}x\u{3000}"), "x");
        assert_eq!(trim("\u{a0}x\u{a0}"), "\u{a0}x\u{a0}");
        assert_eq!(trim("\u{85}x\u{85}"), "\u{85}x\u{85}");
        assert_eq!(trim("\u{2007}x\u{2007}"), "\u{2007}x\u{2007}");
        let split = |text: &str, delimiters: &[&str]| split_by_any(text, delimiters);
        assert_eq!(split("abc", &["ab", "a"]), ["", "c"]);
        assert_eq!(split("abc", &["a", "ab"]), ["", "bc"]);
        assert_eq!(split("abcabc", &["bc", "ca"]), ["a", "a", ""]);
        assert_eq!(split("aaa", &["aa"]), ["", "a"]);
        assert_eq!(split(",", &[","]), ["", ""]);
        assert_eq!(split("a,b;c", &[",", ";"]), ["a", "b", "c"]);
        assert_eq!(split("aXbXc", &["X", "b"]), ["a", "", "", "c"]);
        assert_eq!(split("abc", &[]), ["abc"]);
        assert_eq!(split("a,,", &[","]), ["a", "", ""]);
    }
}
