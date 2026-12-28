//! Cypher's temporal values: `DATE`, `LOCAL TIME`, `ZONED TIME`, `LOCAL
//! DATETIME`, `ZONED DATETIME` and `DURATION` — parsing, printing, building
//! from maps, field access, truncation, arithmetic and `duration.between`.
//!
//! The semantics follow Neo4j's `org.neo4j.values.storable` temporal classes
//! (themselves `java.time`), which is what the openCypher TCK's expected
//! values come from: a month added to Jan 31 clamps to Feb 28/29, a datetime
//! in a named zone keeps its offset across a fold when it still can, a
//! fractional duration spills its remainder into the smaller units with an
//! average month of 2,629,746 seconds, and so on.
//!
//! A date is a count of days since 1970-01-01. A datetime is an instant (UTC
//! seconds and nanoseconds) plus the offset it was written in and, optionally,
//! the IANA zone that offset came from. Cypher does not equate two datetimes
//! at the same instant with different offsets or zones, and it orders them by
//! instant, then by offset from west to east, then by zone name; the field
//! order of `CypherDateTime` makes the derived `Ord` and `Eq` follow those
//! rules.
//!
//! ponytail: chrono's years span ±262,143, not Java's ±999,999,999; values
//! beyond that are refused rather than computed.

// Storage, Bolt and HTTP only carry these values; building and computing
// them is the Cypher engine's.
#![cfg_attr(not(feature = "opencypher"), allow(dead_code))]

use std::cmp::Ordering;
use std::collections::BTreeMap;

use chrono::{
    DateTime, Datelike, Days, LocalResult, Months, NaiveDate, NaiveDateTime, NaiveTime, Offset,
    TimeDelta, TimeZone, Timelike, Utc, Weekday,
};
use chrono_tz::Tz;

use super::model::VertexPropertyValue as P;

/// Days from 0001-01-01 (chrono's day 1) to 1970-01-01.
const UNIX_EPOCH_DAYS_FROM_CE: i64 = 719_163;
const NANOS_PER_SECOND: i64 = 1_000_000_000;
const SECONDS_PER_DAY: i64 = 86_400;
const NANOS_PER_DAY: i64 = SECONDS_PER_DAY * NANOS_PER_SECOND;
/// java.time's average Gregorian month: 365.2425 days / 12.
const AVG_SECONDS_PER_MONTH: i64 = 2_629_746;

type Outcome = Result<P, String>;

/// An IANA zone, compared and serialized by its name.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub struct ZoneName(pub Tz);

impl ZoneName {
    pub fn name(self) -> &'static str {
        self.0.name()
    }

    /// `Europe/Stockholm`; Neo4j also accepts spaces for underscores.
    pub fn parse(text: &str) -> Option<Self> {
        text.replace(' ', "_").parse::<Tz>().ok().map(Self)
    }
}

impl Ord for ZoneName {
    fn cmp(&self, other: &Self) -> Ordering {
        self.name().cmp(other.name())
    }
}

impl PartialOrd for ZoneName {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl std::fmt::Debug for ZoneName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(feature = "query-transport")]
impl serde::Serialize for ZoneName {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.name())
    }
}

#[cfg(feature = "query-transport")]
impl<'de> serde::Deserialize<'de> for ZoneName {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        Self::parse(&name).ok_or_else(|| serde::de::Error::custom(format!("unknown zone {name}")))
    }
}

#[cfg_attr(
    feature = "query-transport",
    derive(serde::Deserialize, serde::Serialize)
)]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CypherDateTime {
    /// Seconds since the Unix epoch, UTC.
    pub seconds: i64,
    /// Nanoseconds past `seconds`, below 1e9.
    pub nanos: u32,
    /// Offset from UTC, in seconds east.
    pub offset_seconds: i32,
    /// The zone the offset came from, for `…[Europe/Stockholm]`.
    pub zone: Option<ZoneName>,
}

/// A time of day with an offset: Cypher's `ZONED TIME`.
#[cfg_attr(
    feature = "query-transport",
    derive(serde::Deserialize, serde::Serialize)
)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CypherTime {
    /// Nanoseconds since local midnight.
    pub nanos_of_day: i64,
    /// Offset from UTC, in seconds east.
    pub offset_seconds: i32,
}

impl CypherTime {
    fn utc_nanos(self) -> i64 {
        self.nanos_of_day - i64::from(self.offset_seconds) * NANOS_PER_SECOND
    }
}

/// `OffsetTime`'s order: by the UTC time, then the local time.
impl Ord for CypherTime {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.utc_nanos(), self.nanos_of_day).cmp(&(other.utc_nanos(), other.nanos_of_day))
    }
}

impl PartialOrd for CypherTime {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A date and time with no zone: Cypher's `LOCAL DATETIME`.
#[cfg_attr(
    feature = "query-transport",
    derive(serde::Deserialize, serde::Serialize)
)]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CypherLocalDateTime {
    /// Seconds since 1970-01-01T00:00 on the same wall clock.
    pub seconds: i64,
    /// Nanoseconds past `seconds`, below 1e9.
    pub nanos: u32,
}

/// Cypher's `DURATION`: months, days and seconds are independent, since a
/// month is not a fixed number of days nor a day of seconds across DST.
#[cfg_attr(
    feature = "query-transport",
    derive(serde::Deserialize, serde::Serialize)
)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CypherDuration {
    pub months: i64,
    pub days: i64,
    pub seconds: i64,
    /// Below 1e9 and never negative: a negative fraction borrows a second.
    pub nanos: i32,
}

impl CypherDuration {
    /// Normalizes the nanoseconds into [0, 1e9).
    pub fn new(months: i64, days: i64, seconds: i64, nanos: i64) -> Option<Self> {
        let seconds = seconds.checked_add(nanos.div_euclid(NANOS_PER_SECOND))?;
        let value = Self {
            months,
            days,
            seconds,
            nanos: nanos.rem_euclid(NANOS_PER_SECOND) as i32,
        };
        value.average_seconds()?;
        Some(value)
    }

    fn average_seconds(self) -> Option<i64> {
        self.months
            .checked_mul(AVG_SECONDS_PER_MONTH)?
            .checked_add(self.days.checked_mul(SECONDS_PER_DAY)?)?
            .checked_add(self.seconds)
    }

    /// `DurationValue.approximate`: each unit's fraction spills into the
    /// next smaller one.
    fn approximate(months: f64, days: f64, seconds: f64, nanos: f64) -> Option<Self> {
        let whole = |value: f64| {
            (value.is_finite() && value.abs() < 9.2e18).then_some(value.trunc() as i64)
        };
        let months_whole = whole(months)?;
        let days = days
            + (AVG_SECONDS_PER_MONTH as f64 * (months - months_whole as f64))
                / SECONDS_PER_DAY as f64;
        let days_whole = whole(days)?;
        let seconds = seconds + SECONDS_PER_DAY as f64 * (days - days_whole as f64);
        let seconds_whole = whole(seconds)?;
        let nanos = nanos + NANOS_PER_SECOND as f64 * (seconds - seconds_whole as f64);
        Self::new(months_whole, days_whole, seconds_whole, whole(nanos)?)
    }

    pub(crate) fn checked_add(self, other: Self) -> Option<Self> {
        Self::new(
            self.months.checked_add(other.months)?,
            self.days.checked_add(other.days)?,
            self.seconds.checked_add(other.seconds)?,
            i64::from(self.nanos) + i64::from(other.nanos),
        )
    }

    fn negated(self) -> Option<Self> {
        Self::new(
            self.months.checked_neg()?,
            self.days.checked_neg()?,
            self.seconds.checked_neg()?,
            -i64::from(self.nanos),
        )
    }

    pub fn multiply(self, factor: Factor) -> Option<Self> {
        match factor {
            Factor::Integer(factor) => Self::new(
                self.months.checked_mul(factor)?,
                self.days.checked_mul(factor)?,
                self.seconds.checked_mul(factor)?,
                i64::from(self.nanos).checked_mul(factor)?,
            ),
            Factor::Float(factor) => Self::approximate(
                self.months as f64 * factor,
                self.days as f64 * factor,
                self.seconds as f64 * factor,
                f64::from(self.nanos) * factor,
            ),
        }
    }

    pub fn divide(self, divisor: f64) -> Option<Self> {
        Self::approximate(
            self.months as f64 / divisor,
            self.days as f64 / divisor,
            self.seconds as f64 / divisor,
            f64::from(self.nanos) / divisor,
        )
    }

    /// The part of the duration below a day, for adding to a time of day.
    fn nanos_of_day(self) -> i64 {
        (self.seconds % SECONDS_PER_DAY) * NANOS_PER_SECOND + i64::from(self.nanos)
    }

    /// `P1Y2M3DT4H5M6.7S`, as Neo4j prints it.
    pub fn to_cypher_string(self) -> String {
        let mut out = String::from("P");
        let mut unit = |value: i64, letter: char| {
            if value != 0 {
                out.push_str(&format!("{value}{letter}"));
            }
        };
        unit(self.months / 12, 'Y');
        unit(self.months % 12, 'M');
        unit(self.days, 'D');
        if self.seconds != 0 || self.nanos != 0 {
            let negative = self.seconds < 0;
            let (mut s, mut n) = (self.seconds, i64::from(self.nanos));
            if negative && n != 0 {
                s += 1;
                n -= NANOS_PER_SECOND;
            }
            out.push('T');
            for (value, letter) in [(s / 3600, 'H'), (s % 3600 / 60, 'M')] {
                if value != 0 {
                    out.push_str(&format!("{value}{letter}"));
                }
            }
            let s = s % 60;
            if s != 0 || n != 0 {
                if s == 0 && negative {
                    out.push('-');
                }
                out.push_str(&s.to_string());
                if n != 0 {
                    let digits = format!("{:09}", n.abs());
                    out.push('.');
                    out.push_str(digits.trim_end_matches('0'));
                }
                out.push('S');
            }
        }
        if out.len() == 1 {
            out.push_str("T0S");
        }
        out
    }

    /// `d.years`, `d.minutesOfHour`, … (case-insensitive, as in Neo4j).
    fn field(self, name: &str) -> Option<i64> {
        let (m, d, s, n) = (self.months, self.days, self.seconds, i64::from(self.nanos));
        Some(match name.to_ascii_lowercase().as_str() {
            "years" => m / 12,
            "quarters" => m / 3,
            "months" => m,
            "monthsofyear" => m % 12,
            "monthsofquarter" => m % 3,
            "quartersofyear" => m / 3 % 4,
            "weeks" => d / 7,
            "days" => d,
            "daysofweek" => d % 7,
            "hours" => s / 3600,
            "minutes" => s / 60,
            "minutesofhour" => s / 60 % 60,
            "seconds" => s,
            "secondsofminute" => s % 60,
            "milliseconds" => s.checked_mul(1_000)? + n / 1_000_000,
            "millisecondsofsecond" => n / 1_000_000,
            "microseconds" => s.checked_mul(1_000_000)? + n / 1_000,
            "microsecondsofsecond" => n / 1_000,
            "nanoseconds" => s.checked_mul(NANOS_PER_SECOND)?.checked_add(n)?,
            "nanosecondsofsecond" => n,
            _ => return None,
        })
    }
}

/// Durations order by average length, then field by field. `<` on them is
/// null in Cypher; this order is only for ORDER BY.
impl Ord for CypherDuration {
    fn cmp(&self, other: &Self) -> Ordering {
        let length = |d: &Self| {
            i128::from(d.months) * i128::from(AVG_SECONDS_PER_MONTH)
                + i128::from(d.days) * i128::from(SECONDS_PER_DAY)
                + i128::from(d.seconds)
        };
        (
            length(self),
            self.nanos,
            self.months,
            self.days,
            self.seconds,
        )
            .cmp(&(
                length(other),
                other.nanos,
                other.months,
                other.days,
                other.seconds,
            ))
    }
}

impl PartialOrd for CypherDuration {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A number a duration is multiplied by.
#[derive(Clone, Copy, Debug)]
pub enum Factor {
    Integer(i64),
    Float(f64),
}

impl CypherDateTime {
    /// The instant `seconds` (+ `nanos`) after the epoch, shown at `offset_seconds`.
    pub fn new(seconds: i64, nanos: u32, offset_seconds: i32) -> Option<Self> {
        let value = Self {
            seconds,
            nanos,
            offset_seconds,
            zone: None,
        };
        (nanos < 1_000_000_000 && value.local().is_some()).then_some(value)
    }

    pub fn from_epoch_millis(millis: i64) -> Option<Self> {
        Self::new(
            millis.div_euclid(1_000),
            (millis.rem_euclid(1_000) * 1_000_000) as u32,
            0,
        )
    }

    /// The instant in `zone`, at the offset the zone has then.
    fn at_instant(seconds: i64, nanos: u32, zone: Zone) -> Option<Self> {
        let utc = DateTime::from_timestamp(seconds, nanos)?.naive_utc();
        let offset_seconds = match zone.name {
            Some(tz) => tz.offset_from_utc_datetime(&utc).fix().local_minus_utc(),
            None => zone.offset,
        };
        let value = Self {
            seconds,
            nanos,
            offset_seconds,
            zone: zone.name.map(ZoneName),
        };
        value.local().is_some().then_some(value)
    }

    /// ISO 8601 as Cypher's `datetime()` reads it; no offset means UTC.
    pub fn parse(text: &str) -> Option<Self> {
        match parse_text(TemporalKind::DateTime, text) {
            Ok(P::DateTime(value)) => Some(value),
            _ => None,
        }
    }

    /// The wall-clock date and time at its offset.
    fn local(self) -> Option<NaiveDateTime> {
        let utc = DateTime::from_timestamp(self.seconds, self.nanos)?.naive_utc();
        utc.checked_add_signed(TimeDelta::seconds(i64::from(self.offset_seconds)))
    }

    pub fn epoch_millis(self) -> i64 {
        self.seconds
            .saturating_mul(1_000)
            .saturating_add(i64::from(self.nanos / 1_000_000))
    }

    /// The date on the wall clock at its offset.
    pub fn local_date(self) -> i64 {
        (self.seconds + i64::from(self.offset_seconds)).div_euclid(SECONDS_PER_DAY)
    }

    pub fn to_cypher_string(self) -> String {
        to_cypher_string(&P::DateTime(self)).unwrap_or_else(|| {
            format!("{}s{}ns{:+}", self.seconds, self.nanos, self.offset_seconds)
        })
    }

    fn zone(self) -> Zone {
        Zone {
            offset: self.offset_seconds,
            name: self.zone.map(|zone| zone.0),
        }
    }
}

/// The instant `seconds` (+ `nanos`) in the IANA zone `name`, as Bolt's
/// `DateTimeZoneId` carries it.
#[cfg_attr(not(feature = "bolt-server"), allow(dead_code))]
pub fn datetime_in_zone(seconds: i64, nanos: u32, name: &str) -> Option<CypherDateTime> {
    if nanos >= 1_000_000_000 {
        return None;
    }
    CypherDateTime::at_instant(seconds, nanos, Zone::named(ZoneName::parse(name)?.0))
}

/// The temporal types a constructor (`date()`, `time()`, …) can make.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TemporalKind {
    Date,
    LocalTime,
    Time,
    LocalDateTime,
    DateTime,
}

impl TemporalKind {
    fn has_date(self) -> bool {
        matches!(self, Self::Date | Self::LocalDateTime | Self::DateTime)
    }

    fn has_zone(self) -> bool {
        matches!(self, Self::Time | Self::DateTime)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Date => "date",
            Self::LocalTime => "localtime",
            Self::Time => "time",
            Self::LocalDateTime => "localdatetime",
            Self::DateTime => "datetime",
        }
    }

    /// The map key a truncated value is handed back to the builder under.
    fn selector(self) -> &'static str {
        match self {
            Self::Date => "date",
            Self::LocalTime | Self::Time => "time",
            Self::LocalDateTime | Self::DateTime => "datetime",
        }
    }
}

/// An offset, and the zone it was resolved from when there is one. The
/// offset is kept for a named zone too: it is the preferred offset when a
/// new local time falls in a fold, as `ZonedDateTime` keeps it.
#[derive(Clone, Copy, Debug)]
struct Zone {
    offset: i32,
    name: Option<Tz>,
}

impl Zone {
    const UTC: Zone = Zone {
        offset: 0,
        name: None,
    };

    fn fixed(offset: i32) -> Self {
        Self { offset, name: None }
    }

    /// A named zone at the offset it has now: what it means for a time
    /// with no date.
    fn named(tz: Tz) -> Self {
        let offset = tz
            .offset_from_utc_datetime(&Utc::now().naive_utc())
            .fix()
            .local_minus_utc();
        Self {
            offset,
            name: Some(tz),
        }
    }
}

/// A temporal value taken apart: whichever of date, time and zone it has.
#[derive(Clone, Copy, Debug, Default)]
struct Parts {
    date: Option<NaiveDate>,
    time: Option<NaiveTime>,
    zone: Option<Zone>,
}

fn parts(value: &P) -> Option<Parts> {
    Some(match value {
        P::Date(days) => Parts {
            date: Some(naive_date(*days)?),
            ..Parts::default()
        },
        P::LocalTime(nanos) => Parts {
            time: Some(nano_time(*nanos)?),
            ..Parts::default()
        },
        P::Time(time) => Parts {
            time: Some(nano_time(time.nanos_of_day)?),
            zone: Some(Zone::fixed(time.offset_seconds)),
            ..Parts::default()
        },
        P::LocalDateTime(value) => {
            let local = DateTime::from_timestamp(value.seconds, value.nanos)?.naive_utc();
            Parts {
                date: Some(local.date()),
                time: Some(local.time()),
                zone: None,
            }
        }
        P::DateTime(value) => {
            let local = value.local()?;
            Parts {
                date: Some(local.date()),
                time: Some(local.time()),
                zone: Some(value.zone()),
            }
        }
        _ => return None,
    })
}

/// Whether `value` is one of the temporal types (durations included).
pub fn is_temporal(value: &P) -> bool {
    matches!(
        value,
        P::Date(_)
            | P::LocalTime(_)
            | P::Time(_)
            | P::LocalDateTime(_)
            | P::DateTime(_)
            | P::Duration(_)
    )
}

fn naive_date(days: i64) -> Option<NaiveDate> {
    NaiveDate::from_num_days_from_ce_opt(i32::try_from(days + UNIX_EPOCH_DAYS_FROM_CE).ok()?)
}

fn epoch_days(date: NaiveDate) -> i64 {
    i64::from(date.num_days_from_ce()) - UNIX_EPOCH_DAYS_FROM_CE
}

fn nano_time(nanos: i64) -> Option<NaiveTime> {
    if !(0..NANOS_PER_DAY).contains(&nanos) {
        return None;
    }
    NaiveTime::from_num_seconds_from_midnight_opt(
        (nanos / NANOS_PER_SECOND) as u32,
        (nanos % NANOS_PER_SECOND) as u32,
    )
}

fn time_nanos(time: NaiveTime) -> i64 {
    i64::from(time.num_seconds_from_midnight()) * NANOS_PER_SECOND + i64::from(time.nanosecond())
}

/// `local` in `zone`: a named zone's offset there, keeping the zone's own
/// offset in a fold if it is one of the two, and after a gap the instant
/// the clock would have shown it (the time moves later by the gap).
fn resolve(local: NaiveDateTime, zone: Zone) -> Option<CypherDateTime> {
    let offset = match zone.name {
        None => zone.offset,
        Some(tz) => {
            let fix = |offset: <Tz as TimeZone>::Offset| offset.fix().local_minus_utc();
            match tz.offset_from_local_datetime(&local) {
                LocalResult::Single(offset) => fix(offset),
                LocalResult::Ambiguous(earlier, later) => {
                    if fix(later) == zone.offset {
                        fix(later)
                    } else {
                        fix(earlier)
                    }
                }
                LocalResult::None => {
                    fix(tz.offset_from_utc_datetime(&(local - TimeDelta::days(1))))
                }
            }
        }
    };
    let utc = local.checked_sub_signed(TimeDelta::seconds(i64::from(offset)))?;
    let value = CypherDateTime {
        seconds: utc.and_utc().timestamp(),
        nanos: utc.nanosecond(),
        offset_seconds: offset,
        zone: zone.name.map(ZoneName),
    };
    value.local().is_some().then_some(value)
}

fn out_of_range(kind: TemporalKind) -> String {
    format!("{}() got a value out of range", kind.name())
}

/// The value of `kind` with this date, time and zone (each used if `kind`
/// has it).
fn finish(kind: TemporalKind, date: NaiveDate, time: NaiveTime, zone: Zone) -> Outcome {
    let value = match kind {
        TemporalKind::Date => P::Date(epoch_days(date)),
        TemporalKind::LocalTime => P::LocalTime(time_nanos(time)),
        TemporalKind::Time => P::Time(CypherTime {
            nanos_of_day: time_nanos(time),
            offset_seconds: zone.offset,
        }),
        TemporalKind::LocalDateTime => {
            let local = date.and_time(time).and_utc();
            P::LocalDateTime(CypherLocalDateTime {
                seconds: local.timestamp(),
                nanos: local.timestamp_subsec_nanos(),
            })
        }
        TemporalKind::DateTime => {
            P::DateTime(resolve(date.and_time(time), zone).ok_or_else(|| out_of_range(kind))?)
        }
    };
    Ok(value)
}

// ---------------------------------------------------------------------------
// Printing

fn date_text(date: NaiveDate) -> String {
    let year = date.year();
    let year = if year > 9_999 {
        format!("+{year}")
    } else if year < 0 {
        format!("-{:04}", -i64::from(year))
    } else {
        format!("{year:04}")
    };
    format!("{year}-{:02}-{:02}", date.month(), date.day())
}

/// `java.time`'s `toString`: `HH:MM`, then `:SS` and a fraction of 3, 6
/// or 9 digits only when nonzero. With `iso`, `DateTimeFormatter.ISO_*`
/// instead (what Cypher's `toString()` prints): seconds always, and the
/// fraction in as few digits as it needs.
fn time_text(time: NaiveTime, iso: bool) -> String {
    let mut out = format!("{:02}:{:02}", time.hour(), time.minute());
    let nanos = time.nanosecond();
    if iso {
        out.push_str(&format!(":{:02}", time.second()));
        if nanos != 0 {
            out.push('.');
            out.push_str(format!("{nanos:09}").trim_end_matches('0'));
        }
        return out;
    }
    if time.second() != 0 || nanos != 0 {
        out.push_str(&format!(":{:02}", time.second()));
        if nanos != 0 {
            if nanos.is_multiple_of(1_000_000) {
                out.push_str(&format!(".{:03}", nanos / 1_000_000));
            } else if nanos.is_multiple_of(1_000) {
                out.push_str(&format!(".{:06}", nanos / 1_000));
            } else {
                out.push_str(&format!(".{nanos:09}"));
            }
        }
    }
    out
}

fn offset_text(offset: i32) -> String {
    if offset == 0 {
        return "Z".to_string();
    }
    let sign = if offset < 0 { '-' } else { '+' };
    let abs = offset.unsigned_abs();
    let mut out = format!("{sign}{:02}:{:02}", abs / 3_600, abs % 3_600 / 60);
    if !abs.is_multiple_of(60) {
        out.push_str(&format!(":{:02}", abs % 60));
    }
    out
}

/// A temporal value as `java.time` prints it — the form result values take
/// in the TCK and in Neo4j's own tests — `None` for others.
pub fn render(value: &P) -> Option<String> {
    render_with(value, false)
}

/// A temporal value as Cypher's `toString()` prints it (`10:00:00`, not
/// `10:00`), `None` for others.
pub fn to_cypher_string(value: &P) -> Option<String> {
    render_with(value, true)
}

fn render_with(value: &P, iso: bool) -> Option<String> {
    if let P::Duration(duration) = value {
        return Some(duration.to_cypher_string());
    }
    let parts = parts(value)?;
    let mut out = String::new();
    if let Some(date) = parts.date {
        out.push_str(&date_text(date));
        if parts.time.is_some() {
            out.push('T');
        }
    }
    if let Some(time) = parts.time {
        out.push_str(&time_text(time, iso));
    }
    if let Some(zone) = parts.zone {
        out.push_str(&offset_text(zone.offset));
        if let Some(tz) = zone.name {
            out.push_str(&format!("[{}]", tz.name()));
        }
    }
    Some(out)
}

/// A date's Cypher string form, `2015-07-21`.
pub fn date_string(days: i64) -> String {
    naive_date(days).map_or_else(|| format!("{days}d"), date_text)
}

pub fn valid_date(days: i64) -> bool {
    naive_date(days).is_some()
}

/// `YYYY-MM-DD` (or any ISO date form Cypher reads) as days since 1970-01-01.
#[cfg(test)]
pub fn parse_date(text: &str) -> Option<i64> {
    parse_date_text(text.trim()).map(epoch_days)
}

// ---------------------------------------------------------------------------
// Parsing

fn digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

fn number<T: std::str::FromStr>(text: &str) -> Option<T> {
    digits(text).then(|| text.parse().ok()).flatten()
}

fn weekday(day: u32) -> Option<Weekday> {
    (1..=7)
        .contains(&day)
        .then(|| Weekday::try_from((day - 1) as u8).ok())
        .flatten()
}

fn quarter_date(year: i32, quarter: u32, day: u32) -> Option<NaiveDate> {
    if !(1..=4).contains(&quarter) || day == 0 {
        return None;
    }
    let first = NaiveDate::from_ymd_opt(year, (quarter - 1) * 3 + 1, 1)?;
    let date = first.checked_add_days(Days::new(u64::from(day - 1)))?;
    ((date.month() - 1) / 3 == quarter - 1).then_some(date)
}

/// The ISO date forms: calendar (`2015-07-21`, `20150721`, `2015-07`),
/// week (`2015-W30-2`, `2015W302`), quarter (`2015-Q2-14`) and ordinal
/// (`2015-202`), with a 4-digit year or a signed one of any length.
fn parse_date_text(text: &str) -> Option<NaiveDate> {
    let (year, rest) = match text.as_bytes().first()? {
        b'+' | b'-' => {
            let end = text[1..]
                .find(|c: char| !c.is_ascii_digit())
                .map_or(text.len(), |at| at + 1);
            let year: i32 = number(&text[1..end])?;
            (
                if text.starts_with('-') { -year } else { year },
                &text[end..],
            )
        }
        _ => (number(text.get(..4)?)?, &text[4..]),
    };
    if rest.is_empty() {
        return NaiveDate::from_ymd_opt(year, 1, 1);
    }
    let (dashed, rest) = match rest.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, rest),
    };
    let split = |text: &str, short: usize| -> Option<(u32, Option<u32>)> {
        match text.split_once('-') {
            Some((major, minor)) if dashed => Some((number(major)?, Some(number(minor)?))),
            Some(_) => None,
            None if !dashed && text.len() > short => {
                Some((number(&text[..short])?, Some(number(&text[short..])?)))
            }
            None => Some((number(text)?, None)),
        }
    };
    if let Some(week) = rest.strip_prefix(['W', 'w']) {
        let (week, day) = split(week, 2)?;
        return NaiveDate::from_isoywd_opt(year, week, weekday(day.unwrap_or(1))?);
    }
    if let Some(quarter) = rest.strip_prefix(['Q', 'q']) {
        let (quarter, day) = split(quarter, 1)?;
        return quarter_date(year, quarter, day.unwrap_or(1));
    }
    if rest.len() == 3 && digits(rest) {
        return NaiveDate::from_yo_opt(year, number(rest)?);
    }
    let (month, day) = split(rest, 2)?;
    NaiveDate::from_ymd_opt(year, month, day.unwrap_or(1))
}

/// `+01:00`, `+0100`, `+01`, `-01:30:15` or `Z`, as seconds east.
fn parse_offset(text: &str) -> Option<i32> {
    if text.eq_ignore_ascii_case("z") {
        return Some(0);
    }
    let sign = match text.as_bytes().first()? {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let compact: String = text[1..].chars().filter(|c| *c != ':').collect();
    if !compact.len().is_multiple_of(2) || compact.len() > 6 || !digits(&compact) {
        return None;
    }
    let field = |at: usize| compact.get(at..at + 2).map_or(Some(0), number::<i32>);
    let (hours, minutes, seconds) = (field(0)?, field(2)?, field(4)?);
    (hours <= 18 && minutes < 60 && seconds < 60)
        .then_some(sign * (hours * 3_600 + minutes * 60 + seconds))
}

/// `+01:00` or `Europe/Stockholm`, as a `timezone` map entry gives it.
fn parse_zone(text: &str) -> Option<Zone> {
    if let Some(offset) = parse_offset(text) {
        return Some(Zone::fixed(offset));
    }
    Some(Zone::named(ZoneName::parse(text)?.0))
}

/// `21:40:32.142`, `214032.142`, `21:40`, `2140` or `21`.
fn parse_local_time(text: &str) -> Option<NaiveTime> {
    let text = text.strip_prefix(['T', 't']).unwrap_or(text);
    let (whole, fraction) = match text.find(['.', ',']) {
        Some(at) => (&text[..at], Some(&text[at + 1..])),
        None => (text, None),
    };
    let fields: Vec<u32> = if whole.contains(':') {
        whole
            .split(':')
            .map(|field| (field.len() <= 2).then(|| number(field)).flatten())
            .collect::<Option<_>>()?
    } else {
        if !whole.len().is_multiple_of(2) {
            return None;
        }
        (0..whole.len())
            .step_by(2)
            .map(|at| number(&whole[at..at + 2]))
            .collect::<Option<_>>()?
    };
    if fields.is_empty() || fields.len() > 3 || (fraction.is_some() && fields.len() != 3) {
        return None;
    }
    let nanos = match fraction {
        Some(fraction) if fraction.len() <= 9 => {
            number::<u32>(fraction)? * 10_u32.pow(9 - fraction.len() as u32)
        }
        Some(_) => return None,
        None => 0,
    };
    let field = |at: usize| fields.get(at).copied().unwrap_or(0);
    NaiveTime::from_hms_nano_opt(field(0), field(1), field(2), nanos)
}

/// A time with an optional offset and `[zone]`.
fn parse_time_text(text: &str) -> Option<(NaiveTime, Option<i32>, Option<Tz>)> {
    let (text, zone) = match text.strip_suffix(']') {
        Some(rest) => {
            let at = rest.rfind('[')?;
            (&rest[..at], Some(ZoneName::parse(&rest[at + 1..])?.0))
        }
        None => (text, None),
    };
    let (local, offset) = match text.find(['Z', 'z', '+', '-']) {
        Some(at) => (&text[..at], Some(parse_offset(&text[at..])?)),
        None => (text, None),
    };
    Some((parse_local_time(local)?, offset, zone))
}

/// `kind`'s ISO string form; a missing offset is UTC.
fn parse_text(kind: TemporalKind, text: &str) -> Outcome {
    let bad = || format!("{}() cannot parse '{text}' (SyntaxError)", kind.name());
    let trimmed = text.trim();
    let midnight = NaiveTime::MIN;
    let default_date = NaiveDate::from_ymd_opt(0, 1, 1).expect("year 0 exists");
    let (date, time) = if kind.has_date() {
        let body = trimmed.split('[').next().unwrap_or(trimmed);
        match body.find(['T', 't']) {
            Some(at) => (&trimmed[..at], Some(&trimmed[at + 1..])),
            None => (trimmed, None),
        }
    } else {
        ("", Some(trimmed))
    };
    let date = if kind.has_date() {
        parse_date_text(date).ok_or_else(bad)?
    } else {
        default_date
    };
    let (time, offset, name) = match time {
        Some(time) => parse_time_text(time).ok_or_else(bad)?,
        None => (midnight, None, None),
    };
    if !kind.has_zone() && (offset.is_some() || name.is_some()) {
        return Err(bad());
    }
    let zone = match (offset, name) {
        (Some(offset), Some(tz)) => Zone {
            offset,
            name: Some(tz),
        },
        (None, Some(tz)) => Zone::named(tz),
        (Some(offset), None) => Zone::fixed(offset),
        (None, None) => Zone::UTC,
    };
    if kind == TemporalKind::DateTime && zone.name.is_some() && offset.is_none() {
        // No preferred offset: let the zone choose.
        let resolved = resolve(
            date.and_time(time),
            Zone {
                offset: i32::MIN,
                ..zone
            },
        );
        return resolved.map(P::DateTime).ok_or_else(bad);
    }
    finish(kind, date, time, zone)
}

/// `P14DT16H12M`, `P5M1.5D`, `PT0.75M`, `P2012-02-02T14:37:21.545`, with
/// an optional sign before the `P`.
fn parse_duration(text: &str) -> Option<CypherDuration> {
    let text = text.trim();
    let (sign, text) = match text.as_bytes().first()? {
        b'-' => (-1_i64, &text[1..]),
        b'+' => (1, &text[1..]),
        _ => (1, text),
    };
    let body = text.strip_prefix(['P', 'p'])?;
    let duration = parse_unit_duration(body).or_else(|| parse_date_duration(body))?;
    if sign < 0 {
        duration.negated()
    } else {
        Some(duration)
    }
}

/// `nY nM nW nD T nH nM nS`; only the last unit may have a fraction, except
/// the seconds' own nanoseconds.
fn parse_unit_duration(body: &str) -> Option<CypherDuration> {
    let (date, time) = match body.find(['T', 't']) {
        Some(at) => (&body[..at], Some(&body[at + 1..])),
        None => (body, None),
    };
    if (date.is_empty() && time.is_none()) || time == Some("") {
        return None;
    }
    let mut amounts: Vec<(char, &str)> = Vec::new();
    for (is_time, section, units) in [(false, date, "YMWD"), (true, time.unwrap_or(""), "HMS")] {
        let mut rest = section;
        let mut allowed = units;
        while !rest.is_empty() {
            let at = rest.find(|c: char| c.is_ascii_alphabetic())?;
            let unit = rest[at..].chars().next()?.to_ascii_uppercase();
            let position = allowed.find(unit)?;
            allowed = &allowed[position + 1..];
            let unit = if is_time {
                unit.to_ascii_lowercase()
            } else {
                unit
            };
            amounts.push((unit, &rest[..at]));
            rest = &rest[at + 1..];
        }
    }
    let fractional = |text: &str| text.contains(['.', ',']);
    let value = |text: &str| -> Option<f64> {
        let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
        let (whole, fraction) = match unsigned.find(['.', ',']) {
            Some(at) => (&unsigned[..at], &unsigned[at + 1..]),
            None => (unsigned, "0"),
        };
        if !digits(whole) || !digits(fraction) {
            return None;
        }
        let parsed: f64 = format!("{whole}.{fraction}").parse().ok()?;
        Some(if text.starts_with('-') {
            -parsed
        } else {
            parsed
        })
    };
    // A fraction anywhere but in the seconds must end the duration.
    for (at, (unit, text)) in amounts.iter().enumerate() {
        if *unit != 's' && fractional(text) && at + 1 != amounts.len() {
            return None;
        }
    }
    let (mut months, mut days, mut seconds) = (0.0, 0.0, 0.0);
    let mut exact = true;
    let mut whole_seconds = 0_i64;
    let mut nanos = 0_i64;
    for (unit, text) in &amounts {
        if *unit != 's' && fractional(text) {
            exact = false;
        }
        match unit {
            'Y' => months += value(text)? * 12.0,
            'M' => months += value(text)?,
            'W' => days += value(text)? * 7.0,
            'D' => days += value(text)?,
            'h' => seconds += value(text)? * 3600.0,
            'm' => seconds += value(text)? * 60.0,
            's' => {
                let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
                let (whole, fraction) = match unsigned.find(['.', ',']) {
                    Some(at) => (&unsigned[..at], Some(&unsigned[at + 1..])),
                    None => (unsigned, None),
                };
                let negative = if text.starts_with('-') { -1 } else { 1 };
                whole_seconds = negative * number::<i64>(whole)?;
                if let Some(fraction) = fraction {
                    if fraction.len() > 9 {
                        return None;
                    }
                    nanos =
                        negative * number::<i64>(fraction)? * 10_i64.pow(9 - fraction.len() as u32);
                }
            }
            _ => return None,
        }
    }
    if exact {
        CypherDuration::new(
            months as i64,
            days as i64,
            (seconds as i64).checked_add(whole_seconds)?,
            nanos,
        )
    } else {
        CypherDuration::approximate(months, days, seconds + whole_seconds as f64, nanos as f64)
    }
}

/// `YYYY-MM-DDThh:mm:ss.f` (or without separators) as an amount of time.
fn parse_date_duration(body: &str) -> Option<CypherDuration> {
    let (date, time) = match body.find(['T', 't']) {
        Some(at) => (&body[..at], Some(&body[at + 1..])),
        None => (body, None),
    };
    let (mut months, mut days) = (0_i64, 0_i64);
    if !date.is_empty() {
        let compact: String = date.chars().filter(|c| *c != '-').collect();
        if compact.len() != 8 || !digits(&compact) {
            return None;
        }
        let (year, month, day): (i64, i64, i64) = (
            compact[..4].parse().ok()?,
            compact[4..6].parse().ok()?,
            compact[6..].parse().ok()?,
        );
        if month > 12 || day > 31 {
            return None;
        }
        months = year * 12 + month;
        days = day;
    }
    let (mut seconds, mut nanos) = (0, 0);
    if let Some(time) = time {
        let (whole, fraction) = match time.find(['.', ',']) {
            Some(at) => (&time[..at], Some(&time[at + 1..])),
            None => (time, None),
        };
        let fields: Vec<i64> = if whole.contains(':') {
            whole.split(':').map(number).collect::<Option<_>>()?
        } else {
            (0..whole.len())
                .step_by(2)
                .map(|at| whole.get(at..at + 2).and_then(number))
                .collect::<Option<_>>()?
        };
        let field = |at: usize| fields.get(at).copied().unwrap_or(0);
        if fields.is_empty() || field(0) > 24 || field(1) > 60 || field(2) > 60 {
            return None;
        }
        seconds = field(0) * 3600 + field(1) * 60 + field(2);
        if let Some(fraction) = fraction {
            if fraction.len() > 9 {
                return None;
            }
            nanos = number::<i64>(fraction)? * 10_i64.pow(9 - fraction.len() as u32);
        }
    }
    CypherDuration::new(months, days, seconds, nanos)
}

// ---------------------------------------------------------------------------
// Construction

/// `date('2015-07-21')`, `datetime(other)`, … — a string to parse or a
/// temporal value to convert.
pub fn construct(kind: TemporalKind, argument: &P) -> Outcome {
    if let P::String(text) = argument {
        return parse_text(kind, text);
    }
    let bad = || {
        Err(format!(
            "{}() cannot be made from {} (ProcedureCallFailed)",
            kind.name(),
            render(argument).unwrap_or_else(|| "this value".into())
        ))
    };
    let Some(source) = parts(argument) else {
        return bad();
    };
    let midnight = NaiveTime::MIN;
    let date = source.date.unwrap_or_default();
    match kind {
        TemporalKind::Date | TemporalKind::LocalDateTime | TemporalKind::DateTime
            if source.date.is_none() =>
        {
            bad()
        }
        TemporalKind::LocalTime | TemporalKind::Time | TemporalKind::LocalDateTime
            if source.time.is_none() =>
        {
            bad()
        }
        TemporalKind::DateTime if source.time.is_none() => bad(),
        TemporalKind::DateTime if matches!(argument, P::DateTime(_)) => Ok(argument.clone()),
        _ => finish(
            kind,
            date,
            source.time.unwrap_or(midnight),
            source.zone.unwrap_or(Zone::UTC),
        ),
    }
}

tokio::task_local! {
    static STATEMENT_NOW: NaiveDateTime;
}

/// Runs a statement with one clock reading for every `date()`, `time()`, …
/// in it: Neo4j's statement clock, so two calls in one statement agree.
pub async fn with_statement_clock<F: std::future::Future>(statement: F) -> F::Output {
    if STATEMENT_NOW.try_with(|_| ()).is_ok() {
        return statement.await;
    }
    STATEMENT_NOW.scope(Utc::now().naive_utc(), statement).await
}

/// `timestamp()`: the statement's clock in milliseconds since the epoch.
pub fn timestamp_millis() -> i64 {
    STATEMENT_NOW
        .try_with(|now| *now)
        .unwrap_or_else(|_| Utc::now().naive_utc())
        .and_utc()
        .timestamp_millis()
}

/// The statement's clock as `kind`, in `zone` (`+01:00` or a name) or UTC.
pub fn now(kind: TemporalKind, zone: Option<&str>) -> Outcome {
    let zone = match zone {
        Some(text) => parse_zone(text).ok_or_else(|| format!("unknown time zone '{text}'"))?,
        None => Zone::UTC,
    };
    let utc = STATEMENT_NOW
        .try_with(|now| *now)
        .unwrap_or_else(|_| Utc::now().naive_utc())
        .and_utc();
    let local = CypherDateTime::at_instant(utc.timestamp(), utc.timestamp_subsec_nanos(), zone)
        .and_then(CypherDateTime::local)
        .ok_or_else(|| out_of_range(kind))?;
    finish(kind, local.date(), local.time(), zone)
}

/// `duration('P1D')`, `duration({days: 1.5})`.
pub fn construct_duration(argument: &P) -> Outcome {
    match argument {
        P::String(text) => parse_duration(text)
            .map(P::Duration)
            .ok_or_else(|| format!("duration() cannot parse '{text}' (SyntaxError)")),
        P::Duration(_) => Ok(argument.clone()),
        _ => Err("duration() needs a string or a map (ProcedureCallFailed)".to_string()),
    }
}

pub fn build_duration(fields: &BTreeMap<String, P>) -> Outcome {
    const UNITS: [(&str, f64); 10] = [
        ("years", 12.0),
        ("months", 1.0),
        ("weeks", 7.0),
        ("days", 1.0),
        ("hours", 3600.0),
        ("minutes", 60.0),
        ("seconds", 1.0),
        ("milliseconds", 1e6),
        ("microseconds", 1e3),
        ("nanoseconds", 1.0),
    ];
    if fields.is_empty() {
        return Err("duration() needs at least one field".to_string());
    }
    let mut totals = [0_i64; 4];
    let mut approximate = [0.0_f64; 4];
    let mut exact = true;
    for (key, value) in fields {
        let Some(at) = UNITS
            .iter()
            .position(|(unit, _)| unit.eq_ignore_ascii_case(key))
        else {
            return Err(format!("duration() has no field {key}"));
        };
        let bucket = [0, 0, 1, 1, 2, 2, 2, 3, 3, 3][at];
        let scale = UNITS[at].1;
        match value {
            P::Integer(_) | P::SignedInteger(_) => {
                let integer = integer_value(value).ok_or("duration() field overflowed")?;
                totals[bucket] = integer
                    .checked_mul(scale as i64)
                    .and_then(|scaled| totals[bucket].checked_add(scaled))
                    .ok_or("duration() field overflowed")?;
                approximate[bucket] += integer as f64 * scale;
            }
            P::Float(value) => {
                exact = false;
                approximate[bucket] += value.0 * scale;
            }
            _ => return Err(format!("duration() field {key} must be a number")),
        }
    }
    let duration = if exact {
        CypherDuration::new(totals[0], totals[1], totals[2], totals[3])
    } else {
        CypherDuration::approximate(
            approximate[0],
            approximate[1],
            approximate[2],
            approximate[3],
        )
    };
    duration
        .map(P::Duration)
        .ok_or_else(|| "duration() overflowed".to_string())
}

fn integer_value(value: &P) -> Option<i64> {
    match value {
        P::Integer(value) => i64::try_from(*value).ok(),
        P::SignedInteger(value) => Some(*value),
        _ => None,
    }
}

/// The map keys a temporal builder takes, in the order Neo4j assigns them.
const FIELD_ORDER: [&str; 11] = [
    "year",
    "quarter",
    "month",
    "week",
    "ordinalDay",
    "dayOfQuarter",
    "dayOfWeek",
    "day",
    "hour",
    "minute",
    "second",
];
const OTHER_FIELDS: [&str; 9] = [
    "millisecond",
    "microsecond",
    "nanosecond",
    "timezone",
    "date",
    "time",
    "datetime",
    "epochSeconds",
    "epochMillis",
];

fn with_month_clamped(date: NaiveDate, year: i32, month: u32) -> Option<NaiveDate> {
    let mut day = date.day();
    loop {
        if let Some(date) = NaiveDate::from_ymd_opt(year, month, day) {
            return Some(date);
        }
        if day <= 28 || !(1..=12).contains(&month) {
            return None;
        }
        day -= 1;
    }
}

fn plus_days(date: NaiveDate, days: i64) -> Option<NaiveDate> {
    date.checked_add_signed(TimeDelta::try_days(days)?)
}

/// `IsoFields.WEEK_BASED_YEAR`: the same week number (53 becomes 52 in a
/// short year) and weekday in another week-based year.
fn with_week_year(date: NaiveDate, year: i32) -> Option<NaiveDate> {
    let mut week = date.iso_week().week();
    if week == 53 && NaiveDate::from_isoywd_opt(year, 53, Weekday::Mon).is_none() {
        week = 52;
    }
    NaiveDate::from_isoywd_opt(year, week, date.weekday())
}

fn day_of_quarter(date: NaiveDate) -> i64 {
    let first = NaiveDate::from_ymd_opt(date.year(), (date.month0() / 3) * 3 + 1, 1)
        .expect("first day of a quarter exists");
    (date - first).num_days() + 1
}

/// `date({year: 1984, week: 10})`, `datetime({date: d, hour: 12, timezone:
/// 'Europe/Stockholm'})`: Neo4j's temporal builder. A `date`, `time` or
/// `datetime` entry selects a base, the other fields override it in a fixed
/// order, and a `timezone` either moves the instant to that zone (when the
/// selected time had a zone of its own) or names the zone of the wall-clock
/// time built.
pub fn build(kind: TemporalKind, map: &BTreeMap<String, P>) -> Outcome {
    let mut fields: BTreeMap<&'static str, &P> = BTreeMap::new();
    for (key, value) in map {
        let Some(name) = FIELD_ORDER
            .iter()
            .chain(&OTHER_FIELDS)
            .find(|name| name.eq_ignore_ascii_case(key))
        else {
            return Err(format!("{}() has no field {key}", kind.name()));
        };
        fields.insert(name, value);
    }
    if fields.is_empty() {
        return Err(format!("{}() needs at least one field", kind.name()));
    }
    let bad = |what: &str| format!("{}() got an invalid {what} (ArgumentError)", kind.name());
    let int = |name: &str| -> Result<Option<i64>, String> {
        fields
            .get(name)
            .map(|value| integer_value(value).ok_or_else(|| bad(name)))
            .transpose()
    };
    let source = |name: &str| -> Result<Option<Parts>, String> {
        fields
            .get(name)
            .map(|value| parts(value).ok_or_else(|| bad(name)))
            .transpose()
    };
    let timezone = match fields.get("timezone") {
        Some(_) if !kind.has_zone() => {
            return Err(format!("{}() cannot have a timezone", kind.name()))
        }
        Some(P::String(text)) => Some(parse_zone(text).ok_or_else(|| bad("timezone"))?),
        Some(_) => return Err(bad("timezone")),
        None => None,
    };
    // A time without a date has an offset, not a zone: a named zone means
    // its offset now, never its offset on the placeholder date (year 0).
    let timezone = timezone.map(|zone| {
        if kind.has_date() {
            zone
        } else {
            Zone::fixed(zone.offset)
        }
    });
    let default_zone = timezone.unwrap_or(Zone::UTC);
    let midnight = NaiveTime::MIN;
    let default_date = NaiveDate::from_ymd_opt(0, 1, 1).expect("year 0 exists");
    let selecting_date = fields.contains_key("date");
    let selecting_time = fields.contains_key("time");
    let selecting_datetime = fields.contains_key("datetime");
    let epoch = match (int("epochSeconds")?, int("epochMillis")?) {
        (Some(seconds), _) => Some((seconds, 0)),
        (None, Some(millis)) => Some((
            millis.div_euclid(1_000),
            (millis.rem_euclid(1_000) * 1_000_000) as u32,
        )),
        (None, None) => None,
    };
    let (mut date, mut time, mut zone, selected_zone) = if let Some(base) = source("datetime")? {
        let date = match base.date {
            Some(date) => date,
            None if kind.has_date() => return Err(bad("datetime")),
            None => default_date,
        };
        (
            date,
            base.time.unwrap_or(midnight),
            base.zone.unwrap_or(default_zone),
            base.zone.is_some(),
        )
    } else if let Some((seconds, nanos)) = epoch {
        let local = CypherDateTime::at_instant(seconds, nanos, default_zone)
            .and_then(CypherDateTime::local)
            .ok_or_else(|| out_of_range(kind))?;
        (local.date(), local.time(), default_zone, false)
    } else {
        let (time, zone, selected_zone) = match source("time")? {
            Some(base) => (
                base.time.ok_or_else(|| bad("time"))?,
                base.zone.unwrap_or(default_zone),
                base.zone.is_some(),
            ),
            None => (midnight, default_zone, false),
        };
        let date = match source("date")? {
            Some(base) => base.date.ok_or_else(|| bad("date"))?,
            None => default_date,
        };
        (date, time, zone, selected_zone)
    };
    if !kind.has_date() {
        // Likewise the source's own offset.
        zone = Zone::fixed(zone.offset);
    }
    let has = |name: &str| fields.contains_key(name);
    if has("week") && !selecting_date && !selecting_datetime && epoch.is_none() {
        let year = int("year")?.unwrap_or(0);
        date = i32::try_from(year)
            .ok()
            .and_then(|year| NaiveDate::from_isoywd_opt(year, 1, Weekday::Mon))
            .ok_or_else(|| bad("year"))?;
    }
    let day_assigned = ["day", "week", "ordinalDay", "dayOfQuarter", "dayOfWeek"]
        .iter()
        .any(|name| has(name));
    let together = !day_assigned && (has("year") || has("month")) && kind.has_date();
    if together {
        let year = int("year")?.map_or(Some(date.year()), |year| i32::try_from(year).ok());
        let month = int("month")?.map_or(Some(date.month()), |month| u32::try_from(month).ok());
        date = year
            .zip(month)
            .and_then(|(year, month)| NaiveDate::from_ymd_opt(year, month, date.day()))
            .ok_or_else(|| bad(if has("year") { "year" } else { "month" }))?;
    }
    for name in FIELD_ORDER {
        let Some(value) = int(name)? else {
            continue;
        };
        if together && (name == "year" || name == "month") {
            continue;
        }
        let value32 = i32::try_from(value).ok();
        let unsigned = u32::try_from(value).ok();
        let changed = match name {
            "year" if has("week") => value32.and_then(|year| with_week_year(date, year)),
            "year" => value32.and_then(|year| with_month_clamped(date, year, date.month())),
            "quarter" => (1..=4)
                .contains(&value)
                .then(|| {
                    let month = date.month0() % 3 + (value as u32 - 1) * 3 + 1;
                    with_month_clamped(date, date.year(), month)
                })
                .flatten(),
            "month" => unsigned.and_then(|month| with_month_clamped(date, date.year(), month)),
            "week" => (1..=53)
                .contains(&value)
                .then(|| plus_days(date, (value - i64::from(date.iso_week().week())) * 7))
                .flatten(),
            "ordinalDay" => unsigned.and_then(|day| date.with_ordinal(day)),
            "dayOfQuarter" => (1..=92)
                .contains(&value)
                .then(|| plus_days(date, value - day_of_quarter(date)))
                .flatten()
                .filter(|moved| moved.month0() / 3 == date.month0() / 3),
            "dayOfWeek" => (1..=7)
                .contains(&value)
                .then(|| plus_days(date, value - i64::from(date.weekday().number_from_monday())))
                .flatten(),
            "day" => unsigned.and_then(|day| date.with_day(day)),
            _ => {
                time = match name {
                    "hour" => unsigned.and_then(|hour| time.with_hour(hour)),
                    "minute" => unsigned.and_then(|minute| time.with_minute(minute)),
                    _ => unsigned.and_then(|second| time.with_second(second)),
                }
                .ok_or_else(|| bad(name))?;
                continue;
            }
        };
        date = changed.ok_or_else(|| bad(name))?;
    }
    let (ms, us, ns) = (int("millisecond")?, int("microsecond")?, int("nanosecond")?);
    if ms.is_some() || us.is_some() || ns.is_some() {
        let micro_limit = if ms.is_some() { 1_000 } else { 1_000_000 };
        let nano_limit = if us.is_some() {
            1_000
        } else if ms.is_some() {
            1_000_000
        } else {
            NANOS_PER_SECOND
        };
        let (ms, us, ns) = (ms.unwrap_or(0), us.unwrap_or(0), ns.unwrap_or(0));
        if !(0..1_000).contains(&ms) {
            return Err(bad("millisecond"));
        }
        if !(0..micro_limit).contains(&us) {
            return Err(bad("microsecond"));
        }
        if !(0..nano_limit).contains(&ns) {
            return Err(bad("nanosecond"));
        }
        time = time
            .with_nanosecond((ms * 1_000_000 + us * 1_000 + ns) as u32)
            .ok_or_else(|| bad("nanosecond"))?;
    }
    if let Some(target) = timezone {
        if ((selecting_time || selecting_datetime) && selected_zone) || epoch.is_some() {
            let instant = resolve(date.and_time(time), zone).ok_or_else(|| out_of_range(kind))?;
            let moved = CypherDateTime::at_instant(instant.seconds, instant.nanos, target)
                .ok_or_else(|| out_of_range(kind))?;
            let local = moved.local().ok_or_else(|| out_of_range(kind))?;
            date = local.date();
            time = local.time();
            zone = moved.zone();
        } else {
            zone = target;
        }
    }
    finish(kind, date, time, zone)
}

// ---------------------------------------------------------------------------
// Fields

/// `d.year`, `t.offset`, `dur.minutesOfHour`, … (case-insensitive). `Err`
/// for a field the value does not have.
pub fn field(value: &P, name: &str) -> Result<P, String> {
    let missing = || {
        Err(format!(
            "{} has no field {name}",
            render(value).unwrap_or_else(|| "the value".into())
        ))
    };
    let int = |value: i64| Ok(P::from_i64(value));
    if let P::Duration(duration) = value {
        return duration.field(name).map_or_else(missing, int);
    }
    let Some(parts) = parts(value) else {
        return missing();
    };
    let lower = name.to_ascii_lowercase();
    if let Some(date) = parts.date {
        let value = match lower.as_str() {
            "year" => Some(i64::from(date.year())),
            "quarter" => Some(i64::from(date.month0() / 3 + 1)),
            "month" => Some(i64::from(date.month())),
            "week" => Some(i64::from(date.iso_week().week())),
            "weekyear" => Some(i64::from(date.iso_week().year())),
            "day" => Some(i64::from(date.day())),
            "ordinalday" => Some(i64::from(date.ordinal())),
            "dayofquarter" => Some(day_of_quarter(date)),
            "dayofweek" | "weekday" => Some(i64::from(date.weekday().number_from_monday())),
            _ => None,
        };
        if let Some(value) = value {
            return int(value);
        }
    }
    if let Some(time) = parts.time {
        let nanos = i64::from(time.nanosecond());
        let value = match lower.as_str() {
            "hour" => Some(i64::from(time.hour())),
            "minute" => Some(i64::from(time.minute())),
            "second" => Some(i64::from(time.second())),
            "millisecond" => Some(nanos / 1_000_000),
            "microsecond" => Some(nanos / 1_000),
            "nanosecond" => Some(nanos),
            _ => None,
        };
        if let Some(value) = value {
            return int(value);
        }
    }
    if let Some(zone) = parts.zone {
        match lower.as_str() {
            "timezone" => {
                return Ok(P::String(zone.name.map_or_else(
                    || offset_text(zone.offset),
                    |tz| tz.name().to_string(),
                )))
            }
            "offset" => return Ok(P::String(offset_text(zone.offset))),
            "offsetminutes" => return int(i64::from(zone.offset / 60)),
            "offsetseconds" => return int(i64::from(zone.offset)),
            _ => {}
        }
    }
    if let P::DateTime(value) = value {
        // `toEpochMilli() / 1000`: Java's division truncates toward zero.
        match lower.as_str() {
            "epochseconds" => return int(value.epoch_millis() / 1_000),
            "epochmillis" => return int(value.epoch_millis()),
            _ => {}
        }
    }
    missing()
}

// ---------------------------------------------------------------------------
// Order and arithmetic

/// `<` between two temporal values: `Some` only for two of the same type,
/// and never for durations, which Cypher does not compare.
pub fn compare(left: &P, right: &P) -> Option<Ordering> {
    match (left, right) {
        (P::Date(a), P::Date(b)) => Some(a.cmp(b)),
        (P::LocalTime(a), P::LocalTime(b)) => Some(a.cmp(b)),
        (P::Time(a), P::Time(b)) => Some(a.cmp(b)),
        (P::LocalDateTime(a), P::LocalDateTime(b)) => Some(a.cmp(b)),
        (P::DateTime(a), P::DateTime(b)) => Some(a.cmp(b)),
        _ => None,
    }
}

/// Where a temporal value sorts among types: DATETIME < LOCAL DATETIME <
/// DATE < ZONED TIME < LOCAL TIME < DURATION.
pub fn rank(value: &P) -> Option<u8> {
    Some(match value {
        P::DateTime(_) => 0,
        P::LocalDateTime(_) => 1,
        P::Date(_) => 2,
        P::Time(_) => 3,
        P::LocalTime(_) => 4,
        P::Duration(_) => 5,
        _ => return None,
    })
}

fn plus_months(date: NaiveDate, months: i64) -> Option<NaiveDate> {
    let amount = Months::new(u32::try_from(months.unsigned_abs()).ok()?);
    if months < 0 {
        date.checked_sub_months(amount)
    } else {
        date.checked_add_months(amount)
    }
}

/// `value + duration` (`sign` 1) or `value - duration` (`sign` -1), unit by
/// unit as `DurationValue.addTo` does: months and days on the calendar,
/// then seconds and nanoseconds on the clock (whole days only, for a date).
fn shift(value: &P, duration: CypherDuration, sign: i64) -> Option<P> {
    let months = duration.months.checked_mul(sign)?;
    let days = duration.days.checked_mul(sign)?;
    let seconds = duration.seconds.checked_mul(sign)?;
    let nanos = i64::from(duration.nanos) * sign;
    let clock = TimeDelta::try_seconds(seconds)? + TimeDelta::nanoseconds(nanos);
    Some(match value {
        P::Date(epoch) => {
            let date = plus_months(naive_date(*epoch)?, months)?;
            let date = plus_days(plus_days(date, days)?, seconds / SECONDS_PER_DAY)?;
            P::Date(epoch_days(date))
        }
        P::LocalTime(nanos_of_day) => {
            P::LocalTime((nanos_of_day + sign * duration.nanos_of_day()).rem_euclid(NANOS_PER_DAY))
        }
        P::Time(time) => P::Time(CypherTime {
            nanos_of_day: (time.nanos_of_day + sign * duration.nanos_of_day())
                .rem_euclid(NANOS_PER_DAY),
            offset_seconds: time.offset_seconds,
        }),
        P::LocalDateTime(_) => {
            let parts = parts(value)?;
            let date = plus_days(plus_months(parts.date?, months)?, days)?;
            let local = date
                .and_time(parts.time?)
                .checked_add_signed(clock)?
                .and_utc();
            P::LocalDateTime(CypherLocalDateTime {
                seconds: local.timestamp(),
                nanos: local.timestamp_subsec_nanos(),
            })
        }
        P::DateTime(datetime) => {
            let local = datetime.local()?;
            let date = plus_days(plus_months(local.date(), months)?, days)?;
            let moved = resolve(date.and_time(local.time()), datetime.zone())?;
            let instant =
                DateTime::from_timestamp(moved.seconds, moved.nanos)?.checked_add_signed(clock)?;
            P::DateTime(CypherDateTime::at_instant(
                instant.timestamp(),
                instant.timestamp_subsec_nanos(),
                moved.zone(),
            )?)
        }
        _ => return None,
    })
}

/// `a + b` when either side is temporal; `None` when neither is.
pub fn add(left: &P, right: &P) -> Option<Outcome> {
    let overflow = || "temporal arithmetic overflowed".to_string();
    Some(match (left, right) {
        (P::Duration(a), P::Duration(b)) => a.checked_add(*b).map(P::Duration).ok_or_else(overflow),
        (P::Duration(duration), value) | (value, P::Duration(duration))
            if parts(value).is_some() =>
        {
            shift(value, *duration, 1).ok_or_else(overflow)
        }
        _ if is_temporal(left) || is_temporal(right) => {
            Err("+ needs a temporal value and a duration, or two durations (TypeError)".to_string())
        }
        _ => return None,
    })
}

/// `a - b` when either side is temporal; `None` when neither is.
pub fn subtract(left: &P, right: &P) -> Option<Outcome> {
    let overflow = || "temporal arithmetic overflowed".to_string();
    Some(match (left, right) {
        (P::Duration(a), P::Duration(b)) => b
            .negated()
            .and_then(|b| a.checked_add(b))
            .map(P::Duration)
            .ok_or_else(overflow),
        (value, P::Duration(duration)) if parts(value).is_some() => {
            shift(value, *duration, -1).ok_or_else(overflow)
        }
        _ if is_temporal(left) || is_temporal(right) => {
            Err("- needs a temporal value and a duration, or two durations (TypeError)".to_string())
        }
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Truncation

/// `date.truncate('month', d, {day: 5})` and its siblings.
pub fn truncate(
    kind: TemporalKind,
    unit: &str,
    value: &P,
    fields: &BTreeMap<String, P>,
) -> Outcome {
    let source =
        parts(value).ok_or_else(|| format!("{}.truncate() needs a temporal value", kind.name()))?;
    let cannot = || {
        format!(
            "cannot truncate {} to {unit} as a {}",
            render(value).unwrap_or_default(),
            kind.name()
        )
    };
    let midnight = NaiveTime::MIN;
    let unit_lower = unit.to_ascii_lowercase();
    let date_unit = matches!(
        unit_lower.as_str(),
        "millennium"
            | "century"
            | "decade"
            | "year"
            | "weekyear"
            | "quarter"
            | "month"
            | "week"
            | "day"
    );
    let date = match (kind.has_date(), source.date) {
        (true, Some(date)) => date,
        (true, None) => return Err(cannot()),
        (false, _) => NaiveDate::default(),
    };
    let (date, mut time) = if date_unit {
        if !kind.has_date() && unit_lower != "day" {
            return Err(cannot());
        }
        let year = date.year();
        let first_of_year = |year: i32| NaiveDate::from_ymd_opt(year, 1, 1);
        let truncated = match unit_lower.as_str() {
            "millennium" => first_of_year(year / 1000 * 1000),
            "century" => first_of_year(year / 100 * 100),
            "decade" => first_of_year(year / 10 * 10),
            "year" => first_of_year(year),
            "weekyear" => NaiveDate::from_isoywd_opt(date.iso_week().year(), 1, Weekday::Mon),
            "quarter" => NaiveDate::from_ymd_opt(year, date.month0() / 3 * 3 + 1, 1),
            "month" => date.with_day(1),
            "week" => plus_days(date, -i64::from(date.weekday().num_days_from_monday())),
            _ => Some(date),
        };
        (truncated.ok_or_else(cannot)?, midnight)
    } else {
        if kind == TemporalKind::Date
            || (kind.has_date() && !matches!(value, P::DateTime(_) | P::LocalDateTime(_)))
        {
            return Err(cannot());
        }
        let time = source.time.unwrap_or(midnight);
        let nanos = time_nanos(time);
        let step = match unit_lower.as_str() {
            "hour" => 3_600 * NANOS_PER_SECOND,
            "minute" => 60 * NANOS_PER_SECOND,
            "second" => NANOS_PER_SECOND,
            "millisecond" => 1_000_000,
            "microsecond" => 1_000,
            _ => return Err(format!("unknown truncation unit {unit}")),
        };
        (date, nano_time(nanos - nanos % step).ok_or_else(cannot)?)
    };
    let mut zone = source.zone.unwrap_or(Zone::UTC);
    let mut fields = fields.clone();
    if fields.is_empty() {
        return finish(kind, date, time, zone);
    }
    if let Some(timezone) = fields.get("timezone") {
        let P::String(text) = timezone else {
            return Err(format!(
                "{}.truncate() got an invalid timezone",
                kind.name()
            ));
        };
        zone = parse_zone(text)
            .ok_or_else(|| format!("{}.truncate() got an invalid timezone", kind.name()))?;
    }
    // A unit that keeps milliseconds (or microseconds) folds a smaller
    // subsecond override into them instead of replacing them.
    let take = |fields: &mut BTreeMap<String, P>, name: &str| -> Result<Option<i64>, String> {
        let key = fields
            .keys()
            .find(|key| key.eq_ignore_ascii_case(name))
            .cloned();
        key.and_then(|key| fields.remove(&key))
            .map(|value| integer_value(&value).ok_or_else(|| format!("invalid {name}")))
            .transpose()
    };
    let has = |fields: &BTreeMap<String, P>, name: &str| {
        fields.keys().any(|key| key.eq_ignore_ascii_case(name))
    };
    let kept = match unit_lower.as_str() {
        "millisecond" if has(&fields, "microsecond") || has(&fields, "nanosecond") => {
            Some((time.nanosecond() / 1_000_000) as i64 * 1_000_000)
        }
        "microsecond" if has(&fields, "nanosecond") => {
            Some((time.nanosecond() / 1_000) as i64 * 1_000)
        }
        _ => None,
    };
    if let Some(kept) = kept {
        let micros = if unit_lower == "millisecond" {
            take(&mut fields, "microsecond")?.unwrap_or(0)
        } else {
            0
        };
        let nanos = take(&mut fields, "nanosecond")?.unwrap_or(0);
        time = time
            .with_nanosecond((kept + micros * 1_000 + nanos) as u32)
            .ok_or_else(|| format!("{}.truncate() got an invalid subsecond", kind.name()))?;
    }
    let truncated = finish(kind, date, time, zone)?;
    if fields.is_empty() {
        return Ok(truncated);
    }
    fields.insert(kind.selector().to_string(), truncated);
    build(kind, &fields)
}

// ---------------------------------------------------------------------------
// duration.between

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Between {
    /// `duration.between`: months, then days, then the rest.
    Duration,
    Months,
    Days,
    Seconds,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Unit {
    Months,
    Days,
    Seconds,
    Nanos,
}

/// `java.time`'s `from.until(to, unit)` after Neo4j's attach rules: a
/// value missing a time, date or zone the other has borrows it.
fn until(mut from: Parts, mut to: Parts, unit: Unit) -> Result<i64, String> {
    let midnight = NaiveTime::MIN;
    if matches!(unit, Unit::Seconds | Unit::Nanos) || from.time.is_some() != to.time.is_some() {
        from.time.get_or_insert(midnight);
        to.time.get_or_insert(midnight);
    }
    if from.date.is_none() {
        from.date = to.date;
    } else if to.date.is_none() {
        to.date = from.date;
    }
    let time_only = from.date.is_none();
    let strip = |zone: Zone| {
        if time_only {
            Zone::fixed(zone.offset)
        } else {
            zone
        }
    };
    if from.zone.is_none() {
        from.zone = to.zone.map(strip);
    } else if to.zone.is_none() {
        to.zone = from.zone.map(strip);
    }
    let overflow = || "duration.between() overflowed".to_string();
    let (Some(from_time), Some(to_time)) = (from.time, to.time) else {
        // Two dates.
        let (from_date, to_date) = (
            from.date.ok_or_else(overflow)?,
            to.date.ok_or_else(overflow)?,
        );
        return Ok(match unit {
            Unit::Months => months_until(from_date, to_date),
            _ => (to_date - from_date).num_days(),
        });
    };
    let (Some(from_date), Some(to_date)) = (from.date, to.date) else {
        // Two times of day; the second moved to the first's offset.
        if matches!(unit, Unit::Months | Unit::Days) {
            return Err("duration.between() of two times has no months or days".to_string());
        }
        let shift = match (from.zone, to.zone) {
            (Some(from), Some(to)) => i64::from(from.offset - to.offset) * NANOS_PER_SECOND,
            _ => 0,
        };
        let to_nanos = (time_nanos(to_time) + shift).rem_euclid(NANOS_PER_DAY);
        let nanos = to_nanos - time_nanos(from_time);
        return Ok(if unit == Unit::Seconds {
            nanos / NANOS_PER_SECOND
        } else {
            nanos
        });
    };
    let mut from_local = from_date.and_time(from_time);
    let mut to_local = to_date.and_time(to_time);
    if let (Some(from_zone), Some(to_zone)) = (from.zone, to.zone) {
        let from_instant = resolve(from_local, from_zone).ok_or_else(overflow)?;
        let to_instant = resolve(to_local, to_zone).ok_or_else(overflow)?;
        if matches!(unit, Unit::Seconds | Unit::Nanos) {
            let nanos = (i128::from(to_instant.seconds) - i128::from(from_instant.seconds))
                * i128::from(NANOS_PER_SECOND)
                + (i128::from(to_instant.nanos) - i128::from(from_instant.nanos));
            let value = if unit == Unit::Seconds {
                nanos / i128::from(NANOS_PER_SECOND)
            } else {
                nanos
            };
            return i64::try_from(value).map_err(|_| overflow());
        }
        // Calendar units: the end moved to the start's zone.
        let moved =
            CypherDateTime::at_instant(to_instant.seconds, to_instant.nanos, from_instant.zone())
                .ok_or_else(overflow)?;
        from_local = from_instant.local().ok_or_else(overflow)?;
        to_local = moved.local().ok_or_else(overflow)?;
    }
    match unit {
        Unit::Months | Unit::Days => {
            let mut end = to_local.date();
            if end > from_local.date() && to_local.time() < from_local.time() {
                end = plus_days(end, -1).ok_or_else(overflow)?;
            } else if end < from_local.date() && to_local.time() > from_local.time() {
                end = plus_days(end, 1).ok_or_else(overflow)?;
            }
            Ok(if unit == Unit::Months {
                months_until(from_local.date(), end)
            } else {
                (end - from_local.date()).num_days()
            })
        }
        _ => {
            let nanos = (to_local - from_local)
                .num_nanoseconds()
                .ok_or_else(overflow)?;
            Ok(if unit == Unit::Seconds {
                nanos / NANOS_PER_SECOND
            } else {
                nanos
            })
        }
    }
}

/// `LocalDate.until(end, MONTHS)`: whole months, a partial one dropped.
fn months_until(from: NaiveDate, to: NaiveDate) -> i64 {
    let packed = |date: NaiveDate| {
        (i64::from(date.year()) * 12 + i64::from(date.month0())) * 32 + i64::from(date.day())
    };
    (packed(to) - packed(from)) / 32
}

/// `duration.between(a, b)`, `duration.inMonths(a, b)`, … .
pub fn between(which: Between, from: &P, to: &P) -> Outcome {
    let need = || "duration.between() needs two temporal values".to_string();
    let (from_parts, to_parts) = (parts(from).ok_or_else(need)?, parts(to).ok_or_else(need)?);
    let overflow = || "duration.between() overflowed".to_string();
    let duration = |months, days, nanos: i64| {
        CypherDuration::new(months, days, 0, nanos)
            .map(P::Duration)
            .ok_or_else(overflow)
    };
    match which {
        Between::Months => {
            if from_parts.date.is_none() || to_parts.date.is_none() {
                return duration(0, 0, 0);
            }
            duration(until(from_parts, to_parts, Unit::Months)?, 0, 0)
        }
        Between::Days => {
            if from_parts.date.is_none() || to_parts.date.is_none() {
                return duration(0, 0, 0);
            }
            duration(0, until(from_parts, to_parts, Unit::Days)?, 0)
        }
        Between::Seconds => {
            // `durationInSecondsAndNanos`: whole seconds, then the
            // nanosecond difference given the seconds' sign.
            let (from_parts, to_parts, negate) =
                if from_parts.zone.is_some() && to_parts.zone.is_none() {
                    (to_parts, from_parts, true)
                } else {
                    (from_parts, to_parts, false)
                };
            let seconds = until(from_parts, to_parts, Unit::Seconds)?;
            let nano = |parts: &Parts| parts.time.map_or(0, |time| i64::from(time.nanosecond()));
            let mut nanos = nano(&to_parts) - nano(&from_parts);
            let under_a_second = seconds == 0
                && match (from_parts.time, to_parts.time) {
                    (Some(a), Some(b)) => a.second() != b.second(),
                    _ => false,
                };
            if nanos < 0 && (seconds > 0 || under_a_second) {
                nanos += NANOS_PER_SECOND;
            } else if nanos > 0 && (seconds < 0 || under_a_second) {
                nanos -= NANOS_PER_SECOND;
            }
            let (seconds, nanos) = if negate {
                (-seconds, -nanos)
            } else {
                (seconds, nanos)
            };
            CypherDuration::new(0, 0, seconds, nanos)
                .map(P::Duration)
                .ok_or_else(overflow)
        }
        Between::Duration => {
            let (mut months, mut days) = (0, 0);
            let mut start = from.clone();
            if from_parts.date.is_some() && to_parts.date.is_some() {
                months = until(from_parts, to_parts, Unit::Months)?;
                start = shift(
                    &start,
                    CypherDuration::new(months, 0, 0, 0).ok_or_else(overflow)?,
                    1,
                )
                .ok_or_else(overflow)?;
                days = until(parts(&start).ok_or_else(overflow)?, to_parts, Unit::Days)?;
                start = shift(
                    &start,
                    CypherDuration::new(0, days, 0, 0).ok_or_else(overflow)?,
                    1,
                )
                .ok_or_else(overflow)?;
            }
            let nanos = until(parts(&start).ok_or_else(overflow)?, to_parts, Unit::Nanos)?;
            duration(months, days, nanos)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(entries: &[(&str, P)]) -> BTreeMap<String, P> {
        entries
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone()))
            .collect()
    }

    fn int(value: i64) -> P {
        P::from_i64(value)
    }

    fn text(value: &str) -> P {
        P::String(value.to_string())
    }

    fn shown(value: Outcome) -> String {
        render(&value.unwrap()).unwrap()
    }

    #[test]
    fn parses_prints_and_orders_like_cypher() {
        let berlin = CypherDateTime::parse("2015-07-21T21:40:32.142+01:00").unwrap();
        assert_eq!(berlin.to_cypher_string(), "2015-07-21T21:40:32.142+01:00");
        assert_eq!(berlin.epoch_millis(), 1_437_511_232_142);
        assert_eq!(field(&P::DateTime(berlin), "hour"), Ok(P::Integer(21)));
        assert_eq!(
            field(&P::DateTime(berlin), "offset"),
            Ok(P::String("+01:00".into()))
        );
        // The same instant written in UTC: not equal, and since UTC is west
        // of +01:00 it sorts first.
        let utc = CypherDateTime::parse("2015-07-21T20:40:32.142Z").unwrap();
        assert_eq!(utc.epoch_millis(), berlin.epoch_millis());
        assert_ne!(utc, berlin);
        assert!(utc < berlin);
        for same in ["2015-07-21T21:40:32.142+0100", "2015-07-21T21:40:32.142+01"] {
            assert_eq!(CypherDateTime::parse(same), Some(berlin), "{same}");
        }
        assert_eq!(
            CypherDateTime::parse("1969-12-31").unwrap().seconds,
            -86_400
        );
        for bad in [
            "",
            "2015-13-01",
            "2015-07-21T25:00",
            "2015-07-21T10:00+25:00",
            "x",
        ] {
            assert_eq!(CypherDateTime::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn parses_every_iso_form_the_tck_uses() {
        for (input, expected) in [
            ("20150721", "2015-07-21"),
            ("201507", "2015-07-01"),
            ("2015-W30-2", "2015-07-21"),
            ("2015W302", "2015-07-21"),
            ("2015-W30", "2015-07-20"),
            ("2015202", "2015-07-21"),
            ("2015-202", "2015-07-21"),
            ("2015", "2015-01-01"),
        ] {
            assert_eq!(
                shown(parse_text(TemporalKind::Date, input)),
                expected,
                "{input}"
            );
        }
        for (input, expected) in [
            ("214032.142", "21:40:32.142"),
            ("2140", "21:40"),
            ("21", "21:00"),
        ] {
            assert_eq!(shown(parse_text(TemporalKind::LocalTime, input)), expected);
        }
        for (input, expected) in [
            ("214032-0100", "21:40:32-01:00"),
            ("2140-00:00", "21:40Z"),
            ("22+18:00", "22:00+18:00"),
        ] {
            assert_eq!(shown(parse_text(TemporalKind::Time, input)), expected);
        }
        for (input, expected) in [
            ("2015-W30T2140-02", "2015-07-20T21:40-02:00"),
            (
                "2015-07-21T21:40:32.142[Europe/London]",
                "2015-07-21T21:40:32.142+01:00[Europe/London]",
            ),
            (
                "2015-07-21T21:40:32.142+0845[Australia/Eucla]",
                "2015-07-21T21:40:32.142+08:45[Australia/Eucla]",
            ),
        ] {
            assert_eq!(shown(parse_text(TemporalKind::DateTime, input)), expected);
        }
        for (input, expected) in [
            ("P14DT16H12M", "P14DT16H12M"),
            ("P5M1.5D", "P5M1DT12H"),
            ("P0.75M", "P22DT19H51M49.5S"),
            ("PT0.75M", "PT45S"),
            ("P2.5W", "P17DT12H"),
            ("P12Y5M14DT16H12M70S", "P12Y5M14DT16H13M10S"),
            ("P2012-02-02T14:37:21.545", "P2012Y2M2DT14H37M21.545S"),
        ] {
            assert_eq!(shown(construct_duration(&text(input))), expected, "{input}");
        }
    }

    #[test]
    fn builds_from_maps_like_neo4j() {
        let date = |entries: &[(&str, P)]| shown(build(TemporalKind::Date, &map(entries)));
        assert_eq!(date(&[("year", int(1817)), ("week", int(1))]), "1816-12-30");
        assert_eq!(
            date(&[
                ("year", int(1984)),
                ("quarter", int(3)),
                ("dayOfQuarter", int(45))
            ]),
            "1984-08-14"
        );
        assert_eq!(
            date(&[("year", int(1984)), ("ordinalDay", int(202))]),
            "1984-07-20"
        );
        let base = P::Date(parse_date("1816-12-30").unwrap());
        assert_eq!(
            date(&[("date", base), ("week", int(2)), ("dayOfWeek", int(3))]),
            "1817-01-08"
        );
        assert_eq!(
            shown(build(
                TemporalKind::LocalTime,
                &map(&[
                    ("hour", int(12)),
                    ("minute", int(31)),
                    ("second", int(14)),
                    ("nanosecond", int(789)),
                    ("millisecond", int(123)),
                    ("microsecond", int(456)),
                ])
            )),
            "12:31:14.123456789"
        );
        // A zoned time moved to another zone keeps its instant; a local one
        // just gets the zone.
        let time = build(
            TemporalKind::Time,
            &map(&[
                ("hour", int(12)),
                ("minute", int(31)),
                ("second", int(14)),
                ("microsecond", int(645_876)),
                ("timezone", text("+01:00")),
            ]),
        )
        .unwrap();
        let fields = map(&[
            ("year", int(1984)),
            ("month", int(10)),
            ("day", int(11)),
            ("time", time),
            ("second", int(42)),
            ("timezone", text("Pacific/Honolulu")),
        ]);
        assert_eq!(
            shown(build(TemporalKind::DateTime, &fields)),
            "1984-10-11T01:31:42.645876-10:00[Pacific/Honolulu]"
        );
        assert_eq!(
            shown(build_duration(&map(&[(
                "days",
                P::Float(crate::QueryFloat(1.5))
            )]))),
            "P1DT12H"
        );
    }

    #[test]
    fn arithmetic_truncation_and_between_follow_java_time() {
        let datetime = |text: &str| parse_text(TemporalKind::DateTime, text).unwrap();
        let duration = |text: &str| construct_duration(&P::String(text.into())).unwrap();
        let jan31 = P::Date(parse_date("2001-01-31").unwrap());
        assert_eq!(shown(add(&jan31, &duration("P1M")).unwrap()), "2001-02-28");
        assert_eq!(
            shown(subtract(&duration("PT1S"), &duration("PT0.5S")).unwrap()),
            "PT0.5S"
        );
        assert_eq!(
            duration("-PT0.5S"),
            P::Duration(CypherDuration::new(0, 0, -1, 500_000_000).unwrap())
        );
        assert_eq!(render(&duration("-PT0.5S")).unwrap(), "PT-0.5S");
        let stockholm = datetime("2017-10-28T12:00[Europe/Stockholm]");
        assert_eq!(
            shown(add(&stockholm, &duration("P1D")).unwrap()),
            "2017-10-29T12:00+01:00[Europe/Stockholm]"
        );
        assert_eq!(
            shown(add(&stockholm, &duration("PT24H")).unwrap()),
            "2017-10-29T11:00+01:00[Europe/Stockholm]"
        );
        assert_eq!(
            shown(truncate(
                TemporalKind::Date,
                "weekYear",
                &P::Date(parse_date("2017-01-01").unwrap()),
                &BTreeMap::new()
            )),
            "2016-01-04"
        );
        assert_eq!(
            shown(between(
                Between::Duration,
                &datetime("2017-10-28T00:00[Europe/Stockholm]"),
                &datetime("2017-10-29T04:00[Europe/Stockholm]")
            )),
            "P1DT5H"
        );
        assert_eq!(
            shown(between(
                Between::Seconds,
                &P::LocalTime(14 * 3_600 * NANOS_PER_SECOND),
                &P::LocalTime(16 * 3_600 * NANOS_PER_SECOND + 30 * 60 * NANOS_PER_SECOND)
            )),
            "PT2H30M"
        );
        assert_eq!(compare(&duration("P1D"), &duration("P1D")), None);
        // `toString()` is ISO: seconds always, the fraction minimal.
        let half = parse_text(TemporalKind::LocalDateTime, "2015-07-21T10:00:00.5").unwrap();
        assert_eq!(render(&half).unwrap(), "2015-07-21T10:00:00.500");
        assert_eq!(to_cypher_string(&half).unwrap(), "2015-07-21T10:00:00.5");
        assert_eq!(
            to_cypher_string(&datetime("2024-03-01T10:00+01:00")).unwrap(),
            "2024-03-01T10:00:00+01:00"
        );
    }
}
