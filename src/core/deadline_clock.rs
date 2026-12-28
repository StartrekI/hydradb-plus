//! A coarse monotonic clock for query deadlines. One thread stores the time
//! every millisecond while any deadline is armed, so checking a deadline —
//! per row and per edge — is an atomic load: no clock read per check, and no
//! timer task per query (a spawn, a timer registration and usually a wake of
//! another worker, ~1.3 µs of a 5 µs cached query). Seastar's `lowres_clock`
//! and Linux's `CLOCK_MONOTONIC_COARSE` serve timeouts the same way.
//!
//! The stored time only ever lags the real one — by a tick, or by the wake-up
//! after the thread was parked — so a deadline is never seen early, and the
//! caller confirms with the real clock before failing a query. With nothing
//! armed for `LINGER_TICKS` the thread parks: an idle process takes no
//! wake-ups.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::LazyLock;
use std::thread::Thread;
use std::time::{Duration, Instant};

const TICK: Duration = Duration::from_millis(1);
/// Ticks with no deadline armed before the thread parks: long enough that a
/// client issuing one query at a time never pays an unpark per query.
const LINGER_TICKS: u32 = 100;

struct Clock {
    base: Instant,
    /// Microseconds since `base`, as of the last tick.
    now_us: AtomicU64,
    armed: AtomicUsize,
    /// `None` if the thread could not be spawned: no deadline is armed then,
    /// and budgets read the real clock as they would outside this module.
    ticker: Option<Thread>,
}

static CLOCK: LazyLock<Clock> = LazyLock::new(|| Clock {
    base: Instant::now(),
    now_us: AtomicU64::new(0),
    armed: AtomicUsize::new(0),
    ticker: std::thread::Builder::new()
        .name("hydradb-deadline-clock".to_string())
        .spawn(tick)
        .ok()
        .map(|handle| handle.thread().clone()),
});

impl Clock {
    fn micros_at(&self, instant: Instant) -> u64 {
        instant
            .saturating_duration_since(self.base)
            .as_micros()
            .min(u128::from(u64::MAX)) as u64
    }

    /// Moves the stored time forward to `instant`; never back.
    fn advance_to(&self, instant: Instant) {
        self.now_us
            .fetch_max(self.micros_at(instant), Ordering::Relaxed);
    }
}

fn tick() {
    let clock = &*CLOCK;
    let mut idle = 0;
    loop {
        clock.advance_to(Instant::now());
        if clock.armed.load(Ordering::Acquire) == 0 {
            idle += 1;
            if idle >= LINGER_TICKS {
                // `unpark` before this `park` leaves a token: no lost wake-up.
                std::thread::park();
                idle = 0;
                continue;
            }
        } else {
            idle = 0;
        }
        std::thread::sleep(TICK);
    }
}

/// An armed deadline; disarms on drop.
#[derive(Debug)]
pub(crate) struct Deadline {
    at_us: u64,
}

impl Deadline {
    /// A deadline `limit` after `started_at`, or `None` without a clock thread.
    pub(crate) fn arm(started_at: Instant, limit: Duration) -> Option<Self> {
        let clock = &*CLOCK;
        let ticker = clock.ticker.as_ref()?;
        if clock.armed.fetch_add(1, Ordering::AcqRel) == 0 {
            ticker.unpark();
        }
        // After a park the stored time is stale until the thread runs; a
        // stale (earlier) time only delays the flag, but keep it close. Only
        // one query in a millisecond writes the shared line.
        let now = clock.micros_at(Instant::now());
        if now > clock.now_us.load(Ordering::Relaxed) + 1_000 {
            clock.now_us.fetch_max(now, Ordering::Relaxed);
        }
        Some(Self {
            at_us: clock.micros_at(started_at + limit),
        })
    }

    /// Whether the coarse clock has reached the deadline. Never early; late by
    /// at most a tick while the thread runs.
    pub(crate) fn passed(&self) -> bool {
        CLOCK.now_us.load(Ordering::Relaxed) >= self.at_us
    }
}

impl Drop for Deadline {
    fn drop(&mut self) {
        CLOCK.armed.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_until_passed(deadline: &Deadline, started: Instant) -> Duration {
        while !deadline.passed() {
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "a deadline must pass while armed"
            );
            std::thread::sleep(Duration::from_micros(200));
        }
        started.elapsed()
    }

    #[test]
    fn a_deadline_passes_never_early_and_about_a_tick_late() {
        let started = Instant::now();
        let deadline = Deadline::arm(started, Duration::from_millis(30)).unwrap();
        assert!(!deadline.passed());
        let seen = wait_until_passed(&deadline, started);
        assert!(seen >= Duration::from_millis(30), "seen early: {seen:?}");
        // A tick plus scheduling slack on a loaded CI machine.
        assert!(seen < Duration::from_millis(250), "seen late: {seen:?}");
    }

    #[test]
    fn a_parked_clock_wakes_for_the_next_deadline() {
        // Arm and disarm, then stay idle long enough for the thread to park.
        drop(Deadline::arm(Instant::now(), Duration::from_secs(60)));
        std::thread::sleep(TICK * (LINGER_TICKS + 50));
        let started = Instant::now();
        let deadline = Deadline::arm(started, Duration::from_millis(20)).unwrap();
        let seen = wait_until_passed(&deadline, started);
        assert!(seen >= Duration::from_millis(20), "seen early: {seen:?}");
        assert!(seen < Duration::from_millis(250), "seen late: {seen:?}");
    }

    #[test]
    fn deadlines_armed_from_many_threads_all_pass() {
        let threads = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..200 {
                        drop(Deadline::arm(Instant::now(), Duration::from_secs(60)));
                    }
                    let started = Instant::now();
                    let deadline = Deadline::arm(started, Duration::from_millis(10)).unwrap();
                    wait_until_passed(&deadline, started)
                })
            })
            .collect::<Vec<_>>();
        for thread in threads {
            assert!(thread.join().unwrap() >= Duration::from_millis(10));
        }
    }
}
