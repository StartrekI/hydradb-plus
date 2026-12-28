//! SlateDB's own metrics (L0 count, stalls, backpressure, memtable bytes),
//! summed over every writer this process opens.
//!
//! SlateDB pushes metrics to a [`MetricsRecorder`] and keeps none itself.
//! Its `DefaultMetricsRecorder` retains every registration forever, and each
//! scope open registers ~30, so scope churn would grow it without bound.
//! Here counters are summed per name (monotonic, so a closed writer's total
//! stays correct) and gauges are held weakly, so a closed writer's last value
//! drops out at the next snapshot.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use slatedb_common::metrics::{CounterFn, GaugeFn, HistogramFn, MetricsRecorder, UpDownCounterFn};

/// One exported value: a name with its labels folded in, Prometheus-style.
#[derive(Clone, Debug, PartialEq)]
pub enum StorageMetric {
    /// Summed over every writer ever opened in this process.
    Counter { name: String, value: u64 },
    /// Over the writers open now: their sum and the largest one.
    Gauge { name: String, sum: i64, max: i64 },
}

#[derive(Default)]
pub(crate) struct StorageMetricsRecorder {
    counters: Mutex<BTreeMap<String, Arc<AtomicU64>>>,
    gauges: Mutex<Vec<(String, Weak<AtomicI64>)>>,
}

struct Counter(Arc<AtomicU64>);
struct Gauge(Arc<AtomicI64>);
struct NoHistogram;

impl CounterFn for Counter {
    fn increment(&self, value: u64) {
        self.0.fetch_add(value, Ordering::Relaxed);
    }
}

impl GaugeFn for Gauge {
    fn set(&self, value: i64) {
        self.0.store(value, Ordering::Relaxed);
    }
}

impl UpDownCounterFn for Gauge {
    fn increment(&self, value: i64) {
        self.0.fetch_add(value, Ordering::Relaxed);
    }
}

impl HistogramFn for NoHistogram {
    fn record(&self, _value: f64) {}
}

fn series(name: &str, labels: &[(&str, &str)]) -> String {
    let name = name.replace(['.', '-', '/'], "_");
    if labels.is_empty() {
        return name;
    }
    let labels = labels
        .iter()
        .map(|(key, value)| format!("{key}=\"{value}\""))
        .collect::<Vec<_>>()
        .join(",");
    format!("{name}{{{labels}}}")
}

impl StorageMetricsRecorder {
    fn gauge(&self, name: &str, labels: &[(&str, &str)]) -> Arc<Gauge> {
        let cell = Arc::new(AtomicI64::new(0));
        self.gauges
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((series(name, labels), Arc::downgrade(&cell)));
        Arc::new(Gauge(cell))
    }

    pub(crate) fn snapshot(&self) -> Vec<StorageMetric> {
        let mut out: Vec<StorageMetric> = self
            .counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(name, value)| StorageMetric::Counter {
                name: name.clone(),
                value: value.load(Ordering::Relaxed),
            })
            .collect();
        let mut gauges = BTreeMap::<String, (i64, i64)>::new();
        self.gauges
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|(name, cell)| {
                let Some(cell) = cell.upgrade() else {
                    return false;
                };
                let value = cell.load(Ordering::Relaxed);
                let entry = gauges.entry(name.clone()).or_insert((0, i64::MIN));
                entry.0 = entry.0.saturating_add(value);
                entry.1 = entry.1.max(value);
                true
            });
        out.extend(
            gauges
                .into_iter()
                .map(|(name, (sum, max))| StorageMetric::Gauge { name, sum, max }),
        );
        out
    }
}

impl MetricsRecorder for StorageMetricsRecorder {
    fn register_counter(
        &self,
        name: &str,
        _description: &str,
        labels: &[(&str, &str)],
    ) -> Arc<dyn CounterFn> {
        let cell = Arc::clone(
            self.counters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry(series(name, labels))
                .or_default(),
        );
        Arc::new(Counter(cell))
    }

    fn register_gauge(
        &self,
        name: &str,
        _description: &str,
        labels: &[(&str, &str)],
    ) -> Arc<dyn GaugeFn> {
        self.gauge(name, labels)
    }

    fn register_up_down_counter(
        &self,
        name: &str,
        _description: &str,
        labels: &[(&str, &str)],
    ) -> Arc<dyn UpDownCounterFn> {
        self.gauge(name, labels)
    }

    fn register_histogram(
        &self,
        _name: &str,
        _description: &str,
        _labels: &[(&str, &str)],
        _boundaries: &[f64],
    ) -> Arc<dyn HistogramFn> {
        Arc::new(NoHistogram)
    }
}

pub(crate) fn recorder() -> Arc<StorageMetricsRecorder> {
    static RECORDER: OnceLock<Arc<StorageMetricsRecorder>> = OnceLock::new();
    Arc::clone(RECORDER.get_or_init(Arc::default))
}

/// SlateDB's metrics over this process's writers, for `/metrics`.
pub fn storage_metrics() -> Vec<StorageMetric> {
    recorder().snapshot()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_sum_and_closed_writers_leave_the_gauges() {
        let recorder = StorageMetricsRecorder::default();
        let a = recorder.register_counter("slatedb.db.write_ops", "", &[]);
        let b = recorder.register_counter("slatedb.db.write_ops", "", &[]);
        a.increment(2);
        b.increment(3);
        let open = recorder.register_gauge("slatedb.db.l0_sst_count", "", &[]);
        let closed = recorder.register_gauge("slatedb.db.l0_sst_count", "", &[]);
        open.set(4);
        closed.set(7);
        drop(closed);
        assert_eq!(
            recorder.snapshot(),
            vec![
                StorageMetric::Counter {
                    name: "slatedb_db_write_ops".to_string(),
                    value: 5
                },
                StorageMetric::Gauge {
                    name: "slatedb_db_l0_sst_count".to_string(),
                    sum: 4,
                    max: 4
                },
            ]
        );
    }
}
