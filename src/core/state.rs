use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{
    Arc, Mutex as StdMutex, MutexGuard as StdMutexGuard, OnceLock, RwLock as StdRwLock, Weak,
};
use std::time::{Duration, Instant};

use hydradb_placement::cell_writer;
use slatedb::bytes::Bytes;
use slatedb::config::{ReadOptions, ScanOptions};
use slatedb::object_store::{memory::InMemory, path::Path, ObjectStore};
use slatedb::ErrorKind;
use slatedb::{Db, DbReader, DbReaderSnapshot, DbSnapshot};
#[cfg(feature = "opencypher")]
use tokio::sync::watch;
use tokio::sync::{Mutex, OnceCell, OwnedMutexGuard, RwLock as AsyncRwLock, Semaphore};
#[cfg(feature = "opencypher")]
use tokio::task::JoinHandle;
use tracing::Instrument as _;

#[cfg(feature = "opencypher")]
use crate::query::opencypher::ParsedRowQuery;
use crate::{
    engine, graph_now_millis, open_graph_db, open_graph_reader, sparse_kernel, BoundedGraphCache,
    GraphCacheConfig, GraphCacheMetrics, GraphCachePolicy, GraphDurabilityConfig, GraphError,
    GraphIndexPolicy, GraphLimits, GraphOperationalMetrics, GraphStorageMemoryConfig,
    MatrixAdjacency, MatrixCacheKey, Result,
};

tokio::task_local! {
    static ACTIVE_STORAGE_SNAPSHOT: Arc<GraphStorageSnapshot>;
}
#[cfg(feature = "opencypher")]
tokio::task_local! {
    /// One read query's decoded vertex metadata, for the snapshot it pinned.
    static QUERY_VERTEX_METADATA: QueryVertexMetadata;
}

/// Vertex metadata a read query has decoded, shared by all its chunks:
/// streaming 4,096 seeds at a time had each chunk re-read and re-decode the
/// destinations the previous chunks had already read (~5 reads per vertex,
/// 55–65% of an aggregate over every edge of a label). Valid for exactly one
/// snapshot, and bounded so a query over a huge label stops adding entries
/// rather than holding all of them.
#[cfg(feature = "opencypher")]
pub(crate) struct QueryVertexMetadata {
    snapshot: Arc<GraphStorageSnapshot>,
    entries: std::cell::RefCell<std::collections::HashMap<VertexId, Arc<crate::VertexMetadata>>>,
    /// Out-neighbour lists by type, for the same reason: a cycle
    /// (`(a)->(b)->(a)`) streamed in chunks re-read each `b`'s list once per
    /// chunk reaching it.
    out_neighbors: std::cell::RefCell<QueryAdjacency>,
    /// Each label's vertex ids, ascending, read once from the label index
    /// for a node checked only for that label (a semi-join); `None` once the
    /// query's memory limit refused it.
    label_members: std::cell::RefCell<std::collections::HashMap<String, Option<Arc<[VertexId]>>>>,
    /// Vertices a read found a record for. Not `entries`: those hold an
    /// empty record for an id with none (`vertex_metadata_for`), so they say
    /// nothing of whether a vertex exists.
    present: std::cell::RefCell<std::collections::HashSet<VertexId>>,
    /// Set for a write statement's MATCH (`scope_write_match`): its snapshot
    /// is the statement's transaction, which nothing writes to while the
    /// MATCH runs, so the vertices it decodes stay what that snapshot reads.
    /// Only `entries` honours it.
    entries_over_pending_writes: bool,
}

/// What one sequence memo (`label_scan_memo`, `degree_scan_memo`,
/// `edge_index_memo`, `seek_memo`) may hold: they were bounded only to 32
/// entries, each a whole label's or type's ids, so a large graph could hold
/// gigabytes no budget counted.
// ponytail: a fixed budget per memo, a quarter of it per entry (a label of
// 4M vertices); a share of the configured cache if memos must grow with it.
#[cfg(feature = "opencypher")]
pub(crate) const MEMO_BYTES: usize = 128 << 20;
#[cfg(feature = "opencypher")]
pub(crate) const MEMO_ENTRIES: usize = 32;

/// Every memo of the process together (the four sequence memos and the
/// vertex-record memo of every open shard): each was bounded on its own, so
/// `GRAPH_MAX_OPEN_SCOPES` (32) shards could hold 32 x 640 MiB. Sized as one
/// shard's memos full, so a single store behaves as before; more shards share
/// it. A memo that cannot reserve room evicts its own oldest entries, then
/// holds nothing new: a miss reads storage, as without the memo.
#[cfg(feature = "opencypher")]
pub(crate) const PROCESS_MEMO_BYTES: usize = 5 * MEMO_BYTES;

#[cfg(feature = "opencypher")]
pub(crate) static PROCESS_MEMO_POOL: MemoPool = MemoPool::new(PROCESS_MEMO_BYTES);

/// Bytes memos share: `PROCESS_MEMO_POOL` (a test makes its own).
#[cfg(feature = "opencypher")]
pub(crate) struct MemoPool {
    held: std::sync::atomic::AtomicUsize,
    limit: usize,
}

#[cfg(feature = "opencypher")]
impl MemoPool {
    pub(crate) const fn new(limit: usize) -> Self {
        Self {
            held: std::sync::atomic::AtomicUsize::new(0),
            limit,
        }
    }

    /// Takes `bytes`, or nothing when they do not fit.
    fn reserve(&self, bytes: usize) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        self.held
            .fetch_update(Relaxed, Relaxed, |held| {
                held.checked_add(bytes).filter(|after| *after <= self.limit)
            })
            .is_ok()
    }

    /// Gives `bytes` back. Saturating: an accounting slip must not wrap the
    /// count and leave every memo refusing.
    fn release(&self, bytes: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let _ = self.held.fetch_update(Relaxed, Relaxed, |held| {
            debug_assert!(held >= bytes, "memo pool released {bytes} of {held}");
            Some(held.saturating_sub(bytes))
        });
    }

    /// What its memos hold now.
    pub(crate) fn held(&self) -> usize {
        self.held.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// A sequence memo (`label_scan_memo`, `degree_scan_memo`, `edge_index_memo`,
/// `seek_memo`): key to the values read at one storage sequence, with the
/// bytes it holds of `PROCESS_MEMO_BYTES`, given back when it is dropped.
/// Changed only by `memo_insert`; read through `Deref`.
#[cfg(feature = "opencypher")]
pub(crate) struct SequenceMemo<K, T> {
    entries: std::collections::BTreeMap<K, (crate::StorageSequence, Arc<Vec<T>>)>,
    held: usize,
    pool: &'static MemoPool,
}

#[cfg(feature = "opencypher")]
impl<K, T> SequenceMemo<K, T> {
    pub(crate) fn in_pool(pool: &'static MemoPool) -> Self {
        Self {
            entries: std::collections::BTreeMap::new(),
            held: 0,
            pool,
        }
    }
}

#[cfg(feature = "opencypher")]
impl<K, T> Default for SequenceMemo<K, T> {
    fn default() -> Self {
        Self::in_pool(&PROCESS_MEMO_POOL)
    }
}

#[cfg(feature = "opencypher")]
impl<K, T> std::ops::Deref for SequenceMemo<K, T> {
    type Target = std::collections::BTreeMap<K, (crate::StorageSequence, Arc<Vec<T>>)>;
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}

#[cfg(feature = "opencypher")]
impl<K, T> Drop for SequenceMemo<K, T> {
    fn drop(&mut self) {
        self.pool.release(self.held);
    }
}

/// Holds `value` for `key` at `sequence` in a sequence memo: entries of an
/// older sequence go first (a memo answers only its current one), a value
/// larger than a quarter of `MEMO_BYTES` is not held, and the oldest keys
/// make room past the memo's byte or entry budget, or the process's.
#[cfg(feature = "opencypher")]
pub(crate) fn memo_insert<K: Ord, T>(
    memo: &mut SequenceMemo<K, T>,
    key: K,
    sequence: crate::StorageSequence,
    value: Arc<Vec<T>>,
) {
    let bytes = |values: &Vec<T>| values.len().saturating_mul(std::mem::size_of::<T>());
    let mut freed = 0_usize;
    memo.entries.retain(|_, (at, values)| {
        let keep = *at == sequence;
        if !keep {
            freed = freed.saturating_add(bytes(values));
        }
        keep
    });
    if let Some((_, old)) = memo.entries.remove(&key) {
        freed = freed.saturating_add(bytes(&old));
    }
    let size = bytes(&value);
    let fits = size <= MEMO_BYTES / 4;
    loop {
        let over_memo = memo.held.saturating_sub(freed).saturating_add(size) > MEMO_BYTES
            || memo.entries.len() >= MEMO_ENTRIES;
        if fits && !over_memo {
            // Give back what left before reserving, so the memo's own
            // evictions make room for it in the process budget too.
            memo.pool.release(freed);
            memo.held = memo.held.saturating_sub(freed);
            freed = 0;
            if memo.pool.reserve(size) {
                memo.held = memo.held.saturating_add(size);
                memo.entries.insert(key, (sequence, value));
                return;
            }
        }
        if !fits {
            break;
        }
        let Some((_, (_, evicted))) = memo.entries.pop_first() else {
            break;
        };
        freed = freed.saturating_add(bytes(&evicted));
    }
    memo.pool.release(freed);
    memo.held = memo.held.saturating_sub(freed);
}

#[cfg(all(test, feature = "opencypher"))]
#[test]
fn sequence_memos_keep_to_their_budget() {
    let mut memo = SequenceMemo::<u32, u64>::default();
    memo_insert(&mut memo, 1, 5, Arc::new(vec![0; 10]));
    memo_insert(&mut memo, 2, 6, Arc::new(vec![0; 10]));
    // The entry of sequence 5 can never be read at 6.
    assert_eq!(memo.keys().copied().collect::<Vec<_>>(), [2]);
    // Too large to hold: not held, and it replaces nothing.
    memo_insert(&mut memo, 3, 6, Arc::new(vec![0; MEMO_BYTES / 8 / 4 + 1]));
    assert!(!memo.contains_key(&3));
    for key in 10..(10 + MEMO_ENTRIES as u32 + 5) {
        memo_insert(&mut memo, key, 6, Arc::new(vec![0; 1]));
    }
    assert!(memo.len() <= MEMO_ENTRIES);
    // Three quarter-budget entries and a fourth: the byte budget holds.
    for key in 100..104 {
        memo_insert(&mut memo, key, 6, Arc::new(vec![0; MEMO_BYTES / 8 / 4]));
    }
    let held: usize = memo.values().map(|(_, values)| values.len() * 8).sum();
    assert!(held <= MEMO_BYTES, "{held}");
    assert_eq!(memo.held, held, "the count is what it holds");
}

/// Memos sharing a pool keep to it together: a memo that cannot reserve
/// evicts its own oldest entries, then holds nothing new; every eviction,
/// replacement and drop gives its bytes back.
#[cfg(all(test, feature = "opencypher"))]
#[test]
fn memos_keep_to_their_shared_pool() {
    let pool: &'static MemoPool = Box::leak(Box::new(MemoPool::new(1_000)));
    let held = |memo: &SequenceMemo<u32, u64>| -> usize {
        memo.values().map(|(_, values)| values.len() * 8).sum()
    };
    let mut a = SequenceMemo::<u32, u64>::in_pool(pool);
    let mut b = SequenceMemo::<u32, u64>::in_pool(pool);
    memo_insert(&mut a, 1, 1, Arc::new(vec![0; 50])); // 400 bytes
    memo_insert(&mut a, 2, 1, Arc::new(vec![0; 50])); // 800
    memo_insert(&mut b, 1, 1, Arc::new(vec![0; 50])); // no room; b holds nothing to evict
    assert!(b.is_empty());
    assert_eq!(pool.held(), 800);
    memo_insert(&mut a, 3, 1, Arc::new(vec![0; 50])); // a evicts its oldest for it
    assert_eq!(a.keys().copied().collect::<Vec<_>>(), [2, 3]);
    assert_eq!(pool.held(), 800);
    memo_insert(&mut a, 3, 1, Arc::new(vec![0; 10])); // a replacement gives back the old
    assert_eq!(pool.held(), 480);
    memo_insert(&mut b, 1, 1, Arc::new(vec![0; 50]));
    assert_eq!(pool.held(), 880);
    memo_insert(&mut a, 9, 2, Arc::new(vec![0; 1])); // a new sequence drops a's old entries
    assert_eq!(pool.held(), 408);
    assert_eq!(held(&a) + held(&b), pool.held());
    // Too large to hold at a new sequence: the old entries still go back.
    memo_insert(&mut b, 1, 3, Arc::new(vec![0; MEMO_BYTES / 8 / 4 + 1]));
    assert!(b.is_empty());
    assert_eq!(pool.held(), 8);
    drop(a);
    drop(b);
    assert_eq!(pool.held(), 0, "dropped memos give everything back");

    // The vertex-record memo shares it the same way.
    let mut records = VertexRecordMemo::in_pool(pool);
    let record = |bytes: usize| {
        let mut metadata = crate::VertexMetadata::default();
        metadata.properties.insert(
            "p".to_string(),
            crate::VertexPropertyValue::String("x".repeat(bytes)),
        );
        Arc::new(metadata)
    };
    assert!(records.hold(1, record(100), None));
    let one = pool.held();
    assert!(one > 100);
    assert!(!records.hold(2, record(2_000), None), "past the pool");
    assert!(records.hold(1, record(100), None), "a replacement");
    assert_eq!(pool.held(), one);
    // A replacement takes or gives back only the difference.
    assert!(records.hold(1, record(40), None));
    assert_eq!(pool.held(), one - 60);
    assert!(records.hold(1, record(100), None));
    assert_eq!(pool.held(), one);
    assert_eq!(records.held, one);
    assert!(records.admit("c", 7) || records.admit("c", 7));
    assert_eq!(pool.held(), 0, "a new sequence gives the old entries back");
    assert!(records.hold(1, record(100), None));
    drop(records);
    assert_eq!(pool.held(), 0);
}

/// See `GraphShard::label_scan_memo`: (cell, label) to the members read at
/// a sequence.
#[cfg(feature = "opencypher")]
pub(crate) type LabelScanMemo = SequenceMemo<(String, String), VertexId>;

/// See `GraphShard::degree_scan_memo`: (cell, type, outgoing) to the
/// degree counters read at a sequence.
#[cfg(feature = "opencypher")]
pub(crate) type DegreeScanMemo = SequenceMemo<(String, String, bool), (VertexId, u64)>;

/// See `GraphShard::edge_index_memo`.
#[cfg(feature = "opencypher")]
pub(crate) type EdgeIndexMemo =
    SequenceMemo<(String, String, String, String), (VertexId, VertexId)>;

/// One vertex-record memo entry's bytes: the entry, the record and its heap.
/// A projection's property set is shared by its entries and not counted.
#[cfg(feature = "opencypher")]
fn vertex_record_bytes(metadata: &crate::VertexMetadata) -> usize {
    const BTREE_ENTRY_OVERHEAD_WORDS: usize = 4;
    let labels = metadata.labels.iter().fold(0_usize, |bytes, label| {
        bytes
            .saturating_add(std::mem::size_of::<String>())
            .saturating_add(BTREE_ENTRY_OVERHEAD_WORDS * std::mem::size_of::<usize>())
            .saturating_add(label.capacity())
    });
    std::mem::size_of::<(
        VertexId,
        (
            Arc<crate::VertexMetadata>,
            Option<Arc<std::collections::BTreeSet<String>>>,
        ),
    )>()
    .saturating_add(2 * std::mem::size_of::<usize>() + std::mem::size_of::<crate::VertexMetadata>())
    .saturating_add(labels)
    .saturating_add(crate::core::cache::property_map_heap_bytes(
        &metadata.properties,
    ))
}

/// See `GraphShard::vertex_record_memo`. Only filled from snapshots without
/// pending writes, whose reads are exactly their sequence's state.
#[cfg(feature = "opencypher")]
pub(crate) struct VertexRecordMemo {
    pub(crate) cell: String,
    pub(crate) sequence: crate::StorageSequence,
    /// The newest (cell, sequence) a read stored at without filling:
    /// records are kept only from the second read of a sequence on, so a
    /// workload alternating writes and reads never pays to fill entries no
    /// read will hit.
    pub(crate) seen: Option<(String, crate::StorageSequence, usize)>,
    #[allow(clippy::type_complexity)]
    entries: std::collections::HashMap<
        VertexId,
        (
            Arc<crate::VertexMetadata>,
            Option<Arc<std::collections::BTreeSet<String>>>,
        ),
    >,
    /// The bytes `entries` hold of `pool`.
    held: usize,
    pool: &'static MemoPool,
}

#[cfg(feature = "opencypher")]
impl Default for VertexRecordMemo {
    fn default() -> Self {
        Self::in_pool(&PROCESS_MEMO_POOL)
    }
}

#[cfg(feature = "opencypher")]
impl Drop for VertexRecordMemo {
    fn drop(&mut self) {
        self.pool.release(self.held);
    }
}

#[cfg(feature = "opencypher")]
impl VertexRecordMemo {
    /// Its byte cap. It replaces an entry cap of 2^17, which bounded nothing
    /// (2^17 records of 1 MiB were 128 GiB) and which point reads went past
    /// anyway; enforced, it held 131k of a 300k-vertex scale graph's records
    /// where ~105 MB holds them all (2-hop queries read each neighbour from
    /// storage again: 3.5 → 5.7 ms).
    pub(crate) const MAX_BYTES: usize = MEMO_BYTES;

    pub(crate) fn in_pool(pool: &'static MemoPool) -> Self {
        Self {
            cell: String::new(),
            sequence: 0,
            seen: None,
            entries: std::collections::HashMap::new(),
            held: 0,
            pool,
        }
    }

    /// The record held for `id`, and the projection it is (`None`: whole).
    #[allow(clippy::type_complexity)]
    pub(crate) fn get(
        &self,
        id: &VertexId,
    ) -> Option<&(
        Arc<crate::VertexMetadata>,
        Option<Arc<std::collections::BTreeSet<String>>>,
    )> {
        self.entries.get(id)
    }

    /// Holds `metadata` for `id` (the whole record, or its projection on
    /// `projected`); `false` when it does not fit under `MAX_BYTES` or the
    /// process's memo budget. A replacement takes only the difference.
    pub(crate) fn hold(
        &mut self,
        id: VertexId,
        metadata: Arc<crate::VertexMetadata>,
        projected: Option<Arc<std::collections::BTreeSet<String>>>,
    ) -> bool {
        let size = vertex_record_bytes(&metadata);
        let old = self
            .entries
            .get(&id)
            .map_or(0, |(old, _)| vertex_record_bytes(old));
        let after = self.held.saturating_sub(old).saturating_add(size);
        if after > Self::MAX_BYTES || (size > old && !self.pool.reserve(size - old)) {
            return false;
        }
        if old > size {
            self.pool.release(old - size);
        }
        self.entries.insert(id, (metadata, projected));
        self.held = after;
        true
    }

    /// Whether it holds `cell` at `sequence`.
    pub(crate) fn holds(&self, cell: &str, sequence: crate::StorageSequence) -> bool {
        self.sequence == sequence && self.cell == cell
    }

    /// Called for a read at a sequence it does not hold: whether to start
    /// holding it now. The first read of a sequence only marks it seen; the
    /// second replaces the held entries (dropped off the query's thread
    /// when a runtime is there). Never an older sequence of the held cell.
    pub(crate) fn admit(&mut self, cell: &str, sequence: crate::StorageSequence) -> bool {
        if self.cell == cell && sequence < self.sequence {
            return false;
        }
        // A query is the per-query cache it reads through: its chunks are one
        // read, not several.
        let query = QUERY_VERTEX_METADATA
            .try_with(|cache| std::ptr::from_ref(cache) as usize)
            .unwrap_or(0);
        match &self.seen {
            Some((seen_cell, seen_at, seen_query)) if seen_cell == cell && *seen_at == sequence => {
                if *seen_query == query && query != 0 {
                    return false;
                }
            }
            _ => {
                self.seen = Some((cell.to_string(), sequence, query));
                return false;
            }
        }
        let old = std::mem::take(&mut self.entries);
        self.pool.release(std::mem::take(&mut self.held));
        if !old.is_empty() {
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                runtime.spawn_blocking(move || drop(old));
            }
        }
        self.cell = cell.to_string();
        self.sequence = sequence;
        true
    }
}

#[cfg(feature = "opencypher")]
#[derive(Default)]
pub(crate) struct QueryAdjacency {
    by_type:
        std::collections::HashMap<String, std::collections::HashMap<VertexId, Arc<[VertexId]>>>,
    ids: usize,
}

#[cfg(feature = "opencypher")]
impl QueryAdjacency {
    /// ponytail: a fixed budget of cached neighbour ids (~16 MB), out- and
    /// in-lists together — a whole SCALE-16 Kronecker graph's both directions.
    const MAX_IDS: usize = 1 << 21;

    pub(crate) fn get(&self, edge_type: &str, src: VertexId) -> Option<&Arc<[VertexId]>> {
        self.by_type.get(edge_type)?.get(&src)
    }

    pub(crate) fn insert(&mut self, edge_type: &str, src: VertexId, neighbors: Arc<[VertexId]>) {
        if self.ids + neighbors.len() > Self::MAX_IDS {
            return;
        }
        self.ids += neighbors.len();
        if !self.by_type.contains_key(edge_type) {
            self.by_type
                .insert(edge_type.to_string(), Default::default());
        }
        if let Some(lists) = self.by_type.get_mut(edge_type) {
            lists.insert(src, neighbors);
        }
    }
}

#[cfg(feature = "opencypher")]
impl QueryVertexMetadata {
    /// ponytail: a fixed entry cap (~50 MB of small property maps); a byte
    /// budget if vertices carry large properties.
    const MAX_ENTRIES: usize = 1 << 17;

    /// Runs `f` with the current query's cache when it was made for
    /// `snapshot`; `None` outside a read query or for another snapshot.
    pub(crate) fn with<R>(
        snapshot: &GraphStorageSnapshot,
        f: impl FnOnce(&mut std::collections::HashMap<VertexId, Arc<crate::VertexMetadata>>) -> R,
    ) -> Option<R> {
        QUERY_VERTEX_METADATA
            .try_with(|cache| {
                (std::ptr::eq(Arc::as_ptr(&cache.snapshot), snapshot)
                    && (!snapshot.has_pending_writes() || cache.entries_over_pending_writes))
                    .then(|| f(&mut cache.entries.borrow_mut()))
            })
            .ok()
            .flatten()
    }

    /// `with` for the snapshot the task reads through (`read_remote`): a
    /// point read and a re-read of the same vertex share one decode.
    pub(crate) fn with_active<R>(
        f: impl FnOnce(&mut std::collections::HashMap<VertexId, Arc<crate::VertexMetadata>>) -> R,
    ) -> Option<R> {
        let snapshot = ACTIVE_STORAGE_SNAPSHOT.try_with(Arc::clone).ok()?;
        Self::with(&snapshot, f)
    }

    /// Whether the task runs a write statement's MATCH (`scope_write_match`)
    /// over the snapshot it reads through. Only there do the existence check
    /// and the metadata read share records: a read query already has
    /// `vertex_metadata_for`, and the extra decode and clone cost it 3–6% (a
    /// third of the concurrent one-hop pages).
    ///
    /// No `Arc` clone: concurrent queries share a snapshot, and cloning it on
    /// every vertex read bounced its count between cores (concurrent one-hop
    /// pages 0.78x). A read query stops at the flag.
    pub(crate) fn in_write_match() -> bool {
        QUERY_VERTEX_METADATA
            .try_with(|cache| {
                cache.entries_over_pending_writes
                    && ACTIVE_STORAGE_SNAPSHOT
                        .try_with(|snapshot| {
                            std::ptr::eq(Arc::as_ptr(&cache.snapshot), Arc::as_ptr(snapshot))
                        })
                        .unwrap_or(false)
            })
            .unwrap_or(false)
    }

    /// A vertex whose record a read of the active snapshot found: kept with
    /// its metadata, and known to exist.
    pub(crate) fn remember_present(vertex_id: VertexId, metadata: &crate::VertexMetadata) {
        let Ok(snapshot) = ACTIVE_STORAGE_SNAPSHOT.try_with(Arc::clone) else {
            return;
        };
        let _ = QUERY_VERTEX_METADATA.try_with(|cache| {
            if std::ptr::eq(Arc::as_ptr(&cache.snapshot), Arc::as_ptr(&snapshot))
                && (!snapshot.has_pending_writes() || cache.entries_over_pending_writes)
            {
                let mut entries = cache.entries.borrow_mut();
                if Self::has_room(&entries) {
                    entries.insert(vertex_id, Arc::new(metadata.clone()));
                    cache.present.borrow_mut().insert(vertex_id);
                }
            }
        });
    }

    /// Whether a read of the active snapshot found `vertex_id`'s record;
    /// `false` when unknown.
    pub(crate) fn known_present(vertex_id: VertexId) -> bool {
        let Ok(snapshot) = ACTIVE_STORAGE_SNAPSHOT.try_with(Arc::clone) else {
            return false;
        };
        QUERY_VERTEX_METADATA
            .try_with(|cache| {
                std::ptr::eq(Arc::as_ptr(&cache.snapshot), Arc::as_ptr(&snapshot))
                    && (!snapshot.has_pending_writes() || cache.entries_over_pending_writes)
                    && cache.present.borrow().contains(&vertex_id)
            })
            .unwrap_or(false)
    }

    pub(crate) fn has_room(
        entries: &std::collections::HashMap<VertexId, Arc<crate::VertexMetadata>>,
    ) -> bool {
        entries.len() < Self::MAX_ENTRIES
    }

    /// `with` for the label member sets.
    pub(crate) fn with_label_members<R>(
        snapshot: &GraphStorageSnapshot,
        f: impl FnOnce(&mut std::collections::HashMap<String, Option<Arc<[VertexId]>>>) -> R,
    ) -> Option<R> {
        if snapshot.has_pending_writes() {
            return None;
        }
        QUERY_VERTEX_METADATA
            .try_with(|cache| {
                std::ptr::eq(Arc::as_ptr(&cache.snapshot), snapshot)
                    .then(|| f(&mut cache.label_members.borrow_mut()))
            })
            .ok()
            .flatten()
    }

    /// `with` for the out-neighbour lists.
    pub(crate) fn with_out_neighbors<R>(
        snapshot: &GraphStorageSnapshot,
        f: impl FnOnce(&mut QueryAdjacency) -> R,
    ) -> Option<R> {
        if snapshot.has_pending_writes() {
            return None;
        }
        QUERY_VERTEX_METADATA
            .try_with(|cache| {
                std::ptr::eq(Arc::as_ptr(&cache.snapshot), snapshot)
                    .then(|| f(&mut cache.out_neighbors.borrow_mut()))
            })
            .ok()
            .flatten()
    }
}
#[cfg(feature = "opencypher")]
use crate::{
    GraphScope, NativePathResultCacheKey, NativePathResultCacheValue, ParsedRowQueryCacheKey,
    QueryColumn, QueryRow, RelationshipPropertyRowsCacheKey, RelationshipRowsCacheKey,
    RelationshipRowsCacheValue, SourceRelationshipRowsCacheKey, VertexId, VertexPropertyValue,
};

#[cfg(feature = "opencypher")]
pub(crate) struct NativePathPageCursor {
    pub(crate) scope: GraphScope,
    pub(crate) cell_id: String,
    pub(crate) query: String,
    pub(crate) parameters: std::collections::BTreeMap<String, VertexPropertyValue>,
    pub(crate) columns: Vec<QueryColumn>,
    pub(crate) rows: std::collections::VecDeque<QueryRow>,
    pub(crate) expires_at: Instant,
    pub(crate) resident_bytes: u64,
}

#[cfg(feature = "opencypher")]
pub(crate) struct NativePathPageCursorStore {
    pub(crate) next_id: u64,
    pub(crate) resident_bytes: u64,
    pub(crate) cursors: std::collections::BTreeMap<u64, NativePathPageCursor>,
}

#[cfg(feature = "opencypher")]
impl Default for NativePathPageCursorStore {
    fn default() -> Self {
        Self {
            next_id: 1,
            resident_bytes: 0,
            cursors: std::collections::BTreeMap::new(),
        }
    }
}

/// A cell's relationship types and the storage sequence they were read at.
#[cfg(feature = "opencypher")]
pub(crate) type EdgeTypeCatalog = (crate::StorageSequence, Arc<Vec<String>>);

/// Whether a relationship type has records, and the sequence that says so.
#[cfg(feature = "opencypher")]
pub(crate) type RelationshipRecordPresence = (crate::StorageSequence, bool);

/// One relationship type's (at one hop range) record of the graph kernel's trail proof
/// (`GraphShard::kernel_reach_counts_trails`): a type whose walks revisit
/// vertices (any cycle) refuses every time, after the kernel already ran
/// (~0.23 of a 0.76 ms 3-hop count over 160k edges). Past
/// `TRAIL_KERNEL_REFUSALS_BEFORE_SKIP` refusals in a row its queries go
/// straight to the trail enumerator, except one in `TRAIL_KERNEL_PROBE_EVERY`,
/// which tries the kernel again; one proof resumes it for all. Only the route
/// changes: a skipped query is answered as a refused one is.
#[cfg(feature = "opencypher")]
#[derive(Debug, Default)]
pub(crate) struct TrailKernelFeedback {
    refused_in_row: std::sync::atomic::AtomicU32,
    skipped: std::sync::atomic::AtomicU32,
}

#[cfg(feature = "opencypher")]
pub(crate) const TRAIL_KERNEL_REFUSALS_BEFORE_SKIP: u32 = 8;
#[cfg(feature = "opencypher")]
pub(crate) const TRAIL_KERNEL_PROBE_EVERY: u32 = 16;

#[cfg(feature = "opencypher")]
impl TrailKernelFeedback {
    /// Whether the next query should try the kernel.
    pub(crate) fn should_try(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.refused_in_row.load(Relaxed) < TRAIL_KERNEL_REFUSALS_BEFORE_SKIP {
            return true;
        }
        self.skipped.fetch_add(1, Relaxed) % TRAIL_KERNEL_PROBE_EVERY
            == TRAIL_KERNEL_PROBE_EVERY - 1
    }

    /// Records one proof's outcome.
    pub(crate) fn record(&self, proven: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        if proven {
            if self.refused_in_row.load(Relaxed) != 0 {
                self.refused_in_row.store(0, Relaxed);
            }
        } else {
            let _ = self
                .refused_in_row
                .fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_add(1)));
        }
    }
}

/// Per cell, relationship type and hop range: `TrailKernelFeedback`, read
/// without a lock. By hop range because the proof fails with depth (a random
/// graph's 3-hop walks revisit vertices, its 2-hop walks rarely do): kept per
/// type, the 3-hop refusals of a scale run skipped the kernel for its 2-hop
/// queries too, which it would have answered (+60% on those).
#[cfg(feature = "opencypher")]
pub(crate) type TrailKernelFeedbackMap = std::collections::BTreeMap<
    String,
    std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<(u8, u8), Arc<TrailKernelFeedback>>,
    >,
>;

/// One relationship type's demand for a compiled topology built from storage
/// (`GraphShard::topology_on_read`).
#[derive(Debug)]
pub(crate) struct TopologyDemand {
    /// The `adjacency_generation` the latest walks read, and how many did.
    pub(crate) generation: crate::StorageSequence,
    pub(crate) walks: u32,
    /// A build is running; no second one is scheduled meanwhile.
    pub(crate) building: bool,
    /// The generation last built, and when; it is what to evict once a write
    /// supersedes it.
    pub(crate) built: Option<(crate::StorageSequence, std::time::Instant)>,
    /// No build before this. A built topology that a write supersedes before
    /// `TOPOLOGY_MIN_USEFUL` doubles the wait (up to `TOPOLOGY_MAX_BACKOFF`), so
    /// a type written faster than it is read stops being rebuilt.
    pub(crate) not_before: std::time::Instant,
    pub(crate) backoff: std::time::Duration,
    /// When `generation` was first walked: a generation no write has moved
    /// for long enough is built even inside the backoff.
    pub(crate) since: std::time::Instant,
    /// When the running build started, and how long the last one took.
    pub(crate) build_started: std::time::Instant,
    pub(crate) last_build_took: std::time::Duration,
}

pub struct GraphShard {
    pub(crate) db: GraphStore,
    pub(crate) limits: GraphLimits,
    pub(crate) cache_policy: GraphCachePolicy,
    pub(crate) cache_metrics: Arc<GraphCacheMetrics>,
    pub(crate) operation_metrics: Arc<GraphOperationalMetrics>,
    /// When a statement last lost a commit to another writer (ms since the
    /// epoch; 0: never): the store is contended for `CONTENDED_FOR` after it
    /// (`GraphShard::write_contended`).
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) last_write_conflict_ms: std::sync::atomic::AtomicU64,
    pub(crate) hydration_gate: Arc<Semaphore>,
    pub(crate) matrix_compilation_gate: Arc<Semaphore>,
    pub(crate) graph_write_gate: Arc<Semaphore>,
    pub(crate) artifact_build_gate: Arc<Semaphore>,
    pub(crate) gc_gate: Arc<Semaphore>,
    pub(crate) index_policy: GraphIndexPolicy,
    pub(crate) await_durable_writes: bool,
    pub(crate) early_lock_release: bool,
    pub(crate) write_authority: GraphWriteAuthority,
    pub(crate) local_artifact_guard: Arc<Mutex<()>>,
    pub(crate) writer_lanes: Vec<Mutex<()>>,
    pub(crate) matrix_artifact_cache:
        Mutex<BoundedGraphCache<MatrixCacheKey, engine::MatrixArtifact>>,
    pub(crate) graph_index_generations:
        Mutex<std::collections::BTreeMap<MatrixCacheKey, engine::GraphIndexGeneration>>,
    pub(crate) matrix_cache: Mutex<BoundedGraphCache<MatrixCacheKey, Arc<MatrixAdjacency>>>,
    pub(crate) graphblas_cache:
        Mutex<BoundedGraphCache<MatrixCacheKey, Arc<sparse_kernel::CompiledGraphBlasMatrix>>>,
    /// Per (cell, relationship type): when a lookup last found no matrix
    /// artifact or graph index published. A miss is remembered for
    /// `MATRIX_ARTIFACT_ABSENT_TTL`, so a traversal does not pay two
    /// object-store round trips per query to learn there is still none; an
    /// index published meanwhile elsewhere is found once it expires, and
    /// until then traversals take the exact storage path.
    pub(crate) matrix_artifact_absent:
        Mutex<std::collections::BTreeMap<(String, String), std::time::Instant>>,
    /// Per (cell, relationship type): when discovery last found no graph
    /// index manifest. `graph_index_generation_at` trusts it for
    /// `MATRIX_ARTIFACT_ABSENT_TTL` instead of asking the object store again:
    /// every traversal over a type with matrix artifacts but no index paid a
    /// 404 round trip (three on a cold query), ~13% of a hot 10-hop count.
    /// Explicit refreshes call `discover_graph_index`, which always asks.
    pub(crate) graph_index_absent:
        Mutex<std::collections::BTreeMap<(String, String), std::time::Instant>>,
    /// Each cell's relationship types as of a storage sequence, for untyped
    /// patterns: reused only at that exact sequence, where no write can have
    /// added a type.
    #[cfg(feature = "opencypher")]
    pub(crate) edge_type_catalog: StdMutex<std::collections::BTreeMap<String, EdgeTypeCatalog>>,
    /// This shard, weakly, once its owner holds it in an `Arc`
    /// (`enable_topology_on_read`): what a background topology build runs
    /// against without keeping an evicted shard alive. Unset, no build is
    /// ever scheduled and `topology_on_read` only reads the cache.
    pub(crate) topology_self: std::sync::OnceLock<std::sync::Weak<GraphShard>>,
    /// Per (cell, relationship type): demand for a topology compiled from
    /// storage (`topology_on_read`), and when to build the next one.
    pub(crate) topology_demand:
        StdMutex<std::collections::BTreeMap<(String, String), TopologyDemand>>,
    /// Per (cell, relationship type): whether any out-edge segment (a bulk
    /// import's packed adjacency) exists, as of a storage sequence. See
    /// `has_out_segments`.
    pub(crate) out_segment_types:
        StdMutex<std::collections::BTreeMap<(String, String), (crate::StorageSequence, bool)>>,
    /// Per (cell, label): the label's members as one scan read them, as of
    /// a storage sequence (`scan_vertex_label_index_at`). Only filled and
    /// read where a scan reads exactly that sequence's durable state
    /// (`GraphStore::memoizable_reads`), so a hit is the scan's answer.
    /// Decoded vertex records of one cell at one storage sequence, shared by
    /// the queries reading that sequence (`vertex_metadata_for`): each entry
    /// whole (`None`) or the projection on a set of properties.
    #[cfg(feature = "opencypher")]
    pub(crate) vertex_record_memo: StdMutex<VertexRecordMemo>,
    #[cfg(feature = "opencypher")]
    pub(crate) label_scan_memo: StdMutex<LabelScanMemo>,
    /// Per (cell, relationship type, outgoing): every vertex's degree counter,
    /// as `label_scan_memo` (`counted_degrees`).
    #[cfg(feature = "opencypher")]
    pub(crate) degree_scan_memo: StdMutex<DegreeScanMemo>,
    /// Per (cell, type, property, value): the relationship property index's
    /// pairs, as `label_scan_memo` (`scan_edge_property_index_at`).
    #[cfg(feature = "opencypher")]
    pub(crate) edge_index_memo: StdMutex<EdgeIndexMemo>,
    /// Per (cell, seek): a property seek's candidates (`seek_vertex_candidates`:
    /// a range or IN over the vertex property index), as `label_scan_memo`.
    #[cfg(feature = "opencypher")]
    pub(crate) seek_memo: StdMutex<LabelScanMemo>,
    /// How many vertices each seek found last time, at any sequence, or that
    /// it passed the limit it was scanned with: a narrowing seek
    /// (`seek_vertex_candidates_within`) skips one known to be too broad
    /// instead of scanning up to its limit on every query.
    #[cfg(feature = "opencypher")]
    pub(crate) seek_size_hints: StdMutex<std::collections::HashMap<(String, String), usize>>,
    /// Cells known to hold a node whose integer `id` is stored apart from the
    /// vertex it names (`keys::shared_integer_ids`). Once seen it is kept: the
    /// mark goes only once no such node is left (`unmark_shared_integer_ids`),
    /// and a handle that still thinks a cell marked only takes the general
    /// path, which answers either way. An unmarked cell is re-read.
    #[cfg(feature = "opencypher")]
    pub(crate) shared_integer_id_cells: std::sync::Mutex<std::collections::BTreeSet<String>>,
    /// Cells where a node storing a shared integer `id` was deleted, and when:
    /// the next statement there at least `SHARED_ID_CHECK_DELAY` later checks
    /// in the background whether the mark can go. `shared_id_check_pending`
    /// keeps the statements of other cells off the lock.
    #[cfg(feature = "opencypher")]
    pub(crate) shared_id_check_due:
        std::sync::Mutex<std::collections::BTreeMap<String, std::time::Instant>>,
    #[cfg(feature = "opencypher")]
    pub(crate) shared_id_check_pending: std::sync::atomic::AtomicBool,
    /// Whether this handle has read a `shared_integer_ids` mark yet. The first
    /// read is a range read: see `GraphShard::integer_ids_shared`.
    #[cfg(feature = "opencypher")]
    pub(crate) shared_integer_ids_read: std::sync::atomic::AtomicBool,
    /// Cells read as unmarked, with the durable sequence read before that
    /// read: still unmarked while the sequence has not moved (a mark is a
    /// commit). Read and filled only by plain reads, which see the durable
    /// store (`reads_durable_store`).
    #[cfg(feature = "opencypher")]
    pub(crate) unshared_integer_ids_at: arc_swap::ArcSwap<std::collections::BTreeMap<String, u64>>,
    /// See `TrailKernelFeedback`.
    #[cfg(feature = "opencypher")]
    pub(crate) trail_kernel_feedback: arc_swap::ArcSwap<TrailKernelFeedbackMap>,
    /// Per (cell, relationship type): whether any relationship record exists,
    /// as of a storage sequence. A type written only as structural edges has
    /// none, and its edges need no per-edge record scan.
    #[cfg(feature = "opencypher")]
    pub(crate) relationship_record_types:
        StdMutex<std::collections::BTreeMap<(String, String), RelationshipRecordPresence>>,
    /// Per (cell, relationship type): whether each structural edge is exactly
    /// one relationship (no parallel relationships, no structural properties),
    /// as of a storage sequence. See `edge_type_is_simple`.
    #[cfg(feature = "opencypher")]
    pub(crate) simple_relationship_types:
        StdMutex<std::collections::BTreeMap<(String, String), RelationshipRecordPresence>>,
    #[cfg(feature = "opencypher")]
    pub(crate) parsed_row_query_cache:
        StdMutex<BoundedGraphCache<ParsedRowQueryCacheKey, Arc<ParsedRowQuery>>>,
    #[cfg(feature = "opencypher")]
    pub(crate) relationship_rows_cache:
        StdMutex<BoundedGraphCache<RelationshipRowsCacheKey, RelationshipRowsCacheValue>>,
    #[cfg(feature = "opencypher")]
    pub(crate) source_relationship_rows_cache:
        StdMutex<BoundedGraphCache<SourceRelationshipRowsCacheKey, Arc<Vec<VertexId>>>>,
    #[cfg(feature = "opencypher")]
    pub(crate) relationship_property_rows_cache:
        StdMutex<BoundedGraphCache<RelationshipPropertyRowsCacheKey, RelationshipRowsCacheValue>>,
    #[cfg(feature = "opencypher")]
    pub(crate) native_path_result_cache:
        Mutex<BoundedGraphCache<NativePathResultCacheKey, NativePathResultCacheValue>>,
    #[cfg(feature = "opencypher")]
    pub(crate) native_path_page_cursors: Mutex<NativePathPageCursorStore>,
    pub(crate) wal_tail_file_cache: Mutex<crate::shard::topology_tail::WalTailFileCache>,
    pub(crate) wal_tail_overlay_cache: Mutex<crate::shard::topology_tail::WalTailOverlayCache>,
    /// `(cell_id, edge_type)` pairs whose xlog low-water key has been observed
    /// present, so the write path can skip the per-transaction floor check.
    /// Only populated after a read confirms the key exists — a pending put is
    /// never cached, so a rolled-back transaction cannot strand the floor.
    pub(crate) xlog_floor_ensured: StdRwLock<std::collections::HashSet<String>>,
}

#[derive(Clone)]
pub(crate) struct GraphStore {
    inner: Arc<GraphStoreInner>,
}

struct GraphStoreInner {
    path: Path,
    object_store: Arc<dyn ObjectStore>,
    cache: GraphCacheConfig,
    storage_memory: GraphStorageMemoryConfig,
    durability: GraphDurabilityConfig,
    runtime_handle: tokio::runtime::Handle,
    writer_state: Arc<ProcessWriterState>,
    writer_owner_active: AtomicBool,
    reader: AsyncRwLock<Option<Arc<DbReader>>>,
    // A writer loss is acknowledged only by a reader refresh from the same or a later generation.
    reader_refresh_generation: AtomicU64,
    reader_refreshed_generation: AtomicU64,
    reader_open_gate: Mutex<()>,
    reader_refresh_gate: Mutex<()>,
    /// When a read last started a background reader refresh.
    reader_revalidated: StdMutex<Instant>,
    retiring: AtomicBool,
    /// The storage feature level the writer writes (`core::feature_level`),
    /// resolved when it opens; the newest until then.
    feature_level: std::sync::atomic::AtomicU32,
    /// The store's write lock (`GraphShard::acquire_local_write_guard` takes it):
    /// every write holds it to commit, and an explicit transaction holds it
    /// from its first write to its COMMIT.
    write_lock: Arc<Mutex<()>>,
    /// How long a writer waits for `write_lock` (`GraphLimits::max_write_lock_wait_ms`);
    /// zero waits.
    write_lock_wait_ms: AtomicU64,
}

struct ProcessWriterState {
    writer: StdRwLock<Option<Db>>,
    open_gate: Mutex<()>,
    owners: StdMutex<usize>,
    closing: AtomicBool,
    heartbeat_interval: Duration,
    reopen_gate: StdMutex<WriterReopenGate>,
    /// When `refresh_writer_fence` last succeeded; the write path skips it for
    /// `WRITER_FENCE_REFRESH_INTERVAL` after that.
    last_fence_refresh: StdMutex<Option<Instant>>,
    /// A write-path fence refresh is running in the background.
    fence_refresh_running: AtomicBool,
}

/// How long a successful fence refresh stands for the write path.
///
/// The refresh is a manifest read (one LIST and two GETs) and it ran before
/// every write, inside the cell's write lock: three of the five object-store
/// requests a single write made, and a failing LIST hung every write. It is
/// not what keeps a fenced writer out: SlateDB writes each WAL object
/// create-if-absent and a new writer claims the next id, so a stale writer's
/// commit fails with `Fenced` at its WAL PUT whether or not it refreshed (and
/// a refresh could not close that race anyway). It only finds the fence a
/// little earlier, and once a second is early enough.
const WRITER_FENCE_REFRESH_INTERVAL: Duration = Duration::from_secs(1);

/// How stale a reader that is being read may get before a read starts a
/// background refresh (§9(c), B10: unbookmarked reads were exactly the 10 s
/// manifest poll behind). Stale-while-revalidate: the read that notices is
/// served as-is, so no read waits on the object store, and an idle scope still
/// costs only the background poll. Bookmarked reads are unaffected — they
/// already force a refresh to their sequence.
const READER_FRESHNESS_TARGET: Duration = Duration::from_secs(1);

struct ProcessWriterClosingGuard<'a>(&'a AtomicBool);

impl Drop for ProcessWriterClosingGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
struct ProcessWriterKey {
    path: String,
    node_id: String,
}

/// Process-local writer ownership shared by routed runtimes over one physical store.
///
/// Reuse one registry only when every participating runtime addresses the same
/// physical object store. Keeping the identity explicit avoids guessing backend
/// identity from an [`ObjectStore`] wrapper's allocation or display text.
pub struct ProcessWriterRegistry {
    states: StdMutex<BTreeMap<ProcessWriterKey, Weak<ProcessWriterState>>>,
}

impl ProcessWriterRegistry {
    pub fn new() -> Self {
        Self {
            states: StdMutex::new(BTreeMap::new()),
        }
    }
}

impl Default for ProcessWriterRegistry {
    fn default() -> Self {
        Self::new()
    }
}

static PROCESS_WRITER_REGISTRIES: OnceLock<StdMutex<BTreeMap<usize, Weak<ProcessWriterRegistry>>>> =
    OnceLock::new();
static PROCESS_WRITER_CLEANUP_RUNTIME: OnceLock<tokio::runtime::Handle> = OnceLock::new();

fn process_writer_cleanup_runtime() -> &'static tokio::runtime::Handle {
    PROCESS_WRITER_CLEANUP_RUNTIME.get_or_init(|| {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("hydradb-writer-cleanup".to_string())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("build process writer cleanup runtime");
                sender
                    .send(runtime.handle().clone())
                    .expect("publish process writer cleanup runtime");
                runtime.block_on(std::future::pending::<()>());
            })
            .expect("spawn process writer cleanup thread");
        receiver
            .recv()
            .expect("receive process writer cleanup runtime")
    })
}

pub(crate) fn process_writer_registry(
    object_store: &Arc<dyn ObjectStore>,
) -> Arc<ProcessWriterRegistry> {
    let key = Arc::as_ptr(object_store) as *const () as usize;
    let registries = PROCESS_WRITER_REGISTRIES.get_or_init(|| StdMutex::new(BTreeMap::new()));
    let mut registries = registries
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    registries.retain(|_, registry| registry.strong_count() > 0);
    registries
        .get(&key)
        .and_then(Weak::upgrade)
        .unwrap_or_else(|| {
            let registry = Arc::new(ProcessWriterRegistry::new());
            registries.insert(key, Arc::downgrade(&registry));
            registry
        })
}

/// Return the one writer state a graph-node may own for this physical database.
///
/// Standalone shard opens deliberately remain independent: callers use those
/// to model separate processes and SlateDB must still fence competing writers.
/// Routed opens supply their node ID, so duplicate scope runtimes inside one
/// graph-node converge on one handle without sharing across simulated nodes.
fn process_writer_state(
    path: &Path,
    heartbeat_interval: Duration,
    process_writer: Option<(&str, &Arc<ProcessWriterRegistry>)>,
) -> Result<Arc<ProcessWriterState>> {
    let new_state = || {
        Arc::new(ProcessWriterState {
            writer: StdRwLock::new(None),
            open_gate: Mutex::new(()),
            owners: StdMutex::new(0),
            closing: AtomicBool::new(false),
            heartbeat_interval,
            reopen_gate: StdMutex::new(WriterReopenGate::default()),
            last_fence_refresh: StdMutex::new(None),
            fence_refresh_running: AtomicBool::new(false),
        })
    };
    let Some((node_id, registry)) = process_writer else {
        let state = new_state();
        state.add_owner();
        return Ok(state);
    };
    let key = ProcessWriterKey {
        path: path.to_string(),
        node_id: node_id.to_string(),
    };
    let mut states = registry
        .states
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    states.retain(|_, state| state.strong_count() > 0);
    let state = states.get(&key).and_then(Weak::upgrade).unwrap_or_else(|| {
        let state = new_state();
        states.insert(key, Arc::downgrade(&state));
        state
    });
    if state.heartbeat_interval != heartbeat_interval {
        return Err(GraphError::RoutedWriterConfigMismatch {
            path: path.to_string(),
            node_id: node_id.to_string(),
            existing: state.heartbeat_interval,
            requested: heartbeat_interval,
        });
    }
    state.add_owner();
    // Keep selection and owner acquisition atomic. The weak entry remains
    // upgradeable while a final-owner close is in flight because that close
    // holds an Arc to the state. A concurrent opener therefore joins the same
    // closing state and the same open gate instead of creating a second writer.
    drop(states);
    Ok(state)
}

async fn finish_process_writer_owner_release(state: Arc<ProcessWriterState>) -> Result<()> {
    state.close_final_owner_writer().await
}

async fn abandon_process_writer_after_runtime_shutdown(state: Arc<ProcessWriterState>) {
    state.abandon_final_owner_writer().await;
}

fn schedule_process_writer_owner_release(
    runtime_handle: &tokio::runtime::Handle,
    state: Arc<ProcessWriterState>,
) -> tokio::sync::oneshot::Receiver<Result<()>> {
    let release_state = Arc::clone(&state);
    let release_task = runtime_handle
        .spawn(async move { finish_process_writer_owner_release(release_state).await });
    let (result_sender, result_receiver) = tokio::sync::oneshot::channel();
    process_writer_cleanup_runtime().spawn(async move {
        let result = match release_task.await {
            Ok(result) => result,
            Err(error) => {
                tracing::warn!(
                    %error,
                    "writer cleanup runtime stopped; abandoning its inactive writer handle"
                );
                abandon_process_writer_after_runtime_shutdown(state).await;
                Ok(())
            }
        };
        let _ = result_sender.send(result);
    });
    result_receiver
}

static EMPTY_GRAPH_STORE: OnceCell<Db> = OnceCell::const_new();

fn is_active_reader_snapshot_error(error: &slatedb::Error) -> bool {
    matches!(error.kind(), ErrorKind::Invalid)
        && error
            .to_string()
            .contains("cannot close database reader while snapshots are active")
}

async fn close_reader_after_snapshots(reader: Arc<DbReader>) {
    let mut delay = Duration::from_millis(10);
    loop {
        tokio::time::sleep(delay).await;
        match reader.close().await {
            Ok(()) => return,
            Err(error) if is_active_reader_snapshot_error(&error) => {
                delay = (delay * 2).min(Duration::from_secs(1));
            }
            Err(error) => {
                tracing::warn!(%error, "failed to retire SlateDB reader after snapshots drained");
                return;
            }
        }
    }
}

/// The floor of the retry ladder, and the value a fence resets it to.
const FENCE_BACKOFF_FLOOR: Duration = Duration::from_secs(1);

/// The ceiling of the retry ladder. Doubling is applied *before* the wait, so
/// the first plain failure sleeps 2s and the sixth reaches this.
const MAX_FENCE_BACKOFF: Duration = Duration::from_secs(60);

/// How long a shard must wait before it may re-open its writer, and why.
///
/// # Why this is a gate and not a retry loop
///
/// Decision 6 of the rendezvous plan takes its three rules from sleet's
/// `supervise_with` (`../sleet/src/daemon.rs:436-485`), and the third of them is
/// *retry unconditionally, without re-checking ownership*. That rule is safe in
/// sleet and **unsafe here**, for a reason that is entirely about where the code
/// sits rather than about what it does.
///
/// Sleet's retry lives in a daemon supervisor. Nothing is waiting on it, and its
/// reconcile loop cancels the task out of band the moment ownership moves, so a
/// blind retry can never outlive the node's claim to the work. This sits on the
/// **write path**, where there is no out-of-band canceller: a loop that
/// re-promotes on its own authority would walk straight past
/// `ensure_local_writer`, which is the single place ownership is checked, and a
/// fenced non-owner would take the epoch back anyway. That defeats touch point
/// (b) — the one branch this whole plan exists to add.
///
/// So the wait is recorded here and enforced at the promotion gate, which
/// re-derives ownership first. Rules 1 and 2 survive exactly; rule 3 inverts,
/// deliberately.
///
/// # Why it takes `now`
///
/// Same reason as decision 10: a state machine that reads its own clock has to
/// be tested by sleeping. Every method takes the instant, so the tests are plain
/// `#[test]`s over hand-built `Instant`s and the whole policy is checked in
/// microseconds.
#[derive(Debug)]
struct WriterReopenGate {
    /// The earliest instant a writer may be re-opened, or `None` if now.
    not_before: Option<Instant>,
    /// The exponential ladder, advanced by plain failures and reset by a fence.
    backoff: Duration,
}

impl Default for WriterReopenGate {
    fn default() -> Self {
        Self {
            not_before: None,
            backoff: FENCE_BACKOFF_FLOOR,
        }
    }
}

impl WriterReopenGate {
    /// A fence: wait exactly one heartbeat interval, and reset the ladder.
    ///
    /// The interval is sized to give *the rival* time to refresh its view and
    /// stand down, so it is the bare interval rather than anything derived from
    /// the ladder. And the reset is what keeps a converging node from looking
    /// dead: without it, repeated fences ride the ladder to [`MAX_FENCE_BACKOFF`]
    /// even though nothing has actually failed.
    fn note_fence(&mut self, now: Instant, heartbeat_interval: Duration) {
        self.backoff = FENCE_BACKOFF_FLOOR;
        self.not_before = Some(now + heartbeat_interval);
    }

    /// A plain failure: advance the ladder and wait that long.
    ///
    /// Doubling is applied *before* use, so the first failure waits 2s.
    fn note_failure(&mut self, now: Instant) {
        self.backoff = (self.backoff * 2).min(MAX_FENCE_BACKOFF);
        self.not_before = Some(now + self.backoff);
    }

    /// A writer opened, or refreshed cleanly. Clear everything.
    fn note_success(&mut self) {
        self.backoff = FENCE_BACKOFF_FLOOR;
        self.not_before = None;
    }

    /// How much longer the caller must wait, or `None` if it may proceed.
    fn remaining(&self, now: Instant) -> Option<Duration> {
        self.not_before
            .filter(|not_before| *not_before > now)
            .map(|not_before| not_before - now)
    }
}

impl ProcessWriterState {
    fn owners(&self) -> StdMutexGuard<'_, usize> {
        self.owners
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn add_owner(&self) {
        *self.owners() += 1;
    }

    fn is_closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }

    fn begin_release(&self) -> bool {
        let mut owners = self.owners();
        *owners = owners
            .checked_sub(1)
            .expect("process writer owner count underflow");
        if *owners > 0 {
            return false;
        }
        // Set this while owner registration is still excluded. A new owner
        // either joins before the decrement (making it non-final), or joins
        // after this flag is visible and waits for the old handle to close.
        self.closing.store(true, Ordering::Release);
        true
    }

    async fn close_final_owner_writer(&self) -> Result<()> {
        let _open_guard = self.open_gate.lock().await;
        let writer = self
            .writer
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        let result = match writer {
            Some(writer) => writer.close().await.map_err(GraphError::from),
            None => Ok(()),
        };
        self.closing.store(false, Ordering::Release);
        result
    }

    async fn abandon_final_owner_writer(&self) {
        let _open_guard = self.open_gate.lock().await;
        self.writer
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        self.closing.store(false, Ordering::Release);
    }

    async fn retire_writer(&self) -> Result<bool> {
        let _open_guard = self.open_gate.lock().await;
        self.closing.store(true, Ordering::Release);
        let _closing_guard = ProcessWriterClosingGuard(&self.closing);
        let writer = self
            .writer
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        let result = match writer {
            Some(writer) => writer.close().await.map(|_| true).map_err(GraphError::from),
            None => Ok(false),
        };
        result
    }
}

impl Drop for GraphStoreInner {
    fn drop(&mut self) {
        if !self.writer_owner_active.swap(false, Ordering::AcqRel) {
            return;
        }
        let writer_state = Arc::clone(&self.writer_state);
        if !writer_state.begin_release() {
            return;
        }
        drop(schedule_process_writer_owner_release(
            &self.runtime_handle,
            writer_state,
        ));
    }
}

pub(crate) enum GraphStorageSnapshot {
    Writer(Arc<DbSnapshot>),
    Reader(Arc<DbReaderSnapshot>),
    Empty(Arc<DbSnapshot>),
    /// A statement's own write transaction: reads see its snapshot plus the
    /// writes it has made so far (`GraphStore::with_statement_transaction`).
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    Txn(Arc<slatedb::DbTransaction>),
}

/// A write transaction: one a write opened for itself, or the statement's
/// shared one, whose commit waits for the statement's end (see
/// `GraphStore::with_statement_transaction`).
pub(crate) enum GraphTxn {
    /// With the store it was begun on (`GraphStore::writer_identity`), when
    /// known: only such a commit may defer its durable wait to its guard.
    Owned(slatedb::DbTransaction, Option<usize>),
    Shared(Arc<slatedb::DbTransaction>),
}

impl std::ops::Deref for GraphTxn {
    type Target = slatedb::DbTransaction;

    fn deref(&self) -> &slatedb::DbTransaction {
        match self {
            Self::Owned(txn, _) => txn,
            Self::Shared(txn) => txn,
        }
    }
}

impl From<slatedb::DbTransaction> for GraphTxn {
    fn from(txn: slatedb::DbTransaction) -> Self {
        Self::Owned(txn, None)
    }
}

tokio::task_local! {
    /// The write transaction of a statement whose clauses read what earlier
    /// clauses of it wrote: every write begins it, every read reads it.
    static STATEMENT_TRANSACTION: Arc<slatedb::DbTransaction>;
    /// The explicit (BEGIN … COMMIT) transaction a client session has open,
    /// scoped around each of its statements (`ExplicitTransaction`).
    pub(crate) static EXPLICIT_TRANSACTION: Arc<ExplicitTransaction>;
}

/// An explicit transaction: BEGIN to COMMIT or ROLLBACK, any number of
/// statements, committed once.
///
/// Its first write on a store begins one serializable SlateDB transaction
/// there; every later statement's writes go into it and every read of that
/// store reads through it (its own writes included). COMMIT commits it, once,
/// and waits for durability; ROLLBACK, a failed statement or a dropped
/// connection drops it, so nothing it wrote is ever visible. A driver that
/// retries the whole unit of work after a failure therefore never applies a
/// write twice — what a deferred commit gives every SQL engine (Neo4j
/// included), and what committing each statement at RUN could not.
///
/// Its first write takes the store's write lock and holds it to COMMIT, so no
/// other commit lands between its snapshot and its own: every commit is
/// pinned to its snapshot's sequence + 1 (the epoch its records carry), and
/// an optimistic transaction kept open across client round trips would lose
/// to any concurrent write. Strict two-phase locking at store granularity,
/// bounded by a timeout (`expire`) so an idle client cannot hold the store.
/// ponytail: one lock per store serializes explicit writers with every other
/// writer for their duration; record-level locks if that ever limits a
/// workload.
///
/// A write-mode transaction's first statement of any kind takes the lock and
/// opens the storage transaction, so every read it makes is inside it too:
/// a read before the first write taken outside would let two transactions
/// each read what the other then changes (write skew, Adya's G2). A
/// read-only transaction (`mode: r`) takes no lock.
#[derive(Default)]
pub(crate) struct ExplicitTransaction {
    open: StdMutex<ExplicitState>,
    read_only: bool,
    /// Statements of it running now (`begin_activity`); idle when zero.
    active: std::sync::atomic::AtomicUsize,
    /// When it last finished a statement, for the idle timeout.
    last_active: StdMutex<Option<std::time::Instant>>,
    /// What its storage transaction buffers, over all its statements
    /// (`charge_txn_write`).
    written: PooledWriteBytes,
}

#[derive(Default)]
struct ExplicitState {
    /// The store's write lock and its `GraphStore::writer_identity`, from the
    /// transaction's first write: one store per transaction.
    lock: Option<(usize, OwnedMutexGuard<()>)>,
    txn: Option<OpenExplicitTransaction>,
    /// Record claims its MERGEs took (stripe index and guard), held to COMMIT
    /// or ROLLBACK: a MERGE's uniqueness rests on its claim lasting until its
    /// create commits (strict two-phase locking).
    claims: Vec<(usize, OwnedMutexGuard<()>)>,
    /// Ended by its timeout: nothing more may be written, and COMMIT fails.
    expired: bool,
}

#[cfg_attr(not(feature = "bolt-server"), allow(dead_code))]
struct OpenExplicitTransaction {
    txn: Arc<slatedb::DbTransaction>,
    writer: Db,
    await_durable: bool,
    /// Whether a write went into it: one that only read commits nothing.
    wrote: bool,
}

#[cfg_attr(not(feature = "bolt-server"), allow(dead_code))]
impl ExplicitTransaction {
    /// A transaction; `read_only` for BEGIN's `mode: r`.
    pub(crate) fn new(read_only: bool) -> Self {
        Self {
            read_only,
            ..Self::default()
        }
    }

    /// A statement of it starts; the returned guard marks it finished.
    pub(crate) fn begin_activity(self: &Arc<Self>) -> ExplicitActivity {
        self.active.fetch_add(1, Ordering::SeqCst);
        ExplicitActivity(Arc::clone(self))
    }

    /// Whether it has held its store's lock with no statement running for
    /// longer than `limit`: an idle client holding every writer of the store
    /// behind it (PostgreSQL's `idle_in_transaction_session_timeout`).
    pub(crate) fn idle_with_lock_for(&self, limit: std::time::Duration) -> bool {
        if self.active.load(Ordering::SeqCst) > 0 || self.state().lock.is_none() {
            return false;
        }
        self.last_active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some_and(|at| at.elapsed() > limit)
    }

    /// Whether its reads bypass caches of committed data: a write-mode
    /// transaction reads through its own storage transaction.
    pub(crate) fn reads_uncommitted(&self) -> bool {
        !self.read_only
    }

    fn mark_wrote(&self) {
        if let Some(open) = self.state().txn.as_mut() {
            open.wrote = true;
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, ExplicitState> {
        self.open
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn expired_error() -> GraphError {
        GraphError::QueryTimeout {
            operation: "explicit_transaction",
            elapsed_ms: 0,
            limit_ms: 0,
        }
    }

    /// Whether this transaction holds `store`'s write lock; an error when it
    /// holds another store's, or has expired.
    fn holds_lock(&self, store: usize) -> Result<bool> {
        let state = self.state();
        if state.expired {
            return Err(Self::expired_error());
        }
        match &state.lock {
            Some((held, _)) if *held == store => Ok(true),
            Some(_) => Err(GraphError::UnsupportedQuery {
                dialect: "OpenCypher",
                feature: "an explicit transaction spans one graph".to_string(),
            }),
            None => Ok(false),
        }
    }

    /// Takes `store`'s write lock for the rest of the transaction.
    async fn lock_store(&self, store: usize, lock: &Arc<Mutex<()>>, wait_ms: u64) -> Result<()> {
        if self.holds_lock(store)? {
            return Ok(());
        }
        let guard = lock_within(lock, wait_ms).await?;
        let mut state = self.state();
        if state.expired {
            return Err(Self::expired_error());
        }
        if state.lock.is_none() {
            state.lock = Some((store, guard));
        }
        Ok(())
    }

    /// Takes a record claim for the rest of the transaction, without waiting:
    /// an ordinary writer may hold it while it waits for this transaction's
    /// store lock, and waiting here would deadlock against it. A busy claim
    /// fails the statement as contention instead (no-wait deadlock
    /// prevention), and the client retries the transaction, which has written
    /// nothing.
    pub(crate) fn claim(&self, stripe: usize, lock: &Arc<Mutex<()>>) -> Result<()> {
        let mut state = self.state();
        if state.claims.iter().any(|(held, _)| *held == stripe) {
            return Ok(());
        }
        let guard =
            Arc::clone(lock)
                .try_lock_owned()
                .map_err(|_| GraphError::StatementReadConflict {
                    key: format!("statement-record-claim/{stripe}"),
                    committed_seq: 0,
                })?;
        state.claims.push((stripe, guard));
        Ok(())
    }

    /// Commits what the transaction wrote, once, releases the store's lock,
    /// then waits for durability; `None` when it wrote nothing. A commit
    /// conflict fails it, and nothing it wrote is visible.
    pub(crate) async fn commit(&self) -> Result<Option<crate::StorageSequence>> {
        let (open, lock) = {
            let mut state = self.state();
            if state.expired {
                return Err(Self::expired_error());
            }
            (state.txn.take(), state.lock.take())
        };
        // Claims go after the commit, with the lock (`drop(lock)` below).
        let claims = std::mem::take(&mut self.state().claims);
        let Some(open) = open else {
            return Ok(None);
        };
        if !open.wrote {
            // It only read: nothing to commit. Its snapshot may hold a commit
            // still on its way to durability (it reads in-flight commits), so
            // a successful COMMIT waits for it: what a committed transaction
            // read is durable (Aether's condition, PVLDB 2010 §3.1). Not under
            // the lock.
            drop(lock);
            drop(claims);
            if open.await_durable {
                wait_until_durable(&open.writer, open.txn.seqnum()).await?;
            }
            return Ok(None);
        }
        let store = lock.as_ref().map(|(store, _)| *store);
        let txn = Arc::try_unwrap(open.txn).map_err(|_| GraphError::CorruptValue {
            key: "explicit_transaction".to_string(),
            reason: "an explicit transaction was still in use at COMMIT".to_string(),
        })?;
        // Committed under the lock, acknowledged after it is released and the
        // commit is durable (early lock release, as every write).
        let committed =
            crate::codec::commit_txn_strict_with_sequence(GraphTxn::Owned(txn, store), false).await;
        drop(lock);
        drop(claims);
        let sequence = committed?;
        if let (true, Some(sequence)) = (open.await_durable, sequence) {
            wait_until_durable(&open.writer, sequence).await?;
        }
        Ok(sequence)
    }

    /// Drops the transaction and its lock: nothing it wrote is ever visible.
    pub(crate) fn rollback(&self) {
        let mut state = self.state();
        state.txn = None;
        state.lock = None;
        state.claims.clear();
    }

    /// Ends the transaction on its timeout: dropped as by ROLLBACK, and every
    /// later write or COMMIT in it fails.
    pub(crate) fn expire(&self) {
        let mut state = self.state();
        state.expired = true;
        state.txn = None;
        state.lock = None;
        state.claims.clear();
    }
}

tokio::task_local! {
    /// Set to run a statement on the general path only (`fast_paths_enabled`).
    pub(crate) static GENERAL_PATH_ONLY: bool;
}

/// The same, for the whole process (`GRAPH_GENERAL_PATH_ONLY`).
static PROCESS_GENERAL_PATH_ONLY: AtomicBool = AtomicBool::new(false);

/// What the process's query memos hold now (`PROCESS_MEMO_POOL`), in bytes.
pub fn query_memo_bytes() -> u64 {
    #[cfg(feature = "opencypher")]
    return PROCESS_MEMO_POOL.held() as u64;
    #[cfg(not(feature = "opencypher"))]
    0
}

/// Runs every statement in this process on the general path: each fast path
/// declines (`fast_paths_enabled`). For differential testing — a node run
/// so answers what its fast paths must also answer.
pub fn set_general_path_only(general_only: bool) {
    PROCESS_GENERAL_PATH_ONLY.store(general_only, Ordering::Relaxed);
}

/// Whether fast paths may answer. Every fast path is a second implementation
/// of what the general path computes; switching them off gives an oracle to
/// check them against, with no external engine (a differential, metamorphic
/// test: the two must agree on every query).
#[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
pub(crate) fn fast_paths_enabled() -> bool {
    !PROCESS_GENERAL_PATH_ONLY.load(Ordering::Relaxed)
        && !GENERAL_PATH_ONLY
            .try_with(|general| *general)
            .unwrap_or(false)
}

/// A running statement of an explicit transaction (`begin_activity`).
#[cfg_attr(not(feature = "bolt-server"), allow(dead_code))]
pub(crate) struct ExplicitActivity(Arc<ExplicitTransaction>);

impl Drop for ExplicitActivity {
    fn drop(&mut self) {
        *self
            .0
            .last_active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(std::time::Instant::now());
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Whether this task runs a statement of an explicit transaction. Inside one
/// nothing may be retried in place: a SlateDB transaction has no savepoints,
/// so a re-run would apply the failed attempt's writes a second time. The
/// statement fails instead, and the client retries the whole transaction,
/// which has written nothing.
pub(crate) fn in_explicit_transaction() -> bool {
    EXPLICIT_TRANSACTION.try_with(|_| ()).is_ok()
}

/// Whether this task's reads see the store's durable state as it is now: no
/// snapshot scoped (an older one, or a statement's own writes) and no
/// explicit transaction (its own uncommitted writes).
#[cfg(feature = "opencypher")]
pub(crate) fn reads_durable_store() -> bool {
    ACTIVE_STORAGE_SNAPSHOT.try_with(|_| ()).is_err() && !in_explicit_transaction()
}

impl GraphStore {
    /// Whether a scan here reads exactly the state of the sequence
    /// `snapshot()` reports, so a memo of it keyed by that sequence is its
    /// answer: committed data only (`reads_committed_only`; a statement's or
    /// transaction's own writes are not part of any sequence), through a
    /// scoped snapshot or transaction, whose sequence is fixed, or through
    /// the writer at durable level (with the early-release guard it reads
    /// commits not yet durable, past that sequence).
    #[cfg(feature = "opencypher")]
    pub(crate) fn memoizable_reads(&self) -> bool {
        Self::reads_committed_only()
            && (!reads_durable_store()
                || (self.readable_writer().is_some()
                    && matches!(
                        crate::codec::writer_read_level(self.writer_identity()),
                        slatedb::config::DurabilityLevel::Remote
                    )))
    }
}

impl GraphStore {
    /// Whether an entry computed now may be cached under `sequence`, the
    /// state it was read at: committed data only, not the early-release
    /// guard's holder reading the writer past its durable state (see
    /// `memoizable_reads`), and `sequence` durable. A writer that fails before
    /// a sequence is durable loses it, and its successor numbers new commits
    /// from the last durable one, so an entry under a lost sequence would
    /// answer for different data. Plain reads read a durable snapshot, so
    /// they always qualify; reads inside a write statement may not.
    pub(crate) fn cacheable_at(&self, sequence: crate::StorageSequence) -> bool {
        Self::reads_committed_only()
            && match self.readable_writer() {
                Some(writer) => {
                    durable_seq_of(&writer) >= sequence
                        && !crate::codec::holds_early_release_guard_for(self.writer_identity())
                }
                None => true,
            }
    }

    /// The sequence a memo of the current read is kept under, or `None`
    /// where none may be: `memoizable_reads`, at a durable sequence
    /// (`cacheable_at`). Only a transaction's snapshot can be ahead of
    /// durability (the writer's is `durable_snapshot`, a reader's a durable
    /// manifest), so the others skip the check: memos are read per vertex.
    #[cfg(feature = "opencypher")]
    pub(crate) async fn memo_sequence(&self) -> Result<Option<crate::StorageSequence>> {
        if !self.memoizable_reads() {
            return Ok(None);
        }
        let snapshot = self.snapshot().await?;
        let sequence = snapshot.seq();
        let durable =
            !matches!(*snapshot, GraphStorageSnapshot::Txn(_)) || self.cacheable_at(sequence);
        Ok(durable.then_some(sequence))
    }
}

/// Whether this task runs a statement of a write-mode explicit transaction:
/// its first statement of any kind opens its storage transaction, so it needs
/// the cell's writer even when that statement only reads.
#[cfg_attr(not(feature = "query-transport"), allow(dead_code))]
pub(crate) fn in_write_mode_explicit_transaction() -> bool {
    EXPLICIT_TRANSACTION
        .try_with(|explicit| explicit.reads_uncommitted())
        .unwrap_or(false)
}

/// Whether `txn` is the open explicit transaction's.
pub(crate) fn is_explicit_txn(txn: &Arc<slatedb::DbTransaction>) -> bool {
    EXPLICIT_TRANSACTION
        .try_with(|explicit| {
            explicit
                .state()
                .txn
                .as_ref()
                .is_some_and(|open| Arc::ptr_eq(&open.txn, txn))
        })
        .unwrap_or(false)
}

/// Bytes the write transactions of this process hold buffered. SlateDB keeps
/// a transaction's writes in memory until it commits, copies them once more
/// at commit, and bounds neither: one transaction creating a million nodes
/// held a gigabyte, three at commit. Bounded here instead, as Neo4j bounds a
/// transaction (`db.memory.transaction.max`) and all of them together
/// (`db.memory.transaction.total.max`), and TiDB one (`txn-total-size-limit`).
static TXN_WRITE_BYTES_IN_USE: AtomicU64 = AtomicU64::new(0);

/// Per-write bookkeeping SlateDB holds besides a key and value (the batch
/// entry, its map node, sequence and expiry fields).
const TXN_WRITE_OVERHEAD_BYTES: u64 = 64;

/// Bytes charged to one transaction, returned to the process's pool when
/// reset or dropped.
#[derive(Default)]
struct PooledWriteBytes(AtomicU64);

impl PooledWriteBytes {
    fn charge(&self, bytes: u64) -> u64 {
        TXN_WRITE_BYTES_IN_USE.fetch_add(bytes, Ordering::Relaxed);
        self.0.fetch_add(bytes, Ordering::Relaxed) + bytes
    }

    fn reset(&self) {
        let bytes = self.0.swap(0, Ordering::Relaxed);
        let _ = TXN_WRITE_BYTES_IN_USE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
            Some(used.saturating_sub(bytes))
        });
    }
}

impl Drop for PooledWriteBytes {
    fn drop(&mut self) {
        self.reset();
    }
}

/// A client statement's write limits, and what its transaction under way
/// has buffered (by transaction id: a new transaction, a retry's or the next
/// segment's, starts from zero).
struct TxnWriteAccount {
    limit: u64,
    pool_limit: u64,
    txn: StdMutex<u128>,
    bytes: PooledWriteBytes,
}

tokio::task_local! {
    static TXN_WRITES: Arc<TxnWriteAccount>;
}

/// Runs a client statement under `limits`' transaction write limits. Writes
/// outside any such statement (the library's own bulk paths) are not
/// charged.
pub(crate) async fn with_txn_write_limits<F: std::future::Future>(
    limits: &crate::GraphLimits,
    future: F,
) -> F::Output {
    if TXN_WRITES.try_with(|_| ()).is_ok() {
        return future.await;
    }
    let account = TxnWriteAccount {
        limit: limits.max_transaction_write_bytes,
        pool_limit: limits.max_total_transaction_write_bytes,
        txn: StdMutex::new(0),
        bytes: PooledWriteBytes::default(),
    };
    TXN_WRITES.scope(Arc::new(account), future).await
}

/// Charge a write of `key` and `value` bytes to `txn`, before it is made:
/// to the explicit transaction when `txn` is its (all its statements add
/// up), else to the statement's transaction. Past the transaction's limit
/// the transaction is too big (a client error); past the process's pool, too
/// many big ones are open at once (retryable).
fn charge_txn_write(txn: &slatedb::DbTransaction, key: usize, value: usize) -> Result<()> {
    let Ok(account) = TXN_WRITES.try_with(Arc::clone) else {
        return Ok(());
    };
    let bytes = (key + value) as u64 + TXN_WRITE_OVERHEAD_BYTES;
    let explicit = EXPLICIT_TRANSACTION
        .try_with(|explicit| {
            let own = explicit
                .state()
                .txn
                .as_ref()
                .is_some_and(|open| std::ptr::eq(Arc::as_ptr(&open.txn), txn));
            own.then(|| explicit.written.charge(bytes))
        })
        .ok()
        .flatten();
    let used = explicit.unwrap_or_else(|| {
        let id = txn.id().as_u128();
        let mut current = account.txn.lock().unwrap_or_else(|p| p.into_inner());
        if *current != id {
            // ponytail: one transaction at a time per statement; two
            // interleaved would each restart the other's count (under-, never
            // over-counting).
            *current = id;
            account.bytes.reset();
        }
        account.bytes.charge(bytes)
    });
    if used > account.limit {
        return Err(GraphError::AdmissionRejected {
            operation: "transaction_write_bytes",
            actual: used,
            limit: account.limit,
        });
    }
    let total = TXN_WRITE_BYTES_IN_USE.load(Ordering::Relaxed);
    if total > account.pool_limit {
        return Err(GraphError::AdmissionRejected {
            operation: "transaction_write_pool_bytes",
            actual: total,
            limit: account.pool_limit,
        });
    }
    Ok(())
}

/// What a `PROFILE`d statement did (`QUERY_PROFILE`): its storage reads
/// (each get and each scan begun; a memoised answer reads nothing), and the
/// steps the pattern matcher ran, each with the rows it produced and the
/// reads it made.
#[derive(Debug, Default)]
pub struct QueryProfile {
    reads: AtomicU64,
    #[cfg(feature = "opencypher")]
    steps: StdMutex<Vec<QueryProfileStep>>,
}

/// One step of a profiled statement, the same step's runs over several input
/// rows added together.
#[cfg(feature = "opencypher")]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct QueryProfileStep {
    pub operator: String,
    pub details: String,
    pub identifiers: Vec<String>,
    pub rows: u64,
    pub db_hits: u64,
}

#[cfg_attr(not(feature = "client-api"), allow(dead_code))]
impl QueryProfile {
    pub fn reads(&self) -> u64 {
        self.reads.load(Ordering::Relaxed)
    }

    #[cfg(feature = "opencypher")]
    pub fn steps(&self) -> Vec<QueryProfileStep> {
        self.steps
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

tokio::task_local! {
    /// Set while a `PROFILE`d statement runs.
    pub static QUERY_PROFILE: Arc<QueryProfile>;
}

/// Counts one storage read for the statement being profiled, if any.
pub(crate) fn count_profile_read() {
    let _ = QUERY_PROFILE.try_with(|profile| profile.reads.fetch_add(1, Ordering::Relaxed));
}

/// The reads so far of the statement being profiled; `None` when none is.
#[cfg(feature = "opencypher")]
pub(crate) fn profile_reads() -> Option<u64> {
    QUERY_PROFILE.try_with(|profile| profile.reads()).ok()
}

/// Records a step that produced `rows` with `db_hits` reads, added to an
/// earlier run of the same step.
#[cfg(feature = "opencypher")]
pub(crate) fn record_profile_step(
    operator: &str,
    details: String,
    identifiers: Vec<String>,
    rows: u64,
    db_hits: u64,
) {
    let _ = QUERY_PROFILE.try_with(|profile| {
        let mut steps = profile
            .steps
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match steps.iter_mut().find(|step| {
            step.operator == operator && step.details == details && step.identifiers == identifiers
        }) {
            Some(step) => {
                step.rows += rows;
                step.db_hits += db_hits;
            }
            None => steps.push(QueryProfileStep {
                operator: operator.to_string(),
                details,
                identifiers,
                rows,
                db_hits,
            }),
        }
    });
}

/// Whether a store this process writes may hold a uniqueness constraint: set
/// when a writer opens a store with `keys::schema_unique_marker`, or a
/// constraint is created (before it commits, under the store's write lock,
/// so no write after it misses it). Until then a vertex write reads no rules.
/// Never cleared.
pub(crate) static UNIQUE_RULES_MAY_EXIST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Writes into a transaction, each charged first (`charge_txn_write`).
pub(crate) trait CountedTxnWrites {
    fn counted_put(&self, key: impl AsRef<[u8]>, value: impl AsRef<[u8]>) -> Result<()>;
    fn counted_put_with_options(
        &self,
        key: impl AsRef<[u8]>,
        value: impl AsRef<[u8]>,
        options: &slatedb::config::PutOptions,
    ) -> Result<()>;
    fn counted_delete(&self, key: impl AsRef<[u8]>) -> Result<()>;
}

/// The lowest feature level among the stores this process opened writers
/// on (`u32::MAX` before any): escaped names need level 3 there.
static MIN_WRITER_FEATURE_LEVEL: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

/// Before names could hold other bytes (feature level 3) no key component
/// held a `%`; a store below that level still takes none, so a binary from
/// before then can read everything written to it. Conservative across the
/// process: one writer below level 3 refuses them for all (the operator
/// raises `GRAPH_FEATURE_LEVEL` for the whole process).
fn ensure_key_allowed(key: &[u8]) -> Result<()> {
    key_allowed_at(key, MIN_WRITER_FEATURE_LEVEL.load(Ordering::Acquire))
}

fn key_allowed_at(key: &[u8], level: u32) -> Result<()> {
    if key.contains(&b'%') && level < crate::core::feature_level::FEATURE_LEVEL_SCHEMA {
        return Err(GraphError::UnsupportedQuery {
            dialect: "Storage",
            feature: "labels, relationship types and property keys outside [A-Za-z0-9_.-] \
                      need feature level 3 (set GRAPH_FEATURE_LEVEL=3 once every node runs \
                      this version)"
                .to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn escaped_keys_need_feature_level_3() {
    use crate::core::feature_level::{FEATURE_LEVEL_SCHEMA, FEATURE_LEVEL_ZSTD};
    let escaped = b"cell/c/vlabel/My%20Label/00000000000000000001";
    assert!(key_allowed_at(escaped, FEATURE_LEVEL_ZSTD).is_err());
    assert!(key_allowed_at(escaped, FEATURE_LEVEL_SCHEMA).is_ok());
    assert!(key_allowed_at(b"cell/c/vlabel/Plain/00000000000000000001", 1).is_ok());
}

impl CountedTxnWrites for slatedb::DbTransaction {
    fn counted_put(&self, key: impl AsRef<[u8]>, value: impl AsRef<[u8]>) -> Result<()> {
        ensure_key_allowed(key.as_ref())?;
        charge_txn_write(self, key.as_ref().len(), value.as_ref().len())?;
        Ok(self.put(key, value)?)
    }

    fn counted_put_with_options(
        &self,
        key: impl AsRef<[u8]>,
        value: impl AsRef<[u8]>,
        options: &slatedb::config::PutOptions,
    ) -> Result<()> {
        ensure_key_allowed(key.as_ref())?;
        charge_txn_write(self, key.as_ref().len(), value.as_ref().len())?;
        Ok(self.put_with_options(key, value, options)?)
    }

    fn counted_delete(&self, key: impl AsRef<[u8]>) -> Result<()> {
        charge_txn_write(self, key.as_ref().len(), 0)?;
        Ok(self.delete(key)?)
    }
}

/// `lock`, waiting at most `wait_ms` (zero: as long as it takes).
async fn lock_within(lock: &Arc<Mutex<()>>, wait_ms: u64) -> Result<OwnedMutexGuard<()>> {
    if wait_ms == 0 {
        return Ok(Arc::clone(lock).lock_owned().await);
    }
    tokio::time::timeout(
        Duration::from_millis(wait_ms),
        Arc::clone(lock).lock_owned(),
    )
    .await
    .map_err(|_| GraphError::AdmissionRejected {
        operation: "write_lock_wait_ms",
        actual: wait_ms,
        limit: wait_ms,
    })
}

tokio::task_local! {
    /// A client statement's `WriteCounters`: what its committed transactions
    /// changed, and what the transaction under way has changed so far.
    static WRITE_COUNTERS: std::cell::RefCell<StatementWriteCounters>;
}

#[derive(Default)]
struct StatementWriteCounters {
    committed: crate::WriteCounters,
    pending: crate::WriteCounters,
}

/// Runs `future` counting what its writes change (`WriteCounters`).
#[cfg(feature = "opencypher")]
pub(crate) async fn counting_writes<F: std::future::Future>(
    future: F,
) -> (F::Output, crate::WriteCounters) {
    WRITE_COUNTERS
        .scope(Default::default(), async {
            let output = future.await;
            let counters = WRITE_COUNTERS.with(|counters| counters.borrow().committed);
            (output, counters)
        })
        .await
}

/// Records a change into the transaction under way; nothing outside a
/// `counting_writes` scope.
pub(crate) fn count_write(change: impl FnOnce(&mut crate::WriteCounters)) {
    let _ = WRITE_COUNTERS.try_with(|counters| change(&mut counters.borrow_mut().pending));
}

/// A transaction begins: what an earlier attempt recorded and did not commit
/// is dropped.
fn begin_counted_attempt() {
    let _ = WRITE_COUNTERS.try_with(|counters| counters.borrow_mut().pending = Default::default());
}

/// A transaction committed: what it recorded counts.
pub(crate) fn commit_counted_attempt() {
    let _ = WRITE_COUNTERS.try_with(|counters| {
        let mut counters = counters.borrow_mut();
        let pending = std::mem::take(&mut counters.pending);
        counters.committed.add(&pending);
    });
}

impl GraphStorageSnapshot {
    pub(crate) fn seq(&self) -> u64 {
        match self {
            Self::Writer(snapshot) | Self::Empty(snapshot) => snapshot.seq(),
            Self::Reader(snapshot) => snapshot.seq(),
            Self::Txn(txn) => txn.seqnum(),
        }
    }

    /// Whether reads see writes not yet committed (a statement transaction):
    /// structures built from committed data (compiled topology, cached
    /// adjacency) do not describe what this snapshot reads.
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) fn has_pending_writes(&self) -> bool {
        matches!(self, Self::Txn(_))
    }

    pub(crate) fn last_wal_id(&self) -> Option<u64> {
        match self {
            Self::Writer(_) | Self::Txn(_) => None,
            Self::Reader(snapshot) => Some(snapshot.last_wal_id()),
            Self::Empty(_) => Some(0),
        }
    }

    pub(crate) async fn get_with_options(
        &self,
        key: &[u8],
        options: &ReadOptions,
    ) -> std::result::Result<Option<Bytes>, slatedb::Error> {
        count_profile_read();
        match self {
            Self::Writer(snapshot) | Self::Empty(snapshot) => {
                snapshot.get_with_options(key, options).await
            }
            Self::Reader(snapshot) => snapshot.get_with_options(key, options).await,
            Self::Txn(txn) => {
                let options = ReadOptions {
                    durability_filter: slatedb::config::DurabilityLevel::Memory,
                    ..options.clone()
                };
                txn.get_with_options(key, &options).await
            }
        }
    }

    pub(crate) async fn scan_prefix_with_options<T>(
        &self,
        prefix: &[u8],
        subrange: T,
        options: &ScanOptions,
    ) -> std::result::Result<slatedb::DbIterator, slatedb::Error>
    where
        T: slatedb::ByteRangeBounds + Send,
    {
        count_profile_read();
        match self {
            Self::Writer(snapshot) | Self::Empty(snapshot) => {
                snapshot
                    .scan_prefix_with_options(prefix, subrange, options)
                    .await
            }
            Self::Reader(snapshot) => {
                snapshot
                    .scan_prefix_with_options(prefix, subrange, options)
                    .await
            }
            Self::Txn(txn) => {
                let options = options
                    .clone()
                    .with_durability_filter(slatedb::config::DurabilityLevel::Memory);
                txn.scan_prefix_with_options(prefix, subrange, &options)
                    .await
            }
        }
    }
}

impl GraphStore {
    pub(crate) fn lazy(
        path: Path,
        object_store: Arc<dyn ObjectStore>,
        cache: GraphCacheConfig,
        storage_memory: GraphStorageMemoryConfig,
        durability: GraphDurabilityConfig,
        heartbeat_interval: Duration,
        process_writer: Option<(&str, Arc<ProcessWriterRegistry>)>,
    ) -> Result<Self> {
        let runtime_handle = tokio::runtime::Handle::current();
        let writer_state = process_writer_state(
            &path,
            heartbeat_interval,
            process_writer
                .as_ref()
                .map(|(node_id, registry)| (*node_id, registry)),
        )?;
        let inner = Arc::new(GraphStoreInner {
            path,
            object_store,
            cache,
            storage_memory,
            durability,
            runtime_handle,
            writer_state,
            writer_owner_active: AtomicBool::new(true),
            reader: AsyncRwLock::new(None),
            reader_refresh_generation: AtomicU64::new(0),
            reader_refreshed_generation: AtomicU64::new(0),
            reader_open_gate: Mutex::new(()),
            reader_refresh_gate: Mutex::new(()),
            reader_revalidated: StdMutex::new(Instant::now()),
            retiring: AtomicBool::new(false),
            write_lock: Arc::new(Mutex::new(())),
            write_lock_wait_ms: AtomicU64::new(0),
            feature_level: std::sync::atomic::AtomicU32::new(
                crate::core::feature_level::MAX_FEATURE_LEVEL,
            ),
        });
        Ok(Self { inner })
    }

    fn open_writer(&self) -> Option<Db> {
        if self.inner.retiring.load(Ordering::Acquire) || self.inner.writer_state.is_closing() {
            return None;
        }
        self.inner
            .writer_state
            .writer
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn readable_writer(&self) -> Option<Db> {
        let writer = self.open_writer()?;
        if writer.subscribe().borrow().close_reason.is_none() {
            return Some(writer);
        }
        self.clear_closed_writer();
        None
    }

    fn clear_closed_writer(&self) -> bool {
        let mut writer = self
            .inner
            .writer_state
            .writer
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let close_reason = writer
            .as_ref()
            .and_then(|current| current.status().close_reason);
        if let Some(close_reason) = close_reason {
            *writer = None;
            self.inner
                .reader_refresh_generation
                .fetch_add(1, Ordering::AcqRel);
            if close_reason == slatedb::CloseReason::Fenced {
                self.reopen_gate()
                    .note_fence(Instant::now(), self.inner.writer_state.heartbeat_interval);
            }
            return true;
        }
        false
    }

    fn recover_closed_writer_error(&self, error: &slatedb::Error) -> bool {
        if !matches!(error.kind(), ErrorKind::Closed(_)) {
            return false;
        }
        self.clear_closed_writer();
        true
    }

    pub(crate) fn store_path(&self) -> &Path {
        &self.inner.path
    }

    pub(crate) fn object_store(&self) -> &Arc<dyn ObjectStore> {
        &self.inner.object_store
    }

    /// This shard's store path split into the base it shares with its sibling
    /// cells and its own cell id, or `None` if the path has no base to split
    /// off.
    ///
    /// Both cluster types lay shards out as `<base>/<cell_id>`
    /// (`engine/cluster.rs`), so this is where the advisory cell-writer record
    /// goes: beside the cell it describes, derived from where the shard
    /// actually is rather than from a base passed down a second time and free
    /// to disagree.
    ///
    /// `None` means a single-segment path — an embedder that opened a store at
    /// the bucket root — which has no `<base>` and therefore no place to put the
    /// record. The record is advisory, so the callers warn and carry on.
    pub(crate) fn cell_location(&self) -> Option<(Path, String)> {
        let mut parts: Vec<_> = self.inner.path.parts().collect();
        let cell = parts.pop()?;
        if parts.is_empty() {
            return None;
        }
        Some((Path::from_iter(parts), cell.as_ref().to_string()))
    }

    pub(crate) fn writer(&self) -> Result<Db> {
        self.open_writer().ok_or(GraphError::ReadOnlyShardStorage)
    }

    /// Whether this task's reads see only committed data: false inside a
    /// statement transaction, whose reads include its own writes. Caches of
    /// rows read at an epoch hold committed data; they are neither read nor
    /// filled there.
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) fn reads_committed_only() -> bool {
        !ACTIVE_STORAGE_SNAPSHOT
            .try_with(|snapshot| snapshot.has_pending_writes())
            .unwrap_or(false)
            && !EXPLICIT_TRANSACTION
                .try_with(|explicit| explicit.reads_uncommitted())
                .unwrap_or(false)
    }

    /// The open explicit transaction's storage transaction on this store.
    fn explicit_txn(&self) -> Result<Option<Arc<slatedb::DbTransaction>>> {
        let store = self.writer_identity();
        EXPLICIT_TRANSACTION
            .try_with(|explicit| {
                let state = explicit.state();
                match (&state.lock, &state.txn) {
                    (Some((held, _)), Some(open)) if *held == store => {
                        Ok(Some(Arc::clone(&open.txn)))
                    }
                    (Some((held, _)), _) if *held != store => Err(GraphError::UnsupportedQuery {
                        dialect: "OpenCypher",
                        feature: "an explicit transaction spans one graph".to_string(),
                    }),
                    _ => Ok(None),
                }
            })
            .unwrap_or(Ok(None))
    }

    /// Inside an explicit transaction, before a write statement reads
    /// anything: takes the store's lock and opens the storage transaction, so
    /// the statement plans on the state it will commit on (a plan read before
    /// the lock could be overtaken by the transaction holding it).
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) async fn join_explicit_transaction(&self) -> Result<()> {
        self.explicit_txn_or_begin(self.inner.durability.await_durable_writes)
            .await
            .map(|_| ())
    }

    /// The storage transaction a read in this task goes through: a
    /// write-mode explicit transaction's, begun by its first statement of any
    /// kind (`ExplicitTransaction`); `None` otherwise.
    async fn explicit_txn_for_read(&self) -> Result<Option<Arc<slatedb::DbTransaction>>> {
        let write_mode = EXPLICIT_TRANSACTION
            .try_with(|explicit| explicit.reads_uncommitted())
            .unwrap_or(false);
        if !write_mode {
            return Ok(None);
        }
        self.explicit_txn_or_begin(self.inner.durability.await_durable_writes)
            .await
    }

    /// Whether this task's explicit transaction holds this store's write lock.
    /// It then subsumes every finer write lock (permit, writer lane, record
    /// stripes): nothing else can commit, and taking them after the store lock
    /// would invert the order every other writer takes them in (permit, lane,
    /// stripes, then the store lock) and deadlock against a writer waiting
    /// for it.
    pub(crate) fn explicit_holds_write_lock(&self) -> bool {
        let store = self.writer_identity();
        EXPLICIT_TRANSACTION
            .try_with(|explicit| matches!(explicit.holds_lock(store), Ok(true)))
            .unwrap_or(false)
    }

    /// The store's write lock (`GraphShard::acquire_local_write_guard`).
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) fn write_lock(&self) -> Arc<Mutex<()>> {
        Arc::clone(&self.inner.write_lock)
    }

    /// The lock-wait limit for this task: a client statement's
    /// (`with_txn_write_limits`); maintenance and the library's own writes
    /// wait as long as it takes. A cancelled write is waited out
    /// (`settle_cancelled_query`), so without the limit a client's write
    /// queued behind an explicit transaction outlived its own deadline.
    fn write_lock_wait_ms(&self) -> u64 {
        if TXN_WRITES.try_with(|_| ()).is_err() {
            return 0;
        }
        self.inner.write_lock_wait_ms.load(Ordering::Relaxed)
    }

    pub(crate) fn set_write_lock_wait(&self, limit_ms: Option<u64>) {
        self.inner
            .write_lock_wait_ms
            .store(limit_ms.unwrap_or(0), Ordering::Relaxed);
    }

    /// Takes the store's write lock, failing retryably past
    /// `GraphLimits::max_write_lock_wait_ms` (Neo4j's
    /// `LockAcquisitionTimeout`): behind an explicit transaction a writer
    /// can otherwise wait for as long as it stays open.
    pub(crate) async fn lock_for_write(&self) -> Result<OwnedMutexGuard<()>> {
        lock_within(&self.inner.write_lock, self.write_lock_wait_ms()).await
    }

    /// Inside an explicit transaction: takes this store's write lock for the
    /// rest of it (re-entrant), and says so; `false` outside one.
    pub(crate) async fn hold_explicit_write_lock(&self) -> Result<bool> {
        let Ok(explicit) = EXPLICIT_TRANSACTION.try_with(Arc::clone) else {
            return Ok(false);
        };
        explicit
            .lock_store(
                self.writer_identity(),
                &self.inner.write_lock,
                self.write_lock_wait_ms(),
            )
            .await?;
        Ok(true)
    }

    /// The explicit transaction's storage transaction on this store, begun
    /// here by its first write; `None` outside an explicit transaction.
    async fn explicit_txn_or_begin(
        &self,
        await_durable: bool,
    ) -> Result<Option<Arc<slatedb::DbTransaction>>> {
        let Ok(explicit) = EXPLICIT_TRANSACTION.try_with(Arc::clone) else {
            return Ok(None);
        };
        // The lock first: the snapshot is taken with no commit able to land
        // after it before the transaction's own.
        explicit
            .lock_store(
                self.writer_identity(),
                &self.inner.write_lock,
                self.write_lock_wait_ms(),
            )
            .await?;
        if let Some(txn) = self.explicit_txn()? {
            return Ok(Some(txn));
        }
        let writer = self.writer()?;
        let txn = writer
            .begin(slatedb::IsolationLevel::SerializableSnapshot)
            .await?;
        // No wait for the snapshot to be durable (unlike a statement
        // transaction's): its reads see the whole snapshot (`txn_read_options`),
        // and COMMIT acknowledges only once its own commit, and so every one
        // before it, is durable. A wait here, under the store's lock, would put
        // one WAL flush between every two transactions of the store.
        let txn = Arc::new(txn);
        let mut state = explicit.state();
        if state.expired || state.lock.is_none() {
            return Err(ExplicitTransaction::expired_error());
        }
        if let Some(open) = &state.txn {
            return Ok(Some(Arc::clone(&open.txn)));
        }
        state.txn = Some(OpenExplicitTransaction {
            txn: Arc::clone(&txn),
            writer,
            await_durable,
            wrote: false,
        });
        Ok(Some(txn))
    }

    /// Whether this task runs inside a statement's write transaction.
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) fn in_statement_transaction() -> bool {
        STATEMENT_TRANSACTION.try_with(|_| ()).is_ok()
    }

    /// A serializable write transaction: the statement's, when one is open
    /// (its commit is the statement's), else a new one.
    pub(crate) async fn begin_txn(&self) -> Result<GraphTxn> {
        if let Ok(txn) = STATEMENT_TRANSACTION.try_with(Arc::clone) {
            return Ok(GraphTxn::Shared(txn));
        }
        if let Some(txn) = self
            .explicit_txn_or_begin(self.inner.durability.await_durable_writes)
            .await?
        {
            EXPLICIT_TRANSACTION.with(|explicit| explicit.mark_wrote());
            return Ok(GraphTxn::Shared(txn));
        }
        begin_counted_attempt();
        Ok(GraphTxn::Owned(
            self.writer()?
                .begin(slatedb::IsolationLevel::SerializableSnapshot)
                .await?,
            Some(self.writer_identity()),
        ))
    }

    /// Runs `future` inside one write transaction: every write it makes goes
    /// into the transaction, every read reads through it (seeing those
    /// writes), and the transaction commits once, after `future` succeeds.
    /// A failure anywhere leaves nothing written.
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) async fn with_statement_transaction<F, T>(
        &self,
        await_durable: bool,
        future: F,
    ) -> Result<T>
    where
        F: std::future::Future<Output = Result<T>>,
    {
        if let Some(txn) = self.explicit_txn_or_begin(await_durable).await? {
            EXPLICIT_TRANSACTION.with(|explicit| explicit.mark_wrote());
            let snapshot = Arc::new(GraphStorageSnapshot::Txn(Arc::clone(&txn)));
            let output = STATEMENT_TRANSACTION
                .scope(
                    Arc::clone(&txn),
                    ACTIVE_STORAGE_SNAPSHOT.scope(snapshot, future),
                )
                .await?;
            // The statement's writes are in the transaction: they count now,
            // and commit with it.
            commit_counted_attempt();
            return Ok(output);
        }
        let writer = self.writer()?;
        let txn = writer
            .begin(slatedb::IsolationLevel::SerializableSnapshot)
            .await?;
        // Reads in the transaction are durable-only (`read_txn_remote`), but
        // its snapshot, and so the sequence it commits at, already include
        // commits still on their way to durability. Until those land its
        // reads miss them and its commit is still accepted: two concurrent
        // statements read the same relationship-id counter and one overwrote
        // the other's relationship. Wait until the snapshot is durable.
        wait_until_durable(&writer, txn.seqnum()).await?;
        begin_counted_attempt();
        let txn = Arc::new(txn);
        let snapshot = Arc::new(GraphStorageSnapshot::Txn(Arc::clone(&txn)));
        let output = STATEMENT_TRANSACTION
            .scope(
                Arc::clone(&txn),
                ACTIVE_STORAGE_SNAPSHOT.scope(snapshot, future),
            )
            .await;
        let output = output?;
        let txn = Arc::try_unwrap(txn).map_err(|_| GraphError::CorruptValue {
            key: "statement_transaction".to_string(),
            reason: "a statement transaction outlived its statement".to_string(),
        })?;
        // Every commit to the store holds its write lock: an explicit
        // transaction (or a statement escalated to one) holds it from its
        // snapshot to its commit, pinned to that snapshot + 1, and a commit
        // taken without it landed in between and failed that COMMIT. The
        // durable wait comes after the lock is released, as every early
        // release's does: the statement still answers only once durable.
        let lock = self.lock_for_write().await?;
        let sequence = crate::codec::commit_txn_strict_with_sequence(
            GraphTxn::Owned(txn, Some(self.writer_identity())),
            false,
        )
        .await;
        drop(lock);
        if let (true, Ok(Some(sequence))) = (await_durable, &sequence) {
            wait_until_durable(&writer, *sequence).await?;
        }
        sequence?;
        Ok(output)
    }

    /// The SlateDB writer epoch this shard currently holds, or `None` if it
    /// holds no writer.
    ///
    /// Straight off the open handle's manifest snapshot —
    /// `DbStatus.current_manifest` and `VersionedManifest::writer_epoch()` — and
    /// so it costs no I/O. **This is the authority.** The advisory record under
    /// `_cell_writers/v1/` records what this returned at the moment of a
    /// promotion; if the two ever disagree, this one is right.
    /// The storage feature level this store's writer writes.
    pub(crate) fn feature_level(&self) -> u32 {
        self.inner.feature_level.load(Ordering::Relaxed)
    }

    /// The CSC artifact checksum this store's level writes: v2 (xxh3) from
    /// level 2, v1 (FNV) below, which upstream reads.
    pub(crate) fn csc_checksum(&self) -> crate::engine::CscChecksum {
        if self.feature_level() >= crate::core::feature_level::FEATURE_LEVEL_ZSTD {
            crate::engine::CscChecksum::Xxh3
        } else {
            crate::engine::CscChecksum::Fnv1a
        }
    }

    pub(crate) fn writer_epoch(&self) -> Option<u64> {
        self.open_writer()
            .map(|db| db.status().current_manifest.writer_epoch())
    }

    /// Sorted runs in the writer's manifest, every segment's included: each is
    /// a file set a read merges, so a count that keeps growing is the
    /// fragmentation that made one hub read-back take 54 min instead of
    /// minutes (2026-11-04). The in-memory manifest, so no I/O.
    pub(crate) fn sorted_run_count(&self) -> Option<u64> {
        self.open_writer().map(|db| {
            let manifest = db.status().current_manifest;
            let segments: usize = manifest
                .segments()
                .iter()
                .map(|segment| segment.compacted().len())
                .sum();
            (manifest.compacted().len() + segments) as u64
        })
    }

    /// Refresh the writer's manifest, recording a re-open delay if it is fenced.
    ///
    /// A fence surfaces here: another node has taken the epoch while this one
    /// still holds an open handle.
    ///
    /// **This never promotes.** It drops the fenced handle, arms
    /// [`WriterReopenGate`] and hands the error back; the next write re-derives
    /// ownership through `ensure_local_writer` and is held off by
    /// [`GraphStore::writer_reopen_delay`] until the wait is spent. Promoting
    /// from in here would bypass the ownership check entirely — see the note on
    /// [`WriterReopenGate`].
    ///
    /// # The span
    ///
    /// `writer.fence_refresh` is where the writer ping-pong becomes one backend
    /// query. The three attribution fields are declared empty and filled in by
    /// [`Self::log_fence_attribution`] only on the fence arm, so a healthy
    /// refresh carries no extra cost and a fence carries the identity of
    /// whoever took the epoch. Grouping these spans by `hydradb.cell_id` and
    /// counting distinct `hydradb.writer.last_promoted_by` over five minutes is
    /// the incident, stated as a query.
    ///
    /// **Emission only.** Every branch, every gate and every wait below is
    /// exactly as it was; this function deliberately matches sleet's fenced-
    /// handle re-open delay (`../sleet/src/daemon.rs:458-472`) and the timing is
    /// not this plan's to touch.
    pub(crate) async fn refresh_writer_fence(&self) -> Result<()> {
        let span = tracing::info_span!(
            "writer.fence_refresh",
            // `Path::filename` is the cell directory and costs no allocation;
            // `cell_location` is only paid for on the fence arm.
            hydradb.cell_id = self.inner.path.filename().unwrap_or_default(),
            hydradb.writer.epoch = tracing::field::Empty,
            hydradb.writer.last_promoted_by = tracing::field::Empty,
            hydradb.writer.last_promoted_epoch = tracing::field::Empty,
            hydradb.writer.last_promoted_at = tracing::field::Empty,
            error.class = tracing::field::Empty,
        );
        self.refresh_writer_fence_traced().instrument(span).await
    }

    /// [`Self::refresh_writer_fence`] for the write path, which never waits
    /// for it: at most once per [`WRITER_FENCE_REFRESH_INTERVAL`] a write
    /// starts one in the background, bounded by one heartbeat interval.
    ///
    /// It used to run inline under the cell's write lock. With LIST failing
    /// but PUT working (C12), every write then failed after a heartbeat
    /// interval for the whole grace period although its WAL PUT would have
    /// succeeded, and was safe: a fenced writer's WAL PUT is refused
    /// create-if-absent whether or not it refreshed. A fence the background
    /// refresh finds still clears the writer (`refresh_writer_fence_traced`),
    /// so the next write re-promotes or is refused as before.
    pub(crate) async fn refresh_writer_fence_if_due(&self) -> Result<()> {
        let state = &self.inner.writer_state;
        let recent = state
            .last_fence_refresh
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some_and(|at| at.elapsed() < WRITER_FENCE_REFRESH_INTERVAL);
        if recent || state.fence_refresh_running.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let store = self.clone();
        let limit = state.heartbeat_interval;
        self.inner.runtime_handle.spawn(async move {
            match tokio::time::timeout(limit, store.refresh_writer_fence()).await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    tracing::debug!(%error, "background writer fence refresh failed")
                }
                Err(_) => tracing::debug!("background writer fence refresh timed out"),
            }
            store
                .inner
                .writer_state
                .fence_refresh_running
                .store(false, Ordering::Release);
        });
        Ok(())
    }

    /// The body of [`Self::refresh_writer_fence`], running inside its span.
    async fn refresh_writer_fence_traced(&self) -> Result<()> {
        let _open_guard = self.inner.writer_state.open_gate.lock().await;
        // No writer at all is a read-only shard, not a fenced one: waiting
        // promotes nothing, so there is no delay to arm.
        let writer = self
            .open_writer()
            .ok_or(GraphError::ReadOnlyShardStorage)
            .inspect_err(|error| {
                tracing::Span::current().record("error.class", error.class());
            })?;
        match writer.refresh_manifest().await {
            Ok(()) => {
                self.reopen_gate().note_success();
                *self
                    .inner
                    .writer_state
                    .last_fence_refresh
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Instant::now());
                Ok(())
            }
            Err(err) if matches!(err.kind(), ErrorKind::Closed(slatedb::CloseReason::Fenced)) => {
                // Before the handle goes: the epoch this node thought it held.
                // Half of the log line below is meaningless without it.
                let lost_epoch = self.writer_epoch();
                if let Some(epoch) = lost_epoch {
                    tracing::Span::current().record("hydradb.writer.epoch", epoch);
                }
                self.clear_closed_writer();
                self.log_fence_attribution(lost_epoch).await;
                let error: GraphError = err.into();
                // `fencing` is expected, not alarming — the class is here so a
                // dashboard can chart the rate, and the warn that already exists
                // in `log_fence_attribution` stays the only line emitted.
                tracing::Span::current().record("error.class", error.class());
                Err(error)
            }
            // Not a fence, and not a re-open: the handle is still open and
            // still this node's. There is nothing for the gate to pace — a
            // delay armed here would only be spent by some later promotion that
            // this failure says nothing about. The ladder belongs to failed
            // *opens*, which is where `promote_writer` arms it.
            Err(err) => {
                let error: GraphError = err.into();
                tracing::Span::current().record("error.class", error.class());
                Err(error)
            }
        }
    }

    /// Name whoever last successfully promoted, so a fence reads in one line.
    ///
    /// This is the incident in `cell-writer-fencing-pingpong`: three nodes
    /// traded one cell's epoch, and every log line said a write had been fenced
    /// without ever saying by whom, because SlateDB's writer epoch carries no
    /// identity. The advisory record under `_cell_writers/v1/` is where that
    /// identity is written down, and this is the first of its two read paths
    /// (decision 3 of `docs/plans/2026-07-25-rendezvous-placement.md`).
    ///
    /// # Three things this deliberately is not
    ///
    /// It is **not on the write path**: it runs only in the fence arm, which is
    /// an error path that has already lost its writer and is about to return an
    /// error. A GET here costs a request per fence, not per write.
    ///
    /// It **decides nothing**. The record is read, formatted and dropped.
    /// Nothing downstream branches on it — promotion is rendezvous' call, made
    /// in `ensure_local_writer` with no I/O at all, and consulting the record to
    /// decide would be option 3b, which decision 3 rejects.
    ///
    /// It is **not authoritative**. The record says who last *promoted*, which
    /// stops being who *holds* the writer at the moment of the fence this
    /// function is logging. The name is reported as attribution, and every field
    /// is qualified accordingly — if it disagrees with the manifest, the
    /// manifest is right.
    ///
    /// # Why the three fields are also span attributes
    ///
    /// As a warn line these were a genuinely good diagnostic with nothing to
    /// correlate them to — one free-floating message per fence, joinable to the
    /// rest of the incident only by timestamp. Promoted onto the enclosing
    /// `writer.fence_refresh` span they answer the ping-pong question directly:
    /// group by `hydradb.cell_id`, count distinct
    /// `hydradb.writer.last_promoted_by` over a window, and a count above one
    /// *is* the duel. The warn stays exactly as it was, for whoever is tailing a
    /// pod rather than querying a backend.
    async fn log_fence_attribution(&self, lost_epoch: Option<u64>) {
        let Some((base, cell_id)) = self.cell_location() else {
            tracing::warn!(
                path = %self.inner.path,
                lost_epoch,
                "writer fenced; no base path to read the advisory cell-writer record from"
            );
            return;
        };
        match cell_writer::read_cell_writer(self.inner.object_store.as_ref(), &base, &cell_id).await
        {
            Ok(Some(record)) => {
                let span = tracing::Span::current();
                span.record(
                    "hydradb.writer.last_promoted_by",
                    tracing::field::display(&record.node_id),
                );
                span.record("hydradb.writer.last_promoted_epoch", record.epoch);
                span.record(
                    "hydradb.writer.last_promoted_at",
                    tracing::field::display(&record.at),
                );
                tracing::warn!(
                    cell_id,
                    lost_epoch,
                    last_promoted_by = %record.node_id,
                    last_promoted_epoch = record.epoch,
                    last_promoted_at = %record.at,
                    "writer fenced; the advisory record names the last node to promote"
                );
            }
            Ok(None) => tracing::warn!(
                cell_id,
                lost_epoch,
                "writer fenced; no advisory cell-writer record exists to name who took it"
            ),
            Err(error) => tracing::warn!(
                cell_id,
                lost_epoch,
                %error,
                "writer fenced; the advisory cell-writer record could not be read"
            ),
        }
    }

    fn reopen_gate(&self) -> StdMutexGuard<'_, WriterReopenGate> {
        self.inner
            .writer_state
            .reopen_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// How long before this shard may re-open its writer, or `None` if now.
    ///
    /// The promotion gate consults this *after* it has satisfied itself that
    /// this node should own the cell at all. Ownership first, then pacing: a
    /// node that is not the owner must be refused outright rather than merely
    /// asked to wait.
    pub(crate) fn writer_reopen_delay(&self) -> Option<Duration> {
        self.reopen_gate().remaining(Instant::now())
    }

    pub(crate) async fn promote_writer(&self) -> Result<bool> {
        if self.inner.retiring.load(Ordering::Acquire) {
            return Err(GraphError::ReadOnlyShardStorage);
        }
        if self.open_writer().is_some() {
            return Ok(false);
        }
        self.spawn_writer_promotion()
            .await
            .map_err(|error| GraphError::CorruptValue {
                key: format!("{}/writer-promotion", self.inner.path),
                reason: format!("writer promotion task failed: {error}"),
            })?
    }

    /// Close only the routed writer while keeping this shard available for reads.
    ///
    /// Lease loss must withdraw write authority immediately, but evicting the
    /// whole scoped shard would also discard its reader and caches. Promotion
    /// and retirement share `open_gate`, so a request cannot install a new
    /// writer while the old lease holder is still closing its handle.
    pub(crate) async fn retire_writer(&self) -> Result<bool> {
        let retired = self.inner.writer_state.retire_writer().await?;
        if retired {
            self.inner
                .reader_refresh_generation
                .fetch_add(1, Ordering::AcqRel);
        }
        Ok(retired)
    }

    /// Start promotion outside the requesting task's cancellation lifetime.
    ///
    /// Opening SlateDB starts writer background tasks before `Db::build` returns.
    /// If a timed-out Bolt request drops that future, releasing `open_gate` lets a
    /// later request open a second writer while the first open is still alive.
    /// The detached task owns the complete open-and-install sequence, so dropping
    /// its join handle cannot strand a half-open writer.
    fn spawn_writer_promotion(&self) -> tokio::task::JoinHandle<Result<bool>> {
        let store = self.clone();
        tokio::spawn(
            async move { store.promote_writer_owned().await }.instrument(tracing::Span::current()),
        )
    }

    async fn promote_writer_owned(&self) -> Result<bool> {
        if self.inner.retiring.load(Ordering::Acquire) {
            return Err(GraphError::ReadOnlyShardStorage);
        }
        if self.open_writer().is_some() {
            return Ok(false);
        }
        let _open_guard = self.inner.writer_state.open_gate.lock().await;
        if self.inner.retiring.load(Ordering::Acquire) {
            return Err(GraphError::ReadOnlyShardStorage);
        }
        if self.open_writer().is_some() {
            return Ok(false);
        }
        // A failed open is the ladder's case, and the only one: this is where a
        // writer re-open actually happens, so it is the one place a wait can be
        // armed that the next attempt will really spend. Without it a store that
        // refuses every open is retried once per write, which is the hot loop
        // the exponential ladder exists to damp.
        match self.install_writer().await {
            Ok(_) => Ok(true),
            Err(err) => {
                self.reopen_gate().note_failure(Instant::now());
                Err(err)
            }
        }
    }

    /// Open a fresh writer and install it. The caller must already hold
    /// `writer_open_gate`; both the first promotion and a re-promotion after a
    /// fence funnel through here, so the fence path cannot deadlock against
    /// `promote_writer` taking the same gate a second time.
    async fn install_writer(&self) -> Result<Db> {
        let (path, object_store) = (&self.inner.path, &self.inner.object_store);
        let feature_level = crate::core::feature_level::resolve_writer_level(
            object_store,
            path,
            self.inner.storage_memory.feature_level,
            crate::core::feature_level::manifest_has_zstd(object_store, path),
        )
        .await?;
        let writer = open_graph_db(
            path.clone(),
            Arc::clone(object_store),
            &self.inner.cache,
            &self.inner.storage_memory,
            &self.inner.durability,
            feature_level,
        )
        .await?;
        self.inner
            .feature_level
            .store(feature_level, Ordering::Relaxed);
        MIN_WRITER_FEATURE_LEVEL.fetch_min(feature_level, Ordering::AcqRel);
        if writer
            .get(crate::keys::schema_unique_marker().as_bytes())
            .await?
            .is_some()
        {
            UNIQUE_RULES_MAY_EXIST.store(true, Ordering::Release);
        }
        *self
            .inner
            .writer_state
            .writer
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(writer.clone());
        self.reopen_gate().note_success();
        Ok(writer)
    }

    async fn empty_store() -> Result<Db> {
        EMPTY_GRAPH_STORE
            .get_or_try_init(|| {
                Box::pin(async {
                    Db::builder(Path::from("empty"), Arc::new(InMemory::new()))
                        .build()
                        .await
                        .map_err(GraphError::from)
                })
            })
            .await
            .cloned()
    }

    pub(crate) async fn open_reader(&self) -> Result<Option<Arc<DbReader>>> {
        if self.inner.retiring.load(Ordering::Acquire) {
            return Err(GraphError::ReadOnlyShardStorage);
        }
        if let Some(reader) = self.inner.reader.read().await.as_ref().cloned() {
            return Ok(Some(reader));
        }
        let _open_guard = self.inner.reader_open_gate.lock().await;
        if self.inner.retiring.load(Ordering::Acquire) {
            return Err(GraphError::ReadOnlyShardStorage);
        }
        if let Some(reader) = self.inner.reader.read().await.as_ref().cloned() {
            return Ok(Some(reader));
        }
        match open_graph_reader(
            self.inner.path.clone(),
            Arc::clone(&self.inner.object_store),
            &self.inner.cache,
        )
        .await
        {
            Ok(reader) => {
                let reader = Arc::new(reader);
                *self.inner.reader.write().await = Some(Arc::clone(&reader));
                Ok(Some(reader))
            }
            Err(GraphError::Slate(error)) if matches!(error.kind(), ErrorKind::DatabaseMissing) => {
                Self::empty_store().await?;
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Start one background refresh if the reader is past
    /// [`READER_FRESHNESS_TARGET`]; at most one per target per store.
    fn revalidate_reader(&self, reader: &Arc<DbReader>) {
        {
            let mut revalidated = self
                .inner
                .reader_revalidated
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if revalidated.elapsed() < READER_FRESHNESS_TARGET {
                return;
            }
            *revalidated = Instant::now();
        }
        let reader = Arc::clone(reader);
        self.inner.runtime_handle.spawn(async move {
            if let Err(error) = reader.refresh().await {
                tracing::debug!(%error, "background reader refresh failed");
            }
        });
    }

    async fn readable_reader(&self) -> Result<Option<Arc<DbReader>>> {
        let Some(reader) = self.open_reader().await? else {
            return Ok(None);
        };
        if self.inner.reader_refresh_generation.load(Ordering::Acquire)
            == self
                .inner
                .reader_refreshed_generation
                .load(Ordering::Acquire)
        {
            self.revalidate_reader(&reader);
            return Ok(Some(reader));
        }

        let _refresh_guard = self.inner.reader_refresh_gate.lock().await;
        loop {
            let required_generation = self.inner.reader_refresh_generation.load(Ordering::Acquire);
            if required_generation
                == self
                    .inner
                    .reader_refreshed_generation
                    .load(Ordering::Acquire)
            {
                break;
            }
            reader.refresh().await?;
            self.inner
                .reader_refreshed_generation
                .store(required_generation, Ordering::Release);
        }
        Ok(Some(reader))
    }

    /// One identity per underlying writer (handles on the same store share
    /// it), keying the early-release guards held on it.
    pub(crate) fn writer_identity(&self) -> usize {
        Arc::as_ptr(&self.inner.writer_state) as usize
    }

    pub(crate) async fn get_with_options(
        &self,
        key: &[u8],
        options: &ReadOptions,
    ) -> Result<Option<Bytes>> {
        if let Ok(snapshot) = ACTIVE_STORAGE_SNAPSHOT.try_with(Arc::clone) {
            return Ok(snapshot.get_with_options(key, options).await?);
        }
        if let Some(txn) = self.explicit_txn_for_read().await? {
            return Ok(GraphStorageSnapshot::Txn(txn)
                .get_with_options(key, options)
                .await?);
        }
        count_profile_read();
        if let Some(writer) = self.readable_writer() {
            let options = ReadOptions {
                durability_filter: crate::codec::writer_read_level(self.writer_identity()),
                ..options.clone()
            };
            match writer.get_with_options(key, &options).await {
                Ok(value) => return Ok(value),
                Err(error) if self.recover_closed_writer_error(&error) => {}
                Err(error) => return Err(error.into()),
            }
        }
        if let Some(reader) = self.readable_reader().await? {
            return Ok(reader.get_with_options(key, options).await?);
        }
        Ok(Self::empty_store()
            .await?
            .get_with_options(key, options)
            .await?)
    }

    pub(crate) async fn scan_prefix_with_options(
        &self,
        prefix: &[u8],
        start_suffix: Option<Vec<u8>>,
        options: &ScanOptions,
    ) -> Result<slatedb::DbIterator> {
        let explicit = self
            .explicit_txn_for_read()
            .await?
            .map(|txn| Arc::new(GraphStorageSnapshot::Txn(txn)));
        if let Some(snapshot) = ACTIVE_STORAGE_SNAPSHOT
            .try_with(Arc::clone)
            .ok()
            .or(explicit)
        {
            return Ok(match start_suffix {
                Some(start) => {
                    snapshot
                        .scan_prefix_with_options(prefix, start.., options)
                        .await?
                }
                None => {
                    snapshot
                        .scan_prefix_with_options(prefix, .., options)
                        .await?
                }
            });
        }
        count_profile_read();
        if let Some(writer) = self.readable_writer() {
            let options = &options
                .clone()
                .with_durability_filter(crate::codec::writer_read_level(self.writer_identity()));
            let writer_start_suffix = start_suffix.clone();
            let result = match writer_start_suffix {
                Some(start) => {
                    writer
                        .scan_prefix_with_options(prefix, start.., options)
                        .await
                }
                None => writer.scan_prefix_with_options(prefix, .., options).await,
            };
            match result {
                Ok(iter) => return Ok(iter),
                Err(error) if self.recover_closed_writer_error(&error) => {}
                Err(error) => return Err(error.into()),
            }
        }
        if let Some(reader) = self.readable_reader().await? {
            return Ok(match start_suffix {
                Some(start) => {
                    reader
                        .scan_prefix_with_options(prefix, start.., options)
                        .await?
                }
                None => reader.scan_prefix_with_options(prefix, .., options).await?,
            });
        }
        let empty = Self::empty_store().await?;
        Ok(match start_suffix {
            Some(start) => {
                empty
                    .scan_prefix_with_options(prefix, start.., options)
                    .await?
            }
            None => empty.scan_prefix_with_options(prefix, .., options).await?,
        })
    }

    pub(crate) async fn close(&self) -> Result<()> {
        self.inner.retiring.store(true, Ordering::Release);
        let _reader_guard = self.inner.reader_open_gate.lock().await;

        let reader = self.inner.reader.write().await.take();

        let writer_result = if self.inner.writer_owner_active.swap(false, Ordering::AcqRel) {
            if self.inner.writer_state.begin_release() {
                schedule_process_writer_owner_release(
                    &self.inner.runtime_handle,
                    Arc::clone(&self.inner.writer_state),
                )
                .await
                .unwrap_or_else(|_| {
                    Err(GraphError::CorruptValue {
                        key: format!("process-writer/{}", self.inner.path),
                        reason: "writer cleanup supervisor stopped unexpectedly".to_string(),
                    })
                })
            } else {
                Ok(())
            }
        } else {
            Ok(())
        };

        if let Some(reader) = reader {
            match reader.close().await {
                Ok(()) => {}
                Err(error) if is_active_reader_snapshot_error(&error) => {
                    tokio::spawn(close_reader_after_snapshots(reader));
                }
                Err(error) => return Err(error.into()),
            }
        }
        writer_result
    }

    pub(crate) async fn snapshot(&self) -> Result<Arc<GraphStorageSnapshot>> {
        if let Ok(snapshot) = ACTIVE_STORAGE_SNAPSHOT.try_with(Arc::clone) {
            return Ok(snapshot);
        }
        if let Some(txn) = self.explicit_txn_for_read().await? {
            return Ok(Arc::new(GraphStorageSnapshot::Txn(txn)));
        }
        if let Some(writer) = self.readable_writer() {
            match writer.durable_snapshot().await {
                Ok(snapshot) => return Ok(Arc::new(GraphStorageSnapshot::Writer(snapshot))),
                Err(error) if self.recover_closed_writer_error(&error) => {}
                Err(error) => return Err(error.into()),
            }
        }
        if let Some(reader) = self.readable_reader().await? {
            return reader
                .snapshot()
                .await
                .map(|snapshot| Arc::new(GraphStorageSnapshot::Reader(snapshot)))
                .map_err(Into::into);
        }
        Self::empty_store()
            .await?
            .snapshot()
            .await
            .map(|snapshot| Arc::new(GraphStorageSnapshot::Empty(snapshot)))
            .map_err(Into::into)
    }

    pub(crate) async fn reader_snapshot(&self) -> Result<Arc<GraphStorageSnapshot>> {
        if let Some(reader) = self.readable_reader().await? {
            return reader
                .snapshot()
                .await
                .map(|snapshot| Arc::new(GraphStorageSnapshot::Reader(snapshot)))
                .map_err(Into::into);
        }
        Self::empty_store()
            .await?
            .snapshot()
            .await
            .map(|snapshot| Arc::new(GraphStorageSnapshot::Empty(snapshot)))
            .map_err(Into::into)
    }

    pub(crate) async fn durable_sequence(&self) -> Result<u64> {
        if let Some(writer) = self.readable_writer() {
            return Ok(durable_seq_of(&writer));
        }
        Ok(self
            .readable_reader()
            .await?
            .map(|reader| reader.subscribe().borrow().durable_seq)
            .unwrap_or(0))
    }

    pub(crate) async fn refresh_durable_reader(&self) -> Result<u64> {
        let Some(reader) = self.open_reader().await? else {
            return Ok(0);
        };
        let _refresh_guard = self.inner.reader_refresh_gate.lock().await;
        loop {
            let required_generation = self.inner.reader_refresh_generation.load(Ordering::Acquire);
            reader.refresh().await?;
            self.inner
                .reader_refreshed_generation
                .store(required_generation, Ordering::Release);
            if self.inner.reader_refresh_generation.load(Ordering::Acquire) == required_generation {
                break;
            }
        }
        Ok(reader.subscribe().borrow().durable_seq)
    }

    pub(crate) async fn last_durable_wal_id(&self) -> Result<u64> {
        let snapshot = self.snapshot().await?;
        if let Some(last_wal_id) = snapshot.last_wal_id() {
            return Ok(last_wal_id);
        }
        Ok(self.writer()?.last_flushed_wal_id())
    }

    pub(crate) fn wal_reader(&self) -> slatedb::WalReader {
        slatedb::WalReader::new(
            self.inner.path.clone(),
            Arc::clone(&self.inner.object_store),
        )
    }

    /// `scope_snapshot` for a read query, with a vertex metadata cache for
    /// that snapshot (`QueryVertexMetadata`).
    #[cfg(feature = "opencypher")]
    pub(crate) async fn scope_read_query<F>(
        snapshot: Arc<GraphStorageSnapshot>,
        future: F,
    ) -> F::Output
    where
        F: std::future::Future,
    {
        let cache = QueryVertexMetadata {
            snapshot: Arc::clone(&snapshot),
            entries: Default::default(),
            out_neighbors: Default::default(),
            label_members: Default::default(),
            present: Default::default(),
            entries_over_pending_writes: false,
        };
        QUERY_VERTEX_METADATA
            .scope(cache, ACTIVE_STORAGE_SNAPSHOT.scope(snapshot, future))
            .await
    }

    /// `scope_snapshot` for a write statement's MATCH, with the vertex cache
    /// even over the statement's transaction: `UNWIND … MATCH (a {id: row.a}),
    /// (b {id: row.b}) CREATE …` read each endpoint's record 2.6 times (an
    /// existence check, then the metadata), half the point reads of a Cypher
    /// bulk load; sharing them made the load 1.25x faster. The future must
    /// not write.
    #[cfg(feature = "opencypher")]
    pub(crate) async fn scope_write_match<F>(
        snapshot: Arc<GraphStorageSnapshot>,
        future: F,
    ) -> F::Output
    where
        F: std::future::Future,
    {
        let cache = QueryVertexMetadata {
            snapshot: Arc::clone(&snapshot),
            entries: Default::default(),
            out_neighbors: Default::default(),
            label_members: Default::default(),
            present: Default::default(),
            entries_over_pending_writes: true,
        };
        QUERY_VERTEX_METADATA
            .scope(cache, ACTIVE_STORAGE_SNAPSHOT.scope(snapshot, future))
            .await
    }

    pub(crate) async fn scope_snapshot<F>(
        snapshot: Arc<GraphStorageSnapshot>,
        future: F,
    ) -> F::Output
    where
        F: std::future::Future,
    {
        ACTIVE_STORAGE_SNAPSHOT.scope(snapshot, future).await
    }
}

#[cfg(feature = "opencypher")]
pub struct QueryStatsRefreshHandle {
    pub(crate) stop_tx: Option<watch::Sender<bool>>,
    pub(crate) handle: Option<JoinHandle<Result<()>>>,
}

#[cfg(feature = "opencypher")]
impl QueryStatsRefreshHandle {
    pub fn abort(&self) {
        if let Some(handle) = &self.handle {
            handle.abort();
        }
    }

    pub async fn stop(mut self) -> Result<()> {
        if let Some(stop_tx) = self.stop_tx.take() {
            let _ = stop_tx.send(true);
        }
        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        match handle.await {
            Ok(result) => result,
            Err(err) => Err(GraphError::CorruptValue {
                key: "query/stats_refresh_job".to_string(),
                reason: format!("query stats refresh task failed: {err}"),
            }),
        }
    }
}

#[cfg(feature = "opencypher")]
impl Drop for QueryStatsRefreshHandle {
    fn drop(&mut self) {
        if let Some(handle) = &self.handle {
            handle.abort();
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct GraphCacheEntryCounts {
    pub matrix_artifacts: usize,
    pub matrix_adjacencies: usize,
    pub graphblas_matrices: usize,
    #[cfg(feature = "opencypher")]
    pub parsed_row_queries: usize,
    #[cfg(feature = "opencypher")]
    pub relationship_row_sets: usize,
    #[cfg(feature = "opencypher")]
    pub relationship_property_row_sets: usize,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct GraphCacheResidentBytes {
    pub matrix_adjacencies: usize,
    pub graphblas_matrices: usize,
    #[cfg(feature = "opencypher")]
    pub relationship_rows: usize,
    #[cfg(feature = "opencypher")]
    pub source_relationship_rows: usize,
    #[cfg(feature = "opencypher")]
    pub relationship_property_rows: usize,
}

impl GraphCacheResidentBytes {
    pub fn total(&self) -> usize {
        self.matrix_adjacencies
            .saturating_add(self.graphblas_matrices)
            .saturating_add({
                #[cfg(feature = "opencypher")]
                {
                    self.relationship_rows
                        .saturating_add(self.source_relationship_rows)
                        .saturating_add(self.relationship_property_rows)
                }
                #[cfg(not(feature = "opencypher"))]
                {
                    0
                }
            })
    }
}

#[derive(Clone)]
pub(crate) enum GraphWriteAuthority {
    ReadOnly,
    Promotable,
    Writer,
}

#[derive(Clone, Debug)]
pub(crate) enum GraphWriteOp {
    Put(Bytes, Bytes),
    /// An idempotency record: expires after `codec::IDEMPOTENCY_WINDOW`.
    PutIdempotency(Bytes, Bytes),
    Delete(Bytes),
}

static LOCAL_WRITE_GUARD_COUNTER: AtomicU64 = AtomicU64::new(1);

pub(crate) struct LocalWriteGuard {
    pub(crate) token: String,
    /// `None` inside an explicit transaction, which holds the lock itself.
    _guard: Option<OwnedMutexGuard<()>>,
    early_release: Option<EarlyRelease>,
}

/// A guard held by a task whose commits do not wait for durability: the
/// writer to wait on once the guard is released, and the task registered.
struct EarlyRelease {
    writer: Db,
    store: usize,
    task: tokio::task::Id,
}

impl LocalWriteGuard {
    pub(crate) fn new(guard: OwnedMutexGuard<()>) -> Self {
        let counter = LOCAL_WRITE_GUARD_COUNTER.fetch_add(1, Ordering::Relaxed);
        Self {
            token: format!("{}-{}-{counter}", graph_now_millis(), std::process::id()),
            _guard: Some(guard),
            early_release: None,
        }
    }

    /// A guard for a write inside an explicit transaction, which holds the
    /// store's lock until its COMMIT.
    pub(crate) fn within_explicit_transaction() -> Self {
        let counter = LOCAL_WRITE_GUARD_COUNTER.fetch_add(1, Ordering::Relaxed);
        Self {
            token: format!("{}-{}-{counter}", graph_now_millis(), std::process::id()),
            _guard: None,
            early_release: None,
        }
    }

    /// Lets this task's commits under the guard skip the durable wait; the
    /// wait happens in `finish_local_write`, after the guard is released.
    pub(crate) fn release_early(&mut self, writer: Db, store: usize) {
        if let Some(task) = tokio::task::try_id() {
            crate::codec::register_early_release(task, store);
            self.early_release = Some(EarlyRelease {
                writer,
                store,
                task,
            });
        }
    }

    pub(crate) async fn renew(&self) -> Result<()> {
        Ok(())
    }

    pub(crate) async fn release(self) -> Result<()> {
        Ok(())
    }
}

impl Drop for LocalWriteGuard {
    fn drop(&mut self) {
        if let Some(early) = self.early_release.take() {
            crate::codec::unregister_early_release(early.task, early.store);
        }
    }
}

pub(crate) async fn finish_local_write<T>(
    mut guard: LocalWriteGuard,
    result: Result<T>,
) -> Result<T> {
    let Some(early) = guard.early_release.take() else {
        guard.release().await?;
        return result;
    };
    // Everything this guard's task committed is at or below the writer's
    // last committed sequence now (other tasks' commits wait for themselves).
    let committed = early.writer.snapshot().await.map(|snapshot| snapshot.seq());
    crate::codec::unregister_early_release(early.task, early.store);
    guard.release().await?;
    let committed = committed?;
    let value = result?;
    // Inside a durable-ack scope on the same store the wait comes once, after
    // the caller has released its write permit and writer lane too; elsewhere
    // (no scope, or one waiting on another store's writer), here.
    if PENDING_DURABLE
        .try_with(|(pending, store)| {
            (*store == early.store).then(|| pending.note(&early.writer, committed))
        })
        .ok()
        .flatten()
        .is_some()
    {
        return Ok(value);
    }
    wait_until_durable(&early.writer, committed).await?;
    Ok(value)
}

/// What a durable-ack scope's writes committed early: per writer, the highest
/// sequence, waited for on that writer when the scope ends
/// (`GraphShard::with_durable_ack`). Per writer, not the store's current one:
/// a writer that fails loses its commits not yet durable and the next one
/// numbers its own from the last durable sequence, so its durable sequence
/// passing a lost commit's would acknowledge a write that is gone.
#[derive(Default)]
pub(crate) struct PendingDurable(
    StdMutex<Vec<(Db, tokio::sync::watch::Receiver<slatedb::DbStatus>, u64)>>,
);

impl PendingDurable {
    fn note(&self, writer: &Db, sequence: u64) {
        let status = writer.subscribe();
        let mut pending = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match pending
            .iter_mut()
            .find(|(_, seen, _)| seen.same_channel(&status))
        {
            Some(entry) => entry.2 = entry.2.max(sequence),
            None => pending.push((writer.clone(), status, sequence)),
        }
    }

    /// Waits until each writer has made its sequence durable; fails if one
    /// closed first.
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) async fn wait(&self) -> Result<()> {
        let pending = std::mem::take(
            &mut *self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (writer, _, sequence) in pending {
            wait_until_durable(&writer, sequence).await?;
        }
        Ok(())
    }
}

tokio::task_local! {
    /// A durable-ack scope's early commits and the store it acknowledges for.
    pub(crate) static PENDING_DURABLE: (Arc<PendingDurable>, usize);
}

/// The writer's durable sequence, read without cloning its status: `status()`
/// clones the whole status, its manifest included, under the status channel's
/// lock, and every query read it several times (most of a `RETURN 1` at 32
/// tasks, serialised on that lock).
pub(crate) fn durable_seq_of(writer: &Db) -> u64 {
    writer.subscribe().borrow().durable_seq
}

/// Waits until `writer` has made `sequence` durable, or fails if it closes
/// first: a commit that never reached object storage is never acknowledged.
pub(crate) async fn wait_until_durable(writer: &Db, sequence: u64) -> Result<()> {
    let mut status = writer.subscribe();
    let status = status
        .wait_for(|status| status.durable_seq >= sequence || status.close_reason.is_some())
        .await
        .map_err(|_| GraphError::WriteNotDurable {
            sequence,
            reason: "the writer's status channel closed".to_string(),
        })?;
    if status.durable_seq < sequence {
        return Err(GraphError::WriteNotDurable {
            sequence,
            reason: format!("the writer closed: {:?}", status.close_reason),
        });
    }
    Ok(())
}

/// A write conflict the engine may retry in place: never inside an explicit
/// transaction (`in_explicit_transaction`), whose client retries it whole.
pub(crate) fn is_retryable_write_conflict(err: &GraphError) -> bool {
    is_write_conflict(err) && !in_explicit_transaction()
}

/// SlateDB's conflict (`Transaction`), or a commit whose own sequence number
/// (`codec`'s `seqnum`) lost to a concurrent commit, which the next attempt
/// numbers again. Every other `Invalid` is permanent (a missing merge
/// operator, a bad configuration, an out-of-range seek): retried, it failed
/// the same way each time and reached clients as a deadlock, which drivers
/// retry without end.
fn is_write_conflict(err: &GraphError) -> bool {
    matches!(err, GraphError::Slate(err) if match err.kind() {
        ErrorKind::Transaction => true,
        ErrorKind::Invalid => err
            .to_string()
            .contains("invalid sequence number, must be greater than the current max"),
        _ => false,
    })
}

/// What a client sees as contention once the engine's own retries are spent:
/// a write conflict, a statement that read a mark set under it, or retries
/// exhausted (lost every round to other writers; it reached clients as an
/// internal error, which drivers do not retry). Nothing was written;
/// retrying is the fix.
#[cfg_attr(
    not(any(feature = "bolt-server", feature = "http-api")),
    allow(dead_code)
)]
pub(crate) fn is_write_contention(err: &GraphError) -> bool {
    is_write_conflict(err)
        || matches!(
            err,
            GraphError::StatementReadConflict { .. } | GraphError::RetryExhausted { .. }
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live_registry_states(registry: &ProcessWriterRegistry) -> usize {
        registry
            .states
            .lock()
            .unwrap()
            .values()
            .filter(|state| state.strong_count() > 0)
            .count()
    }

    /// A synthetic origin. The gate only ever compares instants and subtracts
    /// them, so any origin works and none of these tests touch a real clock.
    fn origin() -> Instant {
        Instant::now()
    }

    /// Only a conflict or a lost sequence number is retried; a permanent
    /// `Invalid` (a store whose counters need a merge operator) is not.
    #[test]
    fn only_conflicts_and_lost_sequence_numbers_are_write_conflicts() {
        let slate = |error: slatedb::Error| GraphError::Slate(error);
        assert!(is_write_conflict(&slate(slatedb::Error::transaction(
            "transaction conflict".to_string()
        ))));
        assert!(is_write_conflict(&slate(slatedb::Error::invalid(
            "invalid sequence number, must be greater than the current max. provided=`3`, current=`4`"
                .to_string()
        ))));
        assert!(!is_write_conflict(&slate(slatedb::Error::invalid(
            "merge operator missing. A merge operator is required to read merge operands"
                .to_string()
        ))));
        assert!(!is_write_contention(&slate(slatedb::Error::invalid(
            "invalid compaction".to_string()
        ))));
    }

    /// The fork's own `InvalidSequenceNumber`, raised by a commit numbered at
    /// or below the current sequence, is classified as a conflict: guards the
    /// message `is_write_conflict` matches against a fork update.
    #[tokio::test]
    async fn the_forks_lost_sequence_number_is_a_write_conflict() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let db = Db::builder("graph/lost-seqnum", store)
            .build()
            .await
            .unwrap();
        let no_wait = slatedb::config::WriteOptions {
            await_durable: false,
            ..Default::default()
        };
        db.put_with_options(b"a", b"1", &Default::default(), &no_wait)
            .await
            .unwrap();
        db.put_with_options(b"b", b"2", &Default::default(), &no_wait)
            .await
            .unwrap();
        let stale = slatedb::config::WriteOptions {
            seqnum: 1,
            ..no_wait
        };
        let err = db
            .put_with_options(b"c", b"3", &Default::default(), &stale)
            .await
            .expect_err("a sequence number below the current one is refused");
        assert!(is_write_conflict(&GraphError::Slate(err)));
        db.close().await.unwrap();
    }

    #[test]
    fn releasing_a_non_final_process_owner_never_hides_the_writer() {
        let state = ProcessWriterState {
            writer: StdRwLock::new(None),
            open_gate: Mutex::new(()),
            owners: StdMutex::new(2),
            closing: AtomicBool::new(false),
            heartbeat_interval: Duration::from_secs(5),
            reopen_gate: StdMutex::new(WriterReopenGate::default()),
            last_fence_refresh: StdMutex::new(None),
            fence_refresh_running: AtomicBool::new(false),
        };

        assert!(!state.begin_release());
        assert_eq!(*state.owners(), 1);
        assert!(!state.is_closing());
    }

    #[tokio::test]
    async fn final_owner_release_and_reopen_share_one_state_and_gate() {
        let registry = Arc::new(ProcessWriterRegistry {
            states: StdMutex::new(BTreeMap::new()),
        });
        let path = Path::from("graph/final-owner-reopen");
        let node_id = "node-0";
        let state = process_writer_state(&path, Duration::from_secs(5), Some((node_id, &registry)))
            .expect("the routed writer state is registered");

        let open_guard = state.open_gate.lock().await;
        assert!(state.begin_release());
        let release_state = Arc::clone(&state);
        let release =
            tokio::spawn(async move { finish_process_writer_owner_release(release_state).await });
        tokio::task::yield_now().await;

        let reopened =
            process_writer_state(&path, Duration::from_secs(5), Some((node_id, &registry)))
                .expect("a concurrent reopen joins the closing writer state");
        assert!(Arc::ptr_eq(&state, &reopened));
        assert_eq!(*reopened.owners(), 1);

        drop(open_guard);
        release
            .await
            .expect("the release task completes")
            .expect("the final owner releases cleanly");
        assert!(!reopened.is_closing());
        assert_eq!(live_registry_states(&registry), 1);

        assert!(reopened.begin_release());
        finish_process_writer_owner_release(reopened)
            .await
            .expect("the reopened owner releases cleanly");
        drop(state);
        assert_eq!(live_registry_states(&registry), 0);
    }

    #[tokio::test]
    async fn cancelled_caller_cannot_abandon_writer_promotion() {
        let registry = Arc::new(ProcessWriterRegistry::new());
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let store = GraphStore::lazy(
            Path::from("graph/cancelled-writer-promotion"),
            object_store,
            GraphCacheConfig::default(),
            GraphStorageMemoryConfig::default(),
            GraphDurabilityConfig::default(),
            Duration::from_secs(5),
            Some(("node-0", registry)),
        )
        .expect("the routed graph store opens");

        let open_guard = store.inner.writer_state.open_gate.lock().await;
        let request_store = store.clone();
        let request_promotion = tokio::spawn(async move { request_store.promote_writer().await });
        tokio::time::timeout(Duration::from_secs(1), async {
            while Arc::strong_count(&store.inner) < 3 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the request starts its owned promotion task");
        request_promotion.abort();
        assert!(request_promotion
            .await
            .expect_err("the request task is cancelled")
            .is_cancelled());
        drop(open_guard);

        tokio::time::timeout(Duration::from_secs(2), async {
            while store.open_writer().is_none() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("detached promotion finishes after its caller is cancelled");

        assert!(
            !store
                .promote_writer()
                .await
                .expect("the installed writer is reusable"),
            "a later request must reuse the detached promotion's writer"
        );
        store.close().await.expect("the writer closes cleanly");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn dropping_the_final_owner_outside_the_runtime_still_cleans_registration() {
        let registry = Arc::new(ProcessWriterRegistry {
            states: StdMutex::new(BTreeMap::new()),
        });
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let store = GraphStore::lazy(
            Path::from("graph/runtime-free-final-drop"),
            object_store,
            GraphCacheConfig::default(),
            GraphStorageMemoryConfig::default(),
            GraphDurabilityConfig::default(),
            Duration::from_secs(5),
            Some(("node-0", Arc::clone(&registry))),
        )
        .expect("the routed graph store opens inside Tokio");
        assert_eq!(registry.states.lock().unwrap().len(), 1);

        std::thread::spawn(move || drop(store))
            .join()
            .expect("the external drop thread exits");
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if live_registry_states(&registry) == 0 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the process runtime drains final-owner cleanup");
    }

    #[test]
    fn dropping_after_the_construction_runtime_shuts_down_still_cleans_registration() {
        let (store, registry) = std::thread::spawn(|| {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("the construction runtime builds");
            runtime.block_on(async {
                let registry = Arc::new(ProcessWriterRegistry {
                    states: StdMutex::new(BTreeMap::new()),
                });
                let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
                let store = GraphStore::lazy(
                    Path::from("graph/shutdown-runtime-final-drop"),
                    object_store,
                    GraphCacheConfig::default(),
                    GraphStorageMemoryConfig::default(),
                    GraphDurabilityConfig::default(),
                    Duration::from_secs(5),
                    Some(("node-0", Arc::clone(&registry))),
                )
                .expect("the routed graph store opens");
                store
                    .promote_writer()
                    .await
                    .expect("the store installs a writer");
                (store, registry)
            })
        })
        .join()
        .expect("the construction thread exits after dropping its runtime");

        assert_eq!(registry.states.lock().unwrap().len(), 1);
        drop(store);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while live_registry_states(&registry) > 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the process cleanup runtime did not remove the final registration"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Decision 6's rules 1 and 2, which are the two that survive the write-path
    /// context intact.
    ///
    /// A fence waits exactly one heartbeat interval — not the ladder, and not
    /// the larger of the two — because the interval is sized to let the *rival*
    /// re-derive its view and stand down. And it resets the ladder to its floor,
    /// so the plain failure that follows waits 2s (the floor, doubled before
    /// use) rather than the rung it would have reached had the fence advanced
    /// it.
    #[test]
    fn a_fence_waits_one_heartbeat_interval_and_resets_the_ladder_to_its_floor() {
        let now = origin();
        let mut gate = WriterReopenGate::default();

        gate.note_fence(now, Duration::from_secs(5));
        assert_eq!(gate.remaining(now), Some(Duration::from_secs(5)));
        assert_eq!(
            gate.remaining(now + Duration::from_secs(5)),
            None,
            "the wait is over the instant it elapses"
        );

        gate.note_failure(now + Duration::from_secs(5));
        assert_eq!(
            gate.remaining(now + Duration::from_secs(5)),
            Some(Duration::from_secs(2)),
            "the fence reset the ladder, so this is the floor doubled, not a higher rung"
        );
    }

    /// Repeated fences never ride the ladder. Without the reset, a node that is
    /// merely converging on a new view would back off to the 60s cap and look
    /// dead, which is the failure decision 6 rule 1 exists to prevent.
    #[test]
    fn fencing_repeatedly_never_advances_the_ladder() {
        let mut now = origin();
        let mut gate = WriterReopenGate::default();

        for _ in 0..10 {
            gate.note_fence(now, Duration::from_secs(5));
            assert_eq!(gate.remaining(now), Some(Duration::from_secs(5)));
            now += Duration::from_secs(5);
        }
    }

    /// The ladder is sleet's: doubled *before* use, so the first plain failure
    /// waits 2s, and capped, so a store that stays broken is retried every
    /// minute rather than at an ever-receding deadline.
    #[test]
    fn the_failure_ladder_doubles_before_each_wait_and_stops_at_the_maximum() {
        let mut now = origin();
        let mut gate = WriterReopenGate::default();
        let mut waits = Vec::new();

        for _ in 0..8 {
            gate.note_failure(now);
            let wait = gate.remaining(now).expect("a failure always arms the gate");
            waits.push(wait);
            now += wait;
        }

        assert_eq!(
            waits,
            vec![2, 4, 8, 16, 32, 60, 60, 60]
                .into_iter()
                .map(Duration::from_secs)
                .collect::<Vec<_>>()
        );
    }

    /// A clean refresh or a fresh writer clears both halves of the gate, so the
    /// next fence starts from the floor rather than from wherever the last
    /// incident left the ladder.
    #[test]
    fn success_clears_the_wait_and_the_ladder_together() {
        let now = origin();
        let mut gate = WriterReopenGate::default();

        gate.note_failure(now);
        gate.note_failure(now);
        assert!(gate.remaining(now).is_some());

        gate.note_success();
        assert_eq!(gate.remaining(now), None);

        gate.note_failure(now);
        assert_eq!(
            gate.remaining(now),
            Some(Duration::from_secs(2)),
            "back to the floor, not to the rung the earlier failures reached"
        );
    }

    /// An un-armed gate never delays. A shard that has never been fenced must
    /// promote on demand, which is the behaviour every non-contended cell has.
    #[test]
    fn a_gate_that_was_never_armed_lets_the_caller_straight_through() {
        assert_eq!(WriterReopenGate::default().remaining(origin()), None);
    }
}
