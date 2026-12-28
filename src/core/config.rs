use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::Duration;

use slatedb::config::{DbReaderOptions, PreloadLevel, Settings};
#[cfg(test)]
use slatedb::db_cache::DEFAULT_META_CACHE_CAPACITY;
use slatedb::db_cache::{
    CacheLoader, CachedEntry, CachedKey, DbCache, SplitCache, DEFAULT_BLOCK_CACHE_CAPACITY,
};
use slatedb::object_store::{path::Path, ObjectStore};
use slatedb::{Db, DbReader, DbReaderMode};

use crate::{GraphCachePolicy, Result, StorageSequence};

pub const DEFAULT_TRUSTED_APPEND_CHUNK_EDGES: usize = 4_096;
#[cfg(not(test))]
const GRAPH_READER_MANIFEST_POLL_INTERVAL: Duration = Duration::from_secs(10);
#[cfg(test)]
const GRAPH_READER_MANIFEST_POLL_INTERVAL: Duration = Duration::from_millis(10);
/// How often a writer re-reads its manifest (SlateDB's default is 1 s).
///
/// Each poll is a LIST and two GETs, so an idle open scope made ~250 requests a
/// minute, and eight idle scopes ~160k an hour. The poll finds fences and
/// compactor results early; neither needs it to be correct — a fenced writer's
/// next WAL PUT fails create-if-absent, and compacted runs replace SSTs that
/// remain readable until GC — so it matches the reader's interval.
#[cfg(not(test))]
const GRAPH_WRITER_MANIFEST_POLL_INTERVAL: Option<Duration> = Some(Duration::from_secs(10));
#[cfg(test)]
const GRAPH_WRITER_MANIFEST_POLL_INTERVAL: Option<Duration> = None;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphLimits {
    pub max_bulk_import_edges: usize,
    pub max_artifact_source_epochs: StorageSequence,
    pub max_traversal_hops: u8,
    /// Level cap for unbounded `*` traversals. They prune revisited states,
    /// so their work is bounded by the graph and the scan limits; this only
    /// stops a traversal that is still finding new states this deep, which
    /// fails the query rather than truncating it. Explicit ranges keep the
    /// tighter `max_traversal_hops`.
    pub max_unbounded_traversal_levels: u16,
    pub max_artifact_build_edges: u64,
    pub max_query_result_vertices: usize,
    pub max_query_intermediate_rows: usize,
    /// Estimated bytes of intermediate rows one query may build. Rows differ
    /// in size by shape (a three-relationship row is several times a one-node
    /// row), so the row cap alone cannot bound memory.
    pub max_query_memory_bytes: u64,
    /// Estimated bytes of intermediate rows all queries in the process may
    /// hold at once. A query past it fails with a retryable error instead of
    /// the process running out of memory: Neo4j's
    /// `db.memory.transaction.total.max`. FinBench's 8-client mix had eight
    /// 250k-row joins at once and the node was OOM-killed at 7 GiB.
    pub max_total_query_memory_bytes: u64,
    /// Bytes one write transaction (an explicit one over all its
    /// statements) may buffer before it commits; past it the transaction
    /// fails, Neo4j's `TransactionOutOfMemoryError`
    /// (`db.memory.transaction.max`).
    pub max_transaction_write_bytes: u64,
    /// Bytes all write transactions in the process may buffer at once; past
    /// it a write fails retryably (`db.memory.transaction.total.max`).
    pub max_total_transaction_write_bytes: u64,
    /// How long a writer waits for its store's write lock (behind an explicit
    /// transaction, which holds it to COMMIT) before failing retryably:
    /// Neo4j's `db.lock.acquisition.timeout`, PostgreSQL's `lock_timeout`.
    /// Applies to client statements only; `None` waits, bounded by the
    /// holder's own timeouts. The default is the default statement runtime:
    /// a write is not cancelled while it waits, so it is the waiter's only
    /// deadline.
    pub max_write_lock_wait_ms: Option<u64>,
    pub max_query_index_candidates: usize,
    pub max_query_scan_edges: u64,
    pub max_query_runtime_ms: Option<u64>,
    /// Cost cap on the WAL tail walk: the most WAL files a single
    /// `topology_tail_since` may read. Every file is one object-store
    /// round trip, and the span between an old index generation and the
    /// durable head grows with write *activity* (one file per WAL flush),
    /// not with graph size — so an uncapped walk can cost minutes to
    /// derive a delta of a few edges. Past the cap the tail declines
    /// (`Unavailable`), which sends the incremental index build to the
    /// full rebuild and the read path to snapshot adjacency: both cheaper
    /// than the walk the cap refused.
    pub max_wal_tail_files: u64,
}

impl Default for GraphLimits {
    fn default() -> Self {
        Self {
            max_bulk_import_edges: 1_000_000,
            max_artifact_source_epochs: 10_000_000,
            max_traversal_hops: 16,
            max_unbounded_traversal_levels: 1_024,
            max_artifact_build_edges: 10_000_000,
            max_query_result_vertices: 100_000,
            max_query_intermediate_rows: 250_000,
            max_query_memory_bytes: 1 << 30,
            max_total_query_memory_bytes: 2 << 30,
            max_transaction_write_bytes: 256 << 20,
            max_total_transaction_write_bytes: 1 << 30,
            max_write_lock_wait_ms: Some(30_000),
            max_query_index_candidates: 250_000,
            max_query_scan_edges: 1_000_000,
            max_query_runtime_ms: Some(30_000),
            // ~4096 files at 16-way concurrency is ~13 s of tail fetches
            // against real S3 — below a full rebuild at the scales where
            // the incremental path is worth attempting at all.
            max_wal_tail_files: 4_096,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphBackpressurePolicy {
    pub max_concurrent_graph_writes: usize,
    pub max_concurrent_artifact_builds: usize,
    pub max_concurrent_gc_jobs: usize,
}

impl Default for GraphBackpressurePolicy {
    fn default() -> Self {
        Self {
            max_concurrent_graph_writes: 1,
            max_concurrent_artifact_builds: 1,
            max_concurrent_gc_jobs: 1,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct GraphCacheConfig {
    pub object_store_cache_dir: Option<PathBuf>,
    pub object_store_cache_bytes: Option<usize>,
    /// The unit the disk cache fetches and stores (SlateDB's
    /// `part_size_bytes`, a multiple of 1 KiB; `None` keeps SlateDB's 4 MiB).
    /// A miss on a point read fetches one whole part for one block, so a
    /// store larger than the disk cache trades transfer per miss against the
    /// number of requests.
    pub object_store_cache_part_bytes: Option<usize>,
    pub object_store_cache_puts: bool,
    pub preload_sst_on_startup: bool,
    /// Number of immutable SlateDB WAL files fetched concurrently while a
    /// reader opens or catches up. This is bounded independently per retained
    /// graph scope.
    pub reader_wal_replay_concurrency: usize,
    /// In-memory data-block cache, one for the whole process (`None`: 512
    /// MiB). Read when the first store opens.
    pub block_cache_bytes: Option<u64>,
    /// In-memory metadata (SST index and filter) cache, one for the whole
    /// process (`None`: 1 GiB). Read when the first store opens.
    pub meta_cache_bytes: Option<u64>,
}

impl Default for GraphCacheConfig {
    fn default() -> Self {
        Self {
            object_store_cache_dir: None,
            object_store_cache_bytes: None,
            object_store_cache_part_bytes: None,
            object_store_cache_puts: false,
            preload_sst_on_startup: false,
            reader_wal_replay_concurrency: 16,
            block_cache_bytes: None,
            meta_cache_bytes: None,
        }
    }
}

impl GraphCacheConfig {
    pub fn disabled() -> Self {
        Self::default()
    }

    pub fn disk_cache(cache_dir: impl Into<PathBuf>, max_cache_size_bytes: usize) -> Self {
        Self::disk_cache_with_preload(cache_dir, max_cache_size_bytes, true)
    }

    pub fn disk_cache_without_preload(
        cache_dir: impl Into<PathBuf>,
        max_cache_size_bytes: usize,
    ) -> Self {
        Self::disk_cache_with_preload(cache_dir, max_cache_size_bytes, false)
    }

    pub fn disk_cache_with_preload(
        cache_dir: impl Into<PathBuf>,
        max_cache_size_bytes: usize,
        preload_sst_on_startup: bool,
    ) -> Self {
        Self {
            object_store_cache_dir: Some(cache_dir.into()),
            object_store_cache_bytes: Some(max_cache_size_bytes),
            object_store_cache_puts: true,
            preload_sst_on_startup,
            ..Self::default()
        }
    }

    fn apply_to_settings(&self, settings: &mut Settings) {
        if let Some(cache_dir) = &self.object_store_cache_dir {
            settings.object_store_cache_options.root_folder = Some(cache_dir.clone());
        }
        if let Some(max_cache_size_bytes) = self.object_store_cache_bytes {
            settings.object_store_cache_options.max_cache_size_bytes = Some(max_cache_size_bytes);
        }
        if let Some(part_bytes) = self.object_store_cache_part_bytes {
            settings.object_store_cache_options.part_size_bytes = part_bytes;
        }
        settings.object_store_cache_options.cache_on_flush = self.object_store_cache_puts;
        settings.object_store_cache_options.cache_on_compaction = self.object_store_cache_puts;
        if self.preload_sst_on_startup {
            settings
                .object_store_cache_options
                .preload_disk_cache_on_startup = Some(PreloadLevel::AllSst);
        }
    }

    fn apply_to_reader_options(&self, options: &mut DbReaderOptions) {
        if let Some(cache_dir) = &self.object_store_cache_dir {
            options.object_store_cache_options.root_folder = Some(cache_dir.clone());
        }
        if let Some(max_cache_size_bytes) = self.object_store_cache_bytes {
            options.object_store_cache_options.max_cache_size_bytes = Some(max_cache_size_bytes);
        }
        if let Some(part_bytes) = self.object_store_cache_part_bytes {
            options.object_store_cache_options.part_size_bytes = part_bytes;
        }
        options.object_store_cache_options.cache_on_flush = false;
        options.object_store_cache_options.cache_on_compaction = false;
        if self.preload_sst_on_startup {
            options
                .object_store_cache_options
                .preload_disk_cache_on_startup = Some(PreloadLevel::AllSst);
        }
    }
}

/// Non-exhaustive: construct with [`Default::default`] and assign the fields you
/// care about. Every field stays `pub`, so nothing is hidden — but embedders may
/// not use an exhaustive struct literal, which is what lets this crate add
/// options without breaking them.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct GraphOpenOptions {
    pub limits: GraphLimits,
    pub cache: GraphCacheConfig,
    pub durability: GraphDurabilityConfig,
    pub cache_policy: GraphCachePolicy,
    pub backpressure_policy: GraphBackpressurePolicy,
    pub index_policy: GraphIndexPolicy,
    /// How long a fenced writer waits before it may re-open — one heartbeat
    /// interval, sized so the rival has refreshed its view and stood down.
    ///
    /// Decision 5 of `docs/plans/2026-07-25-rendezvous-placement.md` fixes the
    /// default at 5s and the node config validates `interval < timeout` at
    /// startup. It is settable here so a test can pace a fence in milliseconds
    /// instead of sleeping through the production value.
    pub fence_backoff_interval: Duration,
}

// Hand-written rather than derived: `Duration::default()` is zero, and a zero
// fence wait would let a fenced writer re-open immediately, which is the exact
// behaviour touch point (d) exists to stop.
impl Default for GraphOpenOptions {
    fn default() -> Self {
        Self {
            limits: GraphLimits::default(),
            cache: GraphCacheConfig::default(),
            durability: GraphDurabilityConfig::default(),
            cache_policy: GraphCachePolicy::default(),
            backpressure_policy: GraphBackpressurePolicy::default(),
            index_policy: GraphIndexPolicy::default(),
            fence_backoff_interval: DEFAULT_FENCE_BACKOFF_INTERVAL,
        }
    }
}

/// Decision 5's heartbeat interval, which is also the fenced-writer wait.
pub const DEFAULT_FENCE_BACKOFF_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphMemoryConfig {
    pub storage: GraphStorageMemoryConfig,
    pub max_matrix_adjacency_bytes: usize,
    pub max_graphblas_bytes: usize,
    #[cfg(feature = "opencypher")]
    pub max_relationship_rows_bytes: usize,
    #[cfg(feature = "opencypher")]
    pub max_source_relationship_rows_bytes: usize,
    #[cfg(feature = "opencypher")]
    pub max_relationship_property_rows_bytes: usize,
    /// Bytes of cached native path results (`algo.*paths`). Its own budget:
    /// it reused the relationship-row budget, so the two caches together held
    /// twice what either setting said (upstream a3fe61a).
    #[cfg(feature = "opencypher")]
    pub max_native_path_result_bytes: usize,
    pub max_concurrent_matrix_compilations: usize,
}

impl Default for GraphMemoryConfig {
    fn default() -> Self {
        Self {
            storage: GraphStorageMemoryConfig::default(),
            max_matrix_adjacency_bytes: 0,
            max_graphblas_bytes: 128 * 1024 * 1024,
            #[cfg(feature = "opencypher")]
            max_relationship_rows_bytes: 8 * 1024 * 1024,
            #[cfg(feature = "opencypher")]
            max_source_relationship_rows_bytes: 8 * 1024 * 1024,
            #[cfg(feature = "opencypher")]
            max_relationship_property_rows_bytes: 16 * 1024 * 1024,
            #[cfg(feature = "opencypher")]
            max_native_path_result_bytes: 8 * 1024 * 1024,
            max_concurrent_matrix_compilations: 1,
        }
    }
}

impl GraphMemoryConfig {
    pub fn low_memory() -> Self {
        Self {
            storage: GraphStorageMemoryConfig::low_memory(),
            max_matrix_adjacency_bytes: 0,
            max_graphblas_bytes: 32 * 1024 * 1024,
            #[cfg(feature = "opencypher")]
            max_relationship_rows_bytes: 2 * 1024 * 1024,
            #[cfg(feature = "opencypher")]
            max_source_relationship_rows_bytes: 2 * 1024 * 1024,
            #[cfg(feature = "opencypher")]
            max_relationship_property_rows_bytes: 4 * 1024 * 1024,
            #[cfg(feature = "opencypher")]
            max_native_path_result_bytes: 2 * 1024 * 1024,
            ..Self::default()
        }
    }

    pub(crate) fn matrix_compilation_permits(&self) -> usize {
        self.max_concurrent_matrix_compilations.max(1)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphStorageMemoryConfig {
    pub l0_sst_size_bytes: usize,
    pub max_unflushed_bytes: usize,
    pub max_wal_flushes_before_l0_flush: u64,
    pub l0_flush_parallelism: usize,
    /// The storage feature level to raise a store to (`core::feature_level`);
    /// `None` keeps the recorded one, and starts a new graph at the newest.
    pub feature_level: Option<u32>,
}

impl Default for GraphStorageMemoryConfig {
    fn default() -> Self {
        Self {
            l0_sst_size_bytes: 16 * 1024 * 1024,
            max_unflushed_bytes: 64 * 1024 * 1024,
            max_wal_flushes_before_l0_flush: Self::DEFAULT_MAX_WAL_FLUSHES_BEFORE_L0_FLUSH,
            l0_flush_parallelism: 1,
            feature_level: None,
        }
    }
}

impl GraphStorageMemoryConfig {
    /// Bounds sparse-write WAL fan-in (64 replay waves at the default reader
    /// replay concurrency of sixteen) without flooding L0 under dense writes.
    ///
    /// It was 128. With early lock release the WAL flushes ~360 times a
    /// second under 32 writers, so 128 froze a memtable every ~0.35 s; the
    /// tiny L0 SSTs pinned L0 at SlateDB's `l0_max_ssts` (8), every flush
    /// stalled (20-30 stalls per 5 s), unflushed memtables grew to 45 MB and
    /// each in-transaction read probed all of them: sustained `SET` fell from
    /// 7.0k to 1.9k writes/s over 75 s. At 1,024 (and at SlateDB's 4,096)
    /// there were no stalls, L0 stayed at 0-6 and the rate held at 4.3-5.6k.
    /// RocksDB's write-stall guidance is the same: fewer, larger flushes.
    pub const DEFAULT_MAX_WAL_FLUSHES_BEFORE_L0_FLUSH: u64 = 1_024;
    pub const MAX_WAL_FLUSHES_BEFORE_L0_FLUSH: u64 = 4_096;

    pub fn low_memory() -> Self {
        Self {
            l0_sst_size_bytes: 4 * 1024 * 1024,
            max_unflushed_bytes: 16 * 1024 * 1024,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.l0_sst_size_bytes == 0 {
            return Err(crate::GraphError::CorruptValue {
                key: "storage_memory/l0_sst_size_bytes".to_string(),
                reason: "L0 SST size must be greater than zero".to_string(),
            });
        }
        if self.max_unflushed_bytes < self.l0_sst_size_bytes {
            return Err(crate::GraphError::CorruptValue {
                key: "storage_memory/max_unflushed_bytes".to_string(),
                reason: format!(
                    "max unflushed bytes {} must be at least the L0 SST size {}",
                    self.max_unflushed_bytes, self.l0_sst_size_bytes
                ),
            });
        }
        if self.max_wal_flushes_before_l0_flush == 0 {
            return Err(crate::GraphError::CorruptValue {
                key: "storage_memory/max_wal_flushes_before_l0_flush".to_string(),
                reason: "maximum WAL flush count must be greater than zero".to_string(),
            });
        }
        if self.max_wal_flushes_before_l0_flush > Self::MAX_WAL_FLUSHES_BEFORE_L0_FLUSH {
            return Err(crate::GraphError::CorruptValue {
                key: "storage_memory/max_wal_flushes_before_l0_flush".to_string(),
                reason: format!(
                    "maximum WAL flush count must be at most {}",
                    Self::MAX_WAL_FLUSHES_BEFORE_L0_FLUSH
                ),
            });
        }
        if self.l0_flush_parallelism == 0 {
            return Err(crate::GraphError::CorruptValue {
                key: "storage_memory/l0_flush_parallelism".to_string(),
                reason: "L0 flush parallelism must be greater than zero".to_string(),
            });
        }
        Ok(())
    }

    fn apply_to_settings(&self, settings: &mut Settings) -> Result<()> {
        self.validate()?;
        settings.l0_sst_size_bytes = self.l0_sst_size_bytes;
        settings.max_unflushed_bytes = self.max_unflushed_bytes;
        settings.max_wal_flushes_before_l0_flush = self.max_wal_flushes_before_l0_flush;
        settings.l0_flush_parallelism = self.l0_flush_parallelism;
        // Keys are long text (`cell/…/e/out/{type}/{src:020}/{dst:020}`) and
        // several families repeat each edge, so blocks compress well; zstd
        // was ~700 B per edge uncompressed. SSTs record their codec, so
        // stores written before stay readable. `GRAPH_SST_COMPRESSION=none`
        // writes uncompressed SSTs (A/B of zstd's CPU cost).
        settings.compression_codec = match std::env::var("GRAPH_SST_COMPRESSION").as_deref() {
            Ok("none") => None,
            _ => Some(slatedb::config::CompressionCodec::Zstd),
        };
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GraphIndexPolicy {
    #[default]
    Full,
    OutboundOnly,
}

impl GraphIndexPolicy {
    pub fn write_reverse_index(self) -> bool {
        matches!(self, Self::Full)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphDurabilityConfig {
    pub wal_flush_interval_ms: Option<u64>,
    pub await_durable_writes: bool,
    /// Release the write guard once a commit is in the WAL buffer and wait
    /// for its durability after: the next writer's work overlaps this one's
    /// flush, and commits made meanwhile share it (early lock release and
    /// flush pipelining — Johnson et al., "Aether", VLDB 2010). A write is
    /// still acknowledged only once durable; the writer's own reads see the
    /// commits in flight ahead of it, and queries keep reading durable
    /// snapshots. On by default, as in `graph-node`
    /// (`GRAPH_EARLY_LOCK_RELEASE`): off, every write held the cell's writer
    /// lane through its own flush, so writes did not scale with clients
    /// (~340/s from 1 to 32 writers, R16).
    pub early_lock_release: bool,
}

impl Default for GraphDurabilityConfig {
    fn default() -> Self {
        Self {
            wal_flush_interval_ms: Some(1),
            await_durable_writes: true,
            early_lock_release: true,
        }
    }
}

impl GraphDurabilityConfig {
    pub fn slatedb_default() -> Self {
        Self {
            wal_flush_interval_ms: Some(100),
            await_durable_writes: true,
            early_lock_release: true,
        }
    }

    pub fn low_latency_durable(flush_interval_ms: u64) -> Self {
        Self {
            wal_flush_interval_ms: Some(flush_interval_ms.max(1)),
            await_durable_writes: true,
            early_lock_release: true,
        }
    }

    pub fn with_await_durable_writes(mut self, await_durable_writes: bool) -> Self {
        self.await_durable_writes = await_durable_writes;
        self
    }

    pub fn with_early_lock_release(mut self, early_lock_release: bool) -> Self {
        self.early_lock_release = early_lock_release;
        self
    }

    fn apply_to_settings(&self, settings: &mut Settings) {
        settings.flush_interval = self.wal_flush_interval_ms.map(Duration::from_millis);
        if let Some(interval) = GRAPH_WRITER_MANIFEST_POLL_INTERVAL {
            settings.manifest_poll_interval = interval;
        }
    }
}

/// SlateDB's default in-memory cache sizes (a 512 MiB block cache and a 128
/// MiB metadata cache), with one fix: an entry loaded on a cache miss is
/// copied into its own allocation before it is cached.
///
/// A loaded block is a slice of the object-store read that produced it, and
/// with the disk cache on that read is a whole 4 MiB part. SlateDB clamps
/// entries on `insert`, but its `fetch_*` path hands the loader's result to
/// foyer unclamped, while the weigher charges only the slice. Every cached
/// 4 KiB block therefore pinned a 4 MiB buffer: 750 untyped 1-hop queries took
/// a 50k-person node from 0.3 to 4.3 GiB on a 616 MiB store.
/// ponytail: belongs in SlateDB's `SplitCache::fetch_*`; drop this once it is fixed there.
struct ClampingDbCache(SplitCache);

/// One block cache and one metadata cache for every store this process opens,
/// writers and readers of every scope alike. SlateDB keys each opener's
/// entries apart (`CachedKey::scope_id`), so they share capacity, not entries.
/// A cache per opener made memory grow with open scopes (640 MiB each, up to
/// 32 scopes) while each stayed too small for one large store. A capacity is
/// a limit, not an allocation: a small store never fills it.
static SHARED_DB_CACHE: OnceLock<SharedDbCache> = OnceLock::new();

/// The shared cache, and its two foyer caches for `OpenerCache`'s
/// synchronous removal.
struct SharedDbCache {
    db: Arc<dyn DbCache>,
    block: Arc<S3FifoCache>,
    meta: Arc<S3FifoCache>,
    /// The block and metadata capacities it was made with: the first store's.
    bytes: (u64, u64),
}

impl SharedDbCache {
    fn contains(&self, key: &CachedKey) -> bool {
        self.block.0.contains(key) || self.meta.0.contains(key)
    }

    fn remove(&self, key: &CachedKey) {
        self.block.0.remove(key);
        self.meta.0.remove(key);
    }
}

/// Default metadata (SST index and filter) cache. An 11.6M-row store needed
/// more than 128 MiB: every lookup reloaded and re-validated multi-MB filters,
/// one-hop reads 207 ms against 1.2 ms at 1 GiB. Its manifest put the indexes
/// and filters at 124 MB, but that is compressed on disk; the cache weighs
/// them decoded, several times larger, so it is sized here, not from manifests.
pub const DEFAULT_META_CACHE_BYTES: u64 = 1024 * 1024 * 1024;

fn shared_db_cache(config: &GraphCacheConfig) -> &'static SharedDbCache {
    let block_bytes = config
        .block_cache_bytes
        .unwrap_or(DEFAULT_BLOCK_CACHE_CAPACITY);
    let meta_bytes = config.meta_cache_bytes.unwrap_or(DEFAULT_META_CACHE_BYTES);
    let shared = SHARED_DB_CACHE.get_or_init(|| {
        let block = Arc::new(S3FifoCache::new(
            block_bytes,
            cache_shards(block_bytes, BLOCK_CACHE_MIN_SHARD_BYTES),
        ));
        let meta = Arc::new(S3FifoCache::new(
            meta_bytes,
            cache_shards(meta_bytes, META_CACHE_MIN_SHARD_BYTES),
        ));
        SharedDbCache {
            db: Arc::new(ClampingDbCache(
                SplitCache::new()
                    .with_block_cache(Some(Arc::clone(&block) as Arc<dyn DbCache>))
                    .with_meta_cache(Some(Arc::clone(&meta) as Arc<dyn DbCache>)),
            )),
            block,
            meta,
            bytes: (block_bytes, meta_bytes),
        }
    });
    // The first store's sizes hold for the process: a later store asking for
    // others was silently given them.
    if shared.bytes != (block_bytes, meta_bytes) {
        tracing::warn!(
            requested_block_cache_bytes = block_bytes,
            requested_meta_cache_bytes = meta_bytes,
            block_cache_bytes = shared.bytes.0,
            meta_cache_bytes = shared.bytes.1,
            "the process shares one block and metadata cache, sized by the first store opened: \
             these sizes are ignored"
        );
    }
    shared
}

/// One opened store's view of the shared cache. SlateDB keys every entry by
/// its opener (`CachedKey::scope_id`, a counter never reused), so once the
/// store closes nothing can read its entries again; kept, they held memory
/// and capacity until evicted (a benchmark reopening a 200k-edge store had
/// 43 MiB of such entries live after closing everything). This records the
/// keys the store inserts, on a miss only, and removes them when SlateDB
/// drops it, with the store. A hit is answered by a lookup before any loader
/// is wrapped.
struct OpenerCache {
    shared: &'static SharedDbCache,
    keys: Arc<StdMutex<KeyTracker<CachedKey>>>,
}

impl OpenerCache {
    fn new(shared: &'static SharedDbCache) -> Self {
        Self {
            shared,
            keys: Arc::new(StdMutex::new(KeyTracker::default())),
        }
    }

    fn track(&self, key: &CachedKey) {
        let shared = self.shared;
        self.keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .add(key.clone(), |key| shared.contains(key));
    }

    /// The loader, recording its key when it runs: a miss, which caches it.
    fn tracking(&self, key: &CachedKey, loader: CacheLoader) -> CacheLoader {
        let (shared, keys, key) = (self.shared, Arc::clone(&self.keys), key.clone());
        Box::new(move || {
            keys.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .add(key, |key| shared.contains(key));
            loader()
        })
    }
}

impl Drop for OpenerCache {
    fn drop(&mut self) {
        let keys = std::mem::take(
            &mut *self
                .keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for key in keys.into_keys() {
            self.shared.remove(&key);
            #[cfg(test)]
            EVICTED_ON_DROP
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(key);
        }
    }
}

/// The keys closed stores removed (tests: none may remain cached).
#[cfg(test)]
static EVICTED_ON_DROP: StdMutex<Vec<CachedKey>> = StdMutex::new(Vec::new());

/// Whether every key a closed store removed is gone from the shared cache,
/// and how many there were.
#[cfg(all(test, feature = "opencypher"))]
pub(crate) fn closed_stores_left_nothing_cached() -> (bool, usize) {
    let evicted = EVICTED_ON_DROP
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let shared = shared_db_cache(&GraphCacheConfig::default());
    (
        evicted.iter().all(|key| !shared.contains(key)),
        evicted.len(),
    )
}

/// The keys an opener inserted, bounded: past twice the last count, the ones
/// the cache has since evicted are dropped. A key is checked only from the
/// sweep after the one it was added before, so the insert that follows its
/// loader has finished by then.
#[derive(Debug)]
struct KeyTracker<K> {
    older: std::collections::HashSet<K>,
    recent: std::collections::HashSet<K>,
    sweep_at: usize,
}

impl<K> Default for KeyTracker<K> {
    fn default() -> Self {
        Self {
            older: std::collections::HashSet::new(),
            recent: std::collections::HashSet::new(),
            sweep_at: KEY_TRACKER_MIN_SWEEP,
        }
    }
}

/// The smallest number of tracked keys a sweep waits for.
const KEY_TRACKER_MIN_SWEEP: usize = 4096;

impl<K: std::hash::Hash + Eq> KeyTracker<K> {
    fn add(&mut self, key: K, cached: impl Fn(&K) -> bool) {
        self.recent.insert(key);
        if self.older.len() + self.recent.len() >= self.sweep_at {
            self.older.retain(|key| cached(key));
            let recent = std::mem::take(&mut self.recent);
            self.older.extend(recent);
            self.sweep_at = (self.older.len() * 2).max(KEY_TRACKER_MIN_SWEEP);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.older.len() + self.recent.len()
    }

    fn into_keys(self) -> impl Iterator<Item = K> {
        self.older.into_iter().chain(self.recent)
    }
}

#[async_trait::async_trait]
impl DbCache for OpenerCache {
    async fn get_block(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        self.shared.db.get_block(key).await
    }
    async fn get_index(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        self.shared.db.get_index(key).await
    }
    async fn get_filter(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        self.shared.db.get_filter(key).await
    }
    async fn get_stats(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        self.shared.db.get_stats(key).await
    }
    async fn insert(&self, key: CachedKey, value: CachedEntry) {
        self.track(&key);
        self.shared.db.insert(key, value).await
    }
    async fn remove(&self, key: &CachedKey) {
        self.shared.db.remove(key).await
    }
    fn entry_count(&self) -> u64 {
        self.shared.db.entry_count()
    }
    /// The shared cache outlives every store: closing one closes nothing.
    async fn close(&self) -> std::result::Result<(), slatedb::Error> {
        Ok(())
    }
    async fn fetch_block(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        // A hit (nearly every lookup) returns before any loader is wrapped:
        // the tracking and clamping boxes cost an allocation each.
        if let Some(entry) = self.shared.db.get_block(&key).await? {
            return Ok(entry);
        }
        let loader = self.tracking(&key, loader);
        self.shared.db.fetch_block(key, loader).await
    }
    async fn fetch_index(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        // A hit (nearly every lookup) returns before any loader is wrapped:
        // the tracking and clamping boxes cost an allocation each.
        if let Some(entry) = self.shared.db.get_index(&key).await? {
            return Ok(entry);
        }
        let loader = self.tracking(&key, loader);
        self.shared.db.fetch_index(key, loader).await
    }
    async fn fetch_filter(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        // A hit (nearly every lookup) returns before any loader is wrapped:
        // the tracking and clamping boxes cost an allocation each.
        if let Some(entry) = self.shared.db.get_filter(&key).await? {
            return Ok(entry);
        }
        let loader = self.tracking(&key, loader);
        self.shared.db.fetch_filter(key, loader).await
    }
    async fn fetch_stats(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        // A hit (nearly every lookup) returns before any loader is wrapped:
        // the tracking and clamping boxes cost an allocation each.
        if let Some(entry) = self.shared.db.get_stats(&key).await? {
            return Ok(entry);
        }
        let loader = self.tracking(&key, loader);
        self.shared.db.fetch_stats(key, loader).await
    }
}

/// SlateDB's foyer cache with S3-FIFO eviction instead of LRU.
///
/// Every point read and scan fetches the filter and index of each SST it
/// touches, so a few dozen entries take nearly every hit. Under LRU a hit
/// moves its entry and so takes its shard's lock exclusively
/// (`foyer-memory` `eviction/lru.rs`, `Op::mutable`); those hot entries
/// serialised concurrent queries, and throughput fell past 8 clients. An
/// S3-FIFO hit only sets a frequency bit under a shared lock
/// (`eviction/s3fifo.rs`, `Op::immutable`) — Yang et al., SOSP 2023, report
/// lower miss ratios than LRU on most traces as well, and its small probation
/// queue keeps one-pass scans from flushing the hot set.
struct S3FifoCache(foyer::Cache<CachedKey, CachedEntry>);

/// Smallest shard of the metadata cache. A foyer shard holds at most its share
/// of the capacity, and S3-FIFO admits through a probation queue a tenth of
/// that: an SST's filter or index larger than either is evicted before it is
/// read again, so every lookup reloads (and decompresses) it. Filters grow with
/// SST size — 9.7 MB on the LongMemEval-s graph — and 2 x cores shards of the
/// 128 MiB cache were 6.4 MiB each: a one-hop read took 63 ms against 0.55 ms
/// with 32 MiB shards, and 8 clients 70 against 3,485 q/s. S3-FIFO hits take
/// the shard lock shared, so fewer shards do not bring back the LRU contention.
const META_CACHE_MIN_SHARD_BYTES: u64 = 32 * 1024 * 1024;
/// Data blocks are a few KiB: the block cache keeps a shard per two threads.
const BLOCK_CACHE_MIN_SHARD_BYTES: u64 = 1024 * 1024;

/// Shards for a cache of `capacity`: two per core, but none smaller than
/// `min_shard_bytes`.
fn cache_shards(capacity: u64, min_shard_bytes: u64) -> usize {
    let per_core = std::thread::available_parallelism().map_or(8, |cores| cores.get() * 2);
    let by_size = usize::try_from(capacity / min_shard_bytes.max(1)).unwrap_or(usize::MAX);
    per_core.min(by_size).max(1)
}

impl S3FifoCache {
    fn new(capacity: u64, shards: usize) -> Self {
        Self(
            foyer::CacheBuilder::new(capacity as usize)
                .with_weighter(|_, entry: &CachedEntry| entry.size())
                .with_shards(shards)
                .with_eviction_config(foyer::S3FifoConfig::default())
                .build(),
        )
    }

    fn get(&self, key: &CachedKey) -> Option<CachedEntry> {
        self.0.get(key).map(|entry| entry.value().clone())
    }

    async fn fetch(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        match self
            .0
            .get_or_fetch(&key, move || async move { loader().await })
            .await
        {
            Ok(entry) => Ok(entry.value().clone()),
            // As SlateDB's own foyer cache reports a failed fetch.
            Err(err) => Err(slatedb::Error::unavailable(format!("cache fetch: {err}"))
                .with_source(Box::new(err))),
        }
    }
}

#[async_trait::async_trait]
impl DbCache for S3FifoCache {
    async fn get_block(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        Ok(self.get(key))
    }
    async fn get_index(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        Ok(self.get(key))
    }
    async fn get_filter(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        Ok(self.get(key))
    }
    async fn get_stats(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        Ok(self.get(key))
    }
    async fn insert(&self, key: CachedKey, value: CachedEntry) {
        self.0.insert(key, value);
    }
    async fn remove(&self, key: &CachedKey) {
        self.0.remove(key);
    }
    fn entry_count(&self) -> u64 {
        0
    }
    async fn fetch_block(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        self.fetch(key, loader).await
    }
    async fn fetch_index(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        self.fetch(key, loader).await
    }
    async fn fetch_filter(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        self.fetch(key, loader).await
    }
    async fn fetch_stats(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        self.fetch(key, loader).await
    }
}

fn clamping(loader: CacheLoader) -> CacheLoader {
    Box::new(move || {
        Box::pin(async move { loader().await.map(|entry| entry.clamp_allocated_size()) })
    })
}

#[async_trait::async_trait]
impl DbCache for ClampingDbCache {
    async fn get_block(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        self.0.get_block(key).await
    }
    async fn get_index(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        self.0.get_index(key).await
    }
    async fn get_filter(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        self.0.get_filter(key).await
    }
    async fn get_stats(
        &self,
        key: &CachedKey,
    ) -> std::result::Result<Option<CachedEntry>, slatedb::Error> {
        self.0.get_stats(key).await
    }
    async fn insert(&self, key: CachedKey, value: CachedEntry) {
        self.0.insert(key, value).await
    }
    async fn remove(&self, key: &CachedKey) {
        self.0.remove(key).await
    }
    fn entry_count(&self) -> u64 {
        self.0.entry_count()
    }
    async fn close(&self) -> std::result::Result<(), slatedb::Error> {
        self.0.close().await
    }
    async fn fetch_block(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        self.0.fetch_block(key, clamping(loader)).await
    }
    async fn fetch_index(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        self.0.fetch_index(key, clamping(loader)).await
    }
    async fn fetch_filter(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        self.0.fetch_filter(key, clamping(loader)).await
    }
    async fn fetch_stats(
        &self,
        key: CachedKey,
        loader: CacheLoader,
    ) -> std::result::Result<CachedEntry, slatedb::Error> {
        self.0.fetch_stats(key, clamping(loader)).await
    }
}

/// One vertex's slice of a family read per vertex — an in-list, a source's
/// out-list, records or edge metadata: `cell/{c}/{family}/{type}/{id:020}/`
/// for `e/out`, `e/in`, `rel` and `emeta`. Without an extractor such a scan
/// opened every SST of its range (ERB: 0 of 11.8M prefix checks rejected).
/// Every other key, and any scan prefix shorter than a whole slice, has none:
/// its filter is skipped, which is the trait's no-false-negative rule.
struct VertexSlicePrefix;

impl slatedb::PrefixExtractor for VertexSlicePrefix {
    fn name(&self) -> &str {
        "hydra-vertex-slice-v1"
    }

    fn prefix_len(&self, target: &slatedb::PrefixTarget) -> Option<usize> {
        // The slice ends at the first `/` after a 20-digit id, so the first
        // `n` bytes decide it: the same answer for a key and for a scan.
        let (slatedb::PrefixTarget::Point(bytes) | slatedb::PrefixTarget::Prefix(bytes)) = target;
        vertex_slice_prefix_len(bytes)
    }
}

fn vertex_slice_prefix_len(key: &[u8]) -> Option<usize> {
    let rest = key.strip_prefix(b"cell/")?;
    let mut at = b"cell/".len() + rest.iter().position(|&b| b == b'/')? + 1;
    let family = [&b"e/out/"[..], b"e/in/", b"rel/", b"emeta/"]
        .into_iter()
        .find(|family| key[at..].starts_with(family))?;
    at += family.len();
    let type_len = key[at..].iter().position(|&b| b == b'/')?;
    if type_len == 0 {
        return None;
    }
    at += type_len + 1;
    let id = key.get(at..at + 20)?;
    (id.iter().all(u8::is_ascii_digit) && key.get(at + 20) == Some(&b'/')).then_some(at + 21)
}

/// The writer's, compactor's and readers' filters. The whole-key filter is
/// SlateDB's default under its default name (`_bf`), so existing SSTs keep
/// theirs; the prefix filter adds one hash per vertex slice per SST, and an
/// SST is skipped when any filter rules it out (`sst_iter` evaluates `all`).
fn graph_filter_policies() -> Vec<Arc<dyn slatedb::filter_policy::FilterPolicy>> {
    graph_filter_policies_at(crate::core::feature_level::MAX_FEATURE_LEVEL)
}

/// The filters a writer at `feature_level` writes: below level 2 only the
/// whole-key filter, as one filter block upstream reads (a composite block
/// with the prefix filter is unreadable to it: "invalid composite filter
/// block"). Readers register both, so they read SSTs of either level.
fn graph_filter_policies_at(
    feature_level: u32,
) -> Vec<Arc<dyn slatedb::filter_policy::FilterPolicy>> {
    use slatedb::filter_policy::BloomFilterPolicy;
    let mut policies: Vec<Arc<dyn slatedb::filter_policy::FilterPolicy>> =
        vec![Arc::new(BloomFilterPolicy::new(10))];
    if feature_level >= crate::core::feature_level::FEATURE_LEVEL_ZSTD {
        policies.push(Arc::new(NonEmptyFilterPolicy(
            BloomFilterPolicy::new(10)
                .with_whole_key_filtering(false)
                .with_prefix_extractor(Arc::new(VertexSlicePrefix)),
        )));
    }
    policies
}

/// SlateDB's bloom filter takes its probes modulo its bit count, so an empty
/// one panics on the first probe (a remainder by zero): a prefix filter over
/// an SST with no key in the extractor's domain, such as one holding only
/// vertex records, is empty. Empty means nothing was hashed, so it rules
/// nothing out. Same name and encoding as the policy it wraps.
struct NonEmptyFilterPolicy(slatedb::filter_policy::BloomFilterPolicy);

struct NonEmptyFilterBuilder(Box<dyn slatedb::FilterBuilder>);

struct NonEmptyFilter(Arc<dyn slatedb::Filter>);

fn non_empty(filter: Arc<dyn slatedb::Filter>) -> Arc<dyn slatedb::Filter> {
    Arc::new(NonEmptyFilter(filter))
}

impl slatedb::filter_policy::FilterPolicy for NonEmptyFilterPolicy {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn builder(&self) -> Box<dyn slatedb::FilterBuilder> {
        Box::new(NonEmptyFilterBuilder(self.0.builder()))
    }

    fn decode(&self, data: &[u8]) -> Arc<dyn slatedb::Filter> {
        non_empty(self.0.decode(data))
    }

    fn estimate_size(&self, num_keys: usize) -> usize {
        self.0.estimate_size(num_keys)
    }
}

impl slatedb::FilterBuilder for NonEmptyFilterBuilder {
    fn add_entry(&mut self, entry: &slatedb::RowEntry) {
        self.0.add_entry(entry);
    }

    fn build(&mut self) -> Arc<dyn slatedb::Filter> {
        non_empty(self.0.build())
    }
}

impl slatedb::Filter for NonEmptyFilter {
    fn might_match(&self, query: &slatedb::FilterQuery) -> bool {
        self.0.size() == 0 || self.0.might_match(query)
    }

    fn encode(&self, writer: &mut dyn bytes::BufMut) {
        self.0.encode(writer);
    }

    fn size(&self) -> usize {
        self.0.size()
    }

    fn clamp_allocated_size(&self) -> Arc<dyn slatedb::Filter> {
        non_empty(self.0.clamp_allocated_size())
    }
}

/// Reads counters that upstream HydraDB (v0.6.0 on) stores as SlateDB merge
/// operands (`crates/graph-slate/src/counter.rs`): out- and in-degrees and
/// relationship counts are sums of signed 8-byte big-endian deltas; a cell's
/// `last_relationship_id`, `vertex_label_version`, `matrix_dirty/*` and
/// `adjacency_generation/*` keep their maximum. This engine writes counters by
/// put and never merges; without it, a store such a binary wrote fails every
/// read of a merged counter ("merge operator missing"). Handles open with it
/// only where `feature_level::holds_upstream_counters` (it costs point reads
/// ~2% even with no operand to fold). Kept identical to upstream's fold, so
/// either binary reads the other's counters as the other wrote them.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct UpstreamCounterMerge;

impl UpstreamCounterMerge {
    fn keeps_maximum(key: &[u8]) -> bool {
        let Some(rest) = key.strip_prefix(b"cell/") else {
            return false;
        };
        let Some(cell_end) = rest.iter().position(|byte| *byte == b'/') else {
            return false;
        };
        let meta = &rest[cell_end..];
        meta == b"/meta/last_relationship_id"
            || meta == b"/meta/vertex_label_version"
            || meta.starts_with(b"/meta/matrix_dirty/")
            || meta.starts_with(b"/meta/adjacency_generation/")
    }
}

impl slatedb::MergeOperator for UpstreamCounterMerge {
    fn merge(
        &self,
        key: &slatedb::bytes::Bytes,
        existing_value: Option<slatedb::bytes::Bytes>,
        value: slatedb::bytes::Bytes,
    ) -> std::result::Result<slatedb::bytes::Bytes, slatedb::MergeOperatorError> {
        self.merge_batch(key, existing_value, std::slice::from_ref(&value))
    }

    fn merge_batch(
        &self,
        key: &slatedb::bytes::Bytes,
        existing_value: Option<slatedb::bytes::Bytes>,
        operands: &[slatedb::bytes::Bytes],
    ) -> std::result::Result<slatedb::bytes::Bytes, slatedb::MergeOperatorError> {
        let maximum = Self::keeps_maximum(key);
        let folded = existing_value
            .iter()
            .chain(operands)
            .try_fold(0_u64, |folded, word| {
                let word = <[u8; 8]>::try_from(word.as_ref())
                    .map(u64::from_be_bytes)
                    .map_err(|_| slatedb::MergeOperatorError::Callback {
                        message: format!(
                            "counter {} has a {}-byte operand, expected 8",
                            String::from_utf8_lossy(key),
                            word.len()
                        ),
                    })?;
                Ok(if maximum {
                    folded.max(word)
                } else {
                    folded.wrapping_add(word)
                })
            })?;
        Ok(slatedb::bytes::Bytes::copy_from_slice(
            &folded.to_be_bytes(),
        ))
    }
}

fn upstream_counter_merge() -> Arc<dyn slatedb::MergeOperator + Send + Sync> {
    Arc::new(UpstreamCounterMerge)
}

pub(crate) async fn open_graph_db(
    path: impl Into<Path>,
    object_store: Arc<dyn ObjectStore>,
    cache: &GraphCacheConfig,
    storage_memory: &GraphStorageMemoryConfig,
    durability: &GraphDurabilityConfig,
    feature_level: u32,
) -> Result<Db> {
    let mut settings = Settings::default();
    cache.apply_to_settings(&mut settings);
    storage_memory.apply_to_settings(&mut settings)?;
    durability.apply_to_settings(&mut settings);
    // Below level 2 the store stays readable by binaries without zstd.
    if feature_level < crate::core::feature_level::FEATURE_LEVEL_ZSTD {
        settings.compression_codec = None;
    }
    let path = path.into();
    // The writer recorded its level before opening (`resolve_writer_level`).
    let upstream_counters = crate::core::feature_level::holds_upstream_counters(
        &object_store,
        &path,
        Some(feature_level),
    )
    .await?;
    let mut builder = Db::builder(path, object_store)
        .with_settings(settings)
        .with_db_cache(Arc::new(OpenerCache::new(shared_db_cache(cache))))
        .with_filter_policies(graph_filter_policies_at(feature_level))
        .with_metrics_recorder(crate::core::storage_metrics::recorder());
    if upstream_counters {
        builder = builder.with_merge_operator(upstream_counter_merge());
    }
    Ok(builder.build().await?)
}

pub(crate) async fn open_graph_reader(
    path: impl Into<Path>,
    object_store: Arc<dyn ObjectStore>,
    cache: &GraphCacheConfig,
) -> Result<DbReader> {
    let path = path.into();
    let level = crate::core::feature_level::read_feature_level(&object_store, &path).await?;
    if let Some(level) = level {
        crate::core::feature_level::ensure_known_level(&path, level)?;
    }
    let mut options = DbReaderOptions {
        manifest_poll_interval: GRAPH_READER_MANIFEST_POLL_INTERVAL,
        ..DbReaderOptions::default()
    };
    cache.apply_to_reader_options(&mut options);
    let upstream_counters =
        crate::core::feature_level::holds_upstream_counters(&object_store, &path, level).await?;
    let mut builder = DbReader::builder(path, object_store)
        .with_options(options)
        .with_wal_replay_concurrency(cache.reader_wal_replay_concurrency)
        .with_reader_mode(DbReaderMode::ManagedCheckpoint)
        .with_db_cache(Arc::new(OpenerCache::new(shared_db_cache(cache))))
        .with_filter_policies(graph_filter_policies())
        // Readers report storage metrics too: a node that only read (every
        // node after a restart, every replica) exported none.
        .with_metrics_recorder(crate::core::storage_metrics::recorder());
    if upstream_counters {
        builder = builder.with_merge_operator(upstream_counter_merge());
    }
    Ok(builder.build().await?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every per-vertex slice the engine scans gets its prefix; nothing else
    /// does, so no other key's reads change.
    #[cfg(feature = "opencypher")]
    #[test]
    fn vertex_slice_prefixes_cover_the_per_vertex_families_only() {
        use crate::keys;
        let slice =
            |key: &str| vertex_slice_prefix_len(key.as_bytes()).map(|n| key[..n].to_string());
        let (c, t) = ("reddit-home", "MENTIONS");
        for (key, prefix) in [
            (keys::out_edge(c, t, 7, 9), keys::out_prefix(c, t, 7)),
            (
                keys::in_prefix(c, t, 9) + "00000000000000000007",
                keys::in_prefix(c, t, 9),
            ),
            (
                keys::relationship(c, t, 7, 9, 3),
                keys::relationship_source_prefix(c, t, 7),
            ),
            (
                keys::relationship_edge_prefix(c, t, 7, 9),
                keys::relationship_source_prefix(c, t, 7),
            ),
            (
                keys::edge_metadata(c, t, 7, 9),
                keys::edge_metadata_source_prefix(c, t, 7),
            ),
        ] {
            assert_eq!(slice(&key), Some(prefix.clone()), "{key}");
            assert_eq!(slice(&prefix), Some(prefix.clone()), "{prefix}");
        }
        for key in [
            keys::vertex(c, 7),
            keys::relationship_count(c, t, 7, 9),
            keys::relationship_id(c, 3),
            keys::in_type_prefix(c, t),
            keys::edge_metadata_type_prefix(c, t),
            format!("cell/{c}/rel/{t}/0000000000000000000x/"),
            format!("cell/{c}/rel//00000000000000000007/"),
            format!("cell/{c}/rel/{t}/0000000000000000007"),
            format!("cell/{c}/rel/{t}/00000000000000000007"),
            format!("cell/{c}/rel_count/{t}/00000000000000000007/"),
            "graph/drop/cell/reddit-home".to_string(),
        ] {
            assert_eq!(slice(&key), None, "{key}");
        }
    }

    /// Stores written before the prefix filter (SlateDB's default policy) read
    /// back the same through the new policies, and a store written with them
    /// answers present and absent vertex slices alike.
    #[tokio::test]
    async fn stores_read_the_same_with_and_without_vertex_slice_filters() {
        use slatedb::object_store::memory::InMemory;
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let key = |dst: u64, src: u64| format!("cell/c/e/in/T/{dst:020}/{src:020}");
        let slice = |dst: u64| format!("cell/c/e/in/T/{dst:020}/");
        // Even destinations in an SST written the old way; odd ones the new.
        // 3,000 keys each: SlateDB builds filters from 1,000 (`min_filter_keys`),
        // flushed to L0 SSTs (a plain flush only writes the WAL).
        let memtable = slatedb::config::FlushOptions {
            flush_type: slatedb::config::FlushType::MemTable,
        };
        let old = Db::builder("graph/filters", Arc::clone(&object_store))
            .build()
            .await
            .unwrap();
        let batch = |dsts: std::iter::StepBy<std::ops::Range<u64>>| {
            let mut batch = slatedb::WriteBatch::new();
            for dst in dsts {
                for src in 0..3 {
                    batch.put(key(dst, src).as_bytes(), b"v");
                }
            }
            batch
        };
        old.write(batch((0..2000).step_by(2))).await.unwrap();
        old.flush_with_options(memtable.clone()).await.unwrap();
        old.close().await.unwrap();
        let db = open_graph_db(
            "graph/filters",
            Arc::clone(&object_store),
            &GraphCacheConfig::default(),
            &GraphStorageMemoryConfig::default(),
            &GraphDurabilityConfig::default(),
            crate::core::feature_level::MAX_FEATURE_LEVEL,
        )
        .await
        .unwrap();
        db.write(batch((1..2000).step_by(2))).await.unwrap();
        db.flush_with_options(memtable).await.unwrap();
        for dst in 0..2010u64 {
            let mut iter = db.scan_prefix(slice(dst).as_bytes(), ..).await.unwrap();
            let mut found = Vec::new();
            while let Some(kv) = iter.next().await.unwrap() {
                found.push(String::from_utf8(kv.key.to_vec()).unwrap());
            }
            let expected: Vec<String> = if dst < 2000 {
                (0..3).map(|src| key(dst, src)).collect()
            } else {
                Vec::new()
            };
            assert_eq!(found, expected, "dst {dst}");
            assert!(db.get(key(dst, 1).as_bytes()).await.unwrap().is_some() == (dst < 2000));
        }
        db.close().await.unwrap();
    }

    /// A store an upstream (v0.6.0+) binary wrote holds counters as merge
    /// operands: deltas that sum, and high-water marks that keep the largest.
    /// The writer and the reader both fold them as upstream does, before and
    /// after a flush, and a later put (how this engine writes a counter) wins.
    #[tokio::test]
    async fn counters_merged_by_upstream_binaries_read_as_upstream_folds_them() {
        use slatedb::object_store::memory::InMemory;
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let degree = "cell/c/cnt/out/T/00000000000000000007";
        let mark = "cell/c/meta/last_relationship_id";
        let generation = "cell/c/meta/adjacency_generation/T";
        let upstream = Db::builder("graph/merged", Arc::clone(&object_store))
            .with_merge_operator(upstream_counter_merge())
            .build()
            .await
            .unwrap();
        upstream
            .put(degree.as_bytes(), 5_u64.to_be_bytes())
            .await
            .unwrap();
        for delta in [3_i64, -2, 4] {
            upstream
                .merge(degree.as_bytes(), delta.to_be_bytes())
                .await
                .unwrap();
        }
        for value in [9_u64, 4, 12, 7] {
            upstream
                .merge(mark.as_bytes(), value.to_be_bytes())
                .await
                .unwrap();
            upstream
                .merge(generation.as_bytes(), value.to_be_bytes())
                .await
                .unwrap();
        }
        upstream
            .flush_with_options(slatedb::config::FlushOptions {
                flush_type: slatedb::config::FlushType::MemTable,
            })
            .await
            .unwrap();
        upstream
            .merge(degree.as_bytes(), 1_i64.to_be_bytes())
            .await
            .unwrap();
        upstream.close().await.unwrap();

        let word = |value: Option<slatedb::bytes::Bytes>| {
            u64::from_be_bytes(value.unwrap().as_ref().try_into().unwrap())
        };
        // A reader opened before any writer of this engine (graph-node serves
        // reads first) folds them too: the store has no level yet.
        let reader = open_graph_reader(
            "graph/merged",
            Arc::clone(&object_store),
            &GraphCacheConfig::default(),
        )
        .await
        .unwrap();
        assert_eq!(word(reader.get(degree.as_bytes()).await.unwrap()), 11);
        reader.close().await.unwrap();
        // The first writer of this engine finds data without a level and
        // records that it may hold merged counters (as `install_writer` does).
        let root = Path::from("graph/merged");
        let level = crate::core::feature_level::resolve_writer_level(
            &object_store,
            &root,
            None,
            crate::core::feature_level::manifest_has_zstd(&object_store, &root),
        )
        .await
        .unwrap();
        assert!(crate::core::feature_level::holds_upstream_counters(
            &object_store,
            &root,
            Some(level)
        )
        .await
        .unwrap());
        let db = open_graph_db(
            "graph/merged",
            Arc::clone(&object_store),
            &GraphCacheConfig::default(),
            &GraphStorageMemoryConfig::default(),
            &GraphDurabilityConfig::default(),
            level,
        )
        .await
        .unwrap();
        assert_eq!(word(db.get(degree.as_bytes()).await.unwrap()), 11);
        assert_eq!(word(db.get(mark.as_bytes()).await.unwrap()), 12);
        assert_eq!(word(db.get(generation.as_bytes()).await.unwrap()), 12);
        db.put(degree.as_bytes(), 2_u64.to_be_bytes())
            .await
            .unwrap();
        assert_eq!(word(db.get(degree.as_bytes()).await.unwrap()), 2);
        db.close().await.unwrap();

        let reader = open_graph_reader("graph/merged", object_store, &GraphCacheConfig::default())
            .await
            .unwrap();
        assert_eq!(word(reader.get(degree.as_bytes()).await.unwrap()), 2);
        assert_eq!(word(reader.get(mark.as_bytes()).await.unwrap()), 12);
        reader.close().await.unwrap();

        // A graph this engine creates holds no merge operand and opens
        // without the operator.
        let fresh = Path::from("graph/fresh");
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let level = crate::core::feature_level::resolve_writer_level(
            &store,
            &fresh,
            None,
            crate::core::feature_level::manifest_has_zstd(&store, &fresh),
        )
        .await
        .unwrap();
        assert!(
            !crate::core::feature_level::holds_upstream_counters(&store, &fresh, Some(level))
                .await
                .unwrap()
        );
    }

    /// An SST with no vertex slice at all (only counters and vertex records) has an
    /// empty prefix filter; a slice scan over it must read past it, not panic
    /// (final17's first relationship batch after a vertex-only flush did).
    #[tokio::test]
    async fn ssts_without_vertex_slices_are_scanned_past() {
        use slatedb::object_store::memory::InMemory;
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let db = open_graph_db(
            "graph/no-slices",
            Arc::clone(&object_store),
            &GraphCacheConfig::default(),
            &GraphStorageMemoryConfig::default(),
            &GraphDurabilityConfig::default(),
            crate::core::feature_level::MAX_FEATURE_LEVEL,
        )
        .await
        .unwrap();
        let mut batch = slatedb::WriteBatch::new();
        // Keys on both sides of the scanned slice, none inside the extractor's
        // domain: the SST's range covers the slice, so its filter is asked.
        for id in 0..2000u64 {
            batch.put(format!("cell/c/cnt/out/T/{id:020}").as_bytes(), b"v");
            batch.put(format!("cell/c/vertex/{id:020}").as_bytes(), b"v");
        }
        db.write(batch).await.unwrap();
        db.flush_with_options(slatedb::config::FlushOptions {
            flush_type: slatedb::config::FlushType::MemTable,
        })
        .await
        .unwrap();
        let mut iter = db
            .scan_prefix(b"cell/c/e/in/T/00000000000000000007/", ..)
            .await
            .unwrap();
        assert!(iter.next().await.unwrap().is_none());
        assert!(db
            .get(b"cell/c/vertex/00000000000000000007")
            .await
            .unwrap()
            .is_some());
        db.close().await.unwrap();
    }

    /// `PrefixExtractor`'s contract, which keeps filters free of false
    /// negatives: a key's prefix depends only on its first `n` bytes, and a
    /// scan prefix that has one shares it with every key it can match.
    #[test]
    fn vertex_slice_prefixes_keep_the_extractor_contract() {
        let parts = [
            "cell/",
            "c",
            "/",
            "e/in/",
            "rel/",
            "emeta/",
            "e/out/",
            "T",
            "/",
            "00000000000000000042",
            "7",
            "x",
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..20_000 {
            let key: String = (0..(next() % 12) as usize)
                .map(|_| parts[(next() % parts.len() as u64) as usize])
                .collect();
            let key = key.as_bytes();
            if let Some(n) = vertex_slice_prefix_len(key) {
                assert!(n <= key.len());
                // Any key sharing the first n bytes, whatever follows.
                for tail in [&b""[..], b"/", b"zz/00000000000000000001/", b"\xff"] {
                    let mut sibling = key[..n].to_vec();
                    sibling.extend_from_slice(tail);
                    assert_eq!(vertex_slice_prefix_len(&sibling), Some(n), "{:?}", key);
                }
            }
        }
    }

    #[test]
    fn storage_memory_profiles_are_valid_and_bounded() {
        assert_eq!(
            GraphCacheConfig::default().reader_wal_replay_concurrency,
            16
        );
        let balanced = GraphStorageMemoryConfig::default();
        balanced.validate().unwrap();
        assert_eq!(balanced.l0_sst_size_bytes, 16 * 1024 * 1024);
        assert_eq!(balanced.max_unflushed_bytes, 64 * 1024 * 1024);
        assert_eq!(balanced.max_wal_flushes_before_l0_flush, 1_024);

        let low_memory = GraphStorageMemoryConfig::low_memory();
        low_memory.validate().unwrap();
        assert_eq!(low_memory.l0_sst_size_bytes, 4 * 1024 * 1024);
        assert_eq!(low_memory.max_unflushed_bytes, 16 * 1024 * 1024);

        let memory = GraphMemoryConfig::low_memory();
        assert_eq!(memory.max_matrix_adjacency_bytes, 0);
        assert_eq!(memory.max_graphblas_bytes, 32 * 1024 * 1024);
        #[cfg(feature = "opencypher")]
        {
            assert_eq!(memory.max_relationship_rows_bytes, 2 * 1024 * 1024);
            assert_eq!(memory.max_source_relationship_rows_bytes, 2 * 1024 * 1024);
            assert_eq!(memory.max_relationship_property_rows_bytes, 4 * 1024 * 1024);
        }
    }

    #[test]
    fn storage_memory_rejects_invalid_limits() {
        let mut config = GraphStorageMemoryConfig::default();
        config.max_unflushed_bytes = config.l0_sst_size_bytes - 1;
        assert!(config.validate().is_err());

        let config = GraphStorageMemoryConfig {
            max_wal_flushes_before_l0_flush: 0,
            ..GraphStorageMemoryConfig::default()
        };
        assert!(config.validate().is_err());

        let config = GraphStorageMemoryConfig {
            max_wal_flushes_before_l0_flush: 4_097,
            ..GraphStorageMemoryConfig::default()
        };
        assert!(config.validate().is_err());

        let config = GraphStorageMemoryConfig {
            l0_flush_parallelism: 0,
            ..GraphStorageMemoryConfig::default()
        };
        assert!(config.validate().is_err());
    }

    /// The metadata cache must keep an SST's filter once it is re-used, even a
    /// multi-MB one: shards of 2 x cores (6.4 MiB at 10 cores) evicted the
    /// LongMemEval graph's 9.7 MB filters on the next insert into the shard,
    /// so every lookup reloaded them (63 ms one-hop reads against 0.55 ms).
    #[test]
    fn every_store_shares_one_cache() {
        let config = GraphCacheConfig::default();
        assert!(std::ptr::eq(
            shared_db_cache(&config),
            shared_db_cache(&config)
        ));
        // The default metadata cache keeps the 32 MiB shards that large
        // filters need.
        let shards = cache_shards(DEFAULT_META_CACHE_BYTES, META_CACHE_MIN_SHARD_BYTES);
        assert!(DEFAULT_META_CACHE_BYTES / shards as u64 >= META_CACHE_MIN_SHARD_BYTES);
    }

    /// An opener's tracked keys stay bounded by what the cache holds, and a
    /// key added since the last sweep is never dropped by the next one.
    #[test]
    fn key_tracker_is_bounded_and_keeps_fresh_keys() {
        let cached = std::cell::RefCell::new(std::collections::HashSet::new());
        let mut tracker = KeyTracker::<u64>::default();
        for key in 0..100_000_u64 {
            // The cache holds only the last 1,000 keys inserted.
            cached.borrow_mut().insert(key);
            if key >= 1_000 {
                cached.borrow_mut().remove(&(key - 1_000));
            }
            tracker.add(key, |key| cached.borrow().contains(key));
            assert!(
                tracker.len() <= 2 * KEY_TRACKER_MIN_SWEEP.max(2_000) + 1,
                "{key}"
            );
        }
        // Every key the cache still holds is tracked.
        let tracked: std::collections::HashSet<u64> = tracker.into_keys().collect();
        assert!(cached.borrow().iter().all(|key| tracked.contains(key)));
        // A key added just before a sweep survives it though not yet cached
        // (its insert follows the loader).
        let mut tracker = KeyTracker::<u64>::default();
        for key in 0..(KEY_TRACKER_MIN_SWEEP as u64 - 1) {
            tracker.add(key, |_| true);
        }
        tracker.add(u64::MAX, |_| false);
        assert!(tracker.into_keys().any(|key| key == u64::MAX));
    }

    #[test]
    fn metadata_cache_keeps_filters_larger_than_a_core_sized_shard() {
        let shards = cache_shards(DEFAULT_META_CACHE_CAPACITY, META_CACHE_MIN_SHARD_BYTES);
        assert!(DEFAULT_META_CACHE_CAPACITY / shards as u64 >= META_CACHE_MIN_SHARD_BYTES);
        // Shaped like `S3FifoCache` (same capacity, shards and eviction), holding
        // plain buffers: SlateDB's `CachedEntry` is not constructible here.
        let cache: foyer::Cache<u64, Vec<u8>> =
            foyer::CacheBuilder::new(DEFAULT_META_CACHE_CAPACITY as usize)
                .with_weighter(|_, value: &Vec<u8>| value.len())
                .with_shards(shards)
                .with_eviction_config(foyer::S3FifoConfig::default())
                .build();
        let filter = 0u64;
        cache.insert(filter, vec![0; 9_700_000]);
        assert!(
            cache.get(&filter).is_some(),
            "a looked-up filter is re-used"
        );
        // Other SSTs' filters and indexes arrive: 100 MiB in all, under capacity.
        for key in 1..=100u64 {
            cache.insert(key, vec![0; 1024 * 1024]);
        }
        assert!(
            cache.get(&filter).is_some(),
            "the re-used filter stayed cached"
        );
        // The data-block cache keeps a shard per two threads.
        assert_eq!(
            cache_shards(DEFAULT_BLOCK_CACHE_CAPACITY, BLOCK_CACHE_MIN_SHARD_BYTES),
            std::thread::available_parallelism().map_or(8, |cores| cores.get() * 2)
        );
    }

    /// `GraphOpenOptions` and `GraphCachePolicy` are `#[non_exhaustive]`, so
    /// embedders construct them from `default()` and assign what they need.
    /// That is deliberate: it is what lets this crate add an option without
    /// breaking every downstream struct literal.
    ///
    /// This test pins the supported shape. It does **not** need editing when a
    /// field is added — if it ever does, the field was added in a way that
    /// breaks embedders, and that is the thing to reconsider.
    // `#[non_exhaustive]` is inert inside the defining crate, so clippy still
    // suggests the struct literal here. Embedders cannot use one, which is the
    // whole point of the test.
    #[allow(clippy::field_reassign_with_default)]
    #[test]
    fn public_options_stay_constructible_without_exhaustive_literals() {
        let mut cache_policy = GraphCachePolicy::default();
        cache_policy.max_matrix_artifacts = 1;
        cache_policy.max_graphblas_matrices = 1;
        cache_policy.sparse_kernel = crate::SparseKernelBackend::Adjacency;

        let mut options = GraphOpenOptions::default();
        options.limits = GraphLimits::default();
        options.cache_policy = cache_policy.clone();
        options.index_policy = GraphIndexPolicy::default();

        // Every field stays `pub`: nothing is hidden, only the literal is.
        assert_eq!(options.cache_policy, cache_policy);
        assert_eq!(
            options.cache_policy.sparse_kernel,
            crate::SparseKernelBackend::Adjacency
        );
    }
}
