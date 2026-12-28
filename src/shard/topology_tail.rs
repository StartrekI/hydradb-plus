use super::*;
use futures::StreamExt as _;
use slatedb::ValueDeletable;

/// Edge-existence changes since an index generation, keyed by `(src, dst)`.
///
/// Two levels, like an LSM tree: `states` over an optional shared, immutable
/// `base`. A cached overlay is extended per query with only the edges WAL
/// entries touched since it was built, so the large part is shared by `Arc`
/// rather than cloned (see `WalTailOverlayCache`).
#[derive(Clone, Debug, Default)]
pub(crate) struct GraphTopologyOverlay {
    states: BTreeMap<VertexId, BTreeMap<VertexId, bool>>,
    base: Option<Arc<GraphTopologyOverlay>>,
}

pub(crate) enum GraphTopologyTail {
    Complete(GraphTopologyOverlay),
    Unavailable,
}

impl GraphTopologyOverlay {
    pub(crate) fn set(&mut self, src: VertexId, dst: VertexId, exists: bool) {
        self.states.entry(src).or_default().insert(dst, exists);
    }

    fn state(&self, src: VertexId, dst: VertexId) -> Option<bool> {
        self.states
            .get(&src)
            .and_then(|destinations| destinations.get(&dst))
            .copied()
            .or_else(|| self.base.as_ref().and_then(|base| base.state(src, dst)))
    }

    /// Changes in this level, without the base.
    fn own_len(&self) -> usize {
        self.states.values().map(BTreeMap::len).sum()
    }

    /// Changes in both levels (an edge changed in both counts twice: this is
    /// for cost decisions, not results).
    pub(crate) fn approx_len(&self) -> usize {
        self.own_len() + self.base.as_ref().map_or(0, |base| base.own_len())
    }

    /// `src`'s changes, the delta over the base.
    fn out_changes(&self, src: VertexId) -> Option<std::borrow::Cow<'_, BTreeMap<VertexId, bool>>> {
        use std::borrow::Cow;
        let base = self.base.as_ref().and_then(|base| base.states.get(&src));
        match (base, self.states.get(&src)) {
            (None, None) => None,
            (Some(base), None) => Some(Cow::Borrowed(base)),
            (None, Some(delta)) => Some(Cow::Borrowed(delta)),
            (Some(base), Some(delta)) => {
                let mut merged = base.clone();
                merged.extend(delta.iter().map(|(dst, exists)| (*dst, *exists)));
                Some(Cow::Owned(merged))
            }
        }
    }

    /// This overlay over a shared `base`, or merged into one flat level once
    /// the delta is a quarter of the base (amortized, like a compaction).
    fn layered(self, base: Option<Arc<GraphTopologyOverlay>>) -> Self {
        let Some(base) = base else {
            return self;
        };
        if self.own_len() * 4 < base.own_len() {
            return Self {
                states: self.states,
                base: Some(base),
            };
        }
        let mut flat = (*base).clone();
        flat.base = None;
        for (src, destinations) in self.states {
            flat.states.entry(src).or_default().extend(destinations);
        }
        flat
    }

    /// Flat iteration over every `(src, dst, exists)` delta in the overlay.
    ///
    /// The read path consumes the overlay through point lookups
    /// (`expand_range_with_overlay` below); the incremental index builder in
    /// `src/engine/index_store.rs` instead needs to walk every delta once to
    /// patch a decoded CSC adjacency, which is what this exposes.
    pub(crate) fn entries(&self) -> impl Iterator<Item = (VertexId, VertexId, bool)> + '_ {
        let base = self.base.iter().flat_map(move |base| {
            base.states.iter().flat_map(move |(src, destinations)| {
                destinations
                    .iter()
                    .filter(move |(dst, _)| {
                        !self
                            .states
                            .get(src)
                            .is_some_and(|delta| delta.contains_key(dst))
                    })
                    .map(move |(dst, exists)| (*src, *dst, *exists))
            })
        });
        base.chain(self.states.iter().flat_map(|(src, destinations)| {
            destinations
                .iter()
                .map(move |(dst, exists)| (*src, *dst, *exists))
        }))
    }

    #[cfg(feature = "opencypher")]
    pub(crate) fn apply_in_neighbors(
        &self,
        dst: VertexId,
        neighbors: &mut BTreeSet<VertexId>,
    ) -> u64 {
        let mut scanned = 0_usize;
        for level in self
            .base
            .iter()
            .map(|base| &base.states)
            .chain([&self.states])
        {
            scanned += level.len();
            for (src, destinations) in level {
                let Some(exists) = destinations.get(&dst) else {
                    continue;
                };
                if *exists {
                    neighbors.insert(*src);
                } else {
                    neighbors.remove(src);
                }
            }
        }
        u64::try_from(scanned).unwrap_or(u64::MAX)
    }

    #[cfg(feature = "opencypher")]
    pub(crate) fn apply_out_neighbors(
        &self,
        src: VertexId,
        neighbors: &mut BTreeSet<VertexId>,
    ) -> u64 {
        let Some(destinations) = self.out_changes(src) else {
            return 0;
        };
        for (dst, exists) in destinations.iter() {
            if *exists {
                neighbors.insert(*dst);
            } else {
                neighbors.remove(dst);
            }
        }
        u64::try_from(destinations.len()).unwrap_or(u64::MAX)
    }

    /// Test-only introspection. The WAL-tail overlay is otherwise only
    /// observable through a compiled GraphBLAS traversal, which needs the
    /// SuiteSparse C kernel; these let a repro assert on the overlay directly.
    #[cfg(test)]
    pub(crate) fn test_state(&self, src: VertexId, dst: VertexId) -> Option<bool> {
        self.state(src, dst)
    }

    #[cfg(test)]
    pub(crate) fn test_len(&self) -> usize {
        self.entries().count()
    }
}

/// One topology-affecting WAL record, parsed once per file.
///
/// Parsed for *every* cell and edge type in the file, not just the caller's:
/// all edge types share one database, so a per-caller parse would re-download
/// and re-parse the same file once per edge type. Callers filter by
/// `cell_id`/`edge_type`/`seq` at use time. Corruption is retained as an entry
/// owned by the record's cell and edge type, then raised only if that owner is
/// requested. A malformed REPLIES record must not break a CHAIN build that
/// happens to share its WAL file.
#[derive(Clone, Debug)]
pub(crate) struct WalTopologyEntry {
    pub(crate) cell_id: String,
    pub(crate) edge_type: String,
    pub(crate) seq: u64,
    decoded: WalTopologyEntryDecoded,
}

#[derive(Clone, Debug)]
enum WalTopologyEntryDecoded {
    Edge { src: VertexId, dst: VertexId },
    Corrupt { key: String, reason: String },
}

impl WalTopologyEntry {
    fn affected_edge_for(
        &self,
        generation: &crate::GraphIndexGeneration,
        read_sequence: StorageSequence,
    ) -> Result<Option<(VertexId, VertexId)>> {
        if self.seq <= generation.base_sequence
            || self.seq > read_sequence
            || self.cell_id != generation.cell_id
            || self.edge_type != generation.edge_type
        {
            return Ok(None);
        }
        match &self.decoded {
            WalTopologyEntryDecoded::Edge { src, dst } => Ok(Some((*src, *dst))),
            WalTopologyEntryDecoded::Corrupt { key, reason } => Err(GraphError::CorruptValue {
                key: key.clone(),
                reason: reason.clone(),
            }),
        }
    }
}

impl WalTopologyEntry {
    fn belongs_to(&self, generation: &crate::GraphIndexGeneration) -> bool {
        self.seq > generation.base_sequence
            && self.cell_id == generation.cell_id
            && self.edge_type == generation.edge_type
    }
}

/// Which generation an overlay extends.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct WalTailOverlayKey {
    cell_id: String,
    edge_type: String,
    base_sequence: u64,
    base_wal_id: u64,
}

/// An overlay as of `read_sequence`, from the WAL files through
/// `through_wal_id`; a later query re-reads files from `rescan_from_wal_id`.
pub(crate) struct CachedWalTailOverlay {
    through_wal_id: u64,
    read_sequence: u64,
    rescan_from_wal_id: u64,
    overlay: Arc<GraphTopologyOverlay>,
}

impl CachedWalTailOverlay {
    /// The overlay for a caller: its small delta copied, its base shared.
    fn shared(&self) -> GraphTopologyOverlay {
        match &self.overlay.base {
            Some(_) => (*self.overlay).clone(),
            None => GraphTopologyOverlay {
                states: BTreeMap::new(),
                base: Some(Arc::clone(&self.overlay)),
            },
        }
    }
}

/// Per-shard cache of WAL-tail overlays, one per generation in use: the
/// incremental view of "what changed since the index" that each query
/// extends by only the WAL entries since the last one, instead of every
/// entry since the generation. Small LRU: generations in use are few.
#[derive(Default)]
pub(crate) struct WalTailOverlayCache {
    entries: std::collections::VecDeque<(WalTailOverlayKey, Arc<CachedWalTailOverlay>)>,
}

const WAL_TAIL_OVERLAY_CACHE_SLOTS: usize = 16;

impl WalTailOverlayCache {
    fn get(&self, key: &WalTailOverlayKey) -> Option<Arc<CachedWalTailOverlay>> {
        self.entries
            .iter()
            .find(|(candidate, _)| candidate == key)
            .map(|(_, overlay)| Arc::clone(overlay))
    }

    fn insert(&mut self, key: WalTailOverlayKey, overlay: Arc<CachedWalTailOverlay>) {
        self.entries.retain(|(candidate, _)| candidate != &key);
        self.entries.push_front((key, overlay));
        self.entries.truncate(WAL_TAIL_OVERLAY_CACHE_SLOTS);
    }
}

/// The most WAL entries one query reads to extend a tail overlay before it
/// declines to snapshot adjacency: the parsed-file cache's own capacity, past
/// which every query would re-download what it read.
const WAL_TAIL_MAX_NEW_ENTRIES: u64 = WAL_TAIL_CACHE_MAX_ENTRIES as u64;

static WAL_FILES_PARSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WAL_ENTRIES_PARSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Topology entries per parsed WAL file so far in this process (1 before
/// any file is parsed, so the gate then counts files).
fn average_wal_file_entries() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    let files = WAL_FILES_PARSED.load(Relaxed);
    if files == 0 {
        return 1;
    }
    (WAL_ENTRIES_PARSED.load(Relaxed) / files).max(1)
}

fn record_wal_file_entries(entries: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    WAL_FILES_PARSED.fetch_add(1, Relaxed);
    WAL_ENTRIES_PARSED.fetch_add(entries as u64, Relaxed);
}

/// Per-shard cache of parsed WAL files, keyed by WAL id.
///
/// A WAL id names an immutable object, so a cached parse never goes stale —
/// eviction exists only to bound memory. Eviction drops the *smallest* id
/// first: tail walks always move forward, so the oldest file is the least
/// likely to be asked for again.
#[derive(Default)]
pub(crate) struct WalTailFileCache {
    files: BTreeMap<u64, Arc<Vec<WalTopologyEntry>>>,
    total_entries: usize,
}

/// Memory bound for [`WalTailFileCache`], in parsed entries (an entry is two
/// small strings and three integers — the cap is single-digit MiB per shard).
const WAL_TAIL_CACHE_MAX_ENTRIES: usize = 65_536;

/// Concurrent object-store fetches per tail walk. Each WAL file is a tiny
/// object whose cost is dominated by request latency, so the walk is
/// round-trip-bound and parallel fetches divide wall clock almost linearly.
pub(crate) const WAL_TAIL_FETCH_CONCURRENCY: usize = 16;

/// `GRAPH_WAL_TAIL_FETCH_CONCURRENCY` overrides the default, for tuning and
/// for A/B benchmarks (`1` reproduces the serial walk this replaced).
/// Resolved once, on first use, so `std::env::var` stays off the tail path —
/// the same shape as `env_default_kernel` in `sparse_kernel/mod.rs`.
fn wal_tail_fetch_concurrency() -> usize {
    static RESOLVED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *RESOLVED.get_or_init(|| {
        std::env::var("GRAPH_WAL_TAIL_FETCH_CONCURRENCY")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value >= 1)
            .unwrap_or(WAL_TAIL_FETCH_CONCURRENCY)
    })
}

impl WalTailFileCache {
    fn get(&self, wal_id: u64) -> Option<Arc<Vec<WalTopologyEntry>>> {
        self.files.get(&wal_id).cloned()
    }

    fn insert(&mut self, wal_id: u64, entries: Arc<Vec<WalTopologyEntry>>) {
        // A single file larger than the whole budget would evict everything
        // and then exceed the cap anyway; serve it uncached instead.
        if entries.len() > WAL_TAIL_CACHE_MAX_ENTRIES {
            return;
        }
        if let Some(previous) = self.files.insert(wal_id, entries) {
            self.total_entries = self.total_entries.saturating_sub(previous.len());
        }
        self.total_entries = self.total_entries.saturating_add(self.files[&wal_id].len());
        while self.total_entries > WAL_TAIL_CACHE_MAX_ENTRIES {
            let Some((_, evicted)) = self.files.pop_first() else {
                break;
            };
            self.total_entries = self.total_entries.saturating_sub(evicted.len());
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_file_count(&self) -> usize {
        self.files.len()
    }
}

/// A fetched file is either parsed or gone; a hard error is neither and
/// propagates through `Result` instead.
enum WalFileFetch {
    Parsed(Vec<WalTopologyEntry>),
    Unavailable,
}

impl GraphShard {
    pub(crate) async fn topology_tail_since(
        &self,
        generation: &crate::GraphIndexGeneration,
        snapshot: &GraphStorageSnapshot,
        read_sequence: StorageSequence,
        budget: &QueryBudget,
    ) -> Result<GraphTopologyTail> {
        if snapshot.seq() != read_sequence {
            return Ok(GraphTopologyTail::Unavailable);
        }
        if generation.base_sequence >= read_sequence {
            return Ok(GraphTopologyTail::Complete(GraphTopologyOverlay::default()));
        }
        let last_wal_id = self.db.last_durable_wal_id().await?;
        if generation.last_wal_id >= last_wal_id {
            return Ok(GraphTopologyTail::Complete(GraphTopologyOverlay::default()));
        }

        // The cost gate. The span counts object-store round trips, and it
        // scales with write activity since the generation — not with the
        // size of the delta, which may be a handful of edges. Past the cap,
        // declining is cheaper than walking: the index build falls back to
        // a full rebuild and the read path to snapshot adjacency.
        let span = last_wal_id.saturating_sub(generation.last_wal_id);
        if span > self.limits.max_wal_tail_files {
            tracing::debug!(
                span,
                limit = self.limits.max_wal_tail_files,
                base_wal_id = generation.last_wal_id,
                last_wal_id,
                "graph index WAL tail span exceeds the file cap; declining"
            );
            return Ok(GraphTopologyTail::Unavailable);
        }

        // The overlay this generation last had, extended with what changed
        // since: re-reading every file since the generation per query cost
        // ~140 ms at 1.2M changed edges (the file cache holds 65k entries).
        let key = WalTailOverlayKey {
            cell_id: generation.cell_id.clone(),
            edge_type: generation.edge_type.clone(),
            base_sequence: generation.base_sequence,
            base_wal_id: generation.last_wal_id,
        };
        let prior = self
            .wal_tail_overlay_cache
            .lock()
            .await
            .get(&key)
            .filter(|prior| {
                prior.read_sequence <= read_sequence && prior.through_wal_id <= last_wal_id
            });
        if let Some(prior) = &prior {
            if prior.read_sequence == read_sequence && prior.through_wal_id == last_wal_id {
                return Ok(GraphTopologyTail::Complete(prior.shared()));
            }
        }
        let (first_wal_id, after_sequence) = match &prior {
            Some(prior) => (prior.rescan_from_wal_id, prior.read_sequence),
            None => (
                generation.last_wal_id.saturating_add(1),
                generation.base_sequence,
            ),
        };
        // The work gate: the files still to read times the entries a file
        // holds. A file cap alone stopped working when early lock release
        // grouped commits into far fewer, fuller WAL files: 1.2M changed
        // edges fit under 4,096 files, and a 2-hop count from one node walked
        // all of them (~140 ms) where snapshot adjacency answers in ~1.5 ms.
        let files_to_read = last_wal_id.saturating_add(1).saturating_sub(first_wal_id);
        let estimated_entries = files_to_read.saturating_mul(average_wal_file_entries());
        if estimated_entries > WAL_TAIL_MAX_NEW_ENTRIES {
            tracing::debug!(
                files_to_read,
                estimated_entries,
                limit = WAL_TAIL_MAX_NEW_ENTRIES,
                "graph index WAL tail would read too many entries; declining"
            );
            return Ok(GraphTopologyTail::Unavailable);
        }
        let wal_ids = (first_wal_id..=last_wal_id).collect::<Vec<u64>>();
        let mut files = BTreeMap::new();
        let mut missing = Vec::new();
        {
            let cache = self.wal_tail_file_cache.lock().await;
            for wal_id in &wal_ids {
                match cache.get(*wal_id) {
                    Some(parsed) => {
                        files.insert(*wal_id, parsed);
                    }
                    None => missing.push(*wal_id),
                }
            }
        }

        {
            let fetches = futures::stream::iter(missing.iter().copied())
                .map(|wal_id| {
                    let wal_reader = self.db.wal_reader();
                    async move {
                        budget.check("graph_index_wal_file")?;
                        let mut entries = match wal_reader.get(wal_id).iterator().await {
                            Ok(entries) => entries,
                            Err(error) => {
                                tracing::debug!(
                                    wal_id,
                                    error = %error,
                                    "graph index WAL tail is unavailable; using snapshot adjacency"
                                );
                                return Ok((wal_id, WalFileFetch::Unavailable));
                            }
                        };
                        let mut parsed = Vec::new();
                        while let Some(entry) = entries.next().await? {
                            collect_wal_topology_entry(
                                &entry.key,
                                &entry.value,
                                entry.seq,
                                &mut parsed,
                            );
                        }
                        Ok::<_, crate::GraphError>((wal_id, WalFileFetch::Parsed(parsed)))
                    }
                })
                .buffered(wal_tail_fetch_concurrency());
            let mut fetches = std::pin::pin!(fetches);
            while let Some(fetched) = fetches.next().await {
                let (wal_id, fetch) = fetched?;
                match fetch {
                    WalFileFetch::Unavailable => return Ok(GraphTopologyTail::Unavailable),
                    WalFileFetch::Parsed(parsed) => {
                        record_wal_file_entries(parsed.len());
                        files.insert(wal_id, Arc::new(parsed));
                    }
                }
            }
        }

        {
            let mut cache = self.wal_tail_file_cache.lock().await;
            for wal_id in &missing {
                if let Some(parsed) = files.get(wal_id) {
                    cache.insert(*wal_id, Arc::clone(parsed));
                }
            }
        }

        let prior_len = prior.as_ref().map_or(0, |prior| prior.overlay.approx_len());
        let mut affected = BTreeSet::new();
        // Files holding this generation's entries past `read_sequence` must
        // be read again by the next query, which reads further.
        let mut rescan_from_wal_id = last_wal_id.saturating_add(1);
        for (wal_id, parsed) in &files {
            for entry in parsed.iter() {
                budget.check("graph_index_wal_entry")?;
                if entry.seq > read_sequence && entry.belongs_to(generation) {
                    rescan_from_wal_id = rescan_from_wal_id.min(*wal_id);
                }
                if entry.seq <= after_sequence {
                    continue;
                }
                let Some(edge) = entry.affected_edge_for(generation, read_sequence)? else {
                    continue;
                };
                affected.insert(edge);
                ensure_limit(
                    "graph_index_wal_affected_edges",
                    (prior_len + affected.len()) as u64,
                    self.limits.max_query_scan_edges,
                )?;
            }
        }

        // Resolving each affected pair is a point read against the snapshot —
        // a cold block is an object-store round trip, so this loop is
        // request-bound exactly like the file walk above and parallelized the
        // same way. Reads against a pinned snapshot commute; the overlay is
        // keyed by (src, dst), so arrival order cannot change the result.
        let mut delta = GraphTopologyOverlay::default();
        {
            let resolves = futures::stream::iter(affected.iter().copied())
                .map(|(src, dst)| async move {
                    budget.check("graph_index_wal_resolve_edge")?;
                    let exists = self
                        .edge_exists_in_storage_snapshot(
                            snapshot,
                            &generation.cell_id,
                            &generation.edge_type,
                            src,
                            dst,
                            read_sequence,
                        )
                        .await?;
                    Ok::<_, crate::GraphError>((src, dst, exists))
                })
                .buffered(wal_tail_fetch_concurrency());
            let mut resolves = std::pin::pin!(resolves);
            while let Some(resolved) = resolves.next().await {
                let (src, dst, exists) = resolved?;
                delta.set(src, dst, exists);
            }
        }
        // An edge with no new WAL entry did not change, so the prior overlay
        // still holds for it: the new one is the prior plus `delta`.
        let overlay = match &prior {
            None => delta,
            Some(prior) => match &prior.overlay.base {
                // `prior` is a delta over a base: fold the new delta into it.
                Some(base) => {
                    let mut merged = GraphTopologyOverlay {
                        states: prior.overlay.states.clone(),
                        base: None,
                    };
                    for (src, destinations) in delta.states {
                        merged.states.entry(src).or_default().extend(destinations);
                    }
                    merged.layered(Some(Arc::clone(base)))
                }
                None => delta.layered(Some(Arc::clone(&prior.overlay))),
            },
        };
        let cached = Arc::new(CachedWalTailOverlay {
            through_wal_id: last_wal_id,
            read_sequence,
            rescan_from_wal_id,
            overlay: Arc::new(overlay),
        });
        let result = cached.shared();
        self.wal_tail_overlay_cache.lock().await.insert(key, cached);
        Ok(GraphTopologyTail::Complete(result))
    }

    #[cfg(test)]
    pub(crate) async fn test_wal_tail_cached_file_count(&self) -> usize {
        self.wal_tail_file_cache.lock().await.cached_file_count()
    }
}

fn collect_wal_topology_entry(
    key: &[u8],
    value: &ValueDeletable,
    seq: u64,
    parsed: &mut Vec<WalTopologyEntry>,
) {
    let Ok(key) = std::str::from_utf8(key) else {
        return;
    };
    let fields = key.split('/').collect::<Vec<_>>();
    match fields.as_slice() {
        ["cell", cell, "e", "out", edge_type, src, dst] => {
            push_wal_topology_edge(parsed, cell, edge_type, key, src, dst, seq);
        }
        ["cell", cell, "seg", "tomb", "out", edge_type, src, dst] => {
            push_wal_topology_edge(parsed, cell, edge_type, key, src, dst, seq);
        }
        ["cell", cell, "seg", "out", edge_type, _, _, _] => {
            if let Some(value) = value.as_bytes() {
                match decode_out_edge_segment(key, &value) {
                    Ok(segment) => parsed.extend(segment.destinations.into_iter().map(|dst| {
                        WalTopologyEntry {
                            cell_id: (*cell).to_string(),
                            edge_type: crate::codec::name_from_component(edge_type)
                                .map(std::borrow::Cow::into_owned)
                                .unwrap_or_else(|_| (*edge_type).to_string()),
                            seq,
                            decoded: WalTopologyEntryDecoded::Edge {
                                src: segment.src,
                                dst,
                            },
                        }
                    })),
                    Err(error) => {
                        parsed.push(corrupt_wal_topology_entry(cell, edge_type, key, seq, error))
                    }
                }
            }
        }
        _ => {}
    }
}

fn push_wal_topology_edge(
    parsed: &mut Vec<WalTopologyEntry>,
    cell_id: &str,
    edge_type: &str,
    key: &str,
    src: &str,
    dst: &str,
    seq: u64,
) {
    let decoded =
        parse_u64(key, src, "src").and_then(|src| parse_u64(key, dst, "dst").map(|dst| (src, dst)));
    parsed.push(match decoded {
        Ok((src, dst)) => WalTopologyEntry {
            cell_id: cell_id.to_string(),
            edge_type: crate::codec::name_from_component(edge_type)
                .map(std::borrow::Cow::into_owned)
                .unwrap_or_else(|_| edge_type.to_string()),
            seq,
            decoded: WalTopologyEntryDecoded::Edge { src, dst },
        },
        Err(error) => corrupt_wal_topology_entry(cell_id, edge_type, key, seq, error),
    });
}

fn corrupt_wal_topology_entry(
    cell_id: &str,
    edge_type: &str,
    fallback_key: &str,
    seq: u64,
    error: GraphError,
) -> WalTopologyEntry {
    let (key, reason) = match error {
        GraphError::CorruptValue { key, reason } => (key, reason),
        error => (fallback_key.to_string(), error.to_string()),
    };
    WalTopologyEntry {
        cell_id: cell_id.to_string(),
        edge_type: crate::codec::name_from_component(edge_type)
            .map(std::borrow::Cow::into_owned)
            .unwrap_or_else(|_| edge_type.to_string()),
        seq,
        decoded: WalTopologyEntryDecoded::Corrupt { key, reason },
    }
}

pub(crate) fn expand_range_with_overlay(
    compiled: &crate::sparse_kernel::CompiledGraphBlasMatrix,
    overlay: &GraphTopologyOverlay,
    starts: &[VertexId],
    min_hops: u8,
    max_hops: u8,
) -> Result<crate::sparse_kernel::SparseTraversal> {
    let mut frontier = starts.iter().copied().collect::<BTreeSet<_>>();
    // `*0..`: every start is its own zero-hop end.
    let mut reachable = if min_hops == 0 {
        frontier.clone()
    } else {
        BTreeSet::new()
    };
    let mut edge_visits = 0_u64;
    let empty = BTreeMap::new();

    for hop in 1..=max_hops {
        if frontier.is_empty() {
            break;
        }
        let frontier_values = frontier.iter().copied().collect::<Vec<_>>();
        let base =
            crate::sparse_kernel::expand_compiled_graphblas(compiled, &empty, &frontier_values, 1)?;
        edge_visits = edge_visits.saturating_add(base.edge_visits);
        let mut next = base.vertices.into_iter().collect::<BTreeSet<_>>();

        for src in &frontier {
            let Some(changes) = overlay.out_changes(*src) else {
                continue;
            };
            for (dst, exists) in changes.iter() {
                // The logical out-degree, as the base kernels count it: an
                // overlay entry that agrees with the base changes nothing. An
                // over-count here would only make a trail-semantics query
                // re-run on the trail enumerator (`kernel_reach_counts_trails`).
                let in_base =
                    crate::sparse_kernel::compiled_graphblas_contains_edge(compiled, *src, *dst);
                match (*exists, in_base) {
                    (true, false) => edge_visits = edge_visits.saturating_add(1),
                    (false, true) => edge_visits = edge_visits.saturating_sub(1),
                    _ => {}
                }
                if *exists {
                    next.insert(*dst);
                    continue;
                }
                if next.contains(dst)
                    && !frontier.iter().any(|candidate| {
                        overlay.state(*candidate, *dst).unwrap_or_else(|| {
                            crate::sparse_kernel::compiled_graphblas_contains_edge(
                                compiled, *candidate, *dst,
                            )
                        })
                    })
                {
                    next.remove(dst);
                }
            }
        }

        if hop >= min_hops {
            reachable.extend(next.iter().copied());
        }
        frontier = next;
    }

    Ok(crate::sparse_kernel::SparseTraversal {
        vertices: reachable.into_iter().collect(),
        edge_visits,
        // The overlay walk runs on whichever compiled kernel the matrix baked in.
        backend: crate::sparse_kernel::compiled_graphblas_kernel(compiled),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A delta over a shared base reads as the base with the delta's changes
    /// on top, for every reader, and folds into one level once large.
    #[test]
    fn layered_overlay_reads_delta_over_base() {
        let mut base = GraphTopologyOverlay::default();
        base.set(1, 2, true);
        base.set(1, 3, true);
        base.set(4, 5, false);
        let base = Arc::new(base);
        let mut delta = GraphTopologyOverlay::default();
        delta.set(1, 3, false); // overrides the base
                                // Whether it stays a layer or folds, it reads the same.
        let overlay = delta.layered(Some(Arc::clone(&base)));
        assert_eq!(overlay.state(1, 2), Some(true));
        assert_eq!(overlay.state(1, 3), Some(false));
        assert_eq!(overlay.state(4, 5), Some(false));
        assert_eq!(overlay.state(9, 9), None);
        let mut entries: Vec<_> = overlay.entries().collect();
        entries.sort_unstable();
        assert_eq!(entries, vec![(1, 2, true), (1, 3, false), (4, 5, false)]);
        let changes = overlay.out_changes(1).unwrap();
        assert_eq!(changes.get(&2), Some(&true));
        assert_eq!(changes.get(&3), Some(&false));
        #[cfg(feature = "opencypher")]
        {
            let mut out = BTreeSet::from([3, 7]);
            overlay.apply_out_neighbors(1, &mut out);
            assert_eq!(out, BTreeSet::from([2, 7]));
            let mut into = BTreeSet::from([4]);
            overlay.apply_in_neighbors(5, &mut into);
            assert!(into.is_empty());
        }
        // Against a large base a small delta stays a layer over it.
        let mut wide = GraphTopologyOverlay::default();
        for dst in 100..140 {
            wide.set(2, dst, true);
        }
        let mut small = GraphTopologyOverlay::default();
        small.set(2, 100, false);
        let layered = small.layered(Some(Arc::new(wide)));
        assert!(layered.base.is_some());
        assert_eq!(layered.state(2, 100), Some(false));
        assert_eq!(layered.state(2, 101), Some(true));
        assert_eq!(layered.entries().count(), 40);
        // A delta as large as the base folds into one flat level.
        let mut big = GraphTopologyOverlay::default();
        for dst in 10..20 {
            big.set(1, dst, true);
        }
        let flat = big.layered(Some(base));
        assert!(flat.base.is_none());
        assert_eq!(flat.state(1, 2), Some(true));
        assert_eq!(flat.state(1, 15), Some(true));
        assert_eq!(flat.entries().count(), 13);
    }

    #[cfg(feature = "opencypher")]
    #[test]
    fn neighbor_application_reports_overlay_scan_work() {
        let mut overlay = GraphTopologyOverlay::default();
        overlay.set(1, 10, true);
        overlay.set(1, 11, false);
        overlay.set(2, 10, true);
        overlay.set(3, 99, true);

        let mut outgoing = BTreeSet::from([11]);
        assert_eq!(overlay.apply_out_neighbors(1, &mut outgoing), 2);
        assert_eq!(outgoing, BTreeSet::from([10]));

        let mut incoming = BTreeSet::new();
        assert_eq!(overlay.apply_in_neighbors(10, &mut incoming), 3);
        assert_eq!(incoming, BTreeSet::from([1, 2]));
    }

    #[test]
    fn malformed_wal_topology_isolated_to_its_cell_and_edge_type() {
        let mut parsed = Vec::new();
        collect_wal_topology_entry(
            b"cell/cell-a/e/out/CHAIN/1/2",
            &ValueDeletable::Tombstone,
            11,
            &mut parsed,
        );
        collect_wal_topology_entry(
            b"cell/cell-a/e/out/REPLIES/not-a-vertex/9",
            &ValueDeletable::Tombstone,
            12,
            &mut parsed,
        );
        collect_wal_topology_entry(
            b"cell/cell-b/e/out/CHAIN/also-bad/8",
            &ValueDeletable::Tombstone,
            13,
            &mut parsed,
        );

        let generation = crate::GraphIndexGeneration {
            cell_id: "cell-a".to_string(),
            edge_type: "CHAIN".to_string(),
            base_sequence: 10,
            last_wal_id: 0,
            edge_count: 0,
            checksum: 0,
            generation: "fault-isolation".to_string(),
        };
        let affected = parsed
            .iter()
            .map(|entry| entry.affected_edge_for(&generation, 13))
            .collect::<Result<Vec<_>>>()
            .expect("unrelated malformed records must not fail CHAIN in cell-a");
        assert_eq!(
            affected.into_iter().flatten().collect::<Vec<_>>(),
            vec![(1, 2)]
        );

        let malformed_generation = crate::GraphIndexGeneration {
            edge_type: "REPLIES".to_string(),
            ..generation
        };
        let error = parsed
            .iter()
            .map(|entry| entry.affected_edge_for(&malformed_generation, 13))
            .collect::<Result<Vec<_>>>()
            .expect_err("the malformed record must still fail its owning edge type");
        assert!(matches!(error, GraphError::CorruptValue { .. }));
    }
}
