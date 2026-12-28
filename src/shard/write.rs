use super::*;
use crate::core::state::CountedTxnWrites as _;

use futures::{stream, StreamExt as _, TryStreamExt as _};
use tracing::Instrument as _;

const RELATIONSHIP_IMPORT_READ_CONCURRENCY: usize = 32;

/// Stamp a failure onto the span that raised it.
///
/// §6 of `docs/plans/2026-07-26-otel-telemetry-crate.md`: the innermost span is
/// the one that says *why*. A `contention` class on `storage.commit` is a
/// conflicting transaction; the same class at the root is only "a write failed".
fn record_error_class(error: &GraphError) {
    tracing::Span::current().record("error.class", error.class());
}

/// One `shard.write_txn` span per mutation, spanning the whole retry loop.
///
/// The span sits on the retry loop rather than on the individual `*_txn` call
/// the plan's tree names, because `hydradb.writer.retries` only exists in the
/// loop: a span per attempt would be a span *per retry*, with no single span
/// carrying the count and nothing for a dashboard to group on.
/// `GraphOperationalMetricsSnapshot` already counts `write_attempts`,
/// `write_commits` and `write_retries` in aggregate — what was missing is
/// attribution to a specific mutation, and the loop is where that lives.
fn write_txn_span(cell_id: &str, edge_type: Option<&str>) -> tracing::Span {
    let span = tracing::info_span!(
        "shard.write_txn",
        hydradb.cell_id = %cell_id,
        hydradb.edge_type = tracing::field::Empty,
        hydradb.commit_epoch = tracing::field::Empty,
        hydradb.writer.retries = tracing::field::Empty,
        error.class = tracing::field::Empty,
    );
    if let Some(edge_type) = edge_type {
        span.record("hydradb.edge_type", edge_type);
    }
    span
}

/// The one edge type a batch touches, or `None` if it spans several.
///
/// A batch built by the coordinator from a single `UNWIND` carries one edge
/// type, which is the case worth labelling. A mixed batch gets no attribute
/// rather than a misleading one.
fn common_edge_type(mutations: &[EdgeMutation]) -> Option<&str> {
    let first = mutations.first()?.edge_type.as_str();
    mutations
        .iter()
        .all(|mutation| mutation.edge_type == first)
        .then_some(first)
}

/// Records `hydradb.writer.retries` on `shard.write_txn` however the retry
/// loop exits, so no early return can forget it.
struct WriteRetryCount {
    span: tracing::Span,
    retries: u64,
}

impl WriteRetryCount {
    /// Must be constructed inside the `shard.write_txn` span.
    fn new() -> Self {
        Self {
            span: tracing::Span::current(),
            retries: 0,
        }
    }

    fn note_retry(&mut self) {
        self.retries += 1;
    }
}

impl Drop for WriteRetryCount {
    fn drop(&mut self) {
        self.span.record("hydradb.writer.retries", self.retries);
    }
}

/// `storage.commit`: the SlateDB commit, carrying the epoch it produced.
///
/// A thin wrapper over [`commit_txn_strict`] — same call, same durability
/// argument, same error. It exists so the commit is a span of its own, which is
/// what separates "the transaction conflicted" from "the transaction took nine
/// seconds to become durable".
async fn commit_txn_traced(
    txn: crate::core::state::GraphTxn,
    await_durable: bool,
    cell_id: &str,
    edge_type: &str,
    commit_epoch: StorageSequence,
) -> Result<()> {
    let span = tracing::info_span!(
        "storage.commit",
        hydradb.cell_id = %cell_id,
        hydradb.edge_type = %edge_type,
        hydradb.commit_epoch = commit_epoch,
        error.class = tracing::field::Empty,
    );
    async {
        commit_txn_strict(txn, await_durable)
            .await
            .inspect_err(record_error_class)
    }
    .instrument(span)
    .await
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct IncidentEdge {
    edge_type: String,
    src: VertexId,
    dst: VertexId,
}

const VERTEX_DELETE_LOCK_RENEW_ITEMS: u64 = 64;

#[derive(Clone, Copy)]
struct RelationshipImportOptions<'a> {
    endpoint_labels: Option<(&'a str, &'a str)>,
    /// The endpoints are known to be vertices (matched, labelled, or written
    /// by the same transaction): skip giving them records.
    endpoints_exist: bool,
    create_always: bool,
    update_existing_metadata: bool,
    merge_policy: Option<&'a QueryBatchMergePolicy>,
    operation: &'static str,
    /// The vertices are named by Cypher integer `id`s (a client `UNWIND`
    /// batch): see `ensure_integer_ids_pinned_txn`.
    integer_ids_pinned: bool,
}

#[cfg(feature = "opencypher")]
struct RelationshipPropertyTxnLookup<'a> {
    cell_id: &'a str,
    edge_type: &'a str,
    src: VertexId,
    dst: VertexId,
    property: &'a str,
    value: &'a VertexPropertyValue,
}

#[cfg(feature = "opencypher")]
/// The property changes one statement made to one record: set these keys,
/// remove those. Applied to the record as read inside the writing
/// transaction, so a concurrent statement's change to another key survives.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PropertyDelta {
    pub(crate) set: BTreeMap<String, VertexPropertyValue>,
    pub(crate) remove: BTreeSet<String>,
}

#[cfg(feature = "opencypher")]
impl PropertyDelta {
    pub(crate) fn between(
        before: &BTreeMap<String, VertexPropertyValue>,
        after: &BTreeMap<String, VertexPropertyValue>,
    ) -> Self {
        Self {
            set: after
                .iter()
                .filter(|(key, value)| before.get(*key) != Some(*value))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
            remove: before
                .keys()
                .filter(|key| !after.contains_key(*key))
                .cloned()
                .collect(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.set.is_empty() && self.remove.is_empty()
    }

    fn apply(&self, properties: &mut BTreeMap<String, VertexPropertyValue>) {
        for key in &self.remove {
            properties.remove(key);
        }
        for (key, value) in &self.set {
            properties.insert(key.clone(), value.clone());
        }
    }
}

#[cfg(feature = "opencypher")]
/// A vertex's label and property changes from one statement.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct VertexDelta {
    pub(crate) properties: PropertyDelta,
    pub(crate) add_labels: BTreeSet<String>,
    pub(crate) remove_labels: BTreeSet<String>,
}

#[cfg(feature = "opencypher")]
impl VertexDelta {
    pub(crate) fn between(before: &VertexMetadata, after: &VertexMetadata) -> Self {
        Self {
            properties: PropertyDelta::between(&before.properties, &after.properties),
            add_labels: after.labels.difference(&before.labels).cloned().collect(),
            remove_labels: before.labels.difference(&after.labels).cloned().collect(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.properties.is_empty() && self.add_labels.is_empty() && self.remove_labels.is_empty()
    }

    fn apply(&self, metadata: &mut VertexMetadata) {
        for label in &self.remove_labels {
            metadata.labels.remove(label);
        }
        metadata.labels.extend(self.add_labels.iter().cloned());
        self.properties.apply(&mut metadata.properties);
    }
}

#[cfg(feature = "opencypher")]
/// A relationship a statement changed: the structural edge's own metadata
/// when `relationship_id` is `None`, else one relationship record.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct RelationshipMetadataTarget {
    pub(crate) edge_type: String,
    pub(crate) src: VertexId,
    pub(crate) dst: VertexId,
    pub(crate) relationship_id: Option<RelationshipId>,
}

/// The records one statement read and then changed, as it read them.
///
/// A statement evaluates its `SET` expressions at a snapshot, outside the
/// writer lock, so `SET n.c = n.c + 1` from two clients could both read 5 and
/// both write 6. The commit compares each of these records with what is
/// stored now and fails with `StatementReadConflict` if any changed, so the
/// statement re-runs on fresh data: snapshot isolation's first-committer-wins
/// rule, at statement granularity.
#[cfg(feature = "opencypher")]
#[derive(Clone, Debug, Default)]
pub(crate) struct StatementReadSet {
    pub(crate) vertices: Vec<(VertexId, VertexMetadata)>,
    pub(crate) relationships: Vec<(RelationshipMetadataTarget, EdgeMetadata)>,
}

#[cfg(feature = "opencypher")]
/// What one statement's metadata transaction changed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct StatementMetadataChanges {
    pub(crate) vertices: u64,
    pub(crate) relationships: u64,
}

impl GraphShard {
    pub async fn set_vertex_metadata(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        metadata: VertexMetadata,
    ) -> Result<()> {
        validate_component("cell_id", cell_id)?;
        validate_vertex_metadata(&metadata)?;
        self.ensure_write_authority(cell_id, "set_vertex_metadata")?;
        let _permit = self
            .acquire_graph_write_permit("set_vertex_metadata")
            .instrument(tracing::info_span!("shard.write_permit", hydradb.cell_id = %cell_id))
            .await?;
        let _writer = self
            .lock_writer_lane(cell_id)
            .instrument(tracing::info_span!("shard.writer_lane", hydradb.cell_id = %cell_id))
            .await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .set_vertex_metadata_txn(cell_id, vertex_id, metadata.clone())
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(()) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    pub async fn set_vertex_metadata_batch(
        &self,
        cell_id: &str,
        updates: impl IntoIterator<Item = (VertexId, VertexMetadata)>,
    ) -> Result<usize> {
        validate_component("cell_id", cell_id)?;
        self.ensure_write_authority(cell_id, "set_vertex_metadata_batch")?;
        let updates = coalesce_vertex_metadata_updates(updates)?;
        if updates.is_empty() {
            return Ok(0);
        }
        ensure_limit(
            "set_vertex_metadata_batch",
            updates.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        let _permit = self
            .acquire_graph_write_permit("set_vertex_metadata_batch")
            .await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .set_vertex_metadata_batch_txn(cell_id, updates.clone())
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(changed) => {
                    if changed > 0 {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    return Ok(changed);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    pub async fn merge_vertex_metadata_batch(
        &self,
        cell_id: &str,
        updates: impl IntoIterator<Item = (VertexId, VertexMetadata)>,
        merge_policy: Option<&QueryBatchMergePolicy>,
    ) -> Result<usize> {
        self.merge_vertex_metadata_batch_conditional(
            cell_id,
            updates,
            merge_policy,
            &BTreeMap::new(),
            false,
        )
        .await
    }

    /// `merge_vertex_metadata_batch`, plus per vertex the metadata to add
    /// only if it is created and only if it already existed (MERGE's ON
    /// CREATE / ON MATCH), decided by the read in the same transaction.
    pub(crate) async fn merge_vertex_metadata_batch_conditional(
        &self,
        cell_id: &str,
        updates: impl IntoIterator<Item = (VertexId, VertexMetadata)>,
        merge_policy: Option<&QueryBatchMergePolicy>,
        conditional: &BTreeMap<VertexId, (VertexMetadata, VertexMetadata)>,
        integer_ids_pinned: bool,
    ) -> Result<usize> {
        validate_component("cell_id", cell_id)?;
        if let Some(policy) = merge_policy {
            policy.validate()?;
        }
        self.ensure_write_authority(cell_id, "merge_vertex_metadata_batch")?;
        let updates = coalesce_vertex_metadata_updates(updates)?;
        if updates.is_empty() {
            return Ok(0);
        }
        ensure_limit(
            "merge_vertex_metadata_batch",
            updates.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        let span = write_txn_span(cell_id, None);
        async {
            let mut retries = WriteRetryCount::new();
            let _permit = self
                .acquire_graph_write_permit("merge_vertex_metadata_batch")
                .instrument(tracing::info_span!("shard.write_permit", hydradb.cell_id = %cell_id))
                .await?;
            let _writer = self
                .lock_writer_lane(cell_id)
                .instrument(tracing::info_span!("shard.writer_lane", hydradb.cell_id = %cell_id))
                .await;
            for attempt in 0..GRAPH_TXN_MAX_RETRIES {
                match self
                    .merge_vertex_metadata_batch_txn(
                        cell_id,
                        updates.clone(),
                        merge_policy,
                        conditional,
                        integer_ids_pinned,
                    )
                    .await
                {
                    Err(err)
                        if is_retryable_write_conflict(&err)
                            && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                    {
                        self.operation_metrics
                            .write_retries
                            .fetch_add(1, Ordering::Relaxed);
                        retries.note_retry();
                        tokio::task::yield_now().await;
                    }
                    Ok(changed) => {
                        if changed > 0 {
                            self.operation_metrics
                                .write_commits
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        return Ok(changed);
                    }
                    result => return result.inspect_err(record_error_class),
                }
            }
            Err(GraphError::RetryExhausted {
                operation: "graph transaction",
                attempts: GRAPH_TXN_MAX_RETRIES,
            })
            .inspect_err(record_error_class)
        }
        .instrument(span)
        .await
    }

    /// Gives every edge endpoint without one a vertex record, once per cell
    /// (`keys::vertex_records_backfilled` marks it done): stores written
    /// before edges created their endpoints' records otherwise hide those
    /// vertices from `MATCH (n)` and id lookups. Returns the records written.
    #[cfg(feature = "opencypher")]
    pub async fn backfill_vertex_records(&self, cell_id: &str) -> Result<usize> {
        const CHUNK: usize = 4096;
        validate_component("cell_id", cell_id)?;
        self.ensure_write_authority(cell_id, "backfill_vertex_records")?;
        let marker = keys::vertex_records_backfilled(cell_id);
        if self.read_remote(&marker).await?.is_some() {
            return Ok(0);
        }
        // The cell's writes wait for the whole backfill, so no edge or
        // vertex delete lands between the snapshot and the records written
        // from it (a record for a vertex deleted meanwhile would revive it).
        // ponytail: blocks the cell's writers for one pass over its edges.
        let _permit = self
            .acquire_graph_write_permit("backfill_vertex_records")
            .await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        if self.read_remote(&marker).await?.is_some() {
            return Ok(0);
        }
        // One edge type at a time: memory holds one type's edges, not the
        // cell's. ponytail: `edges_at` materialises a type's edges; stream
        // its source ranges if one type outgrows memory.
        let mut written = 0;
        for edge_type in self.edge_types_in_cell(cell_id).await? {
            // The latest epoch: with the lane held, only these records were
            // written since the last type was read, and they change no edge.
            let epoch = self.db.snapshot().await?.seq();
            let mut endpoints = BTreeSet::new();
            for edge in self.edges_at(cell_id, &edge_type, epoch).await? {
                endpoints.insert(edge.src);
                endpoints.insert(edge.dst);
            }
            let endpoints: Vec<VertexId> = endpoints.into_iter().collect();
            for chunk in endpoints.chunks(CHUNK) {
                written += self
                    .write_vertex_records_chunk(cell_id, chunk, None)
                    .await?;
            }
        }
        // Last, so a backfill cut short runs again at the next writer start.
        self.write_vertex_records_chunk(cell_id, &[], Some(&marker))
            .await?;
        Ok(written)
    }

    /// One transaction of `backfill_vertex_records`: records for `ids` that
    /// have none, and the `marker` when given.
    #[cfg(feature = "opencypher")]
    async fn write_vertex_records_chunk(
        &self,
        cell_id: &str,
        ids: &[VertexId],
        marker: Option<&str>,
    ) -> Result<usize> {
        let lock = self
            .acquire_local_write_guard(cell_id, "backfill_vertex_records")
            .await?;
        let result = async {
            let txn = self.db.begin_txn().await?;
            self.validate_write_fence_txn(&txn, cell_id, "backfill_vertex_records")
                .await?;
            let count = ensure_vertex_records_txn(&txn, cell_id, ids).await?;
            if let Some(marker) = marker {
                txn.counted_put(marker.as_bytes(), b"1")?;
            }
            commit_txn_strict(txn, self.await_durable_writes).await?;
            Ok(count)
        }
        .await;
        finish_local_write(lock, result).await
    }

    /// Whether both the parallel-relationship counts and the parallel pairs
    /// are marked exact: nothing left for the backfill.
    #[cfg(feature = "opencypher")]
    async fn parallel_relationships_backfilled(&self, cell_id: &str) -> Result<bool> {
        Ok(self
            .read_remote(&keys::parallel_relationship_counts_ready(cell_id))
            .await?
            .is_some()
            && self
                .read_remote(&keys::parallel_pairs_ready(cell_id))
                .await?
                .is_some())
    }

    /// Notes the deletion of a node that stored a shared integer `id` (one
    /// below the automatic range, on a vertex from it: `NodeIdentities`), so
    /// its cell is checked for the mark (`schedule_shared_id_check`).
    #[cfg(feature = "opencypher")]
    fn note_shared_id_node_deleted(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        previous: &VertexMetadata,
    ) {
        if vertex_id < AUTO_VERTEX_ID_BASE
            || !matches!(
                previous.properties.get("id"),
                Some(VertexPropertyValue::Integer(id)) if *id < AUTO_VERTEX_ID_BASE
            )
        {
            return;
        }
        self.shared_id_check_due
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(cell_id.to_string(), std::time::Instant::now());
        self.shared_id_check_pending
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Removes the cell's shared-integer-id mark (`keys::shared_integer_ids`)
    /// once no node stores an integer `id` below the automatic range, so its
    /// statements take the pinned paths again; `true` when it did.
    ///
    /// A node's `id` never changes (`SET` gives it again, `REMOVE` refuses),
    /// so such nodes only go by deletion, and only they store such an `id`
    /// (`NodeIdentities::claim` stores none for a node at its own vertex): the
    /// first `id` index key below `i{AUTO_VERTEX_ID_BASE}` decides. Verified,
    /// not counted: a count every write path kept would remove the mark under
    /// a remaining node if any one path missed it. One transaction reads and
    /// deletes, at `seqnum = snapshot + 1`, so a write landing in between
    /// fails its commit and the mark stays.
    #[cfg(feature = "opencypher")]
    pub(crate) async fn unmark_shared_integer_ids(&self, cell_id: &str) -> Result<bool> {
        const OPERATION: &str = "unmark_shared_integer_ids";
        validate_component("cell_id", cell_id)?;
        self.ensure_write_authority(cell_id, OPERATION)?;
        let _permit = self.acquire_graph_write_permit(OPERATION).await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        let lock = self.acquire_local_write_guard(cell_id, OPERATION).await?;
        let result = async {
            let txn = self.db.begin_txn().await?;
            self.validate_write_fence_txn(&txn, cell_id, OPERATION)
                .await?;
            // As a statement transaction: an early-released commit still in
            // flight is in the snapshot once durable.
            crate::core::state::wait_until_durable(&self.db.writer()?, txn.seqnum()).await?;
            let mark = keys::shared_integer_ids(cell_id);
            if read_txn_remote(&txn, &mark).await?.is_none() {
                return Ok(false);
            }
            let prefix = format!(
                "{}i",
                keys::vertex_property_index_property_prefix(cell_id, "id")
            );
            let below_auto = format!("{prefix}{AUTO_VERTEX_ID_BASE:020}");
            let mut ids = txn.scan_prefix(prefix.as_bytes(), ..).await?;
            if let Some(kv) = ids.next().await? {
                if kv.key.as_ref() < below_auto.as_bytes() {
                    return Ok(false);
                }
            }
            drop(ids);
            txn.counted_delete(mark.as_bytes())?;
            commit_txn_strict(txn, self.await_durable_writes).await?;
            Ok(true)
        }
        .await;
        let unmarked = finish_local_write(lock, result).await?;
        if unmarked {
            self.shared_integer_id_cells
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(cell_id);
            self.operation_metrics
                .shared_id_unmarks
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(unmarked)
    }

    /// Recounts each edge type's `parallel_relationship_count` from the
    /// cell's relationship records and marks the counts exact, once per cell.
    /// A cell whose first records were written without the mark (by Cypher
    /// CREATE/MERGE before the import set it, or before the counts existed)
    /// is otherwise never trusted, and every trail-semantics pattern over it
    /// skips the graph kernel (`edge_type_is_simple`). Records are the truth:
    /// a deleted relationship's record is removed. Returns the pairs found
    /// with more than one relationship.
    #[cfg(feature = "opencypher")]
    pub async fn backfill_parallel_relationship_counts(&self, cell_id: &str) -> Result<u64> {
        validate_component("cell_id", cell_id)?;
        self.ensure_write_authority(cell_id, "backfill_parallel_relationship_counts")?;
        let marker = keys::parallel_relationship_counts_ready(cell_id);
        let pairs_marker = keys::parallel_pairs_ready(cell_id);
        if self.parallel_relationships_backfilled(cell_id).await? {
            return Ok(0);
        }
        // As for `backfill_vertex_records`: no relationship write may land
        // between the records read and the counts written from them.
        let _permit = self
            .acquire_graph_write_permit("backfill_parallel_relationship_counts")
            .await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        if self.parallel_relationships_backfilled(cell_id).await? {
            return Ok(0);
        }
        let lock = self
            .acquire_local_write_guard(cell_id, "backfill_parallel_relationship_counts")
            .await?;
        let result = async {
            let txn = self.db.begin_txn().await?;
            self.validate_write_fence_txn(&txn, cell_id, "backfill_parallel_relationship_counts")
                .await?;
            // Records sort by (type, src, dst, id): one pass counts each
            // pair's relationships in constant memory.
            // ponytail: one transaction over the cell's records; chunk it by
            // type if a cell's record scan outgrows a transaction.
            let prefix = keys::relationship_cell_prefix(cell_id);
            let mut parallel = BTreeMap::<String, u64>::new();
            // Each parallel pair and its count, for `keys::parallel_pair`.
            let mut parallel_pairs: Vec<(String, u64)> = Vec::new();
            let mut pair: Option<(String, String)> = None;
            let mut in_pair = 0_u64;
            let mut records = txn.scan_prefix(prefix.as_bytes(), ..).await?;
            while let Some(kv) = records.next().await? {
                let key = String::from_utf8_lossy(&kv.key);
                let suffix = key.strip_prefix(prefix.as_str()).unwrap_or_default();
                // `{type}/{src}/{dst}/{id}`: the pair is everything before the id.
                let Some((pair_key, _id)) = suffix.rsplit_once('/') else {
                    continue;
                };
                let Some((edge_type, _)) = pair_key.split_once('/') else {
                    continue;
                };
                if pair.as_ref().map(|(p, _)| p.as_str()) == Some(pair_key) {
                    in_pair += 1;
                    continue;
                }
                if let (Some((finished, finished_type)), true) = (pair.take(), in_pair >= 2) {
                    *parallel.entry(finished_type).or_default() += 1;
                    parallel_pairs.push((finished, in_pair));
                }
                pair = Some((
                    pair_key.to_string(),
                    crate::codec::name_from_component(edge_type)?.into_owned(),
                ));
                in_pair = 1;
            }
            if let (Some((finished, finished_type)), true) = (pair.take(), in_pair >= 2) {
                *parallel.entry(finished_type).or_default() += 1;
                parallel_pairs.push((finished, in_pair));
            }
            drop(records);
            let pairs_prefix = format!("cell/{cell_id}/rel_par/");
            let mut stale = txn.scan_prefix(pairs_prefix.as_bytes(), ..).await?;
            let mut stale_pairs = Vec::new();
            while let Some(kv) = stale.next().await? {
                stale_pairs.push(kv.key.to_vec());
            }
            drop(stale);
            for key in stale_pairs {
                txn.counted_delete(&key)?;
            }
            for (pair_key, count) in &parallel_pairs {
                // `{type}/{src}/{dst}`, as the record keys spell it.
                txn.counted_put(
                    format!("{pairs_prefix}{pair_key}").as_bytes(),
                    encode_u64(*count),
                )?;
            }
            let counts_prefix = keys::parallel_relationship_count(cell_id, "");
            let mut stale = txn.scan_prefix(counts_prefix.as_bytes(), ..).await?;
            let mut stale_keys = Vec::new();
            while let Some(kv) = stale.next().await? {
                stale_keys.push(kv.key.to_vec());
            }
            drop(stale);
            for key in stale_keys {
                txn.counted_delete(&key)?;
            }
            for (edge_type, pairs) in &parallel {
                txn.counted_put(
                    keys::parallel_relationship_count(cell_id, edge_type).as_bytes(),
                    encode_u64(*pairs),
                )?;
            }
            txn.counted_put(marker.as_bytes(), encode_u64(1))?;
            txn.counted_put(pairs_marker.as_bytes(), encode_u64(1))?;
            commit_txn_strict(txn, self.await_durable_writes).await?;
            Ok(parallel.values().sum())
        }
        .await;
        finish_local_write(lock, result).await
    }

    pub async fn import_vertex_metadata_batch(
        &self,
        cell_id: &str,
        updates: impl IntoIterator<Item = (VertexId, VertexMetadata)>,
    ) -> Result<usize> {
        validate_component("cell_id", cell_id)?;
        self.ensure_write_authority(cell_id, "import_vertex_metadata_batch")?;
        let updates = coalesce_vertex_metadata_updates(updates)?;
        if updates.is_empty() {
            return Ok(0);
        }
        ensure_limit(
            "import_vertex_metadata_batch",
            updates.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        let _permit = self
            .acquire_graph_write_permit("import_vertex_metadata_batch")
            .await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .import_vertex_metadata_batch_txn(cell_id, updates.clone())
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(changed) => {
                    if changed > 0 {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    return Ok(changed);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    async fn set_vertex_metadata_txn(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        metadata: VertexMetadata,
    ) -> Result<()> {
        let lock = self
            .acquire_local_write_guard(cell_id, "set_vertex_metadata")
            .await?;
        let result = self
            .set_vertex_metadata_txn_locked(cell_id, vertex_id, metadata)
            .await;
        finish_local_write(lock, result).await
    }

    async fn set_vertex_metadata_txn_locked(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        metadata: VertexMetadata,
    ) -> Result<()> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "set_vertex_metadata")
            .instrument(tracing::info_span!("write.fence_validate", hydradb.cell_id = %cell_id))
            .await?;
        let vertex_key = keys::vertex(cell_id, vertex_id);
        let previous = match read_txn_remote(&txn, &vertex_key).await? {
            Some(value) => decode_vertex_metadata(&vertex_key, &value)?,
            None => VertexMetadata::default(),
        };
        if previous == metadata {
            return Ok(());
        }
        let epoch = next_epoch_txn(&txn, cell_id).await?;
        apply_vertex_metadata_update_txn(&txn, cell_id, vertex_id, &previous, &metadata, epoch)
            .await?;
        commit_txn_strict(txn, self.await_durable_writes).await
    }

    async fn set_vertex_metadata_batch_txn(
        &self,
        cell_id: &str,
        updates: Vec<(VertexId, VertexMetadata)>,
    ) -> Result<usize> {
        let lock = self
            .acquire_local_write_guard(cell_id, "set_vertex_metadata_batch")
            .await?;
        let result = self
            .set_vertex_metadata_batch_txn_locked(cell_id, updates)
            .await;
        finish_local_write(lock, result).await
    }

    async fn merge_vertex_metadata_batch_txn(
        &self,
        cell_id: &str,
        updates: Vec<(VertexId, VertexMetadata)>,
        merge_policy: Option<&QueryBatchMergePolicy>,
        conditional: &BTreeMap<VertexId, (VertexMetadata, VertexMetadata)>,
        integer_ids_pinned: bool,
    ) -> Result<usize> {
        let lock = self
            .acquire_local_write_guard(cell_id, "merge_vertex_metadata_batch")
            .await?;
        let result = self
            .merge_vertex_metadata_batch_txn_locked(
                cell_id,
                updates,
                merge_policy,
                conditional,
                integer_ids_pinned,
            )
            .await;
        finish_local_write(lock, result).await
    }

    async fn set_vertex_metadata_batch_txn_locked(
        &self,
        cell_id: &str,
        updates: Vec<(VertexId, VertexMetadata)>,
    ) -> Result<usize> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "set_vertex_metadata_batch")
            .await?;
        let mut changed = Vec::new();
        for (vertex_id, metadata) in updates {
            let vertex_key = keys::vertex(cell_id, vertex_id);
            let previous = match read_txn_remote(&txn, &vertex_key).await? {
                Some(value) => decode_vertex_metadata(&vertex_key, &value)?,
                None => VertexMetadata::default(),
            };
            if previous != metadata {
                changed.push((vertex_id, previous, metadata));
            }
        }
        if changed.is_empty() {
            return Ok(0);
        }
        let epoch = next_epoch_txn(&txn, cell_id).await?;
        for (vertex_id, previous, metadata) in &changed {
            apply_vertex_metadata_update_txn(&txn, cell_id, *vertex_id, previous, metadata, epoch)
                .await?;
        }
        let changed_count = changed.len();
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(changed_count)
    }

    #[cfg(feature = "opencypher")]
    /// Every vertex and relationship metadata change of one statement, in one
    /// transaction.
    ///
    /// The row-mutation engine used to commit each changed vertex and each
    /// changed relationship on its own, so a reader could see
    /// `SET a.v = 1, b.v = 1` half applied (a fractured read) and a crash
    /// between the commits kept it that way. Each change is also a delta
    /// applied to the record read here, not the whole record the statement
    /// read earlier, so two statements setting different keys of one vertex
    /// both survive; overlapping ones conflict and the loop below retries.
    pub(crate) async fn apply_statement_metadata(
        &self,
        cell_id: &str,
        vertices: Vec<(VertexId, VertexDelta)>,
        relationships: Vec<(RelationshipMetadataTarget, PropertyDelta)>,
        read_set: &StatementReadSet,
        properties_set: u64,
    ) -> Result<StatementMetadataChanges> {
        validate_component("cell_id", cell_id)?;
        if vertices.is_empty() && relationships.is_empty() {
            // Assignments that changed nothing (`SET n.k = n.k`) still count,
            // as in Neo4j; with nothing to write there is no transaction.
            if properties_set > 0 {
                crate::core::state::count_write(|counters| {
                    counters.properties_set += properties_set;
                });
                crate::core::state::commit_counted_attempt();
            }
            return Ok(StatementMetadataChanges::default());
        }
        for (target, _) in &relationships {
            validate_component("edge_type", &target.edge_type)?;
        }
        self.ensure_write_authority(cell_id, "apply_statement_metadata")?;
        ensure_limit(
            "apply_statement_metadata",
            (vertices.len() + relationships.len()) as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        let _permit = self
            .acquire_graph_write_permit("apply_statement_metadata")
            .await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            let lock = self
                .acquire_local_write_guard(cell_id, "apply_statement_metadata")
                .await?;
            let result = self
                .apply_statement_metadata_txn_locked(
                    cell_id,
                    &vertices,
                    &relationships,
                    read_set,
                    properties_set,
                )
                .await;
            match finish_local_write(lock, result).await {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(changes) => {
                    if changes != StatementMetadataChanges::default() {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    return Ok(changes);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    #[cfg(feature = "opencypher")]
    async fn apply_statement_metadata_txn_locked(
        &self,
        cell_id: &str,
        vertices: &[(VertexId, VertexDelta)],
        relationships: &[(RelationshipMetadataTarget, PropertyDelta)],
        read_set: &StatementReadSet,
        properties_set: u64,
    ) -> Result<StatementMetadataChanges> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "apply_statement_metadata")
            .await?;
        // First-committer-wins: under the writer lock, every record the
        // statement read must still be what it read.
        let committed_seq = txn.seqnum();
        let conflict = |key: String| GraphError::StatementReadConflict { key, committed_seq };
        for (vertex_id, expected) in &read_set.vertices {
            let key = keys::vertex(cell_id, *vertex_id);
            let stored = match read_txn_remote(&txn, &key).await? {
                Some(value) => decode_vertex_metadata(&key, &value)?,
                None => VertexMetadata::default(),
            };
            if &stored != expected {
                return Err(conflict(key));
            }
        }
        for (target, expected) in &read_set.relationships {
            let (edge_type, src, dst) = (target.edge_type.as_str(), target.src, target.dst);
            let (key, stored) = match target.relationship_id {
                Some(relationship_id) => {
                    let key = keys::relationship(cell_id, edge_type, src, dst, relationship_id);
                    let stored = match read_txn_remote(&txn, &key).await? {
                        Some(value) => decode_relationship_record(&key, &value)?.metadata,
                        None => EdgeMetadata::default(),
                    };
                    (key, stored)
                }
                None => {
                    let key = keys::edge_metadata(cell_id, edge_type, src, dst);
                    let stored = match read_txn_remote(&txn, &key).await? {
                        Some(value) => decode_edge_metadata(&key, &value)?,
                        None => EdgeMetadata::default(),
                    };
                    (key, stored)
                }
            };
            if stored.properties != expected.properties {
                return Err(conflict(key));
            }
        }
        let mut vertex_changes = Vec::new();
        for (vertex_id, delta) in vertices {
            let key = keys::vertex(cell_id, *vertex_id);
            let previous = match read_txn_remote(&txn, &key).await? {
                Some(value) => decode_vertex_metadata(&key, &value)?,
                None => VertexMetadata::default(),
            };
            let mut next = previous.clone();
            delta.apply(&mut next);
            if next != previous {
                validate_vertex_metadata(&next)?;
                vertex_changes.push((*vertex_id, previous, next));
            }
        }
        let current_epoch = txn.seqnum();
        let mut edge_changes = Vec::new();
        let mut record_changes = Vec::new();
        for (target, delta) in relationships {
            let (edge_type, src, dst) = (target.edge_type.as_str(), target.src, target.dst);
            match target.relationship_id {
                Some(relationship_id) => {
                    let key = keys::relationship(cell_id, edge_type, src, dst, relationship_id);
                    let Some(value) = read_txn_remote(&txn, &key).await? else {
                        return Err(GraphError::UnsupportedQuery {
                            dialect: "GraphQuery",
                            feature: "cannot set metadata for a missing relationship".to_string(),
                        });
                    };
                    let mut record = decode_relationship_record(&key, &value)?;
                    let previous = record.metadata.clone();
                    delta.apply(&mut record.metadata.properties);
                    if record.metadata != previous {
                        validate_edge_metadata(&record.metadata)?;
                        record_changes.push((key, record, previous));
                    }
                }
                None => {
                    if edge_epoch_at_txn(&txn, cell_id, edge_type, src, dst, current_epoch)
                        .await?
                        .is_none()
                    {
                        return Err(GraphError::UnsupportedQuery {
                            dialect: "GraphQuery",
                            feature: "cannot set metadata for a missing edge".to_string(),
                        });
                    }
                    let key = keys::edge_metadata(cell_id, edge_type, src, dst);
                    let previous = match read_txn_remote(&txn, &key).await? {
                        Some(value) => decode_edge_metadata(&key, &value)?,
                        None => EdgeMetadata::default(),
                    };
                    let mut next = previous.clone();
                    delta.apply(&mut next.properties);
                    if next != previous {
                        validate_edge_metadata(&next)?;
                        edge_changes.push((target, previous, next));
                    }
                }
            }
        }
        let changes = StatementMetadataChanges {
            vertices: vertex_changes.len() as u64,
            relationships: (edge_changes.len() + record_changes.len()) as u64,
        };
        // Properties count as the statement assigned them (`properties_set`,
        // Neo4j's rule: every assignment, changed or not), not as they
        // differ; labels as they change.
        crate::core::state::count_write(|counters| {
            counters.properties_set += properties_set;
            for (_, previous, next) in &vertex_changes {
                counters.labels_added += next.labels.difference(&previous.labels).count() as u64;
                counters.labels_removed += previous.labels.difference(&next.labels).count() as u64;
            }
        });
        if changes == StatementMetadataChanges::default() {
            // Nothing to write: the assignments still count.
            crate::core::state::commit_counted_attempt();
            return Ok(changes);
        }
        if !vertex_changes.is_empty() || !edge_changes.is_empty() {
            let epoch = next_epoch_txn(&txn, cell_id).await?;
            for (vertex_id, previous, next) in &vertex_changes {
                write_vertex_metadata_txn(&txn, cell_id, *vertex_id, previous, next, epoch).await?;
            }
            for (target, previous, next) in &edge_changes {
                apply_edge_metadata_update_txn(
                    &txn,
                    EdgeMetadataTarget {
                        cell_id,
                        edge_type: &target.edge_type,
                        src: target.src,
                        dst: target.dst,
                    },
                    previous,
                    next,
                    epoch,
                )
                .await?;
            }
        }
        for (key, record, previous) in &record_changes {
            txn.counted_put(
                key.as_bytes(),
                encode_relationship_record(record).as_slice(),
            )?;
            delete_relationship_property_indexes_txn(&txn, record, previous)?;
            put_relationship_property_indexes_txn(&txn, record).await?;
        }
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(changes)
    }

    /// Backfill the per-label counts from the label index, once per cell.
    ///
    /// Counters are maintained by every transaction that changes labels, but
    /// a cell written before they existed starts with them short, so they are
    /// trusted only once this has set `vertex_label_counts_ready`. It holds
    /// the cell's write guard and scans inside its transaction, so no write
    /// lands between the scan and the counters it writes.
    #[cfg(feature = "opencypher")]
    pub(crate) async fn ensure_vertex_label_counts(&self, cell_id: &str) -> Result<()> {
        validate_component("cell_id", cell_id)?;
        self.ensure_write_authority(cell_id, "ensure_vertex_label_counts")?;
        let _permit = self
            .acquire_graph_write_permit("ensure_vertex_label_counts")
            .await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        let lock = self
            .acquire_local_write_guard(cell_id, "ensure_vertex_label_counts")
            .await?;
        let result = self.ensure_vertex_label_counts_txn_locked(cell_id).await;
        finish_local_write(lock, result).await
    }

    #[cfg(feature = "opencypher")]
    async fn ensure_vertex_label_counts_txn_locked(&self, cell_id: &str) -> Result<()> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "ensure_vertex_label_counts")
            .await?;
        let ready = keys::vertex_label_counts_ready(cell_id);
        if read_txn_remote(&txn, &ready).await?.is_some() {
            return Ok(());
        }
        let prefix = keys::vertex_label_cell_prefix(cell_id);
        let mut counts = BTreeMap::<String, u64>::new();
        let mut labels = txn.scan_prefix(prefix.as_bytes(), ..).await?;
        while let Some(kv) = labels.next().await? {
            let key = String::from_utf8_lossy(&kv.key);
            if let Some((label, _)) = key[prefix.len()..].rsplit_once('/') {
                *counts
                    .entry(crate::codec::name_from_component(label)?.into_owned())
                    .or_default() += 1;
            }
        }
        let mut stale = Vec::new();
        let mut counters = txn
            .scan_prefix(keys::vertex_label_count_prefix(cell_id).as_bytes(), ..)
            .await?;
        while let Some(kv) = counters.next().await? {
            stale.push(kv.key);
        }
        for key in stale {
            txn.counted_delete(&key)?;
        }
        for (label, count) in counts {
            txn.counted_put(
                keys::vertex_label_count(cell_id, &label).as_bytes(),
                encode_u64(count).as_slice(),
            )?;
        }
        txn.counted_put(ready.as_bytes(), encode_u64(1).as_slice())?;
        commit_txn_strict(txn, self.await_durable_writes).await
    }

    async fn merge_vertex_metadata_batch_txn_locked(
        &self,
        cell_id: &str,
        updates: Vec<(VertexId, VertexMetadata)>,
        merge_policy: Option<&QueryBatchMergePolicy>,
        conditional: &BTreeMap<VertexId, (VertexMetadata, VertexMetadata)>,
        integer_ids_pinned: bool,
    ) -> Result<usize> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "merge_vertex_metadata_batch")
            .instrument(tracing::info_span!("write.fence_validate", hydradb.cell_id = %cell_id))
            .await?;
        if integer_ids_pinned {
            self.ensure_integer_ids_pinned_txn(&txn, cell_id).await?;
        }
        let mut changed = Vec::new();
        let mut bare = Vec::new();
        for (vertex_id, mut patch) in updates {
            let vertex_key = keys::vertex(cell_id, vertex_id);
            let (previous, existed) = match read_txn_remote(&txn, &vertex_key).await? {
                Some(value) => (decode_vertex_metadata(&vertex_key, &value)?, true),
                None => (VertexMetadata::default(), false),
            };
            if existed {
                if let Some(policy) = merge_policy {
                    let Some(properties) = guarded_metadata_patch(
                        &previous.properties,
                        patch.properties,
                        policy,
                        &vertex_key,
                    )?
                    else {
                        continue;
                    };
                    patch.properties = properties;
                }
            }
            let mut merged = previous.clone();
            merged.labels.extend(patch.labels);
            merged.properties.extend(patch.properties);
            if let Some((on_create, on_match)) = conditional.get(&vertex_id) {
                let extra = if existed { on_match } else { on_create };
                merged.labels.extend(extra.labels.iter().cloned());
                merged
                    .properties
                    .extend(extra.properties.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            if !existed {
                crate::core::state::count_write(|counters| {
                    counters.nodes_created += 1;
                    // The `id` a client batch names it by (`MERGE (n {id: …})`).
                    counters.properties_set += u64::from(integer_ids_pinned);
                });
            }
            if previous != merged {
                changed.push((vertex_id, previous, merged));
            } else if !existed {
                // `CREATE ({id: 1})`: a node with nothing on it still exists.
                // Its record is empty, which the metadata update reads as a
                // delete, so it is written as it is.
                bare.push(vertex_id);
            }
        }
        if changed.is_empty() && bare.is_empty() {
            return Ok(0);
        }
        let epoch = next_epoch_txn(&txn, cell_id).await?;
        for (vertex_id, previous, metadata) in &changed {
            apply_vertex_metadata_update_txn(&txn, cell_id, *vertex_id, previous, metadata, epoch)
                .await?;
        }
        for vertex_id in &bare {
            txn.counted_put(
                keys::vertex(cell_id, *vertex_id).as_bytes(),
                encode_vertex_metadata(&VertexMetadata::default()),
            )?;
        }
        let changed_count = changed.len() + bare.len();
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(changed_count)
    }

    async fn import_vertex_metadata_batch_txn(
        &self,
        cell_id: &str,
        updates: Vec<(VertexId, VertexMetadata)>,
    ) -> Result<usize> {
        let lock = self
            .acquire_local_write_guard(cell_id, "import_vertex_metadata_batch")
            .await?;
        let result = self
            .import_vertex_metadata_batch_txn_locked(cell_id, updates)
            .await;
        finish_local_write(lock, result).await
    }

    async fn import_vertex_metadata_batch_txn_locked(
        &self,
        cell_id: &str,
        updates: Vec<(VertexId, VertexMetadata)>,
    ) -> Result<usize> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "import_vertex_metadata_batch")
            .await?;
        let mut changed = Vec::new();
        for (vertex_id, metadata) in updates {
            let vertex_key = keys::vertex(cell_id, vertex_id);
            let previous = match read_txn_remote(&txn, &vertex_key).await? {
                Some(value) => decode_vertex_metadata(&vertex_key, &value)?,
                None => VertexMetadata::default(),
            };
            if previous == metadata {
                continue;
            }
            if previous != VertexMetadata::default() {
                return Err(GraphError::CorruptValue {
                    key: vertex_key,
                    reason: format!(
                        "vertex {vertex_id} already has different metadata during import"
                    ),
                });
            }
            changed.push((vertex_id, previous, metadata));
        }
        if changed.is_empty() {
            return Ok(0);
        }
        let epoch = next_epoch_txn(&txn, cell_id).await?;
        for (vertex_id, previous, metadata) in &changed {
            apply_vertex_metadata_update_txn(&txn, cell_id, *vertex_id, previous, metadata, epoch)
                .await?;
        }
        let changed_count = changed.len();
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(changed_count)
    }

    pub async fn delete_vertex(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        idempotency_key: &str,
    ) -> Result<VertexDeleteResult> {
        self.delete_vertex_with_options(cell_id, vertex_id, idempotency_key, false, false)
            .await
    }

    pub async fn detach_delete_vertex(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        idempotency_key: &str,
    ) -> Result<VertexDeleteResult> {
        self.delete_vertex_with_options(cell_id, vertex_id, idempotency_key, true, false)
            .await
    }

    /// `delete_vertex` / `detach_delete_vertex` of a vertex a client `UNWIND`
    /// batch may name by its Cypher integer `id` (`ensure_integer_ids_pinned_txn`).
    #[cfg(feature = "opencypher")]
    pub(crate) async fn delete_vertex_named(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        idempotency_key: &str,
        detach: bool,
        integer_ids_pinned: bool,
    ) -> Result<VertexDeleteResult> {
        self.delete_vertex_with_options(
            cell_id,
            vertex_id,
            idempotency_key,
            detach,
            integer_ids_pinned,
        )
        .await
    }

    async fn delete_vertex_with_options(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        idempotency_key: &str,
        detach: bool,
        integer_ids_pinned: bool,
    ) -> Result<VertexDeleteResult> {
        validate_component("cell_id", cell_id)?;
        validate_component("idempotency_key", idempotency_key)?;
        let operation = if detach {
            "detach_delete_vertex"
        } else {
            "delete_vertex"
        };
        self.ensure_write_authority(cell_id, operation)?;

        let span = write_txn_span(cell_id, None);
        async {
            let mut retries = WriteRetryCount::new();
            let _permit = self
                .acquire_graph_write_permit(operation)
                .instrument(tracing::info_span!("shard.write_permit", hydradb.cell_id = %cell_id))
                .await?;
            let _writer = self
                .lock_writer_lane(cell_id)
                .instrument(tracing::info_span!("shard.writer_lane", hydradb.cell_id = %cell_id))
                .await;
            for attempt in 0..GRAPH_TXN_MAX_RETRIES {
                let lock = self.acquire_local_write_guard(cell_id, operation).await?;
                let result = self
                    .delete_vertex_txn_locked(
                        cell_id,
                        vertex_id,
                        idempotency_key,
                        detach,
                        operation,
                        &lock,
                        integer_ids_pinned,
                    )
                    .await;
                match finish_local_write(lock, result).await {
                    Err(err)
                        if is_retryable_write_conflict(&err)
                            && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                    {
                        self.operation_metrics
                            .write_retries
                            .fetch_add(1, Ordering::Relaxed);
                        retries.note_retry();
                        tokio::task::yield_now().await;
                    }
                    Ok(result) => {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::Span::current().record("hydradb.commit_epoch", result.epoch);
                        return Ok(result);
                    }
                    result => return result.inspect_err(record_error_class),
                }
            }
            Err(GraphError::RetryExhausted {
                operation: "graph transaction",
                attempts: GRAPH_TXN_MAX_RETRIES,
            })
            .inspect_err(record_error_class)
        }
        .instrument(span)
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn delete_vertex_txn_locked(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        idempotency_key: &str,
        detach: bool,
        operation: &'static str,
        lock: &LocalWriteGuard,
        integer_ids_pinned: bool,
    ) -> Result<VertexDeleteResult> {
        let idem_key = keys::idempotency(cell_id, "vertex-delete", idempotency_key);
        let txn = self.db.begin_txn().await?;
        if integer_ids_pinned {
            self.ensure_integer_ids_pinned_txn(&txn, cell_id).await?;
        }
        self.validate_write_fence_txn(&txn, cell_id, operation)
            .instrument(tracing::info_span!("write.fence_validate", hydradb.cell_id = %cell_id))
            .await?;
        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_vertex_delete_idempotency(
                &idem_key,
                cell_id,
                vertex_id,
                idempotency_key,
                &value,
            );
        }
        let read_epoch = txn.seqnum();
        drop(txn);

        let incident_edges = self
            .incident_edges_for_vertex_at(cell_id, vertex_id, read_epoch, lock)
            .await?;
        if !detach && !incident_edges.is_empty() {
            return Err(GraphError::UnsupportedQuery {
                dialect: "Graph",
                feature: format!(
                    "Cannot delete node<{vertex_id}>, because it still has relationships \
                     ({}). To delete this node, you must first delete its relationships, or \
                     use DETACH DELETE (ConstraintValidationFailed)",
                    incident_edges.len()
                ),
            });
        }

        let mut incident_edges_deleted = 0_u64;
        let mut relationships_deleted = 0_u64;
        if detach && !incident_edges.is_empty() {
            // A chunk of edges per transaction, not one transaction per
            // relationship: a commit waits for the WAL, so a dense vertex's
            // delete took one durable write per relationship (LinkBench's
            // deletenode p95 169 ms). Each edge keeps its own idempotency key,
            // so a retried delete finds the edges an earlier attempt removed.
            let mutations: Vec<EdgeMutation> = incident_edges
                .iter()
                .map(|edge| EdgeMutation {
                    cell_id: cell_id.to_string(),
                    edge_type: edge.edge_type.clone(),
                    src: edge.src,
                    dst: edge.dst,
                    idempotency_key: format!(
                        "{idempotency_key}.detach-edge.{}.{}.{}",
                        crate::codec::name_component(&edge.edge_type),
                        edge.src,
                        edge.dst
                    ),
                })
                .collect();
            for chunk in mutations.chunks(self.limits.max_bulk_import_edges.max(1)) {
                lock.renew().await?;
                // Deleting a structural edge deletes its relationships, and
                // the batch counts them as it goes: a count-only pre-pass
                // opened one more scan per edge (a degree-10k DETACH DELETE
                // went from 316 ms to 800 ms once edges carried records).
                let (batch, chunk_relationships) = self
                    .delete_edge_mutations_batch_txn_locked(cell_id, chunk, false)
                    .await?;
                relationships_deleted = relationships_deleted.saturating_add(chunk_relationships);
                incident_edges_deleted = incident_edges_deleted.saturating_add(batch.deleted);
            }
        }

        self.delete_vertex_metadata_txn_locked(
            cell_id,
            vertex_id,
            idempotency_key,
            operation,
            incident_edges_deleted,
            relationships_deleted,
        )
        .await
    }

    async fn delete_vertex_metadata_txn_locked(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        idempotency_key: &str,
        operation: &'static str,
        incident_edges_deleted: u64,
        relationships_deleted: u64,
    ) -> Result<VertexDeleteResult> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, operation)
            .instrument(tracing::info_span!("write.fence_validate", hydradb.cell_id = %cell_id))
            .await?;
        let idem_key = keys::idempotency(cell_id, "vertex-delete", idempotency_key);
        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_vertex_delete_idempotency(
                &idem_key,
                cell_id,
                vertex_id,
                idempotency_key,
                &value,
            );
        }

        let current_epoch = txn.seqnum();
        let vertex_key = keys::vertex(cell_id, vertex_id);
        let record = read_txn_remote(&txn, &vertex_key).await?;
        let previous = match &record {
            Some(value) => decode_vertex_metadata(&vertex_key, value)?,
            None => VertexMetadata::default(),
        };
        let (epoch, vertex_deleted) = if record.is_none() {
            (current_epoch, false)
        } else if previous.labels.is_empty() && previous.properties.is_empty() {
            // A node with nothing on it is still a node (`MERGE (n {id: 3})`):
            // its record goes too, or `MATCH (n {id: 3})` found it after the
            // DELETE.
            let epoch = current_epoch
                .checked_add(1)
                .ok_or_else(|| GraphError::CorruptValue {
                    key: "storage_sequence".to_string(),
                    reason: "epoch overflow during vertex delete".to_string(),
                })?;
            txn.counted_delete(vertex_key.as_bytes())?;
            (epoch, true)
        } else {
            let epoch = current_epoch
                .checked_add(1)
                .ok_or_else(|| GraphError::CorruptValue {
                    key: "storage_sequence".to_string(),
                    reason: "epoch overflow during vertex delete".to_string(),
                })?;
            write_vertex_metadata_txn(
                &txn,
                cell_id,
                vertex_id,
                &previous,
                &VertexMetadata::default(),
                epoch,
            )
            .await?;
            (epoch, true)
        };
        if vertex_deleted {
            crate::core::state::count_write(|counters| counters.nodes_deleted += 1);
            #[cfg(feature = "opencypher")]
            self.note_shared_id_node_deleted(cell_id, vertex_id, &previous);
        }

        let result = VertexDeleteResult {
            epoch,
            vertex_deleted,
            incident_edges_deleted,
            relationships_deleted,
        };
        txn.counted_put_with_options(
            idem_key.as_bytes(),
            encode_vertex_delete_idempotency(cell_id, vertex_id, &result),
            &crate::codec::idempotency_put_options(),
        )?;
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(result)
    }

    async fn incident_edges_for_vertex_at(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        read_epoch: StorageSequence,
        lock: &LocalWriteGuard,
    ) -> Result<BTreeSet<IncidentEdge>> {
        let mut edges = BTreeSet::new();
        let mut scanned = 0_u64;

        // With the reverse index every out-edge and relationship write also
        // writes `e/in`, so the vertex's own keys under each type name all its
        // edges: O(types + degree). Scanning the cell's every edge and
        // relationship made a delete O(|E|) and refused it past
        // `max_query_scan_edges`. Packed segments are written only under the
        // outbound-only policy; their (then empty) family is still checked.
        if self.writes_reverse_index() {
            // Listing the types skips over the tombstones of every edge
            // deleted so far at the front of each family: once per vertex,
            // `MATCH (n) DETACH DELETE n` over 50k nodes was quadratic (over
            // ten minutes). Inside a delete transaction holding the store's
            // lock (`DELETE_RUN_EDGE_TYPES`), no writer can add a type, and
            // deletes only remove them, so one listing serves the run.
            let cached = DELETE_RUN_EDGE_TYPES
                .try_with(|types| {
                    types
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .clone()
                })
                .ok();
            let types = match cached {
                Some(Some(types)) => types,
                cached => {
                    let mut types = self
                        .distinct_key_components(&format!("cell/{cell_id}/e/out/"))
                        .await?;
                    types.extend(
                        self.distinct_key_components(&format!("cell/{cell_id}/e/in/"))
                            .await?,
                    );
                    if cached.is_some() {
                        let _ = DELETE_RUN_EDGE_TYPES.try_with(|slot| {
                            *slot
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                                Some(types.clone());
                        });
                    }
                    types
                }
            };
            for edge_type in &types {
                for prefix in [
                    keys::out_prefix(cell_id, edge_type, vertex_id),
                    keys::in_prefix(cell_id, edge_type, vertex_id),
                ] {
                    let mut iter = self.scan_remote_prefix(&prefix).await?;
                    while let Some(kv) = iter.next().await? {
                        scanned = scanned.saturating_add(1);
                        renew_vertex_delete_lock_after_items(lock, scanned).await?;
                        ensure_limit(
                            "delete_vertex_scan_edges",
                            scanned,
                            self.limits.max_query_scan_edges,
                        )?;
                        let key = String::from_utf8_lossy(&kv.key).into_owned();
                        let record = parse_edge_record_key(&key)?;
                        edges.insert(IncidentEdge {
                            edge_type: record.edge_type,
                            src: record.src,
                            dst: record.dst,
                        });
                    }
                }
            }
            self.scan_incident_segment_edges(
                cell_id, vertex_id, read_epoch, lock, &mut edges, scanned,
            )
            .await?;
            ensure_limit(
                "delete_vertex_incident_edges",
                edges.len() as u64,
                self.limits.max_query_intermediate_rows as u64,
            )?;
            return Ok(edges);
        }

        let mut out_iter = self
            .scan_remote_prefix(&keys::out_edge_cell_prefix(cell_id))
            .await?;
        while let Some(kv) = out_iter.next().await? {
            scanned = scanned.saturating_add(1);
            renew_vertex_delete_lock_after_items(lock, scanned).await?;
            ensure_limit(
                "delete_vertex_scan_edges",
                scanned,
                self.limits.max_query_scan_edges,
            )?;
            let key = String::from_utf8_lossy(&kv.key).into_owned();
            let record = parse_edge_record_key(&key)?;
            if record.src == vertex_id || record.dst == vertex_id {
                edges.insert(IncidentEdge {
                    edge_type: record.edge_type,
                    src: record.src,
                    dst: record.dst,
                });
            }
        }

        let mut relationship_iter = self
            .scan_remote_prefix(&keys::relationship_cell_prefix(cell_id))
            .await?;
        while let Some(kv) = relationship_iter.next().await? {
            scanned = scanned.saturating_add(1);
            renew_vertex_delete_lock_after_items(lock, scanned).await?;
            ensure_limit(
                "delete_vertex_scan_relationships",
                scanned,
                self.limits.max_query_scan_edges,
            )?;
            let key = String::from_utf8_lossy(&kv.key).into_owned();
            let record = decode_relationship_record(&key, &kv.value)?;
            if record.src == vertex_id || record.dst == vertex_id {
                edges.insert(IncidentEdge {
                    edge_type: record.edge_type,
                    src: record.src,
                    dst: record.dst,
                });
            }
        }

        self.scan_incident_segment_edges(cell_id, vertex_id, read_epoch, lock, &mut edges, scanned)
            .await?;

        ensure_limit(
            "delete_vertex_incident_edges",
            edges.len() as u64,
            self.limits.max_query_intermediate_rows as u64,
        )?;
        Ok(edges)
    }

    /// Edges packed into out-adjacency segments that touch `vertex_id`.
    // ponytail: scans every segment of the cell, since segments carry no reverse
    // keys (outbound-only policy); a per-destination index would make it O(degree).
    async fn scan_incident_segment_edges(
        &self,
        cell_id: &str,
        vertex_id: VertexId,
        read_epoch: StorageSequence,
        lock: &LocalWriteGuard,
        edges: &mut BTreeSet<IncidentEdge>,
        mut scanned: u64,
    ) -> Result<()> {
        let mut segment_iter = self
            .scan_remote_prefix(&keys::out_segment_cell_prefix(cell_id))
            .await?;
        while let Some(kv) = segment_iter.next().await? {
            scanned = scanned.saturating_add(1);
            renew_vertex_delete_lock_after_items(lock, scanned).await?;
            ensure_limit(
                "delete_vertex_scan_segments",
                scanned,
                self.limits.max_query_scan_edges,
            )?;
            let key = String::from_utf8_lossy(&kv.key).into_owned();
            let segment = decode_out_edge_segment(&key, &kv.value)?;
            if segment.storage_sequence > read_epoch {
                continue;
            }
            for dst in segment.destinations {
                if segment.src != vertex_id && dst != vertex_id {
                    continue;
                }
                let tombstone_key =
                    keys::out_segment_tombstone(cell_id, &segment.edge_type, segment.src, dst);
                let tombstone_epoch = match self.read_remote(&tombstone_key).await? {
                    Some(value) => Some(decode_u64(&tombstone_key, &value)?),
                    None => None,
                };
                if segment_edge_visible(segment.storage_sequence, tombstone_epoch) {
                    edges.insert(IncidentEdge {
                        edge_type: segment.edge_type.clone(),
                        src: segment.src,
                        dst,
                    });
                }
            }
        }

        Ok(())
    }

    pub async fn drop_cell(
        &self,
        cell_id: &str,
        idempotency_key: &str,
    ) -> Result<GraphCellDropResult> {
        validate_component("cell_id", cell_id)?;
        validate_component("idempotency_key", idempotency_key)?;
        self.ensure_write_authority(cell_id, "drop_cell")?;

        let _permit = self.acquire_graph_write_permit("drop_cell").await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            let lock = self.acquire_local_write_guard(cell_id, "drop_cell").await?;
            let result = self.drop_cell_locked(cell_id, idempotency_key, &lock).await;
            match finish_local_write(lock, result).await {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(result) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(result);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    async fn drop_cell_locked(
        &self,
        cell_id: &str,
        idempotency_key: &str,
        lock: &LocalWriteGuard,
    ) -> Result<GraphCellDropResult> {
        let idem_key = keys::cell_drop_idempotency(cell_id, idempotency_key);
        let marker_key = keys::cell_drop_marker(cell_id);
        let pending_marker_key = keys::cell_drop_pending_marker(cell_id);
        let txn = self.db.begin_txn().await?;
        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_cell_drop_idempotency(&idem_key, cell_id, idempotency_key, &value);
        }
        if let Some(value) = read_txn_remote(&txn, &marker_key).await? {
            let result = GraphCellDropResult {
                marker_epoch: decode_u64(&marker_key, &value)?,
                deleted_keys: 0,
                batches: 0,
                already_dropped: true,
            };
            txn.counted_put(
                idem_key.as_bytes(),
                encode_cell_drop_idempotency(cell_id, idempotency_key, &result),
            )?;
            commit_txn_strict(txn, self.await_durable_writes).await?;
            return Ok(result);
        }
        self.validate_write_fence_txn(&txn, cell_id, "drop_cell")
            .await?;
        let marker_epoch = match read_txn_remote(&txn, &pending_marker_key).await? {
            Some(value) => decode_u64(&pending_marker_key, &value)?,
            None => {
                let epoch = txn.seqnum().saturating_add(1);
                txn.counted_put(pending_marker_key.as_bytes(), encode_u64(epoch))?;
                epoch
            }
        };
        commit_txn_strict(txn, self.await_durable_writes).await?;

        let mut deleted_keys = 0_u64;
        let mut batches = 0_u64;
        let mut pending = Vec::new();
        let mut iter = self.scan_remote_prefix(&keys::cell_prefix(cell_id)).await?;
        while let Some(kv) = iter.next().await? {
            let key = String::from_utf8_lossy(&kv.key).into_owned();
            if key == pending_marker_key {
                continue;
            }
            pending.push(key);
            if pending.len() >= GRAPH_MAINTENANCE_BATCH_KEYS {
                lock.renew().await?;
                let deleted = self.flush_drop_cell_batch(cell_id, &mut pending).await?;
                lock.renew().await?;
                deleted_keys = deleted_keys.saturating_add(deleted);
                batches = batches.saturating_add(1);
            }
        }
        if !pending.is_empty() {
            lock.renew().await?;
            let deleted = self.flush_drop_cell_batch(cell_id, &mut pending).await?;
            lock.renew().await?;
            deleted_keys = deleted_keys.saturating_add(deleted);
            batches = batches.saturating_add(1);
        }

        let result = GraphCellDropResult {
            marker_epoch,
            deleted_keys,
            batches,
            already_dropped: false,
        };
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "drop_cell")
            .await?;
        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_cell_drop_idempotency(&idem_key, cell_id, idempotency_key, &value);
        }
        txn.counted_put(marker_key.as_bytes(), encode_u64(marker_epoch))?;
        txn.counted_delete(pending_marker_key.as_bytes())?;
        txn.counted_put(
            idem_key.as_bytes(),
            encode_cell_drop_idempotency(cell_id, idempotency_key, &result),
        )?;
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(result)
    }

    async fn flush_drop_cell_batch(
        &self,
        cell_id: &str,
        keys_to_delete: &mut Vec<String>,
    ) -> Result<u64> {
        if keys_to_delete.is_empty() {
            return Ok(0);
        }
        let keys = std::mem::take(keys_to_delete);
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "drop_cell")
            .await?;
        for key in &keys {
            txn.counted_delete(key.as_bytes())?;
        }
        let deleted = keys.len() as u64;
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(deleted)
    }

    pub async fn set_edge_metadata(
        &self,
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dst: VertexId,
        metadata: EdgeMetadata,
    ) -> Result<bool> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        validate_edge_metadata(&metadata)?;
        self.ensure_write_authority(cell_id, "set_edge_metadata")?;
        let _permit = self
            .acquire_graph_write_permit("set_edge_metadata")
            .instrument(tracing::info_span!("shard.write_permit", hydradb.cell_id = %cell_id))
            .await?;
        let _writer = self
            .lock_writer_lane(cell_id)
            .instrument(tracing::info_span!("shard.writer_lane", hydradb.cell_id = %cell_id))
            .await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .set_edge_metadata_txn(cell_id, edge_type, src, dst, metadata.clone())
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(result) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(result);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    pub async fn set_edge_metadata_batch(
        &self,
        cell_id: &str,
        edge_type: &str,
        updates: impl IntoIterator<Item = (VertexId, VertexId, EdgeMetadata)>,
    ) -> Result<usize> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        self.ensure_write_authority(cell_id, "set_edge_metadata_batch")?;
        let updates = coalesce_edge_metadata_updates(updates)?;
        if updates.is_empty() {
            return Ok(0);
        }
        ensure_limit(
            "set_edge_metadata_batch",
            updates.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        let _permit = self
            .acquire_graph_write_permit("set_edge_metadata_batch")
            .await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .set_edge_metadata_batch_txn(cell_id, edge_type, updates.clone())
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(changed) => {
                    if changed > 0 {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    return Ok(changed);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    pub async fn import_relationships_batch(
        &self,
        cell_id: &str,
        edge_type: &str,
        relationships: impl IntoIterator<Item = RelationshipMutation>,
        idempotency_key: &str,
    ) -> Result<RelationshipImportResult> {
        self.import_relationships_batch_with_endpoint_labels(
            cell_id,
            edge_type,
            relationships.into_iter().collect(),
            idempotency_key,
            RelationshipImportOptions {
                endpoint_labels: None,
                create_always: false,
                update_existing_metadata: false,
                merge_policy: None,
                operation: "import_relationships_batch",
                endpoints_exist: false,
                integer_ids_pinned: false,
            },
        )
        .await
    }

    /// Creates every relationship in one transaction, each with a fresh id —
    /// Cypher `CREATE` semantics for a batch of matched endpoint pairs.
    #[cfg(feature = "opencypher")]
    pub(crate) async fn create_relationships_batch(
        &self,
        cell_id: &str,
        edge_type: &str,
        relationships: impl IntoIterator<Item = RelationshipMutation>,
        idempotency_key: &str,
    ) -> Result<RelationshipImportResult> {
        self.import_relationships_batch_with_endpoint_labels(
            cell_id,
            edge_type,
            relationships.into_iter().collect(),
            idempotency_key,
            RelationshipImportOptions {
                endpoint_labels: None,
                create_always: true,
                update_existing_metadata: false,
                merge_policy: None,
                operation: "create_relationships_batch",
                endpoints_exist: false,
                integer_ids_pinned: false,
            },
        )
        .await
    }

    /// `create_relationships_batch` between endpoints a statement matched:
    /// they are vertices already.
    #[cfg(feature = "opencypher")]
    pub(crate) async fn create_relationships_between_bound_vertices(
        &self,
        cell_id: &str,
        edge_type: &str,
        relationships: impl IntoIterator<Item = RelationshipMutation>,
        idempotency_key: &str,
    ) -> Result<RelationshipImportResult> {
        self.import_relationships_batch_with_endpoint_labels(
            cell_id,
            edge_type,
            relationships.into_iter().collect(),
            idempotency_key,
            RelationshipImportOptions {
                endpoint_labels: None,
                create_always: true,
                update_existing_metadata: false,
                merge_policy: None,
                operation: "create_relationships_batch",
                endpoints_exist: true,
                integer_ids_pinned: false,
            },
        )
        .await
    }

    #[cfg(feature = "opencypher")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn create_relationships_batch_between_labeled_vertices(
        &self,
        cell_id: &str,
        edge_type: &str,
        relationships: impl IntoIterator<Item = RelationshipMutation>,
        idempotency_key: &str,
        source_label: &str,
        destination_label: &str,
        integer_ids_pinned: bool,
    ) -> Result<RelationshipImportResult> {
        validate_component("source_label", source_label)?;
        validate_component("destination_label", destination_label)?;
        self.import_relationships_batch_with_endpoint_labels(
            cell_id,
            edge_type,
            relationships.into_iter().collect(),
            idempotency_key,
            RelationshipImportOptions {
                endpoint_labels: Some((source_label, destination_label)),
                create_always: true,
                update_existing_metadata: false,
                merge_policy: None,
                operation: "create_relationships_batch_between_labeled_vertices",
                endpoints_exist: true,
                integer_ids_pinned,
            },
        )
        .await
    }

    #[cfg(feature = "opencypher")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn merge_relationships_batch_between_labeled_vertices(
        &self,
        cell_id: &str,
        edge_type: &str,
        relationships: impl IntoIterator<Item = RelationshipMutation>,
        idempotency_key: &str,
        endpoint_labels: (&str, &str),
        merge_policy: Option<&QueryBatchMergePolicy>,
        integer_ids_pinned: bool,
    ) -> Result<RelationshipImportResult> {
        let (source_label, destination_label) = endpoint_labels;
        validate_component("source_label", source_label)?;
        validate_component("destination_label", destination_label)?;
        self.import_relationships_batch_with_endpoint_labels(
            cell_id,
            edge_type,
            relationships.into_iter().collect(),
            idempotency_key,
            RelationshipImportOptions {
                endpoint_labels: Some((source_label, destination_label)),
                create_always: false,
                update_existing_metadata: true,
                merge_policy,
                operation: "merge_relationships_batch_between_labeled_vertices",
                endpoints_exist: true,
                integer_ids_pinned,
            },
        )
        .await
    }

    async fn import_relationships_batch_with_endpoint_labels(
        &self,
        cell_id: &str,
        edge_type: &str,
        relationships: Vec<RelationshipMutation>,
        idempotency_key: &str,
        options: RelationshipImportOptions<'_>,
    ) -> Result<RelationshipImportResult> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        validate_component("idempotency_key", idempotency_key)?;
        if let Some(policy) = options.merge_policy {
            policy.validate()?;
        }
        self.ensure_write_authority(cell_id, options.operation)?;

        let mut relationships = if options.create_always {
            validate_relationship_creates(cell_id, edge_type, relationships)?
        } else {
            coalesce_relationship_imports(cell_id, edge_type, relationships)?
        };
        if relationships.is_empty() {
            let epoch = self.current_epoch(cell_id).await?;
            return Ok(RelationshipImportResult {
                start_epoch: epoch,
                end_epoch: epoch,
                relationships_inserted: 0,
                relationships_already_existed: 0,
                structural_edges_inserted: 0,
                structural_edges_already_existed: 0,
                relationship_ids: Vec::new(),
            });
        }
        ensure_limit(
            "import_relationships_batch",
            relationships.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        relationships.sort_by_key(|relationship| {
            (
                relationship.relationship_id,
                relationship.src,
                relationship.dst,
                relationship.edge_type.clone(),
            )
        });
        let fingerprint = relationship_import_fingerprint(cell_id, edge_type, &relationships);

        let span = write_txn_span(cell_id, Some(edge_type));
        async {
            let mut retries = WriteRetryCount::new();
            let _permit = self.acquire_graph_write_permit(options.operation).await?;
            let _writer = self.lock_writer_lane(cell_id).await;
            for attempt in 0..GRAPH_TXN_MAX_RETRIES {
                match self
                    .import_relationships_batch_txn(
                        cell_id,
                        edge_type,
                        &relationships,
                        idempotency_key,
                        fingerprint,
                        options,
                    )
                    .await
                {
                    Err(err)
                        if is_retryable_write_conflict(&err)
                            && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                    {
                        self.operation_metrics
                            .write_retries
                            .fetch_add(1, Ordering::Relaxed);
                        retries.note_retry();
                        tokio::task::yield_now().await;
                    }
                    Ok(result) => {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::Span::current().record("hydradb.commit_epoch", result.end_epoch);
                        return Ok(result);
                    }
                    result => return result.inspect_err(record_error_class),
                }
            }
            Err(GraphError::RetryExhausted {
                operation: "graph transaction",
                attempts: GRAPH_TXN_MAX_RETRIES,
            })
            .inspect_err(record_error_class)
        }
        .instrument(span)
        .await
    }

    async fn set_edge_metadata_txn(
        &self,
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dst: VertexId,
        metadata: EdgeMetadata,
    ) -> Result<bool> {
        let lock = self
            .acquire_local_write_guard(cell_id, "set_edge_metadata")
            .await?;
        let result = self
            .set_edge_metadata_txn_locked(cell_id, edge_type, src, dst, metadata)
            .await;
        finish_local_write(lock, result).await
    }

    async fn set_edge_metadata_txn_locked(
        &self,
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dst: VertexId,
        metadata: EdgeMetadata,
    ) -> Result<bool> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "set_edge_metadata")
            .instrument(tracing::info_span!("write.fence_validate", hydradb.cell_id = %cell_id))
            .await?;
        let current_epoch = txn.seqnum();
        if edge_epoch_at_txn(&txn, cell_id, edge_type, src, dst, current_epoch)
            .await?
            .is_none()
        {
            return Err(GraphError::UnsupportedQuery {
                dialect: "GraphQuery",
                feature: "cannot set metadata for a missing edge".to_string(),
            });
        }
        let edge_metadata_key = keys::edge_metadata(cell_id, edge_type, src, dst);
        let previous = match read_txn_remote(&txn, &edge_metadata_key).await? {
            Some(value) => decode_edge_metadata(&edge_metadata_key, &value)?,
            None => EdgeMetadata::default(),
        };
        if previous == metadata {
            return Ok(false);
        }
        let epoch = next_epoch_txn(&txn, cell_id).await?;
        apply_edge_metadata_update_txn(
            &txn,
            EdgeMetadataTarget {
                cell_id,
                edge_type,
                src,
                dst,
            },
            &previous,
            &metadata,
            epoch,
        )
        .await?;
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(true)
    }

    async fn set_edge_metadata_batch_txn(
        &self,
        cell_id: &str,
        edge_type: &str,
        updates: Vec<(VertexId, VertexId, EdgeMetadata)>,
    ) -> Result<usize> {
        let lock = self
            .acquire_local_write_guard(cell_id, "set_edge_metadata_batch")
            .await?;
        let result = self
            .set_edge_metadata_batch_txn_locked(cell_id, edge_type, updates)
            .await;
        finish_local_write(lock, result).await
    }

    async fn set_edge_metadata_batch_txn_locked(
        &self,
        cell_id: &str,
        edge_type: &str,
        updates: Vec<(VertexId, VertexId, EdgeMetadata)>,
    ) -> Result<usize> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "set_edge_metadata_batch")
            .await?;
        let current_epoch = txn.seqnum();
        let mut changed = Vec::new();
        for (src, dst, metadata) in updates {
            if edge_epoch_at_txn(&txn, cell_id, edge_type, src, dst, current_epoch)
                .await?
                .is_none()
            {
                return Err(GraphError::UnsupportedQuery {
                    dialect: "GraphQuery",
                    feature: format!(
                        "cannot set metadata for missing edge {edge_type}({src}->{dst})"
                    ),
                });
            }
            let edge_metadata_key = keys::edge_metadata(cell_id, edge_type, src, dst);
            let previous = match read_txn_remote(&txn, &edge_metadata_key).await? {
                Some(value) => decode_edge_metadata(&edge_metadata_key, &value)?,
                None => EdgeMetadata::default(),
            };
            if previous != metadata {
                changed.push((src, dst, previous, metadata));
            }
        }
        if changed.is_empty() {
            return Ok(0);
        }
        let epoch = next_epoch_txn(&txn, cell_id).await?;
        for (src, dst, previous, metadata) in &changed {
            apply_edge_metadata_update_txn(
                &txn,
                EdgeMetadataTarget {
                    cell_id,
                    edge_type,
                    src: *src,
                    dst: *dst,
                },
                previous,
                metadata,
                epoch,
            )
            .await?;
        }
        let changed_count = changed.len();
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(changed_count)
    }

    /// A client `UNWIND` batch names vertices by Cypher integer `id`s, which are
    /// those vertices only while the cell's ids are pinned
    /// (`keys::shared_integer_ids`). Read in the batch's own transaction once
    /// its snapshot is durable, as these reads are durable-only: a statement
    /// that marks the cell committed before it and is seen here, or commits
    /// after it and conflicts with this read. The client then runs the
    /// statement as Cypher.
    #[cfg(feature = "opencypher")]
    async fn ensure_integer_ids_pinned_txn(
        &self,
        txn: &DbTransaction,
        cell_id: &str,
    ) -> Result<()> {
        // Under an explicit transaction's lock its reads see the whole
        // snapshot (`GraphShard::wait_until_latest_commit_durable`).
        if !self.db.explicit_holds_write_lock() {
            crate::core::state::wait_until_durable(&self.db.writer()?, txn.seqnum()).await?;
        }
        let key = keys::shared_integer_ids(cell_id);
        if read_txn_remote(txn, &key).await?.is_some() {
            return Err(GraphError::StatementReadConflict {
                key,
                committed_seq: 0,
            });
        }
        Ok(())
    }

    /// Only the client's Cypher batches set the flag.
    #[cfg(not(feature = "opencypher"))]
    async fn ensure_integer_ids_pinned_txn(
        &self,
        _txn: &DbTransaction,
        _cell_id: &str,
    ) -> Result<()> {
        Ok(())
    }

    async fn import_relationships_batch_txn(
        &self,
        cell_id: &str,
        edge_type: &str,
        relationships: &[RelationshipMutation],
        idempotency_key: &str,
        fingerprint: u64,
        options: RelationshipImportOptions<'_>,
    ) -> Result<RelationshipImportResult> {
        let lock = self
            .acquire_local_write_guard(cell_id, options.operation)
            .await?;
        let result = self
            .import_relationships_batch_txn_locked(
                cell_id,
                edge_type,
                relationships,
                idempotency_key,
                fingerprint,
                options,
            )
            .await;
        finish_local_write(lock, result).await
    }

    async fn import_relationships_batch_txn_locked(
        &self,
        cell_id: &str,
        edge_type: &str,
        relationships: &[RelationshipMutation],
        idempotency_key: &str,
        fingerprint: u64,
        options: RelationshipImportOptions<'_>,
    ) -> Result<RelationshipImportResult> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, options.operation)
            .await?;
        if options.integer_ids_pinned {
            self.ensure_integer_ids_pinned_txn(&txn, cell_id).await?;
        }
        let idem_key = keys::idempotency(cell_id, "relationship-import", idempotency_key);
        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_relationship_import_idempotency(
                &idem_key,
                idempotency_key,
                fingerprint,
                &value,
            );
        }
        let fresh_cell = txn.seqnum() == 0;
        let result = self
            .import_relationships_in_txn(
                &txn,
                cell_id,
                edge_type,
                relationships,
                idempotency_key,
                options,
                fresh_cell,
            )
            .await?;
        txn.counted_put_with_options(
            idem_key.as_bytes(),
            encode_relationship_import_idempotency(idempotency_key, fingerprint, &result),
            &crate::codec::idempotency_put_options(),
        )?;
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(result)
    }

    /// The writes of a relationship import, into a transaction the caller
    /// opened and will commit, so one statement can create vertices and
    /// relationships of several types atomically (`create_graph`).
    /// `fresh_cell` skips counter reads; pass it only for the first write into
    /// a cell with no history, never for a second pass in the same transaction.
    #[allow(clippy::too_many_arguments)]
    async fn import_relationships_in_txn(
        &self,
        txn: &DbTransaction,
        cell_id: &str,
        edge_type: &str,
        relationships: &[RelationshipMutation],
        idempotency_key: &str,
        options: RelationshipImportOptions<'_>,
        fresh_cell: bool,
    ) -> Result<RelationshipImportResult> {
        // Every import keeps the parallel counts (below), so the mark belongs
        // here: Cypher's CREATE/MERGE import too, and without it no query on
        // a Cypher-built graph could trust them (`edge_type_is_simple`).
        mark_parallel_relationship_counts_ready_txn(txn, cell_id).await?;
        let mut matched_relationships: Option<Vec<RelationshipMutation>> = None;
        if let Some((source_label, destination_label)) = options.endpoint_labels {
            let mut required_labels = BTreeMap::<VertexId, BTreeSet<&str>>::new();
            for relationship in relationships {
                for (vertex, label) in [
                    (relationship.src, source_label),
                    (relationship.dst, destination_label),
                ] {
                    required_labels.entry(vertex).or_default().insert(label);
                }
            }
            let endpoint_keys = required_labels
                .keys()
                .map(|vertex| keys::vertex(cell_id, *vertex));
            let endpoint_values = read_txn_remote_many(txn, endpoint_keys).await?;
            // A row whose endpoint is missing, or lacks the label, matches
            // nothing in `UNWIND … MATCH (a:L {id: row.a}), (b:M {id: row.b})
            // CREATE …`, so it creates nothing; the other rows still do. This
            // used to fail the whole batch, as a syntax error.
            let mut unmatched = BTreeSet::<VertexId>::new();
            for (vertex, labels) in required_labels {
                let key = keys::vertex(cell_id, vertex);
                let matched = match endpoint_values.get(&key).and_then(Option::as_ref) {
                    Some(value) => {
                        let metadata = decode_vertex_metadata(&key, value)?;
                        labels.iter().all(|label| metadata.labels.contains(*label))
                    }
                    None => false,
                };
                if !matched {
                    unmatched.insert(vertex);
                }
            }
            if !unmatched.is_empty() {
                matched_relationships = Some(
                    relationships
                        .iter()
                        .filter(|relationship| {
                            !unmatched.contains(&relationship.src)
                                && !unmatched.contains(&relationship.dst)
                        })
                        .cloned()
                        .collect(),
                );
            }
        }
        let relationships: &[RelationshipMutation] =
            matched_relationships.as_deref().unwrap_or(relationships);
        let current_epoch = txn.seqnum();
        let current_relationship_id =
            read_counter_txn(txn, &keys::last_relationship_id(cell_id)).await?;
        let mut relationships = relationships.to_vec();
        let mut prefetched_relationships = BTreeMap::<RelationshipId, RelationshipRecord>::new();
        let mut next_relationship_id = current_relationship_id;
        let mut created_relationship_ids = Vec::new();
        // Ids `next_available_relationship_ids_txn` just proved unused: no id
        // pointer, so no record (the two are written together), and nothing
        // to read back for them below.
        let mut fresh_ids = BTreeSet::<RelationshipId>::new();
        if options.create_always {
            let allocated = next_available_relationship_ids_txn(
                txn,
                cell_id,
                &mut next_relationship_id,
                relationships.len(),
                "CREATE",
            )
            .await?;
            fresh_ids.extend(allocated.iter().copied());
            for (relationship, relationship_id) in relationships.iter_mut().zip(allocated) {
                relationship.relationship_id = relationship_id;
            }
            if matched_relationships.is_none() {
                created_relationship_ids = relationships
                    .iter()
                    .map(|relationship| relationship.relationship_id)
                    .collect();
            }
        } else if options.update_existing_metadata {
            #[cfg(not(feature = "opencypher"))]
            return Err(GraphError::UnsupportedQuery {
                dialect: "OpenCypher",
                feature: "relationship MERGE requires the opencypher feature".to_string(),
            });
            #[cfg(feature = "opencypher")]
            {
                let lookups = stream::iter(relationships.into_iter().map(|relationship| {
                    async move {
                        let external_id = relationship.relationship_id;
                        let identity = VertexPropertyValue::Integer(external_id);
                        if relationship.metadata.properties.get("id") != Some(&identity) {
                            return Err(GraphError::CorruptValue {
                                key: format!(
                                    "cell/{cell_id}/relationship-merge/{edge_type}/{}/{external_id}",
                                    relationship.src
                                ),
                                reason: "relationship MERGE identity metadata does not match the parsed id"
                                    .to_string(),
                            });
                        }
                        let existing = relationship_records_for_edge_property_txn(
                            txn,
                            RelationshipPropertyTxnLookup {
                                cell_id,
                                edge_type,
                                src: relationship.src,
                                dst: relationship.dst,
                                property: "id",
                                value: &identity,
                            },
                        )
                        .await?;
                        Ok::<_, GraphError>((relationship, existing))
                    }
                }))
                .buffered(RELATIONSHIP_IMPORT_READ_CONCURRENCY)
                .try_collect::<Vec<_>>()
                .await?;
                let missing = lookups
                    .iter()
                    .filter(|(_, existing)| existing.is_empty())
                    .count();
                let allocated = next_available_relationship_ids_txn(
                    txn,
                    cell_id,
                    &mut next_relationship_id,
                    missing,
                    "MERGE",
                )
                .await?;
                let mut allocated = allocated.into_iter();
                let mut resolved = Vec::with_capacity(lookups.len());
                for (relationship, existing) in lookups {
                    if existing.is_empty() {
                        let mut inserted = relationship;
                        inserted.relationship_id =
                            allocated.next().ok_or_else(|| GraphError::CorruptValue {
                                key: keys::last_relationship_id(cell_id),
                                reason: "relationship id allocation returned too few ids"
                                    .to_string(),
                            })?;
                        resolved.push(inserted);
                    } else {
                        for record in existing {
                            let mut matched = relationship.clone();
                            matched.relationship_id = record.relationship_id;
                            prefetched_relationships.insert(record.relationship_id, record);
                            resolved.push(matched);
                        }
                    }
                }
                relationships = resolved;
            }
        }
        let max_requested_relationship_id = relationships
            .iter()
            .map(|relationship| relationship.relationship_id)
            .max()
            .unwrap_or(0);
        let mut relationships_inserted = Vec::new();
        let mut relationships_updated = Vec::<(RelationshipRecord, EdgeMetadata)>::new();
        let mut relationships_already_existed = 0_u64;
        let unresolved = relationships
            .iter()
            .filter(|relationship| {
                !prefetched_relationships.contains_key(&relationship.relationship_id)
                    && !fresh_ids.contains(&relationship.relationship_id)
            })
            .map(|relationship| {
                (
                    relationship.relationship_id,
                    keys::relationship(
                        cell_id,
                        edge_type,
                        relationship.src,
                        relationship.dst,
                        relationship.relationship_id,
                    ),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let id_keys = relationships
            .iter()
            .filter(|relationship| !fresh_ids.contains(&relationship.relationship_id))
            .map(|relationship| keys::relationship_id(cell_id, relationship.relationship_id));
        let id_values = read_txn_remote_many(txn, id_keys).await?;
        let mut record_keys = BTreeMap::<RelationshipId, (String, bool)>::new();
        for (relationship_id, record) in &prefetched_relationships {
            let id_key = keys::relationship_id(cell_id, *relationship_id);
            let Some(value) = id_values.get(&id_key).and_then(Option::as_ref) else {
                continue;
            };
            let target_key =
                std::str::from_utf8(value).map_err(|err| GraphError::CorruptValue {
                    key: id_key,
                    reason: format!("relationship id pointer is not UTF-8: {err}"),
                })?;
            let prefetched_key = keys::relationship(
                &record.cell_id,
                &record.edge_type,
                record.src,
                record.dst,
                record.relationship_id,
            );
            if target_key != prefetched_key {
                // Preserve the durable id pointer as the authority when the
                // property index and id index disagree. The identity check
                // below will surface the same conflict as the serial path.
                record_keys.insert(*relationship_id, (target_key.to_string(), true));
            }
        }
        for (relationship_id, fallback_key) in &unresolved {
            let id_key = keys::relationship_id(cell_id, *relationship_id);
            match id_values.get(&id_key).and_then(Option::as_ref) {
                Some(value) => {
                    let target_key =
                        std::str::from_utf8(value).map_err(|err| GraphError::CorruptValue {
                            key: id_key,
                            reason: format!("relationship id pointer is not UTF-8: {err}"),
                        })?;
                    record_keys.insert(*relationship_id, (target_key.to_string(), true));
                }
                None => {
                    record_keys.insert(*relationship_id, (fallback_key.clone(), false));
                }
            }
        }
        let record_values =
            read_txn_remote_many(txn, record_keys.values().map(|(key, _)| key.clone())).await?;
        for (relationship_id, (record_key, required)) in record_keys {
            match record_values.get(&record_key).and_then(Option::as_ref) {
                Some(value) => {
                    prefetched_relationships.insert(
                        relationship_id,
                        decode_relationship_record(&record_key, value)?,
                    );
                }
                None if required => {
                    return Err(GraphError::CorruptValue {
                        key: keys::relationship_id(cell_id, relationship_id),
                        reason: format!("relationship id points at missing record {record_key}"),
                    });
                }
                None => {}
            }
        }
        for relationship in &relationships {
            let rel_key = keys::relationship(
                cell_id,
                edge_type,
                relationship.src,
                relationship.dst,
                relationship.relationship_id,
            );
            let existing = prefetched_relationships
                .get(&relationship.relationship_id)
                .cloned();
            if let Some(existing) = existing {
                let requested = RelationshipRecord {
                    cell_id: cell_id.to_string(),
                    edge_type: edge_type.to_string(),
                    src: relationship.src,
                    dst: relationship.dst,
                    relationship_id: relationship.relationship_id,
                    metadata: relationship.metadata.clone(),
                };
                if existing.cell_id != requested.cell_id
                    || existing.edge_type != requested.edge_type
                    || existing.src != requested.src
                    || existing.dst != requested.dst
                    || existing.relationship_id != requested.relationship_id
                {
                    // This conflict is about the *payload's* identity, not the
                    // request key: the relationship id the caller sent already
                    // resolves to another edge. It reaches the log with the
                    // same `IdempotencyConflict` display as a replayed request
                    // key does, and the two have opposite fixes — so the pair
                    // that disagreed is logged here, where both are in hand.
                    // Every field is an id or a type name, never user data.
                    tracing::warn!(
                        target: "slatedb_graph_kernel",
                        idempotency_key,
                        existing.cell_id = %existing.cell_id,
                        existing.edge_type = %existing.edge_type,
                        existing.src = existing.src,
                        existing.dst = existing.dst,
                        existing.relationship_id = existing.relationship_id,
                        requested.cell_id = %requested.cell_id,
                        requested.edge_type = %requested.edge_type,
                        requested.src = requested.src,
                        requested.dst = requested.dst,
                        requested.relationship_id = requested.relationship_id,
                        "relationship import rejected: relationship id is bound to a different edge",
                    );
                    return Err(GraphError::IdempotencyConflict {
                        operation: "relationship-import",
                        idempotency_key: idempotency_key.to_string(),
                        reason: "the relationship id in the payload is already bound to a \
                                 different edge",
                    });
                }
                if existing.metadata != requested.metadata {
                    if !options.update_existing_metadata {
                        return Err(GraphError::IdempotencyConflict {
                            operation: "relationship-import",
                            idempotency_key: idempotency_key.to_string(),
                            reason: "the relationship exists with different properties and this \
                                     operation does not update them",
                        });
                    }
                    let mut requested_metadata = requested.metadata.clone();
                    if let Some(policy) = options.merge_policy {
                        let Some(properties) = guarded_metadata_patch(
                            &existing.metadata.properties,
                            requested_metadata.properties,
                            policy,
                            &rel_key,
                        )?
                        else {
                            relationships_already_existed =
                                relationships_already_existed.saturating_add(1);
                            continue;
                        };
                        requested_metadata.properties = properties;
                    }
                    let next_metadata =
                        merge_edge_metadata(&existing.metadata, &requested_metadata);
                    if next_metadata != existing.metadata {
                        crate::core::state::count_write(|counters| {
                            counters.properties_set += changed_property_count(
                                &existing.metadata.properties,
                                &next_metadata.properties,
                            );
                        });
                        let previous_metadata = existing.metadata.clone();
                        let mut updated = existing;
                        updated.metadata = next_metadata;
                        relationships_updated.push((updated, previous_metadata));
                    }
                }
                relationships_already_existed = relationships_already_existed.saturating_add(1);
            } else {
                relationships_inserted.push(relationship.clone());
            }
        }

        let mut structural_edges = BTreeSet::<(VertexId, VertexId)>::new();
        for relationship in &relationships_inserted {
            structural_edges.insert((relationship.src, relationship.dst));
        }
        let mut structural_edges_to_insert = structural_edges.clone();
        if !fresh_cell && !structural_edges.is_empty() {
            let direct_edge_values = read_txn_remote_many(
                txn,
                structural_edges
                    .iter()
                    .map(|(src, dst)| keys::out_edge(cell_id, edge_type, *src, *dst)),
            )
            .await?;
            let mut missing_by_src = BTreeMap::<VertexId, BTreeSet<VertexId>>::new();
            for (src, dst) in &structural_edges {
                let key = keys::out_edge(cell_id, edge_type, *src, *dst);
                if direct_edge_values
                    .get(&key)
                    .and_then(Option::as_ref)
                    .is_some()
                {
                    structural_edges_to_insert.remove(&(*src, *dst));
                } else {
                    missing_by_src.entry(*src).or_default().insert(*dst);
                }
            }
            // A type with no segments at all (every type not built by the
            // trusted segment append) answers every source's lookup below
            // with nothing: one probe of the type instead of a transactional
            // scan per new edge's source, the largest read in an ERB load.
            // The probe is a read of the whole type range in this
            // transaction, so a segment written meanwhile conflicts as the
            // per-source scans would.
            let type_has_segments = txn
                .scan_prefix(
                    keys::out_segment_edge_type_prefix(cell_id, edge_type).as_bytes(),
                    ..,
                )
                .await?
                .next()
                .await?
                .is_some();
            if !type_has_segments {
                missing_by_src.clear();
            }
            let segment_neighbors =
                stream::iter(missing_by_src.keys().copied().map(|src| async move {
                    let neighbors = out_segment_neighbors_for_src_txn(
                        txn,
                        cell_id,
                        edge_type,
                        src,
                        current_epoch,
                    )
                    .await?;
                    Ok::<_, GraphError>((src, neighbors))
                }))
                .buffered(RELATIONSHIP_IMPORT_READ_CONCURRENCY)
                .try_collect::<BTreeMap<_, _>>()
                .await?;
            for (src, destinations) in missing_by_src {
                if let Some(neighbors) = segment_neighbors.get(&src) {
                    for dst in destinations {
                        if neighbors.contains(&dst) {
                            structural_edges_to_insert.remove(&(src, dst));
                        }
                    }
                }
            }
        }
        let structural_edges_inserted =
            u64::try_from(structural_edges_to_insert.len()).map_err(|err| {
                GraphError::CorruptValue {
                    key: "relationship_import".to_string(),
                    reason: format!("too many structural edges in one import: {err}"),
                }
            })?;
        let structural_edges_already_existed = u64::try_from(
            structural_edges
                .len()
                .saturating_sub(structural_edges_to_insert.len()),
        )
        .map_err(|err| GraphError::CorruptValue {
            key: "relationship_import".to_string(),
            reason: format!("too many existing structural edges in one import: {err}"),
        })?;
        let relationships_inserted_count =
            u64::try_from(relationships_inserted.len()).map_err(|err| {
                GraphError::CorruptValue {
                    key: "relationship_import".to_string(),
                    reason: format!("too many relationships in one import: {err}"),
                }
            })?;
        let changed = relationships_inserted_count > 0
            || structural_edges_inserted > 0
            || !relationships_updated.is_empty();
        let epoch = if changed {
            current_epoch
                .checked_add(1)
                .ok_or_else(|| GraphError::CorruptValue {
                    key: "storage_sequence".to_string(),
                    reason: "epoch overflow during relationship import".to_string(),
                })?
        } else {
            current_epoch
        };
        let result = RelationshipImportResult {
            start_epoch: epoch,
            end_epoch: epoch,
            relationships_inserted: relationships_inserted_count,
            relationships_already_existed,
            structural_edges_inserted,
            structural_edges_already_existed,
            relationship_ids: created_relationship_ids,
        };

        let write_reverse_index = self.writes_reverse_index();
        let mut out_increments = BTreeMap::<VertexId, u64>::new();
        let mut in_increments = BTreeMap::<VertexId, u64>::new();
        for (src, dst) in &structural_edges_to_insert {
            *out_increments.entry(*src).or_insert(0) += 1;
            if write_reverse_index {
                *in_increments.entry(*dst).or_insert(0) += 1;
            }
        }
        let mut relationship_count_increments = BTreeMap::<(VertexId, VertexId), u64>::new();
        for relationship in &relationships_inserted {
            *relationship_count_increments
                .entry((relationship.src, relationship.dst))
                .or_insert(0) += 1;
        }
        let counter_keys = out_increments
            .keys()
            .map(|src| keys::degree_out(cell_id, edge_type, *src))
            .chain(
                in_increments
                    .keys()
                    .map(|dst| keys::degree_in(cell_id, edge_type, *dst)),
            )
            .chain(
                relationship_count_increments
                    .keys()
                    .map(|(src, dst)| keys::relationship_count(cell_id, edge_type, *src, *dst)),
            );
        let counter_values = if fresh_cell {
            BTreeMap::new()
        } else {
            read_txn_remote_many(txn, counter_keys).await?
        };
        let topology_changes = structural_edges_to_insert
            .iter()
            .map(|(src, dst)| (*src, *dst, true))
            .collect::<Vec<_>>();
        if !topology_changes.is_empty() {
            self.mark_topology_change_with_endpoints_txn(
                txn,
                cell_id,
                edge_type,
                epoch,
                &topology_changes,
                !options.endpoints_exist,
            )
            .await?;
        }
        for (src, dst) in structural_edges_to_insert {
            let record = EdgeRecord {
                cell_id: cell_id.to_string(),
                edge_type: edge_type.to_string(),
                src,
                dst,
            };
            let edge_value = encode_edge_record(&record);
            txn.counted_put(
                keys::out_edge(cell_id, edge_type, src, dst).as_bytes(),
                &edge_value,
            )?;
            if write_reverse_index {
                txn.counted_put(
                    keys::in_edge(cell_id, edge_type, dst, src).as_bytes(),
                    &edge_value,
                )?;
            }
        }
        for (src, increment) in out_increments {
            let key = keys::degree_out(cell_id, edge_type, src);
            let base = counter_value(&counter_values, &key, fresh_cell)?;
            txn.counted_put(key.as_bytes(), encode_u64(base + increment))?;
        }
        if write_reverse_index {
            for (dst, increment) in in_increments {
                let key = keys::degree_in(cell_id, edge_type, dst);
                let base = counter_value(&counter_values, &key, fresh_cell)?;
                txn.counted_put(key.as_bytes(), encode_u64(base + increment))?;
            }
        }
        crate::core::state::count_write(|counters| {
            counters.relationships_created += relationships_inserted.len() as u64;
            counters.properties_set += relationships_inserted
                .iter()
                .map(|relationship| relationship.metadata.properties.len() as u64)
                .sum::<u64>();
        });
        for relationship in &relationships_inserted {
            let record = RelationshipRecord {
                cell_id: cell_id.to_string(),
                edge_type: edge_type.to_string(),
                src: relationship.src,
                dst: relationship.dst,
                relationship_id: relationship.relationship_id,
                metadata: relationship.metadata.clone(),
            };
            let value = encode_relationship_record(&record);
            txn.counted_put(
                keys::relationship(
                    cell_id,
                    edge_type,
                    relationship.src,
                    relationship.dst,
                    relationship.relationship_id,
                )
                .as_bytes(),
                &value,
            )?;
            txn.counted_put(
                keys::relationship_id(cell_id, relationship.relationship_id).as_bytes(),
                keys::relationship(
                    cell_id,
                    edge_type,
                    relationship.src,
                    relationship.dst,
                    relationship.relationship_id,
                )
                .as_bytes(),
            )?;
            put_relationship_property_indexes_txn(txn, &record).await?;
        }
        for (record, previous_metadata) in &relationships_updated {
            let key = keys::relationship(
                cell_id,
                edge_type,
                record.src,
                record.dst,
                record.relationship_id,
            );
            txn.counted_put(
                key.as_bytes(),
                encode_relationship_record(record).as_slice(),
            )?;
            delete_relationship_property_indexes_txn(txn, record, previous_metadata)?;
            put_relationship_property_indexes_txn(txn, record).await?;
        }
        let mut parallel_delta = 0;
        for ((src, dst), increment) in relationship_count_increments {
            let key = keys::relationship_count(cell_id, edge_type, src, dst);
            let base = counter_value(&counter_values, &key, fresh_cell)?;
            txn.counted_put(key.as_bytes(), encode_u64(base + increment))?;
            set_parallel_pair_txn(txn, cell_id, edge_type, (src, dst), base, base + increment)?;
            parallel_delta += parallel_relationship_delta(base, base + increment);
        }
        adjust_parallel_relationship_count_txn(txn, cell_id, edge_type, parallel_delta).await?;
        if max_requested_relationship_id > current_relationship_id {
            txn.counted_put(
                keys::last_relationship_id(cell_id).as_bytes(),
                encode_u64(max_requested_relationship_id),
            )?;
        }
        Ok(result)
    }

    pub async fn create_relationship(
        &self,
        mutation: EdgeMutation,
        edge_metadata: EdgeMetadata,
    ) -> Result<RelationshipCreateResult> {
        self.create_relationship_with_full_metadata(
            mutation,
            VertexMetadata::default(),
            VertexMetadata::default(),
            edge_metadata,
        )
        .await
    }

    pub async fn create_relationship_with_vertex_metadata(
        &self,
        mutation: EdgeMutation,
        src_metadata: VertexMetadata,
        dst_metadata: VertexMetadata,
    ) -> Result<RelationshipCreateResult> {
        self.create_relationship_with_full_metadata(
            mutation,
            src_metadata,
            dst_metadata,
            EdgeMetadata::default(),
        )
        .await
    }

    pub async fn create_relationship_with_full_metadata(
        &self,
        mutation: EdgeMutation,
        src_metadata: VertexMetadata,
        dst_metadata: VertexMetadata,
        edge_metadata: EdgeMetadata,
    ) -> Result<RelationshipCreateResult> {
        validate_component("cell_id", &mutation.cell_id)?;
        validate_component("edge_type", &mutation.edge_type)?;
        validate_component("idempotency_key", &mutation.idempotency_key)?;
        validate_vertex_metadata(&src_metadata)?;
        validate_vertex_metadata(&dst_metadata)?;
        validate_edge_metadata(&edge_metadata)?;
        self.ensure_write_authority(&mutation.cell_id, "create_relationship")?;

        let metadata_updates = coalesce_vertex_metadata_updates([
            (mutation.src, src_metadata),
            (mutation.dst, dst_metadata),
        ])?;
        let fingerprint =
            relationship_create_fingerprint(&mutation, metadata_updates.as_slice(), &edge_metadata);
        let _permit = self
            .acquire_graph_write_permit("create_relationship")
            .instrument(
                tracing::info_span!("shard.write_permit", hydradb.cell_id = %mutation.cell_id),
            )
            .await?;
        let _writer = self
            .lock_writer_lane(&mutation.cell_id)
            .instrument(
                tracing::info_span!("shard.writer_lane", hydradb.cell_id = %mutation.cell_id),
            )
            .await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .create_relationship_txn(&mutation, &metadata_updates, &edge_metadata, fingerprint)
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(result) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(result);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    async fn create_relationship_txn(
        &self,
        mutation: &EdgeMutation,
        metadata_updates: &[(VertexId, VertexMetadata)],
        edge_metadata: &EdgeMetadata,
        fingerprint: u64,
    ) -> Result<RelationshipCreateResult> {
        let lock = self
            .acquire_local_write_guard(&mutation.cell_id, "create_relationship")
            .await?;
        let result = self
            .create_relationship_txn_locked(mutation, metadata_updates, edge_metadata, fingerprint)
            .await;
        finish_local_write(lock, result).await
    }

    async fn create_relationship_txn_locked(
        &self,
        mutation: &EdgeMutation,
        metadata_updates: &[(VertexId, VertexMetadata)],
        edge_metadata: &EdgeMetadata,
        fingerprint: u64,
    ) -> Result<RelationshipCreateResult> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, &mutation.cell_id, "create_relationship")
            .instrument(
                tracing::info_span!("write.fence_validate", hydradb.cell_id = %mutation.cell_id),
            )
            .await?;
        let idem_key = keys::idempotency(
            &mutation.cell_id,
            "relationship-create",
            &mutation.idempotency_key,
        );
        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_relationship_create_idempotency(
                &idem_key,
                mutation,
                fingerprint,
                &value,
            );
        }

        let current_epoch = txn.seqnum();
        let existing_edge_epoch = edge_epoch_at_txn(
            &txn,
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
            current_epoch,
        )
        .await?;
        let structural_edge_inserted = existing_edge_epoch.is_none();
        let epoch = current_epoch
            .checked_add(1)
            .ok_or_else(|| GraphError::CorruptValue {
                key: "storage_sequence".to_string(),
                reason: "epoch overflow during relationship create".to_string(),
            })?;

        let mut relationship_id =
            read_counter_txn(&txn, &keys::last_relationship_id(&mutation.cell_id))
                .await?
                .checked_add(1)
                .ok_or_else(|| GraphError::CorruptValue {
                    key: keys::last_relationship_id(&mutation.cell_id),
                    reason: "relationship id overflow".to_string(),
                })?;
        loop {
            if read_txn_remote(
                &txn,
                &keys::relationship_id(&mutation.cell_id, relationship_id),
            )
            .await?
            .is_none()
            {
                break;
            }
            relationship_id =
                relationship_id
                    .checked_add(1)
                    .ok_or_else(|| GraphError::CorruptValue {
                        key: keys::last_relationship_id(&mutation.cell_id),
                        reason: "relationship id overflow".to_string(),
                    })?;
        }

        let mut changed_metadata = Vec::new();
        for (vertex_id, requested) in metadata_updates {
            let vertex_key = keys::vertex(&mutation.cell_id, *vertex_id);
            let previous = match read_txn_remote(&txn, &vertex_key).await? {
                Some(value) => decode_vertex_metadata(&vertex_key, &value)?,
                None => VertexMetadata::default(),
            };
            let next = merge_vertex_metadata(&previous, requested);
            if previous != next {
                changed_metadata.push((*vertex_id, previous, next));
            }
        }
        txn.counted_put(
            keys::last_relationship_id(&mutation.cell_id).as_bytes(),
            encode_u64(relationship_id),
        )?;
        for (vertex_id, previous, next) in &changed_metadata {
            apply_vertex_metadata_update_txn(
                &txn,
                &mutation.cell_id,
                *vertex_id,
                previous,
                next,
                epoch,
            )
            .await?;
        }

        if structural_edge_inserted {
            let record = EdgeRecord {
                cell_id: mutation.cell_id.clone(),
                edge_type: mutation.edge_type.clone(),
                src: mutation.src,
                dst: mutation.dst,
            };
            let edge_value = encode_edge_record(&record);
            self.mark_topology_change_txn(
                &txn,
                &mutation.cell_id,
                &mutation.edge_type,
                epoch,
                &[(mutation.src, mutation.dst, true)],
            )
            .await?;
            let out_degree_key =
                keys::degree_out(&mutation.cell_id, &mutation.edge_type, mutation.src);
            let out_degree = read_counter_txn(&txn, &out_degree_key).await? + 1;
            let in_degree = if self.writes_reverse_index() {
                let in_degree_key =
                    keys::degree_in(&mutation.cell_id, &mutation.edge_type, mutation.dst);
                let in_degree = read_counter_txn(&txn, &in_degree_key).await? + 1;
                Some((in_degree_key, in_degree))
            } else {
                None
            };
            txn.counted_put(
                keys::out_edge(
                    &mutation.cell_id,
                    &mutation.edge_type,
                    mutation.src,
                    mutation.dst,
                )
                .as_bytes(),
                &edge_value,
            )?;
            if self.writes_reverse_index() {
                txn.counted_put(
                    keys::in_edge(
                        &mutation.cell_id,
                        &mutation.edge_type,
                        mutation.dst,
                        mutation.src,
                    )
                    .as_bytes(),
                    &edge_value,
                )?;
            }
            txn.counted_put(out_degree_key.as_bytes(), encode_u64(out_degree))?;
            if let Some((in_degree_key, in_degree)) = in_degree {
                txn.counted_put(in_degree_key.as_bytes(), encode_u64(in_degree))?;
            }
        }

        let record = RelationshipRecord {
            cell_id: mutation.cell_id.clone(),
            edge_type: mutation.edge_type.clone(),
            src: mutation.src,
            dst: mutation.dst,
            relationship_id,
            metadata: edge_metadata.clone(),
        };
        mark_parallel_relationship_counts_ready_txn(&txn, &mutation.cell_id).await?;
        let relationship_key = keys::relationship(
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
            relationship_id,
        );
        txn.counted_put(
            relationship_key.as_bytes(),
            encode_relationship_record(&record),
        )?;
        crate::core::state::count_write(|counters| {
            counters.relationships_created += 1;
            counters.properties_set += edge_metadata.properties.len() as u64;
        });
        txn.counted_put(
            keys::relationship_id(&mutation.cell_id, relationship_id).as_bytes(),
            relationship_key.as_bytes(),
        )?;
        let relationship_count_key = keys::relationship_count(
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
        );
        let relationship_count = read_counter_txn(&txn, &relationship_count_key).await? + 1;
        txn.counted_put(
            relationship_count_key.as_bytes(),
            encode_u64(relationship_count),
        )?;
        set_parallel_pair_txn(
            &txn,
            &mutation.cell_id,
            &mutation.edge_type,
            (mutation.src, mutation.dst),
            relationship_count - 1,
            relationship_count,
        )?;
        adjust_parallel_relationship_count_txn(
            &txn,
            &mutation.cell_id,
            &mutation.edge_type,
            parallel_relationship_delta(relationship_count - 1, relationship_count),
        )
        .await?;
        put_relationship_property_indexes_txn(&txn, &record).await?;

        let result = RelationshipCreateResult {
            epoch,
            relationship_id,
            structural_edge_inserted,
            already_created: false,
        };
        txn.counted_put_with_options(
            idem_key.as_bytes(),
            encode_relationship_create_idempotency(mutation, fingerprint, &result),
            &crate::codec::idempotency_put_options(),
        )?;
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(result)
    }

    pub async fn set_relationship_metadata(
        &self,
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dst: VertexId,
        relationship_id: RelationshipId,
        metadata: EdgeMetadata,
    ) -> Result<bool> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        validate_edge_metadata(&metadata)?;
        self.ensure_write_authority(cell_id, "set_relationship_metadata")?;
        let _permit = self
            .acquire_graph_write_permit("set_relationship_metadata")
            .instrument(tracing::info_span!("shard.write_permit", hydradb.cell_id = %cell_id))
            .await?;
        let _writer = self
            .lock_writer_lane(cell_id)
            .instrument(tracing::info_span!("shard.writer_lane", hydradb.cell_id = %cell_id))
            .await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .set_relationship_metadata_txn(
                    cell_id,
                    edge_type,
                    src,
                    dst,
                    relationship_id,
                    metadata.clone(),
                )
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(changed) => {
                    if changed {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    return Ok(changed);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    async fn set_relationship_metadata_txn(
        &self,
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dst: VertexId,
        relationship_id: RelationshipId,
        metadata: EdgeMetadata,
    ) -> Result<bool> {
        let lock = self
            .acquire_local_write_guard(cell_id, "set_relationship_metadata")
            .await?;
        let result = self
            .set_relationship_metadata_txn_locked(
                cell_id,
                edge_type,
                src,
                dst,
                relationship_id,
                metadata,
            )
            .await;
        finish_local_write(lock, result).await
    }

    async fn set_relationship_metadata_txn_locked(
        &self,
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dst: VertexId,
        relationship_id: RelationshipId,
        metadata: EdgeMetadata,
    ) -> Result<bool> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "set_relationship_metadata")
            .instrument(tracing::info_span!("write.fence_validate", hydradb.cell_id = %cell_id))
            .await?;
        let key = keys::relationship(cell_id, edge_type, src, dst, relationship_id);
        let Some(value) = read_txn_remote(&txn, &key).await? else {
            return Err(GraphError::UnsupportedQuery {
                dialect: "GraphQuery",
                feature: "cannot set metadata for a missing relationship".to_string(),
            });
        };
        let mut record = decode_relationship_record(&key, &value)?;
        if record.metadata == metadata {
            return Ok(false);
        }
        let previous = record.metadata.clone();
        record.metadata = metadata.clone();
        txn.counted_put(
            key.as_bytes(),
            encode_relationship_record(&record).as_slice(),
        )?;
        delete_relationship_property_indexes_txn(&txn, &record, &previous)?;
        put_relationship_property_indexes_txn(&txn, &record).await?;
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(true)
    }

    pub async fn delete_relationship(
        &self,
        mutation: EdgeMutation,
        relationship_id: RelationshipId,
    ) -> Result<DeleteResult> {
        validate_component("cell_id", &mutation.cell_id)?;
        validate_component("edge_type", &mutation.edge_type)?;
        validate_component("idempotency_key", &mutation.idempotency_key)?;
        self.ensure_write_authority(&mutation.cell_id, "delete_relationship")?;

        let _permit = self
            .acquire_graph_write_permit("delete_relationship")
            .instrument(
                tracing::info_span!("shard.write_permit", hydradb.cell_id = %mutation.cell_id),
            )
            .await?;
        let _writer = self
            .lock_writer_lane(&mutation.cell_id)
            .instrument(
                tracing::info_span!("shard.writer_lane", hydradb.cell_id = %mutation.cell_id),
            )
            .await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .delete_relationship_txn(&mutation, relationship_id)
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(result) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(result);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    async fn delete_relationship_txn(
        &self,
        mutation: &EdgeMutation,
        relationship_id: RelationshipId,
    ) -> Result<DeleteResult> {
        let lock = self
            .acquire_local_write_guard(&mutation.cell_id, "delete_relationship")
            .await?;
        let result = self
            .delete_relationship_txn_locked(mutation, relationship_id)
            .await;
        finish_local_write(lock, result).await
    }

    async fn delete_relationship_txn_locked(
        &self,
        mutation: &EdgeMutation,
        relationship_id: RelationshipId,
    ) -> Result<DeleteResult> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, &mutation.cell_id, "delete_relationship")
            .instrument(
                tracing::info_span!("write.fence_validate", hydradb.cell_id = %mutation.cell_id),
            )
            .await?;
        let idem_key = keys::idempotency(
            &mutation.cell_id,
            "relationship-delete",
            &mutation.idempotency_key,
        );
        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_relationship_delete_idempotency(
                &idem_key,
                mutation,
                relationship_id,
                &value,
            );
        }

        let current_epoch = txn.seqnum();
        let key = keys::relationship(
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
            relationship_id,
        );
        let Some(value) = read_txn_remote(&txn, &key).await? else {
            let result = DeleteResult {
                epoch: current_epoch,
                deleted: false,
            };
            txn.counted_put_with_options(
                idem_key.as_bytes(),
                encode_relationship_delete_idempotency(mutation, relationship_id, &result),
                &crate::codec::idempotency_put_options(),
            )?;
            commit_txn_strict(txn, self.await_durable_writes).await?;
            return Ok(result);
        };
        let record = decode_relationship_record(&key, &value)?;
        let epoch = current_epoch
            .checked_add(1)
            .ok_or_else(|| GraphError::CorruptValue {
                key: "storage_sequence".to_string(),
                reason: "epoch overflow during relationship delete".to_string(),
            })?;
        let other_live_relationships = live_relationships_for_edge_txn(
            &txn,
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
            current_epoch,
        )
        .await?
        .into_iter()
        .any(|record| record.relationship_id != relationship_id);
        txn.counted_delete(key.as_bytes())?;
        txn.counted_delete(keys::relationship_id(&mutation.cell_id, relationship_id).as_bytes())?;
        crate::core::state::count_write(|counters| counters.relationships_deleted += 1);
        let relationship_count_key = keys::relationship_count(
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
        );
        let before = read_counter_txn(&txn, &relationship_count_key).await?;
        let relationship_count = before.saturating_sub(1);
        set_parallel_pair_txn(
            &txn,
            &mutation.cell_id,
            &mutation.edge_type,
            (mutation.src, mutation.dst),
            before,
            relationship_count,
        )?;
        adjust_parallel_relationship_count_txn(
            &txn,
            &mutation.cell_id,
            &mutation.edge_type,
            parallel_relationship_delta(before, relationship_count),
        )
        .await?;
        if relationship_count == 0 {
            txn.counted_delete(relationship_count_key.as_bytes())?;
        } else {
            txn.counted_put(
                relationship_count_key.as_bytes(),
                encode_u64(relationship_count),
            )?;
        }
        delete_relationship_property_indexes_txn(&txn, &record, &record.metadata)?;

        if !other_live_relationships {
            delete_structural_edge_txn(self, &txn, mutation, epoch).await?;
        }

        let result = DeleteResult {
            epoch,
            deleted: true,
        };
        txn.counted_put_with_options(
            idem_key.as_bytes(),
            encode_relationship_delete_idempotency(mutation, relationship_id, &result),
            &crate::codec::idempotency_put_options(),
        )?;
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(result)
    }

    pub async fn write_edge(&self, mutation: EdgeMutation) -> Result<CommitResult> {
        validate_component("cell_id", &mutation.cell_id)?;
        validate_component("edge_type", &mutation.edge_type)?;
        validate_component("idempotency_key", &mutation.idempotency_key)?;
        self.ensure_write_authority(&mutation.cell_id, "write_edge")?;

        let span = write_txn_span(&mutation.cell_id, Some(&mutation.edge_type));
        async {
            let mut retries = WriteRetryCount::new();
            let _permit = self
                .acquire_graph_write_permit("write_edge")
                .instrument(
                    tracing::info_span!("shard.write_permit", hydradb.cell_id = %mutation.cell_id),
                )
                .await?;
            let _writer = self
                .lock_writer_lane(&mutation.cell_id)
                .instrument(
                    tracing::info_span!("shard.writer_lane", hydradb.cell_id = %mutation.cell_id),
                )
                .await;
            for attempt in 0..GRAPH_TXN_MAX_RETRIES {
                match self.write_edge_txn(&mutation).await {
                    Err(err)
                        if is_retryable_write_conflict(&err)
                            && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                    {
                        self.operation_metrics
                            .write_retries
                            .fetch_add(1, Ordering::Relaxed);
                        retries.note_retry();
                        tokio::task::yield_now().await;
                    }
                    Ok(result) => {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::Span::current().record("hydradb.commit_epoch", result.epoch);
                        return Ok(result);
                    }
                    result => return result.inspect_err(record_error_class),
                }
            }
            Err(GraphError::RetryExhausted {
                operation: "graph transaction",
                attempts: GRAPH_TXN_MAX_RETRIES,
            })
            .inspect_err(record_error_class)
        }
        .instrument(span)
        .await
    }

    pub(crate) async fn write_edge_txn(&self, mutation: &EdgeMutation) -> Result<CommitResult> {
        let lock = self
            .acquire_local_write_guard(&mutation.cell_id, "write_edge")
            .await?;
        let result = self.write_edge_txn_locked(mutation).await;
        finish_local_write(lock, result).await
    }

    async fn write_edge_txn_locked(&self, mutation: &EdgeMutation) -> Result<CommitResult> {
        self.write_edge_txn_locked_with_metadata(
            mutation,
            &[],
            &EdgeMetadata::default(),
            "write_edge",
        )
        .await
    }

    pub async fn write_edge_with_vertex_metadata(
        &self,
        mutation: EdgeMutation,
        src_metadata: VertexMetadata,
        dst_metadata: VertexMetadata,
    ) -> Result<CommitResult> {
        validate_component("cell_id", &mutation.cell_id)?;
        validate_component("edge_type", &mutation.edge_type)?;
        validate_component("idempotency_key", &mutation.idempotency_key)?;
        validate_vertex_metadata(&src_metadata)?;
        validate_vertex_metadata(&dst_metadata)?;
        self.ensure_write_authority(&mutation.cell_id, "write_edge_with_vertex_metadata")?;

        let metadata_updates = coalesce_vertex_metadata_updates([
            (mutation.src, src_metadata),
            (mutation.dst, dst_metadata),
        ])?;
        let _permit = self
            .acquire_graph_write_permit("write_edge_with_vertex_metadata")
            .instrument(
                tracing::info_span!("shard.write_permit", hydradb.cell_id = %mutation.cell_id),
            )
            .await?;
        let _writer = self
            .lock_writer_lane(&mutation.cell_id)
            .instrument(
                tracing::info_span!("shard.writer_lane", hydradb.cell_id = %mutation.cell_id),
            )
            .await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .write_edge_with_vertex_metadata_txn(&mutation, &metadata_updates)
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(result) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(result);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    async fn write_edge_with_vertex_metadata_txn(
        &self,
        mutation: &EdgeMutation,
        metadata_updates: &[(VertexId, VertexMetadata)],
    ) -> Result<CommitResult> {
        let lock = self
            .acquire_local_write_guard(&mutation.cell_id, "write_edge_with_vertex_metadata")
            .await?;
        let result = self
            .write_edge_txn_locked_with_metadata(
                mutation,
                metadata_updates,
                &EdgeMetadata::default(),
                "write_edge_with_vertex_metadata",
            )
            .await;
        finish_local_write(lock, result).await
    }

    pub async fn write_edge_with_full_metadata(
        &self,
        mutation: EdgeMutation,
        src_metadata: VertexMetadata,
        dst_metadata: VertexMetadata,
        edge_metadata: EdgeMetadata,
    ) -> Result<CommitResult> {
        validate_component("cell_id", &mutation.cell_id)?;
        validate_component("edge_type", &mutation.edge_type)?;
        validate_component("idempotency_key", &mutation.idempotency_key)?;
        validate_vertex_metadata(&src_metadata)?;
        validate_vertex_metadata(&dst_metadata)?;
        validate_edge_metadata(&edge_metadata)?;
        self.ensure_write_authority(&mutation.cell_id, "write_edge_with_full_metadata")?;

        let metadata_updates = coalesce_vertex_metadata_updates([
            (mutation.src, src_metadata),
            (mutation.dst, dst_metadata),
        ])?;
        let _permit = self
            .acquire_graph_write_permit("write_edge_with_full_metadata")
            .instrument(
                tracing::info_span!("shard.write_permit", hydradb.cell_id = %mutation.cell_id),
            )
            .await?;
        let _writer = self
            .lock_writer_lane(&mutation.cell_id)
            .instrument(
                tracing::info_span!("shard.writer_lane", hydradb.cell_id = %mutation.cell_id),
            )
            .await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .write_edge_with_full_metadata_txn(&mutation, &metadata_updates, &edge_metadata)
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(result) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(result);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    async fn write_edge_with_full_metadata_txn(
        &self,
        mutation: &EdgeMutation,
        metadata_updates: &[(VertexId, VertexMetadata)],
        edge_metadata: &EdgeMetadata,
    ) -> Result<CommitResult> {
        let lock = self
            .acquire_local_write_guard(&mutation.cell_id, "write_edge_with_full_metadata")
            .await?;
        let result = self
            .write_edge_txn_locked_with_metadata(
                mutation,
                metadata_updates,
                edge_metadata,
                "write_edge_with_full_metadata",
            )
            .await;
        finish_local_write(lock, result).await
    }

    async fn write_edge_txn_locked_with_metadata(
        &self,
        mutation: &EdgeMutation,
        metadata_updates: &[(VertexId, VertexMetadata)],
        edge_metadata: &EdgeMetadata,
        operation: &'static str,
    ) -> Result<CommitResult> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, &mutation.cell_id, operation)
            .instrument(
                tracing::info_span!("write.fence_validate", hydradb.cell_id = %mutation.cell_id),
            )
            .await?;
        let idem_key = keys::idempotency(&mutation.cell_id, "create", &mutation.idempotency_key);

        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_commit_idempotency(&idem_key, mutation, &value);
        }

        let current_epoch = txn.seqnum();
        let existing_edge_epoch = edge_epoch_at_txn(
            &txn,
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
            current_epoch,
        )
        .await?;

        let mut changed_metadata = Vec::new();
        for (vertex_id, requested) in metadata_updates {
            let vertex_key = keys::vertex(&mutation.cell_id, *vertex_id);
            let previous = match read_txn_remote(&txn, &vertex_key).await? {
                Some(value) => decode_vertex_metadata(&vertex_key, &value)?,
                None => VertexMetadata::default(),
            };
            let next = merge_vertex_metadata(&previous, requested);
            if previous != next {
                changed_metadata.push((*vertex_id, previous, next));
            }
        }
        let edge_metadata_key = keys::edge_metadata(
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
        );
        let previous_edge_metadata = match read_txn_remote(&txn, &edge_metadata_key).await? {
            Some(value) => decode_edge_metadata(&edge_metadata_key, &value)?,
            None => EdgeMetadata::default(),
        };
        let next_edge_metadata = merge_edge_metadata(&previous_edge_metadata, edge_metadata);
        let edge_metadata_changed = previous_edge_metadata != next_edge_metadata;

        if let Some(existing_epoch) = existing_edge_epoch {
            if changed_metadata.is_empty() && !edge_metadata_changed {
                let result = CommitResult {
                    epoch: existing_epoch,
                    already_existed: true,
                };
                txn.counted_put_with_options(
                    idem_key.as_bytes(),
                    encode_commit_idempotency(mutation, &result),
                    &crate::codec::idempotency_put_options(),
                )?;
                commit_txn_traced(
                    txn,
                    self.await_durable_writes,
                    &mutation.cell_id,
                    &mutation.edge_type,
                    result.epoch,
                )
                .await?;
                return Ok(result);
            }
        }

        let epoch = current_epoch
            .checked_add(1)
            .ok_or_else(|| GraphError::CorruptValue {
                key: "storage_sequence".to_string(),
                reason: "epoch overflow".to_string(),
            })?;
        let result = CommitResult {
            epoch,
            already_existed: existing_edge_epoch.is_some(),
        };
        for (vertex_id, previous, next) in &changed_metadata {
            apply_vertex_metadata_update_txn(
                &txn,
                &mutation.cell_id,
                *vertex_id,
                previous,
                next,
                epoch,
            )
            .await?;
        }
        if edge_metadata_changed {
            apply_edge_metadata_update_txn(
                &txn,
                EdgeMetadataTarget {
                    cell_id: &mutation.cell_id,
                    edge_type: &mutation.edge_type,
                    src: mutation.src,
                    dst: mutation.dst,
                },
                &previous_edge_metadata,
                &next_edge_metadata,
                epoch,
            )
            .await?;
        }
        if existing_edge_epoch.is_some() {
            txn.counted_put_with_options(
                idem_key.as_bytes(),
                encode_commit_idempotency(mutation, &result),
                &crate::codec::idempotency_put_options(),
            )?;
            commit_txn_traced(
                txn,
                self.await_durable_writes,
                &mutation.cell_id,
                &mutation.edge_type,
                epoch,
            )
            .await?;
            return Ok(result);
        }

        let record = EdgeRecord {
            cell_id: mutation.cell_id.clone(),
            edge_type: mutation.edge_type.clone(),
            src: mutation.src,
            dst: mutation.dst,
        };
        let edge_value = encode_edge_record(&record);
        self.mark_topology_change_txn(
            &txn,
            &mutation.cell_id,
            &mutation.edge_type,
            epoch,
            &[(mutation.src, mutation.dst, true)],
        )
        .await?;
        let out_degree_key = keys::degree_out(&mutation.cell_id, &mutation.edge_type, mutation.src);
        let out_degree = read_counter_txn(&txn, &out_degree_key).await? + 1;
        let in_degree = if self.writes_reverse_index() {
            let in_degree_key =
                keys::degree_in(&mutation.cell_id, &mutation.edge_type, mutation.dst);
            let in_degree = read_counter_txn(&txn, &in_degree_key).await? + 1;
            Some((in_degree_key, in_degree))
        } else {
            None
        };

        txn.counted_put(
            keys::out_edge(
                &mutation.cell_id,
                &mutation.edge_type,
                mutation.src,
                mutation.dst,
            )
            .as_bytes(),
            &edge_value,
        )?;
        if self.writes_reverse_index() {
            txn.counted_put(
                keys::in_edge(
                    &mutation.cell_id,
                    &mutation.edge_type,
                    mutation.dst,
                    mutation.src,
                )
                .as_bytes(),
                &edge_value,
            )?;
        }
        txn.counted_put(out_degree_key.as_bytes(), encode_u64(out_degree))?;
        if let Some((in_degree_key, in_degree)) = in_degree {
            txn.counted_put(in_degree_key.as_bytes(), encode_u64(in_degree))?;
        }
        txn.counted_put_with_options(
            idem_key.as_bytes(),
            encode_commit_idempotency(mutation, &result),
            &crate::codec::idempotency_put_options(),
        )?;

        commit_txn_traced(
            txn,
            self.await_durable_writes,
            &mutation.cell_id,
            &mutation.edge_type,
            epoch,
        )
        .await?;
        Ok(result)
    }

    pub async fn delete_edges_batch(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
    ) -> Result<EdgeDeleteBatchResult> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        validate_component("idempotency_key", idempotency_key)?;
        let mut edges: Vec<_> = edges.into_iter().collect();
        ensure_limit(
            "delete_edges_batch",
            edges.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        edges.sort_unstable();
        edges.dedup();
        let mutations = edges.into_iter().map(|(src, dst)| EdgeMutation {
            cell_id: cell_id.to_string(),
            edge_type: edge_type.to_string(),
            src,
            dst,
            idempotency_key: format!("{idempotency_key}-{src:020}-{dst:020}"),
        });
        self.delete_edge_mutations_batch(cell_id, mutations).await
    }

    pub async fn delete_edges_batch_chunked(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
        chunk_size: usize,
    ) -> Result<EdgeDeleteBatchResult> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        validate_component("idempotency_key", idempotency_key)?;
        if chunk_size == 0 {
            return Err(GraphError::CorruptValue {
                key: "delete_edges_batch_chunk_size".to_string(),
                reason: "chunk size must be greater than zero".to_string(),
            });
        }
        ensure_limit(
            "delete_edges_batch_chunk_size",
            chunk_size as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;

        let mut start_epoch: Option<StorageSequence> = None;
        let mut end_epoch = self.current_epoch(cell_id).await?;
        let mut deleted = 0_u64;
        let mut already_deleted = 0_u64;
        let mut results = Vec::new();
        let mut chunk_id = 0_usize;
        let mut chunk = Vec::with_capacity(chunk_size);
        for edge in edges {
            chunk.push(edge);
            if chunk.len() < chunk_size {
                continue;
            }
            let result = self
                .delete_edges_batch(
                    cell_id,
                    edge_type,
                    chunk.drain(..),
                    &format!("{idempotency_key}-chunk-{chunk_id:020}"),
                )
                .await?;
            if result.deleted > 0 {
                start_epoch = Some(
                    start_epoch.map_or(result.start_epoch, |epoch| epoch.min(result.start_epoch)),
                );
            }
            end_epoch = end_epoch.max(result.end_epoch);
            deleted = deleted.saturating_add(result.deleted);
            already_deleted = already_deleted.saturating_add(result.already_deleted);
            results.extend(result.results);
            chunk_id += 1;
        }
        if !chunk.is_empty() {
            let result = self
                .delete_edges_batch(
                    cell_id,
                    edge_type,
                    chunk.drain(..),
                    &format!("{idempotency_key}-chunk-{chunk_id:020}"),
                )
                .await?;
            if result.deleted > 0 {
                start_epoch = Some(
                    start_epoch.map_or(result.start_epoch, |epoch| epoch.min(result.start_epoch)),
                );
            }
            end_epoch = end_epoch.max(result.end_epoch);
            deleted = deleted.saturating_add(result.deleted);
            already_deleted = already_deleted.saturating_add(result.already_deleted);
            results.extend(result.results);
        }

        Ok(EdgeDeleteBatchResult {
            start_epoch: start_epoch.unwrap_or(end_epoch),
            end_epoch,
            deleted,
            already_deleted,
            results,
        })
    }

    pub async fn delete_edge_mutations_batch(
        &self,
        cell_id: &str,
        mutations: impl IntoIterator<Item = EdgeMutation>,
    ) -> Result<EdgeDeleteBatchResult> {
        self.delete_edge_mutations_batch_named(cell_id, mutations, false)
            .await
    }

    /// `delete_edge_mutations_batch`, whose endpoints a client `UNWIND` batch
    /// may name by Cypher integer `id`s (`ensure_integer_ids_pinned_txn`).
    pub(crate) async fn delete_edge_mutations_batch_named(
        &self,
        cell_id: &str,
        mutations: impl IntoIterator<Item = EdgeMutation>,
        integer_ids_pinned: bool,
    ) -> Result<EdgeDeleteBatchResult> {
        validate_component("cell_id", cell_id)?;
        self.ensure_write_authority(cell_id, "delete_edge_mutations_batch")?;

        let mutations: Vec<_> = mutations.into_iter().collect();
        if mutations.is_empty() {
            let epoch = self.current_epoch(cell_id).await?;
            return Ok(EdgeDeleteBatchResult {
                start_epoch: epoch,
                end_epoch: epoch,
                deleted: 0,
                already_deleted: 0,
                results: Vec::new(),
            });
        }
        ensure_limit(
            "delete_edge_mutations_batch",
            mutations.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        validate_edge_mutations_for_cell(cell_id, &mutations, "delete_edge_mutations_batch")?;
        validate_unique_delete_mutation_identities(&mutations)?;

        let span = write_txn_span(cell_id, common_edge_type(&mutations));
        async {
            let mut retries = WriteRetryCount::new();
            let _permit = self
                .acquire_graph_write_permit("delete_edge_mutations_batch")
                .instrument(tracing::info_span!("shard.write_permit", hydradb.cell_id = %cell_id))
                .await?;
            let _writer = self
                .lock_writer_lane(cell_id)
                .instrument(tracing::info_span!("shard.writer_lane", hydradb.cell_id = %cell_id))
                .await;
            for attempt in 0..GRAPH_TXN_MAX_RETRIES {
                match self
                    .delete_edge_mutations_batch_txn(cell_id, &mutations, integer_ids_pinned)
                    .await
                {
                    Err(err)
                        if is_retryable_write_conflict(&err)
                            && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                    {
                        self.operation_metrics
                            .write_retries
                            .fetch_add(1, Ordering::Relaxed);
                        retries.note_retry();
                        tokio::task::yield_now().await;
                    }
                    Ok(result) => {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::Span::current().record("hydradb.commit_epoch", result.end_epoch);
                        return Ok(result);
                    }
                    result => return result.inspect_err(record_error_class),
                }
            }
            Err(GraphError::RetryExhausted {
                operation: "graph transaction",
                attempts: GRAPH_TXN_MAX_RETRIES,
            })
            .inspect_err(record_error_class)
        }
        .instrument(span)
        .await
    }

    #[cfg(feature = "opencypher")]
    pub(crate) async fn reserve_edge_delete_noops_batch(
        &self,
        cell_id: &str,
        mutations: impl IntoIterator<Item = EdgeMutation>,
    ) -> Result<()> {
        validate_component("cell_id", cell_id)?;
        self.ensure_write_authority(cell_id, "reserve_edge_delete_noops_batch")?;

        let mutations: Vec<_> = mutations.into_iter().collect();
        if mutations.is_empty() {
            return Ok(());
        }
        ensure_limit(
            "reserve_edge_delete_noops_batch",
            mutations.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        validate_edge_mutations_for_cell(cell_id, &mutations, "reserve_edge_delete_noops_batch")?;
        validate_unique_delete_mutation_identities(&mutations)?;

        let _permit = self
            .acquire_graph_write_permit("reserve_edge_delete_noops_batch")
            .await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .reserve_edge_delete_noops_batch_txn(cell_id, &mutations)
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(()) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    #[cfg(feature = "opencypher")]
    async fn reserve_edge_delete_noops_batch_txn(
        &self,
        cell_id: &str,
        mutations: &[EdgeMutation],
    ) -> Result<()> {
        let lock = self
            .acquire_local_write_guard(cell_id, "reserve_edge_delete_noops_batch")
            .await?;
        let result = self
            .reserve_edge_delete_noops_batch_txn_locked(cell_id, mutations)
            .await;
        finish_local_write(lock, result).await
    }

    #[cfg(feature = "opencypher")]
    async fn reserve_edge_delete_noops_batch_txn_locked(
        &self,
        cell_id: &str,
        mutations: &[EdgeMutation],
    ) -> Result<()> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "reserve_edge_delete_noops_batch")
            .await?;
        let current_epoch = txn.seqnum();

        for mutation in mutations {
            let idem_key = keys::idempotency(cell_id, "delete", &mutation.idempotency_key);
            if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
                decode_delete_idempotency(&idem_key, mutation, &value)?;
                continue;
            }
            txn.counted_put_with_options(
                idem_key.as_bytes(),
                encode_delete_idempotency(
                    mutation,
                    &DeleteResult {
                        epoch: current_epoch,
                        deleted: false,
                    },
                ),
                &crate::codec::idempotency_put_options(),
            )?;
        }

        commit_txn_strict(txn, self.await_durable_writes).await
    }

    async fn delete_edge_mutations_batch_txn(
        &self,
        cell_id: &str,
        mutations: &[EdgeMutation],
        integer_ids_pinned: bool,
    ) -> Result<EdgeDeleteBatchResult> {
        let lock = self
            .acquire_local_write_guard(cell_id, "delete_edge_mutations_batch")
            .await?;
        let result = self
            .delete_edge_mutations_batch_txn_locked(cell_id, mutations, integer_ids_pinned)
            .await
            .map(|(batch, _)| batch);
        finish_local_write(lock, result).await
    }

    async fn delete_edge_mutations_batch_txn_locked(
        &self,
        cell_id: &str,
        mutations: &[EdgeMutation],
        integer_ids_pinned: bool,
    ) -> Result<(EdgeDeleteBatchResult, u64)> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "delete_edge_mutations_batch")
            .instrument(tracing::info_span!("write.fence_validate", hydradb.cell_id = %cell_id))
            .await?;
        if integer_ids_pinned {
            self.ensure_integer_ids_pinned_txn(&txn, cell_id).await?;
        }

        let current_epoch = txn.seqnum();
        let commit_epoch =
            current_epoch
                .checked_add(1)
                .ok_or_else(|| GraphError::CorruptValue {
                    key: "storage_sequence".to_string(),
                    reason: "SlateDB storage sequence overflow during edge delete batch"
                        .to_string(),
                })?;
        let mut next_epoch = current_epoch;
        let mut results = Vec::with_capacity(mutations.len());
        let mut deleted = 0_u64;
        let mut already_deleted = 0_u64;
        let mut relationships_deleted = 0_u64;
        let mut out_decrements = BTreeMap::<(String, VertexId), u64>::new();
        let mut in_decrements = BTreeMap::<(String, VertexId), u64>::new();
        let mut segment_edges_by_type_src =
            BTreeMap::<(String, VertexId), BTreeMap<VertexId, StorageSequence>>::new();
        let write_reverse_index = self.writes_reverse_index();
        // Prefetched only when every edge and key in the batch is distinct:
        // a repeat must read what the batch already wrote.
        let distinct = mutations
            .iter()
            .map(|mutation| (mutation.edge_type.as_str(), mutation.src, mutation.dst))
            .collect::<BTreeSet<_>>()
            .len()
            == mutations.len()
            && mutations
                .iter()
                .map(|mutation| mutation.idempotency_key.as_str())
                .collect::<BTreeSet<_>>()
                .len()
                == mutations.len();
        let reads = if distinct && mutations.len() > 1 {
            DeleteBatchReads::load(&txn, cell_id, mutations).await?
        } else {
            DeleteBatchReads::default()
        };

        for mutation in mutations {
            let idem_key = keys::idempotency(cell_id, "delete", &mutation.idempotency_key);
            if let Some(value) = reads.get(&txn, &idem_key).await? {
                let result = decode_delete_idempotency(&idem_key, mutation, &value)?;
                if result.deleted {
                    deleted = deleted.saturating_add(1);
                } else {
                    already_deleted = already_deleted.saturating_add(1);
                }
                results.push(result);
                continue;
            }

            let edge_key = keys::out_edge(cell_id, &mutation.edge_type, mutation.src, mutation.dst);
            let canonical = match reads.get(&txn, &edge_key).await? {
                Some(value) => Some(decode_edge_record(&edge_key, &value)?),
                None => None,
            };
            let segment_epoch = if canonical.is_none() && !write_reverse_index {
                let cache_key = (mutation.edge_type.clone(), mutation.src);
                match segment_edges_by_type_src.get(&cache_key) {
                    Some(edges) => edges.get(&mutation.dst).copied(),
                    None => {
                        let edges = out_segment_edges_for_src_txn(
                            &txn,
                            cell_id,
                            &mutation.edge_type,
                            mutation.src,
                            current_epoch,
                        )
                        .await?;
                        let epoch = edges.get(&mutation.dst).copied();
                        segment_edges_by_type_src.insert(cache_key, edges);
                        epoch
                    }
                }
            } else {
                None
            };

            if canonical.is_none() && segment_epoch.is_none() {
                let result = DeleteResult {
                    epoch: current_epoch,
                    deleted: false,
                };
                txn.counted_put_with_options(
                    idem_key.as_bytes(),
                    encode_delete_idempotency(mutation, &result),
                    &crate::codec::idempotency_put_options(),
                )?;
                already_deleted = already_deleted.saturating_add(1);
                results.push(result);
                continue;
            }

            next_epoch = commit_epoch;
            let result = DeleteResult {
                epoch: next_epoch,
                deleted: true,
            };
            self.mark_topology_change_txn(
                &txn,
                cell_id,
                &mutation.edge_type,
                next_epoch,
                &[(mutation.src, mutation.dst, false)],
            )
            .await?;
            let edge_metadata_key =
                keys::edge_metadata(cell_id, &mutation.edge_type, mutation.src, mutation.dst);
            let previous_edge_metadata = match reads.get(&txn, &edge_metadata_key).await? {
                Some(value) => decode_edge_metadata(&edge_metadata_key, &value)?,
                None => EdgeMetadata::default(),
            };
            let record_prefix = keys::relationship_edge_prefix(
                cell_id,
                &mutation.edge_type,
                mutation.src,
                mutation.dst,
            );
            let deleted_relationships = match reads.records.get(&record_prefix) {
                Some(entries) => {
                    let records = entries
                        .iter()
                        .map(|kv| {
                            decode_relationship_record(&String::from_utf8_lossy(&kv.key), &kv.value)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let count_key = keys::relationship_count(
                        cell_id,
                        &mutation.edge_type,
                        mutation.src,
                        mutation.dst,
                    );
                    let before = match reads.get(&txn, &count_key).await? {
                        Some(value) => decode_u64(&count_key, &value)?,
                        None => 0,
                    };
                    delete_relationship_records_txn(&txn, mutation, &records, before).await?
                }
                None => {
                    delete_relationships_for_structural_edge_txn(&txn, mutation, current_epoch)
                        .await?
                }
            };
            relationships_deleted = relationships_deleted.saturating_add(deleted_relationships);
            if deleted_relationships == 0 {
                // An edge without a record was one relationship to Cypher.
                crate::core::state::count_write(|counters| counters.relationships_deleted += 1);
            }
            if !previous_edge_metadata.properties.is_empty() {
                apply_edge_metadata_update_txn(
                    &txn,
                    EdgeMetadataTarget {
                        cell_id,
                        edge_type: &mutation.edge_type,
                        src: mutation.src,
                        dst: mutation.dst,
                    },
                    &previous_edge_metadata,
                    &EdgeMetadata::default(),
                    next_epoch,
                )
                .await?;
            }

            if canonical.is_some() {
                txn.counted_delete(
                    keys::edge(cell_id, &mutation.edge_type, mutation.src, mutation.dst).as_bytes(),
                )?;
                txn.counted_delete(edge_key.as_bytes())?;
                if write_reverse_index {
                    txn.counted_delete(
                        keys::in_edge(cell_id, &mutation.edge_type, mutation.dst, mutation.src)
                            .as_bytes(),
                    )?;
                }
                if write_reverse_index {
                    *in_decrements
                        .entry((mutation.edge_type.clone(), mutation.dst))
                        .or_insert(0) += 1;
                }
            } else {
                txn.counted_put(
                    keys::out_segment_tombstone(
                        cell_id,
                        &mutation.edge_type,
                        mutation.src,
                        mutation.dst,
                    )
                    .as_bytes(),
                    encode_u64(next_epoch),
                )?;
            }
            *out_decrements
                .entry((mutation.edge_type.clone(), mutation.src))
                .or_insert(0) += 1;
            txn.counted_put_with_options(
                idem_key.as_bytes(),
                encode_delete_idempotency(mutation, &result),
                &crate::codec::idempotency_put_options(),
            )?;
            deleted = deleted.saturating_add(1);
            results.push(result);
        }
        for ((edge_type, src), decrement) in out_decrements {
            let key = keys::degree_out(cell_id, &edge_type, src);
            let base = read_counter_txn(&txn, &key).await?;
            txn.counted_put(key.as_bytes(), encode_u64(base.saturating_sub(decrement)))?;
        }
        if write_reverse_index {
            for ((edge_type, dst), decrement) in in_decrements {
                let key = keys::degree_in(cell_id, &edge_type, dst);
                let base = read_counter_txn(&txn, &key).await?;
                txn.counted_put(key.as_bytes(), encode_u64(base.saturating_sub(decrement)))?;
            }
        }
        let deleted_start_epoch = results
            .iter()
            .filter(|result| result.deleted)
            .map(|result| result.epoch)
            .min();
        let deleted_end_epoch = results
            .iter()
            .filter(|result| result.deleted)
            .map(|result| result.epoch)
            .max();
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok((
            EdgeDeleteBatchResult {
                start_epoch: deleted_start_epoch.unwrap_or(current_epoch),
                end_epoch: deleted_end_epoch.unwrap_or(next_epoch),
                deleted,
                already_deleted,
                results,
            },
            relationships_deleted,
        ))
    }

    pub async fn delete_edge(&self, mutation: EdgeMutation) -> Result<DeleteResult> {
        validate_component("cell_id", &mutation.cell_id)?;
        validate_component("edge_type", &mutation.edge_type)?;
        validate_component("idempotency_key", &mutation.idempotency_key)?;
        self.ensure_write_authority(&mutation.cell_id, "delete_edge")?;

        let span = write_txn_span(&mutation.cell_id, Some(&mutation.edge_type));
        async {
            let mut retries = WriteRetryCount::new();
            let _permit = self.acquire_graph_write_permit("delete_edge").await?;
            let _writer = self.lock_writer_lane(&mutation.cell_id).await;
            for attempt in 0..GRAPH_TXN_MAX_RETRIES {
                match self.delete_edge_txn(&mutation).await {
                    Err(err)
                        if is_retryable_write_conflict(&err)
                            && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                    {
                        self.operation_metrics
                            .write_retries
                            .fetch_add(1, Ordering::Relaxed);
                        retries.note_retry();
                        tokio::task::yield_now().await;
                    }
                    Ok(result) => {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::Span::current().record("hydradb.commit_epoch", result.epoch);
                        return Ok(result);
                    }
                    result => return result.inspect_err(record_error_class),
                }
            }
            Err(GraphError::RetryExhausted {
                operation: "graph transaction",
                attempts: GRAPH_TXN_MAX_RETRIES,
            })
            .inspect_err(record_error_class)
        }
        .instrument(span)
        .await
    }

    pub(crate) async fn delete_edge_txn(&self, mutation: &EdgeMutation) -> Result<DeleteResult> {
        let lock = self
            .acquire_local_write_guard(&mutation.cell_id, "delete_edge")
            .await?;
        let result = self.delete_edge_txn_locked(mutation).await;
        finish_local_write(lock, result).await
    }

    async fn delete_edge_txn_locked(&self, mutation: &EdgeMutation) -> Result<DeleteResult> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, &mutation.cell_id, "delete_edge")
            .await?;
        let idem_key = keys::idempotency(&mutation.cell_id, "delete", &mutation.idempotency_key);

        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_delete_idempotency(&idem_key, mutation, &value);
        }

        let canonical_key = keys::edge(
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
        );
        let edge_key = keys::out_edge(
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
        );

        let Some(existing) = read_txn_remote(&txn, &edge_key).await? else {
            let current_epoch = txn.seqnum();
            let segment_edge = if self.writes_reverse_index() {
                None
            } else {
                self.out_segment_edge_record_at(
                    &mutation.cell_id,
                    &mutation.edge_type,
                    mutation.src,
                    mutation.dst,
                    current_epoch,
                )
                .await?
            };
            let Some((segment_sequence, _segment_edge)) = segment_edge else {
                let result = DeleteResult {
                    epoch: current_epoch,
                    deleted: false,
                };
                txn.counted_put_with_options(
                    idem_key.as_bytes(),
                    encode_delete_idempotency(mutation, &result),
                    &crate::codec::idempotency_put_options(),
                )?;
                commit_txn_traced(
                    txn,
                    self.await_durable_writes,
                    &mutation.cell_id,
                    &mutation.edge_type,
                    current_epoch,
                )
                .await?;
                return Ok(result);
            };
            let tombstone_key = keys::out_segment_tombstone(
                &mutation.cell_id,
                &mutation.edge_type,
                mutation.src,
                mutation.dst,
            );
            if let Some(value) = read_txn_remote(&txn, &tombstone_key).await? {
                let tombstone_epoch = decode_u64(&tombstone_key, &value)?;
                if !segment_edge_visible(segment_sequence, Some(tombstone_epoch)) {
                    let result = DeleteResult {
                        epoch: current_epoch,
                        deleted: false,
                    };
                    txn.counted_put_with_options(
                        idem_key.as_bytes(),
                        encode_delete_idempotency(mutation, &result),
                        &crate::codec::idempotency_put_options(),
                    )?;
                    commit_txn_traced(
                        txn,
                        self.await_durable_writes,
                        &mutation.cell_id,
                        &mutation.edge_type,
                        current_epoch,
                    )
                    .await?;
                    return Ok(result);
                }
            }
            let epoch = current_epoch
                .checked_add(1)
                .ok_or_else(|| GraphError::CorruptValue {
                    key: "storage_sequence".to_string(),
                    reason: "epoch overflow".to_string(),
                })?;
            let result = DeleteResult {
                epoch,
                deleted: true,
            };
            self.mark_topology_change_txn(
                &txn,
                &mutation.cell_id,
                &mutation.edge_type,
                epoch,
                &[(mutation.src, mutation.dst, false)],
            )
            .await?;
            let out_degree_key =
                keys::degree_out(&mutation.cell_id, &mutation.edge_type, mutation.src);
            let out_degree = read_counter_txn(&txn, &out_degree_key)
                .await?
                .saturating_sub(1);
            let edge_metadata_key = keys::edge_metadata(
                &mutation.cell_id,
                &mutation.edge_type,
                mutation.src,
                mutation.dst,
            );
            let previous_edge_metadata = match read_txn_remote(&txn, &edge_metadata_key).await? {
                Some(value) => decode_edge_metadata(&edge_metadata_key, &value)?,
                None => EdgeMetadata::default(),
            };

            delete_relationships_for_structural_edge_txn(&txn, mutation, current_epoch).await?;
            if !previous_edge_metadata.properties.is_empty() {
                apply_edge_metadata_update_txn(
                    &txn,
                    EdgeMetadataTarget {
                        cell_id: &mutation.cell_id,
                        edge_type: &mutation.edge_type,
                        src: mutation.src,
                        dst: mutation.dst,
                    },
                    &previous_edge_metadata,
                    &EdgeMetadata::default(),
                    epoch,
                )
                .await?;
            }
            txn.counted_put(tombstone_key.as_bytes(), encode_u64(epoch))?;
            txn.counted_put(out_degree_key.as_bytes(), encode_u64(out_degree))?;
            txn.counted_put_with_options(
                idem_key.as_bytes(),
                encode_delete_idempotency(mutation, &result),
                &crate::codec::idempotency_put_options(),
            )?;
            commit_txn_traced(
                txn,
                self.await_durable_writes,
                &mutation.cell_id,
                &mutation.edge_type,
                epoch,
            )
            .await?;
            return Ok(result);
        };

        decode_edge_record(&edge_key, &existing)?;
        let epoch = next_epoch_txn(&txn, &mutation.cell_id).await?;
        let result = DeleteResult {
            epoch,
            deleted: true,
        };
        self.mark_topology_change_txn(
            &txn,
            &mutation.cell_id,
            &mutation.edge_type,
            epoch,
            &[(mutation.src, mutation.dst, false)],
        )
        .await?;

        let out_degree_key = keys::degree_out(&mutation.cell_id, &mutation.edge_type, mutation.src);
        let out_degree = read_counter_txn(&txn, &out_degree_key)
            .await?
            .saturating_sub(1);
        let in_degree = if self.writes_reverse_index() {
            let in_degree_key =
                keys::degree_in(&mutation.cell_id, &mutation.edge_type, mutation.dst);
            let in_degree = read_counter_txn(&txn, &in_degree_key)
                .await?
                .saturating_sub(1);
            Some((in_degree_key, in_degree))
        } else {
            None
        };
        let edge_metadata_key = keys::edge_metadata(
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
        );
        let previous_edge_metadata = match read_txn_remote(&txn, &edge_metadata_key).await? {
            Some(value) => decode_edge_metadata(&edge_metadata_key, &value)?,
            None => EdgeMetadata::default(),
        };

        delete_relationships_for_structural_edge_txn(&txn, mutation, epoch.saturating_sub(1))
            .await?;
        if !previous_edge_metadata.properties.is_empty() {
            apply_edge_metadata_update_txn(
                &txn,
                EdgeMetadataTarget {
                    cell_id: &mutation.cell_id,
                    edge_type: &mutation.edge_type,
                    src: mutation.src,
                    dst: mutation.dst,
                },
                &previous_edge_metadata,
                &EdgeMetadata::default(),
                epoch,
            )
            .await?;
        }
        txn.counted_delete(canonical_key.as_bytes())?;
        txn.counted_delete(
            keys::out_edge(
                &mutation.cell_id,
                &mutation.edge_type,
                mutation.src,
                mutation.dst,
            )
            .as_bytes(),
        )?;
        txn.counted_delete(
            keys::in_edge(
                &mutation.cell_id,
                &mutation.edge_type,
                mutation.dst,
                mutation.src,
            )
            .as_bytes(),
        )?;
        txn.counted_put(out_degree_key.as_bytes(), encode_u64(out_degree))?;
        if let Some((in_degree_key, in_degree)) = in_degree {
            txn.counted_put(in_degree_key.as_bytes(), encode_u64(in_degree))?;
        }
        txn.counted_put_with_options(
            idem_key.as_bytes(),
            encode_delete_idempotency(mutation, &result),
            &crate::codec::idempotency_put_options(),
        )?;

        commit_txn_traced(
            txn,
            self.await_durable_writes,
            &mutation.cell_id,
            &mutation.edge_type,
            epoch,
        )
        .await?;
        Ok(result)
    }

    pub async fn bulk_import_edges(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
    ) -> Result<BulkImportResult> {
        self.bulk_import_edges_with_options(
            cell_id,
            edge_type,
            edges,
            idempotency_key,
            BulkImportOptions::default(),
        )
        .await
    }

    pub async fn bulk_append_edges_trusted(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
    ) -> Result<BulkImportResult> {
        self.bulk_append_edges_trusted_bounded(
            cell_id,
            edge_type,
            edges,
            idempotency_key,
            DEFAULT_TRUSTED_APPEND_CHUNK_EDGES,
        )
        .await
    }

    pub async fn bulk_append_edges_trusted_bounded(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
        max_edges_per_commit: usize,
    ) -> Result<BulkImportResult> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        validate_component("idempotency_key", idempotency_key)?;
        if max_edges_per_commit == 0 {
            return Err(GraphError::CorruptValue {
                key: "trusted_append_chunk_size".to_string(),
                reason: "chunk size must be greater than zero".to_string(),
            });
        }
        let edges: Vec<_> = edges.into_iter().collect();
        if edges.len() > max_edges_per_commit {
            return self
                .bulk_import_edges_chunked_with_options(
                    cell_id,
                    edge_type,
                    edges,
                    idempotency_key,
                    max_edges_per_commit,
                    BulkImportOptions::checked_batch_append(),
                )
                .await;
        }
        self.bulk_import_edges_with_options(
            cell_id,
            edge_type,
            edges,
            idempotency_key,
            BulkImportOptions::checked_batch_append(),
        )
        .await
    }

    /// Appends outbound adjacency under an explicit operation identity.
    ///
    /// Reusing `idempotency_key` returns the original result without changing
    /// graph state. A different key is a new append intent, even when its
    /// content matches an earlier import, and restores requested edges that
    /// were deleted after that import.
    pub async fn bulk_append_out_adjacency_segment_trusted(
        &self,
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dsts: impl IntoIterator<Item = VertexId>,
        idempotency_key: &str,
    ) -> Result<BulkImportResult> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        validate_component("idempotency_key", idempotency_key)?;
        if self.writes_reverse_index() {
            return Err(GraphError::UnsupportedQuery {
                dialect: "GraphWrite",
                feature: "segment trusted append requires outbound-only index policy".to_string(),
            });
        }
        self.ensure_write_authority(cell_id, "bulk_append_out_adjacency_segment_trusted")?;

        let mut dsts: Vec<_> = dsts.into_iter().collect();
        ensure_limit(
            "bulk_append_out_adjacency_segment_trusted",
            dsts.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        dsts.sort_unstable();
        dsts.dedup();
        let edges: Vec<_> = dsts.iter().copied().map(|dst| (src, dst)).collect();
        let fingerprint = bulk_import_fingerprint(cell_id, edge_type, &edges);

        let _permit = self
            .acquire_graph_write_permit("bulk_append_out_adjacency_segment_trusted")
            .await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .bulk_append_out_adjacency_segment_trusted_txn(
                    cell_id,
                    edge_type,
                    src,
                    &dsts,
                    idempotency_key,
                    fingerprint,
                )
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(result) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(result);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    pub async fn bulk_import_edges_with_options(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
        options: BulkImportOptions,
    ) -> Result<BulkImportResult> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        validate_component("idempotency_key", idempotency_key)?;
        self.ensure_write_authority(cell_id, "bulk_import_edges")?;

        let mut edges: Vec<_> = edges.into_iter().collect();
        ensure_limit(
            "bulk_import_edges",
            edges.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        edges.sort_unstable();
        edges.dedup();
        let fingerprint = bulk_import_fingerprint(cell_id, edge_type, &edges);

        let _permit = self.acquire_graph_write_permit("bulk_import_edges").await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            match self
                .bulk_import_edges_txn(
                    cell_id,
                    edge_type,
                    &edges,
                    idempotency_key,
                    fingerprint,
                    options,
                )
                .await
            {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(result) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(result);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    pub async fn write_edge_mutations_batch(
        &self,
        cell_id: &str,
        mutations: impl IntoIterator<Item = EdgeMutation>,
    ) -> Result<EdgeMutationBatchResult> {
        self.write_edge_mutations_batch_with_endpoint_labels(
            cell_id,
            mutations.into_iter().collect(),
            None,
            "write_edge_mutations_batch",
        )
        .await
    }

    async fn write_edge_mutations_batch_with_endpoint_labels(
        &self,
        cell_id: &str,
        mutations: Vec<EdgeMutation>,
        endpoint_labels: Option<(&str, &str)>,
        operation: &'static str,
    ) -> Result<EdgeMutationBatchResult> {
        validate_component("cell_id", cell_id)?;
        self.ensure_write_authority(cell_id, operation)?;

        if mutations.is_empty() {
            let epoch = self.current_epoch(cell_id).await?;
            return Ok(EdgeMutationBatchResult {
                start_epoch: epoch,
                end_epoch: epoch,
                inserted: 0,
                already_existed: 0,
                results: Vec::new(),
            });
        }
        ensure_limit(
            operation,
            mutations.len() as u64,
            self.limits.max_bulk_import_edges as u64,
        )?;
        for mutation in &mutations {
            validate_component("cell_id", &mutation.cell_id)?;
            validate_component("edge_type", &mutation.edge_type)?;
            validate_component("idempotency_key", &mutation.idempotency_key)?;
            if mutation.cell_id != cell_id {
                return Err(GraphError::CorruptValue {
                    key: format!("cell/{cell_id}/write_edge_mutations_batch"),
                    reason: format!(
                        "batch contains mutation for different cell {}",
                        mutation.cell_id
                    ),
                });
            }
        }

        let span = write_txn_span(cell_id, common_edge_type(&mutations));
        async {
            let mut retries = WriteRetryCount::new();
            let _permit = self
                .acquire_graph_write_permit(operation)
                .instrument(tracing::info_span!("shard.write_permit", hydradb.cell_id = %cell_id))
                .await?;
            let _writer = self
                .lock_writer_lane(cell_id)
                .instrument(tracing::info_span!("shard.writer_lane", hydradb.cell_id = %cell_id))
                .await;
            for attempt in 0..GRAPH_TXN_MAX_RETRIES {
                match self
                    .write_edge_mutations_batch_txn(cell_id, &mutations, operation, endpoint_labels)
                    .await
                {
                    Err(err)
                        if is_retryable_write_conflict(&err)
                            && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                    {
                        self.operation_metrics
                            .write_retries
                            .fetch_add(1, Ordering::Relaxed);
                        retries.note_retry();
                        tokio::task::yield_now().await;
                    }
                    Ok(result) => {
                        self.operation_metrics
                            .write_commits
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::Span::current().record("hydradb.commit_epoch", result.end_epoch);
                        return Ok(result);
                    }
                    result => return result.inspect_err(record_error_class),
                }
            }
            Err(GraphError::RetryExhausted {
                operation: "graph transaction",
                attempts: GRAPH_TXN_MAX_RETRIES,
            })
            .inspect_err(record_error_class)
        }
        .instrument(span)
        .await
    }

    pub async fn ingest_edge_mutations(
        &self,
        cell_id: &str,
        mutations: impl IntoIterator<Item = EdgeMutation>,
        options: EdgeIngestOptions,
    ) -> Result<EdgeIngestResult> {
        validate_component("cell_id", cell_id)?;
        if options.batch_size == 0 {
            return Err(GraphError::CorruptValue {
                key: "edge_ingest_batch_size".to_string(),
                reason: "batch size must be greater than zero".to_string(),
            });
        }
        if self.limits.max_bulk_import_edges == 0 {
            return Err(GraphError::AdmissionRejected {
                operation: "ingest_edge_mutations",
                actual: 1,
                limit: 0,
            });
        }

        let batch_size = options.batch_size.min(self.limits.max_bulk_import_edges);
        let mut chunk = Vec::with_capacity(batch_size);
        let mut start_epoch = None;
        let mut end_epoch = self.current_epoch(cell_id).await?;
        let mut inserted = 0_u64;
        let mut already_existed = 0_u64;
        let mut batches = 0_u64;
        let mut mutations_seen = 0_u64;

        for mutation in mutations {
            mutations_seen = mutations_seen.saturating_add(1);
            chunk.push(mutation);
            if chunk.len() == batch_size {
                let result = self
                    .write_edge_mutations_batch(cell_id, std::mem::take(&mut chunk))
                    .await?;
                merge_ingest_batch(
                    &result,
                    &mut start_epoch,
                    &mut end_epoch,
                    &mut inserted,
                    &mut already_existed,
                    &mut batches,
                );
                chunk = Vec::with_capacity(batch_size);
            }
        }
        if !chunk.is_empty() {
            let result = self.write_edge_mutations_batch(cell_id, chunk).await?;
            merge_ingest_batch(
                &result,
                &mut start_epoch,
                &mut end_epoch,
                &mut inserted,
                &mut already_existed,
                &mut batches,
            );
        }

        Ok(EdgeIngestResult {
            start_epoch: start_epoch.unwrap_or(end_epoch),
            end_epoch,
            inserted,
            already_existed,
            batches,
            mutations: mutations_seen,
        })
    }

    pub(crate) async fn write_edge_mutations_batch_txn(
        &self,
        cell_id: &str,
        mutations: &[EdgeMutation],
        operation: &'static str,
        endpoint_labels: Option<(&str, &str)>,
    ) -> Result<EdgeMutationBatchResult> {
        let lock = self.acquire_local_write_guard(cell_id, operation).await?;
        let result = self
            .write_edge_mutations_batch_txn_locked(cell_id, mutations, operation, endpoint_labels)
            .await;
        finish_local_write(lock, result).await
    }

    async fn write_edge_mutations_batch_txn_locked(
        &self,
        cell_id: &str,
        mutations: &[EdgeMutation],
        operation: &'static str,
        endpoint_labels: Option<(&str, &str)>,
    ) -> Result<EdgeMutationBatchResult> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, operation)
            .instrument(tracing::info_span!("write.fence_validate", hydradb.cell_id = %cell_id))
            .await?;

        let mut idempotency_keys = BTreeSet::new();
        for mutation in mutations {
            if !idempotency_keys.insert(mutation.idempotency_key.clone()) {
                return Err(GraphError::IdempotencyConflict {
                    operation: "create",
                    idempotency_key: mutation.idempotency_key.clone(),
                    reason: "the same key appears twice in one batch",
                });
            }
        }

        let current_epoch = txn.seqnum();
        let commit_epoch =
            current_epoch
                .checked_add(1)
                .ok_or_else(|| GraphError::CorruptValue {
                    key: operation.to_string(),
                    reason: "SlateDB storage sequence overflow during edge mutation batch"
                        .to_string(),
                })?;
        let mut next_epoch = current_epoch;
        let mut results = Vec::with_capacity(mutations.len());
        let mut known_edges = BTreeMap::<(String, VertexId, VertexId), StorageSequence>::new();
        let mut validated_endpoints = BTreeSet::<(VertexId, String)>::new();
        let mut unmatched_endpoints = BTreeSet::<(VertexId, String)>::new();
        let mut segment_edges_by_type_src =
            BTreeMap::<(String, VertexId), BTreeMap<VertexId, StorageSequence>>::new();
        let mut topology_changes = BTreeMap::<String, Vec<(VertexId, VertexId, bool)>>::new();
        let mut out_increments = BTreeMap::<(String, VertexId), u64>::new();
        let mut in_increments = BTreeMap::<(String, VertexId), u64>::new();
        let write_reverse_index = self.writes_reverse_index();
        let mut inserted = 0_u64;
        let mut already_existed = 0_u64;

        for mutation in mutations {
            let idem_key = keys::idempotency(cell_id, "create", &mutation.idempotency_key);
            if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
                let result = decode_commit_idempotency(&idem_key, mutation, &value)?;
                if result.already_existed {
                    already_existed = already_existed.saturating_add(1);
                } else {
                    inserted = inserted.saturating_add(1);
                }
                results.push(result);
                continue;
            }

            if let Some((source_label, destination_label)) = endpoint_labels {
                // An endpoint that is missing or lacks the label matches
                // nothing, so this row creates nothing (and records no
                // idempotency result, so a retry re-evaluates its MATCH); the
                // batch's other rows still apply.
                let mut matched = true;
                for (vertex, label) in [
                    (mutation.src, source_label),
                    (mutation.dst, destination_label),
                ] {
                    let endpoint = (vertex, label.to_string());
                    if unmatched_endpoints.contains(&endpoint) {
                        matched = false;
                        break;
                    }
                    if validated_endpoints.contains(&endpoint) {
                        continue;
                    }
                    let key = keys::vertex(cell_id, vertex);
                    let has_label = match read_txn_remote(&txn, &key).await? {
                        Some(value) => decode_vertex_metadata(&key, &value)?.labels.contains(label),
                        None => false,
                    };
                    if has_label {
                        validated_endpoints.insert(endpoint);
                    } else {
                        unmatched_endpoints.insert(endpoint);
                        matched = false;
                        break;
                    }
                }
                if !matched {
                    continue;
                }
            }

            let identity = (mutation.edge_type.clone(), mutation.src, mutation.dst);
            if let Some(epoch) = known_edges.get(&identity).copied() {
                let result = CommitResult {
                    epoch,
                    already_existed: true,
                };
                txn.counted_put_with_options(
                    idem_key.as_bytes(),
                    encode_commit_idempotency(mutation, &result),
                    &crate::codec::idempotency_put_options(),
                )?;
                already_existed = already_existed.saturating_add(1);
                results.push(result);
                continue;
            }

            let edge_key = keys::out_edge(cell_id, &mutation.edge_type, mutation.src, mutation.dst);
            if let Some(value) = read_txn_remote(&txn, &edge_key).await? {
                decode_edge_record(&edge_key, &value)?;
                let result = CommitResult {
                    epoch: current_epoch,
                    already_existed: true,
                };
                known_edges.insert(identity, current_epoch);
                txn.counted_put_with_options(
                    idem_key.as_bytes(),
                    encode_commit_idempotency(mutation, &result),
                    &crate::codec::idempotency_put_options(),
                )?;
                already_existed = already_existed.saturating_add(1);
                results.push(result);
                continue;
            }

            let segment_cache_key = (mutation.edge_type.clone(), mutation.src);
            let segment_epoch = match segment_edges_by_type_src.get(&segment_cache_key) {
                Some(edges) => edges.get(&mutation.dst).copied(),
                None => {
                    let edges = out_segment_edges_for_src_txn(
                        &txn,
                        cell_id,
                        &mutation.edge_type,
                        mutation.src,
                        current_epoch,
                    )
                    .await?;
                    let epoch = edges.get(&mutation.dst).copied();
                    segment_edges_by_type_src.insert(segment_cache_key, edges);
                    epoch
                }
            };
            if let Some(epoch) = segment_epoch {
                let result = CommitResult {
                    epoch,
                    already_existed: true,
                };
                known_edges.insert(identity, epoch);
                txn.counted_put_with_options(
                    idem_key.as_bytes(),
                    encode_commit_idempotency(mutation, &result),
                    &crate::codec::idempotency_put_options(),
                )?;
                already_existed = already_existed.saturating_add(1);
                results.push(result);
                continue;
            }

            next_epoch = commit_epoch;
            let record = EdgeRecord {
                cell_id: cell_id.to_string(),
                edge_type: mutation.edge_type.clone(),
                src: mutation.src,
                dst: mutation.dst,
            };
            let result = CommitResult {
                epoch: next_epoch,
                already_existed: false,
            };
            let edge_value = encode_edge_record(&record);
            topology_changes
                .entry(mutation.edge_type.clone())
                .or_default()
                .push((mutation.src, mutation.dst, true));
            txn.counted_put(
                keys::out_edge(cell_id, &mutation.edge_type, mutation.src, mutation.dst).as_bytes(),
                &edge_value,
            )?;
            if write_reverse_index {
                txn.counted_put(
                    keys::in_edge(cell_id, &mutation.edge_type, mutation.dst, mutation.src)
                        .as_bytes(),
                    &edge_value,
                )?;
            }
            txn.counted_put_with_options(
                idem_key.as_bytes(),
                encode_commit_idempotency(mutation, &result),
                &crate::codec::idempotency_put_options(),
            )?;
            known_edges.insert(identity, next_epoch);
            *out_increments
                .entry((mutation.edge_type.clone(), mutation.src))
                .or_insert(0) += 1;
            if write_reverse_index {
                *in_increments
                    .entry((mutation.edge_type.clone(), mutation.dst))
                    .or_insert(0) += 1;
            }
            inserted = inserted.saturating_add(1);
            // An edge without a record is still one relationship to Cypher.
            crate::core::state::count_write(|counters| counters.relationships_created += 1);
            results.push(result);
        }
        // One topology mark per relationship type, after the loop: the same
        // writes as one per mutation (every insert commits at `commit_epoch`),
        // with each endpoint checked once. Nothing in the loop reads what the
        // mark writes but a label check, which finds no label on a missing
        // vertex and on the empty record the mark would give it alike.
        for (edge_type, changes) in &topology_changes {
            self.mark_topology_change_txn(&txn, cell_id, edge_type, commit_epoch, changes)
                .await?;
        }

        for ((edge_type, src), increment) in out_increments {
            let key = keys::degree_out(cell_id, &edge_type, src);
            let base = read_counter_txn(&txn, &key).await?;
            txn.counted_put(key.as_bytes(), encode_u64(base + increment))?;
        }
        if write_reverse_index {
            for ((edge_type, dst), increment) in in_increments {
                let key = keys::degree_in(cell_id, &edge_type, dst);
                let base = read_counter_txn(&txn, &key).await?;
                txn.counted_put(key.as_bytes(), encode_u64(base + increment))?;
            }
        }
        let inserted_start_epoch = results
            .iter()
            .filter(|result| !result.already_existed)
            .map(|result| result.epoch)
            .min();
        let inserted_end_epoch = results
            .iter()
            .filter(|result| !result.already_existed)
            .map(|result| result.epoch)
            .max();
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(EdgeMutationBatchResult {
            start_epoch: inserted_start_epoch.unwrap_or(current_epoch),
            end_epoch: inserted_end_epoch.unwrap_or(next_epoch),
            inserted,
            already_existed,
            results,
        })
    }

    pub async fn write_edges_batch(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
    ) -> Result<BulkImportResult> {
        self.bulk_import_edges(cell_id, edge_type, edges, idempotency_key)
            .await
    }

    pub async fn write_edges_batch_chunked(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
        chunk_size: usize,
    ) -> Result<BulkImportResult> {
        self.bulk_import_edges_chunked(cell_id, edge_type, edges, idempotency_key, chunk_size)
            .await
    }

    pub async fn bulk_import_edges_chunked(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
        chunk_size: usize,
    ) -> Result<BulkImportResult> {
        self.bulk_import_edges_chunked_with_options(
            cell_id,
            edge_type,
            edges,
            idempotency_key,
            chunk_size,
            BulkImportOptions::default(),
        )
        .await
    }

    pub async fn bulk_append_edges_trusted_chunked(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
        chunk_size: usize,
    ) -> Result<BulkImportResult> {
        self.bulk_import_edges_chunked_with_options(
            cell_id,
            edge_type,
            edges,
            idempotency_key,
            chunk_size,
            BulkImportOptions::checked_batch_append(),
        )
        .await
    }

    pub async fn bulk_import_edges_chunked_with_options(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: impl IntoIterator<Item = (VertexId, VertexId)>,
        idempotency_key: &str,
        chunk_size: usize,
        options: BulkImportOptions,
    ) -> Result<BulkImportResult> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        validate_component("idempotency_key", idempotency_key)?;
        if chunk_size == 0 {
            return Err(GraphError::CorruptValue {
                key: "bulk_import_chunk_size".to_string(),
                reason: "chunk size must be greater than zero".to_string(),
            });
        }

        let mut edges: Vec<_> = edges.into_iter().collect();
        edges.sort_unstable_by_key(|(src, dst)| (bulk_import_chunk_order(*src, *dst), *src, *dst));
        edges.dedup();

        let mut start_epoch = None;
        let mut end_epoch = self.current_epoch(cell_id).await?;
        let mut inserted = 0_u64;
        let mut already_existed = 0_u64;
        let mut chunk = Vec::with_capacity(chunk_size);
        let mut chunk_id = 0_u64;
        for edge in edges {
            chunk.push(edge);
            if chunk.len() == chunk_size {
                let result = self
                    .bulk_import_edges_with_options(
                        cell_id,
                        edge_type,
                        std::mem::take(&mut chunk),
                        &format!("{idempotency_key}-chunk-{chunk_id:020}"),
                        options,
                    )
                    .await?;
                start_epoch.get_or_insert(result.start_epoch);
                end_epoch = result.end_epoch;
                inserted = inserted.saturating_add(result.inserted);
                already_existed = already_existed.saturating_add(result.already_existed);
                chunk_id = chunk_id.saturating_add(1);
                chunk = Vec::with_capacity(chunk_size);
            }
        }
        if !chunk.is_empty() {
            let result = self
                .bulk_import_edges_with_options(
                    cell_id,
                    edge_type,
                    chunk,
                    &format!("{idempotency_key}-chunk-{chunk_id:020}"),
                    options,
                )
                .await?;
            start_epoch.get_or_insert(result.start_epoch);
            end_epoch = result.end_epoch;
            inserted = inserted.saturating_add(result.inserted);
            already_existed = already_existed.saturating_add(result.already_existed);
        }
        crate::engine::trim_process_memory_after_hydration();

        Ok(BulkImportResult {
            start_epoch: start_epoch.unwrap_or(end_epoch),
            end_epoch,
            inserted,
            already_existed,
        })
    }

    pub(crate) async fn bulk_append_out_adjacency_segment_trusted_txn(
        &self,
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dsts: &[VertexId],
        idempotency_key: &str,
        fingerprint: u64,
    ) -> Result<BulkImportResult> {
        let lock = self
            .acquire_local_write_guard(cell_id, "bulk_append_out_adjacency_segment_trusted")
            .await?;
        let result = self
            .bulk_append_out_adjacency_segment_trusted_txn_locked(
                cell_id,
                edge_type,
                src,
                dsts,
                idempotency_key,
                fingerprint,
            )
            .await;
        finish_local_write(lock, result).await
    }

    async fn bulk_append_out_adjacency_segment_trusted_txn_locked(
        &self,
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dsts: &[VertexId],
        idempotency_key: &str,
        fingerprint: u64,
    ) -> Result<BulkImportResult> {
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "bulk_append_out_adjacency_segment_trusted")
            .await?;
        let idem_key = keys::idempotency(cell_id, "segment-import", idempotency_key);
        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_bulk_import_idempotency(&idem_key, idempotency_key, fingerprint, &value);
        }
        let current_epoch = txn.seqnum();
        let existing =
            out_neighbors_for_src_txn(&txn, cell_id, edge_type, src, current_epoch).await?;
        let inserted_dsts: Vec<_> = dsts
            .iter()
            .copied()
            .filter(|dst| !existing.contains(dst))
            .collect();
        let already_existed = u64::try_from(dsts.len().saturating_sub(inserted_dsts.len()))
            .map_err(|err| GraphError::CorruptValue {
                key: "segment_import".to_string(),
                reason: format!("too many existing edges in one segment import: {err}"),
            })?;
        let inserted =
            u64::try_from(inserted_dsts.len()).map_err(|err| GraphError::CorruptValue {
                key: "segment_import".to_string(),
                reason: format!("too many edges in one segment import: {err}"),
            })?;
        let start_epoch = if inserted == 0 {
            current_epoch
        } else {
            current_epoch
                .checked_add(1)
                .ok_or_else(|| GraphError::CorruptValue {
                    key: "segment_import".to_string(),
                    reason: "SlateDB storage sequence overflow during segment import".to_string(),
                })?
        };
        let end_epoch = start_epoch;
        let result = BulkImportResult {
            start_epoch,
            end_epoch,
            inserted,
            already_existed,
        };

        if inserted > 0 {
            let changes: Vec<(VertexId, VertexId, bool)> =
                inserted_dsts.iter().map(|dst| (src, *dst, true)).collect();
            self.mark_topology_change_txn(&txn, cell_id, edge_type, end_epoch, &changes)
                .await?;
            for dst in &inserted_dsts {
                txn.counted_delete(
                    keys::out_segment_tombstone(cell_id, edge_type, src, *dst).as_bytes(),
                )?;
            }
            txn.counted_put(
                keys::out_segment(cell_id, edge_type, src, end_epoch, idempotency_key).as_bytes(),
                encode_out_edge_segment_records(&inserted_dsts),
            )?;
            let degree_key = keys::degree_out(cell_id, edge_type, src);
            let base = if current_epoch == 0 {
                0
            } else {
                read_counter_txn(&txn, &degree_key).await?
            };
            txn.counted_put(degree_key.as_bytes(), encode_u64(base + inserted))?;
        }
        txn.counted_put_with_options(
            idem_key.as_bytes(),
            encode_bulk_import_idempotency(idempotency_key, fingerprint, &result),
            &crate::codec::idempotency_put_options(),
        )?;
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(result)
    }

    pub(crate) async fn bulk_import_edges_txn(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: &[(VertexId, VertexId)],
        idempotency_key: &str,
        fingerprint: u64,
        options: BulkImportOptions,
    ) -> Result<BulkImportResult> {
        let lock = self
            .acquire_local_write_guard(cell_id, "bulk_import_edges")
            .await?;
        let result = self
            .bulk_import_edges_txn_locked(
                cell_id,
                edge_type,
                edges,
                idempotency_key,
                fingerprint,
                options,
            )
            .await;
        finish_local_write(lock, result).await
    }

    async fn bulk_import_edges_txn_locked(
        &self,
        cell_id: &str,
        edge_type: &str,
        edges: &[(VertexId, VertexId)],
        idempotency_key: &str,
        fingerprint: u64,
        options: BulkImportOptions,
    ) -> Result<BulkImportResult> {
        let preflight_started = std::time::Instant::now();
        let txn = self.db.begin_txn().await?;
        self.validate_write_fence_txn(&txn, cell_id, "bulk_import_edges")
            .await?;
        let idem_key = keys::idempotency(cell_id, "bulk-import", idempotency_key);
        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            return decode_bulk_import_idempotency(&idem_key, idempotency_key, fingerprint, &value);
        }

        let current_epoch = txn.seqnum();
        let fresh_cell = current_epoch == 0;
        let mut already_existed = 0_u64;
        let mut inserted_edges = Vec::new();
        let mut segment_neighbors_by_src = BTreeMap::<VertexId, BTreeSet<VertexId>>::new();
        for (src, dst) in edges.iter().copied() {
            if options.duplicate_policy.check_existing() && !fresh_cell {
                if read_txn_remote(&txn, &keys::out_edge(cell_id, edge_type, src, dst))
                    .await?
                    .is_some()
                {
                    already_existed += 1;
                    continue;
                }
                let segment_exists = match segment_neighbors_by_src.get(&src) {
                    Some(neighbors) => neighbors.contains(&dst),
                    None => {
                        let neighbors = out_segment_neighbors_for_src_txn(
                            &txn,
                            cell_id,
                            edge_type,
                            src,
                            current_epoch,
                        )
                        .await?;
                        let exists = neighbors.contains(&dst);
                        segment_neighbors_by_src.insert(src, neighbors);
                        exists
                    }
                };
                if segment_exists {
                    already_existed += 1;
                    continue;
                }
            }
            inserted_edges.push((src, dst));
        }
        let preflight_elapsed = preflight_started.elapsed();

        let inserted =
            u64::try_from(inserted_edges.len()).map_err(|err| GraphError::CorruptValue {
                key: "bulk_import".to_string(),
                reason: format!("too many edges in one import: {err}"),
            })?;
        let start_epoch = if inserted == 0 {
            current_epoch
        } else {
            current_epoch
                .checked_add(1)
                .ok_or_else(|| GraphError::CorruptValue {
                    key: "bulk_import".to_string(),
                    reason: "SlateDB storage sequence overflow during bulk import".to_string(),
                })?
        };
        let end_epoch = start_epoch;
        let result = BulkImportResult {
            start_epoch,
            end_epoch,
            inserted,
            already_existed,
        };

        let write_reverse_index = self.writes_reverse_index();
        let mut out_increments = std::collections::BTreeMap::<VertexId, u64>::new();
        let mut in_increments = std::collections::BTreeMap::<VertexId, u64>::new();
        let batch_build_started = std::time::Instant::now();
        // One topology mark for the whole batch: the same xlog entries, markers
        // and endpoint records as one per edge, but the endpoints are checked
        // once each in one ordered scan. Marked per edge, every edge paid two
        // point reads for its endpoints (Pokec 100k sample: 87 s against 32 s
        // before endpoint records existed).
        if !inserted_edges.is_empty() {
            let changes: Vec<(VertexId, VertexId, bool)> = inserted_edges
                .iter()
                .map(|(src, dst)| (*src, *dst, true))
                .collect();
            self.mark_topology_change_txn(&txn, cell_id, edge_type, end_epoch, &changes)
                .await?;
        }
        for (src, dst) in inserted_edges.iter().copied() {
            let record = EdgeRecord {
                cell_id: cell_id.to_string(),
                edge_type: edge_type.to_string(),
                src,
                dst,
            };
            let edge_value = encode_edge_record(&record);
            txn.counted_put(
                keys::out_edge(cell_id, edge_type, src, dst).as_bytes(),
                &edge_value,
            )?;
            if write_reverse_index {
                txn.counted_put(
                    keys::in_edge(cell_id, edge_type, dst, src).as_bytes(),
                    &edge_value,
                )?;
            }
            *out_increments.entry(src).or_insert(0) += 1;
            if write_reverse_index {
                *in_increments.entry(dst).or_insert(0) += 1;
            }
        }
        let batch_build_elapsed = batch_build_started.elapsed();

        let counter_read_started = std::time::Instant::now();
        for (src, increment) in out_increments {
            let key = keys::degree_out(cell_id, edge_type, src);
            let base = if fresh_cell {
                0
            } else {
                read_counter_txn(&txn, &key).await?
            };
            txn.counted_put(key.as_bytes(), encode_u64(base + increment))?;
        }
        if write_reverse_index {
            for (dst, increment) in in_increments {
                let key = keys::degree_in(cell_id, edge_type, dst);
                let base = if fresh_cell {
                    0
                } else {
                    read_counter_txn(&txn, &key).await?
                };
                txn.counted_put(key.as_bytes(), encode_u64(base + increment))?;
            }
        }
        let counter_read_elapsed = counter_read_started.elapsed();
        if inserted > 0 {
            // The batch mark above already logged each inserted edge to the
            // xlog at this same epoch; this re-mark only refreshes the dirty
            // marker, so it carries no changes.
            self.mark_topology_change_txn(&txn, cell_id, edge_type, end_epoch, &[])
                .await?;
        }
        txn.counted_put_with_options(
            idem_key.as_bytes(),
            encode_bulk_import_idempotency(idempotency_key, fingerprint, &result),
            &crate::codec::idempotency_put_options(),
        )?;

        let commit_started = std::time::Instant::now();
        commit_txn_strict(txn, self.await_durable_writes).await?;
        let commit_elapsed = commit_started.elapsed();
        self.record_bulk_import_profile(
            preflight_elapsed,
            batch_build_elapsed,
            counter_read_elapsed,
            commit_elapsed,
        );
        Ok(result)
    }
}

fn validate_unique_delete_mutation_identities(mutations: &[EdgeMutation]) -> Result<()> {
    let mut identities = BTreeMap::<(&str, VertexId, VertexId), &str>::new();
    for mutation in mutations {
        let identity = (mutation.edge_type.as_str(), mutation.src, mutation.dst);
        if let Some(first_key) = identities.insert(identity, mutation.idempotency_key.as_str()) {
            return Err(GraphError::IdempotencyConflict {
                operation: "delete",
                idempotency_key: format!("{first_key},{}", mutation.idempotency_key),
                reason: "two keys in one batch delete the same edge",
            });
        }
    }
    Ok(())
}

tokio::task_local! {
    /// The cell's edge types, listed once for a run of deletes written in one
    /// transaction under the store's write lock (`in_one_write_transaction`):
    /// `None` until the first delete lists them.
    pub(crate) static DELETE_RUN_EDGE_TYPES: std::sync::Mutex<Option<BTreeSet<String>>>;
}

async fn renew_vertex_delete_lock_after_items(lock: &LocalWriteGuard, items: u64) -> Result<()> {
    if items == 0
        || (items >= VERTEX_DELETE_LOCK_RENEW_ITEMS
            && items / VERTEX_DELETE_LOCK_RENEW_ITEMS * VERTEX_DELETE_LOCK_RENEW_ITEMS == items)
    {
        lock.renew().await?;
    }
    Ok(())
}

fn validate_vertex_metadata(metadata: &VertexMetadata) -> Result<()> {
    for label in &metadata.labels {
        validate_component("label", label)?;
    }
    for property in metadata.properties.keys() {
        validate_component("property", property)?;
    }
    Ok(())
}

fn validate_edge_metadata(metadata: &EdgeMetadata) -> Result<()> {
    for property in metadata.properties.keys() {
        validate_component("property", property)?;
    }
    Ok(())
}

fn coalesce_vertex_metadata_updates(
    updates: impl IntoIterator<Item = (VertexId, VertexMetadata)>,
) -> Result<Vec<(VertexId, VertexMetadata)>> {
    let mut by_vertex = BTreeMap::<VertexId, VertexMetadata>::new();
    for (vertex_id, metadata) in updates {
        validate_vertex_metadata(&metadata)?;
        let entry = by_vertex.entry(vertex_id).or_default();
        entry.labels.extend(metadata.labels);
        for (property, value) in metadata.properties {
            match entry.properties.get(&property) {
                Some(existing) if existing != &value => {
                    return Err(GraphError::UnsupportedQuery {
                        dialect: "GraphQuery",
                        feature: format!(
                            "conflicting metadata values for vertex {vertex_id} property {property}"
                        ),
                    });
                }
                _ => {
                    entry.properties.insert(property, value);
                }
            }
        }
    }
    Ok(by_vertex.into_iter().collect())
}

fn coalesce_edge_metadata_updates(
    updates: impl IntoIterator<Item = (VertexId, VertexId, EdgeMetadata)>,
) -> Result<Vec<(VertexId, VertexId, EdgeMetadata)>> {
    let mut by_edge = BTreeMap::<(VertexId, VertexId), EdgeMetadata>::new();
    for (src, dst, metadata) in updates {
        validate_edge_metadata(&metadata)?;
        match by_edge.get(&(src, dst)) {
            Some(existing) if existing != &metadata => {
                return Err(GraphError::UnsupportedQuery {
                    dialect: "GraphQuery",
                    feature: format!(
                        "conflicting metadata values for edge {src}->{dst} in one batch"
                    ),
                });
            }
            Some(_) => {}
            None => {
                by_edge.insert((src, dst), metadata);
            }
        }
    }
    Ok(by_edge
        .into_iter()
        .map(|((src, dst), metadata)| (src, dst, metadata))
        .collect())
}

fn validate_relationship_creates(
    cell_id: &str,
    edge_type: &str,
    relationships: impl IntoIterator<Item = RelationshipMutation>,
) -> Result<Vec<RelationshipMutation>> {
    relationships
        .into_iter()
        .map(|relationship| {
            validate_relationship_batch_entry(cell_id, edge_type, &relationship)?;
            Ok(relationship)
        })
        .collect()
}

fn validate_relationship_batch_entry(
    cell_id: &str,
    edge_type: &str,
    relationship: &RelationshipMutation,
) -> Result<()> {
    validate_component("cell_id", &relationship.cell_id)?;
    validate_component("edge_type", &relationship.edge_type)?;
    validate_edge_metadata(&relationship.metadata)?;
    if relationship.cell_id != cell_id {
        return Err(GraphError::CorruptValue {
            key: format!("cell/{cell_id}/relationship_import"),
            reason: format!(
                "batch contains relationship for different cell {}",
                relationship.cell_id
            ),
        });
    }
    if relationship.edge_type != edge_type {
        return Err(GraphError::CorruptValue {
            key: format!("cell/{cell_id}/relationship_import/{edge_type}"),
            reason: format!(
                "batch contains relationship for different edge type {}",
                relationship.edge_type
            ),
        });
    }
    Ok(())
}

fn coalesce_relationship_imports(
    cell_id: &str,
    edge_type: &str,
    relationships: impl IntoIterator<Item = RelationshipMutation>,
) -> Result<Vec<RelationshipMutation>> {
    let mut by_id = BTreeMap::<RelationshipId, RelationshipMutation>::new();
    for relationship in relationships {
        validate_relationship_batch_entry(cell_id, edge_type, &relationship)?;
        match by_id.get(&relationship.relationship_id) {
            Some(existing) if existing != &relationship => {
                return Err(GraphError::IdempotencyConflict {
                    operation: "relationship-import",
                    // Not the request key — this check runs before the request
                    // key is in scope, so the id that collided stands in for it.
                    // The reason says so, because a key shaped like a padded
                    // integer otherwise reads as a truncated request key.
                    idempotency_key: format!("{:020}", relationship.relationship_id),
                    reason: "the batch carries this relationship id twice with different \
                             endpoints or properties (key shown is the relationship id)",
                });
            }
            Some(_) => {}
            None => {
                by_id.insert(relationship.relationship_id, relationship);
            }
        }
    }
    Ok(by_id.into_values().collect())
}

fn merge_vertex_metadata(previous: &VertexMetadata, requested: &VertexMetadata) -> VertexMetadata {
    let mut next = previous.clone();
    next.labels.extend(requested.labels.iter().cloned());
    next.properties.extend(
        requested
            .properties
            .iter()
            .map(|(property, value)| (property.clone(), value.clone())),
    );
    next
}

fn guarded_metadata_patch(
    previous: &BTreeMap<String, VertexPropertyValue>,
    mut requested: BTreeMap<String, VertexPropertyValue>,
    policy: &QueryBatchMergePolicy,
    key: &str,
) -> Result<Option<BTreeMap<String, VertexPropertyValue>>> {
    policy.validate()?;
    let requested_guard = requested
        .get(&policy.update_if_newer_by)
        .cloned()
        .ok_or_else(|| GraphError::UnsupportedQuery {
            dialect: "QueryBatch",
            feature: format!(
                "guarded merge is missing incoming property {}",
                policy.update_if_newer_by
            ),
        })?;
    for property in &policy.create_only_properties {
        requested.remove(property);
    }
    let Some(previous_guard) = previous.get(&policy.update_if_newer_by) else {
        return Ok(Some(requested));
    };
    let ordering = match (previous_guard, &requested_guard) {
        (VertexPropertyValue::Integer(left), VertexPropertyValue::Integer(right)) => {
            left.cmp(right)
        }
        (VertexPropertyValue::SignedInteger(left), VertexPropertyValue::SignedInteger(right)) => {
            left.cmp(right)
        }
        (VertexPropertyValue::Float(left), VertexPropertyValue::Float(right)) => left.cmp(right),
        (VertexPropertyValue::String(left), VertexPropertyValue::String(right)) => left.cmp(right),
        _ => {
            return Err(GraphError::CorruptValue {
                key: key.to_string(),
                reason: format!(
                    "guarded merge property {} must have matching ordered scalar types",
                    policy.update_if_newer_by
                ),
            });
        }
    };
    if ordering != std::cmp::Ordering::Less {
        return Ok(None);
    }
    Ok(Some(requested))
}

#[cfg(test)]
mod guarded_metadata_patch_tests {
    use super::*;

    fn policy() -> QueryBatchMergePolicy {
        QueryBatchMergePolicy {
            update_if_newer_by: "updated_at".to_string(),
            create_only_properties: BTreeSet::from(["created_at".to_string()]),
        }
    }

    #[test]
    fn rejects_an_older_patch() {
        let previous = BTreeMap::from([(
            "updated_at".to_string(),
            VertexPropertyValue::String("2026-08-03T11:00:00+00:00".to_string()),
        )]);
        let requested = BTreeMap::from([(
            "updated_at".to_string(),
            VertexPropertyValue::String("2026-08-03T10:00:00+00:00".to_string()),
        )]);

        assert!(
            guarded_metadata_patch(&previous, requested, &policy(), "vertex/1")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn accepts_a_newer_patch_without_replacing_create_only_properties() {
        let previous = BTreeMap::from([
            (
                "created_at".to_string(),
                VertexPropertyValue::String("2026-08-03T09:00:00+00:00".to_string()),
            ),
            (
                "updated_at".to_string(),
                VertexPropertyValue::String("2026-08-03T10:00:00+00:00".to_string()),
            ),
        ]);
        let requested = BTreeMap::from([
            (
                "created_at".to_string(),
                VertexPropertyValue::String("2026-08-03T11:00:00+00:00".to_string()),
            ),
            (
                "updated_at".to_string(),
                VertexPropertyValue::String("2026-08-03T11:00:00+00:00".to_string()),
            ),
        ]);

        let patch = guarded_metadata_patch(&previous, requested, &policy(), "vertex/1")
            .unwrap()
            .unwrap();
        assert!(!patch.contains_key("created_at"));
        assert_eq!(
            patch.get("updated_at"),
            Some(&VertexPropertyValue::String(
                "2026-08-03T11:00:00+00:00".to_string()
            ))
        );
    }

    #[test]
    fn rejects_an_equal_version_patch() {
        let previous = BTreeMap::from([
            (
                "name".to_string(),
                VertexPropertyValue::String("current".to_string()),
            ),
            (
                "updated_at".to_string(),
                VertexPropertyValue::String("2026-08-03T10:00:00+00:00".to_string()),
            ),
        ]);
        let requested = BTreeMap::from([
            (
                "name".to_string(),
                VertexPropertyValue::String("conflicting replay".to_string()),
            ),
            (
                "updated_at".to_string(),
                VertexPropertyValue::String("2026-08-03T10:00:00+00:00".to_string()),
            ),
        ]);

        assert!(
            guarded_metadata_patch(&previous, requested, &policy(), "vertex/1")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn rejects_a_guard_that_is_also_create_only() {
        let overlapping_policy = QueryBatchMergePolicy {
            update_if_newer_by: "updated_at".to_string(),
            create_only_properties: BTreeSet::from(["updated_at".to_string()]),
        };
        let previous = BTreeMap::from([(
            "updated_at".to_string(),
            VertexPropertyValue::String("2026-08-03T10:00:00+00:00".to_string()),
        )]);
        let requested = BTreeMap::from([(
            "updated_at".to_string(),
            VertexPropertyValue::String("2026-08-03T11:00:00+00:00".to_string()),
        )]);

        assert!(matches!(
            guarded_metadata_patch(&previous, requested, &overlapping_policy, "vertex/1"),
            Err(GraphError::UnsupportedQuery { .. })
        ));
    }

    #[test]
    fn rejects_a_patch_without_its_guard_even_when_the_record_has_no_guard() {
        let requested = BTreeMap::from([(
            "name".to_string(),
            VertexPropertyValue::String("new name".to_string()),
        )]);

        assert!(matches!(
            guarded_metadata_patch(&BTreeMap::new(), requested, &policy(), "vertex/1"),
            Err(GraphError::UnsupportedQuery { .. })
        ));
    }

    #[test]
    fn preserves_create_only_properties_when_an_existing_record_lacks_the_guard() {
        let previous = BTreeMap::from([(
            "created_at".to_string(),
            VertexPropertyValue::String("2026-08-03T09:00:00+00:00".to_string()),
        )]);
        let requested = BTreeMap::from([
            (
                "created_at".to_string(),
                VertexPropertyValue::String("2026-08-03T11:00:00+00:00".to_string()),
            ),
            (
                "updated_at".to_string(),
                VertexPropertyValue::String("2026-08-03T11:00:00+00:00".to_string()),
            ),
        ]);

        let patch = guarded_metadata_patch(&previous, requested, &policy(), "vertex/1")
            .unwrap()
            .unwrap();
        assert!(!patch.contains_key("created_at"));
        assert!(patch.contains_key("updated_at"));
    }
}

fn merge_edge_metadata(previous: &EdgeMetadata, requested: &EdgeMetadata) -> EdgeMetadata {
    let mut next = previous.clone();
    next.properties.extend(
        requested
            .properties
            .iter()
            .map(|(property, value)| (property.clone(), value.clone())),
    );
    next
}

/// Every change to a vertex's metadata, and so to the label index, goes
/// through here; it keeps the per-label counts in the same transaction, so a
/// count read at any snapshot matches the label index at that snapshot.
#[cfg(feature = "opencypher")]
use crate::query::opencypher::AUTO_VERTEX_ID_BASE;

/// What a general `CREATE` committed: the id of every node in plan order, and
/// how many nodes and relationships it created.
#[cfg(feature = "opencypher")]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct CreateGraphResult {
    pub vertex_ids: Vec<VertexId>,
    /// The id of every relationship, in plan order; 0 (never allocated) for
    /// a MERGE that matched a structural edge without a relationship record.
    pub relationship_ids: Vec<RelationshipId>,
    pub created_vertices: u64,
    pub created_relationships: u64,
    pub created_edges: u64,
    /// Merged relationships that matched one already there (or one an
    /// earlier row of the plan creates): each relationship of the plan is
    /// created or matched, so on a replay it is the plan's count less the
    /// created ones, and the stored record needs no new field.
    pub matched_relationships: u64,
}

#[cfg(feature = "opencypher")]
impl GraphShard {
    /// One `CREATE` of any shape, in one transaction: allocate ids for its
    /// new nodes, write every node and every relationship, record the result
    /// under the statement's idempotency key, commit.
    ///
    /// One transaction is what keeps it atomic (no nodes without the
    /// relationships the same statement created) and exactly-once: a retry
    /// with the same key returns the recorded ids instead of creating again
    /// — the idempotency-key pattern the relationship import already uses.
    /// Ids come from a per-cell counter in the transaction; the cell's single
    /// fenced writer is what makes a plain counter safe.
    pub(crate) async fn create_graph(
        &self,
        cell_id: &str,
        plan: &crate::query::opencypher::CreateGraphPlan,
        idempotency_key: &str,
    ) -> Result<CreateGraphResult> {
        validate_component("cell_id", cell_id)?;
        validate_component("idempotency_key", idempotency_key)?;
        self.ensure_write_authority(cell_id, "create_graph")?;
        for (_, metadata) in &plan.nodes {
            validate_vertex_metadata(metadata)?;
        }
        for edge in &plan.edges {
            validate_component("edge_type", &edge.edge_type)?;
            validate_edge_metadata(&edge.metadata)?;
        }
        let fingerprint = create_graph_fingerprint(cell_id, plan);
        let _permit = self.acquire_graph_write_permit("create_graph").await?;
        let _writer = self.lock_writer_lane(cell_id).await;
        for attempt in 0..GRAPH_TXN_MAX_RETRIES {
            let lock = self
                .acquire_local_write_guard(cell_id, "create_graph")
                .await?;
            let result = self
                .create_graph_txn_locked(cell_id, plan, idempotency_key, fingerprint)
                .await;
            match finish_local_write(lock, result).await {
                Err(err)
                    if is_retryable_write_conflict(&err) && attempt + 1 < GRAPH_TXN_MAX_RETRIES =>
                {
                    self.operation_metrics
                        .write_retries
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                }
                Ok(result) => {
                    self.operation_metrics
                        .write_commits
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(result);
                }
                result => return result,
            }
        }
        Err(GraphError::RetryExhausted {
            operation: "graph transaction",
            attempts: GRAPH_TXN_MAX_RETRIES,
        })
    }

    async fn create_graph_txn_locked(
        &self,
        cell_id: &str,
        plan: &crate::query::opencypher::CreateGraphPlan,
        idempotency_key: &str,
        fingerprint: u64,
    ) -> Result<CreateGraphResult> {
        use crate::query::opencypher::CreateNodeRef;
        let txn = self.db.begin_txn().await?;
        // SETs folded into the templates over a property the CREATE gave
        // (`CREATE (n {x: 1}) SET n.x = 2`): one write each, as Neo4j counts.
        crate::core::state::count_write(|counters| {
            counters.properties_set += plan.extra_properties_set;
        });
        self.validate_write_fence_txn(&txn, cell_id, "create_graph")
            .await?;
        let idem_key = keys::idempotency(cell_id, "create-graph", idempotency_key);
        if let Some(value) = read_txn_remote(&txn, &idem_key).await? {
            let mut replayed =
                decode_create_graph_idempotency(&idem_key, idempotency_key, fingerprint, &value)?;
            replayed.matched_relationships =
                (plan.edges.len() as u64).saturating_sub(replayed.created_relationships);
            return Ok(replayed);
        }
        let epoch = next_epoch_txn(&txn, cell_id).await?;

        let mut ids = NodeIdentities::open(&txn, cell_id).await?;
        let mut result = CreateGraphResult {
            vertex_ids: vec![0; plan.nodes.len()],
            ..CreateGraphResult::default()
        };

        // A merged relationship's pattern is matched whole, as in Neo4j: its
        // ends are bound to existing nodes only where such a relationship
        // joins them, else its merged ends are created afresh with it. It is
        // decided when the walk reaches its first end, against the store and
        // the relationships earlier rows of this plan create, so a row sees
        // what the rows before it wrote (Cypher runs MERGE row by row).
        for (index, edge) in plan.edges.iter().enumerate() {
            let shares_a_merged_end = edge.merge
                && plan.edges.iter().enumerate().any(|(other, e)| {
                    other != index
                        && [e.src, e.dst].iter().any(|slot| {
                            [edge.src, edge.dst].contains(slot)
                                && matches!(plan.nodes[*slot].0, CreateNodeRef::Merged)
                        })
                });
            if shares_a_merged_end {
                return Err(GraphError::UnsupportedQuery {
                    dialect: "OpenCypher",
                    feature: "MERGE of a path whose nodes, matched by id, also take part in \
                              another relationship of the statement is not supported yet"
                        .to_string(),
                });
            }
        }
        let mut merged_ends = BTreeMap::<usize, Option<(VertexId, VertexMetadata)>>::new();
        let mut skipped = BTreeSet::new();
        let mut relationship_of = BTreeMap::<usize, MergedRelationship>::new();
        let mut planned = Vec::<(usize, VertexId, VertexId)>::new();
        let mut resolved = vec![false; plan.nodes.len()];
        // When each merged relationship is matched: just before its first end
        // the MERGE introduces (`true`), or once both ends are written when
        // both were bound before it (`false`).
        let trigger = |edge: &crate::query::opencypher::CreateGraphEdge| {
            let introduced: Vec<usize> = [edge.src, edge.dst]
                .into_iter()
                .zip(edge.introduced)
                .filter(|(_, introduced)| *introduced)
                .map(|(slot, _)| slot)
                .collect();
            match introduced.iter().min() {
                Some(first) => (*first, true),
                None => (edge.src.max(edge.dst), false),
            }
        };
        for (slot, (node, metadata)) in plan.nodes.iter().enumerate() {
            for (index, edge) in plan.edges.iter().enumerate() {
                if edge.merge && trigger(edge) == (slot, true) {
                    let found = match_merged_relationship(
                        &txn,
                        cell_id,
                        epoch,
                        plan,
                        index,
                        &ids,
                        &result.vertex_ids,
                        &resolved,
                        &planned,
                    )
                    .await?;
                    apply_merged_relationship(
                        plan,
                        index,
                        found,
                        &resolved,
                        &mut merged_ends,
                        &mut skipped,
                        &mut relationship_of,
                    )?;
                }
            }

            // A merged node's ON CREATE / ON MATCH joins the metadata written,
            // by whether it existed.
            let conditional = plan.conditional.get(&slot);
            let matched = match node {
                CreateNodeRef::Bound(vertex) => Some((
                    *vertex,
                    read_vertex_metadata_txn(&txn, cell_id, *vertex).await?,
                    metadata.clone(),
                )),
                CreateNodeRef::Merged => {
                    let found = match merged_ends.get(&slot) {
                        Some(decided) => decided.iter().cloned().collect(),
                        None => ids.matching(&txn, metadata).await?,
                    };
                    match found.as_slice() {
                        [] => None,
                        [(vertex, previous)] => Some((
                            *vertex,
                            Some(previous.clone()),
                            conditional.map(|(_, on_match)| on_match.clone()).unwrap_or_default(),
                        )),
                        // Several matches: Cypher gives one row per match, ON
                        // MATCH (and the SET folded into it) applied to each.
                        // With no row read after this write and no edge at
                        // this slot, updating each matched node is that whole
                        // effect; otherwise the rows would have to fan out.
                        [(vertex, previous), rest @ ..]
                            if plan.rows_unread
                                && !plan
                                    .edges
                                    .iter()
                                    .any(|edge| edge.src == slot || edge.dst == slot) =>
                        {
                            let on_match =
                                conditional.map(|(_, on_match)| on_match.clone()).unwrap_or_default();
                            for (other, other_previous) in rest {
                                let mut merged = other_previous.clone();
                                merged.labels.extend(on_match.labels.iter().cloned());
                                merged.properties.extend(
                                    on_match.properties.iter().map(|(k, v)| (k.clone(), v.clone())),
                                );
                                if merged != *other_previous {
                                    apply_vertex_metadata_update_txn(
                                        &txn,
                                        cell_id,
                                        *other,
                                        other_previous,
                                        &merged,
                                        epoch,
                                    )
                                    .await?;
                                }
                            }
                            Some((*vertex, Some(previous.clone()), on_match))
                        }
                        _ => {
                            return Err(GraphError::UnsupportedQuery {
                                dialect: "OpenCypher",
                                feature: format!(
                                    "{} ({}) and its rows are read after it; one row per match is not supported in this write yet",
                                    crate::query::opencypher::MERGE_MATCHED_SEVERAL,
                                    found.len()
                                ),
                            })
                        }
                    }
                }
                CreateNodeRef::New => None,
            };
            let (vertex_id, existing, metadata) = match matched {
                Some(matched) => matched,
                None => {
                    let mut metadata = metadata.clone();
                    if let Some((on_create, _)) = conditional {
                        metadata.labels.extend(on_create.labels.iter().cloned());
                        metadata.properties.extend(
                            on_create
                                .properties
                                .iter()
                                .map(|(k, v)| (k.clone(), v.clone())),
                        );
                    }
                    let had_id = metadata.properties.contains_key("id");
                    let vertex_id = ids.claim(&txn, &mut metadata).await?;
                    // A pinned `id` names the vertex rather than being stored
                    // with its properties, but the statement set it.
                    if had_id && !metadata.properties.contains_key("id") {
                        crate::core::state::count_write(|counters| counters.properties_set += 1);
                    }
                    (vertex_id, None, metadata)
                }
            };
            result.vertex_ids[slot] = vertex_id;
            resolved[slot] = true;
            let key = keys::vertex(cell_id, vertex_id);
            match existing {
                None => {
                    result.created_vertices += 1;
                    crate::core::state::count_write(|counters| counters.nodes_created += 1);
                    if metadata.labels.is_empty() && metadata.properties.is_empty() {
                        // A node with nothing on it still exists: write its
                        // (empty) record, which the metadata update would
                        // treat as a delete.
                        txn.counted_put(key.as_bytes(), encode_vertex_metadata(&metadata))?;
                    } else {
                        apply_vertex_metadata_update_txn(
                            &txn,
                            cell_id,
                            vertex_id,
                            &VertexMetadata::default(),
                            &metadata,
                            epoch,
                        )
                        .await?;
                    }
                }
                Some(previous) => {
                    let mut merged = previous.clone();
                    merged.labels.extend(metadata.labels.iter().cloned());
                    merged.properties.extend(
                        metadata
                            .properties
                            .iter()
                            .map(|(k, v)| (k.clone(), v.clone())),
                    );
                    if merged != previous {
                        apply_vertex_metadata_update_txn(
                            &txn, cell_id, vertex_id, &previous, &merged, epoch,
                        )
                        .await?;
                    }
                }
            }
            for (index, edge) in plan.edges.iter().enumerate() {
                if edge.merge && trigger(edge) == (slot, false) {
                    let found = match_merged_relationship(
                        &txn,
                        cell_id,
                        epoch,
                        plan,
                        index,
                        &ids,
                        &result.vertex_ids,
                        &resolved,
                        &planned,
                    )
                    .await?;
                    apply_merged_relationship(
                        plan,
                        index,
                        found,
                        &resolved,
                        &mut merged_ends,
                        &mut skipped,
                        &mut relationship_of,
                    )?;
                }
            }
            // A relationship whose ends are now both written is one a later
            // row's MERGE can match.
            for (index, edge) in plan.edges.iter().enumerate() {
                if edge.src.max(edge.dst) == slot && !skipped.contains(&index) {
                    planned.push((
                        index,
                        result.vertex_ids[edge.src],
                        result.vertex_ids[edge.dst],
                    ));
                }
            }
        }
        ids.finish(&txn)?;

        // Relationship ids are allocated here, in plan order, so the caller
        // can bind each created relationship; the import then writes them as
        // given.
        let mut next_relationship_id =
            read_counter_txn(&txn, &keys::last_relationship_id(cell_id)).await?;
        result.relationship_ids = next_available_relationship_ids_txn(
            &txn,
            cell_id,
            &mut next_relationship_id,
            plan.edges.len(),
            "CREATE",
        )
        .await?;
        // A merge that matched binds the relationship it matched: one in the
        // store (its id), one an earlier row of this plan creates (that
        // row's), or a structural edge without a record (none to bind).
        // A `SET` after the MERGE is written on what it matched too.
        let mut set_on_planned = BTreeMap::<usize, EdgeMetadata>::new();
        for (index, matched) in relationship_of {
            let set = &plan.edges[index].set;
            match matched {
                MergedRelationship::Stored(id) => {
                    result.relationship_ids[index] = id;
                    if !set.properties.is_empty() {
                        let (src, dst) = (
                            result.vertex_ids[plan.edges[index].src],
                            result.vertex_ids[plan.edges[index].dst],
                        );
                        let key =
                            keys::relationship(cell_id, &plan.edges[index].edge_type, src, dst, id);
                        let value = read_txn_remote(&txn, &key).await?.ok_or_else(|| {
                            GraphError::CorruptValue {
                                key: key.clone(),
                                reason: "a matched relationship has no record".to_string(),
                            }
                        })?;
                        let mut record = decode_relationship_record(&key, &value)?;
                        let previous = record.metadata.clone();
                        record.metadata.properties.extend(set.properties.clone());
                        if record.metadata != previous {
                            txn.counted_put(
                                key.as_bytes(),
                                encode_relationship_record(&record).as_slice(),
                            )?;
                            delete_relationship_property_indexes_txn(&txn, &record, &previous)?;
                            put_relationship_property_indexes_txn(&txn, &record).await?;
                        }
                    }
                }
                MergedRelationship::Planned(other) => {
                    result.relationship_ids[index] = result.relationship_ids[other];
                    set_on_planned
                        .entry(other)
                        .or_default()
                        .properties
                        .extend(set.properties.clone());
                }
                MergedRelationship::Structural => {
                    if !set.properties.is_empty() {
                        return Err(GraphError::UnsupportedQuery {
                            dialect: "OpenCypher",
                            feature: "SET on a merged relationship stored without a record is not supported"
                                .to_string(),
                        });
                    }
                    result.relationship_ids[index] = 0;
                }
            }
        }
        let resolve = |slot: &usize| result.vertex_ids[*slot];
        let mut by_type = BTreeMap::<&str, Vec<RelationshipMutation>>::new();
        for (index, (edge, relationship_id)) in
            plan.edges.iter().zip(&result.relationship_ids).enumerate()
        {
            if skipped.contains(&index) {
                continue;
            }
            by_type
                .entry(edge.edge_type.as_str())
                .or_default()
                .push(RelationshipMutation {
                    cell_id: cell_id.to_string(),
                    edge_type: edge.edge_type.clone(),
                    src: resolve(&edge.src),
                    dst: resolve(&edge.dst),
                    relationship_id: *relationship_id,
                    // What it is created with: its pattern, its own SET, and
                    // the SETs of later rows' MERGEs that matched it.
                    metadata: {
                        let mut metadata = edge.metadata.clone();
                        metadata.properties.extend(edge.set.properties.clone());
                        if let Some(later) = set_on_planned.get(&index) {
                            metadata.properties.extend(later.properties.clone());
                        }
                        metadata
                    },
                });
        }
        for (edge_type, relationships) in by_type {
            let imported = self
                .import_relationships_in_txn(
                    &txn,
                    cell_id,
                    edge_type,
                    &relationships,
                    idempotency_key,
                    RelationshipImportOptions {
                        endpoint_labels: None,
                        create_always: false,
                        update_existing_metadata: false,
                        merge_policy: None,
                        operation: "create_graph",
                        endpoints_exist: true,
                        integer_ids_pinned: false,
                    },
                    false,
                )
                .await?;
            result.created_relationships += imported.relationships_inserted;
            result.created_edges += imported.structural_edges_inserted;
        }
        result.matched_relationships = skipped.len() as u64;
        // What a replay derives it from (see `matched_relationships`).
        debug_assert_eq!(
            result.matched_relationships + result.created_relationships,
            plan.edges.len() as u64
        );
        txn.counted_put(
            idem_key.as_bytes(),
            encode_create_graph_idempotency(fingerprint, &result),
        )?;
        commit_txn_strict(txn, self.await_durable_writes).await?;
        Ok(result)
    }
}

#[cfg(feature = "opencypher")]
fn create_graph_fingerprint(
    cell_id: &str,
    plan: &crate::query::opencypher::CreateGraphPlan,
) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in format!("{cell_id}\0{plan:?}").bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(feature = "opencypher")]
fn encode_create_graph_idempotency(fingerprint: u64, result: &CreateGraphResult) -> Vec<u8> {
    let join = |ids: &[u64]| ids.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
    format!(
        "create_graph2\t{fingerprint}\t{}\t{}\t{}\t{}\t{}\n",
        result.created_vertices,
        result.created_relationships,
        result.created_edges,
        join(&result.vertex_ids),
        join(&result.relationship_ids),
    )
    .into_bytes()
}

#[cfg(feature = "opencypher")]
fn decode_create_graph_idempotency(
    key: &str,
    idempotency_key: &str,
    fingerprint: u64,
    value: &[u8],
) -> Result<CreateGraphResult> {
    let corrupt = || GraphError::CorruptValue {
        key: key.to_string(),
        reason: "invalid create-graph idempotency record".to_string(),
    };
    let text = std::str::from_utf8(value).map_err(|_| corrupt())?;
    // Only the newline: `trim_end` also took the tabs of empty trailing fields
    // (a CREATE without relationships), and the record read back as corrupt.
    let fields: Vec<&str> = text.trim_end_matches('\n').split('\t').collect();
    let [tag, stored, vertices, relationships, edges, ids, relationship_ids] = fields.as_slice()
    else {
        return Err(corrupt());
    };
    if *tag != "create_graph2" {
        return Err(corrupt());
    }
    let parse_ids = |text: &str| -> Result<Vec<u64>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        text.split(',')
            .map(|id| id.parse().map_err(|_| corrupt()))
            .collect()
    };
    if stored.parse::<u64>().map_err(|_| corrupt())? != fingerprint {
        return Err(GraphError::IdempotencyConflict {
            operation: "create-graph",
            idempotency_key: idempotency_key.to_string(),
            reason: "the key was used for a different CREATE",
        });
    }
    Ok(CreateGraphResult {
        vertex_ids: parse_ids(ids)?,
        relationship_ids: parse_ids(relationship_ids)?,
        created_vertices: vertices.parse().map_err(|_| corrupt())?,
        created_relationships: relationships.parse().map_err(|_| corrupt())?,
        created_edges: edges.parse().map_err(|_| corrupt())?,
        matched_relationships: 0,
    })
}

async fn apply_vertex_metadata_update_txn(
    txn: &DbTransaction,
    cell_id: &str,
    vertex_id: VertexId,
    previous: &VertexMetadata,
    next: &VertexMetadata,
    epoch: StorageSequence,
) -> Result<()> {
    crate::core::state::count_write(|counters| {
        counters.labels_added += next.labels.difference(&previous.labels).count() as u64;
        counters.labels_removed += previous.labels.difference(&next.labels).count() as u64;
        counters.properties_set += changed_property_count(&previous.properties, &next.properties);
    });
    write_vertex_metadata_txn(txn, cell_id, vertex_id, previous, next, epoch).await
}

/// Properties set, changed or removed between two property maps.
fn changed_property_count(
    previous: &BTreeMap<String, VertexPropertyValue>,
    next: &BTreeMap<String, VertexPropertyValue>,
) -> u64 {
    let set = next
        .iter()
        .filter(|(key, value)| previous.get(*key) != Some(value))
        .count();
    let removed = previous
        .keys()
        .filter(|key| !next.contains_key(*key))
        .count();
    (set + removed) as u64
}

/// `apply_vertex_metadata_update_txn` without counting: a deleted vertex's
/// labels and properties are not changes a statement reports.
async fn write_vertex_metadata_txn(
    txn: &DbTransaction,
    cell_id: &str,
    vertex_id: VertexId,
    previous: &VertexMetadata,
    next: &VertexMetadata,
    _epoch: StorageSequence,
) -> Result<()> {
    validate_vertex_metadata(next)?;
    let vertex_key = keys::vertex(cell_id, vertex_id);
    delete_vertex_metadata_indexes_txn(txn, cell_id, vertex_id, previous)?;
    if next.labels.is_empty() && next.properties.is_empty() {
        txn.counted_delete(vertex_key.as_bytes())?;
    } else {
        txn.counted_put(
            vertex_key.as_bytes(),
            encode_vertex_metadata(next).as_slice(),
        )?;
        put_vertex_metadata_indexes_txn(txn, cell_id, vertex_id, next)?;
        #[cfg(feature = "opencypher")]
        check_unique_constraints_txn(txn, cell_id, vertex_id, previous, next).await?;
    }
    for label in next.labels.difference(&previous.labels) {
        adjust_vertex_label_count_txn(txn, cell_id, label, true).await?;
    }
    for label in previous.labels.difference(&next.labels) {
        adjust_vertex_label_count_txn(txn, cell_id, label, false).await?;
    }
    Ok(())
}

/// Refuses the write when `next` gives the vertex a label and values some
/// other vertex already holds under a uniqueness constraint
/// (`schema::unique_rules_txn`), checked at each write as Neo4j does (so a
/// swap of two values in one `SET` is refused too). The transaction reads
/// its own writes and tracks what it read, so two nodes of one statement
/// collide here and a concurrent duplicate conflicts at commit.
#[cfg(feature = "opencypher")]
async fn check_unique_constraints_txn(
    txn: &DbTransaction,
    cell_id: &str,
    vertex_id: VertexId,
    previous: &VertexMetadata,
    next: &VertexMetadata,
) -> Result<()> {
    use super::schema::constrained_value;
    if next.labels.is_empty() {
        return Ok(());
    }
    let rules = super::schema::unique_rules_txn(txn, cell_id).await?;
    for rule in rules.iter().filter(|rule| !rule.target.relationship) {
        let Some(label) = rule.target.label.as_deref() else {
            continue;
        };
        if !next.labels.contains(label) {
            continue;
        }
        let properties = &rule.target.properties;
        let Some(values) = properties
            .iter()
            .map(|property| constrained_value(vertex_id, next, property))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let unchanged = previous.labels.contains(label)
            && properties.iter().zip(&values).all(|(property, value)| {
                constrained_value(vertex_id, previous, property).as_ref() == Some(value)
            });
        if unchanged {
            continue;
        }
        if let Some(holder) =
            unique_holder_txn(txn, cell_id, label, properties, vertex_id, &values).await?
        {
            return Err(GraphError::UnsupportedQuery {
                dialect: "OpenCypher",
                feature: format!(
                    "Node({holder}) already exists with label `{label}` and {} \
                     (ConstraintValidationFailed)",
                    super::schema::describe_values(properties, &values)
                ),
            });
        }
    }
    Ok(())
}

/// Another vertex with `label` holding `values` of `properties`.
#[cfg(feature = "opencypher")]
async fn unique_holder_txn(
    txn: &DbTransaction,
    cell_id: &str,
    label: &str,
    properties: &[String],
    vertex_id: VertexId,
    values: &[VertexPropertyValue],
) -> Result<Option<VertexId>> {
    use super::schema::constrained_value;
    let mut candidates = BTreeSet::new();
    for encoded in crate::shard::query::equivalent_property_index_keys(&values[0]) {
        let prefix = keys::vertex_property_index_prefix(cell_id, &properties[0], &encoded);
        let mut iter = txn.scan_prefix(prefix.as_bytes(), ..).await?;
        while let Some(kv) = iter.next().await? {
            candidates.insert(decode_u64(&String::from_utf8_lossy(&kv.key), &kv.value)?);
        }
    }
    // An integer `id` below the automatic range is the vertex it names,
    // which stores no `id` to find in the index.
    if properties[0] == "id" {
        let pinned = match &values[0] {
            VertexPropertyValue::Integer(id) => Some(*id),
            VertexPropertyValue::SignedInteger(id) => u64::try_from(*id).ok(),
            VertexPropertyValue::Float(float) => VertexPropertyValue::exact_u64_from_f64(float.0),
            _ => None,
        };
        if let Some(id) = pinned.filter(|id| *id < AUTO_VERTEX_ID_BASE) {
            candidates.insert(id);
        }
    }
    candidates.remove(&vertex_id);
    for other in candidates {
        let Some(metadata) = read_vertex_metadata_txn(txn, cell_id, other).await? else {
            continue;
        };
        if !metadata.labels.contains(label) {
            continue;
        }
        let same = properties.iter().zip(values).all(|(property, value)| {
            constrained_value(other, &metadata, property)
                .is_some_and(|held| crate::shard::query::vertex_property_values_equal(&held, value))
        });
        if same {
            return Ok(Some(other));
        }
    }
    Ok(None)
}

/// One vertex gained or lost `label`. A transaction reads its own writes, so
/// several vertices of one label in one transaction add up. Before the cell's
/// counts are backfilled a counter can be short (vertices written earlier were
/// never counted), so it saturates at zero; the backfill replaces it.
async fn adjust_vertex_label_count_txn(
    txn: &DbTransaction,
    cell_id: &str,
    label: &str,
    added: bool,
) -> Result<()> {
    let key = keys::vertex_label_count(cell_id, label);
    let current = read_counter_txn(txn, &key).await?;
    let next = if added {
        current.saturating_add(1)
    } else {
        current.saturating_sub(1)
    };
    if next == 0 {
        txn.counted_delete(key.as_bytes())?;
    } else {
        txn.counted_put(key.as_bytes(), encode_u64(next).as_slice())?;
    }
    Ok(())
}

fn put_vertex_metadata_indexes_txn(
    txn: &DbTransaction,
    cell_id: &str,
    vertex_id: VertexId,
    metadata: &VertexMetadata,
) -> Result<()> {
    for label in &metadata.labels {
        txn.counted_put(
            keys::vertex_label(cell_id, label, vertex_id).as_bytes(),
            encode_u64(vertex_id).as_slice(),
        )?;
    }
    for (property, value) in &metadata.properties {
        txn.counted_put(
            keys::vertex_property_index(
                cell_id,
                property,
                &encode_vertex_property_value_key(value),
                vertex_id,
            )
            .as_bytes(),
            encode_u64(vertex_id).as_slice(),
        )?;
    }
    Ok(())
}

fn delete_vertex_metadata_indexes_txn(
    txn: &DbTransaction,
    cell_id: &str,
    vertex_id: VertexId,
    metadata: &VertexMetadata,
) -> Result<()> {
    for label in &metadata.labels {
        txn.counted_delete(keys::vertex_label(cell_id, label, vertex_id).as_bytes())?;
    }
    for (property, value) in &metadata.properties {
        txn.counted_delete(
            keys::vertex_property_index(
                cell_id,
                property,
                &encode_vertex_property_value_key(value),
                vertex_id,
            )
            .as_bytes(),
        )?;
    }
    Ok(())
}

async fn apply_edge_metadata_update_txn(
    txn: &DbTransaction,
    target: EdgeMetadataTarget<'_>,
    previous: &EdgeMetadata,
    next: &EdgeMetadata,
    _epoch: StorageSequence,
) -> Result<()> {
    validate_edge_metadata(next)?;
    let edge_metadata_key =
        keys::edge_metadata(target.cell_id, target.edge_type, target.src, target.dst);
    delete_edge_metadata_indexes_txn(txn, target, previous)?;
    if next.properties.is_empty() {
        txn.counted_delete(edge_metadata_key.as_bytes())?;
    } else {
        txn.counted_put(
            edge_metadata_key.as_bytes(),
            encode_edge_metadata(next).as_slice(),
        )?;
        put_edge_metadata_indexes_txn(txn, target, next)?;
        #[cfg(feature = "opencypher")]
        check_relationship_unique_txn(
            txn,
            target.cell_id,
            target.edge_type,
            target.src,
            target.dst,
        )
        .await?;
    }
    Ok(())
}

/// The relationships of `src -> dst` of `edge_type` with their properties
/// as reads see them: each relationship record over the edge's metadata,
/// or, without records, the edge itself.
#[cfg(feature = "opencypher")]
async fn pair_relationships_txn(
    txn: &DbTransaction,
    cell_id: &str,
    edge_type: &str,
    src: VertexId,
    dst: VertexId,
) -> Result<Vec<(Option<RelationshipId>, EdgeMetadata)>> {
    let metadata_key = keys::edge_metadata(cell_id, edge_type, src, dst);
    let structural = match read_txn_remote(txn, &metadata_key).await? {
        Some(value) => decode_edge_metadata(&metadata_key, &value)?,
        None => EdgeMetadata::default(),
    };
    let prefix = keys::relationship_edge_prefix(cell_id, edge_type, src, dst);
    let mut relationships = Vec::new();
    let mut iter = txn.scan_prefix(prefix.as_bytes(), ..).await?;
    while let Some(kv) = iter.next().await? {
        let record = decode_relationship_record(&String::from_utf8_lossy(&kv.key), &kv.value)?;
        let mut merged = structural.clone();
        merged.properties.extend(record.metadata.properties);
        relationships.push((Some(record.relationship_id), merged));
    }
    if relationships.is_empty() && !structural.properties.is_empty() {
        relationships.push((None, structural));
    }
    Ok(relationships)
}

/// Refuses the write when a relationship of `src -> dst` now holds the values
/// of a relationship uniqueness constraint another relationship of its type
/// holds (`schema::unique_rules_txn`), checked at each write as for nodes.
#[cfg(feature = "opencypher")]
async fn check_relationship_unique_txn(
    txn: &DbTransaction,
    cell_id: &str,
    edge_type: &str,
    src: VertexId,
    dst: VertexId,
) -> Result<()> {
    let rules = super::schema::unique_rules_txn(txn, cell_id).await?;
    let rules = rules
        .iter()
        .filter(|rule| rule.target.relationship && rule.target.label.as_deref() == Some(edge_type))
        .collect::<Vec<_>>();
    if rules.is_empty() {
        return Ok(());
    }
    let relationships = pair_relationships_txn(txn, cell_id, edge_type, src, dst).await?;
    for rule in rules {
        let properties = &rule.target.properties;
        for (relationship_id, metadata) in &relationships {
            let Some(values) = properties
                .iter()
                .map(|property| metadata.properties.get(property).cloned())
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            if let Some(holder) = relationship_unique_holder_txn(
                txn,
                cell_id,
                edge_type,
                properties,
                (src, dst, *relationship_id),
                &values,
            )
            .await?
            {
                return Err(GraphError::UnsupportedQuery {
                    dialect: "OpenCypher",
                    feature: format!(
                        "Relationship({holder}) already exists with type `{edge_type}` and {} \
                         (ConstraintValidationFailed)",
                        super::schema::describe_values(properties, &values)
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Another relationship of `edge_type` holding `values` of `properties`,
/// named `src->dst` or `src->dst#id`.
#[cfg(feature = "opencypher")]
async fn relationship_unique_holder_txn(
    txn: &DbTransaction,
    cell_id: &str,
    edge_type: &str,
    properties: &[String],
    itself: (VertexId, VertexId, Option<RelationshipId>),
    values: &[VertexPropertyValue],
) -> Result<Option<String>> {
    let ends = |key: &str, skip: usize| -> Option<(VertexId, VertexId)> {
        let mut parts = key.rsplit('/').skip(skip);
        let dst = parts.next()?.parse().ok()?;
        let src = parts.next()?.parse().ok()?;
        Some((src, dst))
    };
    let mut pairs = BTreeSet::new();
    for encoded in crate::shard::query::equivalent_property_index_keys(&values[0]) {
        for (prefix, skip) in [
            (
                keys::edge_property_index_prefix(cell_id, edge_type, &properties[0], &encoded),
                0,
            ),
            (
                keys::relationship_property_index_prefix(
                    cell_id,
                    edge_type,
                    &properties[0],
                    &encoded,
                ),
                1,
            ),
        ] {
            let mut iter = txn.scan_prefix(prefix.as_bytes(), ..).await?;
            while let Some(kv) = iter.next().await? {
                if let Some(pair) = ends(&String::from_utf8_lossy(&kv.key), skip) {
                    pairs.insert(pair);
                }
            }
        }
    }
    for (src, dst) in pairs {
        for (relationship_id, metadata) in
            pair_relationships_txn(txn, cell_id, edge_type, src, dst).await?
        {
            if (src, dst, relationship_id) == itself {
                continue;
            }
            let same = properties.iter().zip(values).all(|(property, value)| {
                metadata.properties.get(property).is_some_and(|held| {
                    crate::shard::query::vertex_property_values_equal(held, value)
                })
            });
            if same {
                return Ok(Some(match relationship_id {
                    Some(id) => format!("{src}->{dst}#{id}"),
                    None => format!("{src}->{dst}"),
                }));
            }
        }
    }
    Ok(None)
}

/// Two relationships of `edge_type` already holding equal values of
/// `properties` (named as `relationship_unique_holder_txn` names them), and
/// the values: what refuses a new relationship uniqueness constraint.
#[cfg(feature = "opencypher")]
pub(crate) async fn existing_relationship_duplicate_txn(
    txn: &DbTransaction,
    cell_id: &str,
    edge_type: &str,
    properties: &[String],
) -> Result<Option<(String, String, Vec<VertexPropertyValue>)>> {
    let mut pairs = BTreeSet::new();
    let ends = |key: &str, skip: usize| -> Option<(VertexId, VertexId)> {
        let mut parts = key.rsplit('/').skip(skip);
        let dst = parts.next()?.parse().ok()?;
        let src = parts.next()?.parse().ok()?;
        Some((src, dst))
    };
    for (prefix, skip) in [
        (keys::edge_metadata_type_prefix(cell_id, edge_type), 0),
        (
            format!(
                "{}{}/",
                keys::relationship_cell_prefix(cell_id),
                crate::codec::name_component(edge_type)
            ),
            1,
        ),
    ] {
        let mut iter = txn.scan_prefix(prefix.as_bytes(), ..).await?;
        while let Some(kv) = iter.next().await? {
            if let Some(pair) = ends(&String::from_utf8_lossy(&kv.key), skip) {
                pairs.insert(pair);
            }
        }
    }
    let mut seen = BTreeMap::<Vec<String>, String>::new();
    for (src, dst) in pairs {
        for (relationship_id, metadata) in
            pair_relationships_txn(txn, cell_id, edge_type, src, dst).await?
        {
            let Some(values) = properties
                .iter()
                .map(|property| metadata.properties.get(property).cloned())
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let canonical = values
                .iter()
                .map(|value| {
                    crate::shard::query::equivalent_property_index_keys(value)
                        .into_iter()
                        .min()
                        .unwrap_or_default()
                })
                .collect::<Vec<_>>();
            let name = match relationship_id {
                Some(id) => format!("{src}->{dst}#{id}"),
                None => format!("{src}->{dst}"),
            };
            if let Some(first) = seen.insert(canonical, name.clone()) {
                return Ok(Some((first, name, values)));
            }
        }
    }
    Ok(None)
}

#[derive(Clone, Copy)]
struct EdgeMetadataTarget<'a> {
    cell_id: &'a str,
    edge_type: &'a str,
    src: VertexId,
    dst: VertexId,
}

fn put_edge_metadata_indexes_txn(
    txn: &DbTransaction,
    target: EdgeMetadataTarget<'_>,
    metadata: &EdgeMetadata,
) -> Result<()> {
    for (property, value) in &metadata.properties {
        txn.counted_put(
            keys::edge_property_index(
                target.cell_id,
                target.edge_type,
                property,
                &encode_vertex_property_value_key(value),
                target.src,
                target.dst,
            )
            .as_bytes(),
            encode_u64(target.dst).as_slice(),
        )?;
    }
    Ok(())
}

async fn put_relationship_property_indexes_txn(
    txn: &DbTransaction,
    record: &RelationshipRecord,
) -> Result<()> {
    for (property, value) in &record.metadata.properties {
        txn.counted_put(
            keys::relationship_property_index(
                &record.cell_id,
                &record.edge_type,
                property,
                &encode_vertex_property_value_key(value),
                record.src,
                record.dst,
                record.relationship_id,
            )
            .as_bytes(),
            encode_u64(record.relationship_id).as_slice(),
        )?;
    }
    #[cfg(feature = "opencypher")]
    check_relationship_unique_txn(
        txn,
        &record.cell_id,
        &record.edge_type,
        record.src,
        record.dst,
    )
    .await?;
    Ok(())
}

async fn read_txn_remote_many(
    txn: &DbTransaction,
    keys: impl IntoIterator<Item = String>,
) -> Result<BTreeMap<String, Option<Bytes>>> {
    let keys = keys.into_iter().collect::<BTreeSet<_>>();
    // Callers finish each read phase before mutating the transaction. Every
    // point read still records its key for serializable conflict detection;
    // bounded overlap only hides independent object-store round trips.
    stream::iter(keys.into_iter().map(|key| async move {
        let value = read_txn_remote(txn, &key).await?;
        Ok::<_, GraphError>((key, value))
    }))
    .buffer_unordered(RELATIONSHIP_IMPORT_READ_CONCURRENCY)
    .try_collect()
    .await
}

fn counter_value(
    values: &BTreeMap<String, Option<Bytes>>,
    key: &str,
    fresh_cell: bool,
) -> Result<u64> {
    if fresh_cell {
        return Ok(0);
    }
    match values.get(key) {
        Some(Some(value)) => decode_u64(key, value),
        Some(None) => Ok(0),
        None => Err(GraphError::CorruptValue {
            key: key.to_string(),
            reason: "batched counter read did not include the requested key".to_string(),
        }),
    }
}

async fn next_available_relationship_ids_txn(
    txn: &DbTransaction,
    cell_id: &str,
    cursor: &mut RelationshipId,
    count: usize,
    operation: &str,
) -> Result<Vec<RelationshipId>> {
    let mut available = Vec::with_capacity(count);
    while available.len() < count {
        let remaining = count - available.len();
        let mut candidates = Vec::with_capacity(remaining);
        for _ in 0..remaining {
            *cursor = cursor
                .checked_add(1)
                .ok_or_else(|| GraphError::CorruptValue {
                    key: keys::last_relationship_id(cell_id),
                    reason: format!("relationship id overflow during {operation}"),
                })?;
            candidates.push(*cursor);
        }
        // The candidates are consecutive: one scan of their id range finds the
        // few taken (an id a caller assigned) instead of a point read each,
        // 1,000 absent keys per ERB import batch. The scan reads the whole
        // range in this transaction, so an id written meanwhile conflicts.
        let (Some(first), Some(last)) = (candidates.first(), candidates.last()) else {
            break;
        };
        let prefix = keys::relationship_id(cell_id, 0);
        let prefix = &prefix[..prefix.len() - 20];
        let mut taken = BTreeSet::new();
        let mut iter = txn
            .scan_prefix(
                prefix.as_bytes(),
                format!("{first:020}").into_bytes()..=format!("{last:020}").into_bytes(),
            )
            .await?;
        while let Some(kv) = iter.next().await? {
            taken.insert(kv.key);
        }
        for relationship_id in candidates {
            let key = keys::relationship_id(cell_id, relationship_id);
            if !taken.contains(key.as_bytes()) {
                available.push(relationship_id);
            }
        }
    }
    Ok(available)
}

#[cfg(feature = "opencypher")]
async fn relationship_records_for_edge_property_txn(
    txn: &DbTransaction,
    lookup: RelationshipPropertyTxnLookup<'_>,
) -> Result<Vec<RelationshipRecord>> {
    let RelationshipPropertyTxnLookup {
        cell_id,
        edge_type,
        src,
        dst,
        property,
        value,
    } = lookup;
    let encoded = encode_vertex_property_value_key(value);
    let prefix = keys::relationship_property_index_edge_prefix(
        cell_id, edge_type, property, &encoded, src, dst,
    );
    let mut iter = txn.scan_prefix(prefix.as_bytes(), ..).await?;
    let mut relationships = Vec::new();
    while let Some(kv) = iter.next().await? {
        let key = String::from_utf8_lossy(&kv.key).into_owned();
        let (
            parsed_cell_id,
            parsed_edge_type,
            parsed_property,
            parsed_encoded,
            parsed_src,
            parsed_dst,
            relationship_id,
        ) = parse_relationship_property_index_key(&key)?;
        if parsed_cell_id != cell_id
            || parsed_edge_type != edge_type
            || parsed_property != property
            || parsed_encoded != encoded
            || parsed_src != src
            || parsed_dst != dst
        {
            return Err(GraphError::CorruptValue {
                key,
                reason: "relationship property index escaped its requested prefix".to_string(),
            });
        }
        let record_key = keys::relationship(cell_id, edge_type, src, dst, relationship_id);
        let Some(record_value) = read_txn_remote(txn, &record_key).await? else {
            return Err(GraphError::CorruptValue {
                key,
                reason: format!("relationship property index points at missing {record_key}"),
            });
        };
        let record = decode_relationship_record(&record_key, &record_value)?;
        if record.metadata.properties.get(property) == Some(value) {
            relationships.push(record);
        }
    }
    relationships.sort_by_key(|record| record.relationship_id);
    relationships.dedup_by_key(|record| record.relationship_id);
    Ok(relationships)
}

/// What a merged relationship's pattern matches: each pair of candidate
/// ends (a written end is itself; an introduced merged end, the nodes with
/// its `id`, labels and properties) that a relationship of its type and
/// properties joins, in the store or created by an earlier row of the plan.
#[cfg(feature = "opencypher")]
#[allow(clippy::too_many_arguments)]
async fn match_merged_relationship(
    txn: &DbTransaction,
    cell_id: &str,
    epoch: StorageSequence,
    plan: &crate::query::opencypher::CreateGraphPlan,
    index: usize,
    ids: &NodeIdentities,
    vertex_ids: &[VertexId],
    resolved: &[bool],
    planned: &[(usize, VertexId, VertexId)],
) -> Result<Vec<MergedMatch>> {
    use crate::query::opencypher::CreateNodeRef;
    let edge = &plan.edges[index];
    let mut ends = Vec::new();
    for end in [edge.src, edge.dst] {
        ends.push(match &plan.nodes[end] {
            _ if resolved[end] => vec![(
                vertex_ids[end],
                read_vertex_metadata_txn(txn, cell_id, vertex_ids[end])
                    .await?
                    .unwrap_or_default(),
            )],
            (CreateNodeRef::Bound(vertex), _) => vec![(
                *vertex,
                read_vertex_metadata_txn(txn, cell_id, *vertex)
                    .await?
                    .unwrap_or_default(),
            )],
            (CreateNodeRef::Merged, pattern) => ids.matching(txn, pattern).await?,
            (CreateNodeRef::New, _) => Vec::new(),
        });
    }
    let mut found = Vec::new();
    for (src, src_metadata) in &ends[0] {
        for (dst, dst_metadata) in &ends[1] {
            let earlier = planned.iter().find(|(other, s, d)| {
                (*s, *d) == (*src, *dst)
                    && plan.edges[*other].edge_type == edge.edge_type
                    && edge_metadata_contains(&plan.edges[*other].metadata, &edge.metadata)
            });
            let relationship = match earlier {
                Some((other, ..)) => Some(MergedRelationship::Planned(*other)),
                None => {
                    let records = live_relationships_for_edge_txn(
                        txn,
                        cell_id,
                        &edge.edge_type,
                        *src,
                        *dst,
                        epoch,
                    )
                    .await?;
                    let structural_only = records.is_empty()
                        && edge.metadata.properties.is_empty()
                        && edge_epoch_at_txn(txn, cell_id, &edge.edge_type, *src, *dst, epoch)
                            .await?
                            .is_some();
                    records
                        .into_iter()
                        .filter(|r| edge_metadata_contains(&r.metadata, &edge.metadata))
                        .map(|r| r.relationship_id)
                        .min()
                        .map(MergedRelationship::Stored)
                        .or(structural_only.then_some(MergedRelationship::Structural))
                }
            };
            if let Some(relationship) = relationship {
                found.push(MergedMatch {
                    src: (*src, src_metadata.clone()),
                    dst: (*dst, dst_metadata.clone()),
                    relationship,
                });
            }
        }
    }
    Ok(found)
}

#[cfg(feature = "opencypher")]
struct MergedMatch {
    src: (VertexId, VertexMetadata),
    dst: (VertexId, VertexMetadata),
    relationship: MergedRelationship,
}

/// A merged relationship's outcome: one match binds its introduced ends and
/// skips the write; none leaves them to be created with it, afresh.
#[cfg(feature = "opencypher")]
fn apply_merged_relationship(
    plan: &crate::query::opencypher::CreateGraphPlan,
    index: usize,
    found: Vec<MergedMatch>,
    resolved: &[bool],
    merged_ends: &mut BTreeMap<usize, Option<(VertexId, VertexMetadata)>>,
    skipped: &mut BTreeSet<usize>,
    relationship_of: &mut BTreeMap<usize, MergedRelationship>,
) -> Result<()> {
    use crate::query::opencypher::CreateNodeRef;
    let edge = &plan.edges[index];
    let mut found = found.into_iter();
    match (found.next(), found.next()) {
        (None, _) => {
            for end in [edge.src, edge.dst] {
                if matches!(plan.nodes[end].0, CreateNodeRef::Merged) && !resolved[end] {
                    merged_ends.insert(end, None);
                }
            }
        }
        (Some(matched), None) => {
            for (end, vertex) in [(edge.src, matched.src), (edge.dst, matched.dst)] {
                if !resolved[end] {
                    merged_ends.insert(end, Some(vertex));
                }
            }
            skipped.insert(index);
            relationship_of.insert(index, matched.relationship);
        }
        (Some(_), Some(_)) => {
            return Err(GraphError::UnsupportedQuery {
                dialect: "OpenCypher",
                feature: format!(
                    "MERGE of `{}` matched several existing paths; one row per match is not \
                     supported in this write yet",
                    edge.edge_type
                ),
            })
        }
    }
    Ok(())
}

/// What a merged relationship matched (`create_graph_txn_locked`).
#[cfg(feature = "opencypher")]
#[derive(Clone, Copy)]
enum MergedRelationship {
    /// A relationship in the store.
    Stored(RelationshipId),
    /// The relationship an earlier row of the same plan creates.
    Planned(usize),
    /// A structural edge without a relationship record.
    Structural,
}

/// Whether a relationship's metadata has every property the pattern names.
#[cfg(feature = "opencypher")]
fn edge_metadata_contains(metadata: &EdgeMetadata, pattern: &EdgeMetadata) -> bool {
    pattern
        .properties
        .iter()
        .all(|(property, value)| metadata.properties.get(property) == Some(value))
}

#[cfg(feature = "opencypher")]
async fn read_vertex_metadata_txn(
    txn: &DbTransaction,
    cell_id: &str,
    vertex_id: VertexId,
) -> Result<Option<VertexMetadata>> {
    let key = keys::vertex(cell_id, vertex_id);
    read_txn_remote(txn, &key)
        .await?
        .map(|value| decode_vertex_metadata(&key, &value))
        .transpose()
}

/// Node identities as a write assigns them. An integer `id` is a property
/// (Neo4j's model); the vertex id is where it is stored: the vertex N for a
/// node with `id` N while no other node holds it (no `id` stored: the
/// identity is the value), else a vertex from the automatic range that
/// stores `id: N`, found through the `id` property index, its cell marked
/// (`keys::shared_integer_ids`) so reads look there too. Kùzu resolves user
/// keys to internal node ids through a primary-key index the same way; here
/// the common case, a key no other node holds, needs no index at all.
#[cfg(feature = "opencypher")]
struct NodeIdentities {
    cell_id: String,
    /// The automatic id counter, read when first needed.
    next_auto: Option<VertexId>,
    shared: bool,
    marked_now: bool,
}

#[cfg(feature = "opencypher")]
impl NodeIdentities {
    async fn open(txn: &DbTransaction, cell_id: &str) -> Result<Self> {
        let shared = read_txn_remote(txn, &keys::shared_integer_ids(cell_id))
            .await?
            .is_some();
        Ok(Self {
            cell_id: cell_id.to_string(),
            next_auto: None,
            shared,
            marked_now: false,
        })
    }

    async fn next_auto(&mut self, txn: &DbTransaction) -> Result<VertexId> {
        let current = match self.next_auto {
            Some(current) => current,
            None => read_counter_txn(txn, &keys::last_auto_vertex_id(&self.cell_id))
                .await?
                .max(AUTO_VERTEX_ID_BASE),
        };
        let next = current
            .checked_add(1)
            .ok_or_else(|| GraphError::CorruptValue {
                key: keys::last_auto_vertex_id(&self.cell_id),
                reason: "automatic vertex id overflow".to_string(),
            })?;
        self.next_auto = Some(next);
        Ok(next)
    }

    /// The vertex a new node with `metadata` gets; an `id` the identity
    /// carries is taken out of what is stored.
    async fn claim(
        &mut self,
        txn: &DbTransaction,
        metadata: &mut VertexMetadata,
    ) -> Result<VertexId> {
        if let Some(VertexPropertyValue::Integer(id)) = metadata.properties.get("id").cloned() {
            if id < AUTO_VERTEX_ID_BASE {
                if read_txn_remote(txn, &keys::vertex(&self.cell_id, id))
                    .await?
                    .is_none()
                {
                    metadata.properties.remove("id");
                    return Ok(id);
                }
                if !self.shared {
                    self.shared = true;
                    self.marked_now = true;
                }
            }
        }
        self.next_auto(txn).await
    }

    /// The nodes whose `id` is the pattern's and that have its labels and
    /// other properties: the vertex the identity names, and those storing
    /// the `id` (always for a text one; an integer one only in a marked cell).
    async fn matching(
        &self,
        txn: &DbTransaction,
        pattern: &VertexMetadata,
    ) -> Result<Vec<(VertexId, VertexMetadata)>> {
        // The plan required an `id` (`template_node`), so one missing here
        // evaluated to null (`UNWIND … MERGE (n {id: row.id})`).
        let Some(id) = pattern.properties.get("id") else {
            return Err(GraphError::UnsupportedQuery {
                dialect: "OpenCypher",
                feature: "Cannot merge the following node because of null property value for \
                          'id' (SemanticError)"
                    .to_string(),
            });
        };
        let mut candidates = BTreeSet::new();
        let integer = match id {
            VertexPropertyValue::Integer(id) if *id < AUTO_VERTEX_ID_BASE => Some(*id),
            _ => None,
        };
        if let Some(id) = integer {
            candidates.insert(id);
        }
        if integer.is_none() || self.shared {
            for encoded in crate::shard::query::equivalent_property_index_keys(id) {
                let prefix = keys::vertex_property_index_prefix(&self.cell_id, "id", &encoded);
                let mut iter = txn.scan_prefix(prefix.as_bytes(), ..).await?;
                while let Some(kv) = iter.next().await? {
                    candidates.insert(decode_u64(&String::from_utf8_lossy(&kv.key), &kv.value)?);
                }
            }
        }
        let mut found = Vec::new();
        for vertex in candidates {
            let Some(metadata) = read_vertex_metadata_txn(txn, &self.cell_id, vertex).await? else {
                continue;
            };
            let id_matches = match (id_of(vertex, &metadata), id) {
                (Some(value), id) => crate::shard::query::vertex_property_values_equal(&value, id),
                (None, _) => false,
            };
            let labels = pattern
                .labels
                .iter()
                .all(|label| metadata.labels.contains(label));
            let properties = pattern
                .properties
                .iter()
                .filter(|(property, _)| property.as_str() != "id")
                .all(|(property, value)| {
                    metadata.properties.get(property).is_some_and(|existing| {
                        crate::shard::query::vertex_property_values_equal(existing, value)
                    })
                });
            if id_matches && labels && properties {
                found.push((vertex, metadata));
            }
        }
        Ok(found)
    }

    fn finish(&self, txn: &DbTransaction) -> Result<()> {
        if let Some(next) = self.next_auto {
            txn.counted_put(
                keys::last_auto_vertex_id(&self.cell_id).as_bytes(),
                encode_u64(next),
            )?;
        }
        if self.marked_now {
            txn.counted_put(
                keys::shared_integer_ids(&self.cell_id).as_bytes(),
                encode_u64(1),
            )?;
        }
        Ok(())
    }
}

/// A node's `id`: its identity below the automatic range, else what it stores.
#[cfg(feature = "opencypher")]
fn id_of(vertex: VertexId, metadata: &VertexMetadata) -> Option<VertexPropertyValue> {
    if vertex < AUTO_VERTEX_ID_BASE {
        Some(VertexPropertyValue::Integer(vertex))
    } else {
        metadata.properties.get("id").cloned()
    }
}

async fn live_relationships_for_edge_txn(
    txn: &DbTransaction,
    cell_id: &str,
    edge_type: &str,
    src: VertexId,
    dst: VertexId,
    _read_epoch: StorageSequence,
) -> Result<Vec<RelationshipRecord>> {
    let prefix = keys::relationship_edge_prefix(cell_id, edge_type, src, dst);
    let mut iter = txn.scan_prefix(prefix.as_bytes(), ..).await?;
    let mut records = Vec::new();
    while let Some(kv) = iter.next().await? {
        let key = String::from_utf8_lossy(&kv.key).into_owned();
        records.push(decode_relationship_record(&key, &kv.value)?);
    }
    Ok(records)
}

async fn delete_structural_edge_txn(
    shard: &GraphShard,
    txn: &DbTransaction,
    mutation: &EdgeMutation,
    epoch: StorageSequence,
) -> Result<()> {
    let edge_key = keys::out_edge(
        &mutation.cell_id,
        &mutation.edge_type,
        mutation.src,
        mutation.dst,
    );
    if read_txn_remote(txn, &edge_key).await?.is_none() {
        return Ok(());
    }
    shard
        .mark_topology_change_txn(
            txn,
            &mutation.cell_id,
            &mutation.edge_type,
            epoch,
            &[(mutation.src, mutation.dst, false)],
        )
        .await?;
    let out_degree_key = keys::degree_out(&mutation.cell_id, &mutation.edge_type, mutation.src);
    let out_degree = read_counter_txn(txn, &out_degree_key)
        .await?
        .saturating_sub(1);
    let in_degree = if shard.writes_reverse_index() {
        let in_degree_key = keys::degree_in(&mutation.cell_id, &mutation.edge_type, mutation.dst);
        let in_degree = read_counter_txn(txn, &in_degree_key)
            .await?
            .saturating_sub(1);
        Some((in_degree_key, in_degree))
    } else {
        None
    };
    let edge_metadata_key = keys::edge_metadata(
        &mutation.cell_id,
        &mutation.edge_type,
        mutation.src,
        mutation.dst,
    );
    let previous_edge_metadata = match read_txn_remote(txn, &edge_metadata_key).await? {
        Some(value) => decode_edge_metadata(&edge_metadata_key, &value)?,
        None => EdgeMetadata::default(),
    };
    if !previous_edge_metadata.properties.is_empty() {
        apply_edge_metadata_update_txn(
            txn,
            EdgeMetadataTarget {
                cell_id: &mutation.cell_id,
                edge_type: &mutation.edge_type,
                src: mutation.src,
                dst: mutation.dst,
            },
            &previous_edge_metadata,
            &EdgeMetadata::default(),
            epoch,
        )
        .await?;
    }
    txn.counted_delete(
        keys::edge(
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
        )
        .as_bytes(),
    )?;
    txn.counted_delete(edge_key.as_bytes())?;
    if shard.writes_reverse_index() {
        txn.counted_delete(
            keys::in_edge(
                &mutation.cell_id,
                &mutation.edge_type,
                mutation.dst,
                mutation.src,
            )
            .as_bytes(),
        )?;
    }
    txn.counted_put(out_degree_key.as_bytes(), encode_u64(out_degree))?;
    if let Some((in_degree_key, in_degree)) = in_degree {
        txn.counted_put(in_degree_key.as_bytes(), encode_u64(in_degree))?;
    }
    Ok(())
}

/// `write.index_update`: the dirty marker, adjacency generation, and xlog
/// entries — everything the indexer later consumes, written in the mutating
/// transaction itself.
///
/// This is the changelog's chokepoint: every topology mutation site must call
/// it, and the `changes` parameter forces each site to state, at compile
/// time, exactly which edges changed and their existence *after* the commit.
/// Over-logging is safe — values are final state, not operations, so a
/// duplicate entry for the same `(src, dst)` at the same epoch is one key —
/// but a *missed* site silently corrupts the incremental index, which is why
/// the old delta-free signature no longer exists. Property-only updates pass
/// an empty slice: they mark dirty but log nothing, because properties are
/// not part of the CSC matrix.
///
/// The epoch stamped into the xlog key is the transaction's commit sequence,
/// exactly — `commit_txn_strict_with_sequence` pins it and SlateDB rejects
/// any other (`batch_write.rs` in the pinned fork returns
/// `InvalidSequenceNumber` for anything but the requested sequence).
///
/// It is also the one place the write path and the indexing path name the
/// same `(cell_id, edge_type, epoch)`. That triple is the attribute join §5
/// relies on to answer "did the write, the compile and the read agree on a
/// generation", which is the BFG-006 / BFG-013 / BFG-014 question.
impl GraphShard {
    pub(crate) async fn mark_topology_change_txn(
        &self,
        txn: &DbTransaction,
        cell_id: &str,
        edge_type: &str,
        epoch: StorageSequence,
        changes: &[(VertexId, VertexId, bool)],
    ) -> Result<()> {
        self.mark_topology_change_with_endpoints_txn(txn, cell_id, edge_type, epoch, changes, true)
            .await
    }

    /// `mark_topology_change_txn`; `ensure_endpoints` false when the caller
    /// knows the inserted edges' endpoints are vertices already.
    pub(crate) async fn mark_topology_change_with_endpoints_txn(
        &self,
        txn: &DbTransaction,
        cell_id: &str,
        edge_type: &str,
        epoch: StorageSequence,
        changes: &[(VertexId, VertexId, bool)],
        ensure_endpoints: bool,
    ) -> Result<()> {
        let span = tracing::info_span!(
            "write.index_update",
            hydradb.cell_id = %cell_id,
            hydradb.edge_type = %edge_type,
            hydradb.commit_epoch = epoch,
            hydradb.xlog_changes = changes.len() as u64,
        );
        span.in_scope(|| {
            txn.counted_put(
                keys::matrix_dirty(cell_id, edge_type).as_bytes(),
                encode_u64(epoch),
            )?;
            txn.counted_put(
                keys::adjacency_generation(cell_id, edge_type).as_bytes(),
                encode_u64(epoch),
            )
        })?;
        if changes.is_empty() {
            return Ok(());
        }
        // An edge's endpoints are vertices: give each one without a record
        // an empty one (TigerGraph's default; an edge-only load stays
        // possible, and `MATCH (n)` and id seeks see every vertex).
        let mut endpoints: Vec<VertexId> = changes
            .iter()
            .filter(|(_, _, inserted)| *inserted)
            .flat_map(|(src, dst, _)| [*src, *dst])
            .collect();
        endpoints.sort_unstable();
        endpoints.dedup();
        if ensure_endpoints {
            ensure_vertex_records_txn(txn, cell_id, &endpoints).await?;
        }
        // Coverage floor: the first-ever logged change for the pair sets the
        // low-water mark to its own epoch, so the builder knows coverage
        // begins here. The in-memory set only caches *confirmed presence* —
        // a pending put is never cached, so a rolled-back transaction cannot
        // strand the floor.
        let floor_token = format!("{cell_id}/{edge_type}");
        let ensured = self
            .xlog_floor_ensured
            .read()
            .expect("xlog floor cache poisoned")
            .contains(&floor_token);
        if !ensured {
            let low_key = keys::xlog_low_water(cell_id, edge_type);
            match read_txn_remote(txn, &low_key).await? {
                Some(_) => {
                    self.xlog_floor_ensured
                        .write()
                        .expect("xlog floor cache poisoned")
                        .insert(floor_token);
                }
                None => {
                    txn.counted_put(low_key.as_bytes(), encode_u64(epoch))?;
                }
            }
        }
        span.in_scope(|| {
            for (src, dst, exists) in changes {
                txn.counted_put(
                    keys::xlog_entry(cell_id, edge_type, epoch, *src, *dst).as_bytes(),
                    if *exists { &[1u8][..] } else { &[0u8][..] },
                )?;
            }
            Ok(())
        })
    }
}

/// Marks the cell's parallel-relationship counts exact when this transaction
/// stores its first relationship record; call it before writing any. Every
/// write keeps the counts whether or not the mark exists, so from an empty
/// record family on they are exact.
async fn mark_parallel_relationship_counts_ready_txn(
    txn: &DbTransaction,
    cell_id: &str,
) -> Result<()> {
    let ready = keys::parallel_relationship_counts_ready(cell_id);
    if read_txn_remote(txn, &ready).await?.is_some() {
        return Ok(());
    }
    let mut records = txn
        .scan_prefix(keys::relationship_cell_prefix(cell_id).as_bytes(), ..)
        .await?;
    if records.next().await?.is_none() {
        txn.counted_put(ready.as_bytes(), encode_u64(1))?;
        txn.counted_put(
            keys::parallel_pairs_ready(cell_id).as_bytes(),
            encode_u64(1),
        )?;
    }
    Ok(())
}

/// Keeps `src -> dst`'s entry in the type's parallel pairs (`keys::parallel_pair`)
/// as its relationship count goes `before -> after`: present with the count
/// while it is two or more. A blind write: no read.
fn set_parallel_pair_txn(
    txn: &DbTransaction,
    cell_id: &str,
    edge_type: &str,
    (src, dst): (VertexId, VertexId),
    before: u64,
    after: u64,
) -> Result<()> {
    if before < 2 && after < 2 {
        return Ok(());
    }
    let key = keys::parallel_pair(cell_id, edge_type, src, dst);
    if after >= 2 {
        txn.counted_put(key.as_bytes(), encode_u64(after))?;
    } else {
        txn.counted_delete(key.as_bytes())?;
    }
    Ok(())
}

/// +1 when a pair's relationship count rises past one, -1 when it falls back.
fn parallel_relationship_delta(before: u64, after: u64) -> i64 {
    i64::from(after >= 2) - i64::from(before >= 2)
}

/// Applies `delta` to `edge_type`'s `parallel_relationship_count`.
async fn adjust_parallel_relationship_count_txn(
    txn: &DbTransaction,
    cell_id: &str,
    edge_type: &str,
    delta: i64,
) -> Result<()> {
    if delta == 0 {
        return Ok(());
    }
    let key = keys::parallel_relationship_count(cell_id, edge_type);
    let next = read_counter_txn(txn, &key)
        .await?
        .saturating_add_signed(delta);
    if next == 0 {
        txn.counted_delete(key.as_bytes())?;
    } else {
        txn.counted_put(key.as_bytes(), encode_u64(next))?;
    }
    Ok(())
}

/// An empty vertex record for each of `ids` (ascending, distinct) that has
/// none, read through one cursor over the vertex family. A record that exists
/// is left as it is.
async fn ensure_vertex_records_txn(
    txn: &DbTransaction,
    cell_id: &str,
    ids: &[VertexId],
) -> Result<usize> {
    let Some(&last) = ids.last() else {
        return Ok(0);
    };
    let mut written = 0;
    let empty = encode_vertex_metadata(&VertexMetadata::default());
    // A few endpoints (a single edge's two): point reads, which a bloom filter
    // answers; opening a scan costs more than they do.
    if ids.len() <= 8 {
        for &id in ids {
            let key = keys::vertex(cell_id, id);
            if read_txn_remote(txn, &key).await?.is_none() {
                txn.counted_put(key.as_bytes(), &empty)?;
                written += 1;
            }
        }
        return Ok(written);
    }
    // `keys::vertex_prefix`, which only opencypher builds have.
    let family = format!("cell/{cell_id}/vertex/");
    let mut cursor =
        DeleteBatchReads::cursor(txn, &family, Some(&keys::vertex(cell_id, last))).await?;
    for &id in ids {
        let key = keys::vertex(cell_id, id);
        let exists = cursor
            .take(&key)
            .await?
            .iter()
            .any(|kv| kv.key.as_ref() == key.as_bytes());
        if !exists {
            txn.counted_put(key.as_bytes(), &empty)?;
            written += 1;
        }
    }
    Ok(written)
}

/// The reads a batch delete makes per edge — its idempotency record, edge
/// record, edge metadata, relationship records and relationship count —
/// read before the loop through one transaction cursor per key family, keys in
/// ascending order. One read each built a merge iterator over every sorted
/// run: about five per edge, 50k for a degree-10k DETACH DELETE, and their
/// cost grew with the store.
#[derive(Default)]
struct DeleteBatchReads {
    values: BTreeMap<String, Option<Bytes>>,
    records: BTreeMap<String, Vec<slatedb::KeyValue>>,
}

impl DeleteBatchReads {
    async fn load(txn: &DbTransaction, cell_id: &str, mutations: &[EdgeMutation]) -> Result<Self> {
        let mut reads = Self::default();
        let mut by_family = BTreeMap::<String, BTreeSet<String>>::new();
        let mut record_prefixes = BTreeMap::<String, BTreeSet<String>>::new();
        for mutation in mutations {
            let edge_type = &mutation.edge_type;
            let (src, dst) = (mutation.src, mutation.dst);
            for (family, key) in [
                (
                    keys::idempotency(cell_id, "delete", ""),
                    keys::idempotency(cell_id, "delete", &mutation.idempotency_key),
                ),
                (
                    keys::out_type_prefixes(cell_id, edge_type)[0].clone(),
                    keys::out_edge(cell_id, edge_type, src, dst),
                ),
                (
                    // `keys::edge_metadata_type_prefix`, which only opencypher builds have.
                    format!(
                        "cell/{cell_id}/emeta/{}/",
                        crate::codec::name_component(edge_type)
                    ),
                    keys::edge_metadata(cell_id, edge_type, src, dst),
                ),
                (
                    format!(
                        "cell/{cell_id}/rel_count/{}/",
                        crate::codec::name_component(edge_type)
                    ),
                    keys::relationship_count(cell_id, edge_type, src, dst),
                ),
            ] {
                by_family.entry(family).or_default().insert(key);
            }
            record_prefixes
                .entry(format!(
                    "{}{}/",
                    keys::relationship_cell_prefix(cell_id),
                    crate::codec::name_component(edge_type)
                ))
                .or_default()
                .insert(keys::relationship_edge_prefix(cell_id, edge_type, src, dst));
        }
        for (family, keys) in by_family {
            let mut cursor = Self::cursor(txn, &family, keys.last()).await?;
            for key in keys {
                let value = cursor
                    .take(&key)
                    .await?
                    .into_iter()
                    .find(|kv| kv.key.as_ref() == key.as_bytes())
                    .map(|kv| kv.value);
                reads.values.insert(key, value);
            }
        }
        for (family, prefixes) in record_prefixes {
            let mut cursor = Self::cursor(txn, &family, prefixes.last()).await?;
            for prefix in prefixes {
                let entries = cursor.take(&prefix).await?;
                reads.records.insert(prefix, entries);
            }
        }
        Ok(reads)
    }

    async fn cursor(
        txn: &DbTransaction,
        family: &str,
        last: Option<&String>,
    ) -> Result<super::query::PrefixCursor> {
        let options =
            remote_scan_options().with_durability_filter(slatedb::config::DurabilityLevel::Memory);
        let end = last
            .and_then(|last| last.strip_prefix(family))
            .and_then(|suffix| super::query::prefix_successor(suffix.as_bytes()));
        let iter = match end {
            Some(end) => {
                txn.scan_prefix_with_options(family.as_bytes(), ..end, &options)
                    .await?
            }
            None => {
                txn.scan_prefix_with_options(family.as_bytes(), .., &options)
                    .await?
            }
        };
        Ok(super::query::PrefixCursor::over(iter))
    }

    /// The prefetched value of `key`, or a direct read when it was not
    /// prefetched.
    async fn get(&self, txn: &DbTransaction, key: &str) -> Result<Option<Bytes>> {
        match self.values.get(key) {
            Some(value) => Ok(value.clone()),
            None => read_txn_remote(txn, key).await,
        }
    }
}

async fn delete_relationships_for_structural_edge_txn(
    txn: &DbTransaction,
    mutation: &EdgeMutation,
    read_epoch: StorageSequence,
) -> Result<u64> {
    let relationships = live_relationships_for_edge_txn(
        txn,
        &mutation.cell_id,
        &mutation.edge_type,
        mutation.src,
        mutation.dst,
        read_epoch,
    )
    .await?;
    let count_key = keys::relationship_count(
        &mutation.cell_id,
        &mutation.edge_type,
        mutation.src,
        mutation.dst,
    );
    let before = read_counter_txn(txn, &count_key).await?;
    delete_relationship_records_txn(txn, mutation, &relationships, before).await
}

/// The writes of `delete_relationships_for_structural_edge_txn`, given the
/// edge's records and relationship count as read.
async fn delete_relationship_records_txn(
    txn: &DbTransaction,
    mutation: &EdgeMutation,
    relationships: &[RelationshipRecord],
    before: u64,
) -> Result<u64> {
    crate::core::state::count_write(|counters| {
        counters.relationships_deleted += relationships.len() as u64;
    });
    for record in relationships {
        txn.counted_delete(
            keys::relationship(
                &record.cell_id,
                &record.edge_type,
                record.src,
                record.dst,
                record.relationship_id,
            )
            .as_bytes(),
        )?;
        txn.counted_delete(
            keys::relationship_id(&record.cell_id, record.relationship_id).as_bytes(),
        )?;
        delete_relationship_property_indexes_txn(txn, record, &record.metadata)?;
    }
    let count_key = keys::relationship_count(
        &mutation.cell_id,
        &mutation.edge_type,
        mutation.src,
        mutation.dst,
    );
    set_parallel_pair_txn(
        txn,
        &mutation.cell_id,
        &mutation.edge_type,
        (mutation.src, mutation.dst),
        before,
        0,
    )?;
    adjust_parallel_relationship_count_txn(
        txn,
        &mutation.cell_id,
        &mutation.edge_type,
        parallel_relationship_delta(before, 0),
    )
    .await?;
    txn.counted_delete(count_key.as_bytes())?;
    u64::try_from(relationships.len()).map_err(|err| GraphError::CorruptValue {
        key: keys::relationship_edge_prefix(
            &mutation.cell_id,
            &mutation.edge_type,
            mutation.src,
            mutation.dst,
        ),
        reason: format!("too many relationships to delete with structural edge: {err}"),
    })
}

fn delete_relationship_property_indexes_txn(
    txn: &DbTransaction,
    record: &RelationshipRecord,
    metadata: &EdgeMetadata,
) -> Result<()> {
    for (property, value) in &metadata.properties {
        txn.counted_delete(
            keys::relationship_property_index(
                &record.cell_id,
                &record.edge_type,
                property,
                &encode_vertex_property_value_key(value),
                record.src,
                record.dst,
                record.relationship_id,
            )
            .as_bytes(),
        )?;
    }
    Ok(())
}

fn delete_edge_metadata_indexes_txn(
    txn: &DbTransaction,
    target: EdgeMetadataTarget<'_>,
    metadata: &EdgeMetadata,
) -> Result<()> {
    for (property, value) in &metadata.properties {
        txn.counted_delete(
            keys::edge_property_index(
                target.cell_id,
                target.edge_type,
                property,
                &encode_vertex_property_value_key(value),
                target.src,
                target.dst,
            )
            .as_bytes(),
        )?;
    }
    Ok(())
}
