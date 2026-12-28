use super::*;

use tracing::Instrument as _;

/// How long one lost commit marks the store contended (`GraphShard::write_contended`).
/// Long enough to cover the next writes of a burst; short enough that a store
/// gone quiet returns to optimistic writes at once.
#[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
const CONTENDED_FOR: std::time::Duration = std::time::Duration::from_millis(100);

impl GraphShard {
    pub async fn open(path: impl Into<Path>, object_store: Arc<dyn ObjectStore>) -> Result<Self> {
        Self::open_with_options(path, object_store, GraphOpenOptions::default()).await
    }

    pub async fn open_with_limits(
        path: impl Into<Path>,
        object_store: Arc<dyn ObjectStore>,
        limits: GraphLimits,
    ) -> Result<Self> {
        Self::open_with_options(
            path,
            object_store,
            GraphOpenOptions {
                limits,
                ..GraphOpenOptions::default()
            },
        )
        .await
    }

    pub async fn open_with_options(
        path: impl Into<Path>,
        object_store: Arc<dyn ObjectStore>,
        options: GraphOpenOptions,
    ) -> Result<Self> {
        Self::open_with_memory_options(path, object_store, options, GraphMemoryConfig::default())
            .await
    }

    pub async fn open_with_memory_options(
        path: impl Into<Path>,
        object_store: Arc<dyn ObjectStore>,
        options: GraphOpenOptions,
        memory: GraphMemoryConfig,
    ) -> Result<Self> {
        Self::open_internal(
            path,
            object_store,
            options,
            memory,
            GraphWriteAuthority::ReadOnly,
            None,
            None,
        )
        .await
    }

    pub async fn open_standalone_writer(
        path: impl Into<Path>,
        object_store: Arc<dyn ObjectStore>,
    ) -> Result<Self> {
        Self::open_standalone_writer_with_options(path, object_store, GraphOpenOptions::default())
            .await
    }

    pub async fn open_standalone_writer_with_limits(
        path: impl Into<Path>,
        object_store: Arc<dyn ObjectStore>,
        limits: GraphLimits,
    ) -> Result<Self> {
        Self::open_standalone_writer_with_options(
            path,
            object_store,
            GraphOpenOptions {
                limits,
                ..GraphOpenOptions::default()
            },
        )
        .await
    }

    pub async fn open_standalone_writer_with_options(
        path: impl Into<Path>,
        object_store: Arc<dyn ObjectStore>,
        options: GraphOpenOptions,
    ) -> Result<Self> {
        Self::open_standalone_writer_with_memory_options(
            path,
            object_store,
            options,
            GraphMemoryConfig::default(),
        )
        .await
    }

    pub async fn open_standalone_writer_with_memory_options(
        path: impl Into<Path>,
        object_store: Arc<dyn ObjectStore>,
        options: GraphOpenOptions,
        memory: GraphMemoryConfig,
    ) -> Result<Self> {
        Self::open_internal(
            path,
            object_store,
            options,
            memory,
            GraphWriteAuthority::Writer,
            None,
            None,
        )
        .await
    }

    pub(crate) async fn open_promotable_for_node_with_memory_options(
        path: impl Into<Path>,
        object_store: Arc<dyn ObjectStore>,
        options: GraphOpenOptions,
        memory: GraphMemoryConfig,
        local_node_id: &str,
        writer_registry: Arc<crate::ProcessWriterRegistry>,
    ) -> Result<Self> {
        Self::open_internal(
            path,
            object_store,
            options,
            memory,
            GraphWriteAuthority::Promotable,
            Some(local_node_id),
            Some(writer_registry),
        )
        .await
    }

    async fn open_internal(
        path: impl Into<Path>,
        object_store: Arc<dyn ObjectStore>,
        options: GraphOpenOptions,
        memory: GraphMemoryConfig,
        write_authority: GraphWriteAuthority,
        process_writer_node_id: Option<&str>,
        writer_registry: Option<Arc<crate::ProcessWriterRegistry>>,
    ) -> Result<Self> {
        if !options.durability.await_durable_writes
            && !matches!(&write_authority, GraphWriteAuthority::ReadOnly)
        {
            return Err(GraphError::UnsafeDurabilityConfig {
                operation: "open_write_authoritative_shard",
                reason: "graph writes rely on remotely durable SlateDB sequences, degree counters, and idempotency records".to_string(),
            });
        }

        let store_path = path.into();
        let process_writer = process_writer_node_id.zip(writer_registry);
        let db = GraphStore::lazy(
            store_path.clone(),
            Arc::clone(&object_store),
            options.cache.clone(),
            memory.storage.clone(),
            options.durability.clone(),
            options.fence_backoff_interval,
            process_writer,
        )?;
        match &write_authority {
            GraphWriteAuthority::ReadOnly => {
                let _ = db.open_reader().await?;
            }
            GraphWriteAuthority::Promotable => {}
            GraphWriteAuthority::Writer => {
                db.promote_writer().await?;
            }
        }
        let cache_policy = options.cache_policy;
        let backpressure_policy = options.backpressure_policy;
        let tenant_quota = cache_policy.max_entries_per_cell;
        let cache_metrics = Arc::new(GraphCacheMetrics::default());
        let operation_metrics = Arc::new(GraphOperationalMetrics::default());
        let hydration_gate = Arc::new(Semaphore::new(cache_policy.hydration_permits()));
        let matrix_compilation_gate = Arc::new(Semaphore::new(memory.matrix_compilation_permits()));
        let graph_write_gate = Arc::new(Semaphore::new(
            backpressure_policy.max_concurrent_graph_writes.max(1),
        ));
        let artifact_build_gate = Arc::new(Semaphore::new(
            backpressure_policy.max_concurrent_artifact_builds.max(1),
        ));
        let gc_gate = Arc::new(Semaphore::new(
            backpressure_policy.max_concurrent_gc_jobs.max(1),
        ));
        db.set_write_lock_wait(options.limits.max_write_lock_wait_ms);
        Ok(Self {
            db,
            limits: options.limits,
            cache_policy: cache_policy.clone(),
            cache_metrics,
            operation_metrics,
            last_write_conflict_ms: std::sync::atomic::AtomicU64::new(0),
            hydration_gate,
            matrix_compilation_gate,
            graph_write_gate,
            artifact_build_gate,
            gc_gate,
            index_policy: options.index_policy,
            await_durable_writes: options.durability.await_durable_writes,
            early_lock_release: options.durability.early_lock_release,
            write_authority,
            local_artifact_guard: Arc::new(Mutex::new(())),
            writer_lanes: (0..GRAPH_WRITE_LANES).map(|_| Mutex::new(())).collect(),
            matrix_artifact_cache: Mutex::new(BoundedGraphCache::new(
                cache_policy.max_matrix_artifacts,
                tenant_quota,
            )),
            graph_index_generations: Mutex::new(BTreeMap::new()),
            matrix_cache: Mutex::new(BoundedGraphCache::new_with_byte_limit(
                cache_policy.max_matrix_adjacencies,
                tenant_quota,
                memory.max_matrix_adjacency_bytes,
            )),
            graphblas_cache: Mutex::new(BoundedGraphCache::new_with_byte_limit(
                cache_policy.max_graphblas_matrices,
                tenant_quota,
                memory.max_graphblas_bytes,
            )),
            matrix_artifact_absent: Mutex::new(std::collections::BTreeMap::new()),
            graph_index_absent: Mutex::new(std::collections::BTreeMap::new()),
            #[cfg(feature = "opencypher")]
            edge_type_catalog: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            topology_self: std::sync::OnceLock::new(),
            topology_demand: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            out_segment_types: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            #[cfg(feature = "opencypher")]
            vertex_record_memo: std::sync::Mutex::new(Default::default()),
            #[cfg(feature = "opencypher")]
            label_scan_memo: std::sync::Mutex::new(Default::default()),
            #[cfg(feature = "opencypher")]
            degree_scan_memo: std::sync::Mutex::new(Default::default()),
            #[cfg(feature = "opencypher")]
            edge_index_memo: std::sync::Mutex::new(Default::default()),
            #[cfg(feature = "opencypher")]
            seek_memo: std::sync::Mutex::new(Default::default()),
            #[cfg(feature = "opencypher")]
            seek_size_hints: std::sync::Mutex::new(std::collections::HashMap::new()),
            #[cfg(feature = "opencypher")]
            relationship_record_types: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            #[cfg(feature = "opencypher")]
            shared_integer_id_cells: std::sync::Mutex::new(std::collections::BTreeSet::new()),
            #[cfg(feature = "opencypher")]
            shared_integer_ids_read: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "opencypher")]
            shared_id_check_due: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            #[cfg(feature = "opencypher")]
            shared_id_check_pending: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "opencypher")]
            unshared_integer_ids_at: arc_swap::ArcSwap::from_pointee(
                std::collections::BTreeMap::new(),
            ),
            #[cfg(feature = "opencypher")]
            trail_kernel_feedback: arc_swap::ArcSwap::from_pointee(
                std::collections::BTreeMap::new(),
            ),
            #[cfg(feature = "opencypher")]
            simple_relationship_types: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            #[cfg(feature = "opencypher")]
            parsed_row_query_cache: std::sync::Mutex::new(BoundedGraphCache::new(
                cache_policy.max_parsed_row_queries,
                tenant_quota,
            )),
            #[cfg(feature = "opencypher")]
            relationship_rows_cache: std::sync::Mutex::new(BoundedGraphCache::new_with_byte_limit(
                cache_policy.max_relationship_row_sets,
                tenant_quota,
                memory.max_relationship_rows_bytes,
            )),
            #[cfg(feature = "opencypher")]
            source_relationship_rows_cache: std::sync::Mutex::new(
                BoundedGraphCache::new_with_byte_limit(
                    cache_policy.max_relationship_row_sets,
                    tenant_quota,
                    memory.max_source_relationship_rows_bytes,
                ),
            ),
            #[cfg(feature = "opencypher")]
            relationship_property_rows_cache: std::sync::Mutex::new(
                BoundedGraphCache::new_with_byte_limit(
                    cache_policy.max_relationship_property_row_sets,
                    tenant_quota,
                    memory.max_relationship_property_rows_bytes,
                ),
            ),
            #[cfg(feature = "opencypher")]
            native_path_result_cache: Mutex::new(BoundedGraphCache::new_with_byte_limit(
                cache_policy.max_relationship_row_sets,
                tenant_quota,
                memory.max_native_path_result_bytes,
            )),
            #[cfg(feature = "opencypher")]
            native_path_page_cursors: Mutex::new(Default::default()),
            wal_tail_file_cache: Mutex::new(Default::default()),
            wal_tail_overlay_cache: Mutex::new(Default::default()),
            xlog_floor_ensured: std::sync::RwLock::new(std::collections::HashSet::new()),
        })
    }

    pub async fn close(&self) -> Result<()> {
        self.db.close().await?;
        Ok(())
    }

    pub fn graph_cache_metrics(&self) -> GraphCacheMetricsSnapshot {
        self.cache_metrics.snapshot()
    }

    pub fn graph_operational_metrics(&self) -> GraphOperationalMetricsSnapshot {
        self.operation_metrics.snapshot()
    }

    pub fn graph_index_policy(&self) -> GraphIndexPolicy {
        self.index_policy
    }

    pub(crate) fn writes_reverse_index(&self) -> bool {
        self.index_policy.write_reverse_index()
    }

    /// A statement lost a commit to another writer (`write_contended`).
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) fn note_write_conflict(&self) {
        self.last_write_conflict_ms
            .store(crate::codec::graph_now_millis().max(1), Ordering::Relaxed);
    }

    /// Whether a statement lost a commit here within the last
    /// `CONTENDED_FOR`: then a write starts under the store's lock instead of
    /// trying optimistically first (MOCC's temperature, Wang & Kimura, PVLDB
    /// 10(2) 2016, per store: every commit is pinned to its snapshot + 1, so
    /// any concurrent commit is a conflict). Optimistic first on a contended
    /// store was work thrown away and the loser of every race: plain writes
    /// beside explicit transactions on one node retried until they escalated.
    /// Cold, writes stay optimistic and never wait for the lock while they
    /// read. Both paths are atomic; this only picks the cheaper one.
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) fn write_contended(&self) -> bool {
        let last = self.last_write_conflict_ms.load(Ordering::Relaxed);
        last != 0
            && crate::codec::graph_now_millis().saturating_sub(last)
                < CONTENDED_FOR.as_millis() as u64
    }

    pub(crate) fn writer_lane(&self, cell_id: &str) -> &Mutex<()> {
        &self.writer_lanes[writer_lane_index(cell_id)]
    }

    /// The cell's writer lane, held until the guard drops; `None` under this
    /// task's explicit transaction, whose store lock subsumes it
    /// (`GraphStore::explicit_holds_write_lock`).
    pub(crate) async fn lock_writer_lane(
        &self,
        cell_id: &str,
    ) -> Option<tokio::sync::MutexGuard<'_, ()>> {
        if self.db.explicit_holds_write_lock() {
            return None;
        }
        Some(self.writer_lane(cell_id).lock().await)
    }

    /// Runs a write whose early-released commits are acknowledged together:
    /// once `body` has finished — its write permits and writer lanes
    /// released, so the next writer is already at work — wait for the last
    /// sequence it committed to become durable. A no-op unless the shard
    /// releases its write guard early.
    #[cfg(feature = "opencypher")]
    pub(crate) async fn with_durable_ack<T>(
        &self,
        body: impl std::future::Future<Output = Result<T>>,
    ) -> Result<T> {
        if !self.early_lock_release {
            return body.await;
        }
        let pending = Arc::new(crate::core::state::PendingDurable::default());
        let value = crate::core::state::PENDING_DURABLE
            .scope((Arc::clone(&pending), self.db.writer_identity()), body)
            .await?;
        pending.wait().await?;
        Ok(value)
    }

    pub(crate) async fn acquire_local_write_guard(
        &self,
        cell_id: &str,
        operation: &'static str,
    ) -> Result<LocalWriteGuard> {
        validate_component("cell_id", cell_id)?;
        validate_component("operation", operation)?;
        // Inside an explicit transaction the transaction holds the lock, from
        // its first write to its COMMIT.
        if self.db.hold_explicit_write_lock().await? {
            self.db.refresh_writer_fence_if_due().await?;
            return Ok(LocalWriteGuard::within_explicit_transaction());
        }
        let mut guard = LocalWriteGuard::new(self.db.lock_for_write().await?);
        self.db.refresh_writer_fence_if_due().await?;
        if self.early_lock_release {
            guard.release_early(self.db.writer()?, self.db.writer_identity());
        }
        Ok(guard)
    }

    pub(crate) async fn acquire_local_artifact_guard(
        &self,
        cell_id: &str,
        edge_type: &str,
        _base_epoch: StorageSequence,
        operation: &'static str,
    ) -> Result<LocalWriteGuard> {
        validate_component("cell_id", cell_id)?;
        validate_component("edge_type", edge_type)?;
        validate_component("operation", operation)?;
        let guard = Arc::clone(&self.local_artifact_guard)
            .try_lock_owned()
            .map_err(|_| GraphError::ConditionalWriteConflict {
                operation,
                key: format!("local-artifact/{cell_id}/{edge_type}"),
            })?;
        Ok(LocalWriteGuard::new(guard))
    }

    pub async fn graph_cache_entry_counts(&self) -> GraphCacheEntryCounts {
        // Each lock is bound to its own `let` so the guard drops at the end of that
        // statement. Building the struct literal directly from `lock().await` would
        // keep every temporary guard alive until the function returns, holding all of
        // these read-path mutexes simultaneously.
        let matrix_artifacts = self.matrix_artifact_cache.lock().await.len();
        let matrix_adjacencies = self.matrix_cache.lock().await.len();
        let graphblas_matrices = self.graphblas_cache.lock().await.len();
        #[cfg(feature = "opencypher")]
        let parsed_row_queries = self
            .parsed_row_query_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        #[cfg(feature = "opencypher")]
        let relationship_row_sets = {
            let relationship_rows = self
                .relationship_rows_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len();
            let source_relationship_rows = self
                .source_relationship_rows_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len();
            relationship_rows + source_relationship_rows
        };
        #[cfg(feature = "opencypher")]
        let relationship_property_row_sets = self
            .relationship_property_rows_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        GraphCacheEntryCounts {
            matrix_artifacts,
            matrix_adjacencies,
            graphblas_matrices,
            #[cfg(feature = "opencypher")]
            parsed_row_queries,
            #[cfg(feature = "opencypher")]
            relationship_row_sets,
            #[cfg(feature = "opencypher")]
            relationship_property_row_sets,
        }
    }

    pub async fn graph_cache_resident_bytes(&self) -> GraphCacheResidentBytes {
        // See `graph_cache_entry_counts`: one `let` per lock keeps the acquisitions
        // disjoint instead of overlapping for the whole function body.
        let matrix_adjacencies = self.matrix_cache.lock().await.resident_bytes();
        let graphblas_matrices = self.graphblas_cache.lock().await.resident_bytes();
        #[cfg(feature = "opencypher")]
        let relationship_rows = self
            .relationship_rows_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_bytes();
        #[cfg(feature = "opencypher")]
        let source_relationship_rows = self
            .source_relationship_rows_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_bytes();
        #[cfg(feature = "opencypher")]
        let relationship_property_rows = self
            .relationship_property_rows_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_bytes();
        GraphCacheResidentBytes {
            matrix_adjacencies,
            graphblas_matrices,
            #[cfg(feature = "opencypher")]
            relationship_rows,
            #[cfg(feature = "opencypher")]
            source_relationship_rows,
            #[cfg(feature = "opencypher")]
            relationship_property_rows,
        }
    }

    pub(crate) async fn acquire_hydration_permit(
        &self,
        operation: &'static str,
    ) -> Result<OwnedSemaphorePermit> {
        self.cache_metrics
            .hydration_started
            .fetch_add(1, Ordering::Relaxed);
        if self.hydration_gate.available_permits() == 0 {
            self.cache_metrics
                .hydration_waited
                .fetch_add(1, Ordering::Relaxed);
        }
        self.hydration_gate
            .clone()
            .acquire_owned()
            .await
            .map_err(|err| GraphError::CorruptValue {
                key: format!("cache/hydration/{operation}"),
                reason: format!("hydration gate closed: {err}"),
            })
    }

    pub(crate) fn record_hydration_complete(&self) {
        self.cache_metrics
            .hydration_completed
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) async fn acquire_graph_write_permit(
        &self,
        operation: &'static str,
    ) -> Result<OwnedSemaphorePermit> {
        self.operation_metrics
            .write_attempts
            .fetch_add(1, Ordering::Relaxed);
        if self.db.explicit_holds_write_lock() {
            // Under the explicit transaction's store lock: a permit of its own,
            // never one a writer waiting for that lock holds
            // (`GraphStore::explicit_holds_write_lock`).
            return Ok(Arc::new(Semaphore::new(1))
                .acquire_owned()
                .await
                .expect("a fresh semaphore is open"));
        }
        self.acquire_operation_permit(operation, &self.graph_write_gate)
            .await
    }

    pub(crate) async fn acquire_artifact_build_permit(
        &self,
        operation: &'static str,
    ) -> Result<OwnedSemaphorePermit> {
        self.operation_metrics
            .artifact_builds_started
            .fetch_add(1, Ordering::Relaxed);
        self.acquire_operation_permit(operation, &self.artifact_build_gate)
            .await
    }

    pub(crate) async fn acquire_gc_permit(
        &self,
        operation: &'static str,
    ) -> Result<OwnedSemaphorePermit> {
        self.operation_metrics
            .gc_jobs_started
            .fetch_add(1, Ordering::Relaxed);
        self.acquire_operation_permit(operation, &self.gc_gate)
            .await
    }

    async fn acquire_operation_permit(
        &self,
        operation: &'static str,
        gate: &Arc<Semaphore>,
    ) -> Result<OwnedSemaphorePermit> {
        if gate.available_permits() == 0 {
            self.operation_metrics
                .backpressure_waits
                .fetch_add(1, Ordering::Relaxed);
        }
        gate.clone()
            .acquire_owned()
            .await
            .map_err(|err| GraphError::CorruptValue {
                key: format!("backpressure/{operation}"),
                reason: format!("operation gate closed: {err}"),
            })
    }

    /// Whether this shard may write at all, as its own span.
    ///
    /// In-memory and I/O-free, so the span is a timestamp pair. It is worth that
    /// because it separates two failures a caller cannot otherwise tell apart:
    /// a shard opened read-only, and a shard whose writer handle has gone. Both
    /// classify as `fencing`, and only the span name says which.
    pub(crate) fn ensure_write_authority(
        &self,
        cell_id: &str,
        operation: &'static str,
    ) -> Result<()> {
        let span = tracing::info_span!(
            "writer.authority",
            hydradb.cell_id = %cell_id,
            error.class = tracing::field::Empty,
        );
        let _entered = span.enter();
        match &self.write_authority {
            GraphWriteAuthority::ReadOnly => Err(GraphError::WriteRequiresWriter {
                operation,
                cell_id: cell_id.to_string(),
            }),
            GraphWriteAuthority::Promotable | GraphWriteAuthority::Writer => {
                self.db.writer().map(|_| ())
            }
        }
        .inspect_err(|error| {
            tracing::Span::current().record("error.class", error.class());
        })
    }

    /// Take the SlateDB writer for `cell_id`, if this node does not already
    /// hold it.
    ///
    /// # Why the span is conditional
    ///
    /// The don't-promote-a-cell-you-do-not-own rule from the rendezvous
    /// placement note is a correctness invariant, and a span that materialises
    /// only when a promotion *actually happens* makes violations countable
    /// rather than theoretical. A `writer.promote` per write — which is what an
    /// unconditional span would give, since this function is idempotent and is
    /// called on every routed write — would bury the handful of real promotions
    /// under the no-ops and make the count meaningless.
    ///
    /// The pre-check is the same one `await_writer_reopen` already makes and is
    /// racy in the same harmless way: losing the race emits one span for a
    /// promotion that turned out to be a no-op, which is a diagnostic
    /// imprecision and not a behaviour change.
    pub(crate) async fn promote_to_writer(
        &self,
        cell_id: &str,
        operation: &'static str,
    ) -> Result<()> {
        validate_component("cell_id", cell_id)?;
        if matches!(&self.write_authority, GraphWriteAuthority::ReadOnly) {
            let error = GraphError::WriteRequiresWriter {
                operation,
                cell_id: cell_id.to_string(),
            };
            tracing::Span::current().record("error.class", error.class());
            return Err(error);
        }
        if self.db.writer().is_ok() {
            // Already holding it: `promote_writer` short-circuits and there is
            // no promotion to make countable.
            self.db.promote_writer().await?;
            return Ok(());
        }
        let span = tracing::info_span!(
            "writer.promote",
            hydradb.cell_id = %cell_id,
            hydradb.writer.epoch = tracing::field::Empty,
            error.class = tracing::field::Empty,
        );
        async {
            match self.db.promote_writer().await {
                Ok(_) => {
                    if let Some(epoch) = self.db.writer_epoch() {
                        tracing::Span::current().record("hydradb.writer.epoch", epoch);
                    }
                    Ok(())
                }
                Err(error) => {
                    tracing::Span::current().record("error.class", error.class());
                    Err(error)
                }
            }
        }
        .instrument(span)
        .await
    }

    pub(crate) async fn retire_writer(&self) -> Result<bool> {
        self.db.retire_writer().await
    }

    pub(crate) async fn validate_write_fence_txn(
        &self,
        txn: &DbTransaction,
        cell_id: &str,
        operation: &'static str,
    ) -> Result<()> {
        if operation != "drop_cell" {
            let drop_marker = keys::cell_drop_marker(cell_id);
            let pending_drop_marker = keys::cell_drop_pending_marker(cell_id);
            if read_txn_remote(txn, &drop_marker).await?.is_some()
                || read_txn_remote(txn, &pending_drop_marker).await?.is_some()
            {
                return Err(GraphError::CellDropped {
                    operation,
                    cell_id: cell_id.to_string(),
                });
            }
        }
        self.ensure_write_authority(cell_id, operation)
    }

    pub(crate) async fn validate_write_fence(
        &self,
        cell_id: &str,
        operation: &'static str,
    ) -> Result<()> {
        self.db.refresh_writer_fence().await?;
        let txn = self
            .db
            .writer()?
            .begin(IsolationLevel::SerializableSnapshot)
            .await?;
        self.validate_write_fence_txn(&txn, cell_id, operation)
            .await
    }

    pub(crate) fn record_artifact_build_completed(&self, duration: std::time::Duration) {
        self.operation_metrics
            .artifact_builds_completed
            .fetch_add(1, Ordering::Relaxed);
        self.operation_metrics
            .artifact_build_duration_us
            .fetch_add(duration_micros_u64(duration), Ordering::Relaxed);
    }

    pub(crate) fn record_gc_completed(&self, deleted_keys: u64, duration: std::time::Duration) {
        self.operation_metrics
            .gc_jobs_completed
            .fetch_add(1, Ordering::Relaxed);
        self.operation_metrics
            .gc_keys_deleted
            .fetch_add(deleted_keys, Ordering::Relaxed);
        self.operation_metrics
            .gc_duration_us
            .fetch_add(duration_micros_u64(duration), Ordering::Relaxed);
    }

    pub(crate) fn record_verifier_completed(
        &self,
        mismatch_count: u64,
        duration: std::time::Duration,
    ) {
        self.operation_metrics
            .verifier_runs
            .fetch_add(1, Ordering::Relaxed);
        self.operation_metrics
            .verifier_duration_us
            .fetch_add(duration_micros_u64(duration), Ordering::Relaxed);
        if mismatch_count > 0 {
            self.operation_metrics
                .verifier_failures
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_graph_batch_commit(
        &self,
        operation: &'static str,
        record_count: usize,
        duration: std::time::Duration,
    ) {
        if operation == "build_matrix_tiles" {
            self.operation_metrics
                .artifact_publish_batches
                .fetch_add(1, Ordering::Relaxed);
            self.operation_metrics
                .artifact_records_published
                .fetch_add(record_count as u64, Ordering::Relaxed);
            self.operation_metrics
                .artifact_publish_duration_us
                .fetch_add(duration_micros_u64(duration), Ordering::Relaxed);
        }
    }

    pub(crate) fn record_bulk_import_profile(
        &self,
        preflight: std::time::Duration,
        batch_build: std::time::Duration,
        counter_read: std::time::Duration,
        commit: std::time::Duration,
    ) {
        self.operation_metrics
            .bulk_import_batches_profiled
            .fetch_add(1, Ordering::Relaxed);
        self.operation_metrics
            .bulk_import_preflight_us
            .fetch_add(duration_micros_u64(preflight), Ordering::Relaxed);
        self.operation_metrics
            .bulk_import_batch_build_us
            .fetch_add(duration_micros_u64(batch_build), Ordering::Relaxed);
        self.operation_metrics
            .bulk_import_counter_read_us
            .fetch_add(duration_micros_u64(counter_read), Ordering::Relaxed);
        self.operation_metrics
            .bulk_import_commit_us
            .fetch_add(duration_micros_u64(commit), Ordering::Relaxed);
    }

    pub async fn snapshot(&self, cell_id: &str) -> Result<GraphSnapshot<'_>> {
        self.snapshot_for_query(cell_id, false).await
    }

    pub(crate) async fn snapshot_for_query(
        &self,
        cell_id: &str,
        refreshed_reader: bool,
    ) -> Result<GraphSnapshot<'_>> {
        validate_component("cell_id", cell_id)?;
        let storage_snapshot = if refreshed_reader {
            self.db.reader_snapshot().await?
        } else {
            self.db.snapshot().await?
        };
        let read_epoch = storage_snapshot.seq();
        Ok(GraphSnapshot {
            shard: self,
            cell_id: cell_id.to_string(),
            read_epoch,
            storage_snapshot,
        })
    }

    pub async fn current_storage_sequence(&self, cell_id: &str) -> Result<StorageSequence> {
        validate_component("cell_id", cell_id)?;
        self.db.durable_sequence().await
    }

    pub async fn refresh_storage_sequence(&self, cell_id: &str) -> Result<StorageSequence> {
        validate_component("cell_id", cell_id)?;
        self.ensure_cell_readable(cell_id, "refresh_storage_sequence")
            .await?;
        self.db.refresh_durable_reader().await
    }

    pub async fn wait_for_storage_sequence(
        &self,
        cell_id: &str,
        minimum: StorageSequence,
    ) -> Result<StorageSequence> {
        validate_component("cell_id", cell_id)?;
        let current = self.db.durable_sequence().await?;
        if current >= minimum {
            return Ok(current);
        }
        let deadline = std::time::Instant::now()
            + std::time::Duration::from_millis(
                self.limits.max_query_runtime_ms.unwrap_or(30_000).max(1),
            );
        loop {
            let current = self.db.refresh_durable_reader().await?;
            if current >= minimum {
                return Ok(current);
            }
            if std::time::Instant::now() >= deadline {
                return Err(GraphError::SnapshotAhead {
                    cell_id: cell_id.to_string(),
                    read_epoch: minimum,
                    current_epoch: current,
                });
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    pub async fn snapshot_at(
        &self,
        cell_id: &str,
        read_epoch: StorageSequence,
    ) -> Result<GraphSnapshot<'_>> {
        validate_component("cell_id", cell_id)?;
        let storage_snapshot = self.db.snapshot().await?;
        let current_epoch = storage_snapshot.seq();
        if read_epoch > current_epoch {
            return Err(GraphError::SnapshotAhead {
                cell_id: cell_id.to_string(),
                read_epoch,
                current_epoch,
            });
        }
        if read_epoch != current_epoch {
            return Err(GraphError::UnsupportedQuery {
                dialect: "GraphSnapshot",
                feature: "historical graph epochs are not SlateDB snapshots".to_string(),
            });
        }
        Ok(GraphSnapshot {
            shard: self,
            cell_id: cell_id.to_string(),
            read_epoch,
            storage_snapshot,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slatedb::object_store::memory::InMemory;

    async fn open_shard(path: &str) -> GraphShard {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        GraphShard::open_standalone_writer(path, object_store)
            .await
            .unwrap()
    }

    /// The cache gauges must release each cache mutex before taking the next one.
    ///
    /// Guard lifetime is not observable through the public API, so the test drives
    /// the collection future by hand: it holds one cache lock, polls the future
    /// exactly once, and checks that the caches the future has already visited are
    /// free while it is parked. Written as a single struct literal the guards are
    /// temporaries of the tail expression, so they live until the function returns
    /// and `try_lock` on an earlier cache fails. There is no timing and no second
    /// task involved, so the test cannot flake.
    #[tokio::test]
    async fn cache_entry_count_gauges_release_each_lock_before_the_next() {
        let shard = open_shard("cache-entry-count-locks").await;

        let blocker = shard.graphblas_cache.lock().await;
        let mut counts = std::pin::pin!(shard.graph_cache_entry_counts());
        assert!(
            futures::poll!(counts.as_mut()).is_pending(),
            "the held graphblas_cache lock should have parked the collection"
        );
        assert!(
            shard.matrix_artifact_cache.try_lock().is_ok(),
            "matrix_artifact_cache is still held while the gauge collection waits \
             on a later cache: the guards overlap"
        );
        assert!(
            shard.matrix_cache.try_lock().is_ok(),
            "matrix_cache is still held while the gauge collection waits on a \
             later cache: the guards overlap"
        );
        drop(blocker);
        assert_eq!(counts.await, GraphCacheEntryCounts::default());

        shard.close().await.unwrap();
    }

    /// See above; `graph_cache_resident_bytes` has the same shape one lock shorter.
    #[tokio::test]
    async fn cache_resident_byte_gauges_release_each_lock_before_the_next() {
        let shard = open_shard("cache-resident-byte-locks").await;

        let blocker = shard.graphblas_cache.lock().await;
        let mut resident = std::pin::pin!(shard.graph_cache_resident_bytes());
        assert!(
            futures::poll!(resident.as_mut()).is_pending(),
            "the held graphblas_cache lock should have parked the collection"
        );
        assert!(
            shard.matrix_cache.try_lock().is_ok(),
            "matrix_cache is still held while the gauge collection waits on a \
             later cache: the guards overlap"
        );
        drop(blocker);
        assert_eq!(resident.await, GraphCacheResidentBytes::default());

        shard.close().await.unwrap();
    }
}
