use std::collections::BTreeMap;
use std::io::{Error, ErrorKind};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use slatedb_graph_kernel::{
    GraphBackpressurePolicy, GraphCacheConfig, GraphCachePolicy, GraphDurabilityConfig, GraphId,
    GraphIndexPolicy, GraphLimits, GraphMemoryConfig, GraphOpenOptions, GraphScope,
    GraphStorageMemoryConfig, NamespaceId, NamespacePath, SparseKernelBackend,
};

type ConfigResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    pub node_id: String,
    pub scope: GraphScope,
    pub cell_id: String,
    pub cells: Vec<String>,
    pub database: String,
    pub data_path: String,
    pub data_cache_dir: PathBuf,
    pub data_cache_bytes: usize,
    pub data_cache_part_bytes: usize,
    /// In-memory data-block cache shared by every scope.
    pub block_cache_bytes: u64,
    /// In-memory metadata (SST index and filter) cache shared by every scope.
    pub meta_cache_bytes: u64,
    pub reader_wal_replay_concurrency: usize,
    pub l0_sst_size_bytes: usize,
    pub max_unflushed_bytes: usize,
    pub max_wal_flushes_before_l0_flush: u64,
    pub l0_flush_parallelism: usize,
    /// `GRAPH_FEATURE_LEVEL`: raise each store to this storage feature level
    /// (`1` upstream-readable, `2` zstd); unset keeps what each store records.
    pub feature_level: Option<u32>,
    pub max_matrix_adjacencies: usize,
    pub max_matrix_adjacency_bytes: usize,
    pub max_graphblas_matrices: usize,
    pub max_graphblas_bytes: usize,
    pub sparse_kernel: SparseKernelBackend,
    pub max_relationship_rows_bytes: usize,
    pub max_native_path_result_bytes: usize,
    pub max_source_relationship_rows_bytes: usize,
    pub max_relationship_property_rows_bytes: usize,
    pub max_concurrent_hydrations: usize,
    pub max_concurrent_matrix_compilations: usize,
    pub max_open_scopes: usize,
    /// Close a scope nobody has used for this long; zero disables.
    pub scope_idle_timeout: Duration,
    pub index_discovery_interval: Duration,
    pub heartbeat_interval: Duration,
    pub heartbeat_timeout: Duration,
    pub writer_lease_duration: Duration,
    pub bolt_addr: SocketAddr,
    pub http_addr: SocketAddr,
    pub admin_addr: SocketAddr,
    pub bolt_node_addresses: BTreeMap<String, String>,
    pub auth_token_file: PathBuf,
    pub tls_certificate: Option<PathBuf>,
    pub tls_private_key: Option<PathBuf>,
    pub allow_plaintext: bool,
    pub max_concurrent_queries: usize,
    pub max_query_scan_edges: u64,
    /// Deepest explicit variable-length range (`*1..20`) and path procedure
    /// `maxLen`; 1–254 (255 is the unbounded `*` sentinel).
    pub max_traversal_hops: u8,
    pub early_lock_release: bool,
    /// `GRAPH_GENERAL_PATH_ONLY`: every statement on the general path, each
    /// fast path declining — for differential testing, never production.
    pub general_path_only: bool,
    pub max_query_intermediate_rows: usize,
    pub max_query_memory_bytes: u64,
    pub max_total_query_memory_bytes: u64,
    pub max_transaction_write_bytes: u64,
    pub max_total_transaction_write_bytes: u64,
    pub max_write_lock_wait_ms: u64,
    pub max_query_index_candidates: usize,
    pub max_query_runtime_ms: u64,
    pub max_server_cursors: usize,
    pub max_cursor_buffer_bytes: u64,
    pub cursor_ttl: Duration,
    pub max_bolt_connections: usize,
    pub bolt_authentication_timeout: Duration,
    pub bolt_idle_timeout: Duration,
    pub bolt_transaction_timeout: Duration,
    pub bolt_max_transaction_timeout: Duration,
    /// Zero: an explicit transaction is never ended for idling.
    pub bolt_idle_in_transaction_timeout: Duration,
    pub bolt_max_connection_age: Duration,
    pub default_page_size: usize,
    pub graceful_shutdown_timeout: Duration,
}

impl RuntimeConfig {
    pub fn from_env() -> ConfigResult<Self> {
        Self::from_values(std::env::vars().collect())
    }

    fn from_values(values: BTreeMap<String, String>) -> ConfigResult<Self> {
        let namespace = value(&values, "GRAPH_NAMESPACE", "default");
        let namespace = NamespacePath::new(
            namespace
                .split('/')
                .map(|segment| NamespaceId::new(segment.to_string()))
                .collect::<slatedb_graph_kernel::Result<Vec<_>>>()?,
        )?;
        let scope = GraphScope::new(
            namespace,
            GraphId::new(value(&values, "GRAPH_ID", "default"))?,
        );
        let cell_id = value(&values, "GRAPH_CELL_ID", "cell-0");
        let cells = value(&values, "GRAPH_CELLS", &cell_id)
            .split(',')
            .map(str::trim)
            .filter(|cell| !cell.is_empty())
            .map(str::to_string)
            .collect::<Vec<_>>();
        if cells.is_empty() || !cells.iter().any(|cell| cell == &cell_id) {
            return invalid("GRAPH_CELLS must contain GRAPH_CELL_ID");
        }
        let allow_plaintext = parse_bool(&values, "GRAPH_ALLOW_PLAINTEXT", false)?;
        let tls_certificate = optional_path(&values, "GRAPH_TLS_CERTIFICATE");
        let tls_private_key = optional_path(&values, "GRAPH_TLS_PRIVATE_KEY");
        if !allow_plaintext && (tls_certificate.is_none() || tls_private_key.is_none()) {
            return invalid(
                "graph runtime requires GRAPH_TLS_CERTIFICATE and GRAPH_TLS_PRIVATE_KEY unless GRAPH_ALLOW_PLAINTEXT=true",
            );
        }
        let advertised_bolt_addr = value(&values, "GRAPH_ADVERTISED_BOLT_ADDR", "localhost:7687");
        if advertised_bolt_addr.trim().is_empty()
            || advertised_bolt_addr.chars().any(char::is_whitespace)
        {
            return invalid("GRAPH_ADVERTISED_BOLT_ADDR must be a non-empty host:port");
        }
        // Decision 5 of docs/plans/2026-07-25-rendezvous-placement.md. A node is
        // live while its heartbeat object is younger than the timeout, so an
        // interval at or past the timeout means every heartbeat expires before
        // its own writer refreshes it and the entire fleet reads as dead — no
        // node owns any cell, and nothing about the symptom points at the
        // config. `parse_duration` already rejects zero, which is the same
        // failure by a different route: a publisher that never ticks.
        let heartbeat_interval = parse_duration(&values, "GRAPH_HEARTBEAT_INTERVAL_MS", 5_000)?;
        let heartbeat_timeout = parse_duration(&values, "GRAPH_HEARTBEAT_TIMEOUT_MS", 15_000)?;
        if heartbeat_interval >= heartbeat_timeout {
            return invalid(format!(
                "GRAPH_HEARTBEAT_INTERVAL_MS ({}) must be less than GRAPH_HEARTBEAT_TIMEOUT_MS ({})",
                heartbeat_interval.as_millis(),
                heartbeat_timeout.as_millis(),
            ));
        }
        let writer_lease_duration = parse_duration(&values, "GRAPH_WRITER_LEASE_MS", 30_000)?;
        if writer_lease_duration < Duration::from_secs(3) {
            return invalid("GRAPH_WRITER_LEASE_MS must be at least 3000");
        }
        if writer_lease_duration > Duration::from_secs(300) {
            return invalid("GRAPH_WRITER_LEASE_MS must be at most 300000");
        }
        let bolt_node_addresses = parse_node_addresses(
            &values,
            &value(
                &values,
                "GRAPH_BOLT_NODE_ADDRESSES",
                &format!(
                    "{}={advertised_bolt_addr}",
                    value(&values, "GRAPH_NODE_ID", "graph-node-0")
                ),
            ),
        )?;
        let config = Self {
            node_id: value(&values, "GRAPH_NODE_ID", "graph-node-0"),
            scope,
            cell_id,
            cells,
            database: value(&values, "GRAPH_DATABASE", "default"),
            data_path: value(&values, "GRAPH_DATA_PATH", "graph/data"),
            data_cache_dir: PathBuf::from(value(
                &values,
                "GRAPH_DATA_CACHE_DIR",
                "/var/cache/slatedb/data",
            )),
            data_cache_bytes: parse_usize(
                &values,
                "GRAPH_DATA_CACHE_BYTES",
                8 * 1024 * 1024 * 1024,
            )?,
            data_cache_part_bytes: {
                let part = parse_usize(&values, "GRAPH_DATA_CACHE_PART_BYTES", 4 * 1024 * 1024)?;
                if part % 1024 != 0 {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        format!(
                            "GRAPH_DATA_CACHE_PART_BYTES must be a multiple of 1024, got {part}"
                        ),
                    )
                    .into());
                }
                part
            },
            block_cache_bytes: parse_u64(&values, "GRAPH_BLOCK_CACHE_BYTES", 512 * 1024 * 1024)?,
            meta_cache_bytes: parse_u64(
                &values,
                "GRAPH_META_CACHE_BYTES",
                slatedb_graph_kernel::DEFAULT_META_CACHE_BYTES,
            )?,
            reader_wal_replay_concurrency: parse_usize(
                &values,
                "GRAPH_READER_WAL_REPLAY_CONCURRENCY",
                16,
            )?,
            l0_sst_size_bytes: parse_usize(&values, "GRAPH_L0_SST_SIZE_BYTES", 16 * 1024 * 1024)?,
            max_unflushed_bytes: parse_usize(
                &values,
                "GRAPH_MAX_UNFLUSHED_BYTES",
                64 * 1024 * 1024,
            )?,
            max_wal_flushes_before_l0_flush: parse_u64(
                &values,
                "GRAPH_MAX_WAL_FLUSHES_BEFORE_L0_FLUSH",
                GraphStorageMemoryConfig::DEFAULT_MAX_WAL_FLUSHES_BEFORE_L0_FLUSH,
            )?,
            l0_flush_parallelism: parse_usize(&values, "GRAPH_L0_FLUSH_PARALLELISM", 1)?,
            // Out of range reads as a level no binary knows, which opening refuses.
            feature_level: if values.contains_key("GRAPH_FEATURE_LEVEL") {
                let level = parse_u64(&values, "GRAPH_FEATURE_LEVEL", 0)?;
                Some(u32::try_from(level).unwrap_or(u32::MAX))
            } else {
                None
            },
            max_matrix_adjacencies: parse_usize_allow_zero(
                &values,
                "GRAPH_MAX_MATRIX_ADJACENCIES",
                0,
            )?,
            max_matrix_adjacency_bytes: parse_usize_allow_zero(
                &values,
                "GRAPH_MAX_MATRIX_ADJACENCY_BYTES",
                0,
            )?,
            max_graphblas_matrices: parse_usize_allow_zero(
                &values,
                "GRAPH_MAX_GRAPHBLAS_MATRICES",
                16,
            )?,
            max_graphblas_bytes: parse_usize_allow_zero(
                &values,
                "GRAPH_MAX_GRAPHBLAS_BYTES",
                128 * 1024 * 1024,
            )?,
            sparse_kernel: parse_sparse_kernel(&values, "GRAPH_SPARSE_KERNEL")?,
            max_relationship_rows_bytes: parse_usize_allow_zero(
                &values,
                "GRAPH_MAX_RELATIONSHIP_ROWS_BYTES",
                8 * 1024 * 1024,
            )?,
            max_native_path_result_bytes: parse_usize_allow_zero(
                &values,
                "GRAPH_MAX_NATIVE_PATH_RESULT_BYTES",
                8 * 1024 * 1024,
            )?,
            max_source_relationship_rows_bytes: parse_usize_allow_zero(
                &values,
                "GRAPH_MAX_SOURCE_RELATIONSHIP_ROWS_BYTES",
                8 * 1024 * 1024,
            )?,
            max_relationship_property_rows_bytes: parse_usize_allow_zero(
                &values,
                "GRAPH_MAX_RELATIONSHIP_PROPERTY_ROWS_BYTES",
                16 * 1024 * 1024,
            )?,
            max_concurrent_hydrations: parse_usize(&values, "GRAPH_MAX_CONCURRENT_HYDRATIONS", 2)?,
            max_concurrent_matrix_compilations: parse_usize(
                &values,
                "GRAPH_MAX_CONCURRENT_MATRIX_COMPILATIONS",
                1,
            )?,
            // 8 refused most requests once 9+ tenants were busy (K7: 72-98%
            // errors). An idle open scope measured under 1 MiB; the bound is
            // each scope's memtable (`max_unflushed_bytes`, 64 MiB), so 32 caps
            // that at 2 GiB in the worst case of 32 tenants all writing.
            max_open_scopes: parse_usize(&values, "GRAPH_MAX_OPEN_SCOPES", 32)?,
            // An open scope polls S3 (~200 requests a minute) used or not; a
            // reopen costs ~450 requests, so closing pays off after ~2-3
            // idle minutes. Five is Neon's default suspend-on-idle.
            scope_idle_timeout: Duration::from_millis(parse_u64(
                &values,
                "GRAPH_SCOPE_IDLE_TIMEOUT_MS",
                300_000,
            )?),
            index_discovery_interval: parse_duration(
                &values,
                "GRAPH_INDEX_DISCOVERY_INTERVAL_MS",
                5_000,
            )?,
            heartbeat_interval,
            heartbeat_timeout,
            writer_lease_duration,
            bolt_addr: parse_socket(&values, "GRAPH_BOLT_ADDR", "0.0.0.0:7687")?,
            http_addr: parse_socket(&values, "GRAPH_HTTP_ADDR", "0.0.0.0:8443")?,
            admin_addr: parse_socket(&values, "GRAPH_ADMIN_ADDR", "0.0.0.0:9090")?,
            bolt_node_addresses,
            auth_token_file: PathBuf::from(value(
                &values,
                "GRAPH_AUTH_TOKEN_FILE",
                "/var/run/secrets/slatedb-graph/auth-token",
            )),
            tls_certificate,
            tls_private_key,
            allow_plaintext,
            max_concurrent_queries: parse_usize(&values, "GRAPH_MAX_CONCURRENT_QUERIES", 256)?,
            max_query_scan_edges: parse_u64(&values, "GRAPH_MAX_QUERY_SCAN_EDGES", 1_000_000)?,
            max_traversal_hops: parse_traversal_hops(&values)?,
            // On by default since 2026-10-06: Docker write suite at 32 clients
            // set_property 325 -> 2,362 and merge_vertex 234 -> 922 writes/s;
            // B1 0 torn reads; C8/C9 0 acknowledged writes lost with it on.
            early_lock_release: parse_bool(&values, "GRAPH_EARLY_LOCK_RELEASE", true)?,
            general_path_only: parse_bool(&values, "GRAPH_GENERAL_PATH_ONLY", false)?,
            max_query_intermediate_rows: parse_usize(
                &values,
                "GRAPH_MAX_QUERY_INTERMEDIATE_ROWS",
                GraphLimits::default().max_query_intermediate_rows,
            )?,
            max_query_memory_bytes: parse_u64(
                &values,
                "GRAPH_MAX_QUERY_MEMORY_BYTES",
                GraphLimits::default().max_query_memory_bytes,
            )?,
            max_total_query_memory_bytes: parse_u64(
                &values,
                "GRAPH_MAX_TOTAL_QUERY_MEMORY_BYTES",
                GraphLimits::default().max_total_query_memory_bytes,
            )?,
            max_transaction_write_bytes: parse_u64(
                &values,
                "GRAPH_MAX_TRANSACTION_WRITE_BYTES",
                GraphLimits::default().max_transaction_write_bytes,
            )?,
            max_total_transaction_write_bytes: parse_u64(
                &values,
                "GRAPH_MAX_TOTAL_TRANSACTION_WRITE_BYTES",
                GraphLimits::default().max_total_transaction_write_bytes,
            )?,
            // 0: wait (bounded by the holder's transaction timeouts).
            max_write_lock_wait_ms: parse_u64_or_zero(
                &values,
                "GRAPH_MAX_WRITE_LOCK_WAIT_MS",
                GraphLimits::default().max_write_lock_wait_ms.unwrap_or(0),
            )?,
            max_query_index_candidates: parse_usize(
                &values,
                "GRAPH_MAX_QUERY_INDEX_CANDIDATES",
                GraphLimits::default().max_query_index_candidates,
            )?,
            max_query_runtime_ms: parse_u64(&values, "GRAPH_MAX_QUERY_RUNTIME_MS", 30_000)?,
            max_server_cursors: parse_usize(&values, "GRAPH_MAX_SERVER_CURSORS", 1_024)?,
            max_cursor_buffer_bytes: parse_u64(
                &values,
                "GRAPH_MAX_CURSOR_BUFFER_BYTES",
                64 * 1024 * 1024,
            )?,
            cursor_ttl: parse_duration(&values, "GRAPH_CURSOR_TTL_MS", 60_000)?,
            max_bolt_connections: parse_usize(&values, "GRAPH_MAX_BOLT_CONNECTIONS", 4_096)?,
            bolt_authentication_timeout: parse_duration(
                &values,
                "GRAPH_BOLT_AUTHENTICATION_TIMEOUT_MS",
                30_000,
            )?,
            bolt_idle_timeout: parse_duration(
                &values,
                "GRAPH_BOLT_IDLE_TIMEOUT_MS",
                15 * 60 * 1_000,
            )?,
            bolt_transaction_timeout: parse_duration(
                &values,
                "GRAPH_BOLT_TRANSACTION_TIMEOUT_MS",
                60_000,
            )?,
            bolt_max_transaction_timeout: parse_duration(
                &values,
                "GRAPH_BOLT_MAX_TRANSACTION_TIMEOUT_MS",
                600_000,
            )?,
            bolt_idle_in_transaction_timeout: Duration::from_millis(parse_u64_or_zero(
                &values,
                "GRAPH_BOLT_IDLE_IN_TRANSACTION_TIMEOUT_MS",
                5_000,
            )?),
            bolt_max_connection_age: parse_duration(
                &values,
                "GRAPH_BOLT_MAX_CONNECTION_AGE_MS",
                60 * 60 * 1_000,
            )?,
            default_page_size: parse_usize(&values, "GRAPH_DEFAULT_PAGE_SIZE", 1_024)?,
            graceful_shutdown_timeout: parse_duration(
                &values,
                "GRAPH_GRACEFUL_SHUTDOWN_MS",
                30_000,
            )?,
        };
        config.graph_memory_config().storage.validate()?;
        Ok(config)
    }

    pub fn graph_open_options(&self) -> GraphOpenOptions {
        let mut options = GraphOpenOptions::default();
        options.limits = GraphLimits {
            max_query_scan_edges: self.max_query_scan_edges,
            max_traversal_hops: self.max_traversal_hops,
            max_query_intermediate_rows: self.max_query_intermediate_rows,
            max_query_memory_bytes: self.max_query_memory_bytes,
            max_total_query_memory_bytes: self.max_total_query_memory_bytes,
            max_transaction_write_bytes: self.max_transaction_write_bytes,
            max_total_transaction_write_bytes: self.max_total_transaction_write_bytes,
            max_write_lock_wait_ms: (self.max_write_lock_wait_ms > 0)
                .then_some(self.max_write_lock_wait_ms),
            max_query_index_candidates: self.max_query_index_candidates,
            max_query_runtime_ms: Some(self.max_query_runtime_ms),
            ..GraphLimits::default()
        };
        options.cache = GraphCacheConfig::disk_cache_without_preload(
            &self.data_cache_dir,
            self.data_cache_bytes,
        );
        options.cache.reader_wal_replay_concurrency = self.reader_wal_replay_concurrency;
        options.cache.object_store_cache_part_bytes = Some(self.data_cache_part_bytes);
        options.cache.block_cache_bytes = Some(self.block_cache_bytes);
        options.cache.meta_cache_bytes = Some(self.meta_cache_bytes);
        options.durability =
            GraphDurabilityConfig::default().with_early_lock_release(self.early_lock_release);
        options.cache_policy = {
            let mut cache_policy = GraphCachePolicy::default();
            cache_policy.max_matrix_adjacencies = self.max_matrix_adjacencies;
            cache_policy.max_graphblas_matrices = self.max_graphblas_matrices;
            cache_policy.max_concurrent_hydrations = self.max_concurrent_hydrations;
            cache_policy.sparse_kernel = self.sparse_kernel;
            cache_policy
        };
        options.backpressure_policy = GraphBackpressurePolicy::default();
        options.index_policy = GraphIndexPolicy::Full;
        options
    }

    pub fn graph_memory_config(&self) -> GraphMemoryConfig {
        GraphMemoryConfig {
            storage: GraphStorageMemoryConfig {
                l0_sst_size_bytes: self.l0_sst_size_bytes,
                max_unflushed_bytes: self.max_unflushed_bytes,
                max_wal_flushes_before_l0_flush: self.max_wal_flushes_before_l0_flush,
                l0_flush_parallelism: self.l0_flush_parallelism,
                feature_level: self.feature_level,
            },
            max_matrix_adjacency_bytes: self.max_matrix_adjacency_bytes,
            max_graphblas_bytes: self.max_graphblas_bytes,
            max_relationship_rows_bytes: self.max_relationship_rows_bytes,
            max_source_relationship_rows_bytes: self.max_source_relationship_rows_bytes,
            max_relationship_property_rows_bytes: self.max_relationship_property_rows_bytes,
            max_native_path_result_bytes: self.max_native_path_result_bytes,
            max_concurrent_matrix_compilations: self.max_concurrent_matrix_compilations,
        }
    }

    pub fn read_auth_token(&self) -> ConfigResult<String> {
        // Named, like every other setting: a bare io error reached operators as
        // `Os { code: 21, kind: IsADirectory }` with no path. The kind is kept,
        // since NotFound (unmounted secret) and IsADirectory are different mistakes.
        let path = self.auth_token_file.display();
        let token = std::fs::read_to_string(&self.auth_token_file)
            .map_err(|err| {
                Error::new(
                    err.kind(),
                    format!("cannot read GRAPH_AUTH_TOKEN_FILE at {path}: {err}"),
                )
            })?
            .trim()
            .to_string();
        if token.len() < 32 || token.eq_ignore_ascii_case("change-me") {
            return invalid(format!(
                "graph auth token at {path} (GRAPH_AUTH_TOKEN_FILE) must contain at least 32 non-placeholder characters"
            ));
        }
        Ok(token)
    }
}

fn value(values: &BTreeMap<String, String>, name: &str, default: &str) -> String {
    values
        .get(name)
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .unwrap_or(default)
        .to_string()
}

fn optional_path(values: &BTreeMap<String, String>, name: &str) -> Option<PathBuf> {
    values
        .get(name)
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn parse_socket(
    values: &BTreeMap<String, String>,
    name: &str,
    default: &str,
) -> ConfigResult<SocketAddr> {
    Ok(value(values, name, default)
        .parse()
        .map_err(|err| Error::new(ErrorKind::InvalidInput, format!("invalid {name}: {err}")))?)
}

fn parse_duration(
    values: &BTreeMap<String, String>,
    name: &str,
    default_ms: u64,
) -> ConfigResult<Duration> {
    let millis = parse_u64(values, name, default_ms)?;
    if millis == 0 {
        return invalid(format!("{name} must be greater than zero"));
    }
    Ok(Duration::from_millis(millis))
}

/// `parse_u64` for a setting where zero means off.
fn parse_u64_or_zero(
    values: &BTreeMap<String, String>,
    name: &str,
    default: u64,
) -> ConfigResult<u64> {
    Ok(value(values, name, &default.to_string())
        .parse::<u64>()
        .map_err(|err| Error::new(ErrorKind::InvalidInput, format!("invalid {name}: {err}")))?)
}

fn parse_u64(values: &BTreeMap<String, String>, name: &str, default: u64) -> ConfigResult<u64> {
    let raw = value(values, name, &default.to_string());
    let parsed = raw
        .parse::<u64>()
        .map_err(|err| Error::new(ErrorKind::InvalidInput, format!("invalid {name}: {err}")))?;
    if parsed == 0 {
        return invalid(format!("{name} must be greater than zero"));
    }
    Ok(parsed)
}

fn parse_traversal_hops(values: &BTreeMap<String, String>) -> ConfigResult<u8> {
    let name = "GRAPH_MAX_TRAVERSAL_HOPS";
    let hops = parse_u64(
        values,
        name,
        u64::from(GraphLimits::default().max_traversal_hops),
    )?;
    // `u8::MAX` is the unbounded `*` range's sentinel (`UNBOUNDED_HOPS`).
    match u8::try_from(hops) {
        Ok(hops) if hops < u8::MAX => Ok(hops),
        _ => invalid(format!("{name} must be at most {}", u8::MAX - 1)),
    }
}

fn parse_usize(
    values: &BTreeMap<String, String>,
    name: &str,
    default: usize,
) -> ConfigResult<usize> {
    usize::try_from(parse_u64(values, name, default as u64)?).map_err(|_| {
        Error::new(
            ErrorKind::InvalidInput,
            format!("{name} does not fit usize"),
        )
        .into()
    })
}

fn parse_usize_allow_zero(
    values: &BTreeMap<String, String>,
    name: &str,
    default: usize,
) -> ConfigResult<usize> {
    let raw = value(values, name, &default.to_string());
    let parsed = raw
        .parse::<u64>()
        .map_err(|err| Error::new(ErrorKind::InvalidInput, format!("invalid {name}: {err}")))?;
    usize::try_from(parsed).map_err(|_| {
        Error::new(
            ErrorKind::InvalidInput,
            format!("{name} does not fit usize"),
        )
        .into()
    })
}

fn parse_sparse_kernel(
    values: &BTreeMap<String, String>,
    name: &str,
) -> ConfigResult<SparseKernelBackend> {
    // Absent means "whatever GraphCachePolicy defaults to", which is where the
    // legacy GRAPH_COMPILED_KERNEL override lands. Defaulting to the literal
    // string "suitesparse" here would make an unset variable indistinguishable
    // from an explicit one and silently outrank that override.
    let Some(raw) = values
        .get(name)
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
    else {
        return Ok(GraphCachePolicy::default().sparse_kernel);
    };
    match raw.to_ascii_lowercase().as_str() {
        "adjacency" => Ok(SparseKernelBackend::Adjacency),
        "compact" => Ok(SparseKernelBackend::CompactCsc),
        "suitesparse" => Ok(SparseKernelBackend::SuiteSparse),
        other => invalid(format!(
            "invalid {name}={other}; expected adjacency, compact or suitesparse"
        )),
    }
}

fn parse_bool(values: &BTreeMap<String, String>, name: &str, default: bool) -> ConfigResult<bool> {
    match value(values, name, if default { "true" } else { "false" })
        .to_ascii_lowercase()
        .as_str()
    {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => invalid(format!("invalid boolean {name}={other}")),
    }
}

fn parse_node_addresses(
    _values: &BTreeMap<String, String>,
    raw: &str,
) -> ConfigResult<BTreeMap<String, String>> {
    let mut addresses = BTreeMap::new();
    for entry in raw
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
    {
        let (node_id, address) = entry.split_once('=').ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidInput,
                "GRAPH_BOLT_NODE_ADDRESSES entries must use node-id=host:port",
            )
        })?;
        let node_id = node_id.trim();
        let address = address.trim();
        // Every consumer connects to these addresses: a missing or
        // non-numeric port is a startup error, not a peer that silently
        // drops out of routing later (upstream a2c59a6).
        if !address.is_empty() && !is_host_port(address) {
            return invalid(format!(
                "GRAPH_BOLT_NODE_ADDRESSES address `{address}` must be host:port with a numeric port"
            ));
        }
        if node_id.is_empty()
            || address.is_empty()
            || addresses
                .insert(node_id.to_string(), address.to_string())
                .is_some()
        {
            return invalid(
                "GRAPH_BOLT_NODE_ADDRESSES contains an empty or duplicate node id/address",
            );
        }
    }
    if addresses.is_empty() {
        return invalid("GRAPH_BOLT_NODE_ADDRESSES must contain at least one endpoint");
    }
    Ok(addresses)
}

/// `host:port` with a numeric port; an IPv6 host must be bracketed, or its
/// last segment would read as the port.
fn is_host_port(address: &str) -> bool {
    let Some((host, port)) = address.rsplit_once(':') else {
        return false;
    };
    let bare_ipv6 = host.contains(':') && !(host.starts_with('[') && host.ends_with(']'));
    !host.is_empty() && !bare_ipv6 && port.parse::<u16>().is_ok()
}

fn invalid<T>(message: impl Into<String>) -> ConfigResult<T> {
    Err(Error::new(ErrorKind::InvalidInput, message.into()).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A token file that cannot be read names its path and setting, and keeps
    /// the io error's kind.
    #[test]
    fn an_unreadable_auth_token_file_is_named() {
        let dir = std::env::temp_dir().join(format!("graph-token-dir-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let values = BTreeMap::from([
            ("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string()),
            (
                "GRAPH_AUTH_TOKEN_FILE".to_string(),
                dir.to_string_lossy().into_owned(),
            ),
        ]);
        let error = RuntimeConfig::from_values(values)
            .unwrap()
            .read_auth_token()
            .unwrap_err()
            .to_string();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(error.contains("GRAPH_AUTH_TOKEN_FILE"), "{error}");
        assert!(error.contains(&*dir.to_string_lossy()), "{error}");
    }

    #[test]
    fn production_runtime_requires_tls() {
        let values = BTreeMap::from([("GRAPH_AUTH_TOKEN_FILE".to_string(), "/token".to_string())]);
        let error = RuntimeConfig::from_values(values).unwrap_err();
        assert!(error.to_string().contains("requires GRAPH_TLS_CERTIFICATE"));
    }

    #[test]
    fn plaintext_runtime_config_is_explicit_and_bounded() {
        let values = BTreeMap::from([("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string())]);
        let config = RuntimeConfig::from_values(values).unwrap();
        assert_eq!(config.max_query_scan_edges, 1_000_000);
        assert_eq!(config.max_query_intermediate_rows, 250_000);
        assert!(config.early_lock_release);
        assert!(config.graph_open_options().durability.early_lock_release);
        assert_eq!(config.max_query_index_candidates, 250_000);
        assert_eq!(config.max_query_runtime_ms, 30_000);
        assert_eq!(config.max_server_cursors, 1_024);
        assert_eq!(config.max_cursor_buffer_bytes, 64 * 1024 * 1024);
        assert_eq!(config.cursor_ttl, Duration::from_secs(60));
        assert_eq!(config.l0_sst_size_bytes, 16 * 1024 * 1024);
        assert_eq!(config.max_unflushed_bytes, 64 * 1024 * 1024);
        assert_eq!(config.max_wal_flushes_before_l0_flush, 1_024);
        assert_eq!(config.max_concurrent_hydrations, 2);
        assert_eq!(config.max_open_scopes, 32);
        assert_eq!(config.scope_idle_timeout, Duration::from_secs(300));
        assert_eq!(config.reader_wal_replay_concurrency, 16);
        assert_eq!(config.index_discovery_interval, Duration::from_secs(5));
        assert_eq!(config.heartbeat_interval, Duration::from_secs(5));
        assert_eq!(config.heartbeat_timeout, Duration::from_secs(15));
        assert_eq!(config.writer_lease_duration, Duration::from_secs(30));
        assert_eq!(config.bolt_authentication_timeout, Duration::from_secs(30));
        assert_eq!(config.bolt_idle_timeout, Duration::from_secs(15 * 60));
        assert_eq!(config.bolt_max_connection_age, Duration::from_secs(60 * 60));
        assert_eq!(config.bolt_transaction_timeout, Duration::from_secs(60));
        assert_eq!(
            config.bolt_max_transaction_timeout,
            Duration::from_secs(600)
        );
        assert_eq!(
            config.bolt_idle_in_transaction_timeout,
            Duration::from_secs(5)
        );
        assert_eq!(config.max_write_lock_wait_ms, 30_000);
        assert_eq!(config.max_transaction_write_bytes, 256 << 20);
        assert_eq!(config.max_total_transaction_write_bytes, 1 << 30);
        assert_eq!(config.max_native_path_result_bytes, 8 * 1024 * 1024);
        assert_eq!(
            config.graph_memory_config().max_native_path_result_bytes,
            8 * 1024 * 1024
        );
        let memory = config.graph_memory_config();
        assert_eq!(memory.max_graphblas_bytes, 128 * 1024 * 1024);
        assert_eq!(memory.max_matrix_adjacency_bytes, 0);
        assert_eq!(memory.max_relationship_rows_bytes, 8 * 1024 * 1024);
        assert_eq!(memory.max_source_relationship_rows_bytes, 8 * 1024 * 1024);
        assert_eq!(
            memory.max_relationship_property_rows_bytes,
            16 * 1024 * 1024
        );
    }

    #[test]
    fn graph_node_rejects_unsafe_wal_flush_bounds() {
        for value in ["0", "4097"] {
            let values = BTreeMap::from([
                ("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string()),
                (
                    "GRAPH_MAX_WAL_FLUSHES_BEFORE_L0_FLUSH".to_string(),
                    value.to_string(),
                ),
            ]);
            RuntimeConfig::from_values(values).expect_err("unsafe WAL flush bound must fail");
        }
    }

    #[test]
    fn graph_node_config_applies_query_scan_edge_limit() {
        let values = BTreeMap::from([
            ("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string()),
            ("GRAPH_MAX_QUERY_SCAN_EDGES".to_string(), "64".to_string()),
        ]);
        let config = RuntimeConfig::from_values(values).unwrap();
        assert_eq!(config.max_query_scan_edges, 64);
        assert_eq!(config.graph_open_options().limits.max_query_scan_edges, 64);
    }

    #[test]
    fn graph_node_config_applies_query_row_and_candidate_limits() {
        let values = BTreeMap::from([
            ("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string()),
            (
                "GRAPH_MAX_QUERY_INTERMEDIATE_ROWS".to_string(),
                "5000000".to_string(),
            ),
            (
                "GRAPH_MAX_QUERY_INDEX_CANDIDATES".to_string(),
                "1000000".to_string(),
            ),
        ]);
        let limits = RuntimeConfig::from_values(values)
            .unwrap()
            .graph_open_options()
            .limits;
        assert_eq!(limits.max_query_intermediate_rows, 5_000_000);
        assert_eq!(limits.max_query_index_candidates, 1_000_000);
        assert_eq!(limits.max_traversal_hops, 16);
        let hops = |value: &str| {
            RuntimeConfig::from_values(BTreeMap::from([
                ("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string()),
                ("GRAPH_MAX_TRAVERSAL_HOPS".to_string(), value.to_string()),
            ]))
            .map(|config| config.graph_open_options().limits.max_traversal_hops)
        };
        assert_eq!(hops("20").unwrap(), 20);
        assert!(hops("255").is_err());
        assert!(hops("0").is_err());
    }

    #[test]
    fn graph_node_rejects_an_unsafe_writer_lease_window() {
        let values = BTreeMap::from([
            ("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string()),
            ("GRAPH_WRITER_LEASE_MS".to_string(), "2999".to_string()),
        ]);
        let error = RuntimeConfig::from_values(values).unwrap_err();
        assert!(error
            .to_string()
            .contains("GRAPH_WRITER_LEASE_MS must be at least 3000"));
    }

    #[test]
    fn graph_node_rejects_an_excessive_writer_lease_window() {
        let values = BTreeMap::from([
            ("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string()),
            ("GRAPH_WRITER_LEASE_MS".to_string(), "300001".to_string()),
        ]);
        let error = RuntimeConfig::from_values(values).unwrap_err();
        assert!(error
            .to_string()
            .contains("GRAPH_WRITER_LEASE_MS must be at most 300000"));
    }

    #[test]
    fn graph_node_config_applies_reader_wal_replay_concurrency() {
        let values = BTreeMap::from([
            ("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string()),
            (
                "GRAPH_READER_WAL_REPLAY_CONCURRENCY".to_string(),
                "32".to_string(),
            ),
        ]);
        let config = RuntimeConfig::from_values(values).unwrap();
        assert_eq!(config.reader_wal_replay_concurrency, 32);
        assert_eq!(
            config
                .graph_open_options()
                .cache
                .reader_wal_replay_concurrency,
            32
        );

        let invalid = BTreeMap::from([
            ("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string()),
            (
                "GRAPH_READER_WAL_REPLAY_CONCURRENCY".to_string(),
                "0".to_string(),
            ),
        ]);
        let error = RuntimeConfig::from_values(invalid).unwrap_err();
        assert!(error
            .to_string()
            .contains("GRAPH_READER_WAL_REPLAY_CONCURRENCY must be greater than zero"));
    }

    #[test]
    fn graph_node_config_selects_the_sparse_kernel() {
        let base = || BTreeMap::from([("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string())]);
        let config = RuntimeConfig::from_values(base()).unwrap();
        assert_eq!(config.sparse_kernel, SparseKernelBackend::CompactCsc);
        assert_eq!(
            config.graph_open_options().cache_policy.sparse_kernel,
            SparseKernelBackend::CompactCsc
        );

        let mut values = base();
        values.insert("GRAPH_SPARSE_KERNEL".to_string(), "SuiteSparse".to_string());
        let config = RuntimeConfig::from_values(values).unwrap();
        assert_eq!(config.sparse_kernel, SparseKernelBackend::SuiteSparse);

        let mut values = base();
        values.insert("GRAPH_SPARSE_KERNEL".to_string(), "ADJACENCY".to_string());
        let config = RuntimeConfig::from_values(values).unwrap();
        assert_eq!(config.sparse_kernel, SparseKernelBackend::Adjacency);

        let mut values = base();
        values.insert("GRAPH_SPARSE_KERNEL".to_string(), "cuda".to_string());
        let error = RuntimeConfig::from_values(values).unwrap_err();
        assert!(error.to_string().contains("GRAPH_SPARSE_KERNEL"));
    }

    #[test]
    fn heartbeat_interval_must_be_shorter_than_the_timeout() {
        // Both rejections describe the same production failure — every node's
        // heartbeat expires before anything refreshes it, so the fleet computes
        // an empty live set and no cell has an owner. Decision 5.
        let base = || BTreeMap::from([("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string())]);

        let mut values = base();
        values.insert("GRAPH_HEARTBEAT_INTERVAL_MS".to_string(), "0".to_string());
        let error = RuntimeConfig::from_values(values).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("GRAPH_HEARTBEAT_INTERVAL_MS must be greater than zero"),
            "unexpected error: {error}"
        );

        let mut values = base();
        values.insert(
            "GRAPH_HEARTBEAT_INTERVAL_MS".to_string(),
            "15000".to_string(),
        );
        let error = RuntimeConfig::from_values(values).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("must be less than GRAPH_HEARTBEAT_TIMEOUT_MS"),
            "unexpected error: {error}"
        );

        let mut values = base();
        values.insert(
            "GRAPH_HEARTBEAT_INTERVAL_MS".to_string(),
            "20000".to_string(),
        );
        let error = RuntimeConfig::from_values(values).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("must be less than GRAPH_HEARTBEAT_TIMEOUT_MS"),
            "unexpected error: {error}"
        );

        let mut values = base();
        values.insert(
            "GRAPH_HEARTBEAT_INTERVAL_MS".to_string(),
            "2000".to_string(),
        );
        values.insert("GRAPH_HEARTBEAT_TIMEOUT_MS".to_string(), "6000".to_string());
        let config = RuntimeConfig::from_values(values).unwrap();
        assert_eq!(config.heartbeat_interval, Duration::from_secs(2));
        assert_eq!(config.heartbeat_timeout, Duration::from_secs(6));
    }

    #[test]
    fn graph_node_config_can_disable_heavy_memory_caches() {
        let values = BTreeMap::from([
            ("GRAPH_ALLOW_PLAINTEXT".to_string(), "true".to_string()),
            ("GRAPH_MAX_MATRIX_ADJACENCIES".to_string(), "0".to_string()),
            (
                "GRAPH_MAX_MATRIX_ADJACENCY_BYTES".to_string(),
                "0".to_string(),
            ),
            ("GRAPH_MAX_GRAPHBLAS_MATRICES".to_string(), "0".to_string()),
            ("GRAPH_MAX_GRAPHBLAS_BYTES".to_string(), "0".to_string()),
            (
                "GRAPH_MAX_RELATIONSHIP_ROWS_BYTES".to_string(),
                "0".to_string(),
            ),
            (
                "GRAPH_MAX_SOURCE_RELATIONSHIP_ROWS_BYTES".to_string(),
                "0".to_string(),
            ),
            (
                "GRAPH_MAX_RELATIONSHIP_PROPERTY_ROWS_BYTES".to_string(),
                "0".to_string(),
            ),
        ]);
        let config = RuntimeConfig::from_values(values).unwrap();
        let options = config.graph_open_options();
        let memory = config.graph_memory_config();
        assert_eq!(options.cache_policy.max_matrix_adjacencies, 0);
        assert_eq!(memory.max_matrix_adjacency_bytes, 0);
        assert_eq!(options.cache_policy.max_graphblas_matrices, 0);
        assert_eq!(memory.max_graphblas_bytes, 0);
        assert_eq!(memory.max_relationship_rows_bytes, 0);
        assert_eq!(memory.max_source_relationship_rows_bytes, 0);
        assert_eq!(memory.max_relationship_property_rows_bytes, 0);
    }

    /// Node addresses must be host:port with a numeric port; a bracketed
    /// IPv6 host is accepted (upstream a2c59a6).
    #[test]
    fn node_addresses_need_a_numeric_port() {
        let parse = |raw: &str| parse_node_addresses(&BTreeMap::new(), raw);
        assert!(parse("node-0=127.0.0.1:7687, node-1=[::1]:7688").is_ok());
        for bad in [
            "node-0=127.0.0.1",
            "node-0=host:bolt",
            "node-0=:7687",
            "node-0=2001:db8::1",
            "node-0=host:99999",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}
