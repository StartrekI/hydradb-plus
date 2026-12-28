//! The storage formats a graph may be written in (its feature level), recorded
//! beside the store so a rollout stays reversible until an operator finalizes
//! it (`docs/plans/2026-10-28-robustness-regressions.md` §D, after MongoDB's
//! `featureCompatibilityVersion`).
//!
//! - Level 1 writes what upstream HydraDB reads: uncompressed SSTs with the
//!   whole-key filter alone, and v1 (FNV) CSC artifacts.
//! - Level 2 writes zstd SSTs with the vertex-slice prefix filter beside it (a
//!   composite filter block), and v2 (xxh3) CSC artifacts, none of which a
//!   binary without them can read.
//! - Level 3 adds what an older binary would misread or ignore: labels,
//!   relationship types and property keys outside `[A-Za-z0-9_.-]`, escaped
//!   in keys (`codec::name_component`), and schema rules (indexes and enforced
//!   uniqueness constraints, `shard::schema`), which an older writer would
//!   not enforce. Below it both are refused, as before they existed.
//!
//! A new graph starts at the newest level. A store written before levels
//! existed is level 2 when its manifest names a zstd SST, else 1. A level only
//! rises, at an operator's request (`GRAPH_FEATURE_LEVEL`). A store recorded at
//! a level this binary does not know is refused on open, writer and reader,
//! instead of failing inside a read.

use std::sync::Arc;

use slatedb::object_store::path::Path;
use slatedb::object_store::{ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload};

use crate::{GraphError, Result};

/// Uncompressed SSTs, whole-key filters and v1 CSC artifacts: readable by
/// upstream HydraDB.
pub const FEATURE_LEVEL_UPSTREAM: u32 = 1;
/// zstd SSTs, prefix filters and v2 CSC artifacts.
pub const FEATURE_LEVEL_ZSTD: u32 = 2;
/// Escaped names and schema rules, beside level 2's formats.
pub const FEATURE_LEVEL_SCHEMA: u32 = 3;
/// The newest level this binary writes and reads.
pub const MAX_FEATURE_LEVEL: u32 = FEATURE_LEVEL_SCHEMA;

fn level_path(root: &Path) -> Path {
    root.clone().join("_hydradb").join("feature_level")
}

fn upstream_counters_path(root: &Path) -> Path {
    root.clone().join("_hydradb").join("upstream_counters")
}

/// Whether the store at `root` may hold counters an upstream binary (v0.6.0
/// on) stored as SlateDB merge operands, which only a handle opened with
/// `UpstreamCounterMerge` can read: a store without a recorded `level` (data
/// written before levels, possibly by such a binary; a reader can open one
/// before any writer of this engine has), or one whose first writer here
/// found it so and recorded `_hydradb/upstream_counters`. A graph this engine
/// created never holds one (it writes counters by put), and its handles open
/// without the operator, which costs point reads ~2%.
pub(crate) async fn holds_upstream_counters(
    object_store: &Arc<dyn ObjectStore>,
    root: &Path,
    level: Option<u32>,
) -> Result<bool> {
    if level.is_none() {
        return Ok(true);
    }
    match object_store.head(&upstream_counters_path(root)).await {
        Ok(_) => Ok(true),
        Err(slatedb::object_store::Error::NotFound { .. }) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

async fn record_upstream_counters(object_store: &Arc<dyn ObjectStore>, root: &Path) -> Result<()> {
    let put = object_store
        .put_opts(
            &upstream_counters_path(root),
            PutPayload::from_static(b"1\n"),
            PutOptions {
                mode: PutMode::Create,
                ..PutOptions::default()
            },
        )
        .await;
    match put {
        Ok(_) | Err(slatedb::object_store::Error::AlreadyExists { .. }) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// The level recorded for the store at `root`, if any.
pub(crate) async fn read_feature_level(
    object_store: &Arc<dyn ObjectStore>,
    root: &Path,
) -> Result<Option<u32>> {
    let path = level_path(root);
    match object_store.get(&path).await {
        Ok(result) => {
            let bytes = result.bytes().await?;
            let level = std::str::from_utf8(&bytes)
                .ok()
                .and_then(|text| text.trim().parse().ok())
                .ok_or_else(|| GraphError::CorruptValue {
                    key: path.to_string(),
                    reason: "a feature level is one decimal number".to_string(),
                })?;
            Ok(Some(level))
        }
        Err(slatedb::object_store::Error::NotFound { .. }) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Refuses a store recorded at a level newer than this binary.
pub(crate) fn ensure_known_level(root: &Path, level: u32) -> Result<()> {
    if level > MAX_FEATURE_LEVEL {
        return Err(GraphError::UnsupportedFeatureLevel {
            path: root.to_string(),
            level,
            max: MAX_FEATURE_LEVEL,
        });
    }
    Ok(())
}

/// The level a writer opening the store at `root` writes, recorded first if it
/// was not: the stored one, raised to `requested` if that is higher.
/// `has_zstd_data` says whether the store already holds zstd SSTs (asked only
/// for a store that predates levels).
pub(crate) async fn resolve_writer_level<F>(
    object_store: &Arc<dyn ObjectStore>,
    root: &Path,
    requested: Option<u32>,
    has_zstd_data: F,
) -> Result<u32>
where
    F: std::future::Future<Output = Result<Option<bool>>>,
{
    if let Some(requested) = requested {
        if !(FEATURE_LEVEL_UPSTREAM..=MAX_FEATURE_LEVEL).contains(&requested) {
            return Err(GraphError::UnsupportedFeatureLevel {
                path: root.to_string(),
                level: requested,
                max: MAX_FEATURE_LEVEL,
            });
        }
    }
    let stored = read_feature_level(object_store, root).await?;
    if let Some(stored) = stored {
        ensure_known_level(root, stored)?;
    }
    let level = match (stored, requested) {
        (Some(stored), Some(requested)) if requested < stored => {
            return Err(GraphError::UnsupportedFeatureLevel {
                path: format!("{root} (lowering from {stored} is refused)"),
                level: requested,
                max: stored,
            });
        }
        (Some(stored), requested) => requested.unwrap_or(stored).max(stored),
        // A store from before levels: what its data already needs. `None`
        // from the probe is a store with no manifest yet, a new graph.
        (None, requested) => {
            let has_zstd_data = has_zstd_data.await?;
            // Data written without a level may be an upstream binary's, merge
            // operands included: recorded before the level, so a crash between
            // the two leaves the operator on, never off.
            if has_zstd_data.is_some() {
                record_upstream_counters(object_store, root).await?;
            }
            match has_zstd_data {
                None => requested.unwrap_or(MAX_FEATURE_LEVEL),
                Some(true) => requested
                    .unwrap_or(FEATURE_LEVEL_ZSTD)
                    .max(FEATURE_LEVEL_ZSTD),
                Some(false) => requested.unwrap_or(FEATURE_LEVEL_UPSTREAM),
            }
        }
    };
    if stored != Some(level) {
        // Recorded once (create) or raised (overwrite); a writer is the only
        // one that records it, and only one writer holds a store at a time.
        let mode = if stored.is_none() {
            PutMode::Create
        } else {
            PutMode::Overwrite
        };
        let put = object_store
            .put_opts(
                &level_path(root),
                PutPayload::from(format!("{level}\n")),
                PutOptions {
                    mode,
                    ..PutOptions::default()
                },
            )
            .await;
        match put {
            Ok(_) => {}
            // Another writer recorded it first: take what it recorded.
            Err(slatedb::object_store::Error::AlreadyExists { .. }) => {
                let recorded = read_feature_level(object_store, root)
                    .await?
                    .unwrap_or(level);
                ensure_known_level(root, recorded)?;
                return Ok(recorded);
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(level)
}

/// Whether the store at `root` holds zstd SSTs, by its manifest (each SST
/// records its codec); `None` for a store without a manifest, a new graph.
pub(crate) async fn manifest_has_zstd(
    object_store: &Arc<dyn ObjectStore>,
    root: &Path,
) -> Result<Option<bool>> {
    let admin = slatedb::admin::Admin::builder(root.clone(), Arc::clone(object_store)).build();
    let Some(manifest) = admin.read_manifest(None).await? else {
        return Ok(None);
    };
    let zstd = |codec: Option<slatedb::config::CompressionCodec>| {
        matches!(codec, Some(slatedb::config::CompressionCodec::Zstd))
    };
    let mut views = manifest
        .l0()
        .iter()
        .chain(manifest.compacted().iter().flat_map(|run| &run.sst_views))
        .chain(manifest.segments().iter().flat_map(|segment| {
            segment
                .l0()
                .iter()
                .chain(segment.compacted().iter().flat_map(|run| &run.sst_views))
        }));
    Ok(Some(
        views.any(|view| zstd(view.sst.info.compression_codec)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::config::{
        open_graph_db, GraphCacheConfig, GraphDurabilityConfig, GraphStorageMemoryConfig,
    };
    use slatedb::object_store::memory::InMemory;

    /// Writes one key and flushes it to an SST at `level`.
    async fn write_sst(store: &Arc<dyn ObjectStore>, root: &Path, level: u32) {
        let db = open_graph_db(
            root.clone(),
            Arc::clone(store),
            &GraphCacheConfig::default(),
            &GraphStorageMemoryConfig::default(),
            &GraphDurabilityConfig::default(),
            level,
        )
        .await
        .unwrap();
        db.put(b"cell/c/k", b"v").await.unwrap();
        db.flush_with_options(slatedb::config::FlushOptions {
            flush_type: slatedb::config::FlushType::MemTable,
        })
        .await
        .unwrap();
        db.close().await.unwrap();
    }

    async fn resolve(
        store: &Arc<dyn ObjectStore>,
        root: &Path,
        requested: Option<u32>,
    ) -> Result<u32> {
        resolve_writer_level(store, root, requested, manifest_has_zstd(store, root)).await
    }

    #[tokio::test]
    async fn levels_start_newest_rise_on_request_and_never_fall() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let root = Path::from("graph/levels");
        assert_eq!(
            resolve(&store, &root, None).await.unwrap(),
            MAX_FEATURE_LEVEL
        );
        assert_eq!(
            read_feature_level(&store, &root).await.unwrap(),
            Some(MAX_FEATURE_LEVEL)
        );
        write_sst(&store, &root, MAX_FEATURE_LEVEL).await;
        assert_eq!(manifest_has_zstd(&store, &root).await.unwrap(), Some(true));
        // Lowering is refused; the record stays.
        assert!(matches!(
            resolve(&store, &root, Some(FEATURE_LEVEL_UPSTREAM)).await,
            Err(GraphError::UnsupportedFeatureLevel { .. })
        ));
        assert_eq!(
            read_feature_level(&store, &root).await.unwrap(),
            Some(MAX_FEATURE_LEVEL)
        );

        // A graph started at level 1 writes uncompressed SSTs until raised.
        let root = Path::from("graph/upstream");
        assert_eq!(
            resolve(&store, &root, Some(FEATURE_LEVEL_UPSTREAM))
                .await
                .unwrap(),
            1
        );
        write_sst(&store, &root, 1).await;
        assert_eq!(manifest_has_zstd(&store, &root).await.unwrap(), Some(false));
        assert_eq!(resolve(&store, &root, None).await.unwrap(), 1);
        assert_eq!(
            resolve(&store, &root, Some(FEATURE_LEVEL_ZSTD))
                .await
                .unwrap(),
            2
        );
        assert_eq!(read_feature_level(&store, &root).await.unwrap(), Some(2));
    }

    #[tokio::test]
    async fn stores_from_before_levels_get_the_level_their_data_needs() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        // Written by upstream: uncompressed, no record.
        let upstream = Path::from("graph/old-upstream");
        write_sst(&store, &upstream, FEATURE_LEVEL_UPSTREAM).await;
        assert_eq!(
            resolve(&store, &upstream, None).await.unwrap(),
            FEATURE_LEVEL_UPSTREAM
        );
        // Written by this fork before levels: zstd, no record.
        let fork = Path::from("graph/old-fork");
        write_sst(&store, &fork, FEATURE_LEVEL_ZSTD).await;
        assert_eq!(
            resolve(&store, &fork, None).await.unwrap(),
            FEATURE_LEVEL_ZSTD
        );
        // Asking a zstd store for level 1 cannot make its data readable.
        let fork2 = Path::from("graph/old-fork-2");
        write_sst(&store, &fork2, FEATURE_LEVEL_ZSTD).await;
        assert_eq!(
            resolve(&store, &fork2, Some(FEATURE_LEVEL_UPSTREAM))
                .await
                .unwrap(),
            FEATURE_LEVEL_ZSTD
        );
    }

    #[tokio::test]
    async fn a_level_from_a_newer_binary_is_refused_by_writers_and_readers() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let root = Path::from("graph/future");
        write_sst(&store, &root, MAX_FEATURE_LEVEL).await;
        store
            .put(
                &level_path(&root),
                PutPayload::from(format!("{}\n", MAX_FEATURE_LEVEL + 1)),
            )
            .await
            .unwrap();
        assert!(matches!(
            resolve(&store, &root, None).await,
            Err(GraphError::UnsupportedFeatureLevel { level, .. }) if level == MAX_FEATURE_LEVEL + 1
        ));
        let reader = crate::core::config::open_graph_reader(
            root.clone(),
            Arc::clone(&store),
            &GraphCacheConfig::default(),
        )
        .await;
        assert!(matches!(
            reader,
            Err(GraphError::UnsupportedFeatureLevel { level, .. }) if level == MAX_FEATURE_LEVEL + 1
        ));
    }
}
