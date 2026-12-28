use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
#[cfg(feature = "opencypher")]
use std::sync::Arc;

#[cfg(feature = "opencypher")]
use crate::{
    EdgeMetadata, GraphScope, QueryResultSet, RelationshipId, VertexId, VertexPropertyValue,
};
use crate::{GraphCacheMetrics, StorageSequence};

#[cfg(feature = "opencypher")]
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct NativePathResultCacheKey {
    pub(crate) scope: GraphScope,
    pub(crate) cell_id: String,
    pub(crate) procedure: String,
    pub(crate) read_epoch: StorageSequence,
    pub(crate) max_result_bytes: Option<u64>,
}

#[cfg(feature = "opencypher")]
impl NativePathResultCacheKey {
    pub(crate) fn estimated_resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(self.cell_id.capacity())
            .saturating_add(self.procedure.capacity())
    }
}

#[cfg(feature = "opencypher")]
pub(crate) type NativePathResultCacheValue = Arc<QueryResultSet>;
#[cfg(feature = "opencypher")]
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct RelationshipRowsCacheKey {
    pub(crate) cell_id: String,
    pub(crate) edge_type: String,
    pub(crate) src: VertexId,
    pub(crate) dst: VertexId,
    pub(crate) read_epoch: StorageSequence,
}

#[cfg(feature = "opencypher")]
impl RelationshipRowsCacheKey {
    pub(crate) fn new(
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dst: VertexId,
        read_epoch: StorageSequence,
    ) -> Self {
        Self {
            cell_id: cell_id.to_string(),
            edge_type: edge_type.to_string(),
            src,
            dst,
            read_epoch,
        }
    }

    pub(crate) fn estimated_resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(self.cell_id.capacity())
            .saturating_add(self.edge_type.capacity())
    }
}

#[cfg(feature = "opencypher")]
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct SourceRelationshipRowsCacheKey {
    pub(crate) cell_id: String,
    pub(crate) edge_type: String,
    pub(crate) src: VertexId,
    pub(crate) hop_range: Option<(u8, u8)>,
    pub(crate) read_epoch: StorageSequence,
    /// A reachable set stored for a trail-semantics query, only after the
    /// kernel proved every endpoint has exactly one trail; see
    /// `kernel_reach_counts_trails`.
    pub(crate) trails: bool,
}

#[cfg(feature = "opencypher")]
impl SourceRelationshipRowsCacheKey {
    pub(crate) fn new(
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        read_epoch: StorageSequence,
    ) -> Self {
        Self {
            cell_id: cell_id.to_string(),
            edge_type: edge_type.to_string(),
            src,
            hop_range: None,
            read_epoch,
            trails: false,
        }
    }

    pub(crate) fn reachable(
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        hop_range: (u8, u8),
        read_epoch: StorageSequence,
        trails: bool,
    ) -> Self {
        Self {
            cell_id: cell_id.to_string(),
            edge_type: edge_type.to_string(),
            src,
            hop_range: Some(hop_range),
            read_epoch,
            trails,
        }
    }

    pub(crate) fn estimated_resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(self.cell_id.capacity())
            .saturating_add(self.edge_type.capacity())
    }
}

#[cfg(feature = "opencypher")]
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct RelationshipPropertyRowsCacheKey {
    pub(crate) cell_id: String,
    pub(crate) edge_type: String,
    pub(crate) src: VertexId,
    pub(crate) dst: VertexId,
    pub(crate) property: String,
    pub(crate) encoded_value: String,
    pub(crate) read_epoch: StorageSequence,
}

#[cfg(feature = "opencypher")]
impl RelationshipPropertyRowsCacheKey {
    pub(crate) fn new(
        cell_id: &str,
        edge_type: &str,
        src: VertexId,
        dst: VertexId,
        property: &str,
        encoded_value: &str,
        read_epoch: StorageSequence,
    ) -> Self {
        Self {
            cell_id: cell_id.to_string(),
            edge_type: edge_type.to_string(),
            src,
            dst,
            property: property.to_string(),
            encoded_value: encoded_value.to_string(),
            read_epoch,
        }
    }

    pub(crate) fn estimated_resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(self.cell_id.capacity())
            .saturating_add(self.edge_type.capacity())
            .saturating_add(self.property.capacity())
            .saturating_add(self.encoded_value.capacity())
    }
}

#[cfg(feature = "opencypher")]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RelationshipRowsCacheEntry {
    pub(crate) relationship_id: Option<RelationshipId>,
    pub(crate) metadata: EdgeMetadata,
}

#[cfg(feature = "opencypher")]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RelationshipRowsCacheValue {
    pub(crate) rows: Arc<Vec<RelationshipRowsCacheEntry>>,
}

#[cfg(feature = "opencypher")]
impl RelationshipRowsCacheValue {
    pub(crate) fn new(rows: Vec<RelationshipRowsCacheEntry>) -> Self {
        Self {
            rows: Arc::new(rows),
        }
    }

    pub(crate) fn estimated_resident_bytes(&self) -> usize {
        let allocation = std::mem::size_of::<Vec<RelationshipRowsCacheEntry>>()
            .saturating_add(
                self.rows
                    .capacity()
                    .saturating_mul(std::mem::size_of::<RelationshipRowsCacheEntry>()),
            )
            .saturating_add(2 * std::mem::size_of::<usize>());
        self.rows.iter().fold(
            std::mem::size_of::<Self>().saturating_add(allocation),
            |bytes, row| bytes.saturating_add(edge_metadata_heap_bytes(&row.metadata)),
        )
    }
}

#[cfg(feature = "opencypher")]
pub(crate) fn source_relationship_rows_resident_bytes(
    key: &SourceRelationshipRowsCacheKey,
    rows: &Arc<Vec<VertexId>>,
) -> usize {
    key.estimated_resident_bytes()
        .saturating_add(std::mem::size_of::<Arc<Vec<VertexId>>>())
        .saturating_add(2 * std::mem::size_of::<usize>())
        .saturating_add(std::mem::size_of::<Vec<VertexId>>())
        .saturating_add(
            rows.capacity()
                .saturating_mul(std::mem::size_of::<VertexId>()),
        )
}

#[cfg(feature = "opencypher")]
fn edge_metadata_heap_bytes(metadata: &EdgeMetadata) -> usize {
    property_map_heap_bytes(&metadata.properties)
}

/// The heap a property map holds: entries, names and values.
#[cfg(feature = "opencypher")]
pub(crate) fn property_map_heap_bytes(
    properties: &std::collections::BTreeMap<String, VertexPropertyValue>,
) -> usize {
    const BTREE_ENTRY_OVERHEAD_WORDS: usize = 4;
    properties.iter().fold(0, |bytes, (name, value)| {
        let value_heap_bytes = match value {
            VertexPropertyValue::String(value) => value.capacity(),
            VertexPropertyValue::List(values) => {
                values.capacity() * std::mem::size_of::<VertexPropertyValue>()
                    + values
                        .iter()
                        .map(|value| match value {
                            VertexPropertyValue::String(value) => value.capacity(),
                            _ => 0,
                        })
                        .sum::<usize>()
            }
            VertexPropertyValue::Integer(_)
            | VertexPropertyValue::SignedInteger(_)
            | VertexPropertyValue::Bool(_)
            | VertexPropertyValue::Float(_)
            | VertexPropertyValue::Date(_)
            | VertexPropertyValue::DateTime(_)
            | VertexPropertyValue::LocalTime(_)
            | VertexPropertyValue::Time(_)
            | VertexPropertyValue::LocalDateTime(_)
            | VertexPropertyValue::Duration(_) => 0,
        };
        bytes
            .saturating_add(std::mem::size_of::<String>())
            .saturating_add(std::mem::size_of::<VertexPropertyValue>())
            .saturating_add(BTREE_ENTRY_OVERHEAD_WORDS * std::mem::size_of::<usize>())
            .saturating_add(name.capacity())
            .saturating_add(value_heap_bytes)
    })
}

struct CacheEntry<V> {
    value: V,
    tenant: String,
    pinned: bool,
    last_access: u64,
    resident_bytes: usize,
}

pub(crate) struct BoundedGraphCache<K, V> {
    max_entries: usize,
    max_resident_bytes: usize,
    resident_bytes: usize,
    max_entries_per_tenant: Option<usize>,
    clock: u64,
    entries: BTreeMap<K, CacheEntry<V>>,
    /// Every entry by its `last_access` (unique: the clock advances on each
    /// access), so eviction walks from the oldest instead of scanning all.
    by_access: BTreeMap<u64, K>,
    tenant_entries: BTreeMap<String, usize>,
}

impl<K, V> BoundedGraphCache<K, V>
where
    K: Clone + Ord,
    V: Clone,
{
    /// Whether an entry of `resident_bytes` for `tenant` fits without evicting
    /// anything: for an entry that may only take spare room, never displace
    /// another (a topology compiled on read must not push out a published one).
    pub(crate) fn has_room_for(&self, tenant: &str, resident_bytes: usize) -> bool {
        self.entries.len() < self.max_entries
            && self.resident_bytes.saturating_add(resident_bytes) <= self.max_resident_bytes
            && self
                .max_entries_per_tenant
                .is_none_or(|quota| self.tenant_entries.get(tenant).copied().unwrap_or(0) < quota)
    }

    pub(crate) fn max_resident_bytes(&self) -> usize {
        self.max_resident_bytes
    }

    pub(crate) fn new(max_entries: usize, max_entries_per_tenant: Option<usize>) -> Self {
        Self::new_with_byte_limit(max_entries, max_entries_per_tenant, usize::MAX)
    }

    pub(crate) fn new_with_byte_limit(
        max_entries: usize,
        max_entries_per_tenant: Option<usize>,
        max_resident_bytes: usize,
    ) -> Self {
        Self {
            max_entries,
            max_resident_bytes,
            resident_bytes: 0,
            max_entries_per_tenant,
            clock: 0,
            entries: BTreeMap::new(),
            by_access: BTreeMap::new(),
            tenant_entries: BTreeMap::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    pub(crate) fn get(&mut self, key: &K) -> Option<V> {
        self.clock = self.clock.saturating_add(1);
        let entry = self.entries.get_mut(key)?;
        self.by_access.remove(&entry.last_access);
        entry.last_access = self.clock;
        self.by_access.insert(self.clock, key.clone());
        Some(entry.value.clone())
    }

    pub(crate) fn get_latest_by(
        &mut self,
        mut predicate: impl FnMut(&K, &V) -> bool,
        mut score: impl FnMut(&K, &V) -> StorageSequence,
    ) -> Option<V> {
        let key = self
            .entries
            .iter()
            .filter(|(key, entry)| predicate(key, &entry.value))
            .max_by_key(|(key, entry)| score(key, &entry.value))
            .map(|(key, _)| key.clone())?;
        self.get(&key)
    }

    pub(crate) fn insert(
        &mut self,
        key: K,
        value: V,
        tenant: impl Into<String>,
        pinned: bool,
        metrics: &GraphCacheMetrics,
    ) -> Option<V> {
        self.insert_sized(key, value, tenant, pinned, 0, metrics)
    }

    pub(crate) fn insert_sized(
        &mut self,
        key: K,
        value: V,
        tenant: impl Into<String>,
        pinned: bool,
        resident_bytes: usize,
        metrics: &GraphCacheMetrics,
    ) -> Option<V> {
        if self.max_entries == 0 {
            metrics
                .tenant_quota_rejections
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }

        self.clock = self.clock.saturating_add(1);
        let tenant = tenant.into();
        let previous = self.entries.insert(
            key.clone(),
            CacheEntry {
                value,
                tenant: tenant.clone(),
                pinned,
                last_access: self.clock,
                resident_bytes,
            },
        );
        if let Some(previous) = previous {
            self.by_access.remove(&previous.last_access);
            self.resident_bytes = self.resident_bytes.saturating_sub(previous.resident_bytes);
            self.decrement_tenant(&previous.tenant);
        }
        self.by_access.insert(self.clock, key.clone());
        self.resident_bytes = self.resident_bytes.saturating_add(resident_bytes);
        *self.tenant_entries.entry(tenant.clone()).or_default() += 1;
        metrics.insertions.fetch_add(1, Ordering::Relaxed);
        if pinned {
            metrics.pinned_insertions.fetch_add(1, Ordering::Relaxed);
        }

        self.enforce_tenant_quota(&tenant, metrics);
        self.enforce_total_limit(metrics);
        self.get(&key)
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&K, &V) -> bool) {
        let removed: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(key, entry)| (!keep(key, &entry.value)).then_some(key.clone()))
            .collect();
        for key in removed {
            self.remove(&key);
        }
    }

    fn enforce_tenant_quota(&mut self, tenant: &str, metrics: &GraphCacheMetrics) {
        let Some(limit) = self.max_entries_per_tenant else {
            return;
        };
        while self.tenant_entries.get(tenant).copied().unwrap_or(0) > limit {
            if self.evict_one(Some(tenant), false, metrics).is_none()
                && self.evict_one(Some(tenant), true, metrics).is_none()
            {
                metrics
                    .tenant_quota_rejections
                    .fetch_add(1, Ordering::Relaxed);
                break;
            }
        }
    }

    fn enforce_total_limit(&mut self, metrics: &GraphCacheMetrics) {
        while self.entries.len() > self.max_entries || self.resident_bytes > self.max_resident_bytes
        {
            if self.evict_one(None, false, metrics).is_none()
                && self.evict_one(None, true, metrics).is_none()
            {
                break;
            }
        }
    }

    fn evict_one(
        &mut self,
        tenant: Option<&str>,
        allow_pinned: bool,
        metrics: &GraphCacheMetrics,
    ) -> Option<()> {
        // The least recently used entry that may go: the first eligible one
        // from the oldest end, which is almost always the first.
        let key = self
            .by_access
            .values()
            .find(|key| {
                self.entries.get(*key).is_some_and(|entry| {
                    tenant.is_none_or(|tenant| tenant == entry.tenant)
                        && (allow_pinned || !entry.pinned)
                })
            })?
            .clone();
        self.remove(&key);
        metrics.evictions.fetch_add(1, Ordering::Relaxed);
        Some(())
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        let entry = self.entries.remove(key)?;
        self.by_access.remove(&entry.last_access);
        self.resident_bytes = self.resident_bytes.saturating_sub(entry.resident_bytes);
        self.decrement_tenant(&entry.tenant);
        Some(entry.value)
    }

    fn decrement_tenant(&mut self, tenant: &str) {
        if let Some(count) = self.tenant_entries.get_mut(tenant) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.tenant_entries.remove(tenant);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_limit_evicts_lru_entries() {
        let metrics = GraphCacheMetrics::default();
        let mut cache = BoundedGraphCache::new_with_byte_limit(10, None, 100);
        assert_eq!(
            cache.insert_sized(1, "first", "cell", false, 60, &metrics),
            Some("first")
        );
        assert_eq!(
            cache.insert_sized(2, "second", "cell", false, 60, &metrics),
            Some("second")
        );
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.resident_bytes(), 60);
        assert_eq!(cache.get(&1), None);
        assert_eq!(cache.get(&2), Some("second"));
    }

    #[test]
    fn evicts_least_recently_used_but_never_pinned_first() {
        let metrics = GraphCacheMetrics::default();
        let mut cache = BoundedGraphCache::new(3, None);
        cache.insert(1, "a", "t", true, &metrics); // pinned and oldest
        cache.insert(2, "b", "t", false, &metrics);
        cache.insert(3, "c", "t", false, &metrics);
        assert_eq!(cache.get(&2), Some("b")); // 3 is now the oldest unpinned
        cache.insert(4, "d", "t", false, &metrics);
        assert_eq!(cache.get(&3), None);
        assert_eq!(cache.get(&1), Some("a"));
        cache.insert(5, "e", "t", false, &metrics); // 2 is the oldest unpinned now
        assert_eq!(cache.get(&2), None);
        assert_eq!(cache.get(&4), Some("d"));
        assert_eq!(cache.by_access.len(), cache.entries.len());
    }

    #[test]
    fn tenant_quota_evicts_that_tenants_oldest() {
        let metrics = GraphCacheMetrics::default();
        let mut cache = BoundedGraphCache::new(10, Some(1));
        cache.insert(2, "other", "t2", false, &metrics); // oldest overall
        cache.insert(1, "first", "t1", false, &metrics);
        cache.insert(3, "second", "t1", false, &metrics); // t1 over quota
        assert_eq!(cache.get(&1), None);
        assert_eq!(cache.get(&2), Some("other"));
        assert_eq!(cache.get(&3), Some("second"));
        assert_eq!(cache.by_access.len(), cache.entries.len());
    }

    #[test]
    fn oversized_entry_is_not_retained() {
        let metrics = GraphCacheMetrics::default();
        let mut cache = BoundedGraphCache::new_with_byte_limit(10, None, 100);
        assert_eq!(
            cache.insert_sized(1, "oversized", "cell", true, 101, &metrics),
            None
        );
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.resident_bytes(), 0);
    }
}
