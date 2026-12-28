use super::{RelationshipId, StorageSequence, VertexId};

pub fn cell_prefix(cell_id: &str) -> String {
    format!("cell/{cell_id}/")
}

pub fn cell_drop_marker(cell_id: &str) -> String {
    format!("graph/drop/cell/{cell_id}")
}

pub fn cell_drop_pending_marker(cell_id: &str) -> String {
    format!("graph/drop/pending/{cell_id}")
}

pub fn cell_drop_idempotency(cell_id: &str, idempotency_key: &str) -> String {
    format!("graph/drop/idem/{cell_id}/{idempotency_key}")
}

/// The last id a general `CREATE` gave a new node (from `AUTO_VERTEX_ID_BASE`).
#[cfg(feature = "opencypher")]
pub fn last_auto_vertex_id(cell_id: &str) -> String {
    format!("cell/{cell_id}/meta/last_auto_vertex_id")
}

/// Set once a node with an integer `id` was stored apart from the vertex
/// that id names, because another node held it: reads then look up such ids
/// in the `id` property index too.
#[cfg(feature = "opencypher")]
pub fn shared_integer_ids(cell_id: &str) -> String {
    format!("cell/{cell_id}/meta/shared_integer_ids")
}

pub fn last_relationship_id(cell_id: &str) -> String {
    format!("cell/{cell_id}/meta/last_relationship_id")
}

pub fn matrix_dirty_prefix(cell_id: &str) -> String {
    format!("cell/{cell_id}/meta/matrix_dirty/")
}

pub fn matrix_dirty(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("{}{edge_type}", matrix_dirty_prefix(cell_id))
}

pub fn adjacency_generation(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/meta/adjacency_generation/{edge_type}")
}

/// One edge-changelog entry: the sequence is part of the key so entries never
/// overwrite each other, and seq/src/dst zero-padding makes lexicographic
/// order equal commit order. The 1-byte value is the edge's existence *after*
/// the commit (final state, not operation), so last-in-sequence wins.
pub fn xlog_entry(
    cell_id: &str,
    edge_type: &str,
    sequence: StorageSequence,
    src: VertexId,
    dst: VertexId,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/xlog/{edge_type}/{sequence:020}/{src:020}/{dst:020}")
}

pub fn xlog_type_prefix(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/xlog/{edge_type}/")
}

/// Lowest sequence whose xlog entries are still retained for the edge type —
/// the coverage floor an incremental build checks before trusting the range
/// scan. Written by the writer (first entry sets it, GC advances it).
pub fn xlog_low_water(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/meta/xlog_low/{edge_type}")
}

pub fn idempotency(cell_id: &str, operation: &str, idempotency_key: &str) -> String {
    format!("cell/{cell_id}/idem/{operation}/{idempotency_key}")
}

pub fn edge(cell_id: &str, edge_type: &str, src: VertexId, dst: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/edge/{edge_type}/{src:020}/{dst:020}")
}

pub fn out_edge(cell_id: &str, edge_type: &str, src: VertexId, dst: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/e/out/{edge_type}/{src:020}/{dst:020}")
}

pub fn in_edge(cell_id: &str, edge_type: &str, dst: VertexId, src: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/e/in/{edge_type}/{dst:020}/{src:020}")
}

pub fn out_edge_type_prefix(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/e/out/{edge_type}/")
}

pub fn out_edge_cell_prefix(cell_id: &str) -> String {
    format!("cell/{cell_id}/e/out/")
}

pub fn in_edge_type_prefix(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/e/in/{edge_type}/")
}

/// The families `out_prefix`, `out_segment_tombstone_src_prefix` and
/// `out_segment_src_prefix` partition by source.
pub fn out_type_prefixes(cell_id: &str, edge_type: &str) -> [String; 3] {
    let edge_type = crate::codec::name_component(edge_type);
    [
        format!("cell/{cell_id}/e/out/{edge_type}/"),
        format!("cell/{cell_id}/seg/tomb/out/{edge_type}/"),
        format!("cell/{cell_id}/seg/out/{edge_type}/"),
    ]
}

pub fn out_prefix(cell_id: &str, edge_type: &str, src: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/e/out/{edge_type}/{src:020}/")
}

pub fn out_segment(
    cell_id: &str,
    edge_type: &str,
    src: VertexId,
    storage_sequence: StorageSequence,
    segment_id: &str,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/seg/out/{edge_type}/{src:020}/{storage_sequence:020}/{segment_id}")
}

pub fn out_segment_edge_type_prefix(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/seg/out/{edge_type}/")
}

pub fn out_segment_cell_prefix(cell_id: &str) -> String {
    format!("cell/{cell_id}/seg/out/")
}

pub fn out_segment_src_prefix(cell_id: &str, edge_type: &str, src: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/seg/out/{edge_type}/{src:020}/")
}

pub fn out_segment_tombstone(
    cell_id: &str,
    edge_type: &str,
    src: VertexId,
    dst: VertexId,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/seg/tomb/out/{edge_type}/{src:020}/{dst:020}")
}

pub fn out_segment_tombstone_edge_type_prefix(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/seg/tomb/out/{edge_type}/")
}

pub fn out_segment_tombstone_src_prefix(cell_id: &str, edge_type: &str, src: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/seg/tomb/out/{edge_type}/{src:020}/")
}

#[cfg(feature = "opencypher")]
pub fn in_type_prefix(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/e/in/{edge_type}/")
}

pub fn in_prefix(cell_id: &str, edge_type: &str, dst: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/e/in/{edge_type}/{dst:020}/")
}

#[cfg(feature = "opencypher")]
pub fn edge_metadata_type_prefix(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/emeta/{edge_type}/")
}

#[cfg(feature = "opencypher")]
pub fn edge_metadata_source_prefix(cell_id: &str, edge_type: &str, src: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/emeta/{edge_type}/{src:020}/")
}

pub fn edge_metadata(cell_id: &str, edge_type: &str, src: VertexId, dst: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/emeta/{edge_type}/{src:020}/{dst:020}")
}

pub fn relationship(
    cell_id: &str,
    edge_type: &str,
    src: VertexId,
    dst: VertexId,
    relationship_id: RelationshipId,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/rel/{edge_type}/{src:020}/{dst:020}/{relationship_id:020}")
}

pub fn relationship_edge_prefix(
    cell_id: &str,
    edge_type: &str,
    src: VertexId,
    dst: VertexId,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/rel/{edge_type}/{src:020}/{dst:020}/")
}

pub fn relationship_cell_prefix(cell_id: &str) -> String {
    format!("cell/{cell_id}/rel/")
}

#[cfg(feature = "opencypher")]
pub fn relationship_source_prefix(cell_id: &str, edge_type: &str, src: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/rel/{edge_type}/{src:020}/")
}

pub fn relationship_id(cell_id: &str, relationship_id: RelationshipId) -> String {
    format!("cell/{cell_id}/rel_id/{relationship_id:020}")
}

pub fn relationship_count(cell_id: &str, edge_type: &str, src: VertexId, dst: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/rel_count/{edge_type}/{src:020}/{dst:020}")
}

/// How many vertex pairs `edge_type` joins with more than one relationship:
/// maintained by every transaction that changes a `relationship_count`,
/// trusted once `parallel_relationship_counts_ready` exists. At zero, each
/// structural edge of the type is exactly one relationship.
pub fn parallel_relationship_count(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/cnt/rel-parallel/{edge_type}")
}

/// A pair `edge_type` joins with more than one relationship, and how many:
/// written by every transaction that changes the pair's `relationship_count`
/// past one, deleted when it falls back. With few such pairs a counter of
/// structural edges plus their extra relationships is the relationship count.
pub fn parallel_pair(cell_id: &str, edge_type: &str, src: VertexId, dst: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/rel_par/{edge_type}/{src:020}/{dst:020}")
}

#[cfg(feature = "opencypher")]
pub fn parallel_pair_type_prefix(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/rel_par/{edge_type}/")
}

/// The parallel pairs `src` starts, of `edge_type`.
#[cfg(feature = "opencypher")]
pub fn parallel_pair_source_prefix(cell_id: &str, edge_type: &str, src: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/rel_par/{edge_type}/{src:020}/")
}

/// Written when the cell's first relationship record is (every write keeps
/// `parallel_pair` from then on) or by the backfill: from then on the pairs
/// are exact. A cell whose counts were marked before the pairs existed has
/// none until backfilled.
pub fn parallel_pairs_ready(cell_id: &str) -> String {
    format!("cell/{cell_id}/cnt/rel-parallel-pairs-ready")
}

/// Written by the transaction that stores a cell's first relationship
/// record: from then on every write keeps the parallel-relationship counts,
/// so they are exact. A cell with records from before has none.
pub fn parallel_relationship_counts_ready(cell_id: &str) -> String {
    format!("cell/{cell_id}/cnt/rel-parallel-ready")
}

pub fn degree_out_prefix(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/cnt/out/{edge_type}/")
}

pub fn degree_in_prefix(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/cnt/in/{edge_type}/")
}

pub fn degree_out(cell_id: &str, edge_type: &str, src: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/cnt/out/{edge_type}/{src:020}")
}

pub fn degree_in(cell_id: &str, edge_type: &str, dst: VertexId) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/cnt/in/{edge_type}/{dst:020}")
}

#[cfg(feature = "opencypher")]
pub fn vertex_prefix(cell_id: &str) -> String {
    format!("cell/{cell_id}/vertex/")
}

/// Set once every edge's endpoints have vertex records (stores written before
/// edges created them get them from `backfill_vertex_records`).
#[cfg(feature = "opencypher")]
pub fn vertex_records_backfilled(cell_id: &str) -> String {
    format!("cell/{cell_id}/meta/vertex_records_v1")
}

pub fn vertex(cell_id: &str, vertex_id: VertexId) -> String {
    format!("cell/{cell_id}/vertex/{vertex_id:020}")
}

/// How many vertices carry `label`: maintained by every transaction that
/// changes a vertex's labels, trusted once `vertex_label_counts_ready` exists.
pub fn vertex_label_count(cell_id: &str, label: &str) -> String {
    let label = crate::codec::name_component(label);
    format!("cell/{cell_id}/cnt/label/{label}")
}

#[cfg(feature = "opencypher")]
pub fn vertex_label_count_prefix(cell_id: &str) -> String {
    format!("cell/{cell_id}/cnt/label/")
}

/// Written once the label counts have been backfilled from the label index.
#[cfg(feature = "opencypher")]
pub fn vertex_label_counts_ready(cell_id: &str) -> String {
    format!("cell/{cell_id}/cnt/label-ready")
}

#[cfg(feature = "opencypher")]
pub fn vertex_label_cell_prefix(cell_id: &str) -> String {
    format!("cell/{cell_id}/vlabel/")
}

pub fn vertex_label(cell_id: &str, label: &str, vertex_id: VertexId) -> String {
    let label = crate::codec::name_component(label);
    format!("cell/{cell_id}/vlabel/{label}/{vertex_id:020}")
}

#[cfg(feature = "opencypher")]
pub fn vertex_label_prefix(cell_id: &str, label: &str) -> String {
    let label = crate::codec::name_component(label);
    format!("cell/{cell_id}/vlabel/{label}/")
}

pub fn vertex_property_index(
    cell_id: &str,
    property: &str,
    encoded_value: &str,
    vertex_id: VertexId,
) -> String {
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/vprop_idx/{property}/{encoded_value}/{vertex_id:020}")
}

#[cfg(feature = "opencypher")]
pub fn vertex_property_index_prefix(cell_id: &str, property: &str, encoded_value: &str) -> String {
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/vprop_idx/{property}/{encoded_value}/")
}

#[cfg(feature = "opencypher")]
pub fn vertex_property_index_property_prefix(cell_id: &str, property: &str) -> String {
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/vprop_idx/{property}/")
}

pub fn edge_property_index(
    cell_id: &str,
    edge_type: &str,
    property: &str,
    encoded_value: &str,
    src: VertexId,
    dst: VertexId,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/eprop_idx/{edge_type}/{property}/{encoded_value}/{src:020}/{dst:020}")
}

pub fn relationship_property_index(
    cell_id: &str,
    edge_type: &str,
    property: &str,
    encoded_value: &str,
    src: VertexId,
    dst: VertexId,
    relationship_id: RelationshipId,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    let property = crate::codec::name_component(property);
    format!(
        "cell/{cell_id}/rprop_idx/{edge_type}/{property}/{encoded_value}/{src:020}/{dst:020}/{relationship_id:020}"
    )
}

#[cfg(feature = "opencypher")]
pub fn relationship_property_index_prefix(
    cell_id: &str,
    edge_type: &str,
    property: &str,
    encoded_value: &str,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/rprop_idx/{edge_type}/{property}/{encoded_value}/")
}

#[cfg(feature = "opencypher")]
pub fn relationship_property_index_edge_prefix(
    cell_id: &str,
    edge_type: &str,
    property: &str,
    encoded_value: &str,
    src: VertexId,
    dst: VertexId,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/rprop_idx/{edge_type}/{property}/{encoded_value}/{src:020}/{dst:020}/")
}

#[cfg(feature = "opencypher")]
pub fn edge_property_index_prefix(
    cell_id: &str,
    edge_type: &str,
    property: &str,
    encoded_value: &str,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/eprop_idx/{edge_type}/{property}/{encoded_value}/")
}

#[cfg(feature = "opencypher")]
pub fn edge_property_index_property_prefix(
    cell_id: &str,
    edge_type: &str,
    property: &str,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/eprop_idx/{edge_type}/{property}/")
}

#[cfg(feature = "opencypher")]
pub fn query_stats_edge_type(cell_id: &str, edge_type: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    format!("cell/{cell_id}/qstats/edge_type/{edge_type}")
}

#[cfg(feature = "opencypher")]
pub fn query_stats_vertex_label(cell_id: &str, label: &str) -> String {
    let label = crate::codec::name_component(label);
    format!("cell/{cell_id}/qstats/vlabel/{label}")
}

#[cfg(feature = "opencypher")]
pub fn query_stats_vertex_property(cell_id: &str, property: &str, encoded_value: &str) -> String {
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/qstats/vprop/{property}/{encoded_value}")
}

#[cfg(feature = "opencypher")]
pub fn query_stats_vertex_property_prefix(cell_id: &str, property: &str) -> String {
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/qstats/vprop/{property}/")
}

#[cfg(feature = "opencypher")]
pub fn query_stats_edge_property(
    cell_id: &str,
    edge_type: &str,
    property: &str,
    encoded_value: &str,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/qstats/eprop/{edge_type}/{property}/{encoded_value}")
}

#[cfg(feature = "opencypher")]
pub fn query_stats_edge_property_prefix(cell_id: &str, edge_type: &str, property: &str) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/qstats/eprop/{edge_type}/{property}/")
}

#[cfg(feature = "opencypher")]
pub fn query_stats_vertex_property_histogram(cell_id: &str, property: &str) -> String {
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/qstats/vprop_hist/{property}")
}

#[cfg(feature = "opencypher")]
pub fn query_stats_edge_property_histogram(
    cell_id: &str,
    edge_type: &str,
    property: &str,
) -> String {
    let edge_type = crate::codec::name_component(edge_type);
    let property = crate::codec::name_component(property);
    format!("cell/{cell_id}/qstats/eprop_hist/{edge_type}/{property}")
}

#[cfg(feature = "opencypher")]
pub fn query_stats_record_key(count_key: &str) -> String {
    format!("{count_key}/record")
}

/// An index or constraint a client declared, by name.
#[cfg(feature = "opencypher")]
pub fn schema_rule(cell_id: &str, name: &str) -> String {
    format!(
        "{}{}",
        schema_rule_prefix(cell_id),
        crate::codec::name_component(name)
    )
}

#[cfg(feature = "opencypher")]
pub fn schema_rule_prefix(cell_id: &str) -> String {
    format!("cell/{cell_id}/schema/rule/")
}

/// A default lookup index that was dropped.
#[cfg(feature = "opencypher")]
pub fn schema_dropped_default(cell_id: &str, name: &str) -> String {
    format!("cell/{cell_id}/schema/dropped/{name}")
}

/// Written by the first uniqueness constraint of a store and never removed:
/// a writer that opens a store without it skips every uniqueness check
/// (`core::state::UNIQUE_RULES_MAY_EXIST`).
pub fn schema_unique_marker() -> &'static str {
    "graph/schema/unique_present"
}

/// Every uniqueness constraint of the cell in one record, absent when there
/// is none: what each vertex write reads (one point read, not a scan).
#[cfg(feature = "opencypher")]
pub fn schema_unique_rules(cell_id: &str) -> String {
    format!("cell/{cell_id}/schema/unique")
}

/// The last id a schema rule took.
#[cfg(feature = "opencypher")]
pub fn schema_last_id(cell_id: &str) -> String {
    format!("cell/{cell_id}/schema/last_id")
}
