use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::{CStr, CString};
use std::ptr::null_mut;

use libcypher_parser_sys as sys;

use crate::core::temporal;
use crate::query::cypher_convert;
use crate::query::fdlibm;
use crate::{
    validate_component, EdgeMetadata, GraphError, QueryColumn, QueryFloat, QueryParameterValue,
    QueryRow, QueryValue, QueryWindow, Result, VertexId, VertexMetadata, VertexPropertyValue,
};

type AstNode = sys::cypher_astnode_t;

const PARSED_CYPHER_THREAD_CACHE_CAPACITY: usize = 32;
const MAX_TOP_LEVEL_UNION_ARMS: usize = 256;
#[cfg(feature = "client-api")]
const UPDATE_IF_NEWER_MARKER: &str = "__hydradb_update_if_newer_by";
#[cfg(feature = "client-api")]
const CREATE_ONLY_MARKER_PREFIX: &str = "__hydradb_create_only_";
/// Prefix of the bindings lowering gives anonymous nodes that carry labels or
/// properties. A query cannot contain NUL (`ParsedCypher::parse` rejects it),
/// so no user variable collides with one.
pub(crate) const HIDDEN_BINDING_PREFIX: &str = "\0anonymous:";

thread_local! {
    static PARSED_CYPHER_THREAD_CACHE: RefCell<ParsedCypherThreadCache> =
        RefCell::new(ParsedCypherThreadCache::default());
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedRowQuery {
    pub patterns: Vec<RowPattern>,
    pub pattern_groups: Vec<RowMatchGroup>,
    pub union_arms: Vec<ParsedRowQuery>,
    pub union_all: bool,
    pub predicate: Option<RowPredicate>,
    pub projections: Vec<RowProjection>,
    pub order_by: Vec<RowSort>,
    pub window: QueryWindow,
    pub columns: Vec<QueryColumn>,
    pub distinct: bool,
    /// Projecting `WITH` clauses, applied in order to the matched rows before
    /// `RETURN`. A `WITH` that only passes every binding through is not one.
    pub with_stages: Vec<RowWithStage>,
}

/// A `WITH` that projects: its items become the only variables in scope.
/// Cypher applies DISTINCT, ORDER BY, SKIP and LIMIT, and then WHERE.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowWithStage {
    pub projections: Vec<RowProjection>,
    pub columns: Vec<QueryColumn>,
    pub distinct: bool,
    pub order_by: Vec<RowSort>,
    pub window: QueryWindow,
    pub predicate: Option<RowPredicate>,
    /// `UNWIND list AS name` clauses after this `WITH`, in order, applied to
    /// the rows it passes on before `then_match`.
    pub unwind: Vec<(RowExpression, String)>,
    /// MATCH clauses after this `WITH` (and before the next), each matched
    /// from the rows it passes on.
    pub then_match: Vec<RowMatchGroup>,
    /// A `CALL { … }` subquery, run per row after `unwind` and before
    /// `then_match` (Neo4j's Apply).
    pub call: Option<Box<RowSubquery>>,
}

/// `CALL { … }`: for each row, the inner query run from that row (its
/// imported variables bound); the row joined with each row it returns, or
/// dropped when it returns none (kept with nulls under `OPTIONAL CALL`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowSubquery {
    /// Each `UNION` arm's stages, run from the row; the last is its RETURN,
    /// lowered as a `WITH` so nodes and relationships stay bound.
    pub arms: Vec<Vec<RowWithStage>>,
    pub union_all: bool,
    /// The columns the subquery returns, bound into the row.
    pub outputs: Vec<String>,
    /// The variables the inner query reads from the row: equal imports give
    /// equal answers, so each distinct import is run once.
    pub imports: Vec<String>,
    pub optional: bool,
    /// What the subquery answers per row.
    pub value: SubqueryValue,
}

/// `CALL { }` (its rows, joined with the outer row), `EXISTS { }` (whether
/// it returns a row), `COUNT { }` (how many) or `COLLECT { }` (its one
/// column, as a list).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubqueryValue {
    Rows,
    Exists,
    Count,
    Collect,
}

/// The procedure names `cypher_rewrite` gives a `CALL { … }` subquery:
/// `CALL __hydradb_subquery('<inner query>', <mode>, x, y) YIELD a, b`, where
/// mode 1 imports the variables listed, 2 every one.
pub(crate) const SUBQUERY_PROCEDURE: &str = "__hydradb_subquery";
pub(crate) const OPTIONAL_SUBQUERY_PROCEDURE: &str = "__hydradb_optional_subquery";

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedMutationQuery {
    pub patterns: Vec<RowPattern>,
    pub predicate: Option<RowPredicate>,
    pub actions: Vec<RowMutationAction>,
    /// `WITH`/`RETURN` after the writes (`MATCH … SET … RETURN n`): run over
    /// the matched rows once the writes commit, reading what they wrote.
    pub tail: Option<Box<ParsedRowQuery>>,
    /// The rows the writes apply to, when the reading part is more than
    /// required MATCHes (`OPTIONAL MATCH`, `WITH`, `UNWIND`); `patterns` and
    /// `predicate` are then empty.
    pub source: Option<Box<ParsedRowQuery>>,
}

#[cfg(feature = "client-api")]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ParsedUnwindBatch {
    pub(crate) parameter: String,
    pub(crate) kind: ParsedUnwindBatchKind,
}

#[cfg(feature = "client-api")]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ParsedUnwindBatchKind {
    OutNeighbors {
        edge_type: String,
        source_field: String,
        source_column: QueryColumn,
        destination_column: QueryColumn,
    },
    CreateEdgesBetweenLabeledVertices {
        edge_type: String,
        source_field: String,
        destination_field: String,
        source_label: String,
        destination_label: String,
    },
    DeleteEdges {
        edge_type: String,
        source_field: String,
        destination_field: String,
    },
    DeleteVertices {
        vertex_field: String,
        detach: bool,
    },
    DeleteRelationshipsByProperty {
        edge_type: String,
        property: String,
        value_field: String,
    },
    UpsertVertices {
        label: String,
        vertex_field: String,
        property_fields: BTreeMap<String, String>,
        update_if_newer_by: Option<String>,
        create_only_properties: BTreeSet<String>,
    },
    CreateRelationshipsBetweenLabeledVertices {
        edge_type: String,
        source_field: String,
        destination_field: String,
        relationship_id_field: String,
        property_fields: BTreeMap<String, String>,
        source_label: String,
        destination_label: String,
    },
    MergeRelationshipsBetweenLabeledVertices {
        edge_type: String,
        source_field: String,
        destination_field: String,
        relationship_id_field: String,
        property_fields: BTreeMap<String, String>,
        source_label: String,
        destination_label: String,
        update_if_newer_by: Option<String>,
        create_only_properties: BTreeSet<String>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OpenCypherQueryAccess {
    Read,
    Write,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowPattern {
    Node(RowNodePattern),
    Edge(RowEdgePattern),
    /// `-[:A|B]->`, `-[r]->` or `-[:T]-`: one relationship of any of several
    /// types or either direction, matched as the union of its concrete edges.
    EdgeAlternatives(RowEdgeAlternatives),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowEdgeAlternatives {
    /// The pattern with its endpoints as written; `edge_type` is unused.
    pub edge: RowEdgePattern,
    /// The types it matches; `None` is every type, which only the stored graph
    /// can list, so the query resolves it when it runs.
    pub edge_types: Option<Vec<String>>,
    pub undirected: bool,
}

impl RowEdgeAlternatives {
    /// One directed edge per type and direction. A self-loop matches an
    /// undirected pattern once, so the reversed half skips self-loops.
    pub fn expand(&self) -> Option<Vec<RowEdgePattern>> {
        let types = self.edge_types.as_ref()?;
        let mut edges = Vec::with_capacity(types.len() * (1 + usize::from(self.undirected)));
        for edge_type in types {
            let forward = RowEdgePattern {
                edge_type: edge_type.clone(),
                ..self.edge.clone()
            };
            if self.undirected {
                let mut reversed = forward.clone();
                std::mem::swap(&mut reversed.src, &mut reversed.dst);
                reversed.skip_self_loops = true;
                edges.push(forward);
                edges.push(reversed);
            } else {
                edges.push(forward);
            }
        }
        Some(edges)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowMatchGroup {
    pub patterns: Vec<RowPattern>,
    pub predicate: Option<RowPredicate>,
    pub optional: bool,
    /// `p = shortestPath((a)-[:T*]-(b))` parts of the clause, found after its
    /// patterns bind both ends and before its WHERE.
    pub shortest_paths: Vec<RowShortestPath>,
    /// `p = (a)-[r]->(b)` parts of the clause, bound from its own matches.
    pub named_paths: Vec<RowNamedPath>,
}

impl RowMatchGroup {
    /// Whether the clause binds a path variable, which only the general
    /// pipeline evaluates: the fast paths read a clause's patterns alone.
    pub fn binds_paths(&self) -> bool {
        !self.shortest_paths.is_empty() || !self.named_paths.is_empty()
    }
}

/// `p = (a)-[r]->(b)`: a fixed-length path variable. Its value is the
/// clause's own bindings in path order, so it needs no search; anonymous
/// parts of the path are matched under hidden names (`PATH_PART_PREFIX`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowNamedPath {
    pub binding: String,
    pub nodes: Vec<String>,
    pub relationships: Vec<String>,
}

/// The hidden name a named path gives an anonymous node or relationship.
pub const PATH_PART_PREFIX: &str = "\0path-part:";

/// One `shortestPath(...)`: a shortest path between the two vertices its
/// endpoints bind, bound to `binding` as a path value. Its endpoints are also
/// node patterns of the clause, so they are matched like any other node.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowShortestPath {
    pub binding: Option<String>,
    /// Endpoints, types (`None` is every type), direction and hop range.
    pub edge: RowEdgeAlternatives,
    /// Written right to left (`(a)<-[:T*]-(b)`): the path starts at `edge.dst`.
    pub reversed: bool,
    /// `allShortestPaths(...)`: every shortest path, a row each (parallel
    /// relationships make distinct paths), not one.
    pub all: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowEdgePattern {
    pub binding: Option<String>,
    pub edge_type: String,
    pub src: RowNodePattern,
    pub dst: RowNodePattern,
    pub properties: BTreeMap<String, VertexPropertyValue>,
    pub hop_range: Option<(u8, u8)>,
    /// The reversed half of an undirected pattern, which leaves self-loops to
    /// the forward half.
    pub skip_self_loops: bool,
    /// A variable-length pattern matched once per reachable endpoint (GQL's
    /// ANY), where the query proves row multiplicity cannot change its result;
    /// otherwise once per trail, as Cypher defines it. Set by
    /// `mark_variable_length_semantics`; true outside MATCH clauses (pattern
    /// predicates ask only whether a match exists).
    pub distinct_endpoints: bool,
    /// Another relationship pattern of the same MATCH may bind the same
    /// relationship, so this one's identity is needed for Cypher's
    /// uniqueness even when nothing reads it: its relationship records are
    /// read rather than skipped, so both carry the same relationship id. Set
    /// by `mark_relationship_identities`.
    pub identity_needed: bool,
    /// Written right to left, `(a)<-[r]-(b)`: `src` is the right-hand node.
    /// A variable-length binding lists its relationships in the order they
    /// are written, so it is the reverse of the `src`-to-`dst` walk.
    pub reversed: bool,
    /// Pattern properties whose value the rows carry (`-[r {k: row.k}]->`),
    /// matched per distinct value as a constant property (an index seek, and
    /// per hop on a variable-length pattern); the clause's WHERE still checks
    /// each (`lower_row_edge_path_segment_deferring`).
    pub join_on: Vec<RowJoinKey>,
}

/// A WHERE conjunct on one of a node's properties that an index can answer
/// without being an exact pattern constraint. The WHERE keeps the conjunct;
/// a seek only narrows the candidates the planner starts from.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowPropertySeek {
    /// `n.p IN [v, ...]`, every value a literal.
    In {
        property: String,
        values: Vec<VertexPropertyValue>,
    },
    /// `n.p < v` and friends for a numeric or temporal `v`: one bound per
    /// conjunct.
    Range {
        property: String,
        bound: RowRangeBound,
    },
}

impl RowPropertySeek {
    pub fn property(&self) -> &str {
        match self {
            Self::In { property, .. } | Self::Range { property, .. } => property,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowRangeBound {
    pub value: VertexPropertyValue,
    /// `>`/`>=` bound from below, `<`/`<=` from above.
    pub lower: bool,
    pub inclusive: bool,
}

/// The `RowJoinKey::property` of `id(n) = …`: the vertex id, not a property.
pub(crate) const INTERNAL_ID_KEY: &str = "\0id";

/// The key `.*` stands at in a lowered map projection: no property name can
/// hold a NUL.
const MAP_PROJECTION_ALL: &str = "\0*";

/// `WHERE x.p = y.q` between two patterns of one MATCH, seen from `y`:
/// `y.property` must equal `other.other_property`. Lets a join that shares
/// no binding hash on the value instead of building the cross product.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowJoinKey {
    pub property: String,
    /// Empty when `other` is a value (a WITH/UNWIND variable), not a node.
    pub other: String,
    pub other_property: String,
    /// The other side computed from the row (`b.id = i + 1`), when it is not
    /// one variable or property: `other` and `other_property` are then empty,
    /// and the key applies only when every row carries what it reads.
    pub expression: Option<RowExpression>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowNodePattern {
    pub binding: Option<String>,
    pub id: Option<VertexId>,
    pub labels: BTreeSet<String>,
    pub properties: BTreeMap<String, VertexPropertyValue>,
    /// Whether the query reads this node's labels or properties beyond its
    /// own pattern (a projection, sort, predicate or whole-node value). A
    /// read query clears it otherwise. The executor still loads them to check
    /// the pattern's own labels and properties, unless its access path has
    /// already proven them (a label scan of the only label, say).
    pub hydrate: bool,
    /// Set with `hydrate` when the query reads only the node's `id`: a vertex
    /// whose id is the integer a client named answers it without its
    /// metadata, so only nodes created without one (text ids, from 2^62)
    /// are loaded.
    pub hydrate_ids_only: bool,
    /// Index seeks from the WHERE that cannot be pattern properties (`IN`,
    /// numeric ranges); see `RowPropertySeek`.
    pub seeks: Vec<RowPropertySeek>,
    /// Equalities with other patterns' properties; see `RowJoinKey`.
    pub join_on: Vec<RowJoinKey>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowProjection {
    NodeId {
        binding: String,
    },
    Property {
        binding: String,
        property: String,
    },
    CountAll,
    Aggregate {
        function: RowAggregateFunction,
        expression: RowExpression,
    },
    /// A bare variable: the whole node or relationship it binds.
    Variable {
        binding: String,
    },
    /// A function, arithmetic or literal: `toLower(n.name)`, `a.x + 1`.
    Expression {
        expression: RowExpression,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowAggregateFunction {
    Count,
    CountDistinct,
    Sum,
    Avg,
    Min,
    Max,
    Collect,
    CollectDistinct,
    /// Sample standard deviation (n - 1).
    StDev,
    /// Population standard deviation (n).
    StDevP,
    /// `percentileDisc(value, p)` / `percentileCont(value, p)`, with or
    /// without DISTINCT: the aggregate's expression is the list `[value, p]`.
    PercentileDisc,
    PercentileCont,
    PercentileDiscDistinct,
    PercentileContDistinct,
    /// `sum(DISTINCT x)`, `avg(DISTINCT x)`, `stDev(DISTINCT x)`,
    /// `stDevP(DISTINCT x)`: the plain aggregate over each equivalence class
    /// once. (`min` / `max` of DISTINCT values are the plain ones.)
    SumDistinct,
    AvgDistinct,
    StDevDistinct,
    StDevPDistinct,
}

/// Ids a general `CREATE` gives new nodes start here; a client cannot name an
/// id at or above it on a write, so the two can never collide. `n.id` of such
/// a node reads as null: the node has no `id` property, as in Neo4j.
pub(crate) const AUTO_VERTEX_ID_BASE: VertexId = 1 << 62;

/// The vertex an integer `id` names: itself, while the cell's integer ids
/// are pinned (`INTEGER_IDS_PINNED`) and it is below the automatic range.
/// From 2^62 up an `id` is only ever a stored property (`NodeIdentities::claim`
/// gives such a node an automatic vertex): read as vertex N, `{id: N}` found
/// whichever node was created without an id as N.
/// The nodes and relationships a statement deleted, for the clauses after its
/// DELETE (`DELETED_IN_STATEMENT`): a relationship as its type, ends and id.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct DeletedEntities {
    pub(crate) vertices: BTreeSet<VertexId>,
    pub(crate) relationships: BTreeSet<(String, VertexId, VertexId, Option<u64>)>,
}

tokio::task_local! {
    /// Set while a write's RETURN runs: reading a property or the labels of
    /// what it deleted is an error, as in Neo4j, while the entity itself, its
    /// id, type, `keys()` and `properties()` read as empty.
    pub(crate) static DELETED_IN_STATEMENT: DeletedEntities;
}

pub(crate) fn deleted_vertex(id: VertexId) -> bool {
    DELETED_IN_STATEMENT
        .try_with(|deleted| deleted.vertices.contains(&id))
        .unwrap_or(false)
}

pub(crate) fn deleted_relationship(
    edge_type: &str,
    src: VertexId,
    dst: VertexId,
    id: Option<u64>,
) -> bool {
    DELETED_IN_STATEMENT
        .try_with(|deleted| {
            deleted
                .relationships
                .contains(&(edge_type.to_string(), src, dst, id))
        })
        .unwrap_or(false)
}

pub(crate) fn pinned_vertex_id(id: VertexId) -> Option<VertexId> {
    (id < AUTO_VERTEX_ID_BASE && integer_ids_pinned()).then_some(id)
}

/// A node slot of a `CreateGraphPlan`, resolved to a vertex when it commits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CreateNodeRef {
    /// A vertex the statement already holds (a MATCH bound it): written as
    /// it is, its slot metadata merged in.
    Bound(VertexId),
    /// A `MERGE`d node: the one node with the slot's `id`, labels and
    /// properties, else created as `New` (several matching are refused).
    Merged,
    /// A new node. One whose metadata holds an integer `id` N is the vertex
    /// N while no node holds it, else a vertex from the automatic range
    /// storing `id: N` (`id` is a property, as in Neo4j: `CREATE` always
    /// makes a node).
    New,
}

/// Everything one `CREATE` writes, committed in one transaction: each node
/// once (variables reused across its paths share one), then every
/// relationship between them.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CreateGraphPlan {
    pub nodes: Vec<(CreateNodeRef, VertexMetadata)>,
    /// A merged node's `ON CREATE` and `ON MATCH` metadata, by `nodes`
    /// slot: added when the write creates it, or when it already exists.
    pub conditional: BTreeMap<usize, (VertexMetadata, VertexMetadata)>,
    pub edges: Vec<CreateGraphEdge>,
    /// Each node variable and the `nodes` slot it names: what a following
    /// `WITH` (a write segment, `split_write_segments`) carries on.
    pub bindings: BTreeMap<String, usize>,
    /// Set only where it is known that nothing reads the rows this write
    /// produces (no tail, no following write segment): a MERGE matching
    /// several nodes is then fully described by updating each one (one row
    /// per match). Unset, such a MERGE is refused rather than answered with
    /// one row where Cypher gives several.
    pub rows_unread: bool,
    /// Property writes the templates no longer show: a SET folded over a
    /// property the CREATE already gave (`fold_pipeline_set`), counted as
    /// Neo4j counts each write.
    pub extra_properties_set: u64,
}

/// `UNWIND … CREATE … [WITH/RETURN …]`: the rows the UNWINDs produce, the
/// CREATE instantiated once per row (property values evaluated against it),
/// all committed in one transaction, then the remaining clauses over the
/// rows with the created nodes and relationships bound — Neo4j's
/// row-at-a-time update operators behind an Eager barrier.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WritePipeline {
    pub unwinds: Vec<(RowExpression, String)>,
    pub nodes: Vec<TemplateNode>,
    pub edges: Vec<TemplateEdge>,
    pub tail: Option<Box<ParsedRowQuery>>,
    /// `MATCH … CREATE …` of new nodes: the reads whose rows the CREATE runs
    /// once for (instead of one empty row), and the node variables they
    /// bind, which the CREATE writes as those vertices (`TemplateNode::bound`).
    pub source: Option<Box<ParsedRowQuery>>,
    pub bound: BTreeSet<String>,
    /// Per row: SETs folded over a property a template already had, which
    /// replaced it (`CreateGraphPlan::extra_properties_set`).
    pub overwritten_properties: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TemplateNode {
    pub binding: Option<String>,
    pub labels: BTreeSet<String>,
    pub properties: Vec<(String, RowExpression)>,
    /// A `MERGE`'s `ON CREATE SET` and `ON MATCH SET` on this node.
    pub on_create: TemplateSet,
    pub on_match: TemplateSet,
    /// A variable the pipeline's reads bound (`WritePipeline::source`): the
    /// row's vertex, written as it is.
    pub bound: bool,
    /// From a `MERGE`: matched by its `id`, labels and properties, created
    /// only when no node has them.
    pub merge: bool,
}

/// Labels and per-row property values a `MERGE` action sets.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TemplateSet {
    pub labels: BTreeSet<String>,
    pub properties: Vec<(String, RowExpression)>,
}

impl TemplateSet {
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty() && self.properties.is_empty()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TemplateEdge {
    pub binding: Option<String>,
    pub edge_type: String,
    pub src: usize,
    pub dst: usize,
    pub properties: Vec<(String, RowExpression)>,
    /// From `MERGE`: written only when no relationship of the type joins
    /// the two nodes yet.
    pub merge: bool,
    /// For a `MERGE`: whether each end (source, destination) is a node the
    /// pattern introduces, matched with it as a whole, rather than one bound
    /// before it (`MERGE (a {id: 1}) MERGE (a)-[:T]->(b {id: 2})`: `b` only).
    pub introduced: [bool; 2],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CreateGraphEdge {
    /// The relationship's variable, bound in the rows a following clause reads.
    pub binding: Option<String>,
    pub edge_type: String,
    /// `nodes` slots.
    pub src: usize,
    pub dst: usize,
    /// A `SET` after a `MERGE`: written on the relationship whether the
    /// MERGE created it or matched it, never part of what it matches.
    pub set: EdgeMetadata,
    pub metadata: EdgeMetadata,
    /// See `TemplateEdge::merge`.
    pub merge: bool,
    /// See `TemplateEdge::introduced`.
    pub introduced: [bool; 2],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowMutationAction {
    /// A `CREATE` the per-edge actions cannot express: anonymous nodes,
    /// multi-hop paths, variables shared across paths, nodes mixed with
    /// relationships.
    CreateGraph(CreateGraphPlan),
    /// Writes inside the row pipeline; see [`WritePipeline`].
    WritePipeline(Box<WritePipeline>),
    DeleteBinding {
        binding: String,
        detach: bool,
    },
    DeleteRelationship {
        binding: String,
        detach: bool,
    },
    SetProperty {
        binding: String,
        property: String,
        value: VertexPropertyValue,
    },
    /// `SET x.p = <expression>` read from the row (`n.version + 1`): evaluated
    /// per row against the values earlier rows of the same write left, so two
    /// rows binding one node each see the other's update, as in Cypher. A
    /// null result removes the property.
    SetPropertyExpression {
        binding: String,
        property: String,
        expression: RowExpression,
    },
    /// SET items Neo4j applies as one step, every value evaluated before any
    /// is applied: a run of consecutive `x.p = …` items on one variable, or
    /// one `x += {…}` / `x = {…}` item (`SET n.v = n.v * 2, n.w = n.v` sets
    /// `w` to the old `v`). Lowered only where applying the items one by one
    /// could differ: a value after the first item reads node or relationship
    /// data. The template paths, which evaluate every value before writing,
    /// take its items as they are (`set_items_in_order`).
    SetRun(Vec<RowMutationAction>),
    SetLabels {
        binding: String,
        labels: BTreeSet<String>,
    },
    RemoveProperty {
        binding: String,
        property: String,
    },
    RemoveLabels {
        binding: String,
        labels: BTreeSet<String>,
    },
    /// `SET n = {…}`: every property removed before the map's are set. A node
    /// whose integer `id` is its identity keeps that `id`, so the executor
    /// refuses it, as `SET n.id` is refused, unless the map gives that `id`
    /// again (`keeps_id`, checked by its `KeepNodeId`).
    ClearProperties {
        binding: String,
        keeps_id: bool,
    },
    /// `SET n.id = v` / an `id: v` entry of `SET n += {…}` or `SET n = {…}`:
    /// the integer `id` that is the node's identity can only be given again,
    /// so the executor checks `v` equals it and writes nothing; any other
    /// value, a relationship's `id` or a node without an integer id is
    /// refused, as `SET cannot update node id` was for every one before.
    KeepNodeId {
        binding: String,
        expression: RowExpression,
    },
    /// `DELETE <expression>` other than a variable (`DELETE friends[0]`,
    /// `DETACH DELETE m.key`): each row's value, a node, relationship or
    /// path (all of its nodes and relationships), deleted as DELETE of a
    /// variable bound to it would be; null deletes nothing.
    DeleteExpression {
        expression: RowExpression,
        detach: bool,
    },
    /// `SET x = <expression>` (`replace`) or `SET x += <expression>` where
    /// the expression is not a literal map or a map parameter: a map, node or
    /// relationship, evaluated per row, whose entries apply as a literal
    /// map's would (`SET r = a` copies `a`'s properties).
    SetPropertiesFrom {
        binding: String,
        expression: RowExpression,
        replace: bool,
    },
    /// `MERGE (n:L {k: v})` of a lone node without an `id`: matched by its
    /// labels and properties, created when none matches.
    MergeVertex {
        /// The merged node's variable, which a following RETURN reads.
        binding: Option<String>,
        metadata: VertexMetadata,
        /// `ON CREATE SET` and `ON MATCH SET` (and any `SET` after the MERGE):
        /// applied when the vertex is created, or already existed.
        on_create: VertexMetadata,
        on_match: VertexMetadata,
    },
    /// `MATCH ... CREATE|MERGE (a)-[:T]->(b)`: a relationship between two
    /// matched nodes, per matched row. `merge` writes only when none exists.
    ConnectBound {
        edge_type: String,
        src: String,
        dst: String,
        edge_metadata: EdgeMetadata,
        merge: bool,
        /// `MERGE (a)-[:T]-(b)`: a relationship either way matches (a row
        /// per one); with none, `src` → `dst` is created (left to right).
        undirected: bool,
        /// The relationship's variable, bound in the rows a tail reads.
        binding: Option<String>,
        /// Properties whose values come from the row (`{id: f.id}`), added
        /// to `edge_metadata` per row.
        row_properties: Vec<(String, RowExpression)>,
    },
    /// `MATCH … MERGE … ON CREATE SET … ON MATCH SET …`: right after the
    /// merge, the `SET` items run on the rows whose pattern it created, or on
    /// those it matched. The merge before it marks each row (`MERGE_CREATED`
    /// in the executor); a row matching what an earlier row created is
    /// matched, as in Neo4j.
    MergeActions {
        on_create: Vec<RowMutationAction>,
        on_match: Vec<RowMutationAction>,
    },
    /// `… MERGE (x:L {k: row.v})` in a row pipeline: per row, the node with
    /// those labels and properties (an integer `id` names it), created when
    /// none matches, and bound to `binding` for the clauses after.
    MergeNodeRows {
        binding: String,
        labels: BTreeSet<String>,
        properties: BTreeMap<String, VertexPropertyValue>,
        row_properties: Vec<(String, RowExpression)>,
    },
    /// `MATCH … MERGE (a)-[r:T {…}]->(q:L {…})` with `q` new and not named by
    /// an id: Neo4j's whole-pattern MERGE, per row in order. Every such path
    /// from the row's `a` binds `q` and `r` (one row each); when none does,
    /// a new `q` and relationship are created, which later rows then match.
    MergePathRows {
        anchor: String,
        /// `(a)-[:T]->(q)`: `a` is the source; `(a)<-[:T]-(q)`: the target.
        anchor_is_src: bool,
        edge_type: String,
        relationship: Option<String>,
        edge_properties: BTreeMap<String, VertexPropertyValue>,
        edge_row_properties: Vec<(String, RowExpression)>,
        node: String,
        labels: BTreeSet<String>,
        properties: BTreeMap<String, VertexPropertyValue>,
        row_properties: Vec<(String, RowExpression)>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowSort {
    pub expression: RowSortExpression,
    pub ascending: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowSortExpression {
    NodeId {
        binding: String,
    },
    Property {
        binding: String,
        property: String,
    },
    Column {
        name: String,
    },
    CountAll,
    /// `ORDER BY size(n.tags)`: a function or arithmetic.
    Expression {
        expression: RowExpression,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowPredicate {
    Compare {
        left: RowExpression,
        op: RowComparisonOp,
        right: RowExpression,
    },
    StartsWith {
        expression: RowExpression,
        prefix: String,
    },
    EndsWith {
        expression: RowExpression,
        suffix: String,
    },
    Contains {
        expression: RowExpression,
        substring: String,
    },
    /// `STARTS WITH`, `ENDS WITH` or `CONTAINS` against an expression other
    /// than a literal (`a.name STARTS WITH b.prefix`), evaluated per row.
    StringMatch {
        expression: RowExpression,
        op: RowStringOp,
        pattern: RowExpression,
    },
    /// `IS NULL`, or `IS NOT NULL` when `negated`.
    IsNull {
        expression: RowExpression,
        negated: bool,
    },
    /// `expression IN [literal, ...]`.
    In {
        expression: RowExpression,
        values: Vec<VertexPropertyValue>,
    },
    /// `expression IN list` for any list-valued expression: a collected
    /// variable, a list of variables or properties.
    InList {
        expression: RowExpression,
        list: RowExpression,
    },
    And(Box<RowPredicate>, Box<RowPredicate>),
    Or(Box<RowPredicate>, Box<RowPredicate>),
    Not(Box<RowPredicate>),
    /// A pattern used as a predicate — `(a)-[:T]->(b)` or `exists(…)`: true
    /// when it matches given the row's bindings, false when it does not or a
    /// variable it references is null (as Neo4j answers). Matching is async and the evaluator is not, so the executor
    /// checks every row of a batch first and stores the answer in the row's
    /// scalar `key` (Neo4j's SemiApply / AntiSemiApply). Its relationships are
    /// matched apart from the MATCH's, as an EXISTS subquery's are.
    Pattern {
        key: String,
        patterns: Vec<RowPattern>,
        /// `EXISTS { MATCH … WHERE p }`: a match counts only where `p` holds
        /// (on the match joined with the row).
        predicate: Option<Box<RowPredicate>>,
        /// `EXISTS { … }` beyond one pattern (several, `WITH`, `RETURN`,
        /// `UNION`): true where the subquery answers anything, `patterns`
        /// left empty.
        subquery: Option<Box<RowSubquery>>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowStringOp {
    StartsWith,
    EndsWith,
    Contains,
}

impl RowStringOp {
    /// Cypher's answer: null unless both sides are strings.
    pub fn matches(self, value: Option<&str>, pattern: Option<&str>) -> Option<bool> {
        let (value, pattern) = (value?, pattern?);
        Some(match self {
            Self::StartsWith => value.starts_with(pattern),
            Self::EndsWith => value.ends_with(pattern),
            Self::Contains => value.contains(pattern),
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowExpression {
    NodeId {
        binding: String,
    },
    Property {
        binding: String,
        property: String,
    },
    Literal(VertexPropertyValue),
    /// A bare variable (`n`, `r`): the node, relationship or value it binds;
    /// predicates compare nodes and relationships by identity.
    Variable {
        binding: String,
    },
    /// A scalar function call: `toLower(n.name)`, `type(r)`, `size(xs)`.
    Function {
        function: RowFunction,
        arguments: Vec<RowExpression>,
    },
    /// `a + b`, `a - b`, `a * b`, `a / b`, `a % b`.
    Arithmetic {
        op: RowArithmeticOp,
        left: Box<RowExpression>,
        right: Box<RowExpression>,
    },
    /// `CASE WHEN p THEN v … ELSE d END`: the value of the first branch whose
    /// condition is true, else the default, else null. The simple form
    /// `CASE x WHEN v …` is lowered to `x = v` conditions, so a null `x`
    /// takes no branch, as in Cypher.
    Case {
        branches: Vec<(RowPredicate, RowExpression)>,
        default: Option<Box<RowExpression>>,
    },
    /// `[a, b.x, …]`: a list of any expressions.
    List(Vec<RowExpression>),
    /// `{k: a, …}`: a map of any expressions.
    Map(Vec<(String, RowExpression)>),
    /// `[x IN list WHERE p | f(x)]`. When `predicate` holds a pattern, the
    /// value is computed for a batch of rows before the stage projects and
    /// stored under `key` (`resolve_comprehensions`).
    ListComprehension {
        key: String,
        variable: String,
        list: Box<RowExpression>,
        predicate: Option<Box<RowPredicate>>,
        map: Option<Box<RowExpression>>,
    },
    /// `reduce(acc = init, x IN list | step)`: `step` evaluated per element
    /// with `acc` the value so far and `x` the element; the last value.
    Reduce {
        accumulator: String,
        init: Box<RowExpression>,
        variable: String,
        list: Box<RowExpression>,
        step: Box<RowExpression>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowArithmeticOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Modulo,
    /// `^`: always a float, as in Cypher.
    Power,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowFunction {
    /// `n:A:B` as a value: whether the node carries every label after the
    /// first argument (a relationship: whether its type is the one label).
    /// Not callable by name.
    HasLabels,
    /// Prefix `-` of a non-literal: a number's negation, a type error for
    /// anything else (`-duration(…)` too, as in Neo4j). Not callable by name.
    Negate,
    /// Prefix `+` of a non-literal: a number as it is. Not callable by name.
    UnaryPlus,
    /// `text =~ pattern` (`cypher_regex::matches`). Not callable by name.
    RegexMatch,
    Type,
    Id,
    ElementId,
    Labels,
    Keys,
    Properties,
    ToLower,
    ToUpper,
    Trim,
    LTrim,
    RTrim,
    ToString,
    ToInteger,
    ToFloat,
    ToBoolean,
    Sin,
    Cos,
    Tan,
    Cot,
    Asin,
    Acos,
    Atan,
    Atan2,
    Log,
    Log10,
    Exp,
    E,
    Pi,
    Degrees,
    Radians,
    Haversin,
    IsNaN,
    BTrim,
    CharLength,
    Normalize,
    /// `n {.name, .*, key: expr, var}`, lowered as `[base, key, value, …]`
    /// (`MAP_PROJECTION_ALL` as the key of `.*`). Not callable by name.
    MapProjection,
    ToStringOrNull,
    ToIntegerOrNull,
    ToFloatOrNull,
    ToBooleanOrNull,
    ToStringList,
    ToIntegerList,
    ToFloatList,
    ToBooleanList,
    Size,
    Coalesce,
    Abs,
    Ceil,
    Floor,
    Round,
    Sqrt,
    Sign,
    Substring,
    Replace,
    Split,
    Left,
    Right,
    Reverse,
    Head,
    Last,
    /// `tail(list)`: every element but the first.
    Tail,
    /// `length(p)`: a path's relationship count.
    Length,
    /// `nodes(p)`, `relationships(p)`: a path's nodes or relationships.
    Nodes,
    Relationships,
    /// `list[index]` / `map[key]`: lowered from a subscript, not callable by name.
    ListIndex,
    /// `list[from..to]`: lowered from a slice.
    ListSlice,
    /// `any`/`all`/`none`/`single(x IN list WHERE p)`, folded over the list of
    /// each element's three-valued `p`: lowered, not callable by name.
    AnyTrue,
    AllTrue,
    NoneTrue,
    SingleTrue,
    /// `range(start, end[, step])`: the integers from start to end inclusive.
    Range,
    /// `rand()`: a float in [0, 1), drawn per row (never constant-folded).
    Rand,
    /// `timestamp()`: the statement's clock in epoch milliseconds.
    Timestamp,
    /// `x IS NULL` / `x IS NOT NULL` as a value: lowered, not callable by name.
    IsNull,
    IsNotNull,
    /// `date('2015-07-21')`, `date({year: 2015})`, `date(datetime)`, or
    /// `date()` for today; likewise the other temporal constructors.
    Date,
    LocalTime,
    Time,
    LocalDateTime,
    DateTime,
    Duration,
    /// `date.statement([zone])`, `time.realtime()`, …: the clock, as each
    /// type, optionally in a zone.
    DateNow,
    LocalTimeNow,
    TimeNow,
    LocalDateTimeNow,
    DateTimeNow,
    /// `datetime.fromepochmillis(ms)` and `datetime.fromepoch(s, ns)`.
    DateTimeFromEpochMillis,
    DateTimeFromEpochSeconds,
    /// `date.truncate('month', d[, {day: 5}])` and its siblings.
    DateTruncate,
    LocalTimeTruncate,
    TimeTruncate,
    LocalDateTimeTruncate,
    DateTimeTruncate,
    /// `duration.between(a, b)`, `duration.inMonths(a, b)`, … .
    DurationBetween,
    DurationInMonths,
    DurationInDays,
    DurationInSeconds,
    /// `x.name` of a computed value: a map's entry, a node's or
    /// relationship's property, a date's or datetime's field (`.year`,
    /// `.epochMillis`, …). The field name is the second argument. Lowered
    /// from property access, not callable by name.
    Field,
    /// `startNode(r)` / `endNode(r)`: the node at the relationship's stored
    /// start or end. Evaluated against the row (the shard's
    /// `eval_query_value`), which binds that node; not a pure function.
    StartNode,
    EndNode,
    /// `isEmpty(x)`: a string, list or map without elements, or a node or
    /// relationship without properties.
    IsEmpty,
    /// `valueType(x)`: Neo4j's name of the value's type (`value_type_name`).
    ValueType,
    /// `randomUUID()`: a version-4 UUID, drawn per row like `rand()`.
    RandomUuid,
}

/// A version-4 UUID from the process's randomly keyed hasher (as `rand()`).
fn random_uuid() -> String {
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let draw = || {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u64(COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        hasher.finish()
    };
    let bits =
        (u128::from(draw()) << 64 | u128::from(draw())) & !(0xf000u128 << 64) & !(0xc000u128 << 48);
    let bits = bits | (0x4000u128 << 64) | (0x8000u128 << 48);
    let hex = format!("{bits:032x}");
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

/// A value's type as Neo4j's `valueType()` names it. A list names the
/// distinct types of its elements in Neo4j's order, joined by ` | `, each
/// `NOT NULL` unless the list holds a null (`LIST<NULL>` if only nulls,
/// `LIST<NOTHING>` if empty).
fn value_type_name(value: &QueryValue) -> String {
    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    enum Type {
        Simple(u8, &'static str),
        List(Vec<Type>, bool),
    }
    fn of_property(value: &VertexPropertyValue) -> Type {
        match value {
            VertexPropertyValue::Bool(_) => Type::Simple(0, "BOOLEAN"),
            VertexPropertyValue::String(_) => Type::Simple(1, "STRING"),
            VertexPropertyValue::Integer(_) | VertexPropertyValue::SignedInteger(_) => {
                Type::Simple(2, "INTEGER")
            }
            VertexPropertyValue::Float(_) => Type::Simple(3, "FLOAT"),
            VertexPropertyValue::Date(_) => Type::Simple(4, "DATE"),
            VertexPropertyValue::LocalTime(_) => Type::Simple(5, "LOCAL TIME"),
            VertexPropertyValue::Time(_) => Type::Simple(6, "ZONED TIME"),
            VertexPropertyValue::LocalDateTime(_) => Type::Simple(7, "LOCAL DATETIME"),
            VertexPropertyValue::DateTime(_) => Type::Simple(8, "ZONED DATETIME"),
            VertexPropertyValue::Duration(_) => Type::Simple(9, "DURATION"),
            VertexPropertyValue::List(values) => {
                list(values.iter().map(|value| Some(of_property(value))))
            }
        }
    }
    fn of(value: &QueryValue) -> Option<Type> {
        Some(match value {
            QueryValue::Null => return None,
            QueryValue::VertexId(_) | QueryValue::Count(_) => Type::Simple(2, "INTEGER"),
            QueryValue::Bool(_) => Type::Simple(0, "BOOLEAN"),
            QueryValue::Float(_) => Type::Simple(3, "FLOAT"),
            QueryValue::Property(value) => of_property(value),
            QueryValue::Node(_) => Type::Simple(11, "NODE"),
            QueryValue::Relationship(_) => Type::Simple(12, "RELATIONSHIP"),
            QueryValue::Map(_) => Type::Simple(13, "MAP"),
            QueryValue::List(values) => list(values.iter().map(of)),
            QueryValue::Path(_) => Type::Simple(15, "PATH"),
        })
    }
    fn list(elements: impl Iterator<Item = Option<Type>>) -> Type {
        let mut nullable = false;
        let mut members = Vec::new();
        for element in elements {
            match element {
                Some(member) => members.push(member),
                None => nullable = true,
            }
        }
        members.sort();
        members.dedup();
        Type::List(members, nullable)
    }
    fn name(ty: &Type) -> String {
        match ty {
            Type::Simple(_, name) => (*name).to_string(),
            Type::List(members, nullable) => {
                let inner = match (members.is_empty(), nullable) {
                    (true, false) => "NOTHING".to_string(),
                    (true, true) => "NULL".to_string(),
                    (false, _) => members
                        .iter()
                        .map(|member| {
                            if *nullable {
                                name(member)
                            } else {
                                format!("{} NOT NULL", name(member))
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" | "),
                };
                format!("LIST<{inner}>")
            }
        }
    }
    match of(value) {
        None => "NULL".to_string(),
        Some(ty) => format!("{} NOT NULL", name(&ty)),
    }
}

/// Name, function, and the fewest and most arguments it takes.
const ROW_FUNCTIONS: &[(&str, RowFunction, usize, usize)] = &[
    ("type", RowFunction::Type, 1, 1),
    ("id", RowFunction::Id, 1, 1),
    ("elementid", RowFunction::ElementId, 1, 1),
    ("labels", RowFunction::Labels, 1, 1),
    ("keys", RowFunction::Keys, 1, 1),
    ("properties", RowFunction::Properties, 1, 1),
    ("tolower", RowFunction::ToLower, 1, 1),
    ("toupper", RowFunction::ToUpper, 1, 1),
    ("trim", RowFunction::Trim, 1, 1),
    ("ltrim", RowFunction::LTrim, 1, 2),
    ("rtrim", RowFunction::RTrim, 1, 2),
    ("btrim", RowFunction::BTrim, 1, 2),
    ("lower", RowFunction::ToLower, 1, 1),
    ("upper", RowFunction::ToUpper, 1, 1),
    ("char_length", RowFunction::CharLength, 1, 1),
    ("character_length", RowFunction::CharLength, 1, 1),
    ("normalize", RowFunction::Normalize, 1, 2),
    ("sin", RowFunction::Sin, 1, 1),
    ("cos", RowFunction::Cos, 1, 1),
    ("tan", RowFunction::Tan, 1, 1),
    ("cot", RowFunction::Cot, 1, 1),
    ("asin", RowFunction::Asin, 1, 1),
    ("acos", RowFunction::Acos, 1, 1),
    ("atan", RowFunction::Atan, 1, 1),
    ("atan2", RowFunction::Atan2, 2, 2),
    ("log", RowFunction::Log, 1, 1),
    ("log10", RowFunction::Log10, 1, 1),
    ("exp", RowFunction::Exp, 1, 1),
    ("e", RowFunction::E, 0, 0),
    ("pi", RowFunction::Pi, 0, 0),
    ("degrees", RowFunction::Degrees, 1, 1),
    ("radians", RowFunction::Radians, 1, 1),
    ("haversin", RowFunction::Haversin, 1, 1),
    ("isnan", RowFunction::IsNaN, 1, 1),
    ("tostring", RowFunction::ToString, 1, 1),
    ("tointeger", RowFunction::ToInteger, 1, 1),
    ("tofloat", RowFunction::ToFloat, 1, 1),
    ("toboolean", RowFunction::ToBoolean, 1, 1),
    ("tostringornull", RowFunction::ToStringOrNull, 1, 1),
    ("tointegerornull", RowFunction::ToIntegerOrNull, 1, 1),
    ("tofloatornull", RowFunction::ToFloatOrNull, 1, 1),
    ("tobooleanornull", RowFunction::ToBooleanOrNull, 1, 1),
    ("tostringlist", RowFunction::ToStringList, 1, 1),
    ("tointegerlist", RowFunction::ToIntegerList, 1, 1),
    ("tofloatlist", RowFunction::ToFloatList, 1, 1),
    ("tobooleanlist", RowFunction::ToBooleanList, 1, 1),
    ("size", RowFunction::Size, 1, 1),
    ("coalesce", RowFunction::Coalesce, 1, usize::MAX),
    ("abs", RowFunction::Abs, 1, 1),
    ("ceil", RowFunction::Ceil, 1, 1),
    ("floor", RowFunction::Floor, 1, 1),
    ("round", RowFunction::Round, 1, 3),
    ("sqrt", RowFunction::Sqrt, 1, 1),
    ("sign", RowFunction::Sign, 1, 1),
    ("substring", RowFunction::Substring, 2, 3),
    ("replace", RowFunction::Replace, 3, 3),
    ("split", RowFunction::Split, 2, 2),
    ("left", RowFunction::Left, 2, 2),
    ("right", RowFunction::Right, 2, 2),
    ("reverse", RowFunction::Reverse, 1, 1),
    ("head", RowFunction::Head, 1, 1),
    ("tail", RowFunction::Tail, 1, 1),
    ("last", RowFunction::Last, 1, 1),
    ("length", RowFunction::Length, 1, 1),
    ("nodes", RowFunction::Nodes, 1, 1),
    ("relationships", RowFunction::Relationships, 1, 1),
    ("startnode", RowFunction::StartNode, 1, 1),
    ("endnode", RowFunction::EndNode, 1, 1),
    ("date", RowFunction::Date, 0, 1),
    ("localtime", RowFunction::LocalTime, 0, 1),
    ("time", RowFunction::Time, 0, 1),
    ("localdatetime", RowFunction::LocalDateTime, 0, 1),
    ("datetime", RowFunction::DateTime, 0, 1),
    ("duration", RowFunction::Duration, 1, 1),
    ("date.transaction", RowFunction::DateNow, 0, 1),
    ("date.statement", RowFunction::DateNow, 0, 1),
    ("date.realtime", RowFunction::DateNow, 0, 1),
    ("localtime.transaction", RowFunction::LocalTimeNow, 0, 1),
    ("localtime.statement", RowFunction::LocalTimeNow, 0, 1),
    ("localtime.realtime", RowFunction::LocalTimeNow, 0, 1),
    ("time.transaction", RowFunction::TimeNow, 0, 1),
    ("time.statement", RowFunction::TimeNow, 0, 1),
    ("time.realtime", RowFunction::TimeNow, 0, 1),
    (
        "localdatetime.transaction",
        RowFunction::LocalDateTimeNow,
        0,
        1,
    ),
    (
        "localdatetime.statement",
        RowFunction::LocalDateTimeNow,
        0,
        1,
    ),
    (
        "localdatetime.realtime",
        RowFunction::LocalDateTimeNow,
        0,
        1,
    ),
    ("datetime.transaction", RowFunction::DateTimeNow, 0, 1),
    ("datetime.statement", RowFunction::DateTimeNow, 0, 1),
    ("datetime.realtime", RowFunction::DateTimeNow, 0, 1),
    (
        "datetime.fromepochmillis",
        RowFunction::DateTimeFromEpochMillis,
        1,
        1,
    ),
    (
        "datetime.fromepoch",
        RowFunction::DateTimeFromEpochSeconds,
        2,
        2,
    ),
    ("date.truncate", RowFunction::DateTruncate, 2, 3),
    ("localtime.truncate", RowFunction::LocalTimeTruncate, 2, 3),
    ("time.truncate", RowFunction::TimeTruncate, 2, 3),
    (
        "localdatetime.truncate",
        RowFunction::LocalDateTimeTruncate,
        2,
        3,
    ),
    ("datetime.truncate", RowFunction::DateTimeTruncate, 2, 3),
    ("duration.between", RowFunction::DurationBetween, 2, 2),
    ("duration.inmonths", RowFunction::DurationInMonths, 2, 2),
    ("duration.indays", RowFunction::DurationInDays, 2, 2),
    ("duration.inseconds", RowFunction::DurationInSeconds, 2, 2),
    ("range", RowFunction::Range, 2, 3),
    ("rand", RowFunction::Rand, 0, 0),
    ("randomuuid", RowFunction::RandomUuid, 0, 0),
    ("isempty", RowFunction::IsEmpty, 1, 1),
    ("valuetype", RowFunction::ValueType, 1, 1),
    ("timestamp", RowFunction::Timestamp, 0, 0),
];

impl RowFunction {
    fn lookup(name: &str) -> Option<(Self, usize, usize)> {
        // `date__truncate`: see `spell_namespaced_calls`.
        let name = name.replace("__", ".");
        ROW_FUNCTIONS
            .iter()
            .find(|(candidate, ..)| name.eq_ignore_ascii_case(candidate))
            .map(|&(_, function, min, max)| (function, min, max))
    }

    fn name(self) -> &'static str {
        ROW_FUNCTIONS
            .iter()
            .find(|(_, function, ..)| *function == self)
            .map_or("function", |(name, ..)| name)
    }

    /// The temporal functions' result, `None` for any other function.
    /// Arguments are non-null here.
    fn apply_temporal(
        self,
        arguments: &[QueryValue],
    ) -> Option<std::result::Result<VertexPropertyValue, String>> {
        use temporal::{Between, TemporalKind as K};
        let kind = match self {
            RowFunction::Date | RowFunction::DateTruncate | RowFunction::DateNow => Some(K::Date),
            RowFunction::LocalTime | RowFunction::LocalTimeTruncate | RowFunction::LocalTimeNow => {
                Some(K::LocalTime)
            }
            RowFunction::Time | RowFunction::TimeTruncate | RowFunction::TimeNow => Some(K::Time),
            RowFunction::LocalDateTime
            | RowFunction::LocalDateTimeTruncate
            | RowFunction::LocalDateTimeNow => Some(K::LocalDateTime),
            RowFunction::DateTime | RowFunction::DateTimeTruncate | RowFunction::DateTimeNow => {
                Some(K::DateTime)
            }
            _ => None,
        };
        let wrong = || {
            Err(format!(
                "{}() got an argument of the wrong type (TypeError)",
                self.name()
            ))
        };
        let scalar = |index: usize| arguments.get(index).and_then(property_of);
        let integer = |index: usize| match scalar(index) {
            Some(VertexPropertyValue::Integer(value)) => i64::try_from(value).ok(),
            Some(VertexPropertyValue::SignedInteger(value)) => Some(value),
            _ => None,
        };
        let map = |index: usize| -> Option<BTreeMap<String, VertexPropertyValue>> {
            match arguments.get(index) {
                Some(QueryValue::Map(map)) => map
                    .iter()
                    .filter(|(_, value)| **value != QueryValue::Null)
                    .map(|(key, value)| Some((key.clone(), property_of(value)?)))
                    .collect(),
                None => Some(BTreeMap::new()),
                Some(_) => None,
            }
        };
        let between = |which| match (scalar(0), scalar(1)) {
            (Some(from), Some(to)) => temporal::between(which, &from, &to),
            _ => wrong(),
        };
        Some(match self {
            RowFunction::Date
            | RowFunction::LocalTime
            | RowFunction::Time
            | RowFunction::LocalDateTime
            | RowFunction::DateTime => {
                let kind = kind?;
                match arguments.first() {
                    None => temporal::now(kind, None),
                    Some(QueryValue::Map(_)) => match map(0) {
                        Some(fields) => temporal::build(kind, &fields),
                        None => wrong(),
                    },
                    Some(_) => match scalar(0) {
                        Some(value) => temporal::construct(kind, &value),
                        None => wrong(),
                    },
                }
            }
            RowFunction::DateNow
            | RowFunction::LocalTimeNow
            | RowFunction::TimeNow
            | RowFunction::LocalDateTimeNow
            | RowFunction::DateTimeNow => match (arguments.is_empty(), scalar(0)) {
                (true, _) => temporal::now(kind?, None),
                (false, Some(VertexPropertyValue::String(zone))) => {
                    temporal::now(kind?, Some(&zone))
                }
                _ => wrong(),
            },
            RowFunction::Duration => match (arguments.first(), map(0)) {
                (Some(QueryValue::Map(_)), Some(fields)) => temporal::build_duration(&fields),
                (Some(QueryValue::Map(_)), None) => wrong(),
                _ => match scalar(0) {
                    Some(value) => temporal::construct_duration(&value),
                    None => wrong(),
                },
            },
            RowFunction::DateTimeFromEpochMillis => match integer(0) {
                Some(millis) => crate::CypherDateTime::from_epoch_millis(millis)
                    .map(VertexPropertyValue::DateTime)
                    .ok_or_else(|| "datetime.fromepochmillis() is out of range".to_string()),
                None => wrong(),
            },
            RowFunction::DateTimeFromEpochSeconds => match (integer(0), integer(1)) {
                (Some(seconds), Some(nanos)) => u32::try_from(nanos)
                    .ok()
                    .and_then(|nanos| crate::CypherDateTime::new(seconds, nanos, 0))
                    .map(VertexPropertyValue::DateTime)
                    .ok_or_else(|| "datetime.fromepoch() is out of range".to_string()),
                _ => wrong(),
            },
            RowFunction::DateTruncate
            | RowFunction::LocalTimeTruncate
            | RowFunction::TimeTruncate
            | RowFunction::LocalDateTimeTruncate
            | RowFunction::DateTimeTruncate => match (scalar(0), scalar(1), map(2)) {
                (Some(VertexPropertyValue::String(unit)), Some(value), Some(fields)) => {
                    temporal::truncate(kind?, &unit, &value, &fields)
                }
                _ => wrong(),
            },
            RowFunction::DurationBetween => between(Between::Duration),
            RowFunction::DurationInMonths => between(Between::Months),
            RowFunction::DurationInDays => between(Between::Days),
            RowFunction::DurationInSeconds => between(Between::Seconds),
            _ => return None,
        })
    }

    /// Cypher's result for these arguments. Null in gives null out, except
    /// in `coalesce`; an argument of the wrong type is an error, as in Neo4j.
    pub fn apply(self, arguments: &[QueryValue]) -> Result<QueryValue> {
        use VertexPropertyValue as P;
        let type_error = || -> Result<QueryValue> {
            unsupported(format!(
                "{}() got an argument of the wrong type (TypeError)",
                self.name()
            ))
        };
        if !matches!(
            self,
            RowFunction::Coalesce
                | RowFunction::IsNull
                | RowFunction::IsNotNull
                | RowFunction::MapProjection
                // `valueType(null)` is `'NULL'`.
                | RowFunction::ValueType
        ) && arguments.contains(&QueryValue::Null)
        {
            return Ok(QueryValue::Null);
        }
        let string = |value: String| QueryValue::Property(P::String(value));
        let float = |value: f64| QueryValue::Float(QueryFloat(value));
        let text = |index: usize| match arguments.get(index).and_then(property_of) {
            Some(P::String(value)) => Some(value),
            _ => None,
        };
        let integer = |index: usize| {
            arguments
                .get(index)
                .and_then(number_of)
                .and_then(|n| match n {
                    Number::Integer(value) => Some(value),
                    Number::Float(_) => None,
                })
        };
        if self == RowFunction::Timestamp {
            return Ok(QueryValue::Property(VertexPropertyValue::from_i64(
                crate::core::temporal::timestamp_millis(),
            )));
        }
        if self == RowFunction::RandomUuid {
            return Ok(QueryValue::Property(VertexPropertyValue::String(
                random_uuid(),
            )));
        }
        if self == RowFunction::ValueType {
            return Ok(QueryValue::Property(VertexPropertyValue::String(
                value_type_name(arguments.first().unwrap_or(&QueryValue::Null)),
            )));
        }
        if self == RowFunction::Rand {
            use std::hash::{BuildHasher, Hasher};
            static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
            hasher.write_u64(COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
            return Ok(float((hasher.finish() >> 11) as f64 / (1u64 << 53) as f64));
        }
        // `datetime({epochMillis: n.missing})`: a null field makes the value null,
        // as the epoch-only lowering this replaced did.
        if matches!(
            self,
            RowFunction::Date
                | RowFunction::LocalTime
                | RowFunction::Time
                | RowFunction::LocalDateTime
                | RowFunction::DateTime
        ) && matches!(arguments.first(), Some(QueryValue::Map(map)) if map.values().any(|v| *v == QueryValue::Null))
        {
            return Ok(QueryValue::Null);
        }
        if let Some(result) = self.apply_temporal(arguments) {
            return result.map(QueryValue::Property).or_else(unsupported);
        }
        // The constants take no argument; every other function has one, and
        // a missing one is an error, never an out-of-bounds panic.
        match self {
            RowFunction::E => return Ok(float(std::f64::consts::E)),
            RowFunction::Pi => return Ok(float(std::f64::consts::PI)),
            _ => {}
        }
        let Some(first) = arguments.first() else {
            return unsupported(format!("{}() needs an argument", self.name()));
        };
        Ok(match self {
            RowFunction::Date
            | RowFunction::LocalTime
            | RowFunction::Time
            | RowFunction::LocalDateTime
            | RowFunction::DateTime
            | RowFunction::Duration
            | RowFunction::DateNow
            | RowFunction::LocalTimeNow
            | RowFunction::TimeNow
            | RowFunction::LocalDateTimeNow
            | RowFunction::DateTimeNow
            | RowFunction::DateTimeFromEpochMillis
            | RowFunction::DateTimeFromEpochSeconds
            | RowFunction::DateTruncate
            | RowFunction::LocalTimeTruncate
            | RowFunction::TimeTruncate
            | RowFunction::LocalDateTimeTruncate
            | RowFunction::DateTimeTruncate
            | RowFunction::DurationBetween
            | RowFunction::DurationInMonths
            | RowFunction::DurationInDays
            | RowFunction::DurationInSeconds => unreachable!("apply_temporal returned above"),
            RowFunction::Field => {
                let Some(field) = text(1) else {
                    return type_error();
                };
                let missing =
                    |value: Option<&QueryValue>| value.cloned().unwrap_or(QueryValue::Null);
                match first {
                    QueryValue::Node(node) if deleted_vertex(node.id) => {
                        return Err(GraphError::DeletedEntityAccess {
                            entity: format!("Node with id {}", node.id),
                        })
                    }
                    QueryValue::Relationship(relationship)
                        if deleted_relationship(
                            &relationship.edge_type,
                            relationship.src,
                            relationship.dst,
                            relationship.id,
                        ) =>
                    {
                        return Err(GraphError::DeletedEntityAccess {
                            entity: "Relationship".to_string(),
                        })
                    }
                    QueryValue::Map(map) => return Ok(missing(map.get(&field))),
                    QueryValue::Node(node) => {
                        return Ok(node
                            .properties
                            .get(&field)
                            .map_or(QueryValue::Null, |value| {
                                QueryValue::from_property(value.clone())
                            }))
                    }
                    QueryValue::Relationship(relationship) => {
                        return Ok(relationship
                            .properties
                            .get(&field)
                            .map_or(QueryValue::Null, |value| {
                                QueryValue::from_property(value.clone())
                            }))
                    }
                    _ => {}
                }
                match property_of(first) {
                    Some(value) if temporal::is_temporal(&value) => {
                        QueryValue::Property(temporal::field(&value, &field).or_else(unsupported)?)
                    }
                    _ => {
                        return unsupported(format!(
                            ".{field} needs a map, node, relationship or temporal value"
                        ))
                    }
                }
            }
            RowFunction::Type => match first {
                QueryValue::Relationship(relationship) => string(relationship.edge_type.clone()),
                _ => return type_error(),
            },
            RowFunction::Negate => match number_of(first) {
                Some(Number::Integer(value)) => QueryValue::Property(integer_property(-value)?),
                Some(Number::Float(value)) => float(-value),
                None => return type_error(),
            },
            RowFunction::UnaryPlus => match number_of(first) {
                Some(_) => first.clone(),
                None => return type_error(),
            },
            RowFunction::RegexMatch => match (text(0), text(1)) {
                (Some(value), Some(pattern)) => QueryValue::Property(P::Bool(
                    crate::query::cypher_regex::matches(&value, &pattern)
                        .or_else(|reason| unsupported(format!("{reason} (SemanticError)")))?,
                )),
                _ => return type_error(),
            },
            RowFunction::HasLabels => {
                let labels: Vec<String> = (1..arguments.len()).filter_map(text).collect();
                QueryValue::Property(P::Bool(match first {
                    QueryValue::Node(node) => labels.iter().all(|l| node.labels.contains(l)),
                    QueryValue::Relationship(relationship) => {
                        labels.iter().all(|l| *l == relationship.edge_type)
                    }
                    _ => return type_error(),
                }))
            }
            RowFunction::Id => match first {
                QueryValue::Node(node) => QueryValue::Property(P::Integer(node.id)),
                QueryValue::Relationship(relationship) => relationship
                    .id
                    .map_or(QueryValue::Null, |id| QueryValue::Property(P::Integer(id))),
                _ => return type_error(),
            },
            RowFunction::ElementId => match first {
                QueryValue::Node(node) => string(node.id.to_string()),
                QueryValue::Relationship(relationship) => string(relationship.id.map_or_else(
                    || {
                        format!(
                            "structural:{}:{}:{}",
                            relationship.edge_type, relationship.src, relationship.dst
                        )
                    },
                    |id| id.to_string(),
                )),
                _ => return type_error(),
            },
            RowFunction::Labels => match first {
                QueryValue::Node(node) if deleted_vertex(node.id) => {
                    return Err(GraphError::DeletedEntityAccess {
                        entity: format!("Node with id {}", node.id),
                    })
                }
                QueryValue::Node(node) => {
                    QueryValue::List(node.labels.iter().cloned().map(string).collect())
                }
                _ => return type_error(),
            },
            RowFunction::Keys => match first {
                QueryValue::Node(node) => {
                    QueryValue::List(node.properties.keys().cloned().map(string).collect())
                }
                QueryValue::Relationship(relationship) => QueryValue::List(
                    relationship
                        .properties
                        .keys()
                        .cloned()
                        .map(string)
                        .collect(),
                ),
                // A map's keys, those whose value is null included.
                QueryValue::Map(map) => QueryValue::List(map.keys().cloned().map(string).collect()),
                QueryValue::Null => QueryValue::Null,
                _ => return type_error(),
            },
            RowFunction::Properties => {
                let properties = match first {
                    QueryValue::Node(node) => &node.properties,
                    QueryValue::Relationship(relationship) => &relationship.properties,
                    QueryValue::Map(_) => return Ok(first.clone()),
                    _ => return type_error(),
                };
                QueryValue::Map(
                    properties
                        .iter()
                        .map(|(key, value)| (key.clone(), QueryValue::Property(value.clone())))
                        .collect(),
                )
            }
            RowFunction::ToLower
            | RowFunction::ToUpper
            | RowFunction::Trim
            | RowFunction::LTrim
            | RowFunction::RTrim
            | RowFunction::BTrim => {
                let Some(value) = text(0) else {
                    return type_error();
                };
                // Java's `Character.isWhitespace` by default (not U+00A0 or
                // U+0085), or the code points of a second argument.
                let set = match arguments.get(1) {
                    None => None,
                    Some(_) => match text(1) {
                        Some(set) => Some(set.chars().collect::<Vec<char>>()),
                        None => return type_error(),
                    },
                };
                let trimmed = |c: char| match &set {
                    None => cypher_convert::java_is_whitespace(c),
                    Some(set) => set.contains(&c),
                };
                string(match self {
                    RowFunction::ToLower => value.to_lowercase(),
                    RowFunction::ToUpper => value.to_uppercase(),
                    RowFunction::Trim | RowFunction::BTrim => {
                        value.trim_matches(trimmed).to_string()
                    }
                    RowFunction::LTrim => value.trim_start_matches(trimmed).to_string(),
                    _ => value.trim_end_matches(trimmed).to_string(),
                })
            }
            RowFunction::ToString => match property_of(first) {
                Some(value) => string(cypher_string(&value)),
                None => return type_error(),
            },
            RowFunction::ToInteger => match property_of(first) {
                Some(P::String(value)) => match cypher_convert::integer_of_text(&value) {
                    cypher_convert::IntegerText::Value(parsed) => {
                        QueryValue::Property(integer_property(i128::from(parsed))?)
                    }
                    cypher_convert::IntegerText::TooLarge => {
                        return unsupported(format!("integer, {value}, is too large (TypeError)"))
                    }
                    cypher_convert::IntegerText::NotANumber => QueryValue::Null,
                },
                Some(P::Bool(value)) => QueryValue::Property(P::Integer(u64::from(value))),
                _ => match number_of(first) {
                    Some(Number::Integer(value)) => QueryValue::Property(integer_property(value)?),
                    // Java's `(long)` cast: NaN is 0, the infinities the ends.
                    Some(Number::Float(value)) => QueryValue::Property(saturating_integer(value)),
                    _ => return type_error(),
                },
            },
            RowFunction::ToFloat => match property_of(first) {
                Some(P::String(value)) => match cypher_convert::float_of_text(&value) {
                    Some(parsed) => float(parsed),
                    None => QueryValue::Null,
                },
                _ => match number_of(first) {
                    Some(number) => float(number.as_f64()),
                    None => return type_error(),
                },
            },
            // The `OrNull` forms: null where the plain one fails.
            RowFunction::ToStringOrNull
            | RowFunction::ToIntegerOrNull
            | RowFunction::ToFloatOrNull
            | RowFunction::ToBooleanOrNull => {
                let plain = match self {
                    RowFunction::ToStringOrNull => RowFunction::ToString,
                    RowFunction::ToIntegerOrNull => RowFunction::ToInteger,
                    RowFunction::ToFloatOrNull => RowFunction::ToFloat,
                    _ => RowFunction::ToBoolean,
                };
                plain.apply(arguments).unwrap_or(QueryValue::Null)
            }
            RowFunction::ToStringList
            | RowFunction::ToIntegerList
            | RowFunction::ToFloatList
            | RowFunction::ToBooleanList => {
                let QueryValue::List(values) = first else {
                    return type_error();
                };
                let each = match self {
                    RowFunction::ToStringList => RowFunction::ToStringOrNull,
                    RowFunction::ToIntegerList => RowFunction::ToIntegerOrNull,
                    RowFunction::ToFloatList => RowFunction::ToFloatOrNull,
                    _ => RowFunction::ToBooleanOrNull,
                };
                QueryValue::List(
                    values
                        .iter()
                        .map(|value| each.apply(std::slice::from_ref(value)))
                        .collect::<Result<_>>()?,
                )
            }
            RowFunction::ToBoolean => match property_of(first) {
                Some(P::Bool(value)) => QueryValue::Bool(value),
                Some(P::String(value)) => match cypher_convert::boolean_of_text(&value) {
                    Some(value) => QueryValue::Bool(value),
                    None => QueryValue::Null,
                },
                _ => match number_of(first) {
                    Some(Number::Integer(value)) => QueryValue::Bool(value != 0),
                    _ => return type_error(),
                },
            },
            // Code points, as Neo4j counts them (`size('😀')` is 1), like
            // substring, left and right.
            RowFunction::Size => match first {
                QueryValue::List(values) => QueryValue::Count(values.len() as u64),
                _ => match text(0) {
                    Some(value) => QueryValue::Count(value.chars().count() as u64),
                    None => return type_error(),
                },
            },
            // NFC by default; the form comes as a string (`cypher_rewrite`
            // quotes Neo4j's keyword).
            RowFunction::Normalize => {
                let Some(value) = text(0) else {
                    return type_error();
                };
                let form = match arguments.get(1) {
                    None => "NFC".to_string(),
                    Some(_) => match text(1) {
                        Some(form) => form.to_ascii_uppercase(),
                        None => return type_error(),
                    },
                };
                string(match form.as_str() {
                    "NFC" => icu_normalizer::ComposingNormalizerBorrowed::new_nfc()
                        .normalize(&value)
                        .into_owned(),
                    "NFKC" => icu_normalizer::ComposingNormalizerBorrowed::new_nfkc()
                        .normalize(&value)
                        .into_owned(),
                    "NFD" => icu_normalizer::DecomposingNormalizerBorrowed::new_nfd()
                        .normalize(&value)
                        .into_owned(),
                    "NFKD" => icu_normalizer::DecomposingNormalizerBorrowed::new_nfkd()
                        .normalize(&value)
                        .into_owned(),
                    other => return unsupported(format!("Unknown normal form: {other}")),
                })
            }
            // As Neo4j: `.*` first, wherever it stands, then the explicit
            // selectors left to right (a later key replaces an earlier one,
            // never by `.*`); a null base is null, a projected null stays.
            RowFunction::MapProjection => {
                if *first == QueryValue::Null {
                    return Ok(QueryValue::Null);
                }
                if !matches!(
                    first,
                    QueryValue::Node(_) | QueryValue::Relationship(_) | QueryValue::Map(_)
                ) {
                    return unsupported(
                        "a map projection needs a node, relationship or map (TypeError)",
                    );
                }
                let mut pairs = Vec::with_capacity(arguments.len() / 2);
                for pair in arguments[1..].chunks(2) {
                    let [QueryValue::Property(P::String(key)), value] = pair else {
                        return unsupported("malformed map projection");
                    };
                    pairs.push((key, value));
                }
                let mut projected = BTreeMap::new();
                if pairs.iter().any(|(key, _)| *key == MAP_PROJECTION_ALL) {
                    if let QueryValue::Map(all) =
                        RowFunction::Properties.apply(std::slice::from_ref(first))?
                    {
                        projected = all;
                    }
                }
                for (key, value) in pairs {
                    if key != MAP_PROJECTION_ALL {
                        projected.insert(key.clone(), value.clone());
                    }
                }
                QueryValue::Map(projected)
            }
            RowFunction::CharLength => match text(0) {
                Some(value) => QueryValue::Count(value.chars().count() as u64),
                None => return type_error(),
            },
            RowFunction::Abs => match number_of(first) {
                // Java's Math.abs, as Neo4j: abs(-2^63) is -2^63.
                Some(Number::Integer(value)) => {
                    QueryValue::Property(integer_property(i128::from(
                        i64::try_from(value)
                            .map_err(|_| unsupported_value("long overflow (ArithmeticError)"))?
                            .wrapping_abs(),
                    ))?)
                }
                Some(Number::Float(value)) => float(value.abs()),
                None => return type_error(),
            },
            RowFunction::Ceil | RowFunction::Floor | RowFunction::Sqrt => match number_of(first) {
                Some(number) => {
                    let value = number.as_f64();
                    float(match self {
                        RowFunction::Ceil => value.ceil(),
                        RowFunction::Floor => value.floor(),
                        _ => value.sqrt(),
                    })
                }
                None => return type_error(),
            },
            // Neo4j's `round`: `Math.round` with no precision, or precision 0
            // and no mode (half up toward +infinity, saturated); otherwise
            // `BigDecimal.valueOf(x).setScale(precision, mode)`, on the decimal
            // Java prints (`round(1.005, 2)` is 1.01), half up by default.
            RowFunction::Round => {
                let Some(value) = number_of(first).map(Number::as_f64) else {
                    return type_error();
                };
                let precision = match arguments.get(1) {
                    None => 0,
                    Some(argument) => match number_of(argument) {
                        // `longValue()`: a float precision truncates.
                        Some(Number::Integer(precision)) => precision,
                        Some(Number::Float(precision)) => precision.trunc() as i128,
                        None => return type_error(),
                    },
                };
                if precision < 0 {
                    return unsupported(
                        "Precision argument to 'round()' cannot be negative (ArgumentError)",
                    );
                }
                let Ok(scale) = i32::try_from(precision) else {
                    return unsupported(format!(
                        "Invalid input for precision value in function 'round()': Expected an integer between -2147483648 and 2147483647, but got: {precision} (ExecutionFailed)"
                    ));
                };
                let mode = match arguments.get(2) {
                    None => None,
                    Some(_) => match text(2) {
                        Some(name) => match cypher_convert::RoundingMode::from_java_name(&name) {
                            Some(mode) => Some(mode),
                            None => {
                                return unsupported(
                                    "Unknown rounding mode. Valid values are: CEILING, FLOOR, UP, DOWN, HALF_EVEN, HALF_UP, HALF_DOWN, UNNECESSARY. (ArgumentError)",
                                )
                            }
                        },
                        None => return type_error(),
                    },
                };
                match (scale, mode) {
                    (0, None) => float(cypher_convert::java_round(value)),
                    (scale, mode) => match cypher_convert::java_round_decimal(
                        value,
                        scale,
                        mode.unwrap_or(cypher_convert::RoundingMode::HalfUp),
                    ) {
                        Some(rounded) => float(rounded),
                        None => return unsupported("Rounding necessary (ExecutionFailed)"),
                    },
                }
            }
            // As Java computes them (`java.lang.FdLibm`), so the bits match.
            RowFunction::Sin
            | RowFunction::Cos
            | RowFunction::Tan
            | RowFunction::Cot
            | RowFunction::Asin
            | RowFunction::Acos
            | RowFunction::Atan
            | RowFunction::Log
            | RowFunction::Log10
            | RowFunction::Exp
            | RowFunction::Degrees
            | RowFunction::Radians
            | RowFunction::Haversin => match number_of(first).map(Number::as_f64) {
                Some(x) => float(match self {
                    RowFunction::Sin => fdlibm::sin(x),
                    RowFunction::Cos => fdlibm::cos(x),
                    RowFunction::Tan => fdlibm::tan(x),
                    RowFunction::Cot => 1.0 / fdlibm::tan(x),
                    RowFunction::Asin => fdlibm::asin(x),
                    RowFunction::Acos => fdlibm::acos(x),
                    RowFunction::Atan => fdlibm::atan(x),
                    RowFunction::Log => fdlibm::log(x),
                    RowFunction::Log10 => fdlibm::log10(x),
                    RowFunction::Exp => fdlibm::exp(x),
                    // `Math.toDegrees` and `toRadians`: one multiplication.
                    RowFunction::Degrees => x * 57.29577951308232,
                    RowFunction::Radians => x * 0.017453292519943295,
                    _ => (1.0 - fdlibm::cos(x)) / 2.0,
                }),
                None => return type_error(),
            },
            RowFunction::Atan2 => match (
                number_of(first).map(Number::as_f64),
                arguments.get(1).and_then(number_of).map(Number::as_f64),
            ) {
                (Some(y), Some(x)) => float(fdlibm::atan2(y, x)),
                _ => return type_error(),
            },
            RowFunction::E | RowFunction::Pi => unreachable!("constants returned above"),
            RowFunction::IsNaN => match number_of(first) {
                Some(Number::Float(value)) => QueryValue::Bool(value.is_nan()),
                Some(Number::Integer(_)) => QueryValue::Bool(false),
                None => return type_error(),
            },
            RowFunction::Sign => match number_of(first) {
                Some(number) => {
                    let value = number.as_f64();
                    QueryValue::Property(integer_property(if value > 0.0 {
                        1
                    } else if value < 0.0 {
                        -1
                    } else {
                        0
                    })?)
                }
                None => return type_error(),
            },
            RowFunction::Substring | RowFunction::Left | RowFunction::Right => {
                let (Some(value), Some(first_number)) = (text(0), integer(1)) else {
                    return type_error();
                };
                let chars: Vec<char> = value.chars().collect();
                let count = |value: i128| usize::try_from(value).ok();
                let (start, length) = match self {
                    RowFunction::Substring => (
                        count(first_number),
                        match arguments.get(2) {
                            Some(_) => integer(2).and_then(count),
                            None => Some(usize::MAX),
                        },
                    ),
                    RowFunction::Left => (Some(0), count(first_number)),
                    _ => (
                        count(first_number).map(|length| chars.len().saturating_sub(length)),
                        Some(usize::MAX),
                    ),
                };
                let (Some(start), Some(length)) = (start, length) else {
                    return unsupported(format!(
                        "{}() needs non-negative integers (ExecutionFailed)",
                        self.name()
                    ));
                };
                string(chars.iter().skip(start).take(length).collect())
            }
            RowFunction::Replace => match (text(0), text(1), text(2)) {
                (Some(value), Some(from), Some(to)) => string(value.replace(&from, &to)),
                _ => return type_error(),
            },
            // Neo4j's `split` (`CypherFunctions` and `StringValue`): an empty
            // text is `['']`; a delimiter equal to the whole text gives
            // `['', '']`; an empty delimiter splits into characters (with a
            // list, after deleting the other delimiters); otherwise the
            // delimiter found first cuts, the earlier in the list on a tie.
            RowFunction::Split => {
                let Some(value) = text(0) else {
                    return type_error();
                };
                let delimiters: Vec<String> = match &arguments[1] {
                    QueryValue::List(items) => {
                        let mut delimiters = Vec::with_capacity(items.len());
                        for item in items {
                            match property_of(item) {
                                Some(P::String(delimiter)) => delimiters.push(delimiter),
                                _ if *item == QueryValue::Null => return Ok(QueryValue::Null),
                                _ => return type_error(),
                            }
                        }
                        delimiters
                    }
                    _ => match text(1) {
                        Some(delimiter) => vec![delimiter],
                        None => return type_error(),
                    },
                };
                // ponytail: characters are code points; Neo4j splits one past
                // U+FFFF into its two UTF-16 halves (each sent as `?`).
                let characters = |text: &str| text.chars().map(String::from).collect::<Vec<_>>();
                let pieces = if value.is_empty() {
                    vec![String::new()]
                } else if delimiters.contains(&value) {
                    vec![String::new(), String::new()]
                } else if delimiters.iter().any(String::is_empty) {
                    let mut reduced = value.clone();
                    for delimiter in delimiters.iter().filter(|d| !d.is_empty()) {
                        reduced = reduced.replace(delimiter.as_str(), "");
                    }
                    characters(&reduced)
                } else {
                    let delimiters: Vec<&str> = delimiters.iter().map(String::as_str).collect();
                    cypher_convert::split_by_any(&value, &delimiters)
                };
                QueryValue::List(pieces.into_iter().map(string).collect())
            }
            RowFunction::Reverse => match first {
                QueryValue::List(values) => {
                    QueryValue::List(values.iter().rev().cloned().collect())
                }
                _ => match text(0) {
                    Some(value) => string(value.chars().rev().collect()),
                    None => return type_error(),
                },
            },
            RowFunction::Head | RowFunction::Last => match first {
                QueryValue::List(values) => {
                    let value = if self == RowFunction::Head {
                        values.first()
                    } else {
                        values.last()
                    };
                    value.cloned().unwrap_or(QueryValue::Null)
                }
                _ => return type_error(),
            },
            RowFunction::Tail => match first {
                QueryValue::List(values) => {
                    QueryValue::List(values.iter().skip(1).cloned().collect())
                }
                QueryValue::Null => QueryValue::Null,
                _ => return type_error(),
            },
            RowFunction::Length => match first {
                QueryValue::Path(path) => QueryValue::Count(path.relationships.len() as u64),
                _ => return type_error(),
            },
            RowFunction::Nodes => match first {
                QueryValue::Path(path) => QueryValue::List(
                    path.nodes
                        .iter()
                        .map(|node| QueryValue::Node(Box::new(node.clone())))
                        .collect(),
                ),
                _ => return type_error(),
            },
            RowFunction::StartNode | RowFunction::EndNode => {
                return unsupported(format!(
                    "{}() is answered from the row that binds the node",
                    self.name()
                ))
            }
            RowFunction::Relationships => match first {
                QueryValue::Path(path) => QueryValue::List(
                    path.relationships
                        .iter()
                        .map(|relationship| {
                            QueryValue::Relationship(Box::new(relationship.clone()))
                        })
                        .collect(),
                ),
                _ => return type_error(),
            },
            RowFunction::Coalesce => arguments
                .iter()
                .find(|value| **value != QueryValue::Null)
                .cloned()
                .unwrap_or(QueryValue::Null),
            RowFunction::IsNull => QueryValue::Bool(*first == QueryValue::Null),
            RowFunction::IsNotNull => QueryValue::Bool(*first != QueryValue::Null),
            // Negative indexes count from the end; out of range is null.
            // `m[key]`, `n['name']`, `r[$k]`: a map's entry or a node's or
            // relationship's property, by a computed key.
            RowFunction::ListIndex
                if matches!(
                    first,
                    QueryValue::Map(_) | QueryValue::Node(_) | QueryValue::Relationship(_)
                ) =>
            {
                let key = match arguments.get(1).map(property_of) {
                    Some(Some(VertexPropertyValue::String(key))) => key,
                    _ if arguments.get(1) == Some(&QueryValue::Null) => {
                        return Ok(QueryValue::Null)
                    }
                    _ => return type_error(),
                };
                let property = |properties: &BTreeMap<String, VertexPropertyValue>| {
                    properties.get(&key).map_or(QueryValue::Null, |value| {
                        QueryValue::from_property(value.clone())
                    })
                };
                match first {
                    QueryValue::Map(entries) => {
                        entries.get(&key).cloned().unwrap_or(QueryValue::Null)
                    }
                    QueryValue::Node(node) => property(&node.properties),
                    QueryValue::Relationship(relationship) => property(&relationship.properties),
                    _ => return type_error(),
                }
            }
            RowFunction::AnyTrue
            | RowFunction::AllTrue
            | RowFunction::NoneTrue
            | RowFunction::SingleTrue => {
                let QueryValue::List(values) = first else {
                    return type_error();
                };
                let truth = |value: &QueryValue| match value {
                    QueryValue::Bool(b) | QueryValue::Property(P::Bool(b)) => Some(*b),
                    _ => None,
                };
                let trues = values.iter().filter(|v| truth(v) == Some(true)).count();
                let falses = values.iter().filter(|v| truth(v) == Some(false)).count();
                let nulls = values.len() - trues - falses;
                let three = |value: Option<bool>| {
                    value.map_or(QueryValue::Null, |b| QueryValue::Property(P::Bool(b)))
                };
                three(match self {
                    RowFunction::AnyTrue if trues > 0 => Some(true),
                    RowFunction::AnyTrue if nulls > 0 => None,
                    RowFunction::AnyTrue => Some(false),
                    RowFunction::AllTrue if falses > 0 => Some(false),
                    RowFunction::AllTrue if nulls > 0 => None,
                    RowFunction::AllTrue => Some(true),
                    RowFunction::NoneTrue if trues > 0 => Some(false),
                    RowFunction::NoneTrue if nulls > 0 => None,
                    RowFunction::NoneTrue => Some(true),
                    _ if trues > 1 => Some(false),
                    _ if nulls > 0 => None,
                    _ => Some(trues == 1),
                })
            }
            RowFunction::Range => {
                let (Some(start), Some(end)) = (integer(0), integer(1)) else {
                    return type_error();
                };
                let step = match arguments.get(2) {
                    None => 1,
                    Some(_) => {
                        integer(2).ok_or_else(|| parse_error("range() step must be an integer"))?
                    }
                };
                if step == 0 {
                    return unsupported(
                        "Step argument to 'range()' cannot be zero (ArgumentError)",
                    );
                }
                let count = if (step > 0 && start > end) || (step < 0 && start < end) {
                    0
                } else {
                    ((end - start) / step + 1) as u64
                };
                if count > 1_000_000 {
                    return unsupported("range() would produce more than 1,000,000 values");
                }
                QueryValue::List(
                    (0..count as i128)
                        .map(|i| integer_property(start + i * step).map(QueryValue::Property))
                        .collect::<Result<_>>()?,
                )
            }
            RowFunction::Rand
            | RowFunction::Timestamp
            | RowFunction::RandomUuid
            | RowFunction::ValueType => {
                unreachable!("rand(), timestamp(), randomUUID() and valueType() returned above")
            }
            RowFunction::IsEmpty => match first {
                QueryValue::List(values) => QueryValue::Bool(values.is_empty()),
                QueryValue::Property(VertexPropertyValue::List(values)) => {
                    QueryValue::Bool(values.is_empty())
                }
                QueryValue::Property(VertexPropertyValue::String(value)) => {
                    QueryValue::Bool(value.is_empty())
                }
                QueryValue::Map(entries) => QueryValue::Bool(entries.is_empty()),
                QueryValue::Node(node) => QueryValue::Bool(node.properties.is_empty()),
                QueryValue::Relationship(relationship) => {
                    QueryValue::Bool(relationship.properties.is_empty())
                }
                _ => return type_error(),
            },
            RowFunction::ListSlice => {
                let QueryValue::List(values) = first else {
                    return type_error();
                };
                let len = values.len() as i128;
                let bound = |index: usize, default: i128| -> Option<i128> {
                    match arguments.get(index) {
                        None | Some(QueryValue::Null) => Some(default),
                        Some(value) => match number_of(value) {
                            Some(Number::Integer(i)) => {
                                Some(if i < 0 { (len + i).max(0) } else { i.min(len) })
                            }
                            _ => None,
                        },
                    }
                };
                let (Some(from), Some(to)) = (bound(1, 0), bound(2, len)) else {
                    return type_error();
                };
                if from >= to {
                    QueryValue::List(Vec::new())
                } else {
                    QueryValue::List(values[from as usize..to as usize].to_vec())
                }
            }
            RowFunction::ListIndex => {
                let (QueryValue::List(values), Some(index)) = (first, integer(1)) else {
                    return type_error();
                };
                let len = values.len() as i128;
                let index = if index < 0 { len + index } else { index };
                usize::try_from(index)
                    .ok()
                    .and_then(|index| values.get(index))
                    .cloned()
                    .unwrap_or(QueryValue::Null)
            }
        })
    }
}

impl RowArithmeticOp {
    /// `date + duration`, `duration * 2`, …: `None` when neither side is
    /// temporal.
    fn apply_temporal(
        self,
        left: &VertexPropertyValue,
        right: &VertexPropertyValue,
    ) -> Option<std::result::Result<VertexPropertyValue, String>> {
        use VertexPropertyValue as P;
        if !temporal::is_temporal(left) && !temporal::is_temporal(right) {
            return None;
        }
        let factor = |value: &P| match value {
            P::Integer(value) => i64::try_from(*value).ok().map(temporal::Factor::Integer),
            P::SignedInteger(value) => Some(temporal::Factor::Integer(*value)),
            P::Float(value) => Some(temporal::Factor::Float(value.0)),
            _ => None,
        };
        let overflow = || "duration arithmetic overflowed".to_string();
        let wrong = || {
            Err(format!(
                "{} does not apply to these temporal values",
                self.symbol()
            ))
        };
        Some(match (self, left, right) {
            (RowArithmeticOp::Add, ..) => temporal::add(left, right)?,
            (RowArithmeticOp::Subtract, ..) => temporal::subtract(left, right)?,
            (RowArithmeticOp::Multiply, P::Duration(duration), number)
            | (RowArithmeticOp::Multiply, number, P::Duration(duration)) => match factor(number) {
                Some(factor) => duration
                    .multiply(factor)
                    .map(P::Duration)
                    .ok_or_else(overflow),
                None => wrong(),
            },
            (RowArithmeticOp::Divide, P::Duration(duration), number) => match factor(number) {
                Some(temporal::Factor::Integer(0)) => Err("division by zero".to_string()),
                Some(temporal::Factor::Integer(divisor)) => duration
                    .divide(divisor as f64)
                    .map(P::Duration)
                    .ok_or_else(overflow),
                Some(temporal::Factor::Float(divisor)) => duration
                    .divide(divisor)
                    .map(P::Duration)
                    .ok_or_else(overflow),
                None => wrong(),
            },
            _ => wrong(),
        })
    }

    fn symbol(self) -> &'static str {
        match self {
            RowArithmeticOp::Add => "+",
            RowArithmeticOp::Subtract => "-",
            RowArithmeticOp::Multiply => "*",
            RowArithmeticOp::Divide => "/",
            RowArithmeticOp::Modulo => "%",
            RowArithmeticOp::Power => "^",
        }
    }

    /// Cypher arithmetic: integers stay integers (overflow and division by
    /// zero are errors), a float makes a float, `+` with a string
    /// concatenates, and null gives null.
    pub fn apply(self, left: &QueryValue, right: &QueryValue) -> Result<QueryValue> {
        if *left == QueryValue::Null || *right == QueryValue::Null {
            return Ok(QueryValue::Null);
        }
        // `+` with a list concatenates: list + list, list + x, x + list.
        if self == RowArithmeticOp::Add {
            match (left, right) {
                (QueryValue::List(a), QueryValue::List(b)) => {
                    return Ok(QueryValue::List(a.iter().chain(b).cloned().collect()));
                }
                (QueryValue::List(a), x) => {
                    return Ok(QueryValue::List(
                        a.iter()
                            .cloned()
                            .chain(std::iter::once(x.clone()))
                            .collect(),
                    ));
                }
                (x, QueryValue::List(b)) => {
                    return Ok(QueryValue::List(
                        std::iter::once(x.clone())
                            .chain(b.iter().cloned())
                            .collect(),
                    ));
                }
                _ => {}
            }
        }
        if let (Some(l), Some(r)) = (property_of(left), property_of(right)) {
            if let Some(result) = self.apply_temporal(&l, &r) {
                return result.map(QueryValue::Property).or_else(unsupported);
            }
        }
        if self == RowArithmeticOp::Add {
            let as_text = |value: &QueryValue| match property_of(value) {
                Some(VertexPropertyValue::String(text)) => Some((text, true)),
                Some(other) if number_of(value).is_some() => Some((cypher_string(&other), false)),
                _ => None,
            };
            if let (Some((left, left_text)), Some((right, right_text))) =
                (as_text(left), as_text(right))
            {
                if left_text || right_text {
                    return Ok(QueryValue::Property(VertexPropertyValue::String(
                        left + &right,
                    )));
                }
            }
        }
        let (Some(left), Some(right)) = (number_of(left), number_of(right)) else {
            return unsupported(format!(
                "{} applies to numbers, and + also to strings (TypeError)",
                self.symbol()
            ));
        };
        if self == RowArithmeticOp::Power {
            return Ok(QueryValue::Float(QueryFloat(
                left.as_f64().powf(right.as_f64()),
            )));
        }
        if let (Number::Integer(left), Number::Integer(right)) = (left, right) {
            let value = match self {
                RowArithmeticOp::Add => left.checked_add(right),
                RowArithmeticOp::Subtract => left.checked_sub(right),
                RowArithmeticOp::Multiply => left.checked_mul(right),
                RowArithmeticOp::Divide | RowArithmeticOp::Modulo if right == 0 => {
                    return unsupported("/ by zero (ArithmeticError)");
                }
                // Java's `/` wraps: -2^63 / -1 is -2^63 (no exception).
                RowArithmeticOp::Divide => match (i64::try_from(left), i64::try_from(right)) {
                    (Ok(left), Ok(right)) => Some(i128::from(left.wrapping_div(right))),
                    _ => left.checked_div(right),
                },
                RowArithmeticOp::Modulo => left.checked_rem(right),
                RowArithmeticOp::Power => unreachable!("power returned above"),
            };
            return match value {
                Some(value) => Ok(QueryValue::Property(integer_property(value)?)),
                None => unsupported("long overflow (ArithmeticError)"),
            };
        }
        let (left, right) = (left.as_f64(), right.as_f64());
        Ok(QueryValue::Float(QueryFloat(match self {
            RowArithmeticOp::Add => left + right,
            RowArithmeticOp::Subtract => left - right,
            RowArithmeticOp::Multiply => left * right,
            RowArithmeticOp::Divide => left / right,
            RowArithmeticOp::Modulo => left % right,
            RowArithmeticOp::Power => left.powf(right),
        })))
    }
}

#[derive(Clone, Copy)]
enum Number {
    Integer(i128),
    Float(f64),
}

impl Number {
    fn as_f64(self) -> f64 {
        match self {
            Number::Integer(value) => value as f64,
            Number::Float(value) => value,
        }
    }
}

/// A scalar as the property value it is, whatever wrapper holds it.
pub(crate) fn property_of(value: &QueryValue) -> Option<VertexPropertyValue> {
    match value {
        QueryValue::Property(value) => Some(value.clone()),
        QueryValue::VertexId(value) | QueryValue::Count(value) => {
            Some(VertexPropertyValue::Integer(*value))
        }
        QueryValue::Float(value) => Some(VertexPropertyValue::Float(*value)),
        QueryValue::Bool(value) => Some(VertexPropertyValue::Bool(*value)),
        _ => None,
    }
}

fn number_of(value: &QueryValue) -> Option<Number> {
    match property_of(value)? {
        VertexPropertyValue::Integer(value) => Some(Number::Integer(i128::from(value))),
        VertexPropertyValue::SignedInteger(value) => Some(Number::Integer(i128::from(value))),
        VertexPropertyValue::Float(value) => Some(Number::Float(value.0)),
        _ => None,
    }
}

/// A Cypher integer: 64-bit signed, as in Neo4j. A result outside it is an
/// overflow; the u64 holding non-negative ones used to take anything up to
/// 2^64, so `9223372036854775807 + 1 > 0` answered true, and a SET stored a
/// value no client could read back.
fn integer_property(value: i128) -> Result<VertexPropertyValue> {
    match i64::try_from(value) {
        Ok(value) if value >= 0 => Ok(VertexPropertyValue::Integer(value as u64)),
        Ok(value) => Ok(VertexPropertyValue::SignedInteger(value)),
        Err(_) => unsupported("long overflow (ArithmeticError)"),
    }
}

/// A float as an integer the way Neo4j converts one (Java's `(long)`): the
/// fraction truncated, and past the range the nearest bound.
fn saturating_integer(value: f64) -> VertexPropertyValue {
    let value = value.trunc() as i64;
    if value >= 0 {
        VertexPropertyValue::Integer(value as u64)
    } else {
        VertexPropertyValue::SignedInteger(value)
    }
}

/// `toString` and string concatenation of a scalar: a float as Java prints
/// it (`1.0E20`), as Neo4j does.
fn cypher_string(value: &VertexPropertyValue) -> String {
    match value {
        VertexPropertyValue::Integer(value) => value.to_string(),
        VertexPropertyValue::SignedInteger(value) => value.to_string(),
        VertexPropertyValue::Float(value) => cypher_convert::java_double_string(value.0),
        VertexPropertyValue::Bool(value) => value.to_string(),
        VertexPropertyValue::String(value) => value.clone(),
        temporal => temporal::to_cypher_string(temporal).unwrap_or_default(),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowComparisonOp {
    Eq,
    Ne,
    Lt,
    Gt,
    Lte,
    Gte,
}

pub fn parse_opencypher_row_query(query: &str) -> Result<ParsedRowQuery> {
    parse_opencypher_row_query_with_parameters(query, &BTreeMap::new())
}

pub fn parse_opencypher_row_query_with_parameters(
    query: &str,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<ParsedRowQuery> {
    if query_might_contain_union(query) {
        if let Some(union) = split_top_level_union(query)? {
            let mut parsed = with_parsed_cypher_union(query, &union, |arms, union_all| {
                lower_independently_parsed_union_arms(arms, union_all, parameters)
            })?;
            mark_variable_length_semantics(&mut parsed);
            return Ok(parsed);
        }
    }
    let mut parsed = with_parsed_cypher(query, |parsed| parsed.lower_row_query(parameters))?;
    mark_variable_length_semantics(&mut parsed);
    Ok(parsed)
}

/// Decides, per variable-length MATCH pattern, between one row per trail
/// (Cypher's semantics: Neo4j returns every path with no relationship twice)
/// and one row per reachable endpoint, which the BFS and GraphBLAS kernels
/// compute in polynomial time. Endpoints suffice only when no relationship
/// list is bound, the minimum length is at most one (see below), and the
/// query cannot tell how many rows a pattern produced:
/// no WITH stage or UNION, and either `RETURN DISTINCT` or aggregates that
/// ignore duplicates (`count(DISTINCT)`, `collect(DISTINCT)`, `min`, `max`).
pub(crate) fn mark_variable_length_semantics(query: &mut ParsedRowQuery) {
    let insensitive = query.with_stages.is_empty()
        && query.union_arms.is_empty()
        && (query.distinct || {
            let mut aggregates = query.projections.iter().filter(|projection| {
                matches!(
                    projection,
                    RowProjection::CountAll | RowProjection::Aggregate { .. }
                )
            });
            let mut any = false;
            let duplicate_blind = aggregates.all(|projection| {
                any = true;
                matches!(
                    projection,
                    RowProjection::Aggregate {
                        function: RowAggregateFunction::CountDistinct
                            | RowAggregateFunction::CollectDistinct
                            | RowAggregateFunction::Min
                            | RowAggregateFunction::Max,
                        ..
                    }
                )
            });
            any && duplicate_blind
        });
    let mark = |patterns: &mut Vec<RowPattern>, insensitive: bool| {
        for pattern in patterns {
            let edge = match pattern {
                RowPattern::Edge(edge)
                | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) => edge,
                RowPattern::Node(_) => continue,
            };
            // A walk the BFS follows shortens to a trail between the same
            // ends, so their endpoint sets agree, but only while the shorter
            // trail still meets the minimum: `*2..` can reach a vertex by a
            // walk whose every trail is one hop.
            if let Some((min_hops, _)) = edge.hop_range {
                edge.distinct_endpoints = insensitive && edge.binding.is_none() && min_hops <= 1;
            }
        }
    };
    mark(&mut query.patterns, insensitive);
    for group in &mut query.pattern_groups {
        mark(&mut group.patterns, insensitive);
    }
    for stage in &mut query.with_stages {
        for group in &mut stage.then_match {
            mark(&mut group.patterns, false);
        }
    }
    for arm in &mut query.union_arms {
        mark_variable_length_semantics(arm);
    }
    mark_relationship_identities(query);
}

/// Marks the unnamed relationship patterns whose identity Cypher's
/// uniqueness (a relationship at most once per MATCH) needs: those another
/// relationship pattern of the same clause could bind too, its types
/// overlapping theirs. Unmarked, an unnamed pattern skips the relationship
/// records on a type without parallel relationships and binds the edge with
/// no relationship id, which never equals the id a named pattern reads for
/// the same relationship: `MATCH ()-[r1]->()<--()` paired `r1` with itself
/// (TCK Match8 [3]: 1,216 for 776). Conservative: predicates that would keep
/// two patterns apart are not consulted, so a marked pattern may read
/// records it did not strictly need, never the reverse.
pub(crate) fn mark_relationship_identities(query: &mut ParsedRowQuery) {
    mark_clause_identities(&mut query.patterns);
    for group in &mut query.pattern_groups {
        mark_clause_identities(&mut group.patterns);
    }
    for stage in &mut query.with_stages {
        for group in &mut stage.then_match {
            mark_clause_identities(&mut group.patterns);
        }
    }
}

fn relationship_pattern_types(pattern: &RowPattern) -> Option<Option<Vec<&str>>> {
    match pattern {
        RowPattern::Node(_) => None,
        RowPattern::Edge(edge) => Some(Some(vec![edge.edge_type.as_str()])),
        RowPattern::EdgeAlternatives(alternatives) => Some(
            alternatives
                .edge_types
                .as_ref()
                .map(|types| types.iter().map(String::as_str).collect()),
        ),
    }
}
fn relationship_types_overlap(a: &Option<Vec<&str>>, b: &Option<Vec<&str>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.iter().any(|ty| b.contains(ty)),
        _ => true,
    }
}
fn mark_clause_identities(patterns: &mut [RowPattern]) {
    let shapes: Vec<Option<Option<Vec<String>>>> = patterns
        .iter()
        .map(|pattern| {
            relationship_pattern_types(pattern)
                .map(|types| types.map(|t| t.into_iter().map(str::to_string).collect()))
        })
        .collect();
    let needed: Vec<bool> = (0..patterns.len())
        .map(|index| {
            let Some(mine) = &shapes[index] else {
                return false;
            };
            let mine = mine
                .as_ref()
                .map(|t| t.iter().map(String::as_str).collect());
            shapes.iter().enumerate().any(|(other, theirs)| {
                other != index
                    && theirs.as_ref().is_some_and(|theirs| {
                        let theirs = theirs
                            .as_ref()
                            .map(|t| t.iter().map(String::as_str).collect());
                        relationship_types_overlap(&mine, &theirs)
                    })
            })
        })
        .collect();
    for (pattern, needed) in patterns.iter_mut().zip(needed) {
        let edge = match pattern {
            RowPattern::Edge(edge)
            | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) => edge,
            RowPattern::Node(_) => continue,
        };
        edge.identity_needed = needed;
        // Endpoint reachability binds no relationships, so uniqueness against
        // the overlapping pattern would go unchecked: `(a)-[:T]->(b)-[:T*1..2]->(c)
        // RETURN DISTINCT c` must not walk back over `a`'s relationship.
        if needed {
            edge.distinct_endpoints = false;
        }
    }
}

pub fn parse_opencypher_mutation_query_with_parameters(
    query: &str,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<ParsedMutationQuery>> {
    let mut parsed = with_parsed_cypher(query, |parsed| parsed.lower_mutation_query(parameters))?;
    if let Some(mutation) = parsed.as_mut() {
        mark_write_trails(mutation);
        mark_clause_identities(&mut mutation.patterns);
        for query in [mutation.source.as_deref_mut(), mutation.tail.as_deref_mut()]
            .into_iter()
            .flatten()
        {
            mark_relationship_identities(query);
        }
    }
    Ok(parsed)
}

/// Every variable-length pattern a write reads, and its tail, gets trail
/// semantics: one row per path, as Cypher defines it. Patterns are built
/// endpoint-only (`distinct_endpoints`), which only a read whose answer
/// cannot see duplicates may keep (`mark_variable_length_semantics`), and
/// nothing marked a write's: `MATCH (a)-[:T*1..2]->(b) CREATE (:X)` created
/// one node per reachable `b` where Neo4j creates one per path, `SET b.n =
/// b.n + 1` counted once a node two paths reach, and a path or relationship
/// list bound there held only its two ends (`nodes(p)` without the middle
/// node, `relationships(p)` a relationship that does not exist).
fn mark_write_trails(mutation: &mut ParsedMutationQuery) {
    fn trails(patterns: &mut [RowPattern]) {
        for pattern in patterns {
            if let RowPattern::Edge(edge)
            | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) = pattern
            {
                if edge.hop_range.is_some() {
                    edge.distinct_endpoints = false;
                }
            }
        }
    }
    fn query_trails(query: &mut ParsedRowQuery) {
        trails(&mut query.patterns);
        for group in &mut query.pattern_groups {
            trails(&mut group.patterns);
        }
        for stage in &mut query.with_stages {
            for group in &mut stage.then_match {
                trails(&mut group.patterns);
            }
        }
        for arm in &mut query.union_arms {
            query_trails(arm);
        }
    }
    trails(&mut mutation.patterns);
    for query in [mutation.source.as_deref_mut(), mutation.tail.as_deref_mut()]
        .into_iter()
        .flatten()
    {
        query_trails(query);
    }
    for action in &mut mutation.actions {
        if let RowMutationAction::WritePipeline(pipeline) = action {
            for query in [pipeline.source.as_deref_mut(), pipeline.tail.as_deref_mut()]
                .into_iter()
                .flatten()
            {
                query_trails(query);
            }
        }
    }
}

/// One segment of a statement in write segments (`split_write_segments`):
/// its text, and the variables in scope where it starts, with their kinds,
/// which its leading `WITH` reads from the rows the segment before produced
/// (a carried node is one the segment's writes refer to, not a new one).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct WriteSegment {
    pub(crate) text: String,
    pub(crate) carried: BTreeMap<String, VariableKind>,
}

thread_local! {
    /// The variables a statement segment being lowered starts with
    /// (`parse_write_segment`): its clauses are checked as the rest of the
    /// statement they belong to, not as a statement of their own.
    static SEGMENT_SCOPE: std::cell::RefCell<Option<BTreeMap<String, VariableKind>>> =
        const { std::cell::RefCell::new(None) };
}

/// `parse_opencypher_mutation_query_with_parameters` for one write segment.
pub(crate) fn parse_write_segment(
    segment: &WriteSegment,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<ParsedMutationQuery>> {
    let previous = SEGMENT_SCOPE.with(|scope| scope.replace(Some(segment.carried.clone())));
    let parsed = parse_opencypher_mutation_query_with_parameters(&segment.text, parameters);
    SEGMENT_SCOPE.with(|scope| *scope.borrow_mut() = previous);
    parsed
}

/// A statement whose clauses read what its earlier clauses wrote, split into
/// segments that each end in writes (`CREATE … WITH … MERGE … WITH … CREATE`):
/// a segment starts at a `WITH` after writes when writes follow it. `None`
/// for a statement of one segment. The segments are statements of their own
/// (one parse each), run in order in one transaction, each seeded with the
/// rows the one before produced.
pub(crate) fn split_write_segments(query: &str) -> Result<Option<Vec<WriteSegment>>> {
    split_write_segments_with(query, false)
}

/// A statement led by a lone `MERGE` the patternless MERGE refuses (`SET
/// n.m = n.m + 1`, `ON MATCH SET n.c = n.c + 1`: only literals are
/// written there), as the same statement over one row (`UNWIND [0] AS …`),
/// which the general write path runs, reading the merged node. `None` when
/// the statement does not start with MERGE, or projects `*` (the hidden row
/// variable would be one of its columns). A refusal fallback only: a
/// statement that runs as it is keeps its route.
pub(crate) fn single_row_merge_statement(query: &str) -> Option<String> {
    let upper = query.to_ascii_uppercase();
    if !upper.trim_start().starts_with("MERGE") {
        return None;
    }
    let projects_star = ["RETURN", "WITH"].iter().any(|clause| {
        upper.match_indices(clause).any(|(at, _)| {
            let rest = upper[at + clause.len()..].trim_start();
            let rest = rest.strip_prefix("DISTINCT").map_or(rest, str::trim_start);
            rest.starts_with('*')
        })
    });
    (!projects_star).then(|| format!("UNWIND [0] AS `{SINGLE_ROW_VARIABLE}` {query}"))
}

/// The row variable `single_row_merge_statement` introduces.
const SINGLE_ROW_VARIABLE: &str = "  hydradb single row";

/// The segments a write statement runs as: `split_write_segments`, unless
/// one of them is refused as it is (`parse` gives `UnsupportedQuery`) and
/// splitting after a MERGE too (`split_write_segments_implicit`) gives
/// segments none of which is: a refusal fallback, as for a whole statement,
/// so a statement that runs as it is keeps its segments.
pub(crate) fn plan_write_segments(
    query: &str,
    parse: impl Fn(&WriteSegment) -> Result<Option<ParsedMutationQuery>>,
) -> Result<Option<Vec<WriteSegment>>> {
    let Some(segments) = split_write_segments(query)? else {
        return Ok(None);
    };
    let refused = |segments: &[WriteSegment]| {
        segments
            .iter()
            .any(|segment| matches!(parse(segment), Err(GraphError::UnsupportedQuery { .. })))
    };
    if !refused(&segments) {
        return Ok(Some(segments));
    }
    Ok(match split_write_segments_implicit(query)? {
        Some(implicit) if !refused(&implicit) => Some(implicit),
        _ => Some(segments),
    })
}

/// `split_write_segments`, also splitting after a MERGE at the next clause
/// that is not SET, WITH or RETURN (`MERGE … CREATE …` as
/// `MERGE … WITH * CREATE …`). Only a fallback, for a statement no other
/// route takes: a statement that runs as it is keeps its route (the template
/// pipeline keeps relationship counts the kernel relies on).
pub(crate) fn split_write_segments_implicit(query: &str) -> Result<Option<Vec<WriteSegment>>> {
    split_write_segments_with(query, true)
}

fn split_write_segments_with(
    query: &str,
    implicit_splits: bool,
) -> Result<Option<Vec<WriteSegment>>> {
    with_parsed_cypher(query, |parsed| unsafe {
        // The text the AST's offsets index (prepared and regrouped).
        let text = &parsed.text;
        if sys::cypher_parse_result_ndirectives(parsed.result) != 1 {
            return Ok(None);
        }
        let statement = checked_node(sys::cypher_parse_result_get_directive(parsed.result, 0))?;
        if !is_instance(statement, sys::CYPHER_AST_STATEMENT) {
            return Ok(None);
        }
        let query = checked_node(sys::cypher_ast_statement_get_body(statement))?;
        if !is_instance(query, sys::CYPHER_AST_QUERY) {
            return Ok(None);
        }
        let clauses = (0..sys::cypher_ast_query_nclauses(query))
            .map(|idx| checked_node(sys::cypher_ast_query_get_clause(query, idx)))
            .collect::<Result<Vec<_>>>()?;
        let writes = |clause: *const AstNode| {
            [
                sys::CYPHER_AST_CREATE,
                sys::CYPHER_AST_MERGE,
                sys::CYPHER_AST_SET,
                sys::CYPHER_AST_DELETE,
                sys::CYPHER_AST_REMOVE,
            ]
            .into_iter()
            .any(|kind| is_instance(clause, kind))
        };
        let mut starts = vec![0usize];
        // Segments that start at a clause rather than at a WITH: a MERGE runs
        // only before SET, WITH or RETURN, and Cypher's clauses each run on
        // the rows the one before produced, so `MERGE … CREATE …` is
        // `MERGE … WITH * CREATE …`. Such a segment's text gets that `WITH *`.
        let mut implicit = BTreeSet::new();
        let mut wrote = false;
        for (index, clause) in clauses.iter().enumerate() {
            if is_instance(*clause, sys::CYPHER_AST_WITH)
                && wrote
                && clauses[index + 1..].iter().any(|later| writes(*later))
            {
                starts.push(index);
                wrote = false;
            } else if implicit_splits
                && index > 0
                && ((is_instance(clauses[index - 1], sys::CYPHER_AST_MERGE)
                    && ![
                        sys::CYPHER_AST_SET,
                        sys::CYPHER_AST_WITH,
                        sys::CYPHER_AST_RETURN,
                    ]
                    .into_iter()
                    .any(|kind| is_instance(*clause, kind)))
                    // `CREATE … MERGE …` as `CREATE … WITH * MERGE …`: the
                    // MERGE sees what the CREATE wrote (TCK Merge1 [7], [12]);
                    // so does a DELETE or REMOVE (`CREATE (n) DELETE n`,
                    // TCK Delete4 [3]).
                    || (is_instance(clauses[index - 1], sys::CYPHER_AST_CREATE)
                        && [
                            sys::CYPHER_AST_MERGE,
                            sys::CYPHER_AST_DELETE,
                            sys::CYPHER_AST_REMOVE,
                        ]
                        .into_iter()
                        .any(|kind| is_instance(*clause, kind))))
            {
                starts.push(index);
                implicit.insert(index);
                wrote = false;
            }
            wrote |= writes(*clause);
        }
        if starts.len() < 2 {
            return Ok(None);
        }
        // The statement's variables are checked once, whole, as written; a
        // segment then starts from the scope the clauses before it leave.
        check_variable_kinds(&clauses)?;
        let offset = |clause: *const AstNode| {
            usize::try_from(sys::cypher_astnode_range(clause).start.offset).unwrap_or(usize::MAX)
        };
        let mut segments = Vec::with_capacity(starts.len());
        for (position, start) in starts.iter().enumerate() {
            let from = if position == 0 {
                0
            } else {
                offset(clauses[*start])
            };
            let to = match starts.get(position + 1) {
                Some(next) => offset(clauses[*next]),
                None => text.len(),
            };
            let segment = text.get(from..to).ok_or_else(|| {
                parse_error("a statement segment does not fall on a character boundary")
            })?;
            let segment = segment.trim();
            let carried = variable_scope(&clauses[..*start])?;
            // Only names a query can write: an anonymous node's hidden name
            // (`\0…`) is not carried, and would put a NUL in the text.
            let named_out = |carried: &BTreeMap<String, VariableKind>| {
                let names = carried
                    .keys()
                    .filter(|name| visible_variable(name))
                    .map(|name| format!("`{}`", name.replace('`', "``")))
                    .collect::<Vec<_>>();
                if names.is_empty() {
                    // Hidden from `RETURN *` and from names a query can
                    // write, and free of the NUL the anonymous prefix holds.
                    format!(
                        "0 AS `{}rows`",
                        crate::query::cypher_rewrite::GENERATED_VARIABLE_PREFIX
                    )
                } else {
                    names.join(", ")
                }
            };
            // A segment opening with `WITH *`: its variables named out, as an
            // implicit split's are, so the segment carries them as values
            // (`CREATE (a {num: 1}) WITH * MERGE (b {v: a.num})` read `a`
            // unhydrated); `WITH DISTINCT *` is left as written.
            let star_text = (*start > 0
                && is_instance(clauses[*start], sys::CYPHER_AST_WITH)
                && sys::cypher_ast_with_has_include_existing(clauses[*start])
                && !sys::cypher_ast_with_is_distinct(clauses[*start]))
            .then(|| {
                let rest = segment.get(4..).unwrap_or_default();
                let trimmed = rest.trim_start();
                (segment
                    .get(..4)
                    .is_some_and(|w| w.eq_ignore_ascii_case("WITH"))
                    && trimmed.starts_with('*'))
                .then(|| format!("WITH {}{}", named_out(&carried), &trimmed[1..]))
            })
            .flatten();
            segments.push(WriteSegment {
                text: if let Some(text) = star_text {
                    text
                } else if implicit.contains(start) {
                    // Every variable in scope, as itself (`WITH *` named out);
                    // with none, one hidden column keeps the rows.
                    format!("WITH {} {segment}", named_out(&carried))
                } else {
                    segment.to_string()
                },
                carried,
            });
        }
        Ok(Some(segments))
    })
}

#[cfg(feature = "client-api")]
pub(crate) fn parse_opencypher_unwind_batch(query: &str) -> Result<Option<ParsedUnwindBatch>> {
    if starts_with_non_unwind_clause(query) {
        return Ok(None);
    }
    with_parsed_cypher(query, ParsedCypher::lower_unwind_batch)
}

#[cfg(feature = "client-api")]
fn starts_with_non_unwind_clause(query: &str) -> bool {
    const NON_UNWIND_CLAUSES: &[&str] = &[
        "CALL", "CREATE", "DROP", "MATCH", "MERGE", "OPTIONAL", "REMOVE", "RETURN", "SET", "SHOW",
        "WITH",
    ];
    let query = query.trim_start();
    NON_UNWIND_CLAUSES.iter().any(|keyword| {
        query
            .get(..keyword.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(keyword))
            && query[keyword.len()..]
                .chars()
                .next()
                .is_none_or(|next| next.is_ascii_whitespace() || matches!(next, '(' | '[' | '{'))
    })
}

/// A procedure answered from the indexes' key families rather than by
/// matching a pattern.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CatalogProcedure {
    Labels,
    RelationshipTypes,
    PropertyKeys,
    Components,
    /// `SHOW INDEXES` (`cypher_rewrite::rewrite_show`).
    ShowIndexes,
    /// `SHOW CONSTRAINTS`.
    ShowConstraints,
}

impl CatalogProcedure {
    /// Every column the procedure yields, in Neo4j's order.
    pub(crate) fn columns(self) -> &'static [&'static str] {
        match self {
            Self::Labels => &["label"],
            Self::RelationshipTypes => &["relationshipType"],
            Self::PropertyKeys => &["propertyKey"],
            Self::Components => &["name", "versions", "edition"],
            Self::ShowIndexes => &[
                "id",
                "name",
                "state",
                "populationPercent",
                "type",
                "entityType",
                "labelsOrTypes",
                "properties",
                "indexProvider",
                "owningConstraint",
                "lastRead",
                "readCount",
                "trackedSince",
                "options",
                "failureMessage",
                "createStatement",
            ],
            Self::ShowConstraints => &[
                "id",
                "name",
                "type",
                "entityType",
                "labelsOrTypes",
                "properties",
                "ownedIndex",
                "propertyType",
                "options",
                "createStatement",
            ],
        }
    }

    /// The columns a `SHOW` without `YIELD` returns: Neo4j's first twelve
    /// (indexes) or eight (constraints).
    pub(crate) fn default_columns(self) -> &'static [&'static str] {
        let columns = self.columns();
        match self {
            Self::ShowIndexes => &columns[..12],
            Self::ShowConstraints => &columns[..8],
            _ => columns,
        }
    }
}

/// Statements answered without the pattern engine: a constant `RETURN` (the
/// health check connection pools send) and the catalog procedures tools call
/// on connect.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum CatalogQuery {
    Constant {
        columns: Vec<QueryColumn>,
        row: QueryRow,
    },
    /// `yielded` is the procedure's columns, or the `YIELD`ed subset in order.
    Procedure {
        procedure: CatalogProcedure,
        yielded: Vec<String>,
    },
}

impl CatalogQuery {
    /// The columns a client is told before execution (Bolt `RUN`'s `fields`).
    #[cfg(feature = "client-api")]
    pub(crate) fn columns(&self) -> Vec<QueryColumn> {
        match self {
            Self::Constant { columns, .. } => columns.clone(),
            Self::Procedure { yielded, .. } => yielded.iter().map(QueryColumn::new).collect(),
        }
    }
}

pub(crate) fn parse_catalog_query(
    query: &str,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<CatalogQuery>> {
    let head = query.trim_start();
    let starts_with = |keyword: &str| {
        head.get(..keyword.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(keyword))
    };
    if !starts_with("RETURN") && !starts_with("CALL") && !starts_with("SHOW") {
        return Ok(None);
    }
    with_parsed_cypher(query, |parsed| parsed.catalog_query(parameters))
}

#[cfg(feature = "client-api")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StatementMode {
    Explain,
    Profile,
}

/// `EXPLAIN …` / `PROFILE …`: the mode and the statement after it.
#[cfg(feature = "client-api")]
pub(crate) fn split_statement_mode(query: &str) -> Option<(StatementMode, &str)> {
    let head = query.trim_start();
    for (keyword, mode) in [
        ("EXPLAIN", StatementMode::Explain),
        ("PROFILE", StatementMode::Profile),
    ] {
        let rest = head
            .get(..keyword.len())
            .filter(|prefix| prefix.eq_ignore_ascii_case(keyword))
            .map(|_| &head[keyword.len()..]);
        if let Some(rest) = rest.filter(|rest| rest.starts_with(|c: char| c.is_whitespace())) {
            return Some((mode, rest.trim_start()));
        }
    }
    None
}

pub(crate) fn classify_opencypher_query_access(query: &str) -> Result<OpenCypherQueryAccess> {
    if super::path_procedure::is_native_path_procedure(query) {
        return Ok(OpenCypherQueryAccess::Read);
    }
    if crate::query::cypher_rewrite::parse_schema_ddl(query).is_some() {
        return Ok(OpenCypherQueryAccess::Write);
    }
    if parse_catalog_query(query, &BTreeMap::new())?.is_some() {
        return Ok(OpenCypherQueryAccess::Read);
    }
    if let Some(pipeline) = parse_catalog_pipeline(query)? {
        return classify_opencypher_query_access(&pipeline.query(&[])?);
    }
    if query_might_contain_union(query) {
        if let Some(union) = split_top_level_union(query)? {
            return with_parsed_cypher_union(query, &union, |arms, _| {
                for arm in arms {
                    if arm.query_access()? != OpenCypherQueryAccess::Read {
                        return unsupported("UNION only supports read queries");
                    }
                }
                Ok(OpenCypherQueryAccess::Read)
            });
        }
    }
    with_parsed_cypher(query, ParsedCypher::query_access)
}

struct ParsedCypherEntry {
    query: String,
    parsed: ParsedCypher,
    /// Computed once, next to the parse it describes. Recomputing a shape hash
    /// on every span would be a second scan of the query text on the hot path
    /// for a value that cannot change.
    fingerprint: String,
}

struct ParsedCypherUnionEntry {
    query: String,
    arms: Vec<ParsedCypher>,
    union_all: bool,
    fingerprint: String,
}

#[derive(Default)]
struct ParsedCypherThreadCache {
    entries: VecDeque<ParsedCypherEntry>,
}

#[derive(Default)]
struct ParsedCypherUnionThreadCache {
    entries: VecDeque<ParsedCypherUnionEntry>,
}

thread_local! {
    static PARSED_CYPHER_UNION_THREAD_CACHE: RefCell<ParsedCypherUnionThreadCache> =
        RefCell::new(ParsedCypherUnionThreadCache::default());
}

#[derive(Debug, Eq, PartialEq)]
struct TopLevelUnion<'a> {
    arms: Vec<&'a str>,
    union_all: bool,
}

#[inline]
fn query_might_contain_union(query: &str) -> bool {
    query.as_bytes().windows(5).any(|window| {
        window[0].eq_ignore_ascii_case(&b'U')
            && window[1].eq_ignore_ascii_case(&b'N')
            && window[2].eq_ignore_ascii_case(&b'I')
            && window[3].eq_ignore_ascii_case(&b'O')
            && window[4].eq_ignore_ascii_case(&b'N')
    })
}

// Each UNION arm is parsed as its own statement. This began as a workaround for
// long UNION queries failing to parse; the cause was `cypher_uparse` losing
// its place past 1 KiB (see `ParsedCypher::parse`), now avoided for every
// statement. Union execution still takes the arms as separate parses, so
// segment only lexical top-level separators and let libcypher-parser validate
// every complete arm.
fn split_top_level_union(query: &str) -> Result<Option<TopLevelUnion<'_>>> {
    let bytes = query.as_bytes();
    let mut separators = Vec::new();
    let mut delimiters = Vec::new();
    let mut index = 0;
    // Last byte of the previous token. Comments and whitespace are not tokens,
    // so `n./* c */union` still sees the `.` before `union` and is not a UNION
    // (upstream 65c4e5f): a property, label or parameter named `union` after a
    // comment split the query in two.
    let mut previous_token = None;

    while index < bytes.len() {
        match bytes[index] {
            b'\'' | b'"' | b'`' => {
                previous_token = Some(bytes[index]);
                index = skip_quoted_cypher_token(bytes, index);
            }
            b'/' if bytes.get(index + 1) == Some(&b'/') => {
                index = skip_line_comment(bytes, index + 2);
            }
            b'/' if bytes.get(index + 1) == Some(&b'*') => {
                index = skip_block_comment(bytes, index + 2);
            }
            b'(' | b'[' | b'{' => {
                previous_token = Some(bytes[index]);
                delimiters.push(bytes[index]);
                index += 1;
            }
            b')' | b']' | b'}' => {
                previous_token = Some(bytes[index]);
                if delimiters.last().is_some_and(|open| {
                    matches!(
                        (*open, bytes[index]),
                        (b'(', b')') | (b'[', b']') | (b'{', b'}')
                    )
                }) {
                    delimiters.pop();
                }
                index += 1;
            }
            current if delimiters.is_empty() && is_cypher_identifier_start(current) => {
                let end = scan_cypher_identifier(bytes, index);
                let is_separator = query[index..end].eq_ignore_ascii_case("UNION")
                    && is_union_separator_token(bytes, previous_token, end);
                previous_token = Some(bytes[end - 1]);
                if is_separator {
                    let mut separator_end = end;
                    let next = skip_cypher_trivia(bytes, end);
                    let union_all = if bytes
                        .get(next)
                        .is_some_and(|value| is_cypher_identifier_start(*value))
                    {
                        let next_end = scan_cypher_identifier(bytes, next);
                        if query[next..next_end].eq_ignore_ascii_case("ALL") {
                            separator_end = next_end;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    separators.push((index, separator_end, union_all));
                    if separators.len() >= MAX_TOP_LEVEL_UNION_ARMS {
                        return unsupported(format!(
                            "UNION exceeds the {MAX_TOP_LEVEL_UNION_ARMS}-arm query limit"
                        ));
                    }
                    index = separator_end;
                } else {
                    index = end;
                }
            }
            current => {
                if !current.is_ascii_whitespace() {
                    previous_token = Some(current);
                }
                index += 1;
            }
        }
    }

    if separators.is_empty() {
        return Ok(None);
    }
    let union_all = separators[0].2;
    if separators.iter().any(|separator| separator.2 != union_all) {
        return unsupported("mixing UNION and UNION ALL is not executable in Query engine");
    }

    let mut arms = Vec::with_capacity(separators.len() + 1);
    let mut start = 0;
    for (separator_start, separator_end, _) in separators {
        let arm = query[start..separator_start].trim();
        if arm.is_empty() {
            return Err(parse_error("UNION requires a query before it"));
        }
        arms.push(arm);
        start = separator_end;
    }
    let final_arm = query[start..].trim();
    if final_arm.is_empty() {
        return Err(parse_error("UNION requires a query after it"));
    }
    arms.push(final_arm);
    Ok(Some(TopLevelUnion { arms, union_all }))
}

fn is_union_separator_token(bytes: &[u8], previous_token: Option<u8>, end: usize) -> bool {
    let next = bytes.get(skip_cypher_trivia(bytes, end)).copied();
    !previous_token.is_some_and(|value| matches!(value, b'$' | b'.' | b':')) && next != Some(b'.')
}

fn is_cypher_identifier_start(value: u8) -> bool {
    value.is_ascii_alphabetic() || value == b'_'
}

fn is_cypher_identifier_continue(value: u8) -> bool {
    is_cypher_identifier_start(value) || value.is_ascii_digit()
}

fn scan_cypher_identifier(bytes: &[u8], mut index: usize) -> usize {
    while bytes
        .get(index)
        .is_some_and(|value| is_cypher_identifier_continue(*value))
    {
        index += 1;
    }
    index
}

fn skip_quoted_cypher_token(bytes: &[u8], start: usize) -> usize {
    let quote = bytes[start];
    let mut index = start + 1;
    while index < bytes.len() {
        if bytes[index] == b'\\' {
            index = (index + 2).min(bytes.len());
            continue;
        }
        if bytes[index] == quote {
            if bytes.get(index + 1) == Some(&quote) {
                index += 2;
                continue;
            }
            return index + 1;
        }
        index += 1;
    }
    bytes.len()
}

fn skip_line_comment(bytes: &[u8], mut index: usize) -> usize {
    while bytes.get(index).is_some_and(|value| *value != b'\n') {
        index += 1;
    }
    index
}

fn skip_block_comment(bytes: &[u8], mut index: usize) -> usize {
    while index + 1 < bytes.len() {
        if bytes[index] == b'*' && bytes[index + 1] == b'/' {
            return index + 2;
        }
        index += 1;
    }
    bytes.len()
}

fn skip_cypher_trivia(bytes: &[u8], mut index: usize) -> usize {
    loop {
        while bytes
            .get(index)
            .is_some_and(|value| value.is_ascii_whitespace())
        {
            index += 1;
        }
        if bytes.get(index) == Some(&b'/') && bytes.get(index + 1) == Some(&b'/') {
            index = skip_line_comment(bytes, index + 2);
            continue;
        }
        if bytes.get(index) == Some(&b'/') && bytes.get(index + 1) == Some(&b'*') {
            index = skip_block_comment(bytes, index + 2);
            continue;
        }
        return index;
    }
}

// libcypher-parser re-parses each nested atom (parse time doubles per level)
// and overflows its C stack a few thousand levels down; neither is interruptible.
pub(crate) const MAX_CYPHER_NESTING_DEPTH: usize = 16;

// Operator frames carry the precedence their operand is parsed at (operators.c).
const NOT_PRECEDENCE: u8 = 4;
const POWER_PRECEDENCE: u8 = 9;
const UNARY_PRECEDENCE: u8 = 10;

#[derive(Clone, Copy, PartialEq, Eq)]
enum NestingFrame {
    Bracket,
    Case,
    Operator(u8),
}

// Over-counts rather than under-counts: every construct the grammar recurses on
// opens a frame, and an operator frame closes only where its operand must end.
pub(crate) fn ensure_cypher_nesting_within_limit(query: &str) -> Result<()> {
    let bytes = query.as_bytes();
    let mut frames = Vec::new();
    let mut operand_ended = false;
    let mut pattern_clause = false;
    let mut previous_closer = false;
    let mut previous_word_starts_or_ends = false;
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        let mut next = index + 1;
        let mut closer = false;
        let mut word_starts_or_ends = false;
        match byte {
            current if current.is_ascii_whitespace() => {
                closer = previous_closer;
                word_starts_or_ends = previous_word_starts_or_ends;
            }
            b'/' if matches!(bytes.get(index + 1), Some(b'/' | b'*')) => {
                next = if bytes[index + 1] == b'/' {
                    skip_line_comment(bytes, index + 2)
                } else {
                    skip_block_comment(bytes, index + 2)
                };
                closer = previous_closer;
                word_starts_or_ends = previous_word_starts_or_ends;
            }
            b'\'' | b'"' | b'`' => {
                next = skip_quoted_cypher_token(bytes, index);
                operand_ended = true;
            }
            b'(' | b'[' | b'{' => {
                push_nesting_frame(&mut frames, NestingFrame::Bracket)?;
                operand_ended = false;
            }
            b')' | b']' | b'}' => {
                close_nesting_frame(&mut frames, NestingFrame::Bracket);
                operand_ended = true;
                closer = true;
            }
            b',' | b';' | b'|' => {
                release_operator_frames(&mut frames, 0);
                operand_ended = false;
            }
            b'-' | b'+' => {
                if operand_ended {
                    // A `-` after a closing bracket may continue a relationship pattern.
                    if !(byte == b'-' && previous_closer) {
                        release_operator_frames(&mut frames, 7);
                    }
                } else if !(pattern_clause && frames.is_empty()) {
                    push_nesting_frame(&mut frames, NestingFrame::Operator(UNARY_PRECEDENCE))?;
                }
                operand_ended = false;
            }
            b'*' | b'/' | b'%' => {
                if operand_ended {
                    release_operator_frames(&mut frames, 8);
                }
                operand_ended = false;
            }
            // Right-associative, so a second `^` nests inside the first.
            b'^' => {
                if operand_ended {
                    release_operator_frames(&mut frames, POWER_PRECEDENCE);
                }
                push_nesting_frame(&mut frames, NestingFrame::Operator(POWER_PRECEDENCE))?;
                operand_ended = false;
            }
            b'=' | b'<' | b'>' => {
                // `=~` binds tighter than any prefix operator; `<-` may be an arrow.
                let regex = byte == b'=' && bytes.get(index + 1) == Some(&b'~');
                let arrow = byte == b'<' && previous_closer && bytes.get(index + 1) == Some(&b'-');
                if operand_ended && !regex && !arrow {
                    release_operator_frames(&mut frames, 5);
                }
                operand_ended = false;
            }
            b'$' => {
                next = scan_cypher_identifier(bytes, index + 1);
                operand_ended = true;
            }
            b'0'..=b'9' => {
                next = scan_cypher_number(bytes, index);
                // `1..` is a range bound, so a sign after it is unary.
                operand_ended = bytes[next - 1] != b'.';
            }
            current if is_cypher_identifier_start(current) || !current.is_ascii() => {
                next = index;
                while bytes
                    .get(next)
                    .is_some_and(|value| is_cypher_identifier_continue(*value) || !value.is_ascii())
                {
                    next += 1;
                }
                let word = &bytes[index..next];
                let is = |keyword: &str| word.eq_ignore_ascii_case(keyword.as_bytes());
                word_starts_or_ends = is("STARTS") || is("ENDS");
                if is("CASE") {
                    push_nesting_frame(&mut frames, NestingFrame::Case)?;
                    operand_ended = false;
                } else if is("END") {
                    close_nesting_frame(&mut frames, NestingFrame::Case);
                    operand_ended = true;
                } else if is("NOT") {
                    push_nesting_frame(&mut frames, NestingFrame::Operator(NOT_PRECEDENCE))?;
                    operand_ended = false;
                } else if is("WITH") && previous_word_starts_or_ends {
                    operand_ended = false;
                } else if ["MATCH", "CREATE", "MERGE"].into_iter().any(is) {
                    release_operator_frames(&mut frames, 0);
                    pattern_clause |= frames.is_empty();
                    operand_ended = false;
                } else if NESTING_RELEASE_KEYWORDS.iter().copied().any(is) {
                    release_operator_frames(&mut frames, 0);
                    pattern_clause &= !frames.is_empty();
                    operand_ended = false;
                } else {
                    operand_ended = ["TRUE", "FALSE", "NULL"].into_iter().any(is)
                        || !NESTING_OPERAND_KEYWORDS.iter().copied().any(is);
                }
            }
            _ => operand_ended = false,
        }
        previous_closer = closer;
        previous_word_starts_or_ends = word_starts_or_ends;
        index = next;
    }
    Ok(())
}

// Words that end every operand still open at their level.
const NESTING_RELEASE_KEYWORDS: &[&str] = &[
    "AND", "OR", "XOR", "WHEN", "THEN", "ELSE", "RETURN", "WITH", "WHERE", "SET", "DELETE",
    "DETACH", "REMOVE", "UNWIND", "CALL", "YIELD", "FOREACH", "UNION", "ORDER", "BY", "SKIP",
    "LIMIT", "AS", "ON", "OPTIONAL",
];

// Reserved words an operand follows, so a sign after them is unary.
const NESTING_OPERAND_KEYWORDS: &[&str] = &[
    "IN",
    "STARTS",
    "ENDS",
    "CONTAINS",
    "IS",
    "DISTINCT",
    "ALL",
    "ANY",
    "NONE",
    "SINGLE",
    "FILTER",
    "EXTRACT",
    "REDUCE",
    "EXISTS",
    "SHORTESTPATH",
    "ALLSHORTESTPATHS",
    "ASSERT",
    "USING",
    "FROM",
];

fn push_nesting_frame(frames: &mut Vec<NestingFrame>, frame: NestingFrame) -> Result<()> {
    frames.push(frame);
    if frames.len() > MAX_CYPHER_NESTING_DEPTH {
        return Err(parse_error(format!(
            "statement nests brackets, CASE and prefix operators more than \
             {MAX_CYPHER_NESTING_DEPTH} levels deep"
        )));
    }
    Ok(())
}

fn close_nesting_frame(frames: &mut Vec<NestingFrame>, kind: NestingFrame) {
    if let Some(position) = frames.iter().rposition(|frame| *frame == kind) {
        frames.truncate(position);
    }
}

// A binary operator ends every operand parsed at a higher precedence than its own.
fn release_operator_frames(frames: &mut Vec<NestingFrame>, precedence: u8) {
    while matches!(frames.last(), Some(NestingFrame::Operator(bound)) if *bound > precedence) {
        frames.pop();
    }
}

fn scan_cypher_number(bytes: &[u8], mut index: usize) -> usize {
    while let Some(&value) = bytes.get(index) {
        let exponent_sign = matches!(value, b'-' | b'+') && matches!(bytes[index - 1], b'e' | b'E');
        if value.is_ascii_alphanumeric() || value == b'_' || value == b'.' || exponent_sign {
            index += 1;
        } else {
            break;
        }
    }
    index
}

fn with_parsed_cypher<T>(
    query: &str,
    operation: impl FnOnce(&ParsedCypher) -> Result<T>,
) -> Result<T> {
    let span = tracing::info_span!(
        "query.parse",
        hydradb.query.fingerprint = tracing::field::Empty,
        parse_cache_hit = tracing::field::Empty,
        error.class = tracing::field::Empty,
        hydradb.sampling.tail_keep = tracing::field::Empty,
    );
    let _entered = span.enter();
    PARSED_CYPHER_THREAD_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(index) = cache.entries.iter().position(|entry| entry.query == query) {
            let entry = cache
                .entries
                .remove(index)
                .expect("cached Cypher entry exists at the located index");
            cache.entries.push_front(entry);
            span.record("parse_cache_hit", true);
        } else {
            let parsed = match ParsedCypher::parse(query) {
                Ok(parsed) => parsed,
                Err(err) => {
                    // Innermost span that produced it. A parse failure seen at
                    // the client boundary says the request failed; seen here it
                    // says the statement is not Cypher we accept.
                    span.record("error.class", err.class());
                    // Marks the trace for the collector's tail sampler, which
                    // is the only thing that can act on a verdict reached after
                    // the span started. See `hydradb_telemetry::sampling`.
                    span.record("hydradb.sampling.tail_keep", "error");
                    return Err(err);
                }
            };
            cache.entries.push_front(ParsedCypherEntry {
                query: query.to_string(),
                parsed,
                fingerprint: query_shape_fingerprint(query),
            });
            cache.entries.truncate(PARSED_CYPHER_THREAD_CACHE_CAPACITY);
            span.record("parse_cache_hit", false);
        }
        let entry = cache
            .entries
            .front()
            .expect("parsed Cypher cache contains the requested query");
        span.record("hydradb.query.fingerprint", entry.fingerprint.as_str());
        operation(&entry.parsed)
    })
}

fn with_parsed_cypher_union<T>(
    query: &str,
    union: &TopLevelUnion<'_>,
    operation: impl FnOnce(&[ParsedCypher], bool) -> Result<T>,
) -> Result<T> {
    let span = tracing::info_span!(
        "query.parse",
        hydradb.query.fingerprint = tracing::field::Empty,
        parse_cache_hit = tracing::field::Empty,
        error.class = tracing::field::Empty,
        hydradb.sampling.tail_keep = tracing::field::Empty,
    );
    let _entered = span.enter();
    // Cache by the original statement so segmentation does not turn one hot
    // batched query into a parse-cache entry for every arm.
    PARSED_CYPHER_UNION_THREAD_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(index) = cache.entries.iter().position(|entry| entry.query == query) {
            let entry = cache
                .entries
                .remove(index)
                .expect("cached Cypher UNION entry exists at the located index");
            cache.entries.push_front(entry);
            span.record("parse_cache_hit", true);
        } else {
            let mut parsed_arms = Vec::with_capacity(union.arms.len());
            for arm in &union.arms {
                match ParsedCypher::parse(arm) {
                    Ok(parsed) => parsed_arms.push(parsed),
                    Err(err) => {
                        span.record("error.class", err.class());
                        span.record("hydradb.sampling.tail_keep", "error");
                        return Err(err);
                    }
                }
            }
            cache.entries.push_front(ParsedCypherUnionEntry {
                query: query.to_string(),
                arms: parsed_arms,
                union_all: union.union_all,
                fingerprint: query_shape_fingerprint(query),
            });
            cache.entries.truncate(PARSED_CYPHER_THREAD_CACHE_CAPACITY);
            span.record("parse_cache_hit", false);
        }
        let entry = cache
            .entries
            .front()
            .expect("parsed Cypher UNION cache contains the requested query");
        span.record("hydradb.query.fingerprint", entry.fingerprint.as_str());
        operation(&entry.arms, entry.union_all)
    })
}

/// The stable identity of a query *shape*, for `hydradb.query.fingerprint`.
///
/// Nothing existing substitutes for this. `ClientQueryRequest::query_id` is
/// generated by the Bolt path as `{session_id}-query-{n}`, which makes it a
/// cancellation handle rather than an identity: it is not stable across
/// sessions, means nothing to a caller, and two runs of the same statement
/// never share one. Correlating on it looks like it works in a single-session
/// test and fails in production.
///
/// Two properties are load-bearing. It is stable across runs, so "this shape
/// got slower" is a question a backend can answer. And it contains no parameter
/// or literal values, so it is safe to log unredacted.
///
/// Consulted through the parsed-query cache where one exists, so the cost is
/// paid once per distinct statement per thread. A query that fails to parse
/// still has a fingerprint — it is computed from text, not from the AST — which
/// matters because the root span is opened before anything is parsed.
// The only caller is the client boundary; with `opencypher` alone the crate is
// a library with no service in front of it.
#[cfg_attr(not(feature = "client-api"), allow(dead_code))]
pub(crate) fn opencypher_query_fingerprint(query: &str) -> String {
    if query_might_contain_union(query) {
        if let Some(fingerprint) = PARSED_CYPHER_UNION_THREAD_CACHE.with(|cache| {
            cache
                .borrow()
                .entries
                .iter()
                .find(|entry| entry.query == query)
                .map(|entry| entry.fingerprint.clone())
        }) {
            return fingerprint;
        }
    }
    PARSED_CYPHER_THREAD_CACHE.with(|cache| {
        if let Some(entry) = cache
            .borrow()
            .entries
            .iter()
            .find(|entry| entry.query == query)
        {
            return entry.fingerprint.clone();
        }
        query_shape_fingerprint(query)
    })
}

/// Normalise a statement to its shape and hash it.
///
/// The normaliser elides every inline literal, drops comments and collapses
/// whitespace, then collapses runs of elided literals so that `IN [1, 2]` and
/// `IN [1, 2, 3]` are one shape. Parameter *names* survive — they are part of
/// the shape and are chosen by the application, never by the data — but no
/// value ever reaches the hash.
fn query_shape_fingerprint(query: &str) -> String {
    let shape = normalize_query_shape(query);
    // FNV-1a, not `DefaultHasher`: the whole point of this value is that it is
    // comparable across processes and across time, and `DefaultHasher`'s
    // algorithm is explicitly not guaranteed stable between Rust releases.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in shape.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn normalize_query_shape(query: &str) -> String {
    let bytes = query.as_bytes();
    let mut shape = String::with_capacity(query.len());
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        match byte {
            b'/' if bytes.get(index + 1) == Some(&b'/') => {
                while index < bytes.len() && bytes[index] != b'\n' {
                    index += 1;
                }
            }
            b'/' if bytes.get(index + 1) == Some(&b'*') => {
                index += 2;
                while index < bytes.len()
                    && !(bytes[index] == b'*' && bytes.get(index + 1) == Some(&b'/'))
                {
                    index += 1;
                }
                index = (index + 2).min(bytes.len());
            }
            b'\'' | b'"' | b'`' => {
                let quote = byte;
                index += 1;
                while index < bytes.len() && bytes[index] != quote {
                    // A backslash escape cannot end the literal, so skip the
                    // escaped byte outright rather than re-examining it.
                    index += if bytes[index] == b'\\' { 2 } else { 1 };
                }
                index = (index + 1).min(bytes.len());
                // Backticks quote identifiers, not values, but eliding them
                // costs only the ability to distinguish two shapes that differ
                // solely by a quoted label — and it guarantees no value leaks
                // through a dialect quirk.
                push_elided_literal(&mut shape);
            }
            b'0'..=b'9' => {
                while index < bytes.len()
                    && (bytes[index].is_ascii_digit()
                        || bytes[index] == b'.'
                        || bytes[index] == b'e'
                        || bytes[index] == b'E'
                        || ((bytes[index] == b'+' || bytes[index] == b'-')
                            && matches!(bytes[index - 1], b'e' | b'E')))
                {
                    index += 1;
                }
                push_elided_literal(&mut shape);
            }
            _ if byte.is_ascii_whitespace() => {
                if !shape.ends_with(' ') && !shape.is_empty() {
                    shape.push(' ');
                }
                index += 1;
            }
            _ => {
                shape.push(byte as char);
                index += 1;
            }
        }
    }
    // Numeric-looking words such as `x1` were split by the digit arm above and
    // are already stable; only the trailing separator needs trimming.
    shape.trim().to_string()
}

/// Append a `?` placeholder, collapsing `?, ?` runs to a single `?` so that a
/// literal list's *length* does not fork the fingerprint.
fn push_elided_literal(shape: &mut String) {
    let tail = shape.trim_end();
    if tail.ends_with("?,") || tail.ends_with("?, ") {
        shape.truncate(tail.len() - 1);
        return;
    }
    shape.push('?');
}

// POSIX 2008; std already links the C library that provides them.
extern "C" {
    fn fmemopen(
        buffer: *mut std::ffi::c_void,
        size: usize,
        mode: *const std::ffi::c_char,
    ) -> *mut sys::FILE;
    fn fclose(stream: *mut sys::FILE) -> std::ffi::c_int;
}

struct ParsedCypher {
    result: *mut sys::cypher_parse_result_t,
    /// The text `result` was parsed from, which AST ranges index: the
    /// statement after `prepare_cypher_text` and operator regrouping.
    text: String,
}

/// libcypher-parser 0.6.2 has no namespaced function names, so outside
/// strings and comments `date.truncate(` becomes `date__truncate(` before
/// parsing, and `RowFunction::lookup` reads the `__` back as `.`.
/// The statement as libcypher-parser reads it: Cypher 5 forms rewritten to
/// openCypher 9 (`cypher_rewrite`), namespaced temporal calls respelled.
fn prepare_cypher_text(query: &str) -> Result<std::borrow::Cow<'_, str>> {
    let spelled = match crate::query::cypher_rewrite::rewrite_cypher_5(query) {
        Some(rewritten) => std::borrow::Cow::Owned(spell_namespaced_calls(&rewritten).into_owned()),
        None => spell_namespaced_calls(query),
    };
    Ok(match decode_unicode_escapes(&spelled)? {
        Some(decoded) => std::borrow::Cow::Owned(decoded),
        None => spelled,
    })
}

/// libcypher-parser 0.6.2 decodes `\n`, `\t` and the other one-letter
/// escapes in a string literal but keeps `\u01FF` as its six characters
/// (TCK Literals6 [10]). They are decoded here, in the text, where an
/// escaped backslash (`\\u01FF`) is still told apart: `\uXXXX`,
/// `\UXXXXXXXX` and a `\uD83D\uDE00` surrogate pair become the character,
/// re-escaped if it is the literal's quote or a backslash. A NUL or a lone
/// surrogate stays as written. `None` when the text has no such escape; an
/// error when a `\u` / `\U` is not followed by four / eight hex digits
/// (`'\uH'` is a `SyntaxError` in Cypher, not the text `\uH`).
fn decode_unicode_escapes(query: &str) -> Result<Option<String>> {
    let bytes = query.as_bytes();
    let hex = |at: usize, digits: usize| -> Option<u32> {
        let text = query.get(at..at + digits)?;
        text.bytes()
            .all(|byte| byte.is_ascii_hexdigit())
            .then(|| u32::from_str_radix(text, 16).ok())
            .flatten()
    };
    let mut out = String::new();
    let (mut at, mut copied) = (0, 0);
    while at < bytes.len() {
        match bytes[at] {
            quote @ (b'\'' | b'"') => {
                at += 1;
                while at < bytes.len() && bytes[at] != quote {
                    if bytes[at] != b'\\' {
                        at += 1;
                        continue;
                    }
                    let escape = bytes.get(at + 1).copied();
                    let decoded = match escape {
                        Some(b'u') => hex(at + 2, 4).map(|unit| {
                            // A high surrogate takes the `\uXXXX` low one after it.
                            match (unit, bytes.get(at + 6..at + 8), hex(at + 8, 4)) {
                                (0xD800..=0xDBFF, Some(b"\\u"), Some(low @ 0xDC00..=0xDFFF)) => {
                                    (0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00), 12)
                                }
                                _ => (unit, 6),
                            }
                        }),
                        Some(b'U') => hex(at + 2, 8).map(|code| (code, 10)),
                        _ => None,
                    };
                    if decoded.is_none() && matches!(escape, Some(b'u' | b'U')) {
                        return Err(parse_error(format!(
                            "invalid unicode escape in a string literal: `{}` \
                             (InvalidUnicodeLiteral)",
                            query.get(at..(at + 6).min(query.len())).unwrap_or("\\u")
                        )));
                    }
                    match decoded.and_then(|(code, len)| {
                        char::from_u32(code)
                            .filter(|c| *c != '\0')
                            .map(|c| (c, len))
                    }) {
                        Some((character, len)) => {
                            out.push_str(&query[copied..at]);
                            if character == char::from(quote) || character == '\\' {
                                out.push('\\');
                            }
                            out.push(character);
                            at += len;
                            copied = at;
                        }
                        // Any other escape is two characters, so `\\u` stays.
                        None => at += 2,
                    }
                }
                at += 1;
            }
            b'`' => {
                at += 1;
                while at < bytes.len() && bytes[at] != b'`' {
                    at += 1;
                }
                at += 1;
            }
            b'/' if bytes.get(at + 1) == Some(&b'/') => {
                at = query[at..].find('\n').map_or(bytes.len(), |end| at + end);
            }
            b'/' if bytes.get(at + 1) == Some(&b'*') => {
                at = query[at + 2..]
                    .find("*/")
                    .map_or(bytes.len(), |end| at + 2 + end + 2);
            }
            _ => at += 1,
        }
    }
    if copied == 0 {
        return Ok(None);
    }
    out.push_str(&query[copied..]);
    Ok(Some(out))
}

fn spell_namespaced_calls(query: &str) -> std::borrow::Cow<'_, str> {
    const NAMESPACES: [&str; 6] = [
        "date",
        "localtime",
        "time",
        "localdatetime",
        "datetime",
        "duration",
    ];
    let bytes = query.as_bytes();
    let word = |at: usize| {
        bytes
            .get(at)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
    };
    let space = |mut at: usize| {
        while bytes.get(at).is_some_and(u8::is_ascii_whitespace) {
            at += 1;
        }
        at
    };
    let mut out = String::new();
    let (mut at, mut copied) = (0, 0);
    while at < bytes.len() {
        match bytes[at] {
            quote @ (b'\'' | b'"' | b'`') => {
                at += 1;
                while at < bytes.len() && bytes[at] != quote {
                    at += if bytes[at] == b'\\' && quote != b'`' {
                        2
                    } else {
                        1
                    };
                }
                at += 1;
            }
            b'/' if bytes.get(at + 1) == Some(&b'/') => {
                at = query[at..].find('\n').map_or(bytes.len(), |end| at + end);
            }
            b'/' if bytes.get(at + 1) == Some(&b'*') => {
                at = query[at + 2..]
                    .find("*/")
                    .map_or(bytes.len(), |end| at + end + 4);
            }
            _ if word(at) => {
                let start = at;
                while word(at) {
                    at += 1;
                }
                let namespace = &query[start..at];
                let after_dot = start > 0 && matches!(bytes[start - 1], b'.' | b'$');
                if after_dot
                    || !NAMESPACES
                        .iter()
                        .any(|ns| ns.eq_ignore_ascii_case(namespace))
                {
                    continue;
                }
                let dot = space(at);
                if bytes.get(dot) != Some(&b'.') {
                    continue;
                }
                let name_start = space(dot + 1);
                let mut name_end = name_start;
                while word(name_end) {
                    name_end += 1;
                }
                if name_end > name_start && bytes.get(space(name_end)) == Some(&b'(') {
                    out.push_str(&query[copied..start]);
                    out.push_str(namespace);
                    out.push_str("__");
                    out.push_str(&query[name_start..name_end]);
                    copied = name_end;
                    at = name_end;
                }
            }
            _ => at += 1,
        }
    }
    if copied == 0 {
        return std::borrow::Cow::Borrowed(query);
    }
    out.push_str(&query[copied..]);
    std::borrow::Cow::Owned(out)
}

impl ParsedCypher {
    fn parse(query: &str) -> Result<Self> {
        let mut text = prepare_cypher_text(query)?.into_owned();
        // Each pass regroups the outermost operator regions libcypher-parser
        // grouped unlike openCypher; one inside a regrouped region's operand
        // (a function argument) is reached by the next.
        for _ in 0..MAX_OPERATOR_REGROUP_PASSES {
            ensure_cypher_nesting_within_limit(&text)?;
            let parsed = Self::parse_text(text)?;
            match parsed.regrouped_operators()? {
                Some(regrouped) => text = regrouped,
                None => {
                    parsed.ensure_no_parse_errors()?;
                    parsed.ensure_no_statement_options()?;
                    parsed.ensure_float_literals_finite()?;
                    return Ok(parsed);
                }
            }
        }
        Err(parse_error(
            "operator precedence could not be settled in a bounded number of passes",
        ))
    }

    /// libcypher-parser's parse of `text`, errors included, unchecked.
    fn parse_text(text: String) -> Result<Self> {
        let query = text.as_str();
        let c_query =
            CString::new(query).map_err(|_| parse_error("query contains an embedded NUL byte"))?;

        unsafe {
            // Not `cypher_uparse`: in libcypher-parser 0.6.2 (still unfixed
            // upstream) its buffer source never advances past the first
            // chunk the generated parser asks for (1 KiB), so every longer
            // statement is parsed as its own beginning repeated, and fails.
            // A read-only memory stream goes through `cypher_fparse`, whose
            // source reads one byte at a time from wherever it left off.
            // bindgen gives this constant the width the platform's headers
            // give it: `u64` where CI runs, already `u32` on macOS. The
            // conversion is therefore load-bearing on one platform and a
            // no-op on the other, and clippy only ever sees the platform it
            // is running on.
            #[allow(clippy::useless_conversion)]
            let flags = sys::CYPHER_PARSE_ONLY_STATEMENTS.into();
            // An empty stream is an error to some C libraries; an empty
            // buffer is one chunk, which `cypher_uparse` reads correctly.
            let result = if query.is_empty() {
                sys::cypher_uparse(c_query.as_ptr(), 0, null_mut(), null_mut(), flags)
            } else {
                let stream = fmemopen(
                    c_query.as_ptr() as *mut std::ffi::c_void,
                    query.len(),
                    c"r".as_ptr(),
                );
                if stream.is_null() {
                    return Err(parse_error("could not open the query as a stream"));
                }
                let result = sys::cypher_fparse(stream, null_mut(), null_mut(), flags);
                fclose(stream);
                result
            };
            if result.is_null() {
                return Err(parse_error("libcypher-parser returned a null parse result"));
            }

            Ok(Self { result, text })
        }
    }

    /// The statement with every operator region libcypher-parser grouped
    /// unlike openCypher rewritten with explicit parentheses, or `None` when
    /// there is none (or the parse failed, which the caller reports).
    fn regrouped_operators(&self) -> Result<Option<String>> {
        unsafe {
            if sys::cypher_parse_result_nerrors(self.result) != 0 {
                return Ok(None);
            }
            let mut rewrites = Vec::new();
            for index in 0..sys::cypher_parse_result_ndirectives(self.result) {
                let directive = sys::cypher_parse_result_get_directive(self.result, index);
                collect_operator_regroups(&self.text, directive, false, &mut rewrites)?;
                collect_subscript_regroups(&self.text, directive, &mut rewrites)?;
            }
            if rewrites.is_empty() {
                return Ok(None);
            }
            // Outermost first; a region inside a rewritten one waits a pass.
            rewrites.sort_by_key(|(start, end, _)| (*start, std::cmp::Reverse(*end)));
            let mut text = String::with_capacity(self.text.len() + 16 * rewrites.len());
            let mut copied = 0;
            for (start, end, replacement) in rewrites {
                if start < copied {
                    continue;
                }
                text.push_str(&self.text[copied..start]);
                text.push_str(&replacement);
                copied = end;
            }
            text.push_str(&self.text[copied..]);
            Ok(Some(text))
        }
    }

    /// A single `RETURN` of constants, or `CALL` of a catalog procedure;
    /// `None` for anything else, which the other paths then handle.
    fn catalog_query(
        &self,
        parameters: &BTreeMap<String, VertexPropertyValue>,
    ) -> Result<Option<CatalogQuery>> {
        unsafe {
            if sys::cypher_parse_result_ndirectives(self.result) != 1 {
                return Ok(None);
            }
            let statement = checked_node(sys::cypher_parse_result_get_directive(self.result, 0))?;
            if !is_instance(statement, sys::CYPHER_AST_STATEMENT) {
                return Ok(None);
            }
            let body = checked_node(sys::cypher_ast_statement_get_body(statement))?;
            if !is_instance(body, sys::CYPHER_AST_QUERY)
                || sys::cypher_ast_query_nclauses(body) != 1
            {
                return Ok(None);
            }
            let clause = checked_node(sys::cypher_ast_query_get_clause(body, 0))?;
            if is_instance(clause, sys::CYPHER_AST_RETURN)
                || is_instance(clause, sys::CYPHER_AST_CALL)
            {
                check_variable_kinds(&[clause])?;
            }
            if is_instance(clause, sys::CYPHER_AST_RETURN) {
                return lower_constant_return(clause, parameters);
            }
            if is_instance(clause, sys::CYPHER_AST_CALL) {
                return lower_catalog_call(clause);
            }
            Ok(None)
        }
    }

    fn catalog_pipeline(&self) -> Result<Option<CatalogPipeline>> {
        unsafe {
            if sys::cypher_parse_result_ndirectives(self.result) != 1 {
                return Ok(None);
            }
            let statement = checked_node(sys::cypher_parse_result_get_directive(self.result, 0))?;
            if !is_instance(statement, sys::CYPHER_AST_STATEMENT) {
                return Ok(None);
            }
            let body = checked_node(sys::cypher_ast_statement_get_body(statement))?;
            if !is_instance(body, sys::CYPHER_AST_QUERY)
                || sys::cypher_ast_query_nclauses(body) == 0
            {
                return Ok(None);
            }
            let clause = checked_node(sys::cypher_ast_query_get_clause(body, 0))?;
            if !is_instance(clause, sys::CYPHER_AST_CALL) {
                return Ok(None);
            }
            let Some((procedure, bindings)) = catalog_call_bindings(clause)? else {
                return Ok(None);
            };
            let renamed = bindings.iter().any(|(column, bound)| column != bound);
            let clauses = sys::cypher_ast_query_nclauses(body);
            if clauses == 1 && !renamed {
                return Ok(None);
            }
            self.ensure_no_statement_options()?;
            check_variable_kinds(&[clause])?;
            let tail = if clauses == 1 {
                let names = bindings
                    .iter()
                    .map(|(_, bound)| format!("`{}`", bound.replace('`', "``")))
                    .collect::<Vec<_>>();
                format!("RETURN {}", names.join(", "))
            } else {
                let next = checked_node(sys::cypher_ast_query_get_clause(body, 1))?;
                let start = usize::try_from(sys::cypher_astnode_range(next).start.offset)
                    .unwrap_or(usize::MAX);
                match self.text.get(start..) {
                    Some(tail) => tail.to_string(),
                    None => return Ok(None),
                }
            };
            Ok(Some(CatalogPipeline {
                procedure,
                bindings,
                tail,
            }))
        }
    }

    /// libcypher-parser keeps `EXPLAIN`, `PROFILE`, `CYPHER …` and `USING
    /// PERIODIC COMMIT` beside the statement body, and every lowering path
    /// reads only the body. Dropped silently, `EXPLAIN … DELETE` deleted, so
    /// they are refused until they mean what they say.
    fn ensure_no_statement_options(&self) -> Result<()> {
        unsafe {
            for index in 0..sys::cypher_parse_result_ndirectives(self.result) {
                let directive =
                    checked_node(sys::cypher_parse_result_get_directive(self.result, index))?;
                if !is_instance(directive, sys::CYPHER_AST_STATEMENT) {
                    continue;
                }
                if sys::cypher_ast_statement_noptions(directive) > 0 {
                    return unsupported(
                        "EXPLAIN, PROFILE and CYPHER statement options are not executable in Query engine",
                    );
                }
                let body = checked_node(sys::cypher_ast_statement_get_body(directive))?;
                if is_instance(body, sys::CYPHER_AST_QUERY)
                    && sys::cypher_ast_query_noptions(body) > 0
                {
                    return unsupported(
                        "query options such as USING PERIODIC COMMIT are not executable in Query engine",
                    );
                }
            }
        }
        Ok(())
    }

    /// A float literal too large for a double (`1.34E999`) is a compile-time
    /// `SyntaxError` in Cypher; Rust's parse would read it as infinity.
    fn ensure_float_literals_finite(&self) -> Result<()> {
        unsafe fn walk(node: *const AstNode) -> Result<()> {
            if is_instance(node, sys::CYPHER_AST_FLOAT) {
                let value = c_string(sys::cypher_ast_float_get_valuestr(node));
                if value.parse::<f64>().is_ok_and(f64::is_infinite) {
                    return Err(parse_error(format!(
                        "float literal {value} is too large (FloatingPointOverflow)"
                    )));
                }
            }
            for index in 0..sys::cypher_astnode_nchildren(node) {
                let child = sys::cypher_astnode_get_child(node, index);
                if !child.is_null() {
                    walk(child)?;
                }
            }
            Ok(())
        }
        unsafe {
            for index in 0..sys::cypher_parse_result_ndirectives(self.result) {
                walk(checked_node(sys::cypher_parse_result_get_directive(
                    self.result,
                    index,
                ))?)?;
            }
        }
        Ok(())
    }

    fn query_access(&self) -> Result<OpenCypherQueryAccess> {
        unsafe {
            let directives = sys::cypher_parse_result_ndirectives(self.result);
            if directives != 1 {
                return unsupported("query transport requires exactly one Cypher statement");
            }

            let statement = checked_node(sys::cypher_parse_result_get_directive(self.result, 0))?;
            ensure_instance(statement, sys::CYPHER_AST_STATEMENT, "statement")?;
            let body = checked_node(sys::cypher_ast_statement_get_body(statement))?;
            ensure_instance(body, sys::CYPHER_AST_QUERY, "query")?;
            let clause_count = sys::cypher_ast_query_nclauses(body);
            if clause_count == 0 {
                return unsupported("query transport requires at least one Cypher clause");
            }

            let mut has_unknown_clause = false;
            let mut has_write_clause = false;
            let mut has_unwind = false;
            for index in 0..clause_count {
                let clause = checked_node(sys::cypher_ast_query_get_clause(body, index))?;
                if is_instance(clause, sys::CYPHER_AST_CREATE)
                    || is_instance(clause, sys::CYPHER_AST_MERGE)
                    || is_instance(clause, sys::CYPHER_AST_DELETE)
                    || is_instance(clause, sys::CYPHER_AST_SET)
                    || is_instance(clause, sys::CYPHER_AST_REMOVE)
                {
                    has_write_clause = true;
                    continue;
                }
                if is_instance(clause, sys::CYPHER_AST_UNWIND) {
                    has_unwind = true;
                    continue;
                }
                // A `CALL { … }` reads when its inner query does (one that
                // writes is not executable yet).
                if is_subquery_call(clause) {
                    let inner = c_string(sys::cypher_ast_string_get_value(checked_node(
                        sys::cypher_ast_call_get_argument(clause, 0),
                    )?));
                    let arms = match split_top_level_union(&inner)? {
                        Some(union) => union.arms.iter().map(|arm| arm.to_string()).collect(),
                        None => vec![inner],
                    };
                    let mut access = Vec::with_capacity(arms.len());
                    for arm in arms {
                        // Parsed apart from the statement's cache, held here.
                        access.push(ParsedCypher::parse(&arm)?.query_access()?);
                    }
                    if access
                        .iter()
                        .any(|access| *access != OpenCypherQueryAccess::Read)
                    {
                        return unsupported("writes inside a CALL subquery are not executable yet");
                    }
                    continue;
                }
                if !is_instance(clause, sys::CYPHER_AST_MATCH)
                    && !is_instance(clause, sys::CYPHER_AST_WITH)
                    && !is_instance(clause, sys::CYPHER_AST_RETURN)
                    && !is_instance(clause, sys::CYPHER_AST_UNION)
                {
                    has_unknown_clause = true;
                }
            }
            if has_unknown_clause {
                return unsupported(
                    "query transport cannot authorize an unsupported Cypher clause",
                );
            }
            // A read whose UNWIND is not a parameter batch is a row query:
            // the row engine runs it or refuses it.
            #[cfg(feature = "client-api")]
            let batch = if has_unwind {
                self.lower_unwind_batch()?
            } else {
                None
            };

            #[cfg(feature = "client-api")]
            if let Some(batch) = batch {
                let batch_is_write = matches!(
                    batch.kind,
                    ParsedUnwindBatchKind::CreateEdgesBetweenLabeledVertices { .. }
                        | ParsedUnwindBatchKind::DeleteEdges { .. }
                        | ParsedUnwindBatchKind::DeleteVertices { .. }
                        | ParsedUnwindBatchKind::DeleteRelationshipsByProperty { .. }
                        | ParsedUnwindBatchKind::UpsertVertices { .. }
                        | ParsedUnwindBatchKind::CreateRelationshipsBetweenLabeledVertices { .. }
                        | ParsedUnwindBatchKind::MergeRelationshipsBetweenLabeledVertices { .. }
                );
                if batch_is_write != has_write_clause {
                    return Err(GraphError::CorruptValue {
                        key: "opencypher/unwind_access".to_string(),
                        reason: "UNWIND access classification disagrees with its clauses"
                            .to_string(),
                    });
                }
                return Ok(if batch_is_write {
                    OpenCypherQueryAccess::Write
                } else {
                    OpenCypherQueryAccess::Read
                });
            }
            #[cfg(not(feature = "client-api"))]
            if has_unwind && has_write_clause {
                return unsupported("UNWIND execution requires the client-api feature");
            }
            Ok(if has_write_clause {
                OpenCypherQueryAccess::Write
            } else {
                OpenCypherQueryAccess::Read
            })
        }
    }

    #[cfg(feature = "client-api")]
    fn lower_unwind_batch(&self) -> Result<Option<ParsedUnwindBatch>> {
        unsafe {
            let directives = sys::cypher_parse_result_ndirectives(self.result);
            if directives != 1 {
                return Ok(None);
            }
            let statement = checked_node(sys::cypher_parse_result_get_directive(self.result, 0))?;
            ensure_instance(statement, sys::CYPHER_AST_STATEMENT, "statement")?;
            let query = checked_node(sys::cypher_ast_statement_get_body(statement))?;
            ensure_instance(query, sys::CYPHER_AST_QUERY, "query")?;
            let clause_count = sys::cypher_ast_query_nclauses(query);
            if clause_count < 2 {
                return Ok(None);
            }
            let unwind = checked_node(sys::cypher_ast_query_get_clause(query, 0))?;
            if !is_instance(unwind, sys::CYPHER_AST_UNWIND) {
                return Ok(None);
            }
            let expression = checked_node(sys::cypher_ast_unwind_get_expression(unwind))?;
            // A literal or computed list is not a parameter batch; the write
            // pipeline (`UNWIND [..] AS x CREATE …`) runs it.
            if !is_instance(expression, sys::CYPHER_AST_PARAMETER) {
                return Ok(None);
            }
            let parameter = parameter_name(expression)?;
            let alias = identifier_name(checked_node(sys::cypher_ast_unwind_get_alias(unwind))?)?;
            let second = checked_node(sys::cypher_ast_query_get_clause(query, 1))?;

            // A shape no template fits is not a batch: the general write
            // pipeline runs it (`UNWIND $rows … MERGE … MERGE …`, a literal
            // SET value). Refusals that guard meaning still refuse.
            if is_instance(second, sys::CYPHER_AST_MERGE) {
                if clause_count != 3 || sys::cypher_ast_merge_nactions(second) != 0 {
                    return Ok(None);
                }
                let set_clause = checked_node(sys::cypher_ast_query_get_clause(query, 2))?;
                if !is_instance(set_clause, sys::CYPHER_AST_SET) {
                    return Ok(None);
                }
                // The `__hydradb_*` update guards mean something only to the
                // batch; elsewhere they would be stored as plain properties.
                let template = match unwind_vertex_upsert_template(second, set_clause, &alias) {
                    Ok(template) => template,
                    Err(_) if !set_names_batch_directive(set_clause)? => return Ok(None),
                    Err(error) => return Err(error),
                };
                return Ok(Some(ParsedUnwindBatch {
                    parameter,
                    kind: ParsedUnwindBatchKind::UpsertVertices {
                        label: template.label,
                        vertex_field: template.vertex_field,
                        property_fields: template.property_fields,
                        update_if_newer_by: template.update_if_newer_by,
                        create_only_properties: template.create_only_properties,
                    },
                }));
            }

            // `UNWIND $rows CREATE (a {id: row.a})-[:T]->(b {id: row.b})`
            // creates two nodes a row, which the general pipeline does; the
            // batch that ran it once linked the existing vertices numbered so.
            if !is_instance(second, sys::CYPHER_AST_MATCH) || !(3..=4).contains(&clause_count) {
                return Ok(None);
            }
            if sys::cypher_ast_match_is_optional(second)
                || sys::cypher_ast_match_nhints(second) != 0
                || !sys::cypher_ast_match_get_predicate(second).is_null()
            {
                return Ok(None);
            }
            let pattern = checked_node(sys::cypher_ast_match_get_pattern(second))?;
            let third = checked_node(sys::cypher_ast_query_get_clause(query, 2))?;
            if is_instance(third, sys::CYPHER_AST_CREATE) {
                if clause_count != 3 {
                    return Ok(None);
                }
                let create_pattern = checked_node(sys::cypher_ast_create_get_pattern(third))?;
                // Outside the batch template shape (literal endpoints, more properties, a tail):
                // the general write pipeline runs it once per row.
                let Ok(template) =
                    unwind_bound_edge_create_template(pattern, create_pattern, &alias)
                else {
                    return Ok(None);
                };
                if let Some(relationship_id_field) = template.relationship_id_field {
                    return Ok(Some(ParsedUnwindBatch {
                        parameter,
                        kind: ParsedUnwindBatchKind::CreateRelationshipsBetweenLabeledVertices {
                            edge_type: template.edge_type,
                            source_field: template.source_field,
                            destination_field: template.destination_field,
                            relationship_id_field,
                            property_fields: template.property_fields,
                            source_label: template.source_label,
                            destination_label: template.destination_label,
                        },
                    }));
                }
                return Ok(Some(ParsedUnwindBatch {
                    parameter,
                    kind: ParsedUnwindBatchKind::CreateEdgesBetweenLabeledVertices {
                        edge_type: template.edge_type,
                        source_field: template.source_field,
                        destination_field: template.destination_field,
                        source_label: template.source_label,
                        destination_label: template.destination_label,
                    },
                }));
            }
            if is_instance(third, sys::CYPHER_AST_MERGE) {
                // Outside the batch template the general pipeline runs it (ON
                // CREATE / ON MATCH, a computed SET value); a `__hydradb_*`
                // guard means something only to the batch, so it still refuses.
                if sys::cypher_ast_merge_nactions(third) != 0 {
                    return Ok(None);
                }
                let set_clause = if clause_count == 4 {
                    let clause = checked_node(sys::cypher_ast_query_get_clause(query, 3))?;
                    if !is_instance(clause, sys::CYPHER_AST_SET) {
                        return Ok(None);
                    }
                    Some(clause)
                } else {
                    None
                };
                let template =
                    match unwind_bound_edge_merge_template(pattern, third, set_clause, &alias) {
                        Ok(template) => template,
                        Err(error) => {
                            return match set_clause {
                                Some(clause) if set_names_batch_directive(clause)? => Err(error),
                                _ => Ok(None),
                            }
                        }
                    };
                // Keyed by a relationship `id` from the row, or not a batch.
                let Some(relationship_id_field) = template.relationship_id_field.clone() else {
                    return Ok(None);
                };
                return Ok(Some(ParsedUnwindBatch {
                    parameter,
                    kind: ParsedUnwindBatchKind::MergeRelationshipsBetweenLabeledVertices {
                        edge_type: template.edge_type,
                        source_field: template.source_field,
                        destination_field: template.destination_field,
                        relationship_id_field,
                        property_fields: template.property_fields,
                        source_label: template.source_label,
                        destination_label: template.destination_label,
                        update_if_newer_by: template.update_if_newer_by,
                        create_only_properties: template.create_only_properties,
                    },
                }));
            }
            // A DELETE outside the batch templates is the general pipeline's.
            if is_instance(third, sys::CYPHER_AST_DELETE) {
                if clause_count != 3 {
                    return Ok(None);
                }
                if let Some(template) =
                    unwind_relationship_property_delete_template(pattern, &alias).unwrap_or(None)
                {
                    if sys::cypher_ast_delete_has_detach(third)
                        || sys::cypher_ast_delete_nexpressions(third) != 1
                    {
                        return Ok(None);
                    }
                    let deleted = checked_node(sys::cypher_ast_delete_get_expression(third, 0))?;
                    if identifier_name(deleted)? != template.binding {
                        return Ok(None);
                    }
                    return Ok(Some(ParsedUnwindBatch {
                        parameter,
                        kind: ParsedUnwindBatchKind::DeleteRelationshipsByProperty {
                            edge_type: template.edge_type,
                            property: template.property,
                            value_field: template.value_field,
                        },
                    }));
                }
                if let Some((binding, vertex_field)) =
                    unwind_vertex_delete_template(pattern, &alias).unwrap_or(None)
                {
                    if sys::cypher_ast_delete_nexpressions(third) != 1 {
                        return Ok(None);
                    }
                    let deleted = checked_node(sys::cypher_ast_delete_get_expression(third, 0))?;
                    if identifier_name(deleted)? != binding {
                        return Ok(None);
                    }
                    return Ok(Some(ParsedUnwindBatch {
                        parameter,
                        kind: ParsedUnwindBatchKind::DeleteVertices {
                            vertex_field,
                            detach: sys::cypher_ast_delete_has_detach(third),
                        },
                    }));
                }
                let Ok(edge) = unwind_edge_template(pattern, &alias, true) else {
                    return Ok(None);
                };
                let Some(relationship_binding) = edge.relationship_binding else {
                    return Ok(None);
                };
                if sys::cypher_ast_delete_has_detach(third)
                    || sys::cypher_ast_delete_nexpressions(third) != 1
                {
                    return Ok(None);
                }
                let deleted = checked_node(sys::cypher_ast_delete_get_expression(third, 0))?;
                if identifier_name(deleted)? != relationship_binding {
                    return Ok(None);
                }
                let Some(destination_field) = edge.destination_field else {
                    return Ok(None);
                };
                return Ok(Some(ParsedUnwindBatch {
                    parameter,
                    kind: ParsedUnwindBatchKind::DeleteEdges {
                        edge_type: edge.edge_type,
                        source_field: edge.source_field,
                        destination_field,
                    },
                }));
            }
            // A read is a batch only in the one shape below; any other the row
            // engine runs or refuses (labels, more projections, `b.name`).
            if !is_instance(third, sys::CYPHER_AST_RETURN) || clause_count != 3 {
                return Ok(None);
            }
            let Ok(edge) = unwind_edge_template(pattern, &alias, false) else {
                return Ok(None);
            };
            let Some(destination_binding) = edge.destination_binding else {
                return Ok(None);
            };
            if edge.destination_field.is_some()
                || sys::cypher_ast_return_is_distinct(third)
                || !sys::cypher_ast_return_get_order_by(third).is_null()
                || !sys::cypher_ast_return_get_skip(third).is_null()
                || !sys::cypher_ast_return_get_limit(third).is_null()
                || sys::cypher_ast_return_nprojections(third) != 2
            {
                return Ok(None);
            }
            let source_projection = checked_node(sys::cypher_ast_return_get_projection(third, 0))?;
            let source_expression =
                checked_node(sys::cypher_ast_projection_get_expression(source_projection))?;
            if property_expression_binding(source_expression)?
                != Some((alias.clone(), edge.source_field.clone()))
            {
                return Ok(None);
            }
            let destination_projection =
                checked_node(sys::cypher_ast_return_get_projection(third, 1))?;
            let destination_expression = checked_node(sys::cypher_ast_projection_get_expression(
                destination_projection,
            ))?;
            if node_id_expression_binding(destination_expression)?.as_deref()
                != Some(destination_binding.as_str())
            {
                return Ok(None);
            }
            Ok(Some(ParsedUnwindBatch {
                parameter,
                kind: ParsedUnwindBatchKind::OutNeighbors {
                    edge_type: edge.edge_type,
                    source_field: edge.source_field.clone(),
                    source_column: QueryColumn::new(projection_column_name(
                        source_projection,
                        format!("{}.{}", alias, edge.source_field),
                    )?),
                    destination_column: QueryColumn::new(projection_column_name(
                        destination_projection,
                        format!("{destination_binding}.id"),
                    )?),
                },
            }))
        }
    }

    fn lower_row_query(
        &self,
        parameters: &BTreeMap<String, VertexPropertyValue>,
    ) -> Result<ParsedRowQuery> {
        unsafe {
            let directives = sys::cypher_parse_result_ndirectives(self.result);
            if directives != 1 {
                return unsupported("only a single Cypher statement is supported in Query engine");
            }

            let statement = checked_node(sys::cypher_parse_result_get_directive(self.result, 0))?;
            ensure_instance(statement, sys::CYPHER_AST_STATEMENT, "statement")?;
            let body = checked_node(sys::cypher_ast_statement_get_body(statement))?;
            ensure_instance(body, sys::CYPHER_AST_QUERY, "query")?;
            let query = self.lower_row_query_body(body, parameters)?;
            refuse_with_typed_mismatches(&query)?;
            Ok(query)
        }
    }

    /// The clauses of this statement, which must be one query.
    fn query_clauses(&self) -> Result<Vec<*const AstNode>> {
        unsafe {
            if sys::cypher_parse_result_ndirectives(self.result) != 1 {
                return unsupported("a subquery is one query");
            }
            let statement = checked_node(sys::cypher_parse_result_get_directive(self.result, 0))?;
            ensure_instance(statement, sys::CYPHER_AST_STATEMENT, "statement")?;
            let body = checked_node(sys::cypher_ast_statement_get_body(statement))?;
            ensure_instance(body, sys::CYPHER_AST_QUERY, "query")?;
            (0..sys::cypher_ast_query_nclauses(body))
                .map(|index| checked_node(sys::cypher_ast_query_get_clause(body, index)))
                .collect()
        }
    }

    /// Where a subquery's final `RETURN` starts; refuses a subquery that
    /// ends otherwise or writes.
    fn subquery_return_offset(&self) -> Result<usize> {
        let clauses = self.query_clauses()?;
        unsafe {
            let Some(last) = clauses
                .last()
                .filter(|c| is_instance(**c, sys::CYPHER_AST_RETURN))
            else {
                return unsupported(
                    "a CALL subquery without RETURN runs only as writes that keep one row per input row, or as the statement's last clause without WITH, aggregates or LIMIT",
                );
            };
            let writes = [
                sys::CYPHER_AST_CREATE,
                sys::CYPHER_AST_MERGE,
                sys::CYPHER_AST_SET,
                sys::CYPHER_AST_DELETE,
                sys::CYPHER_AST_REMOVE,
            ];
            if clauses
                .iter()
                .any(|c| writes.into_iter().any(|kind| is_instance(*c, kind)))
            {
                return unsupported("writes inside a CALL subquery are not executable yet");
            }
            usize::try_from(sys::cypher_astnode_range(*last).start.offset)
                .map_err(|_| parse_error("subquery offset out of range".to_string()))
        }
    }

    /// This statement, `… WITH … RETURN 1`, as a subquery's body run from
    /// rows binding `imports` (`lower_subquery_text`).
    fn lower_subquery(
        &self,
        parameters: &BTreeMap<String, VertexPropertyValue>,
        imports: &BTreeSet<String>,
    ) -> Result<ParsedRowQuery> {
        let clauses = self.query_clauses()?;
        // A subquery's clauses read its imports and its own variables only
        // (`[(c)-->(d) | nope]` is an undefined variable like any other).
        check_variable_kinds_after(&clauses, imports)?;
        let (return_clause, reads) = clauses
            .split_last()
            .ok_or_else(|| parse_error("empty subquery".to_string()))?;
        let (match_clauses, mut with_stages, scope) = lower_read_clauses_seeded(
            reads,
            parameters,
            imports,
            Some(passthrough_stage(imports)),
        )?;
        let mut query =
            lower_match_return_rows(&match_clauses, *return_clause, parameters, &scope)?;
        with_stages.append(&mut query.with_stages);
        query.with_stages = with_stages;
        mark_node_hydration(&mut query);
        Ok(query)
    }

    fn lower_mutation_query(
        &self,
        parameters: &BTreeMap<String, VertexPropertyValue>,
    ) -> Result<Option<ParsedMutationQuery>> {
        unsafe {
            let directives = sys::cypher_parse_result_ndirectives(self.result);
            if directives != 1 {
                return unsupported("only a single Cypher statement is supported in Query engine");
            }

            let statement = checked_node(sys::cypher_parse_result_get_directive(self.result, 0))?;
            ensure_instance(statement, sys::CYPHER_AST_STATEMENT, "statement")?;
            let body = checked_node(sys::cypher_ast_statement_get_body(statement))?;
            ensure_instance(body, sys::CYPHER_AST_QUERY, "query")?;
            self.lower_mutation_query_body(body, parameters)
        }
    }

    fn lower_row_query_body(
        &self,
        query: *const AstNode,
        parameters: &BTreeMap<String, VertexPropertyValue>,
    ) -> Result<ParsedRowQuery> {
        unsafe {
            let clause_count = sys::cypher_ast_query_nclauses(query);
            if clause_count == 0 {
                return unsupported("row execution supports MATCH ... RETURN queries");
            }
            let mut clauses = Vec::with_capacity(clause_count as usize);
            let mut has_union = false;
            for idx in 0..clause_count {
                let clause = checked_node(sys::cypher_ast_query_get_clause(query, idx))?;
                if is_instance(clause, sys::CYPHER_AST_UNION) {
                    has_union = true;
                }
                clauses.push(clause);
            }
            if has_union {
                lower_row_union_query_clauses(&clauses, parameters)
            } else {
                lower_row_query_clauses(&clauses, parameters)
            }
        }
    }

    fn lower_mutation_query_body(
        &self,
        query: *const AstNode,
        parameters: &BTreeMap<String, VertexPropertyValue>,
    ) -> Result<Option<ParsedMutationQuery>> {
        unsafe {
            let clause_count = sys::cypher_ast_query_nclauses(query);
            if clause_count == 0 {
                return Ok(None);
            }

            let first_clause = checked_node(sys::cypher_ast_query_get_clause(query, 0))?;
            {
                let all = (0..clause_count)
                    .map(|idx| checked_node(sys::cypher_ast_query_get_clause(query, idx)))
                    .collect::<Result<Vec<_>>>()?;
                if !all
                    .iter()
                    .any(|clause| is_instance(*clause, sys::CYPHER_AST_UNION))
                {
                    check_variable_kinds(&all)?;
                }
            }
            let merge_with_more_writes = is_instance(first_clause, sys::CYPHER_AST_MERGE)
                && (1..clause_count).any(|idx| {
                    let clause = sys::cypher_ast_query_get_clause(query, idx);
                    is_instance(clause, sys::CYPHER_AST_MERGE)
                        || is_instance(clause, sys::CYPHER_AST_CREATE)
                });
            if is_instance(first_clause, sys::CYPHER_AST_UNWIND)
                || is_instance(first_clause, sys::CYPHER_AST_CREATE)
                || merge_with_more_writes
            {
                let clauses = (0..clause_count)
                    .map(|idx| checked_node(sys::cypher_ast_query_get_clause(query, idx)))
                    .collect::<Result<Vec<_>>>()?;
                if let Some(pipeline) = lower_write_pipeline(&clauses, parameters)? {
                    return Ok(Some(ParsedMutationQuery {
                        patterns: Vec::new(),
                        predicate: None,
                        actions: vec![RowMutationAction::WritePipeline(Box::new(pipeline))],
                        tail: None,
                        source: None,
                    }));
                }
            }
            if is_instance(first_clause, sys::CYPHER_AST_CREATE) {
                if clause_count != 1 {
                    let clauses = (0..clause_count)
                        .map(|idx| checked_node(sys::cypher_ast_query_get_clause(query, idx)))
                        .collect::<Result<Vec<_>>>()?;
                    if !clauses
                        .iter()
                        .all(|clause| is_instance(*clause, sys::CYPHER_AST_CREATE))
                    {
                        return unsupported(
                            "CREATE with following clauses is not executable in Query engine",
                        );
                    }
                    return match lower_create_graph_clauses(&clauses, parameters) {
                        Ok(plan) => Ok(Some(ParsedMutationQuery {
                            patterns: Vec::new(),
                            predicate: None,
                            actions: vec![RowMutationAction::CreateGraph(plan)],
                            tail: None,
                            source: None,
                        })),
                        Err(error) => created_reads_fallback(&clauses, parameters, error),
                    };
                }
                return match lower_create_mutations(first_clause, parameters) {
                    Ok(parsed) => Ok(Some(parsed)),
                    Err(error) => created_reads_fallback(&[first_clause], parameters, error),
                };
            }
            if is_instance(first_clause, sys::CYPHER_AST_MERGE) {
                let mut sets = Vec::new();
                let mut tail = None;
                for idx in 1..clause_count {
                    let clause = checked_node(sys::cypher_ast_query_get_clause(query, idx))?;
                    if is_instance(clause, sys::CYPHER_AST_SET) {
                        sets.extend(lower_set_actions(clause, parameters)?);
                        continue;
                    }
                    // `MERGE … RETURN n`: the rest reads the merged node.
                    if is_instance(clause, sys::CYPHER_AST_WITH)
                        || is_instance(clause, sys::CYPHER_AST_RETURN)
                    {
                        let rest = (idx..clause_count)
                            .map(|rest| checked_node(sys::cypher_ast_query_get_clause(query, rest)))
                            .collect::<Result<Vec<_>>>()?;
                        let before = (0..idx)
                            .map(|i| checked_node(sys::cypher_ast_query_get_clause(query, i)))
                            .collect::<Result<Vec<_>>>()?;
                        tail = Some(Box::new(lower_tail_clauses(&before, &rest, parameters)?));
                        break;
                    }
                    return unsupported(
                        "MERGE can be followed only by SET, WITH or RETURN in Query engine",
                    );
                }
                let mut merge = lower_simple_merge(first_clause, parameters, sets)?;
                if tail.is_some()
                    && !matches!(
                        merge.actions.as_slice(),
                        [RowMutationAction::MergeVertex {
                            binding: Some(_),
                            ..
                        }] | [RowMutationAction::CreateGraph(_)]
                    )
                {
                    return unsupported(
                        "a RETURN after MERGE reads a merged node's variable in Query engine",
                    );
                }
                merge.tail = tail;
                return Ok(Some(merge));
            }

            let mut match_clauses = Vec::new();
            let mut actions = Vec::new();
            let mut saw_mutation = false;
            let mut tail = None;
            for idx in 0..clause_count {
                let clause = checked_node(sys::cypher_ast_query_get_clause(query, idx))?;
                if !saw_mutation
                    && (is_instance(clause, sys::CYPHER_AST_MATCH)
                        || is_instance(clause, sys::CYPHER_AST_WITH)
                        || is_instance(clause, sys::CYPHER_AST_UNWIND)
                        || is_subquery_call(clause))
                {
                    match_clauses.push(clause);
                    continue;
                }
                if is_instance(clause, sys::CYPHER_AST_DELETE) {
                    saw_mutation = true;
                    actions.extend(lower_delete_actions(clause, parameters)?);
                    continue;
                }
                if is_instance(clause, sys::CYPHER_AST_SET) {
                    saw_mutation = true;
                    actions.extend(lower_set_actions(clause, parameters)?);
                    continue;
                }
                if is_instance(clause, sys::CYPHER_AST_REMOVE) {
                    saw_mutation = true;
                    actions.extend(lower_remove_actions(clause)?);
                    continue;
                }
                let create = is_instance(clause, sys::CYPHER_AST_CREATE);
                if create || is_instance(clause, sys::CYPHER_AST_MERGE) {
                    saw_mutation = true;
                    match lower_connect_bound(clause, create, parameters) {
                        Ok(lowered) => actions.extend(lowered),
                        // New nodes after MATCH: a write pipeline over the
                        // matched rows, if that is all the statement writes.
                        Err(GraphError::UnsupportedQuery { .. })
                            if create && actions.is_empty() && !match_clauses.is_empty() =>
                        {
                            let rest = (idx..clause_count)
                                .map(|i| checked_node(sys::cypher_ast_query_get_clause(query, i)))
                                .collect::<Result<Vec<_>>>()?;
                            if let Some(pipeline) =
                                lower_sourced_create_pipeline(&match_clauses, &rest, parameters)?
                            {
                                return Ok(Some(ParsedMutationQuery {
                                    patterns: Vec::new(),
                                    predicate: None,
                                    actions: vec![RowMutationAction::WritePipeline(Box::new(
                                        pipeline,
                                    ))],
                                    tail: None,
                                    source: None,
                                }));
                            }
                            return lower_connect_bound(clause, create, parameters).map(|_| None);
                        }
                        Err(err) => return Err(err),
                    }
                    continue;
                }
                if saw_mutation {
                    // The rest reads what the writes wrote: lowered as a row
                    // query over the matched rows (`MATCH … SET … RETURN n`).
                    let rest = (idx..clause_count)
                        .map(|rest| checked_node(sys::cypher_ast_query_get_clause(query, rest)))
                        .collect::<Result<Vec<_>>>()?;
                    if rest.iter().any(|clause| {
                        is_instance(*clause, sys::CYPHER_AST_SET)
                            || is_instance(*clause, sys::CYPHER_AST_DELETE)
                            || is_instance(*clause, sys::CYPHER_AST_REMOVE)
                            || is_instance(*clause, sys::CYPHER_AST_CREATE)
                            || is_instance(*clause, sys::CYPHER_AST_MERGE)
                    }) {
                        return unsupported(
                            "writes after a WITH or RETURN that follows writes are not executable in Query engine",
                        );
                    }
                    let before = (0..idx)
                        .map(|i| checked_node(sys::cypher_ast_query_get_clause(query, i)))
                        .collect::<Result<Vec<_>>>()?;
                    tail = Some(Box::new(lower_tail_clauses(&before, &rest, parameters)?));
                    break;
                }
                return Ok(None);
            }

            if !saw_mutation {
                return Ok(None);
            }
            if match_clauses.is_empty() {
                return unsupported("DELETE, SET, and REMOVE require a preceding MATCH");
            }
            // No actions only when every SET item was an empty map
            // (`SET n += {}`): a write of nothing, whose rows still flow on.

            let mut patterns = Vec::new();
            let mut predicate = None;
            // Anything beyond required MATCHes reads as a pipeline whose rows
            // the writes apply to.
            // A named or shortest path also reads as a pipeline: the read
            // lowering binds it (`MATCH p = (:X)-->() DETACH DELETE p`).
            let flat = match_clauses.iter().all(|clause| {
                is_instance(*clause, sys::CYPHER_AST_MATCH)
                    && !sys::cypher_ast_match_is_optional(*clause)
                    && !match_names_a_path(*clause)
            });
            let source = if flat {
                None
            } else {
                Some(Box::new(lower_read_source(&match_clauses, parameters)?))
            };
            for match_clause in match_clauses.into_iter().filter(|_| flat) {
                if sys::cypher_ast_match_nhints(match_clause) != 0 {
                    return unsupported("MATCH hints are not executable in Query engine mutations");
                }
                let pattern = checked_node(sys::cypher_ast_match_get_pattern(match_clause))?;
                // ponytail: flattening makes relationship uniqueness span every MATCH
                // of a mutation — stricter than Cypher only when two clauses bind the
                // same relationship (fewer matches, never more). Carry per-clause
                // groups, as reads do, if that case ever matters.
                patterns.extend(lower_row_patterns(pattern, parameters)?);
                let match_predicate = sys::cypher_ast_match_get_predicate(match_clause);
                if !match_predicate.is_null() {
                    predicate = Some(and_row_predicates(
                        predicate,
                        lower_row_predicate(match_predicate, parameters)?,
                    ));
                }
            }

            Ok(Some(ParsedMutationQuery {
                patterns,
                predicate,
                actions,
                tail,
                source,
            }))
        }
    }

    fn ensure_no_parse_errors(&self) -> Result<()> {
        unsafe {
            let error_count = sys::cypher_parse_result_nerrors(self.result);
            if error_count == 0 {
                return Ok(());
            }

            let error = sys::cypher_parse_result_get_error(self.result, 0);
            if error.is_null() {
                return Err(parse_error(format!(
                    "libcypher-parser reported {error_count} parse errors"
                )));
            }

            let message = sys::cypher_parse_error_message(error);
            if message.is_null() {
                return Err(parse_error(format!(
                    "libcypher-parser reported {error_count} parse errors"
                )));
            }

            Err(parse_error(c_string(message)))
        }
    }
}

#[cfg(feature = "client-api")]
struct UnwindBoundEdgeCreateTemplate {
    edge_type: String,
    source_field: String,
    destination_field: String,
    source_label: String,
    destination_label: String,
    relationship_id_field: Option<String>,
    relationship_binding: Option<String>,
    property_fields: BTreeMap<String, String>,
    update_if_newer_by: Option<String>,
    create_only_properties: BTreeSet<String>,
}

#[cfg(feature = "client-api")]
struct UnwindVertexUpsertTemplate {
    label: String,
    vertex_field: String,
    property_fields: BTreeMap<String, String>,
    update_if_newer_by: Option<String>,
    create_only_properties: BTreeSet<String>,
}

#[cfg(feature = "client-api")]
/// Whether a SET clause names one of the `__hydradb_*` update directives
/// only the vertex-upsert batch understands.
fn set_names_batch_directive(set_clause: *const AstNode) -> Result<bool> {
    unsafe {
        for idx in 0..sys::cypher_ast_set_nitems(set_clause) {
            let item = checked_node(sys::cypher_ast_set_get_item(set_clause, idx))?;
            if !is_instance(item, sys::CYPHER_AST_SET_PROPERTY) {
                continue;
            }
            let property = checked_node(sys::cypher_ast_set_property_get_property(item))?;
            if let Some((_, property)) = property_expression_binding(property)? {
                if property.starts_with("__hydradb_") {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}

#[cfg(feature = "client-api")]
fn unwind_vertex_upsert_template(
    merge_clause: *const AstNode,
    set_clause: *const AstNode,
    unwind_alias: &str,
) -> Result<UnwindVertexUpsertTemplate> {
    unsafe {
        let path = checked_node(sys::cypher_ast_merge_get_pattern_path(merge_clause))?;
        ensure_instance(path, sys::CYPHER_AST_PATTERN_PATH, "UNWIND MERGE vertex")?;
        if sys::cypher_ast_pattern_path_nelements(path) != 1 {
            return unsupported("UNWIND vertex MERGE requires exactly one node");
        }
        let node = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
        ensure_instance(node, sys::CYPHER_AST_NODE_PATTERN, "UNWIND MERGE vertex")?;
        if sys::cypher_ast_node_pattern_nlabels(node) != 0 {
            return unsupported(
                "UNWIND vertex upsert MERGE pattern matches only id; apply labels with SET",
            );
        }
        let node_binding = node_identifier(node)?.ok_or_else(|| {
            unsupported_value("UNWIND vertex upsert MERGE node requires a binding")
        })?;
        let properties = checked_node(sys::cypher_ast_node_pattern_get_properties(node))?;
        let mut fields = unwind_row_property_fields(properties, unwind_alias, "vertex MERGE")?;
        let vertex_field = fields
            .remove("id")
            .ok_or_else(|| unsupported_value("UNWIND vertex MERGE requires id: row.<field>"))?;
        if !fields.is_empty() {
            return unsupported(
                "UNWIND vertex upsert MERGE pattern matches only id; apply properties with SET",
            );
        }

        ensure_instance(set_clause, sys::CYPHER_AST_SET, "UNWIND vertex SET")?;
        let mut label = None;
        let mut property_fields = BTreeMap::new();
        let mut update_if_newer_by = None;
        let mut create_only_properties = BTreeSet::new();
        for index in 0..sys::cypher_ast_set_nitems(set_clause) {
            let item = checked_node(sys::cypher_ast_set_get_item(set_clause, index))?;
            if is_instance(item, sys::CYPHER_AST_SET_LABELS) {
                let binding = identifier_name(checked_node(
                    sys::cypher_ast_set_labels_get_identifier(item),
                )?)?;
                if binding != node_binding {
                    return unsupported("UNWIND vertex SET label references the wrong node");
                }
                if sys::cypher_ast_set_labels_nlabels(item) != 1 || label.is_some() {
                    return unsupported("UNWIND vertex upsert requires exactly one SET label");
                }
                let value =
                    label_name(checked_node(sys::cypher_ast_set_labels_get_label(item, 0))?)?;
                validate_component("label", &value)?;
                label = Some(value);
                continue;
            }
            if is_instance(item, sys::CYPHER_AST_SET_PROPERTY) {
                let property = checked_node(sys::cypher_ast_set_property_get_property(item))?;
                let Some((binding, property)) = property_expression_binding(property)? else {
                    return unsupported("UNWIND vertex SET requires <node>.<property>");
                };
                if binding != node_binding {
                    return unsupported("UNWIND vertex SET property references the wrong node");
                }
                if property == "id" {
                    return unsupported("UNWIND vertex SET cannot update node id");
                }
                validate_component("property", &property)?;
                let expression = checked_node(sys::cypher_ast_set_property_get_expression(item))?;
                let Some((binding, field)) = property_expression_binding(expression)? else {
                    return unsupported(
                        "UNWIND vertex SET values must read fields from the row map",
                    );
                };
                if binding != unwind_alias {
                    return unsupported("UNWIND vertex SET value references the wrong row alias");
                }
                if property == UPDATE_IF_NEWER_MARKER {
                    if update_if_newer_by.replace(field).is_some() {
                        return unsupported("UNWIND vertex SET repeats the update guard");
                    }
                    continue;
                }
                if let Some(create_only_property) = property.strip_prefix(CREATE_ONLY_MARKER_PREFIX)
                {
                    validate_component("property", create_only_property)?;
                    if field != create_only_property {
                        return unsupported(
                            "UNWIND vertex create-only marker must read the same row field",
                        );
                    }
                    create_only_properties.insert(create_only_property.to_string());
                    continue;
                }
                if property_fields.insert(property.clone(), field).is_some() {
                    return unsupported(format!("UNWIND vertex SET repeats property {property}"));
                }
                continue;
            }
            return unsupported("UNWIND vertex upsert supports SET labels and properties only");
        }
        validate_merge_policy(
            &property_fields,
            update_if_newer_by.as_deref(),
            &create_only_properties,
            "vertex",
        )?;
        Ok(UnwindVertexUpsertTemplate {
            label: label.ok_or_else(|| {
                unsupported_value("UNWIND vertex upsert requires exactly one SET label")
            })?,
            vertex_field,
            property_fields,
            update_if_newer_by,
            create_only_properties,
        })
    }
}

#[cfg(feature = "client-api")]
fn unwind_row_property_fields(
    properties: *const AstNode,
    unwind_alias: &str,
    operation: &str,
) -> Result<BTreeMap<String, String>> {
    unsafe {
        ensure_instance(properties, sys::CYPHER_AST_MAP, "UNWIND property map")?;
        let mut fields = BTreeMap::new();
        for index in 0..sys::cypher_ast_map_nentries(properties) {
            let property = prop_name(checked_node(sys::cypher_ast_map_get_key(
                properties, index,
            ))?)?;
            validate_component("property", &property)?;
            let value = checked_node(sys::cypher_ast_map_get_value(properties, index))?;
            let Some((binding, field)) = property_expression_binding(value)? else {
                return unsupported(format!(
                    "UNWIND {operation} properties must read from the row map"
                ));
            };
            if binding != unwind_alias {
                return unsupported(format!(
                    "UNWIND {operation} property references the wrong row alias"
                ));
            }
            if fields.insert(property.clone(), field).is_some() {
                return unsupported(format!("UNWIND {operation} repeats property {property}"));
            }
        }
        Ok(fields)
    }
}

#[cfg(feature = "client-api")]
fn unwind_bound_edge_create_template(
    match_pattern: *const AstNode,
    create_pattern: *const AstNode,
    unwind_alias: &str,
) -> Result<UnwindBoundEdgeCreateTemplate> {
    unsafe {
        ensure_instance(
            create_pattern,
            sys::CYPHER_AST_PATTERN,
            "UNWIND CREATE pattern",
        )?;
        if sys::cypher_ast_pattern_npaths(create_pattern) != 1 {
            return unsupported("UNWIND MATCH CREATE requires one relationship pattern");
        }
        let path = checked_node(sys::cypher_ast_pattern_get_path(create_pattern, 0))?;
        unwind_bound_edge_path_template(match_pattern, path, unwind_alias, "CREATE")
    }
}

#[cfg(feature = "client-api")]
fn unwind_bound_edge_merge_template(
    match_pattern: *const AstNode,
    merge_clause: *const AstNode,
    set_clause: Option<*const AstNode>,
    unwind_alias: &str,
) -> Result<UnwindBoundEdgeCreateTemplate> {
    unsafe {
        let path = checked_node(sys::cypher_ast_merge_get_pattern_path(merge_clause))?;
        let mut template =
            unwind_bound_edge_path_template(match_pattern, path, unwind_alias, "MERGE")?;
        if !template.property_fields.is_empty() {
            return unsupported(
                "UNWIND relationship MERGE pattern matches only id; apply properties with SET",
            );
        }
        if let Some(set_clause) = set_clause {
            let fields = unwind_relationship_set_fields(
                set_clause,
                template.relationship_binding.as_deref().ok_or_else(|| {
                    unsupported_value("UNWIND relationship MERGE SET requires a binding")
                })?,
                unwind_alias,
            )?;
            template.property_fields = fields.property_fields;
            template.update_if_newer_by = fields.update_if_newer_by;
            template.create_only_properties = fields.create_only_properties;
        }
        Ok(template)
    }
}

#[cfg(feature = "client-api")]
struct UnwindRelationshipSetFields {
    property_fields: BTreeMap<String, String>,
    update_if_newer_by: Option<String>,
    create_only_properties: BTreeSet<String>,
}

#[cfg(feature = "client-api")]
fn unwind_relationship_set_fields(
    set_clause: *const AstNode,
    relationship_binding: &str,
    unwind_alias: &str,
) -> Result<UnwindRelationshipSetFields> {
    unsafe {
        ensure_instance(set_clause, sys::CYPHER_AST_SET, "UNWIND relationship SET")?;
        let mut property_fields = BTreeMap::new();
        let mut update_if_newer_by = None;
        let mut create_only_properties = BTreeSet::new();
        for index in 0..sys::cypher_ast_set_nitems(set_clause) {
            let item = checked_node(sys::cypher_ast_set_get_item(set_clause, index))?;
            if !is_instance(item, sys::CYPHER_AST_SET_PROPERTY) {
                return unsupported("UNWIND relationship MERGE supports SET properties only");
            }
            let property = checked_node(sys::cypher_ast_set_property_get_property(item))?;
            let Some((binding, property)) = property_expression_binding(property)? else {
                return unsupported("UNWIND relationship SET requires <relationship>.<property>");
            };
            if binding != relationship_binding {
                return unsupported("UNWIND relationship SET references the wrong relationship");
            }
            if property == "id" {
                return unsupported("UNWIND relationship SET cannot update relationship id");
            }
            validate_component("property", &property)?;
            let expression = checked_node(sys::cypher_ast_set_property_get_expression(item))?;
            let Some((binding, field)) = property_expression_binding(expression)? else {
                return unsupported("UNWIND relationship SET values must read from the row map");
            };
            if binding != unwind_alias {
                return unsupported("UNWIND relationship SET references the wrong row alias");
            }
            if property == UPDATE_IF_NEWER_MARKER {
                if update_if_newer_by.replace(field).is_some() {
                    return unsupported("UNWIND relationship SET repeats the update guard");
                }
                continue;
            }
            if let Some(create_only_property) = property.strip_prefix(CREATE_ONLY_MARKER_PREFIX) {
                validate_component("property", create_only_property)?;
                if field != create_only_property {
                    return unsupported(
                        "UNWIND relationship create-only marker must read the same row field",
                    );
                }
                create_only_properties.insert(create_only_property.to_string());
                continue;
            }
            if property_fields.insert(property.clone(), field).is_some() {
                return unsupported(format!(
                    "UNWIND relationship SET repeats property {property}"
                ));
            }
        }
        validate_merge_policy(
            &property_fields,
            update_if_newer_by.as_deref(),
            &create_only_properties,
            "relationship",
        )?;
        Ok(UnwindRelationshipSetFields {
            property_fields,
            update_if_newer_by,
            create_only_properties,
        })
    }
}

#[cfg(feature = "client-api")]
fn validate_merge_policy(
    property_fields: &BTreeMap<String, String>,
    update_if_newer_by: Option<&str>,
    create_only_properties: &BTreeSet<String>,
    kind: &str,
) -> Result<()> {
    if update_if_newer_by.is_none() && !create_only_properties.is_empty() {
        return unsupported(format!(
            "UNWIND {kind} create-only markers require an update guard"
        ));
    }
    if let Some(guard) = update_if_newer_by {
        if create_only_properties.contains(guard) {
            return unsupported(format!(
                "UNWIND {kind} update guard cannot also be create-only"
            ));
        }
        if property_fields.get(guard).map(String::as_str) != Some(guard) {
            return unsupported(format!(
                "UNWIND {kind} update guard must name a property assigned from the same row field"
            ));
        }
    }
    for property in create_only_properties {
        if property_fields.get(property).map(String::as_str) != Some(property.as_str()) {
            return unsupported(format!(
                "UNWIND {kind} create-only marker must name a property assigned from the same row field"
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "client-api")]
fn unwind_bound_edge_path_template(
    match_pattern: *const AstNode,
    path: *const AstNode,
    unwind_alias: &str,
    operation: &str,
) -> Result<UnwindBoundEdgeCreateTemplate> {
    unsafe {
        ensure_instance(
            match_pattern,
            sys::CYPHER_AST_PATTERN,
            "UNWIND MATCH pattern",
        )?;
        if sys::cypher_ast_pattern_npaths(match_pattern) != 2 {
            return unsupported(format!(
                "UNWIND MATCH {operation} requires exactly two endpoint nodes"
            ));
        }
        let mut endpoints = BTreeMap::<String, (String, String)>::new();
        for index in 0..2 {
            let path = checked_node(sys::cypher_ast_pattern_get_path(match_pattern, index))?;
            ensure_instance(path, sys::CYPHER_AST_PATTERN_PATH, "UNWIND MATCH endpoint")?;
            if sys::cypher_ast_pattern_path_nelements(path) != 1 {
                return unsupported(format!(
                    "UNWIND MATCH {operation} endpoints must be node patterns"
                ));
            }
            let node = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
            ensure_instance(
                node,
                sys::CYPHER_AST_NODE_PATTERN,
                "UNWIND MATCH endpoint node",
            )?;
            let binding = node_identifier(node)?.ok_or_else(|| {
                unsupported_value(format!(
                    "UNWIND MATCH {operation} endpoints require bindings"
                ))
            })?;
            let (field, label) = unwind_labeled_node_id_field(node, unwind_alias)?;
            if endpoints.insert(binding.clone(), (field, label)).is_some() {
                return unsupported(format!(
                    "UNWIND MATCH {operation} repeats endpoint binding {binding}"
                ));
            }
        }
        ensure_instance(
            path,
            sys::CYPHER_AST_PATTERN_PATH,
            "UNWIND relationship path",
        )?;
        if sys::cypher_ast_pattern_path_nelements(path) != 3 {
            return unsupported(format!(
                "UNWIND MATCH {operation} supports one-hop relationships only"
            ));
        }
        let left = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
        let relationship = checked_node(sys::cypher_ast_pattern_path_get_element(path, 1))?;
        let right = checked_node(sys::cypher_ast_pattern_path_get_element(path, 2))?;
        ensure_instance(
            left,
            sys::CYPHER_AST_NODE_PATTERN,
            "UNWIND relationship source",
        )?;
        ensure_instance(
            relationship,
            sys::CYPHER_AST_REL_PATTERN,
            "UNWIND relationship",
        )?;
        ensure_instance(
            right,
            sys::CYPHER_AST_NODE_PATTERN,
            "UNWIND relationship destination",
        )?;
        if !sys::cypher_ast_node_pattern_get_properties(left).is_null()
            || !sys::cypher_ast_node_pattern_get_properties(right).is_null()
            || sys::cypher_ast_node_pattern_nlabels(left) != 0
            || sys::cypher_ast_node_pattern_nlabels(right) != 0
        {
            return unsupported(format!(
                "UNWIND MATCH {operation} must reference bound endpoint variables"
            ));
        }
        if !sys::cypher_ast_rel_pattern_get_varlength(relationship).is_null()
            || sys::cypher_ast_rel_pattern_nreltypes(relationship) != 1
        {
            return unsupported(format!(
                "UNWIND MATCH {operation} requires one fixed relationship type"
            ));
        }
        let left_binding = node_identifier(left)?.ok_or_else(|| {
            unsupported_value(format!(
                "UNWIND MATCH {operation} source must reference a binding"
            ))
        })?;
        let right_binding = node_identifier(right)?.ok_or_else(|| {
            unsupported_value(format!(
                "UNWIND MATCH {operation} destination must reference a binding"
            ))
        })?;
        let left_endpoint = endpoints.get(&left_binding).ok_or_else(|| {
            unsupported_value(format!(
                "UNWIND {operation} source {left_binding} is not matched"
            ))
        })?;
        let right_endpoint = endpoints.get(&right_binding).ok_or_else(|| {
            unsupported_value(format!(
                "UNWIND {operation} destination {right_binding} is not matched"
            ))
        })?;
        let edge_type = reltype_name(checked_node(sys::cypher_ast_rel_pattern_get_reltype(
            relationship,
            0,
        ))?)?;
        let relationship_properties = sys::cypher_ast_rel_pattern_get_properties(relationship);
        let (relationship_id_field, property_fields) = if relationship_properties.is_null() {
            (None, BTreeMap::new())
        } else {
            let mut fields = unwind_row_property_fields(
                relationship_properties,
                unwind_alias,
                &format!("relationship {operation}"),
            )?;
            let relationship_id_field = fields.remove("id").ok_or_else(|| {
                unsupported_value(format!(
                    "UNWIND relationship {operation} properties require id: row.<field>"
                ))
            })?;
            (Some(relationship_id_field), fields)
        };
        let relationship_binding = rel_identifier(relationship)?;
        match sys::cypher_ast_rel_pattern_get_direction(relationship) {
            sys::cypher_rel_direction::CYPHER_REL_OUTBOUND => Ok(UnwindBoundEdgeCreateTemplate {
                edge_type,
                source_field: left_endpoint.0.clone(),
                destination_field: right_endpoint.0.clone(),
                source_label: left_endpoint.1.clone(),
                destination_label: right_endpoint.1.clone(),
                relationship_id_field,
                relationship_binding,
                property_fields,
                update_if_newer_by: None,
                create_only_properties: BTreeSet::new(),
            }),
            sys::cypher_rel_direction::CYPHER_REL_INBOUND => Ok(UnwindBoundEdgeCreateTemplate {
                edge_type,
                source_field: right_endpoint.0.clone(),
                destination_field: left_endpoint.0.clone(),
                source_label: right_endpoint.1.clone(),
                destination_label: left_endpoint.1.clone(),
                relationship_id_field,
                relationship_binding,
                property_fields,
                update_if_newer_by: None,
                create_only_properties: BTreeSet::new(),
            }),
            sys::cypher_rel_direction::CYPHER_REL_BIDIRECTIONAL => unsupported(format!(
                "UNWIND MATCH {operation} does not support undirected relationships"
            )),
        }
    }
}

#[cfg(feature = "client-api")]
fn unwind_labeled_node_id_field(
    node: *const AstNode,
    unwind_alias: &str,
) -> Result<(String, String)> {
    unsafe {
        if sys::cypher_ast_node_pattern_nlabels(node) != 1 {
            return unsupported("UNWIND MATCH CREATE endpoints require exactly one label");
        }
        let label = label_name(checked_node(sys::cypher_ast_node_pattern_get_label(
            node, 0,
        ))?)?;
        let properties = checked_node(sys::cypher_ast_node_pattern_get_properties(node))?;
        ensure_instance(
            properties,
            sys::CYPHER_AST_MAP,
            "UNWIND MATCH endpoint properties",
        )?;
        if sys::cypher_ast_map_nentries(properties) != 1 {
            return unsupported("UNWIND MATCH CREATE endpoints support only the id property");
        }
        let key = prop_name(checked_node(sys::cypher_ast_map_get_key(properties, 0))?)?;
        if key != "id" {
            return unsupported("UNWIND MATCH CREATE endpoint property must be id");
        }
        let value = checked_node(sys::cypher_ast_map_get_value(properties, 0))?;
        let Some((binding, field)) = property_expression_binding(value)? else {
            return unsupported("UNWIND MATCH CREATE endpoint id must read from the row map");
        };
        if binding != unwind_alias {
            return unsupported("UNWIND MATCH CREATE endpoint references the wrong row alias");
        }
        Ok((field, label))
    }
}

#[cfg(feature = "client-api")]
struct UnwindRelationshipPropertyDeleteTemplate {
    binding: String,
    edge_type: String,
    property: String,
    value_field: String,
}

#[cfg(feature = "client-api")]
fn unwind_relationship_property_delete_template(
    pattern: *const AstNode,
    unwind_alias: &str,
) -> Result<Option<UnwindRelationshipPropertyDeleteTemplate>> {
    unsafe {
        ensure_instance(
            pattern,
            sys::CYPHER_AST_PATTERN,
            "UNWIND relationship pattern",
        )?;
        if sys::cypher_ast_pattern_npaths(pattern) != 1 {
            return Ok(None);
        }
        let path = checked_node(sys::cypher_ast_pattern_get_path(pattern, 0))?;
        ensure_instance(
            path,
            sys::CYPHER_AST_PATTERN_PATH,
            "UNWIND relationship path",
        )?;
        if sys::cypher_ast_pattern_path_nelements(path) != 3 {
            return Ok(None);
        }
        let left = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
        let relationship = checked_node(sys::cypher_ast_pattern_path_get_element(path, 1))?;
        let right = checked_node(sys::cypher_ast_pattern_path_get_element(path, 2))?;
        ensure_instance(
            left,
            sys::CYPHER_AST_NODE_PATTERN,
            "UNWIND relationship source",
        )?;
        ensure_instance(
            relationship,
            sys::CYPHER_AST_REL_PATTERN,
            "UNWIND relationship",
        )?;
        ensure_instance(
            right,
            sys::CYPHER_AST_NODE_PATTERN,
            "UNWIND relationship target",
        )?;
        let properties = sys::cypher_ast_rel_pattern_get_properties(relationship);
        if properties.is_null() {
            return Ok(None);
        }
        if !sys::cypher_ast_node_pattern_get_properties(left).is_null()
            || !sys::cypher_ast_node_pattern_get_properties(right).is_null()
            || sys::cypher_ast_node_pattern_nlabels(left) != 0
            || sys::cypher_ast_node_pattern_nlabels(right) != 0
            || !sys::cypher_ast_rel_pattern_get_varlength(relationship).is_null()
            || sys::cypher_ast_rel_pattern_nreltypes(relationship) != 1
        {
            return unsupported(
                "UNWIND relationship property DELETE requires anonymous endpoints and one edge type",
            );
        }
        ensure_instance(
            properties,
            sys::CYPHER_AST_MAP,
            "UNWIND relationship properties",
        )?;
        if sys::cypher_ast_map_nentries(properties) != 1 {
            return unsupported(
                "UNWIND relationship property DELETE requires exactly one property",
            );
        }
        let property = prop_name(checked_node(sys::cypher_ast_map_get_key(properties, 0))?)?;
        let value = checked_node(sys::cypher_ast_map_get_value(properties, 0))?;
        let Some((binding, value_field)) = property_expression_binding(value)? else {
            return unsupported("UNWIND relationship property value must read from the row map");
        };
        if binding != unwind_alias {
            return unsupported("UNWIND relationship property references the wrong row alias");
        }
        Ok(Some(UnwindRelationshipPropertyDeleteTemplate {
            binding: rel_identifier(relationship)?.ok_or_else(|| {
                unsupported_value("UNWIND relationship property DELETE requires a binding")
            })?,
            edge_type: reltype_name(checked_node(sys::cypher_ast_rel_pattern_get_reltype(
                relationship,
                0,
            ))?)?,
            property,
            value_field,
        }))
    }
}

#[cfg(feature = "client-api")]
fn unwind_vertex_delete_template(
    pattern: *const AstNode,
    unwind_alias: &str,
) -> Result<Option<(String, String)>> {
    unsafe {
        ensure_instance(pattern, sys::CYPHER_AST_PATTERN, "UNWIND vertex pattern")?;
        if sys::cypher_ast_pattern_npaths(pattern) != 1 {
            return Ok(None);
        }
        let path = checked_node(sys::cypher_ast_pattern_get_path(pattern, 0))?;
        ensure_instance(path, sys::CYPHER_AST_PATTERN_PATH, "UNWIND vertex path")?;
        if sys::cypher_ast_pattern_path_nelements(path) != 1 {
            return Ok(None);
        }
        let node = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
        ensure_instance(node, sys::CYPHER_AST_NODE_PATTERN, "UNWIND vertex")?;
        let binding = node_identifier(node)?
            .ok_or_else(|| unsupported_value("UNWIND vertex DELETE requires a named vertex"))?;
        let field = unwind_node_id_field(node, unwind_alias, true)?
            .ok_or_else(|| unsupported_value("UNWIND vertex DELETE requires an id field"))?;
        Ok(Some((binding, field)))
    }
}

impl Drop for ParsedCypher {
    fn drop(&mut self) {
        unsafe {
            sys::cypher_parse_result_free(self.result);
        }
    }
}

/// Passes of `ParsedCypher::regrouped_operators` before a statement is
/// refused: each settles one more level of regions nested in operands.
const MAX_OPERATOR_REGROUP_PASSES: usize = 8;

/// The operator levels libcypher-parser 0.6.2 groups unlike openCypher, from
/// loosest: one comparison chain (`a < b = c` is `a < b AND b = c`; it makes
/// `=` and `<>` binary operators below `<`), the string, list and null
/// predicates (it binds them tighter than `+`: `1 + 2 IN [3]` was
/// `1 + (2 IN [3])`), `+ -`, `* / %`, then `^` (right-associative there,
/// left in openCypher), and the prefix `-`/`+` below them all (`-1 IN [-1]`
/// was `-(1 IN [-1])`). TCK `expressions/precedence`, checked on Neo4j 5.26.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum OperatorLevel {
    Comparison,
    Predicate,
    Additive,
    Multiplicative,
    Power,
}

/// An operator region as a tree: libcypher-parser's grouping or openCypher's.
#[derive(Clone, Debug, PartialEq, Eq)]
enum RegroupedExpr {
    /// An operand's text, already parenthesized where it needs to be.
    Operand(String),
    Infix(
        &'static str,
        OperatorLevel,
        Box<RegroupedExpr>,
        Box<RegroupedExpr>,
    ),
    Prefix(&'static str, Box<RegroupedExpr>),
    Postfix(&'static str, Box<RegroupedExpr>),
    /// A chain of two or more comparisons, each pair its own.
    Chain(Vec<RegroupedExpr>),
}

enum RegroupToken {
    Operand(RegroupedExpr),
    Infix(&'static str, OperatorLevel),
    Prefix(&'static str),
    Postfix(&'static str),
}

fn infix_operator(op: *const sys::cypher_operator_t) -> Option<(&'static str, OperatorLevel)> {
    use OperatorLevel::*;
    unsafe {
        let table: [(*const sys::cypher_operator_t, &'static str, OperatorLevel); 17] = [
            (sys::CYPHER_OP_EQUAL, "=", Comparison),
            (sys::CYPHER_OP_NEQUAL, "<>", Comparison),
            (sys::CYPHER_OP_LT, "<", Comparison),
            (sys::CYPHER_OP_GT, ">", Comparison),
            (sys::CYPHER_OP_LTE, "<=", Comparison),
            (sys::CYPHER_OP_GTE, ">=", Comparison),
            (sys::CYPHER_OP_IN, "IN", Predicate),
            (sys::CYPHER_OP_STARTS_WITH, "STARTS WITH", Predicate),
            (sys::CYPHER_OP_ENDS_WITH, "ENDS WITH", Predicate),
            (sys::CYPHER_OP_CONTAINS, "CONTAINS", Predicate),
            (sys::CYPHER_OP_REGEX, "=~", Predicate),
            (sys::CYPHER_OP_PLUS, "+", Additive),
            (sys::CYPHER_OP_MINUS, "-", Additive),
            (sys::CYPHER_OP_MULT, "*", Multiplicative),
            (sys::CYPHER_OP_DIV, "/", Multiplicative),
            (sys::CYPHER_OP_MOD, "%", Multiplicative),
            (sys::CYPHER_OP_POW, "^", Power),
        ];
        table
            .into_iter()
            .find(|(candidate, _, _)| std::ptr::eq(*candidate, op))
            .map(|(_, text, level)| (text, level))
    }
}

/// `Some(true)` for a prefix, `Some(false)` for a postfix operator of a region.
fn unary_region_operator(op: *const sys::cypher_operator_t) -> Option<(&'static str, bool)> {
    unsafe {
        [
            (sys::CYPHER_OP_UNARY_MINUS, "-", true),
            (sys::CYPHER_OP_UNARY_PLUS, "+", true),
            (sys::CYPHER_OP_IS_NULL, "IS NULL", false),
            (sys::CYPHER_OP_IS_NOT_NULL, "IS NOT NULL", false),
        ]
        .into_iter()
        .find(|(candidate, _, _)| std::ptr::eq(*candidate, op))
        .map(|(_, text, prefix)| (text, prefix))
    }
}

fn is_region_operator(node: *const AstNode) -> bool {
    unsafe {
        if is_instance(node, sys::CYPHER_AST_BINARY_OPERATOR) {
            return infix_operator(sys::cypher_ast_binary_operator_get_operator(node)).is_some();
        }
        if is_instance(node, sys::CYPHER_AST_UNARY_OPERATOR) {
            return unary_region_operator(sys::cypher_ast_unary_operator_get_operator(node))
                .is_some();
        }
        is_instance(node, sys::CYPHER_AST_COMPARISON)
    }
}

fn is_any_operator(node: *const AstNode) -> bool {
    unsafe {
        is_instance(node, sys::CYPHER_AST_BINARY_OPERATOR)
            || is_instance(node, sys::CYPHER_AST_UNARY_OPERATOR)
            || is_instance(node, sys::CYPHER_AST_COMPARISON)
    }
}

/// The node's source span, without the trailing whitespace ranges carry.
fn node_span(text: &str, node: *const AstNode) -> Option<(usize, usize)> {
    let range = unsafe { sys::cypher_astnode_range(node) };
    let start = usize::try_from(range.start.offset).ok()?;
    let end = usize::try_from(range.end.offset).ok()?;
    let slice = text.get(start..end)?;
    Some((start, start + slice.trim_end().len()))
}

/// Whether the node sits inside its own pair of parentheses: the `(` before
/// it closes at the `)` after it. Strings and quoted names are skipped.
fn is_parenthesized(text: &str, node: *const AstNode) -> bool {
    let Some((start, end)) = node_span(text, node) else {
        return false;
    };
    let bytes = text.as_bytes();
    let Some(open) = bytes[..start]
        .iter()
        .rposition(|byte| !byte.is_ascii_whitespace())
    else {
        return false;
    };
    let Some(close) = bytes[end..]
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .map(|offset| end + offset)
    else {
        return false;
    };
    if bytes[open] != b'(' || bytes[close] != b')' {
        return false;
    }
    let mut depth = 0_usize;
    let mut index = open;
    while index <= close {
        match bytes[index] {
            quote @ (b'\'' | b'"' | b'`') => {
                index += 1;
                while index < close && bytes[index] != quote {
                    if bytes[index] == b'\\' && quote != b'`' {
                        index += 1;
                    }
                    index += 1;
                }
            }
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return index == close;
                }
            }
            _ => {}
        }
        index += 1;
    }
    false
}

/// An operand that is not part of the region: its text, parenthesized when
/// it is an operator the region leaves alone (`AND`, `NOT`), so it keeps
/// the grouping libcypher-parser gave it; a parenthesized region inside is
/// regrouped with the rest.
unsafe fn region_operand(text: &str, node: *const AstNode) -> Result<Option<RegroupedExpr>> {
    if is_region_operator(node) {
        return regroup_region(text, node);
    }
    let Some((start, end)) = node_span(text, node) else {
        return Ok(None);
    };
    let operand = &text[start..end];
    if contains_cypher_comment(operand) {
        return Ok(None);
    }
    Ok(Some(RegroupedExpr::Operand(if is_any_operator(node) {
        format!("({operand})")
    } else {
        operand.to_string()
    })))
}

fn contains_cypher_comment(text: &str) -> bool {
    text.contains("//") || text.contains("/*")
}

/// The region's operands and operators in source order. `None` gives up
/// on the region, leaving libcypher-parser's grouping in place.
unsafe fn flatten_region(
    text: &str,
    node: *const AstNode,
    root: bool,
    tokens: &mut Vec<RegroupToken>,
) -> Result<Option<()>> {
    if !is_region_operator(node) || (!root && is_parenthesized(text, node)) {
        let Some(operand) = region_operand(text, node)? else {
            return Ok(None);
        };
        tokens.push(RegroupToken::Operand(operand));
        return Ok(Some(()));
    }
    if is_instance(node, sys::CYPHER_AST_BINARY_OPERATOR) {
        let Some((op, level)) = infix_operator(sys::cypher_ast_binary_operator_get_operator(node))
        else {
            return Ok(None);
        };
        if flatten_region(
            text,
            sys::cypher_ast_binary_operator_get_argument1(node),
            false,
            tokens,
        )?
        .is_none()
        {
            return Ok(None);
        }
        tokens.push(RegroupToken::Infix(op, level));
        return flatten_region(
            text,
            sys::cypher_ast_binary_operator_get_argument2(node),
            false,
            tokens,
        );
    }
    if is_instance(node, sys::CYPHER_AST_COMPARISON) {
        let length = sys::cypher_ast_comparison_get_length(node);
        for index in 0..=length {
            if index > 0 {
                let Some((op, level)) =
                    infix_operator(sys::cypher_ast_comparison_get_operator(node, index - 1))
                else {
                    return Ok(None);
                };
                tokens.push(RegroupToken::Infix(op, level));
            }
            if flatten_region(
                text,
                sys::cypher_ast_comparison_get_argument(node, index),
                false,
                tokens,
            )?
            .is_none()
            {
                return Ok(None);
            }
        }
        return Ok(Some(()));
    }
    let Some((op, prefix)) =
        unary_region_operator(sys::cypher_ast_unary_operator_get_operator(node))
    else {
        return Ok(None);
    };
    if prefix {
        tokens.push(RegroupToken::Prefix(op));
    }
    flatten_region(
        text,
        sys::cypher_ast_unary_operator_get_argument(node),
        false,
        tokens,
    )?;
    if !prefix {
        tokens.push(RegroupToken::Postfix(op));
    }
    Ok(Some(()))
}

/// libcypher-parser's own grouping of the region, as a tree.
unsafe fn parsed_region(
    text: &str,
    node: *const AstNode,
    root: bool,
) -> Result<Option<RegroupedExpr>> {
    if !is_region_operator(node) || (!root && is_parenthesized(text, node)) {
        return region_operand(text, node);
    }
    if is_instance(node, sys::CYPHER_AST_BINARY_OPERATOR) {
        let Some((op, level)) = infix_operator(sys::cypher_ast_binary_operator_get_operator(node))
        else {
            return Ok(None);
        };
        let (Some(left), Some(right)) = (
            parsed_region(
                text,
                sys::cypher_ast_binary_operator_get_argument1(node),
                false,
            )?,
            parsed_region(
                text,
                sys::cypher_ast_binary_operator_get_argument2(node),
                false,
            )?,
        ) else {
            return Ok(None);
        };
        return Ok(Some(RegroupedExpr::Infix(
            op,
            level,
            Box::new(left),
            Box::new(right),
        )));
    }
    if is_instance(node, sys::CYPHER_AST_COMPARISON) {
        let length = sys::cypher_ast_comparison_get_length(node);
        let mut arguments = Vec::new();
        for index in 0..=length {
            let Some(argument) = parsed_region(
                text,
                sys::cypher_ast_comparison_get_argument(node, index),
                false,
            )?
            else {
                return Ok(None);
            };
            arguments.push(argument);
        }
        let mut pairs = Vec::new();
        for index in 0..length {
            let Some((op, level)) =
                infix_operator(sys::cypher_ast_comparison_get_operator(node, index))
            else {
                return Ok(None);
            };
            pairs.push(RegroupedExpr::Infix(
                op,
                level,
                Box::new(arguments[index as usize].clone()),
                Box::new(arguments[index as usize + 1].clone()),
            ));
        }
        return Ok(Some(chain_of(pairs)));
    }
    let Some((op, prefix)) =
        unary_region_operator(sys::cypher_ast_unary_operator_get_operator(node))
    else {
        return Ok(None);
    };
    let Some(argument) = parsed_region(
        text,
        sys::cypher_ast_unary_operator_get_argument(node),
        false,
    )?
    else {
        return Ok(None);
    };
    Ok(Some(if prefix {
        RegroupedExpr::Prefix(op, Box::new(argument))
    } else {
        RegroupedExpr::Postfix(op, Box::new(argument))
    }))
}

fn chain_of(mut pairs: Vec<RegroupedExpr>) -> RegroupedExpr {
    if pairs.len() == 1 {
        pairs.remove(0)
    } else {
        RegroupedExpr::Chain(pairs)
    }
}

/// openCypher's grouping of a region (`flatten_region` order), by
/// precedence climbing; `None` if the tokens do not form an expression.
fn regroup_tokens(tokens: Vec<RegroupToken>) -> Option<RegroupedExpr> {
    struct Climb {
        tokens: std::iter::Peekable<std::vec::IntoIter<RegroupToken>>,
    }
    impl Climb {
        fn infix_at(&mut self, level: OperatorLevel) -> Option<&'static str> {
            match self.tokens.peek() {
                Some(RegroupToken::Infix(op, at)) if *at == level => {
                    let op = *op;
                    self.tokens.next();
                    Some(op)
                }
                _ => None,
            }
        }
        fn comparison(&mut self) -> Option<RegroupedExpr> {
            let mut operands = vec![self.predicate()?];
            let mut ops = Vec::new();
            while let Some(op) = self.infix_at(OperatorLevel::Comparison) {
                ops.push(op);
                operands.push(self.predicate()?);
            }
            if ops.is_empty() {
                return operands.pop();
            }
            let pairs = ops
                .iter()
                .enumerate()
                .map(|(index, op)| {
                    RegroupedExpr::Infix(
                        op,
                        OperatorLevel::Comparison,
                        Box::new(operands[index].clone()),
                        Box::new(operands[index + 1].clone()),
                    )
                })
                .collect();
            Some(chain_of(pairs))
        }
        fn predicate(&mut self) -> Option<RegroupedExpr> {
            let mut left = self.left_associative(OperatorLevel::Additive)?;
            loop {
                if let Some(op) = self.infix_at(OperatorLevel::Predicate) {
                    let right = self.left_associative(OperatorLevel::Additive)?;
                    left = RegroupedExpr::Infix(
                        op,
                        OperatorLevel::Predicate,
                        Box::new(left),
                        Box::new(right),
                    );
                } else if let Some(RegroupToken::Postfix(op)) = self.tokens.peek() {
                    let op = *op;
                    self.tokens.next();
                    left = RegroupedExpr::Postfix(op, Box::new(left));
                } else {
                    return Some(left);
                }
            }
        }
        fn left_associative(&mut self, level: OperatorLevel) -> Option<RegroupedExpr> {
            let operand = |climb: &mut Self| match level {
                OperatorLevel::Additive => climb.left_associative(OperatorLevel::Multiplicative),
                OperatorLevel::Multiplicative => climb.left_associative(OperatorLevel::Power),
                _ => climb.prefix(),
            };
            let mut left = operand(self)?;
            while let Some(op) = self.infix_at(level) {
                let right = operand(self)?;
                left = RegroupedExpr::Infix(op, level, Box::new(left), Box::new(right));
            }
            Some(left)
        }
        fn prefix(&mut self) -> Option<RegroupedExpr> {
            match self.tokens.next()? {
                RegroupToken::Prefix(op) => {
                    Some(RegroupedExpr::Prefix(op, Box::new(self.prefix()?)))
                }
                RegroupToken::Operand(operand) => Some(operand),
                _ => None,
            }
        }
    }
    let mut climb = Climb {
        tokens: tokens.into_iter().peekable(),
    };
    let expr = climb.comparison()?;
    climb.tokens.next().is_none().then_some(expr)
}

/// The region `node` roots, in openCypher's grouping.
unsafe fn regroup_region(text: &str, node: *const AstNode) -> Result<Option<RegroupedExpr>> {
    let mut tokens = Vec::new();
    if flatten_region(text, node, true, &mut tokens)?.is_none() {
        return Ok(None);
    }
    Ok(regroup_tokens(tokens))
}

/// Text libcypher-parser reads back as `expr`: an operand that is itself an
/// operation is parenthesized, except a left operand of `+ -` or `* / %` at
/// the same level, whose grouping it already gets right.
fn regrouped_text(expr: &RegroupedExpr) -> String {
    let operand = |child: &RegroupedExpr| match child {
        RegroupedExpr::Operand(text) => text.clone(),
        other => format!("({})", regrouped_text(other)),
    };
    match expr {
        RegroupedExpr::Operand(text) => text.clone(),
        RegroupedExpr::Infix(op, level, left, right) => {
            let left = match &**left {
                RegroupedExpr::Infix(_, inner, _, _)
                    if inner == level
                        && matches!(
                            level,
                            OperatorLevel::Additive | OperatorLevel::Multiplicative
                        ) =>
                {
                    regrouped_text(left)
                }
                other => operand(other),
            };
            format!("{left} {op} {}", operand(right))
        }
        RegroupedExpr::Prefix(op, argument) => format!("{op}{}", operand(argument)),
        RegroupedExpr::Postfix(op, argument) => format!("{} {op}", operand(argument)),
        RegroupedExpr::Chain(pairs) => pairs.iter().map(operand).collect::<Vec<_>>().join(" AND "),
    }
}

/// Every region under `node` whose grouping differs from openCypher's, as
/// `(start, end, replacement)` over `text`.
unsafe fn collect_operator_regroups(
    text: &str,
    node: *const AstNode,
    parent_in_region: bool,
    rewrites: &mut Vec<(usize, usize, String)>,
) -> Result<()> {
    if node.is_null() {
        return Ok(());
    }
    let in_region = is_region_operator(node);
    if in_region && (!parent_in_region || is_parenthesized(text, node)) {
        if let (Some(parsed), Some(regrouped), Some((start, end))) = (
            parsed_region(text, node, true)?,
            regroup_region(text, node)?,
            node_span(text, node),
        ) {
            if parsed != regrouped {
                rewrites.push((start, end, format!("({})", regrouped_text(&regrouped))));
            }
        }
    }
    for index in 0..sys::cypher_astnode_nchildren(node) {
        collect_operator_regroups(
            text,
            sys::cypher_astnode_get_child(node, index),
            in_region,
            rewrites,
        )?;
    }
    Ok(())
}

/// libcypher-parser reads `3 IN list[0]` as `(3 IN list)[0]`: a subscript or
/// slice binds to the whole IN before it. In openCypher it binds tighter
/// than any operator, to the operand just before it, so the operand and its
/// subscript are parenthesized: `3 IN (list[0])`. Only a subscript whose
/// base is an unparenthesized operation can be one the parser misread.
unsafe fn collect_subscript_regroups(
    text: &str,
    node: *const AstNode,
    rewrites: &mut Vec<(usize, usize, String)>,
) -> Result<()> {
    if node.is_null() {
        return Ok(());
    }
    let base = if is_instance(node, sys::CYPHER_AST_SUBSCRIPT_OPERATOR) {
        sys::cypher_ast_subscript_operator_get_expression(node)
    } else if is_instance(node, sys::CYPHER_AST_SLICE_OPERATOR) {
        sys::cypher_ast_slice_operator_get_expression(node)
    } else {
        std::ptr::null()
    };
    if !base.is_null() && is_region_operator(base) && !is_parenthesized(text, base) {
        // The operand the subscript belongs to: the operation's last one.
        let mut operand = base;
        loop {
            let next = if is_instance(operand, sys::CYPHER_AST_BINARY_OPERATOR) {
                sys::cypher_ast_binary_operator_get_argument2(operand)
            } else if is_instance(operand, sys::CYPHER_AST_COMPARISON) {
                sys::cypher_ast_comparison_get_argument(
                    operand,
                    sys::cypher_ast_comparison_get_length(operand),
                )
            } else if is_instance(operand, sys::CYPHER_AST_UNARY_OPERATOR)
                && unary_region_operator(sys::cypher_ast_unary_operator_get_operator(operand))
                    .is_some_and(|(_, prefix)| prefix)
            {
                sys::cypher_ast_unary_operator_get_argument(operand)
            } else {
                break;
            };
            if next.is_null() {
                break;
            }
            operand = next;
            if !is_region_operator(operand) || is_parenthesized(text, operand) {
                break;
            }
        }
        if let (Some((start, end)), Some((operand_start, _))) =
            (node_span(text, node), node_span(text, operand))
        {
            if operand != base && start <= operand_start && operand_start < end {
                rewrites.push((
                    start,
                    end,
                    format!(
                        "{}({})",
                        &text[start..operand_start],
                        &text[operand_start..end]
                    ),
                ));
            }
        }
    }
    for index in 0..sys::cypher_astnode_nchildren(node) {
        collect_subscript_regroups(text, sys::cypher_astnode_get_child(node, index), rewrites)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum VariableKind {
    Node,
    Relationship,
    Path,
    /// Statically a non-graph value: bound from a literal.
    Value,
    /// Computed (an UNWIND of a collected list, a function): its type is
    /// known only at runtime, so any use is allowed.
    Unknown,
}

impl VariableKind {
    fn name(self) -> &'static str {
        match self {
            Self::Node => "node",
            Self::Relationship => "relationship",
            Self::Path => "path",
            Self::Value => "value",
            Self::Unknown => "value of unknown type",
        }
    }
}

/// The variable checks of Cypher's semantic analysis, which lowering alone
/// does not make: a name keeps one kind (node, relationship, path or value)
/// within a scope, and a MATCH binds a relationship variable at most once.
/// Neo4j raises these as compile-time `SyntaxError`s; without them a query
/// such as `WITH 1 AS n MATCH (n)` or `MATCH (r)-[r]->()` ran instead.
fn check_variable_kinds(clauses: &[*const AstNode]) -> Result<()> {
    variable_scope(clauses).map(|_| ())
}

/// `check_variable_kinds` for clauses that run after others (a write's
/// `WITH` / `RETURN` tail, an imported subquery): `outer` is in scope first.
fn check_variable_kinds_after(clauses: &[*const AstNode], outer: &BTreeSet<String>) -> Result<()> {
    let mut seed = segment_seed();
    for name in outer {
        seed.entry(name.clone()).or_insert(VariableKind::Unknown);
    }
    variable_scope_from(clauses, seed).map(|_| ())
}

/// The variables in scope where a write segment being lowered starts
/// (`parse_write_segment`); none outside one.
fn segment_seed() -> BTreeMap<String, VariableKind> {
    SEGMENT_SCOPE.with(|scope| scope.borrow().clone().unwrap_or_default())
}

/// The pattern paths a CREATE or MERGE clause writes (a named path's inner
/// path).
fn written_paths(clause: *const AstNode) -> Result<Vec<*const AstNode>> {
    unsafe {
        let mut paths = Vec::new();
        if is_instance(clause, sys::CYPHER_AST_CREATE) {
            let pattern = checked_node(sys::cypher_ast_create_get_pattern(clause))?;
            for idx in 0..sys::cypher_ast_pattern_npaths(pattern) {
                paths.push(checked_node(sys::cypher_ast_pattern_get_path(
                    pattern, idx,
                ))?);
            }
        } else {
            paths.push(checked_node(sys::cypher_ast_merge_get_pattern_path(
                clause,
            ))?);
        }
        paths
            .into_iter()
            .map(|path| {
                if is_instance(path, sys::CYPHER_AST_NAMED_PATH) {
                    checked_node(sys::cypher_ast_named_path_get_path(path))
                } else {
                    Ok(path)
                }
            })
            .filter(|path| {
                path.as_ref().map_or(true, |path| {
                    is_instance(*path, sys::CYPHER_AST_PATTERN_PATH)
                })
            })
            .collect()
    }
}

/// The variables in scope after `clauses`, each with its kind; an error when
/// a variable is redeclared as another kind.
fn variable_scope(clauses: &[*const AstNode]) -> Result<BTreeMap<String, VariableKind>> {
    variable_scope_from(clauses, segment_seed())
}

/// `variable_scope` starting from `seed`. Every expression of a clause this
/// models is checked against the scope as it stands there
/// (`check_clause_variables`); after a clause it does not model (FOREACH,
/// LOAD CSV) the rest are left to lowering.
fn variable_scope_from(
    clauses: &[*const AstNode],
    seed: BTreeMap<String, VariableKind>,
) -> Result<BTreeMap<String, VariableKind>> {
    unsafe {
        let mut scope = seed;
        let mut checking = true;
        let declare = |scope: &mut BTreeMap<String, VariableKind>,
                       name: String,
                       kind: VariableKind|
         -> Result<()> {
            match scope.get(&name) {
                None | Some(VariableKind::Unknown) => {
                    scope.insert(name, kind);
                    Ok(())
                }
                Some(existing) if *existing == kind && kind != VariableKind::Path => Ok(()),
                Some(existing) => Err(parse_error(format!(
                    "variable `{name}` is already declared as a {}, and cannot be a {}",
                    existing.name(),
                    kind.name()
                ))),
            }
        };
        for &clause in clauses {
            // `MATCH (a) MERGE (a)`: a lone node MERGE declares its variable;
            // one bound by an earlier clause is a compile-time error.
            if is_instance(clause, sys::CYPHER_AST_MERGE) {
                let path = checked_node(sys::cypher_ast_merge_get_pattern_path(clause))?;
                if sys::cypher_ast_pattern_path_nelements(path) == 1 {
                    let node = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
                    if let Some(name) = node_identifier(node)? {
                        if scope.contains_key(&name) {
                            return Err(parse_error(format!(
                                "variable `{name}` is already declared (VariableAlreadyBound)"
                            )));
                        }
                    }
                }
            }
            // `MATCH (a) CREATE (a)`: a lone node CREATE declares a new node.
            if is_instance(clause, sys::CYPHER_AST_CREATE) {
                let pattern = checked_node(sys::cypher_ast_create_get_pattern(clause))?;
                for idx in 0..sys::cypher_ast_pattern_npaths(pattern) {
                    let path = checked_node(sys::cypher_ast_pattern_get_path(pattern, idx))?;
                    if is_instance(path, sys::CYPHER_AST_PATTERN_PATH)
                        && sys::cypher_ast_pattern_path_nelements(path) == 1
                    {
                        let node = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
                        if let Some(name) = node_identifier(node)? {
                            if scope.contains_key(&name) {
                                return Err(parse_error(format!(
                                    "variable `{name}` is already declared (VariableAlreadyBound)"
                                )));
                            }
                        }
                    }
                }
            }
            let (pattern, is_match) = if is_instance(clause, sys::CYPHER_AST_MATCH) {
                (sys::cypher_ast_match_get_pattern(clause), true)
            } else if is_instance(clause, sys::CYPHER_AST_CREATE) {
                (sys::cypher_ast_create_get_pattern(clause), false)
            } else {
                (std::ptr::null(), false)
            };
            let mut paths = Vec::new();
            if !pattern.is_null() {
                for idx in 0..sys::cypher_ast_pattern_npaths(pattern) {
                    paths.push(checked_node(sys::cypher_ast_pattern_get_path(
                        pattern, idx,
                    ))?);
                }
            } else if is_instance(clause, sys::CYPHER_AST_MERGE) {
                paths.push(checked_node(sys::cypher_ast_merge_get_pattern_path(
                    clause,
                ))?);
            }
            let writes = is_instance(clause, sys::CYPHER_AST_CREATE)
                || is_instance(clause, sys::CYPHER_AST_MERGE);
            let mut relationships = BTreeSet::new();
            for path in paths {
                let path = if is_instance(path, sys::CYPHER_AST_NAMED_PATH) {
                    let name = identifier_name(checked_node(
                        sys::cypher_ast_named_path_get_identifier(path),
                    )?)?;
                    declare(&mut scope, name, VariableKind::Path)?;
                    checked_node(sys::cypher_ast_named_path_get_path(path))?
                } else {
                    path
                };
                let path = if is_instance(path, sys::CYPHER_AST_SHORTEST_PATH) {
                    checked_node(sys::cypher_ast_shortest_path_get_path(path))?
                } else {
                    path
                };
                if !is_instance(path, sys::CYPHER_AST_PATTERN_PATH) {
                    continue;
                }
                for element in 0..sys::cypher_ast_pattern_path_nelements(path) {
                    let node =
                        checked_node(sys::cypher_ast_pattern_path_get_element(path, element))?;
                    if element % 2 == 0 {
                        if let Some(name) = node_identifier(node)? {
                            // `CREATE (n:Foo) CREATE (n {})-[:OWNS]->(:Dog)`:
                            // a node already bound is only referred to; a
                            // written pattern cannot give it labels or
                            // properties.
                            if writes
                                && scope.contains_key(&name)
                                && (sys::cypher_ast_node_pattern_nlabels(node) > 0
                                    || !sys::cypher_ast_node_pattern_get_properties(node).is_null())
                            {
                                return Err(parse_error(format!(
                                    "can't create node `{name}` with labels or properties \
                                     here: the variable is already declared \
                                     (VariableAlreadyBound)"
                                )));
                            }
                            declare(&mut scope, name, VariableKind::Node)?;
                        }
                    } else if let Some(name) = rel_identifier(node)? {
                        if writes && scope.contains_key(&name) {
                            return Err(parse_error(format!(
                                "can't create relationship `{name}`: the variable is \
                                 already declared (VariableAlreadyBound)"
                            )));
                        }
                        if is_match && !relationships.insert(name.clone()) {
                            return Err(parse_error(format!(
                                "relationship variable `{name}` is bound twice in one MATCH"
                            )));
                        }
                        declare(&mut scope, name, VariableKind::Relationship)?;
                    }
                }
            }
            // Every expression the clause reads must name variables in scope:
            // `CREATE (a)-[:T]->(b {name: missing})`, `MATCH () RETURN foo`.
            if checking {
                checking = check_clause_variables(clause, &scope)?;
            }
            // SET / REMOVE / DELETE, and a MERGE's ON CREATE / ON MATCH SET,
            // must name a variable already in scope (`MERGE (n) ON MATCH SET
            // x.num = 1` is an UndefinedVariable, TCK Merge3 [5]).
            let set_target = |item: *const AstNode| -> Result<*const AstNode> {
                Ok(if is_instance(item, sys::CYPHER_AST_SET_PROPERTY) {
                    let property = checked_node(sys::cypher_ast_set_property_get_property(item))?;
                    sys::cypher_ast_property_operator_get_expression(property)
                } else if is_instance(item, sys::CYPHER_AST_SET_ALL_PROPERTIES) {
                    sys::cypher_ast_set_all_properties_get_identifier(item)
                } else if is_instance(item, sys::CYPHER_AST_MERGE_PROPERTIES) {
                    sys::cypher_ast_merge_properties_get_identifier(item)
                } else if is_instance(item, sys::CYPHER_AST_SET_LABELS) {
                    sys::cypher_ast_set_labels_get_identifier(item)
                } else {
                    std::ptr::null()
                })
            };
            let mut targets = Vec::new();
            if is_instance(clause, sys::CYPHER_AST_SET) {
                for idx in 0..sys::cypher_ast_set_nitems(clause) {
                    targets.push(set_target(checked_node(sys::cypher_ast_set_get_item(
                        clause, idx,
                    ))?)?);
                }
            } else if is_instance(clause, sys::CYPHER_AST_MERGE) {
                for index in 0..sys::cypher_ast_merge_nactions(clause) {
                    let action = checked_node(sys::cypher_ast_merge_get_action(clause, index))?;
                    let items = if is_instance(action, sys::CYPHER_AST_ON_CREATE) {
                        (0..sys::cypher_ast_on_create_nitems(action))
                            .map(|i| checked_node(sys::cypher_ast_on_create_get_item(action, i)))
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        (0..sys::cypher_ast_on_match_nitems(action))
                            .map(|i| checked_node(sys::cypher_ast_on_match_get_item(action, i)))
                            .collect::<Result<Vec<_>>>()?
                    };
                    for item in items {
                        targets.push(set_target(item)?);
                    }
                }
            } else if is_instance(clause, sys::CYPHER_AST_REMOVE) {
                for idx in 0..sys::cypher_ast_remove_nitems(clause) {
                    let item = checked_node(sys::cypher_ast_remove_get_item(clause, idx))?;
                    targets.push(if is_instance(item, sys::CYPHER_AST_REMOVE_PROPERTY) {
                        let property =
                            checked_node(sys::cypher_ast_remove_property_get_property(item))?;
                        sys::cypher_ast_property_operator_get_expression(property)
                    } else if is_instance(item, sys::CYPHER_AST_REMOVE_LABELS) {
                        sys::cypher_ast_remove_labels_get_identifier(item)
                    } else {
                        std::ptr::null()
                    });
                }
            } else if is_instance(clause, sys::CYPHER_AST_DELETE) {
                for idx in 0..sys::cypher_ast_delete_nexpressions(clause) {
                    targets.push(sys::cypher_ast_delete_get_expression(clause, idx));
                }
            }
            reject_path_properties(clause, &scope)?;
            if is_instance(clause, sys::CYPHER_AST_MERGE) {
                let path = checked_node(sys::cypher_ast_merge_get_pattern_path(clause))?;
                reject_null_merge_properties(path)?;
                // `MERGE (n $param)`: what it matches would depend on which
                // keys the map has, so Cypher refuses it at compile time.
                for path in written_paths(clause)? {
                    for element in 0..sys::cypher_ast_pattern_path_nelements(path) {
                        let item =
                            checked_node(sys::cypher_ast_pattern_path_get_element(path, element))?;
                        let properties = if element % 2 == 0 {
                            sys::cypher_ast_node_pattern_get_properties(item)
                        } else {
                            sys::cypher_ast_rel_pattern_get_properties(item)
                        };
                        if is_instance(properties, sys::CYPHER_AST_PARAMETER) {
                            return Err(parse_error(
                                "parameter maps cannot be used in MERGE patterns; use a \
                                 literal map such as {id: $param.id} (InvalidParameterUse)",
                            ));
                        }
                    }
                }
            }
            reject_ambiguous_aggregation(clause, &scope)?;
            for target in targets {
                if !target.is_null() && is_instance(target, sys::CYPHER_AST_IDENTIFIER) {
                    let name = identifier_name(target)?;
                    if !scope.contains_key(&name) {
                        return Err(parse_error(format!("variable `{name}` is not defined")));
                    }
                }
            }
            if is_instance(clause, sys::CYPHER_AST_UNWIND) {
                let alias =
                    identifier_name(checked_node(sys::cypher_ast_unwind_get_alias(clause))?)?;
                // `WITH 'x' AS s UNWIND [1, 2] AS s`: Neo4j refuses a name
                // the scope already holds; it was quietly rebound.
                if scope.contains_key(&alias) {
                    return Err(parse_error(format!(
                        "variable `{alias}` is already declared (VariableAlreadyBound)"
                    )));
                }
                let list = checked_node(sys::cypher_ast_unwind_get_expression(clause))?;
                let literal_items = is_instance(list, sys::CYPHER_AST_COLLECTION)
                    && (0..sys::cypher_ast_collection_length(list)).all(|idx| {
                        checked_node(sys::cypher_ast_collection_get(list, idx))
                            .is_ok_and(is_literal_value)
                    });
                scope.insert(
                    alias,
                    if literal_items {
                        VariableKind::Value
                    } else {
                        VariableKind::Unknown
                    },
                );
            }
            if is_instance(clause, sys::CYPHER_AST_CALL) {
                for idx in 0..sys::cypher_ast_call_nprojections(clause) {
                    let item = checked_node(sys::cypher_ast_call_get_projection(clause, idx))?;
                    let alias = sys::cypher_ast_projection_get_alias(item);
                    let named = if alias.is_null() {
                        sys::cypher_ast_projection_get_expression(item)
                    } else {
                        alias
                    };
                    if is_instance(named, sys::CYPHER_AST_IDENTIFIER) {
                        scope.insert(identifier_name(named)?, VariableKind::Unknown);
                    }
                }
            }
            if is_instance(clause, sys::CYPHER_AST_WITH) {
                let mut next = if sys::cypher_ast_with_has_include_existing(clause) {
                    scope.clone()
                } else {
                    BTreeMap::new()
                };
                for idx in 0..sys::cypher_ast_with_nprojections(clause) {
                    let item = checked_node(sys::cypher_ast_with_get_projection(clause, idx))?;
                    let expression = checked_node(sys::cypher_ast_projection_get_expression(item))?;
                    let alias = sys::cypher_ast_projection_get_alias(item);
                    let source = is_instance(expression, sys::CYPHER_AST_IDENTIFIER)
                        .then(|| identifier_name(expression))
                        .transpose()?;
                    let name = if alias.is_null() {
                        match &source {
                            Some(name) => name.clone(),
                            None => continue,
                        }
                    } else {
                        identifier_name(alias)?
                    };
                    let kind = match source.and_then(|source| scope.get(&source).copied()) {
                        Some(kind) => kind,
                        None if is_literal_value(expression) => VariableKind::Value,
                        None => VariableKind::Unknown,
                    };
                    next.insert(name, kind);
                }
                // ORDER BY and WHERE read the projected names, and (as Neo4j
                // allows for a WITH that neither aggregates nor is DISTINCT)
                // the names before it.
                if checking {
                    let mut both = scope.clone();
                    both.extend(next.iter().map(|(name, kind)| (name.clone(), *kind)));
                    check_window_variables(
                        sys::cypher_ast_with_get_order_by(clause),
                        sys::cypher_ast_with_get_skip(clause),
                        sys::cypher_ast_with_get_limit(clause),
                        &both,
                    )?;
                    let predicate = sys::cypher_ast_with_get_predicate(clause);
                    check_expression_variables(predicate, &both)?;
                    check_boolean_condition(predicate, &next)?;
                }
                scope = next;
            }
        }
        Ok(scope)
    }
}

fn undefined_variable(name: &str) -> GraphError {
    parse_error(format!(
        "variable `{name}` is not defined (UndefinedVariable)"
    ))
}

/// Checks the expressions of `clause` against `scope` (`check_expression_variables`):
/// MATCH property maps and WHERE, CREATE / MERGE property maps and MERGE
/// actions, SET and DELETE values, UNWIND's list, CALL's arguments, and
/// WITH / RETURN projections (a WITH's ORDER BY and WHERE are checked where
/// it replaces the scope). A RETURN or WITH may not name two columns alike.
/// `false` for a clause this does not model (FOREACH, LOAD CSV, ...).
unsafe fn check_clause_variables(
    clause: *const AstNode,
    scope: &BTreeMap<String, VariableKind>,
) -> Result<bool> {
    let set_item_value = |item: *const AstNode| -> *const AstNode {
        if is_instance(item, sys::CYPHER_AST_SET_PROPERTY) {
            sys::cypher_ast_set_property_get_expression(item)
        } else if is_instance(item, sys::CYPHER_AST_SET_ALL_PROPERTIES) {
            sys::cypher_ast_set_all_properties_get_expression(item)
        } else if is_instance(item, sys::CYPHER_AST_MERGE_PROPERTIES) {
            sys::cypher_ast_merge_properties_get_expression(item)
        } else {
            std::ptr::null()
        }
    };
    if is_instance(clause, sys::CYPHER_AST_MATCH) {
        let pattern = checked_node(sys::cypher_ast_match_get_pattern(clause))?;
        for idx in 0..sys::cypher_ast_pattern_npaths(pattern) {
            let path = checked_node(sys::cypher_ast_pattern_get_path(pattern, idx))?;
            for map in pattern_property_maps(path)? {
                check_expression_variables(map, scope)?;
            }
        }
        let predicate = sys::cypher_ast_match_get_predicate(clause);
        check_expression_variables(predicate, scope)?;
        check_boolean_condition(predicate, scope)?;
    } else if is_instance(clause, sys::CYPHER_AST_CREATE)
        || is_instance(clause, sys::CYPHER_AST_MERGE)
    {
        for path in written_paths(clause)? {
            for map in pattern_property_maps(path)? {
                check_expression_variables(map, scope)?;
            }
        }
        if is_instance(clause, sys::CYPHER_AST_MERGE) {
            for idx in 0..sys::cypher_ast_merge_nactions(clause) {
                let action = checked_node(sys::cypher_ast_merge_get_action(clause, idx))?;
                let items: Vec<*const AstNode> = if is_instance(action, sys::CYPHER_AST_ON_CREATE) {
                    (0..sys::cypher_ast_on_create_nitems(action))
                        .map(|item| sys::cypher_ast_on_create_get_item(action, item))
                        .collect()
                } else {
                    (0..sys::cypher_ast_on_match_nitems(action))
                        .map(|item| sys::cypher_ast_on_match_get_item(action, item))
                        .collect()
                };
                for item in items {
                    check_expression_variables(set_item_value(item), scope)?;
                }
            }
        }
    } else if is_instance(clause, sys::CYPHER_AST_SET) {
        for idx in 0..sys::cypher_ast_set_nitems(clause) {
            let item = checked_node(sys::cypher_ast_set_get_item(clause, idx))?;
            check_expression_variables(set_item_value(item), scope)?;
        }
    } else if is_instance(clause, sys::CYPHER_AST_DELETE) {
        for idx in 0..sys::cypher_ast_delete_nexpressions(clause) {
            check_expression_variables(sys::cypher_ast_delete_get_expression(clause, idx), scope)?;
        }
    } else if is_instance(clause, sys::CYPHER_AST_UNWIND) {
        check_expression_variables(sys::cypher_ast_unwind_get_expression(clause), scope)?;
    } else if is_instance(clause, sys::CYPHER_AST_CALL) {
        for idx in 0..sys::cypher_ast_call_narguments(clause) {
            check_expression_variables(sys::cypher_ast_call_get_argument(clause, idx), scope)?;
        }
    } else if is_instance(clause, sys::CYPHER_AST_RETURN) {
        let items: Vec<*const AstNode> = (0..sys::cypher_ast_return_nprojections(clause))
            .map(|idx| sys::cypher_ast_return_get_projection(clause, idx))
            .collect();
        let columns = check_projections(&items, scope)?;
        let mut both = scope.clone();
        both.extend(
            columns
                .into_iter()
                .map(|name| (name, VariableKind::Unknown)),
        );
        check_window_variables(
            sys::cypher_ast_return_get_order_by(clause),
            sys::cypher_ast_return_get_skip(clause),
            sys::cypher_ast_return_get_limit(clause),
            &both,
        )?;
    } else if is_instance(clause, sys::CYPHER_AST_WITH) {
        let items: Vec<*const AstNode> = (0..sys::cypher_ast_with_nprojections(clause))
            .map(|idx| sys::cypher_ast_with_get_projection(clause, idx))
            .collect();
        // `WITH p.age RETURN p`: the missing alias is the error, before what
        // it leaves undefined.
        for &item in &items {
            let item = checked_node(item)?;
            if sys::cypher_ast_projection_get_alias(item).is_null()
                && !is_instance(
                    sys::cypher_ast_projection_get_expression(item),
                    sys::CYPHER_AST_IDENTIFIER,
                )
            {
                return unsupported("WITH expressions must be aliased with AS");
            }
        }
        check_projections(&items, scope)?;
    } else if !is_instance(clause, sys::CYPHER_AST_REMOVE) {
        return Ok(false);
    }
    Ok(true)
}

/// A projection list's expressions against `scope`, and its column names,
/// which must be distinct (`RETURN 1 AS a, 2 AS a` is a `SyntaxError`, not a
/// row with one column). An unaliased expression other than a variable or
/// `variable.property` is named by its text, which is not compared here.
unsafe fn check_projections(
    items: &[*const AstNode],
    scope: &BTreeMap<String, VariableKind>,
) -> Result<Vec<String>> {
    let mut columns = Vec::new();
    for &item in items {
        let item = checked_node(item)?;
        let expression = checked_node(sys::cypher_ast_projection_get_expression(item))?;
        check_expression_variables(expression, scope)?;
        let alias = sys::cypher_ast_projection_get_alias(item);
        let name = if !alias.is_null() {
            Some(identifier_name(alias)?)
        } else if is_instance(expression, sys::CYPHER_AST_IDENTIFIER) {
            Some(identifier_name(expression)?)
        } else if is_instance(expression, sys::CYPHER_AST_PROPERTY_OPERATOR) {
            let base = sys::cypher_ast_property_operator_get_expression(expression);
            if is_instance(base, sys::CYPHER_AST_IDENTIFIER) {
                let property = prop_name(checked_node(
                    sys::cypher_ast_property_operator_get_prop_name(expression),
                )?)?;
                Some(format!("{}.{property}", identifier_name(base)?))
            } else {
                None
            }
        } else {
            None
        };
        if let Some(name) = name {
            if columns.contains(&name) {
                return Err(parse_error(format!(
                    "multiple result columns with the same name `{name}` are not \
                     supported (ColumnNameConflict)"
                )));
            }
            columns.push(name);
        }
    }
    Ok(columns)
}

/// ORDER BY, SKIP and LIMIT expressions against `scope`.
unsafe fn check_window_variables(
    order_by: *const AstNode,
    skip: *const AstNode,
    limit: *const AstNode,
    scope: &BTreeMap<String, VariableKind>,
) -> Result<()> {
    if !order_by.is_null() {
        for idx in 0..sys::cypher_ast_order_by_nitems(order_by) {
            let item = checked_node(sys::cypher_ast_order_by_get_item(order_by, idx))?;
            check_expression_variables(sys::cypher_ast_sort_item_get_expression(item), scope)?;
        }
    }
    check_expression_variables(skip, scope)?;
    check_expression_variables(limit, scope)
}

/// `WHERE n` for a node, relationship or path variable is a type error
/// (Neo4j: "expected Boolean"), not a predicate that is always true.
unsafe fn check_boolean_condition(
    predicate: *const AstNode,
    scope: &BTreeMap<String, VariableKind>,
) -> Result<()> {
    if !is_instance(predicate, sys::CYPHER_AST_IDENTIFIER) {
        return Ok(());
    }
    let name = identifier_name(predicate)?;
    match scope.get(&name) {
        Some(kind @ (VariableKind::Node | VariableKind::Relationship | VariableKind::Path)) => {
            Err(parse_error(format!(
                "type mismatch: expected Boolean but `{name}` is a {} (InvalidArgumentType)",
                kind.name()
            )))
        }
        _ => Ok(()),
    }
}

/// The property maps of a pattern path's nodes and relationships (a named
/// or `shortestPath` path's inner path).
unsafe fn pattern_property_maps(path: *const AstNode) -> Result<Vec<*const AstNode>> {
    let mut path = path;
    if is_instance(path, sys::CYPHER_AST_NAMED_PATH) {
        path = checked_node(sys::cypher_ast_named_path_get_path(path))?;
    }
    if is_instance(path, sys::CYPHER_AST_SHORTEST_PATH) {
        path = checked_node(sys::cypher_ast_shortest_path_get_path(path))?;
    }
    let mut maps = Vec::new();
    if !is_instance(path, sys::CYPHER_AST_PATTERN_PATH) {
        return Ok(maps);
    }
    for element in 0..sys::cypher_ast_pattern_path_nelements(path) {
        let item = checked_node(sys::cypher_ast_pattern_path_get_element(path, element))?;
        let map = if element % 2 == 0 {
            sys::cypher_ast_node_pattern_get_properties(item)
        } else {
            sys::cypher_ast_rel_pattern_get_properties(item)
        };
        if !map.is_null() {
            maps.push(map);
        }
    }
    Ok(maps)
}

/// Neo4j's compile-time variable checks on one expression: every variable
/// it reads is in `scope` or bound by the expression itself (a list
/// comprehension or quantifier's `x IN list`, `reduce`'s accumulator and
/// element, a pattern comprehension's pattern); a pattern used as a predicate
/// introduces none (`WHERE (n)-[r]->(a)` with `r`, `a` unbound). Also
/// `type()` of a node or path, `length()` of a node or relationship, and
/// `rand()` inside an aggregate, all compile-time errors there. Without it
/// these ran, and failed (or did not) only on a row that reached them.
fn check_expression_variables(
    node: *const AstNode,
    scope: &BTreeMap<String, VariableKind>,
) -> Result<()> {
    unsafe fn walk(
        node: *const AstNode,
        scope: &BTreeMap<String, VariableKind>,
        local: &mut Vec<String>,
        in_aggregate: bool,
        over_list: bool,
    ) -> Result<()> {
        if node.is_null() {
            return Ok(());
        }
        let defined = |name: &str, local: &Vec<String>| {
            scope.contains_key(name)
                || local.iter().any(|bound| bound == name)
                || name.starts_with(crate::query::cypher_rewrite::GENERATED_VARIABLE_PREFIX)
        };
        let pattern_elements = |path: *const AstNode| -> Result<Vec<(*const AstNode, bool)>> {
            let mut path = path;
            if is_instance(path, sys::CYPHER_AST_NAMED_PATH) {
                path = checked_node(sys::cypher_ast_named_path_get_path(path))?;
            }
            Ok((0..sys::cypher_ast_pattern_path_nelements(path))
                .map(|element| {
                    (
                        sys::cypher_ast_pattern_path_get_element(path, element),
                        element % 2 == 0,
                    )
                })
                .collect())
        };
        if is_instance(node, sys::CYPHER_AST_IDENTIFIER) {
            let name = identifier_name(node)?;
            return if defined(&name, local) {
                Ok(())
            } else {
                Err(undefined_variable(&name))
            };
        }
        if is_instance(node, sys::CYPHER_AST_LIST_COMPREHENSION) {
            walk(
                sys::cypher_ast_list_comprehension_get_expression(node),
                scope,
                local,
                in_aggregate,
                over_list,
            )?;
            let depth = local.len();
            local.push(identifier_name(checked_node(
                sys::cypher_ast_list_comprehension_get_identifier(node),
            )?)?);
            walk(
                sys::cypher_ast_list_comprehension_get_predicate(node),
                scope,
                local,
                in_aggregate,
                true,
            )?;
            walk(
                sys::cypher_ast_list_comprehension_get_eval(node),
                scope,
                local,
                in_aggregate,
                true,
            )?;
            local.truncate(depth);
            return Ok(());
        }
        if is_instance(node, sys::CYPHER_AST_REDUCE) {
            walk(
                sys::cypher_ast_reduce_get_init(node),
                scope,
                local,
                in_aggregate,
                over_list,
            )?;
            walk(
                sys::cypher_ast_reduce_get_expression(node),
                scope,
                local,
                in_aggregate,
                over_list,
            )?;
            let depth = local.len();
            local.push(identifier_name(checked_node(
                sys::cypher_ast_reduce_get_accumulator(node),
            )?)?);
            local.push(identifier_name(checked_node(
                sys::cypher_ast_reduce_get_identifier(node),
            )?)?);
            walk(
                sys::cypher_ast_reduce_get_eval(node),
                scope,
                local,
                in_aggregate,
                true,
            )?;
            local.truncate(depth);
            return Ok(());
        }
        if is_instance(node, sys::CYPHER_AST_PATTERN_COMPREHENSION) {
            let depth = local.len();
            let path_name = sys::cypher_ast_pattern_comprehension_get_identifier(node);
            if !path_name.is_null() {
                local.push(identifier_name(path_name)?);
            }
            let path = checked_node(sys::cypher_ast_pattern_comprehension_get_pattern(node))?;
            for (element, is_node) in pattern_elements(path)? {
                let name = if is_node {
                    node_identifier(element)?
                } else {
                    rel_identifier(element)?
                };
                if let Some(name) = name.filter(|name| !defined(name, local)) {
                    local.push(name);
                }
            }
            for map in pattern_property_maps(path)? {
                walk(map, scope, local, in_aggregate, true)?;
            }
            walk(
                sys::cypher_ast_pattern_comprehension_get_predicate(node),
                scope,
                local,
                in_aggregate,
                true,
            )?;
            walk(
                sys::cypher_ast_pattern_comprehension_get_eval(node),
                scope,
                local,
                in_aggregate,
                true,
            )?;
            local.truncate(depth);
            return Ok(());
        }
        if is_instance(node, sys::CYPHER_AST_PATTERN_PATH) {
            for (element, is_node) in pattern_elements(node)? {
                let name = if is_node {
                    node_identifier(element)?
                } else {
                    rel_identifier(element)?
                };
                if let Some(name) = name.filter(|name| !defined(name, local)) {
                    return Err(parse_error(format!(
                        "variable `{name}` is not defined: a pattern used as a predicate \
                         cannot introduce new variables (UndefinedVariable)"
                    )));
                }
            }
            for map in pattern_property_maps(node)? {
                walk(map, scope, local, in_aggregate, over_list)?;
            }
            return Ok(());
        }
        if is_instance(node, sys::CYPHER_AST_SHORTEST_PATH) {
            return Ok(());
        }
        if over_list && is_count_star(node)? {
            return Err(parse_error(
                "aggregating expressions cannot be used inside an expression that runs \
                 over a list, such as a list comprehension's WHERE or result \
                 (InvalidAggregation)",
            ));
        }
        let mut in_aggregate = in_aggregate;
        if is_instance(node, sys::CYPHER_AST_APPLY_OPERATOR) {
            let name = function_name(checked_node(sys::cypher_ast_apply_operator_get_func_name(
                node,
            ))?)?;
            if in_aggregate && name.eq_ignore_ascii_case("rand") {
                return Err(parse_error(
                    "rand() cannot be used inside an aggregate function \
                     (NonConstantExpression)",
                ));
            }
            let argument = (sys::cypher_ast_apply_operator_narguments(node) == 1)
                .then(|| sys::cypher_ast_apply_operator_get_argument(node, 0))
                .filter(|argument| is_instance(*argument, sys::CYPHER_AST_IDENTIFIER))
                .map(identifier_name)
                .transpose()?
                .and_then(|argument| scope.get(&argument).copied().map(|kind| (argument, kind)));
            if let Some((argument, kind)) = argument {
                let wrong = (name.eq_ignore_ascii_case("type")
                    && matches!(kind, VariableKind::Node | VariableKind::Path))
                    || (name.eq_ignore_ascii_case("length")
                        && matches!(kind, VariableKind::Node | VariableKind::Relationship));
                if wrong {
                    return Err(parse_error(format!(
                        "type mismatch: {name}() cannot take `{argument}`, a {} \
                         (InvalidArgumentType)",
                        kind.name()
                    )));
                }
            }
            let aggregate = row_aggregate_function(&name.to_ascii_lowercase()).is_some();
            if aggregate && over_list {
                return Err(parse_error(
                    "aggregating expressions cannot be used inside an expression that \
                     runs over a list, such as a list comprehension's WHERE or result \
                     (InvalidAggregation)",
                ));
            }
            in_aggregate |= aggregate;
        }
        for index in 0..sys::cypher_astnode_nchildren(node) {
            walk(
                sys::cypher_astnode_get_child(node, index),
                scope,
                local,
                in_aggregate,
                over_list,
            )?;
        }
        Ok(())
    }
    unsafe { walk(node, scope, &mut Vec::new(), false, false) }
}

/// A literal whose type is known and is not a node, relationship or path.
fn is_literal_value(node: *const AstNode) -> bool {
    unsafe {
        [
            sys::CYPHER_AST_INTEGER,
            sys::CYPHER_AST_FLOAT,
            sys::CYPHER_AST_STRING,
            sys::CYPHER_AST_TRUE,
            sys::CYPHER_AST_FALSE,
            sys::CYPHER_AST_COLLECTION,
            sys::CYPHER_AST_MAP,
        ]
        .into_iter()
        .any(|kind| is_instance(node, kind))
    }
}

/// `MERGE (a {k: null})` / `MERGE ()-[:T {k: null}]->()`: a null never equals
/// anything, so the pattern could never match and every run would create.
/// Cypher refuses it.
fn reject_null_merge_properties(node: *const AstNode) -> Result<()> {
    unsafe {
        if is_instance(node, sys::CYPHER_AST_MAP) {
            for index in 0..sys::cypher_ast_map_nentries(node) {
                let value = sys::cypher_ast_map_get_value(node, index);
                if !value.is_null() && is_null_value(value) {
                    let key = prop_name(checked_node(sys::cypher_ast_map_get_key(node, index))?)?;
                    return Err(GraphError::UnsupportedQuery {
                        dialect: "OpenCypher",
                        feature: format!(
                            "Cannot merge using null property value for {key} (SemanticError)"
                        ),
                    });
                }
            }
        }
        for index in 0..sys::cypher_astnode_nchildren(node) {
            let child = sys::cypher_astnode_get_child(node, index);
            if !child.is_null() {
                reject_null_merge_properties(child)?;
            }
        }
        Ok(())
    }
}

/// `p.name` for a path `p` is a type error at compile time in Cypher: a path
/// has no properties. So is `size(p)`: size takes a string or a list
/// (`length(p)` counts a path's relationships). Checked here, before any row
/// exists, as Neo4j does (TCK List6 [5]): on an empty graph no row would
/// ever reach the runtime check.
fn reject_path_properties(
    node: *const AstNode,
    scope: &BTreeMap<String, VariableKind>,
) -> Result<()> {
    unsafe {
        let is_path = |expression: *const AstNode| -> Result<bool> {
            Ok(!expression.is_null()
                && is_instance(expression, sys::CYPHER_AST_IDENTIFIER)
                && scope.get(&identifier_name(expression)?) == Some(&VariableKind::Path))
        };
        if is_instance(node, sys::CYPHER_AST_APPLY_OPERATOR)
            && sys::cypher_ast_apply_operator_narguments(node) == 1
            && function_name(checked_node(sys::cypher_ast_apply_operator_get_func_name(
                node,
            ))?)?
            .eq_ignore_ascii_case("size")
            && is_path(sys::cypher_ast_apply_operator_get_argument(node, 0))?
        {
            return Err(parse_error(
                "Type mismatch: size() takes a string or a list, not a path (InvalidArgumentType)",
            ));
        }
        if is_instance(node, sys::CYPHER_AST_PROPERTY_OPERATOR) {
            let base = sys::cypher_ast_property_operator_get_expression(node);
            if !base.is_null()
                && is_instance(base, sys::CYPHER_AST_IDENTIFIER)
                && scope.get(&identifier_name(base)?) == Some(&VariableKind::Path)
            {
                return Err(parse_error(
                    "Type mismatch: a path has no properties (InvalidArgumentType)",
                ));
            }
        }
        for index in 0..sys::cypher_astnode_nchildren(node) {
            let child = sys::cypher_astnode_get_child(node, index);
            if !child.is_null() {
                reject_path_properties(child, scope)?;
            }
        }
        Ok(())
    }
}

/// In a WITH or RETURN that aggregates, a variable or property used outside
/// an aggregate must itself be a grouping key: `WITH a.x + b.x AS k,
/// a.x + count(*) AS c` is ambiguous (which `a.x` per group?), so Cypher
/// rejects it at compile time.
fn reject_ambiguous_aggregation(
    clause: *const AstNode,
    scope: &BTreeMap<String, VariableKind>,
) -> Result<()> {
    unsafe fn is_aggregate(node: *const AstNode) -> Result<bool> {
        if is_count_star(node)? {
            return Ok(true);
        }
        if !is_instance(node, sys::CYPHER_AST_APPLY_OPERATOR) {
            return Ok(false);
        }
        let name = function_name(checked_node(sys::cypher_ast_apply_operator_get_func_name(
            node,
        ))?)?;
        Ok(row_aggregate_function(&name).is_some())
    }
    unsafe fn has_aggregate(node: *const AstNode) -> Result<bool> {
        if is_aggregate(node)? {
            return Ok(true);
        }
        for index in 0..sys::cypher_astnode_nchildren(node) {
            let child = sys::cypher_astnode_get_child(node, index);
            if !child.is_null() && has_aggregate(child)? {
                return Ok(true);
            }
        }
        Ok(false)
    }
    /// The grouping-key spelling of a variable or `variable.property`.
    unsafe fn key_of(node: *const AstNode) -> Result<Option<String>> {
        if is_instance(node, sys::CYPHER_AST_IDENTIFIER) {
            return identifier_name(node).map(Some);
        }
        if is_instance(node, sys::CYPHER_AST_PROPERTY_OPERATOR) {
            let base = sys::cypher_ast_property_operator_get_expression(node);
            if !base.is_null() && is_instance(base, sys::CYPHER_AST_IDENTIFIER) {
                let property = prop_name(checked_node(
                    sys::cypher_ast_property_operator_get_prop_name(node),
                )?)?;
                return Ok(Some(format!("{}.{property}", identifier_name(base)?)));
            }
        }
        Ok(None)
    }
    unsafe fn check(
        node: *const AstNode,
        keys: &BTreeSet<String>,
        scope: &BTreeMap<String, VariableKind>,
    ) -> Result<()> {
        if is_aggregate(node)? {
            return Ok(());
        }
        if let Some(key) = key_of(node)? {
            let variable = key.split('.').next().unwrap_or_default();
            if scope.contains_key(variable) && !keys.contains(&key) && !keys.contains(variable) {
                return Err(parse_error(format!(
                    "`{key}` is used next to an aggregate but is not a grouping key \
                     (AmbiguousAggregationExpression)"
                )));
            }
            return Ok(());
        }
        for index in 0..sys::cypher_astnode_nchildren(node) {
            let child = sys::cypher_astnode_get_child(node, index);
            if !child.is_null() {
                check(child, keys, scope)?;
            }
        }
        Ok(())
    }
    unsafe {
        let items: Vec<*const AstNode> = if is_instance(clause, sys::CYPHER_AST_WITH) {
            (0..sys::cypher_ast_with_nprojections(clause))
                .map(|idx| sys::cypher_ast_with_get_projection(clause, idx))
                .collect()
        } else if is_instance(clause, sys::CYPHER_AST_RETURN) {
            (0..sys::cypher_ast_return_nprojections(clause))
                .map(|idx| sys::cypher_ast_return_get_projection(clause, idx))
                .collect()
        } else {
            return Ok(());
        };
        let star = if is_instance(clause, sys::CYPHER_AST_WITH) {
            sys::cypher_ast_with_has_include_existing(clause)
        } else {
            sys::cypher_ast_return_has_include_existing(clause)
        };
        // `*` projects every variable in scope as itself: each is a key.
        let mut keys: BTreeSet<String> = if star {
            scope.keys().cloned().collect()
        } else {
            BTreeSet::new()
        };
        let mut aggregating = Vec::new();
        for item in items {
            let expression = checked_node(sys::cypher_ast_projection_get_expression(item))?;
            if has_aggregate(expression)? {
                aggregating.push(expression);
            } else if let Some(key) = key_of(expression)? {
                keys.insert(key);
            }
        }
        for expression in aggregating {
            check(expression, &keys, scope)?;
        }
        Ok(())
    }
}

/// `AND`, `OR`, `XOR` and `NOT` take booleans: a literal number, string, list
/// or map there is a compile-time error in Cypher, not a value that is false.
fn ensure_boolean_operand(operand: *const AstNode) -> Result<()> {
    unsafe {
        for kind in [
            sys::CYPHER_AST_INTEGER,
            sys::CYPHER_AST_FLOAT,
            sys::CYPHER_AST_STRING,
            sys::CYPHER_AST_COLLECTION,
            sys::CYPHER_AST_MAP,
        ] {
            if is_instance(operand, kind) {
                return Err(parse_error("a boolean operator needs boolean operands"));
            }
        }
        Ok(())
    }
}

/// The reading clauses of a query (`MATCH`, `OPTIONAL MATCH`, `UNWIND`,
/// `WITH`), in order: the MATCHes before the first WITH, and the WITH stages
/// with the MATCHes that follow each.
fn lower_read_clauses(
    clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
    outer: &BTreeSet<String>,
) -> Result<(Vec<*const AstNode>, Vec<RowWithStage>, BTreeSet<String>)> {
    lower_read_clauses_seeded(clauses, parameters, outer, None)
}

/// `lower_read_clauses`, starting from `seed` as its first stage: a
/// subquery's rows arrive through it (`passthrough_stage` of its imports),
/// so its MATCHes run from them.
fn lower_read_clauses_seeded(
    clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
    outer: &BTreeSet<String>,
    seed: Option<RowWithStage>,
) -> Result<(Vec<*const AstNode>, Vec<RowWithStage>, BTreeSet<String>)> {
    unsafe {
        let mut match_clauses = Vec::with_capacity(clauses.len().saturating_sub(1));
        let mut scoped_bindings = outer.clone();
        let mut with_stages: Vec<RowWithStage> = seed.into_iter().collect();
        for clause in clauses {
            if is_instance(*clause, sys::CYPHER_AST_MATCH) {
                collect_match_clause_bindings(*clause, parameters, &mut scoped_bindings)?;
                match with_stages.last_mut() {
                    Some(stage) => stage
                        .then_match
                        .push(lower_match_group(*clause, parameters)?),
                    None => match_clauses.push(*clause),
                }
                continue;
            }
            if is_instance(*clause, sys::CYPHER_AST_UNWIND) {
                let expression = lower_row_expression(
                    checked_node(sys::cypher_ast_unwind_get_expression(*clause))?,
                    parameters,
                )?;
                let alias =
                    identifier_name(checked_node(sys::cypher_ast_unwind_get_alias(*clause))?)?;
                // After a WITH and before any MATCH, the WITH's own stage
                // expands; otherwise a stage that passes every visible
                // variable through.
                if with_stages
                    .last()
                    .is_none_or(|stage| !stage.then_match.is_empty() || stage.call.is_some())
                {
                    with_stages.push(passthrough_stage(&scoped_bindings));
                }
                with_stages
                    .last_mut()
                    .expect("a stage was just ensured")
                    .unwind
                    .push((expression, alias.clone()));
                scoped_bindings.insert(alias);
                continue;
            }
            if is_instance(*clause, sys::CYPHER_AST_WITH) {
                if with_stages.is_empty() && is_passthrough_with(*clause, &scoped_bindings)? {
                    continue;
                }
                let stages = lower_with_stage(*clause, parameters, &scoped_bindings)?;
                scoped_bindings = stages
                    .last()
                    .expect("a WITH lowers to at least one stage")
                    .columns
                    .iter()
                    .map(|column| column.name.clone())
                    .collect();
                with_stages.extend(stages);
                continue;
            }
            if is_instance(*clause, sys::CYPHER_AST_CALL) {
                let (call, outputs) = lower_call_subquery(*clause, parameters, &scoped_bindings)?;
                let mut stage = passthrough_stage(&scoped_bindings);
                stage.call = Some(Box::new(call));
                with_stages.push(stage);
                scoped_bindings.extend(outputs);
                continue;
            }
            return unsupported(
                "row execution currently supports MATCH/WITH clauses followed by RETURN",
            );
        }
        Ok((match_clauses, with_stages, scoped_bindings))
    }
}

/// Whether `clause` is a `CALL { … }` subquery (as `cypher_rewrite` spells it).
fn is_subquery_call(clause: *const AstNode) -> bool {
    unsafe {
        is_instance(clause, sys::CYPHER_AST_CALL)
            && checked_node(sys::cypher_ast_call_get_proc_name(clause)).is_ok_and(|name| {
                matches!(
                    c_string(sys::cypher_ast_proc_name_get_value(name)).as_str(),
                    SUBQUERY_PROCEDURE | OPTIONAL_SUBQUERY_PROCEDURE
                )
            })
    }
}

/// `CALL __hydradb_subquery('<inner>', mode, imports…) YIELD outputs` (see
/// `SUBQUERY_PROCEDURE`): the subquery, and the variables it adds to scope.
fn lower_call_subquery(
    clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    scope: &BTreeSet<String>,
) -> Result<(RowSubquery, Vec<String>)> {
    unsafe {
        let name = c_string(sys::cypher_ast_proc_name_get_value(checked_node(
            sys::cypher_ast_call_get_proc_name(clause),
        )?));
        let optional = match name.as_str() {
            SUBQUERY_PROCEDURE => false,
            OPTIONAL_SUBQUERY_PROCEDURE => true,
            _ => return unsupported(format!("CALL {name}() is not executable in a query")),
        };
        let argument = |index: u32| checked_node(sys::cypher_ast_call_get_argument(clause, index));
        let text = c_string(sys::cypher_ast_string_get_value(argument(0)?));
        let mode = c_string(sys::cypher_ast_integer_get_valuestr(argument(1)?));
        let listed = (2..sys::cypher_ast_call_narguments(clause))
            .map(|index| identifier_name(argument(index)?))
            .collect::<Result<Vec<_>>>()?;
        let imports: BTreeSet<String> = match mode.as_str() {
            "1" => {
                if let Some(missing) = listed.iter().find(|name| !scope.contains(*name)) {
                    return Err(parse_error(format!("variable `{missing}` is not defined")));
                }
                listed.into_iter().collect()
            }
            // `CALL (*)`.
            _ => scope.clone(),
        };
        let mut outputs = Vec::new();
        for index in 0..sys::cypher_ast_call_nprojections(clause) {
            let projection = checked_node(sys::cypher_ast_call_get_projection(clause, index))?;
            let output = identifier_name(checked_node(
                sys::cypher_ast_projection_get_expression(projection),
            )?)?;
            if scope.contains(&output) {
                return Err(parse_error(format!(
                    "variable `{output}` is already declared; a CALL subquery must return new names"
                )));
            }
            outputs.push(output);
        }
        let (arms, union_all) = lower_subquery_text(&text, parameters, &imports, Some(&outputs))?;
        Ok((
            RowSubquery {
                arms,
                union_all,
                outputs: outputs.clone(),
                imports: imports
                    .into_iter()
                    .filter(|name| !name.starts_with('\0'))
                    .collect(),
                optional,
                value: SubqueryValue::Rows,
            },
            outputs,
        ))
    }
}

/// A subquery's text as stages run from rows binding `imports`: the first
/// passes them on, so its clauses (a `MATCH` first, a `WITH` importing some)
/// start from the outer row, and its `RETURN` becomes a `WITH` binding
/// `outputs`. A `UNION` gives each arm its stages.
fn lower_subquery_text(
    text: &str,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    imports: &BTreeSet<String>,
    outputs: Option<&[String]>,
) -> Result<(Vec<Vec<RowWithStage>>, bool)> {
    let (arms, union_all) = match split_top_level_union(text)? {
        Some(union) => (
            union.arms.iter().map(|arm| arm.to_string()).collect(),
            union.union_all,
        ),
        None => (vec![text.to_string()], false),
    };
    let mut lowered = Vec::with_capacity(arms.len());
    for arm in arms {
        // Parsed apart from the statement's cache: this runs while it is held.
        let mut parsed = ParsedCypher::parse(&arm)?;
        let at = parsed.subquery_return_offset()?;
        // The text the offset indexes (prepared and regrouped).
        let prepared = std::mem::take(&mut parsed.text);
        drop(parsed);
        let keyword = prepared.get(at..at + "RETURN".len());
        if !keyword.is_some_and(|keyword| keyword.eq_ignore_ascii_case("RETURN")) {
            return unsupported("a CALL subquery must end in RETURN");
        }
        // The trailing RETURN only completes the statement; its stages end
        // at the WITH.
        let as_with = format!(
            "{}WITH{} RETURN 1 AS {}last",
            &prepared[..at],
            &prepared[at + "RETURN".len()..],
            crate::query::cypher_rewrite::GENERATED_VARIABLE_PREFIX,
        );
        let mut query = ParsedCypher::parse(&as_with)?.lower_subquery(parameters, imports)?;
        // Its MATCHes run after a stage, so variable-length patterns match
        // once per trail, as every MATCH after a WITH does (an endpoint-only
        // match would miscount rows and bind no relationships).
        mark_variable_length_semantics(&mut query);
        let stages = std::mem::take(&mut query.with_stages);
        let columns = stages.last().map(|stage| &stage.columns);
        let named = |columns: &Vec<QueryColumn>| {
            outputs.is_none_or(|outputs| columns.iter().map(|c| &c.name).eq(outputs.iter()))
        };
        if !query.pattern_groups.is_empty() || !columns.is_some_and(named) {
            return unsupported("a CALL subquery's RETURN must name each column");
        }
        lowered.push(stages);
    }
    Ok((lowered, union_all))
}

/// The reading part of a write query that a flattened MATCH cannot express
/// (`OPTIONAL MATCH`, `WITH`, `UNWIND` before the first write): its rows are
/// what the writes apply to, null where an OPTIONAL clause matched nothing.
fn lower_read_source(
    clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<ParsedRowQuery> {
    let (match_clauses, with_stages, _) =
        lower_read_clauses(clauses, parameters, &BTreeSet::new())?;
    let pattern_groups = match_clauses
        .iter()
        .map(|clause| lower_match_group(*clause, parameters))
        .collect::<Result<Vec<_>>>()?;
    Ok(ParsedRowQuery {
        patterns: Vec::new(),
        pattern_groups,
        union_arms: Vec::new(),
        union_all: false,
        predicate: None,
        projections: Vec::new(),
        order_by: Vec::new(),
        window: QueryWindow::default(),
        columns: Vec::new(),
        distinct: false,
        with_stages,
    })
}

fn lower_row_query_clauses(
    clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<ParsedRowQuery> {
    lower_row_query_clauses_after(clauses, parameters, &BTreeSet::new())
}

/// The `WITH`/`RETURN` tail of a write query: `before` are the clauses ahead
/// of it, whose variables its rows carry (what `RETURN *` lists).
fn lower_tail_clauses(
    before: &[*const AstNode],
    tail: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<ParsedRowQuery> {
    let outer = variable_scope(before)?.into_keys().collect();
    lower_row_query_clauses_after(tail, parameters, &outer)
}

fn lower_row_query_clauses_after(
    clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
    outer: &BTreeSet<String>,
) -> Result<ParsedRowQuery> {
    unsafe {
        check_variable_kinds_after(clauses, outer)?;
        // A lone `RETURN` (`RETURN 1 + 2`) is a query too: it projects one
        // row, the empty one every Cypher query starts from.
        let Some(return_clause_ptr) = clauses.last().copied() else {
            return unsupported("row execution supports MATCH ... RETURN queries");
        };
        let return_clause = checked_node(return_clause_ptr)?;
        if !is_instance(return_clause, sys::CYPHER_AST_RETURN) {
            return unsupported("row execution supports MATCH ... RETURN queries ending in RETURN");
        }
        let (match_clauses, mut with_stages, scope) =
            lower_read_clauses(&clauses[..clauses.len() - 1], parameters, outer)?;
        let mut query = lower_match_return_rows(&match_clauses, return_clause, parameters, &scope)?;
        // The RETURN's own stage, if it wraps aggregates, runs last.
        with_stages.append(&mut query.with_stages);
        query.with_stages = with_stages;
        mark_node_hydration(&mut query);
        Ok(query)
    }
}

fn lower_row_union_query_clauses(
    clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<ParsedRowQuery> {
    let mut arms = Vec::new();
    let mut start = 0usize;
    let mut union_all = None;
    for (idx, clause) in clauses.iter().enumerate() {
        if !unsafe { is_instance(*clause, sys::CYPHER_AST_UNION) } {
            continue;
        }
        if idx == start {
            return unsupported("UNION requires a query before it");
        }
        let all = unsafe { sys::cypher_ast_union_has_all(*clause) };
        if let Some(previous) = union_all {
            if previous != all {
                return unsupported("mixing UNION and UNION ALL is not executable in Query engine");
            }
        } else {
            union_all = Some(all);
        }
        arms.push(lower_row_query_clauses(&clauses[start..idx], parameters)?);
        start = idx + 1;
    }
    if start >= clauses.len() {
        return unsupported("UNION requires a query after it");
    }
    arms.push(lower_row_query_clauses(&clauses[start..], parameters)?);
    if arms.len() < 2 {
        return unsupported("UNION requires at least two query arms");
    }

    combine_parsed_union_arms(arms, union_all.unwrap_or(false))
}

fn lower_independently_parsed_union_arms(
    parsed_arms: &[ParsedCypher],
    union_all: bool,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<ParsedRowQuery> {
    let mut arms = Vec::with_capacity(parsed_arms.len());
    for parsed in parsed_arms {
        let arm = parsed.lower_row_query(parameters)?;
        if !arm.union_arms.is_empty() {
            return unsupported("nested UNION queries are not executable in Query engine");
        }
        arms.push(arm);
    }
    combine_parsed_union_arms(arms, union_all)
}

fn combine_parsed_union_arms(
    mut arms: Vec<ParsedRowQuery>,
    union_all: bool,
) -> Result<ParsedRowQuery> {
    if arms.len() < 2 {
        return unsupported("UNION requires at least two query arms");
    }
    let columns = arms[0].columns.clone();
    for arm in &arms {
        if arm.columns != columns {
            return unsupported("UNION arms must project the same column names");
        }
    }

    let mut first = arms.remove(0);
    first.union_all = union_all;
    first.union_arms = arms;
    Ok(first)
}

/// Clears `hydrate` on every node pattern whose labels and properties nothing
/// in the query reads: no property, whole-node value, function, sort or
/// predicate anywhere. The pattern's own constraints are the executor's. Variables are
/// matched by name across clauses, which over-reads at worst, never under.
fn mark_node_hydration(query: &mut ParsedRowQuery) {
    let mut read = BTreeSet::new();
    let mut predicates: Vec<&RowPredicate> = query.predicate.iter().collect();
    let mut projections: Vec<&RowProjection> = query.projections.iter().collect();
    let mut sorts: Vec<&RowSortExpression> =
        query.order_by.iter().map(|sort| &sort.expression).collect();
    for group in &query.pattern_groups {
        predicates.extend(group.predicate.iter());
    }
    for stage in &query.with_stages {
        // A subquery may read anything it imports.
        if let Some(call) = &stage.call {
            read.extend(call.imports.iter().cloned());
        }
        predicates.extend(stage.predicate.iter());
        projections.extend(stage.projections.iter());
        sorts.extend(stage.order_by.iter().map(|sort| &sort.expression));
        for group in &stage.then_match {
            predicates.extend(group.predicate.iter());
        }
    }
    for predicate in predicates {
        predicate_metadata_reads(predicate, &mut read);
    }
    for projection in projections {
        match projection {
            RowProjection::Property { binding, property } if property != "id" => {
                read.insert(binding.clone());
            }
            RowProjection::Variable { binding } => {
                read.insert(binding.clone());
            }
            // Counting a bare variable needs its identity only
            // (`count_argument` in the shard), not its metadata.
            RowProjection::Aggregate {
                function: RowAggregateFunction::Count | RowAggregateFunction::CountDistinct,
                expression: RowExpression::Variable { .. },
            } => {}
            RowProjection::Expression { expression }
            | RowProjection::Aggregate { expression, .. } => {
                expression_metadata_reads(expression, &mut read);
            }
            // `n.id` falls back to the stored property for a node without
            // an integer id: a read of the id only.
            RowProjection::NodeId { binding } | RowProjection::Property { binding, .. } => {
                read.insert(id_read(binding));
            }
            RowProjection::CountAll => {}
        }
    }
    for sort in sorts {
        match sort {
            RowSortExpression::Property { binding, property } if property != "id" => {
                read.insert(binding.clone());
            }
            // An alias or a whole variable: a variable sorts by its value.
            RowSortExpression::Column { name } => {
                read.insert(name.clone());
            }
            RowSortExpression::Expression { expression } => {
                expression_metadata_reads(expression, &mut read);
            }
            RowSortExpression::NodeId { binding } | RowSortExpression::Property { binding, .. } => {
                read.insert(id_read(binding));
            }
            RowSortExpression::CountAll => {}
        }
    }
    // `startNode(r)` / `endNode(r)` read both of `r`'s pattern ends.
    let endpoints: Vec<String> = query
        .patterns
        .iter()
        .chain(
            query
                .pattern_groups
                .iter()
                .chain(
                    query
                        .with_stages
                        .iter()
                        .flat_map(|stage| stage.then_match.iter()),
                )
                .flat_map(|group| group.patterns.iter()),
        )
        .filter_map(|pattern| match pattern {
            RowPattern::Edge(edge)
            | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) => Some(edge),
            RowPattern::Node(_) => None,
        })
        .filter(|edge| {
            read.contains(ALL_ENDPOINTS_READ)
                || edge
                    .binding
                    .as_ref()
                    .is_some_and(|binding| read.contains(&endpoints_read(binding)))
        })
        .flat_map(|edge| [edge.src.binding.clone(), edge.dst.binding.clone()])
        .flatten()
        .collect();
    read.extend(endpoints);
    let ids_only_enabled = hydrate_ids_only_enabled();
    let mark = |node: &mut RowNodePattern| {
        let Some(binding) = node.binding.as_ref() else {
            node.hydrate = false;
            node.hydrate_ids_only = false;
            return;
        };
        let whole = read.contains(binding);
        let id = read.contains(&id_read(binding));
        node.hydrate = whole || id;
        node.hydrate_ids_only = ids_only_enabled && id && !whole;
    };
    let groups = query.pattern_groups.iter_mut().chain(
        query
            .with_stages
            .iter_mut()
            .flat_map(|stage| stage.then_match.iter_mut()),
    );
    for pattern in query
        .patterns
        .iter_mut()
        .chain(groups.flat_map(|group| group.patterns.iter_mut()))
    {
        match pattern {
            RowPattern::Node(node) => mark(node),
            RowPattern::Edge(edge)
            | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) => {
                mark(&mut edge.src);
                mark(&mut edge.dst);
            }
        }
    }
}

/// `startNode`/`endNode` of a computed relationship: every pattern's ends.
const ALL_ENDPOINTS_READ: &str = "\0all-endpoints";

/// The key `mark_node_hydration`'s read set records `startNode(binding)` or
/// `endNode(binding)` under: a read of the relationship's pattern ends.
fn endpoints_read(binding: &str) -> String {
    format!("{binding}\0endpoints")
}

/// The key `mark_node_hydration`'s read set records a read of only
/// `binding`'s id under (`RowNodePattern::hydrate_ids_only`).
fn id_read(binding: &str) -> String {
    format!("{binding}\0id")
}

/// `GRAPH_ID_READS_HYDRATE=1` loads the metadata of every node whose id is
/// read, as before `hydrate_ids_only`, for A/B benchmarks.
fn hydrate_ids_only_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GRAPH_ID_READS_HYDRATE").as_deref() != Ok("1"))
}

pub(crate) fn predicate_metadata_reads(predicate: &RowPredicate, read: &mut BTreeSet<String>) {
    match predicate {
        RowPredicate::Compare { left, right, .. } => {
            expression_metadata_reads(left, read);
            expression_metadata_reads(right, read);
        }
        RowPredicate::StartsWith { expression, .. }
        | RowPredicate::EndsWith { expression, .. }
        | RowPredicate::Contains { expression, .. }
        | RowPredicate::IsNull { expression, .. }
        | RowPredicate::In { expression, .. } => expression_metadata_reads(expression, read),
        RowPredicate::InList { expression, list }
        | RowPredicate::StringMatch {
            expression,
            pattern: list,
            ..
        } => {
            expression_metadata_reads(expression, read);
            expression_metadata_reads(list, read);
        }
        RowPredicate::And(left, right) | RowPredicate::Or(left, right) => {
            predicate_metadata_reads(left, read);
            predicate_metadata_reads(right, read);
        }
        RowPredicate::Not(inner) => predicate_metadata_reads(inner, read),
        // A subquery may read anything it imports.
        RowPredicate::Pattern {
            subquery: Some(subquery),
            ..
        } => read.extend(subquery.imports.iter().cloned()),
        // Matched by the pattern matcher, which reads what it checks.
        RowPredicate::Pattern { .. } => {}
    }
}

fn expression_metadata_reads(expression: &RowExpression, read: &mut BTreeSet<String>) {
    match expression {
        RowExpression::Property { binding, property } if property != "id" => {
            read.insert(binding.clone());
        }
        // `n.id` reads the stored property when the node has no integer id
        // (a text id, or none): a read of the id only (`id_read`).
        RowExpression::NodeId { binding } | RowExpression::Property { binding, .. } => {
            read.insert(id_read(binding));
        }
        // A bare variable may become a whole-node value (`collect(n)`,
        // `labels(n)`), which needs the metadata.
        RowExpression::Variable { binding } => {
            read.insert(binding.clone());
        }
        RowExpression::Function {
            function: RowFunction::StartNode | RowFunction::EndNode,
            arguments,
        } => {
            // The node it returns is one of the relationship's pattern ends:
            // `mark_node_hydration` loads both whole.
            // Of a computed relationship (`startNode(last(relationships(p)))`)
            // the node is some pattern's end: every end is loaded.
            match arguments.as_slice() {
                [RowExpression::Variable { binding }] => {
                    read.insert(endpoints_read(binding));
                }
                _ => {
                    read.insert(ALL_ENDPOINTS_READ.to_string());
                }
            }
            for argument in arguments {
                expression_metadata_reads(argument, read);
            }
        }
        RowExpression::Function { arguments, .. } | RowExpression::List(arguments) => {
            for argument in arguments {
                expression_metadata_reads(argument, read);
            }
        }
        RowExpression::Map(entries) => {
            for (_, value) in entries {
                expression_metadata_reads(value, read);
            }
        }
        RowExpression::ListComprehension {
            variable,
            list,
            predicate,
            map,
            ..
        } => {
            expression_metadata_reads(list, read);
            // The variable is the element, not a row binding.
            let mut inner = BTreeSet::new();
            if let Some(predicate) = predicate {
                predicate_metadata_reads(predicate, &mut inner);
            }
            if let Some(map) = map {
                expression_metadata_reads(map, &mut inner);
            }
            inner.remove(variable);
            inner.remove(&id_read(variable));
            read.extend(inner);
        }
        RowExpression::Reduce {
            accumulator,
            init,
            variable,
            list,
            step,
        } => {
            expression_metadata_reads(init, read);
            expression_metadata_reads(list, read);
            // The accumulator and the element are reduce's own, not bindings.
            let mut inner = BTreeSet::new();
            expression_metadata_reads(step, &mut inner);
            for own in [accumulator, variable] {
                inner.remove(own);
                inner.remove(&id_read(own));
            }
            read.extend(inner);
        }
        RowExpression::Arithmetic { left, right, .. } => {
            expression_metadata_reads(left, read);
            expression_metadata_reads(right, read);
        }
        RowExpression::Case { branches, default } => {
            for (condition, value) in branches {
                predicate_metadata_reads(condition, read);
                expression_metadata_reads(value, read);
            }
            if let Some(default) = default {
                expression_metadata_reads(default, read);
            }
        }
        RowExpression::Literal(_) => {}
    }
}

fn lower_match_group(
    match_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowMatchGroup> {
    unsafe {
        if sys::cypher_ast_match_nhints(match_clause) != 0 {
            return unsupported("MATCH hints are not executable in Query engine");
        }
        let pattern = checked_node(sys::cypher_ast_match_get_pattern(match_clause))?;
        let predicate = sys::cypher_ast_match_get_predicate(match_clause);
        let mut deferred = Vec::new();
        let (patterns, shortest_paths, named_paths) =
            lower_match_patterns(pattern, parameters, &mut deferred)?;
        let mut predicate = if predicate.is_null() {
            None
        } else {
            Some(lower_row_predicate(predicate, parameters)?)
        };
        for conjunct in deferred {
            predicate = Some(and_row_predicates(predicate, conjunct));
        }
        let mut group = RowMatchGroup {
            patterns,
            predicate,
            optional: sys::cypher_ast_match_is_optional(match_clause),
            shortest_paths,
            named_paths,
        };
        if let (false, Some(predicate)) = (group.optional, &group.predicate) {
            push_equality_conjuncts(&mut group.patterns, predicate);
        }
        Ok(group)
    }
}

/// Copies each `n.p = <literal>` and `n.id = <integer>` conjunct of a MATCH's
/// WHERE into the node patterns that bind `n`, so the planner can seek the
/// property index or the id instead of scanning every node. The WHERE keeps
/// the conjunct, so this only narrows the candidates: a pattern property
/// already matches exactly the values `=` does (`equivalent_property_index_keys`
/// covers 1 = 1.0). Only top-level AND conjuncts qualify; one under OR or NOT
/// does not hold for every row.
/// Every node pattern in `patterns`, edge endpoints included.
fn pattern_nodes(patterns: &mut [RowPattern]) -> impl Iterator<Item = &mut RowNodePattern> {
    patterns.iter_mut().flat_map(|pattern| match pattern {
        RowPattern::Node(node) => vec![node],
        RowPattern::Edge(edge) | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) => {
            vec![&mut edge.src, &mut edge.dst]
        }
    })
}

/// `n.p IN [literals]`, or `n.p` compared with a number (either side), as an
/// index seek on `n`'s pattern.
fn seek_conjunct(leaf: &RowPredicate) -> Option<(String, RowPropertySeek)> {
    // A node's property, with `n.id` as the property "id".
    fn target(expression: &RowExpression) -> Option<(&String, &str)> {
        match expression {
            RowExpression::Property { binding, property } => Some((binding, property)),
            RowExpression::NodeId { binding } => Some((binding, "id")),
            _ => None,
        }
    }
    match leaf {
        // `x IN []` is false for every row, a null `x` too: an empty seek,
        // no candidates. Without it the empty list scanned every node (LME
        // `rank` with no seeds: 7 s for no rows).
        RowPredicate::In { expression, values } => {
            let (binding, property) = target(expression)?;
            Some((
                binding.clone(),
                RowPropertySeek::In {
                    property: property.to_string(),
                    values: values.clone(),
                },
            ))
        }
        RowPredicate::Compare { left, op, right } => {
            let (binding, property, value, op) = match (left, right) {
                (expression, RowExpression::Literal(value)) if target(expression).is_some() => {
                    let (binding, property) = target(expression)?;
                    (binding, property, value, *op)
                }
                (RowExpression::Literal(value), expression) if target(expression).is_some() => {
                    let (binding, property) = target(expression)?;
                    let flipped = match op {
                        RowComparisonOp::Lt => RowComparisonOp::Gt,
                        RowComparisonOp::Lte => RowComparisonOp::Gte,
                        RowComparisonOp::Gt => RowComparisonOp::Lt,
                        RowComparisonOp::Gte => RowComparisonOp::Lte,
                        other => *other,
                    };
                    (binding, property, value, flipped)
                }
                _ => return None,
            };
            // Bounds whose index keys sort as the values do.
            let numeric = match value {
                VertexPropertyValue::Integer(_)
                | VertexPropertyValue::SignedInteger(_)
                | VertexPropertyValue::Date(_)
                | VertexPropertyValue::DateTime(_) => true,
                VertexPropertyValue::Float(value) => !value.0.is_nan(),
                _ => false,
            };
            let (lower, inclusive) = match op {
                RowComparisonOp::Gt => (true, false),
                RowComparisonOp::Gte => (true, true),
                RowComparisonOp::Lt => (false, false),
                RowComparisonOp::Lte => (false, true),
                RowComparisonOp::Eq | RowComparisonOp::Ne => return None,
            };
            numeric.then(|| {
                (
                    binding.clone(),
                    RowPropertySeek::Range {
                        property: property.to_string(),
                        bound: RowRangeBound {
                            value: value.clone(),
                            lower,
                            inclusive,
                        },
                    },
                )
            })
        }
        _ => None,
    }
}

fn push_equality_conjuncts(patterns: &mut [RowPattern], predicate: &RowPredicate) {
    fn conjuncts<'a>(predicate: &'a RowPredicate, out: &mut Vec<&'a RowPredicate>) {
        match predicate {
            RowPredicate::And(left, right) => {
                conjuncts(left, out);
                conjuncts(right, out);
            }
            other => out.push(other),
        }
    }
    let mut leaves = Vec::new();
    conjuncts(predicate, &mut leaves);
    for leaf in leaves {
        if let Some((binding, seek)) = seek_conjunct(leaf) {
            for node in pattern_nodes(patterns) {
                if node.binding.as_deref() == Some(binding.as_str()) && !node.seeks.contains(&seek)
                {
                    node.seeks.push(seek.clone());
                }
            }
            continue;
        }
        let RowPredicate::Compare {
            left,
            op: RowComparisonOp::Eq,
            right,
        } = leaf
        else {
            continue;
        };
        // `x.p = y.q` between two bindings is a join key on whichever is a
        // node of this MATCH. `n.id` lowers to NodeId; a bare variable a
        // WITH/UNWIND bound has an empty property, meaning the value itself.
        let side = |expression: &'_ RowExpression| match expression {
            RowExpression::Property { binding, property } => {
                Some((binding.clone(), property.clone()))
            }
            RowExpression::NodeId { binding } => Some((binding.clone(), "id".to_string())),
            // `id(n) = row.n`: seeks by the vertex id itself.
            RowExpression::Function {
                function: RowFunction::Id,
                arguments,
            } => match arguments.as_slice() {
                [RowExpression::Variable { binding }] => {
                    Some((binding.clone(), INTERNAL_ID_KEY.to_string()))
                }
                _ => None,
            },
            RowExpression::Variable { binding } => Some((binding.clone(), String::new())),
            _ => None,
        };
        if let (Some((x, p)), Some((y, q))) = (side(left), side(right)) {
            if x != y {
                for node in pattern_nodes(patterns) {
                    let key = match node.binding.as_deref() {
                        Some(binding) if binding == y && !q.is_empty() => RowJoinKey {
                            property: q.clone(),
                            other: x.clone(),
                            other_property: p.clone(),
                            expression: None,
                        },
                        Some(binding) if binding == x && !p.is_empty() => RowJoinKey {
                            property: p.clone(),
                            other: y.clone(),
                            other_property: q.clone(),
                            expression: None,
                        },
                        _ => continue,
                    };
                    if !node.join_on.contains(&key) {
                        node.join_on.push(key);
                    }
                }
            }
            continue;
        }
        // `y.q = <expression of the row>` (`b.id = i + 1`): a join key computed
        // per row, so the node is sought per distinct value rather than
        // matched whole and joined (it was a cross join, refused past the
        // admission limit). Only an expression this walks, evaluated once per
        // row as the comparison would be, not reading `y`.
        let computed = |node_side: &RowExpression, other: &RowExpression| {
            let (y, q) = side(node_side)?;
            if q.is_empty() || matches!(other, RowExpression::Literal(_)) || side(other).is_some() {
                return None;
            }
            let mut read = BTreeSet::new();
            expression_metadata_reads(other, &mut read);
            (evaluates_once_per_row(other)
                && !read.contains(&y)
                && !read.contains(&id_read(&y))
                && !read.contains(&endpoints_read(&y)))
            .then(|| (y, q, other.clone()))
        };
        if let Some((y, q, expression)) = computed(left, right).or_else(|| computed(right, left)) {
            for node in pattern_nodes(patterns) {
                if node.binding.as_deref() == Some(y.as_str()) {
                    let key = RowJoinKey {
                        property: q.clone(),
                        other: String::new(),
                        other_property: String::new(),
                        expression: Some(expression.clone()),
                    };
                    if !node.join_on.contains(&key) {
                        node.join_on.push(key);
                    }
                }
            }
            continue;
        }
        let (expression, value) = match (left, right) {
            (expression, RowExpression::Literal(value))
            | (RowExpression::Literal(value), expression) => (expression, value),
            _ => continue,
        };
        let push = |node: &mut RowNodePattern| match expression {
            // `n.id = v`: the vertex an integer names while ids are pinned
            // (`INTEGER_IDS_PINNED`), else the `id` property, which the
            // identity and the `id` index answer together.
            RowExpression::NodeId { binding } if node.binding.as_ref() == Some(binding) => {
                match value {
                    VertexPropertyValue::Integer(id) if pinned_vertex_id(*id).is_some() => {
                        if node.id.is_none() {
                            node.id = Some(*id);
                        }
                    }
                    _ => {
                        node.properties
                            .entry("id".to_string())
                            .or_insert_with(|| value.clone());
                    }
                }
            }
            // `id(n) = 7`: the vertex itself (the WHERE still checks it).
            RowExpression::Function {
                function: RowFunction::Id,
                arguments,
            } if matches!(arguments.as_slice(), [RowExpression::Variable { binding }]
                    if node.binding.as_ref() == Some(binding)) =>
            {
                if let (None, VertexPropertyValue::Integer(id)) = (node.id, value) {
                    node.id = Some(*id);
                }
            }
            RowExpression::Property { binding, property }
                if node.binding.as_ref() == Some(binding) =>
            {
                node.properties
                    .entry(property.clone())
                    .or_insert_with(|| value.clone());
            }
            _ => {}
        };
        for pattern in patterns.iter_mut() {
            match pattern {
                RowPattern::Node(node) => push(node),
                RowPattern::Edge(edge)
                | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) => {
                    push(&mut edge.src);
                    push(&mut edge.dst);
                }
            }
        }
    }
}

fn lower_match_return_rows(
    match_clauses: &[*const AstNode],
    return_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    scope: &BTreeSet<String>,
) -> Result<ParsedRowQuery> {
    unsafe {
        let mut patterns = Vec::new();
        let mut pattern_groups = Vec::new();
        let mut predicate = None;
        for match_clause in match_clauses {
            let group = lower_match_group(*match_clause, parameters)?;
            patterns.extend(group.patterns.iter().cloned());
            if let Some(group_predicate) = &group.predicate {
                predicate = Some(and_row_predicates(predicate, group_predicate.clone()));
            }
            pattern_groups.push(group);
        }
        let star = sys::cypher_ast_return_has_include_existing(return_clause);
        let distinct = sys::cypher_ast_return_is_distinct(return_clause);

        let projection_count = sys::cypher_ast_return_nprojections(return_clause);
        if projection_count == 0 && !star {
            return unsupported("RETURN requires at least one projection");
        }
        let items = (0..projection_count)
            .map(|idx| checked_node(sys::cypher_ast_return_get_projection(return_clause, idx)))
            .collect::<Result<Vec<_>>>()?;
        let mut hidden = Vec::new();
        let (mut projections, mut columns) =
            lower_projection_items(&items, parameters, &mut hidden)?;
        if star {
            prepend_star(scope, &mut projections, &mut columns)?;
        }

        let (order_by, sorts_after_grouping) = if aggregates_in(&projections, &hidden) {
            lower_aggregating_order_by(
                sys::cypher_ast_return_get_order_by(return_clause),
                &items,
                parameters,
                &projections,
                &columns,
                &mut hidden,
            )?
        } else {
            (lower_return_order_by(return_clause)?, false)
        };
        if distinct {
            validate_distinct_order_by(&order_by, &projections, &columns)?;
        }
        let order_by = resolve_order_by_aliases(order_by, &projections, &columns);
        let window = lower_return_window(return_clause, parameters)?;
        let mut query = ParsedRowQuery {
            patterns,
            pattern_groups,
            union_arms: Vec::new(),
            union_all: false,
            predicate,
            projections,
            order_by,
            window,
            columns,
            distinct,
            with_stages: Vec::new(),
        };
        if !hidden.is_empty() || sorts_after_grouping {
            let stage = split_post_aggregate_return(&mut query, hidden)?;
            query.with_stages.push(stage);
        }
        Ok(query)
    }
}

fn collect_match_clause_bindings(
    match_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    bindings: &mut BTreeSet<String>,
) -> Result<()> {
    unsafe {
        let pattern = checked_node(sys::cypher_ast_match_get_pattern(match_clause))?;
        let (patterns, shortest_paths, named_paths) =
            lower_match_patterns(pattern, parameters, &mut Vec::new())?;
        for pattern in patterns {
            collect_row_pattern_bindings(&pattern, bindings);
        }
        bindings.extend(shortest_paths.into_iter().filter_map(|path| path.binding));
        bindings.extend(named_paths.into_iter().map(|path| path.binding));
        Ok(())
    }
}

fn collect_row_pattern_bindings(pattern: &RowPattern, bindings: &mut BTreeSet<String>) {
    match pattern {
        RowPattern::Node(node) => collect_row_node_bindings(node, bindings),
        RowPattern::Edge(edge) | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) => {
            if let Some(binding) = &edge.binding {
                bindings.insert(binding.clone());
            }
            collect_row_node_bindings(&edge.src, bindings);
            collect_row_node_bindings(&edge.dst, bindings);
        }
    }
}

fn collect_row_node_bindings(node: &RowNodePattern, bindings: &mut BTreeSet<String>) {
    if let Some(binding) = &node.binding {
        if !binding.starts_with(HIDDEN_BINDING_PREFIX) {
            bindings.insert(binding.clone());
        }
    }
}

/// A `WITH` that carries every in-scope binding through unchanged, which
/// needs no stage: the MATCH clauses around it run as one.
fn is_passthrough_with(
    with_clause: *const AstNode,
    scoped_bindings: &BTreeSet<String>,
) -> Result<bool> {
    unsafe {
        if scoped_bindings.is_empty()
            || sys::cypher_ast_with_is_distinct(with_clause)
            || sys::cypher_ast_with_has_include_existing(with_clause)
            || !sys::cypher_ast_with_get_order_by(with_clause).is_null()
            || !sys::cypher_ast_with_get_skip(with_clause).is_null()
            || !sys::cypher_ast_with_get_limit(with_clause).is_null()
            || !sys::cypher_ast_with_get_predicate(with_clause).is_null()
        {
            return Ok(false);
        }
        let projection_count = sys::cypher_ast_with_nprojections(with_clause);
        if projection_count as usize != scoped_bindings.len() {
            return Ok(false);
        }
        let mut projected = BTreeSet::new();
        for idx in 0..projection_count {
            let projection = checked_node(sys::cypher_ast_with_get_projection(with_clause, idx))?;
            let expression = checked_node(sys::cypher_ast_projection_get_expression(projection))?;
            if !is_instance(expression, sys::CYPHER_AST_IDENTIFIER) {
                return Ok(false);
            }
            let binding = identifier_name(expression)?;
            let alias = sys::cypher_ast_projection_get_alias(projection);
            if !alias.is_null() && identifier_name(alias)? != binding {
                return Ok(false);
            }
            projected.insert(binding);
        }
        Ok(&projected == scoped_bindings)
    }
}

/// `WITH a, b, …` over every variable a query can name (hidden ones for
/// anonymous nodes are not carried).
/// `RETURN *` / `WITH *`: every variable in scope, by name (the order Neo4j
/// gives them), ahead of the clause's own items.
/// How many variables in `scope` a query can name.
fn visible_variables(scope: &BTreeSet<String>) -> usize {
    scope.iter().filter(|name| visible_variable(name)).count()
}

fn visible_variable(name: &str) -> bool {
    !name.starts_with('\0')
        && !name.starts_with(crate::query::cypher_rewrite::GENERATED_VARIABLE_PREFIX)
}

fn prepend_star(
    scope: &BTreeSet<String>,
    projections: &mut Vec<RowProjection>,
    columns: &mut Vec<QueryColumn>,
) -> Result<()> {
    let visible: Vec<&String> = scope.iter().filter(|name| visible_variable(name)).collect();
    if visible.is_empty() && projections.is_empty() {
        return unsupported("RETURN * has no variables in scope");
    }
    projections.splice(
        0..0,
        visible.iter().map(|binding| RowProjection::Variable {
            binding: (*binding).clone(),
        }),
    );
    columns.splice(
        0..0,
        visible.iter().map(|name| QueryColumn::new(name.as_str())),
    );
    Ok(())
}

fn passthrough_stage(scoped_bindings: &BTreeSet<String>) -> RowWithStage {
    let visible = scoped_bindings
        .iter()
        .filter(|binding| !binding.starts_with(HIDDEN_BINDING_PREFIX));
    RowWithStage {
        projections: visible
            .clone()
            .map(|binding| RowProjection::Variable {
                binding: binding.clone(),
            })
            .collect(),
        columns: visible.map(QueryColumn::new).collect(),
        distinct: false,
        order_by: Vec::new(),
        window: QueryWindow::default(),
        predicate: None,
        unwind: Vec::new(),
        then_match: Vec::new(),
        call: None,
    }
}

/// One stage, or two when an expression wraps an aggregate
/// (`head(collect(x)) AS h`): a stage that groups and aggregates, then this
/// WITH over its columns.
fn lower_with_stage(
    with_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    scope: &BTreeSet<String>,
) -> Result<Vec<RowWithStage>> {
    unsafe {
        let items = (0..sys::cypher_ast_with_nprojections(with_clause))
            .map(|idx| checked_node(sys::cypher_ast_with_get_projection(with_clause, idx)))
            .collect::<Result<Vec<_>>>()?;
        for &item in &items {
            let expression = checked_node(sys::cypher_ast_projection_get_expression(item))?;
            if sys::cypher_ast_projection_get_alias(item).is_null()
                && !is_instance(expression, sys::CYPHER_AST_IDENTIFIER)
            {
                return unsupported("WITH expressions must be aliased with AS");
            }
        }
        let mut hidden = Vec::new();
        let (mut projections, mut columns) =
            lower_projection_items(&items, parameters, &mut hidden)?;
        if sys::cypher_ast_with_has_include_existing(with_clause) {
            // Neo4j passes the rows on even with no variable to carry
            // (`CREATE () WITH * CREATE ()`), unlike `RETURN *`: one hidden
            // constant column keeps a row per incoming row.
            if visible_variables(scope) == 0 && projections.is_empty() {
                projections.push(RowProjection::Expression {
                    expression: RowExpression::Literal(VertexPropertyValue::Bool(true)),
                });
                columns.push(QueryColumn::new("\0with_star"));
            } else {
                prepend_star(scope, &mut projections, &mut columns)?;
            }
        }
        let with_order_by = sys::cypher_ast_with_get_order_by(with_clause);
        let (order_by, sorts_after_grouping) = if aggregates_in(&projections, &hidden) {
            lower_aggregating_order_by(
                with_order_by,
                &items,
                parameters,
                &projections,
                &columns,
                &mut hidden,
            )?
        } else {
            (lower_order_by(with_order_by)?, false)
        };
        let mut stages = Vec::new();
        if !hidden.is_empty() || sorts_after_grouping {
            stages.push(split_post_aggregate_projections(
                &mut projections,
                &columns,
                hidden,
            ));
        }
        let mut names = BTreeSet::new();
        if let Some(column) = columns.iter().find(|column| !names.insert(&column.name)) {
            return unsupported(format!("WITH projects {} more than once", column.name));
        }
        let distinct = sys::cypher_ast_with_is_distinct(with_clause);
        if distinct {
            validate_distinct_order_by(&order_by, &projections, &columns)?;
        }
        let order_by = resolve_order_by_aliases(order_by, &projections, &columns);
        let predicate = sys::cypher_ast_with_get_predicate(with_clause);
        // `OPTIONAL MATCH (a)-[r]->(c) WITH c WHERE r IS NULL`: the WHERE of a
        // WITH that neither aggregates nor is DISTINCT reads the variables
        // before it too. They ride through this stage beside its columns,
        // and a stage after it drops them.
        let aggregates = !stages.is_empty()
            || projections.iter().any(|projection| {
                matches!(
                    projection,
                    RowProjection::CountAll | RowProjection::Aggregate { .. }
                )
            });
        let carried: BTreeSet<String> = if predicate.is_null() || distinct || aggregates {
            BTreeSet::new()
        } else {
            referenced_variables(predicate)?
                .into_iter()
                .filter(|name| {
                    scope.contains(name) && !columns.iter().any(|column| column.name == *name)
                })
                .collect()
        };
        let projected: BTreeSet<String> =
            columns.iter().map(|column| column.name.clone()).collect();
        if !carried.is_empty() {
            prepend_star(&carried, &mut projections, &mut columns)?;
        }
        let with_predicate = if predicate.is_null() {
            None
        } else {
            let mut lowered = lower_row_predicate(predicate, parameters)?;
            if distinct || aggregates {
                substitute_projected_reads(&mut lowered, &projections, &columns);
            }
            Some(lowered)
        };
        stages.push(RowWithStage {
            projections,
            columns,
            distinct,
            order_by,
            window: lower_window(
                sys::cypher_ast_with_get_skip(with_clause),
                sys::cypher_ast_with_get_limit(with_clause),
                parameters,
            )?,
            predicate: with_predicate,
            unwind: Vec::new(),
            then_match: Vec::new(),
            call: None,
        });
        if !carried.is_empty() {
            stages.push(passthrough_stage(&projected));
        }
        Ok(stages)
    }
}

/// Every variable name an expression mentions (some may be ones it binds
/// itself, such as a list comprehension's).
fn referenced_variables(node: *const AstNode) -> Result<BTreeSet<String>> {
    unsafe fn walk(node: *const AstNode, out: &mut BTreeSet<String>) -> Result<()> {
        if is_instance(node, sys::CYPHER_AST_IDENTIFIER) {
            out.insert(identifier_name(node)?);
            return Ok(());
        }
        for index in 0..sys::cypher_astnode_nchildren(node) {
            let child = sys::cypher_astnode_get_child(node, index);
            if !child.is_null() {
                walk(child, out)?;
            }
        }
        Ok(())
    }
    let mut out = BTreeSet::new();
    unsafe { walk(node, &mut out)? };
    Ok(out)
}

/// `MERGE <pattern>` plus the `SET` items after it. MERGE here is an upsert by
/// id, so a following SET is folded into the same upsert: one commit, and a
/// repeat is a no-op.
fn lower_simple_merge(
    merge_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    sets: Vec<RowMutationAction>,
) -> Result<ParsedMutationQuery> {
    unsafe {
        let path = checked_node(sys::cypher_ast_merge_get_pattern_path(merge_clause))?;
        let lone = lone_node_of_path(path, parameters)?;
        // A lone node is matched by its `id`, labels and properties through
        // the row engine (`merge_node_by_pattern`), which gives a row for each
        // node that matches, as Neo4j does when several do.
        if let Some(node) = lone.as_ref() {
            let (on_create, on_match) =
                merge_conditional(merge_clause, parameters, node.binding.as_deref(), sets)?;
            return Ok(patternless(RowMutationAction::MergeVertex {
                binding: node.binding.clone(),
                // `id` included: it is a property the MERGE matches and writes.
                metadata: VertexMetadata {
                    labels: node.labels.clone(),
                    properties: node.properties.clone(),
                },
                on_create,
                on_match,
            }));
        }
        // A relationship pattern, in one write: matched whole, its nodes by
        // their `id`, labels and properties (`CreateNodeRef::Merged`).
        let mut plan = CreateGraphPlan::default();
        let slot_of = |plan: &mut CreateGraphPlan, node: &RowNodePattern| -> Result<usize> {
            if let Some(slot) = node.binding.as_ref().and_then(|b| plan.bindings.get(b)) {
                return Ok(*slot);
            }
            if !node.properties.contains_key("id") {
                return unsupported(
                    "MERGE of a relationship requires an id on both nodes in Query engine",
                );
            }
            plan.nodes.push((
                CreateNodeRef::Merged,
                VertexMetadata {
                    labels: node.labels.clone(),
                    properties: node.properties.clone(),
                },
            ));
            let slot = plan.nodes.len() - 1;
            if let Some(binding) = &node.binding {
                plan.bindings.insert(binding.clone(), slot);
            }
            Ok(slot)
        };
        let edge = lower_create_edge_path(path, parameters, "MERGE")?;
        if edge.hop_range.is_some() {
            return unsupported(
                "MERGE does not support variable-length relationships in Query engine",
            );
        }
        let src = slot_of(&mut plan, &edge.src)?;
        let dst = slot_of(&mut plan, &edge.dst)?;
        plan.edges.push(CreateGraphEdge {
            binding: edge.binding.clone(),
            edge_type: edge.edge_type.clone(),
            src,
            dst,
            set: EdgeMetadata::default(),
            metadata: edge_metadata_from_edge_pattern(&edge),
            merge: true,
            introduced: [true, true],
        });
        let relationship = edge.binding;
        let mut by_slot = BTreeMap::<usize, (VertexMetadata, VertexMetadata)>::new();
        for set in sets {
            let binding = match &set {
                RowMutationAction::SetProperty { binding, .. }
                | RowMutationAction::SetLabels { binding, .. } => binding.clone(),
                _ => {
                    return unsupported(
                        "MERGE can be followed only by SET of literals in Query engine",
                    )
                }
            };
            if relationship.as_deref() == Some(binding.as_str()) {
                let RowMutationAction::SetProperty {
                    property, value, ..
                } = set
                else {
                    return unsupported("relationships have no labels to SET");
                };
                plan.edges[0].set.properties.insert(property, value);
                continue;
            }
            let Some(&slot) = plan.bindings.get(&binding) else {
                return unsupported(format!(
                    "SET after MERGE can target only the merged pattern's variables, not {binding}"
                ));
            };
            let entry = by_slot.entry(slot).or_default();
            fold_set(&mut entry.0, set.clone())?;
            fold_set(&mut entry.1, set)?;
        }
        if sys::cypher_ast_merge_nactions(merge_clause) > 0 {
            return unsupported(
                "MERGE ON CREATE/ON MATCH of a relationship is not executable in Query engine",
            );
        }
        plan.conditional = by_slot;
        Ok(patternless(RowMutationAction::CreateGraph(plan)))
    }
}

fn patternless(action: RowMutationAction) -> ParsedMutationQuery {
    ParsedMutationQuery {
        patterns: Vec::new(),
        predicate: None,
        actions: vec![action],
        tail: None,
        source: None,
    }
}

/// A lone node MERGE's `ON CREATE SET` / `ON MATCH SET`, plus the `SET`s
/// after it, which apply either way (Neo4j's MERGE … SET): what is written
/// when the node is created, and what when it existed. Never part of what
/// the MERGE matches. Literal properties and labels of the merged node.
fn merge_conditional(
    merge_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    binding: Option<&str>,
    sets: Vec<RowMutationAction>,
) -> Result<(VertexMetadata, VertexMetadata)> {
    let (mut on_create, mut on_match) = (VertexMetadata::default(), VertexMetadata::default());
    let targets = |set: &RowMutationAction| match set {
        RowMutationAction::SetProperty { binding: b, .. }
        | RowMutationAction::SetLabels { binding: b, .. } => Some(b.as_str()) == binding,
        _ => false,
    };
    for set in sets {
        if !targets(&set) {
            return unsupported(
                "SET after MERGE can target only the merged node and set literals in Query engine",
            );
        }
        fold_set(&mut on_create, set.clone())?;
        fold_set(&mut on_match, set)?;
    }
    unsafe {
        for index in 0..sys::cypher_ast_merge_nactions(merge_clause) {
            let merge_action = checked_node(sys::cypher_ast_merge_get_action(merge_clause, index))?;
            let (target, items) = if is_instance(merge_action, sys::CYPHER_AST_ON_CREATE) {
                let items = (0..sys::cypher_ast_on_create_nitems(merge_action))
                    .map(|i| checked_node(sys::cypher_ast_on_create_get_item(merge_action, i)))
                    .collect::<Result<Vec<_>>>()?;
                (&mut on_create, items)
            } else {
                let items = (0..sys::cypher_ast_on_match_nitems(merge_action))
                    .map(|i| checked_node(sys::cypher_ast_on_match_get_item(merge_action, i)))
                    .collect::<Result<Vec<_>>>()?;
                (&mut on_match, items)
            };
            for set in lower_set_items(&items, parameters)? {
                if !targets(&set) {
                    return unsupported(
                        "MERGE ON CREATE/ON MATCH sets literal properties and labels of the merged node in Query engine",
                    );
                }
                fold_set(target, set)?;
            }
        }
    }
    Ok((on_create, on_match))
}

/// One literal `SET` item into `metadata`.
fn fold_set(metadata: &mut VertexMetadata, set: RowMutationAction) -> Result<()> {
    match set {
        RowMutationAction::SetProperty {
            property, value, ..
        } => {
            if property == "id" {
                return unsupported("SET cannot change the id property MERGE matched on");
            }
            metadata.properties.insert(property, value);
        }
        RowMutationAction::SetLabels { labels, .. } => metadata.labels.extend(labels),
        RowMutationAction::RemoveProperty { .. } => {
            return unsupported("SET to null after MERGE is not executable in Query engine")
        }
        RowMutationAction::SetPropertyExpression { .. } => {
            return unsupported("SET after MERGE takes literal values in Query engine")
        }
        _ => return unsupported("MERGE can be followed only by SET in Query engine"),
    }
    Ok(())
}

/// A CREATE-only statement the literal CREATE path refused because a value
/// is not a literal (`(b {num: a.id})`): run as a write pipeline when it can
/// be one, whose templates read the nodes written before; otherwise the
/// literal path's error stands.
fn created_reads_fallback(
    clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
    error: GraphError,
) -> Result<Option<ParsedMutationQuery>> {
    if !error.to_string().contains("property values support") {
        return Err(error);
    }
    // Only a value that reads a node: anything else the literal path
    // refused (a NaN, `{x: 0.0 / 0.0}`) stays refused.
    if !create_values_read_variables(clauses, parameters) {
        return Err(error);
    }
    match lower_write_pipeline_with(clauses, parameters, true) {
        Ok(Some(pipeline)) => Ok(Some(ParsedMutationQuery {
            patterns: Vec::new(),
            predicate: None,
            actions: vec![RowMutationAction::WritePipeline(Box::new(pipeline))],
            tail: None,
            source: None,
        })),
        _ => Err(error),
    }
}

/// Whether a property value of a node or relationship in these CREATE
/// clauses reads a variable (`{num: a.id}`).
fn create_values_read_variables(
    clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> bool {
    unsafe {
        let reads = |map: *const AstNode| {
            !map.is_null()
                && property_expressions(map, parameters).is_ok_and(|entries| {
                    entries.iter().any(|(_, expression)| {
                        let mut read = BTreeSet::new();
                        expression_metadata_reads(expression, &mut read);
                        !read.is_empty()
                    })
                })
        };
        clauses.iter().any(|&clause| {
            if !is_instance(clause, sys::CYPHER_AST_CREATE) {
                return false;
            }
            let Ok(pattern) = checked_node(sys::cypher_ast_create_get_pattern(clause)) else {
                return false;
            };
            (0..sys::cypher_ast_pattern_npaths(pattern)).any(|path_index| {
                let Ok(path) = checked_node(sys::cypher_ast_pattern_get_path(pattern, path_index))
                else {
                    return false;
                };
                (0..sys::cypher_ast_pattern_path_nelements(path)).any(|element| {
                    let Ok(element) =
                        checked_node(sys::cypher_ast_pattern_path_get_element(path, element))
                    else {
                        return false;
                    };
                    if is_instance(element, sys::CYPHER_AST_NODE_PATTERN) {
                        reads(sys::cypher_ast_node_pattern_get_properties(element))
                    } else {
                        reads(sys::cypher_ast_rel_pattern_get_properties(element))
                    }
                })
            })
        })
    }
}

fn lower_create_mutations(
    create_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<ParsedMutationQuery> {
    Ok(patternless(RowMutationAction::CreateGraph(
        lower_create_graph(create_clause, parameters)?,
    )))
}

/// The write pipeline of a statement, or `None` when it is not one: leading
/// UNWINDs, then CREATEs, then reads ending in RETURN. A statement of CREATEs
/// alone is a plain `CreateGraph`; one without a CREATE is not a pipeline.
fn lower_write_pipeline(
    clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<WritePipeline>> {
    lower_write_pipeline_with(clauses, parameters, false)
}

/// `lower_write_pipeline`; `creates_only` also takes a statement of CREATEs
/// alone, which the literal CREATE path otherwise runs (used only when that
/// path refuses one: `CREATE (a {id: 0}), (b {num: a.id})`).
fn lower_write_pipeline_with(
    clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
    creates_only: bool,
) -> Result<Option<WritePipeline>> {
    unsafe {
        let mut index = 0;
        let mut unwinds = Vec::new();
        while index < clauses.len() && is_instance(clauses[index], sys::CYPHER_AST_UNWIND) {
            let unwind = clauses[index];
            unwinds.push((
                lower_row_expression(
                    checked_node(sys::cypher_ast_unwind_get_expression(unwind))?,
                    parameters,
                )?,
                identifier_name(checked_node(sys::cypher_ast_unwind_get_alias(unwind))?)?,
            ));
            index += 1;
        }
        let creates_start = index;
        while index < clauses.len()
            && (is_instance(clauses[index], sys::CYPHER_AST_CREATE)
                || is_instance(clauses[index], sys::CYPHER_AST_MERGE)
                || (index > creates_start && is_instance(clauses[index], sys::CYPHER_AST_SET)))
        {
            index += 1;
        }
        if index == creates_start {
            return Ok(None);
        }
        if !creates_only
            && unwinds.is_empty()
            && index == clauses.len()
            && clauses[creates_start..index]
                .iter()
                .all(|clause| is_instance(*clause, sys::CYPHER_AST_CREATE))
        {
            return Ok(None);
        }
        let mut pipeline = WritePipeline {
            overwritten_properties: 0,
            unwinds,
            nodes: Vec::new(),
            edges: Vec::new(),
            tail: None,
            source: None,
            bound: BTreeSet::new(),
        };
        let mut by_binding = BTreeMap::<String, usize>::new();
        for clause in &clauses[creates_start..index] {
            // `SET` on a node this pipeline writes is part of what it writes
            // (`MERGE (n {id: row.id}) SET n:Bulk, n.v = row.v`).
            if is_instance(*clause, sys::CYPHER_AST_SET) {
                if !fold_pipeline_set(*clause, parameters, &mut pipeline, &by_binding)? {
                    return Ok(None);
                }
                continue;
            }
            if is_instance(*clause, sys::CYPHER_AST_MERGE) {
                let actions = (0..sys::cypher_ast_merge_nactions(*clause))
                    .map(|i| checked_node(sys::cypher_ast_merge_get_action(*clause, i)))
                    .collect::<Result<Vec<_>>>()?;
                let path = checked_node(sys::cypher_ast_merge_get_pattern_path(*clause))?;
                // A lone node merged without an id is matched by its pattern,
                // per row: the general write path does that, not the template.
                // So is one merged by an `id` that is an ordinary property (the
                // cell's ids are shared): it can match several nodes, and the
                // general path gives one row per match; only a pinned id names
                // at most one vertex.
                if sys::cypher_ast_pattern_path_nelements(path) == 1 {
                    let node = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
                    let map = sys::cypher_ast_node_pattern_get_properties(node);
                    let has_id = !map.is_null()
                        && is_instance(map, sys::CYPHER_AST_MAP)
                        && (0..sys::cypher_ast_map_nentries(map)).any(|idx| {
                            checked_node(sys::cypher_ast_map_get_key(map, idx))
                                .and_then(prop_name)
                                .is_ok_and(|key| key == "id")
                        });
                    let shared_template = SHARED_ID_MERGE_TEMPLATE
                        .try_with(|allowed| *allowed)
                        .unwrap_or(false);
                    if !has_id || !(integer_ids_pinned() || shared_template) {
                        return Ok(None);
                    }
                }
                add_template_path(path, true, parameters, &mut pipeline, &mut by_binding)?;
                for action in actions {
                    if !add_template_merge_action(action, parameters, &mut pipeline, &by_binding)? {
                        return Ok(None);
                    }
                }
                continue;
            }
            if sys::cypher_ast_create_is_unique(*clause) {
                return unsupported("CREATE UNIQUE is not executable in Query engine");
            }
            let pattern = checked_node(sys::cypher_ast_create_get_pattern(*clause))?;
            for path_index in 0..sys::cypher_ast_pattern_npaths(pattern) {
                let path = checked_node(sys::cypher_ast_pattern_get_path(pattern, path_index))?;
                let (nodes_before, edges_before) = (pipeline.nodes.len(), pipeline.edges.len());
                add_template_path(path, false, parameters, &mut pipeline, &mut by_binding)?;
                inline_earlier_created_reads(
                    &mut pipeline,
                    &by_binding,
                    nodes_before,
                    edges_before,
                );
            }
        }
        if index < clauses.len() {
            pipeline.tail = Some(Box::new(lower_tail_clauses(
                &clauses[..index],
                &clauses[index..],
                parameters,
            )?));
        }
        Ok(Some(pipeline))
    }
}

/// A `MERGE`'s `ON CREATE SET …` / `ON MATCH SET …` on its template nodes:
/// property values (evaluated per row) and labels.
/// Folds a MERGE's `ON CREATE` / `ON MATCH` into the node templates; `false`
/// when a value reads a node the pipeline writes (`ON MATCH SET n.c = n.c +
/// 1`): the template evaluates values before the MERGE has matched, so the
/// general path runs the statement instead (it read "metadata for bound
/// variable n was not hydrated"), as `fold_pipeline_set` does for a SET.
fn add_template_merge_action(
    action: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    pipeline: &mut WritePipeline,
    by_binding: &BTreeMap<String, usize>,
) -> Result<bool> {
    let written: BTreeSet<String> = by_binding
        .iter()
        .filter(|(_, slot)| !pipeline.nodes[**slot].bound)
        .map(|(binding, _)| binding.clone())
        .collect();
    unsafe {
        let on_create = is_instance(action, sys::CYPHER_AST_ON_CREATE);
        let items = if on_create {
            (0..sys::cypher_ast_on_create_nitems(action))
                .map(|i| checked_node(sys::cypher_ast_on_create_get_item(action, i)))
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..sys::cypher_ast_on_match_nitems(action))
                .map(|i| checked_node(sys::cypher_ast_on_match_get_item(action, i)))
                .collect::<Result<Vec<_>>>()?
        };
        for set in set_items_in_order(lower_set_items(&items, parameters)?) {
            let (binding, update) = match set {
                RowMutationAction::SetProperty {
                    binding,
                    property,
                    value,
                } => (binding, Ok((property, RowExpression::Literal(value)))),
                RowMutationAction::SetPropertyExpression {
                    binding,
                    property,
                    expression,
                } => {
                    let mut read = BTreeSet::new();
                    expression_metadata_reads(&expression, &mut read);
                    if written
                        .iter()
                        .any(|node| read.contains(node) || read.contains(&id_read(node)))
                    {
                        return Ok(false);
                    }
                    (binding, Ok((property, expression)))
                }
                RowMutationAction::SetLabels { binding, labels } => (binding, Err(labels)),
                _ => return unsupported(
                    "ON CREATE / ON MATCH inside UNWIND sets properties and labels in Query engine",
                ),
            };
            let Some(&slot) = by_binding.get(&binding) else {
                return unsupported(format!(
                    "ON CREATE / ON MATCH inside UNWIND sets a merged node, not `{binding}`"
                ));
            };
            let node = &mut pipeline.nodes[slot];
            let target = if on_create {
                &mut node.on_create
            } else {
                &mut node.on_match
            };
            match update {
                Ok((property, expression)) => {
                    target
                        .properties
                        .retain(|(existing, _)| *existing != property);
                    target.properties.push((property, expression));
                }
                Err(labels) => target.labels.extend(labels),
            }
        }
        Ok(true)
    }
}

/// `MATCH … CREATE …` where the CREATE writes new nodes: a write pipeline run
/// once per row the reads produce, each CREATE path instantiated per row
/// (its bound variables the row's vertices), all in one transaction, then
/// any `WITH` / `RETURN` after. `None` when the clauses after the reads are
/// not CREATEs followed by reads only.
fn lower_sourced_create_pipeline(
    reads: &[*const AstNode],
    rest: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<WritePipeline>> {
    unsafe {
        let creates = rest
            .iter()
            .take_while(|clause| is_instance(**clause, sys::CYPHER_AST_CREATE))
            .count();
        let sets = rest[creates..]
            .iter()
            .take_while(|clause| is_instance(**clause, sys::CYPHER_AST_SET))
            .count();
        let after = &rest[creates + sets..];
        if after.iter().any(|clause| {
            [
                sys::CYPHER_AST_CREATE,
                sys::CYPHER_AST_MERGE,
                sys::CYPHER_AST_SET,
                sys::CYPHER_AST_DELETE,
                sys::CYPHER_AST_REMOVE,
            ]
            .into_iter()
            .any(|kind| is_instance(*clause, kind))
        }) {
            return Ok(None);
        }
        let bound = variable_scope(reads)?
            .into_iter()
            .filter(|(_, kind)| *kind == VariableKind::Node)
            .map(|(name, _)| name)
            .collect();
        let mut pipeline = WritePipeline {
            overwritten_properties: 0,
            unwinds: Vec::new(),
            nodes: Vec::new(),
            edges: Vec::new(),
            tail: None,
            source: Some(Box::new(lower_read_source(reads, parameters)?)),
            bound,
        };
        let mut by_binding = BTreeMap::<String, usize>::new();
        for clause in &rest[..creates] {
            if sys::cypher_ast_create_is_unique(*clause) {
                return unsupported("CREATE UNIQUE is not executable in Query engine");
            }
            let pattern = checked_node(sys::cypher_ast_create_get_pattern(*clause))?;
            for path_index in 0..sys::cypher_ast_pattern_npaths(pattern) {
                let path = checked_node(sys::cypher_ast_pattern_get_path(pattern, path_index))?;
                let (nodes_before, edges_before) = (pipeline.nodes.len(), pipeline.edges.len());
                add_template_path(path, false, parameters, &mut pipeline, &mut by_binding)?;
                inline_earlier_created_reads(
                    &mut pipeline,
                    &by_binding,
                    nodes_before,
                    edges_before,
                );
            }
        }
        for clause in &rest[creates..creates + sets] {
            if !fold_pipeline_set(*clause, parameters, &mut pipeline, &by_binding)? {
                return Ok(None);
            }
        }
        if !after.is_empty() {
            let before: Vec<*const AstNode> = reads
                .iter()
                .chain(&rest[..creates + sets])
                .copied()
                .collect();
            pipeline.tail = Some(Box::new(lower_tail_clauses(&before, after, parameters)?));
        }
        Ok(Some(pipeline))
    }
}

/// Folds a `SET` that follows a pipeline's CREATE or MERGE into the nodes it
/// writes: setting a property or label of a node as it is created is creating
/// it with them. Only the pipeline's own nodes qualify — not a matched one
/// (`bound`), which is written as it is — and a computed value may not read a
/// node the pipeline creates, which does not exist when values are evaluated.
/// Folds a SET into the pipeline's node templates; `false` when it reads a
/// node the pipeline writes (`MERGE (n {id: i}) SET n.c = coalesce(n.c, 0) + 1`),
/// which a template cannot evaluate before the write: the general path runs
/// the statement instead.
/// `CREATE (a {id: 0}), (b {num: a.id})`: a value of a node or relationship
/// just added reading a node the CREATE wrote before it becomes that node's
/// template value (`substitute_created_reads`), as Neo4j reads it. Only
/// nodes of earlier paths: Neo4j refuses a reference to a node of the same
/// path (`CREATE (a)-[:R]->(b {w: a.v})`, a SyntaxError), so such a value is
/// left as it was, and fails when it runs.
fn inline_earlier_created_reads(
    pipeline: &mut WritePipeline,
    by_binding: &BTreeMap<String, usize>,
    nodes_before: usize,
    edges_before: usize,
) {
    let earlier = |limit: usize| -> BTreeMap<String, usize> {
        by_binding
            .iter()
            .filter(|(_, &slot)| slot < limit)
            .map(|(binding, &slot)| (binding.clone(), slot))
            .collect()
    };
    let visible = earlier(nodes_before);
    for slot in nodes_before..pipeline.nodes.len() {
        let mut properties = pipeline.nodes[slot].properties.clone();
        for (_, expression) in &mut properties {
            let mut substituted = expression.clone();
            if substitute_created_reads(&mut substituted, pipeline, &visible) {
                *expression = substituted;
            }
        }
        pipeline.nodes[slot].properties = properties;
    }
    for edge in edges_before..pipeline.edges.len() {
        let mut properties = pipeline.edges[edge].properties.clone();
        for (_, expression) in &mut properties {
            let mut substituted = expression.clone();
            if substitute_created_reads(&mut substituted, pipeline, &visible) {
                *expression = substituted;
            }
        }
        pipeline.edges[edge].properties = properties;
    }
}

/// Replaces each `n.p` of a node the pipeline creates (not a merged one,
/// whose value depends on the branch) by its template's value for `p`, null
/// when it has none. `false` when the expression reads such a node any other
/// way (`n`, `id(n)`, `keys(n)`) or has a form this does not walk (CASE, a
/// comprehension, a subquery): the general path decides then, as before.
fn substitute_created_reads(
    expression: &mut RowExpression,
    pipeline: &WritePipeline,
    by_binding: &BTreeMap<String, usize>,
) -> bool {
    let created = |binding: &str| {
        by_binding
            .get(binding)
            .map(|&slot| &pipeline.nodes[slot])
            .filter(|node| !node.bound)
    };
    let reads_created = |expression: &RowExpression| {
        let mut read = BTreeSet::new();
        expression_metadata_reads(expression, &mut read);
        by_binding.keys().any(|binding| {
            created(binding).is_some()
                && (read.contains(binding) || read.contains(&id_read(binding)))
        })
    };
    if !reads_created(expression) {
        return true;
    }
    let template_value = |node: &TemplateNode, property: &str| {
        node.properties
            .iter()
            .rev()
            .find(|(name, _)| name == property)
            .map_or_else(null_expression, |(_, value)| value.clone())
    };
    match expression {
        RowExpression::Property { binding, property } => match created(binding) {
            Some(node) if !node.merge => {
                *expression = template_value(node, property);
                true
            }
            _ => false,
        },
        // `n.id`, lowered as the node's id: a created node's `id` is the
        // template's (null when it has none, as for any node without one).
        RowExpression::NodeId { binding } => match created(binding) {
            Some(node) if !node.merge => {
                *expression = template_value(node, "id");
                true
            }
            _ => false,
        },
        RowExpression::Function { arguments, .. } | RowExpression::List(arguments) => arguments
            .iter_mut()
            .all(|argument| substitute_created_reads(argument, pipeline, by_binding)),
        RowExpression::Arithmetic { left, right, .. } => {
            substitute_created_reads(left, pipeline, by_binding)
                && substitute_created_reads(right, pipeline, by_binding)
        }
        RowExpression::Map(entries) => entries
            .iter_mut()
            .all(|(_, value)| substitute_created_reads(value, pipeline, by_binding)),
        _ => false,
    }
}

fn fold_pipeline_set(
    clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    pipeline: &mut WritePipeline,
    by_binding: &BTreeMap<String, usize>,
) -> Result<bool> {
    let created: BTreeSet<String> = by_binding
        .iter()
        .filter(|(_, slot)| !pipeline.nodes[**slot].bound)
        .map(|(binding, _)| binding.clone())
        .collect();
    // Each SET run reads the templates as they were before it (Neo4j's
    // rule); a read of a node created here becomes that template's own value
    // (`CREATE (a {xs: [1]}) SET a.xs = a.xs + [2]`).
    let mut sets = Vec::new();
    for group in lower_set_actions(clause, parameters)? {
        let items = match group {
            RowMutationAction::SetRun(items) => items,
            single => vec![single],
        };
        let mut resolved = Vec::with_capacity(items.len());
        for item in items {
            resolved.push(match item {
                RowMutationAction::SetPropertyExpression {
                    binding,
                    property,
                    mut expression,
                } => {
                    if !substitute_created_reads(&mut expression, pipeline, by_binding) {
                        return Ok(false);
                    }
                    RowMutationAction::SetPropertyExpression {
                        binding,
                        property,
                        expression,
                    }
                }
                item => item,
            });
        }
        sets.push(resolved);
    }
    for set in sets.into_iter().flatten() {
        let (binding, update) = match set {
            RowMutationAction::SetProperty {
                binding,
                property,
                value,
            } => (binding, Ok((property, RowExpression::Literal(value)))),
            RowMutationAction::SetPropertyExpression {
                binding,
                property,
                expression,
            } => {
                let mut read = BTreeSet::new();
                expression_metadata_reads(&expression, &mut read);
                if created
                    .iter()
                    .any(|node| read.contains(node) || read.contains(&id_read(node)))
                {
                    return Ok(false);
                }
                (binding, Ok((property, expression)))
            }
            RowMutationAction::SetLabels { binding, labels } => (binding, Err(labels)),
            _ => return unsupported(
                "SET in a write pipeline sets properties and labels of its nodes in Query engine",
            ),
        };
        let Some(&slot) = by_binding.get(&binding) else {
            // A relationship the pipeline creates (`CREATE (a)-[r:R]->(b)
            // SET r.w = 1`): its template's properties, as for a node.
            let edge = pipeline
                .edges
                .iter_mut()
                .find(|edge| !edge.merge && edge.binding.as_deref() == Some(binding.as_str()));
            let (Some(edge), Ok((property, expression))) = (edge, &update) else {
                return unsupported(format!(
                    "SET in a write pipeline needs a node or relationship it writes, not `{binding}`"
                ));
            };
            let before = edge.properties.len();
            edge.properties.retain(|(existing, _)| existing != property);
            if edge.properties.len() < before {
                pipeline.overwritten_properties += 1;
            }
            edge.properties.push((property.clone(), expression.clone()));
            continue;
        };
        let node = &mut pipeline.nodes[slot];
        if node.bound {
            return unsupported(format!(
                "SET after CREATE on the matched node `{binding}` is not executable in Query engine; set it in its own statement"
            ));
        }
        let apply = |properties: &mut Vec<(String, RowExpression)>,
                     labels: &mut BTreeSet<String>|
         -> bool {
            match &update {
                Ok((property, expression)) => {
                    let before = properties.len();
                    properties.retain(|(existing, _)| existing != property);
                    let replaced = properties.len() < before;
                    properties.push((property.clone(), expression.clone()));
                    replaced
                }
                Err(new_labels) => {
                    labels.extend(new_labels.iter().cloned());
                    false
                }
            }
        };
        // On a merged node a SET applies whether the MERGE created or matched
        // it, and is never part of what it matches.
        if node.merge {
            apply(&mut node.on_create.properties, &mut node.on_create.labels);
            apply(&mut node.on_match.properties, &mut node.on_match.labels);
        } else if apply(&mut node.properties, &mut node.labels) {
            pipeline.overwritten_properties += 1;
        }
    }
    Ok(true)
}

/// One CREATE or MERGE path's nodes and relationships, as templates. A
/// merged node is an upsert by its `id`, so it needs one unless an earlier
/// clause bound it; a merged relationship is written only if none exists.
fn add_template_path(
    path: *const AstNode,
    merge: bool,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    pipeline: &mut WritePipeline,
    by_binding: &mut BTreeMap<String, usize>,
) -> Result<()> {
    unsafe {
        if is_instance(path, sys::CYPHER_AST_NAMED_PATH) {
            return unsupported("a named path in CREATE is not executable in Query engine");
        }
        let elements = sys::cypher_ast_pattern_path_nelements(path);
        let mut previous: Option<usize> = None;
        // Each node slot of the path and whether the path introduces it.
        let mut introduced = Vec::<(usize, bool)>::new();
        for element in (0..elements).step_by(2) {
            let node = checked_node(sys::cypher_ast_pattern_path_get_element(path, element))?;
            let bound =
                node_identifier(node)?.is_some_and(|binding| by_binding.contains_key(&binding));
            let current = template_node(node, merge, parameters, pipeline, by_binding)?;
            introduced.push((current, !bound));
            if merge
                && !bound
                && !pipeline.nodes[current]
                    .properties
                    .iter()
                    .any(|(property, _)| property == "id")
            {
                return unsupported("MERGE of a node requires an id in Query engine");
            }
            if let Some(previous) = previous {
                let rel =
                    checked_node(sys::cypher_ast_pattern_path_get_element(path, element - 1))?;
                if !sys::cypher_ast_rel_pattern_get_varlength(rel).is_null()
                    || sys::cypher_ast_rel_pattern_nreltypes(rel) != 1
                {
                    return unsupported(
                        "a relationship in CREATE needs exactly one type and one hop",
                    );
                }
                let edge_type = reltype_name(checked_node(
                    sys::cypher_ast_rel_pattern_get_reltype(rel, 0),
                )?)?;
                validate_component("edge_type", &edge_type)?;
                let (src, dst) = match sys::cypher_ast_rel_pattern_get_direction(rel) {
                    sys::cypher_rel_direction::CYPHER_REL_OUTBOUND => (previous, current),
                    sys::cypher_rel_direction::CYPHER_REL_INBOUND => (current, previous),
                    _ => return unsupported("a relationship in CREATE must have a direction"),
                };
                let raw = sys::cypher_ast_rel_pattern_get_properties(rel);
                let introduces = |slot: usize| {
                    introduced
                        .iter()
                        .any(|(node, introduces)| *node == slot && *introduces)
                };
                pipeline.edges.push(TemplateEdge {
                    binding: rel_identifier(rel)?,
                    edge_type,
                    src,
                    dst,
                    properties: property_expressions(raw, parameters)?,
                    merge,
                    introduced: [introduces(src), introduces(dst)],
                });
            }
            previous = Some(current);
        }
        Ok(())
    }
}

fn template_node(
    node: *const AstNode,
    merge: bool,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    pipeline: &mut WritePipeline,
    by_binding: &mut BTreeMap<String, usize>,
) -> Result<usize> {
    unsafe {
        let binding = node_identifier(node)?;
        let mut labels = BTreeSet::new();
        for idx in 0..sys::cypher_ast_node_pattern_nlabels(node) {
            let label = label_name(checked_node(sys::cypher_ast_node_pattern_get_label(
                node, idx,
            ))?)?;
            validate_component("label", &label)?;
            labels.insert(label);
        }
        let properties = property_expressions(
            sys::cypher_ast_node_pattern_get_properties(node),
            parameters,
        )?;
        if let Some(slot) = binding.as_ref().and_then(|b| by_binding.get(b)) {
            if !labels.is_empty() || !properties.is_empty() {
                return unsupported(format!(
                    "variable `{}` is already declared in this CREATE; it cannot add labels or properties",
                    binding.unwrap_or_default()
                ));
            }
            return Ok(*slot);
        }
        let bound = binding.as_ref().is_some_and(|b| pipeline.bound.contains(b));
        if bound && (!labels.is_empty() || !properties.is_empty()) {
            return unsupported(format!(
                "variable `{}` is already bound; CREATE cannot add labels or properties to it",
                binding.unwrap_or_default()
            ));
        }
        pipeline.nodes.push(TemplateNode {
            binding: binding.clone(),
            labels,
            properties,
            on_create: TemplateSet::default(),
            on_match: TemplateSet::default(),
            bound,
            merge,
        });
        let slot = pipeline.nodes.len() - 1;
        if let Some(binding) = binding {
            by_binding.insert(binding, slot);
        }
        Ok(slot)
    }
}

/// A pattern's `{k: expr, …}` as expressions, evaluated per row; a parameter
/// map is its entries as literals.
fn property_expressions(
    properties: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Vec<(String, RowExpression)>> {
    unsafe {
        if properties.is_null() {
            return Ok(Vec::new());
        }
        if is_instance(properties, sys::CYPHER_AST_PARAMETER) {
            let entries = map_parameter_entries(properties, parameters)?;
            for (key, _) in &entries {
                validate_component("property", key)?;
            }
            return Ok(entries);
        }
        ensure_instance(properties, sys::CYPHER_AST_MAP, "property map")?;
        let mut out = Vec::new();
        for idx in 0..sys::cypher_ast_map_nentries(properties) {
            let key = prop_name(checked_node(sys::cypher_ast_map_get_key(properties, idx))?)?;
            validate_component("property", &key)?;
            if out.iter().any(|(existing, _)| *existing == key) {
                return unsupported("duplicate property in map");
            }
            let value = checked_node(sys::cypher_ast_map_get_value(properties, idx))?;
            out.push((key, lower_row_expression(value, parameters)?));
        }
        Ok(out)
    }
}

/// A general `CREATE`: every node pattern without an integer `id` is a new
/// node, a variable names the same node wherever it appears in the clause,
/// and each path's relationships connect consecutive nodes.
fn lower_create_graph(
    create_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<CreateGraphPlan> {
    lower_create_graph_clauses(&[create_clause], parameters)
}

/// Consecutive `CREATE` clauses (`CREATE (a), (b) CREATE (a)-[:T]->(b)`) as
/// one plan: a variable declared by an earlier clause names the same node in
/// a later one, and the whole statement commits at once.
fn lower_create_graph_clauses(
    create_clauses: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<CreateGraphPlan> {
    let mut plan = CreateGraphPlan::default();
    let mut by_binding = BTreeMap::<String, usize>::new();
    for create_clause in create_clauses {
        lower_create_graph_clause(*create_clause, parameters, &mut plan, &mut by_binding)?;
    }
    plan.bindings = by_binding;
    Ok(plan)
}

fn lower_create_graph_clause(
    create_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    plan: &mut CreateGraphPlan,
    by_binding: &mut BTreeMap<String, usize>,
) -> Result<()> {
    unsafe {
        if sys::cypher_ast_create_is_unique(create_clause) {
            return unsupported("CREATE UNIQUE is not executable in Query engine");
        }
        let pattern = checked_node(sys::cypher_ast_create_get_pattern(create_clause))?;
        for index in 0..sys::cypher_ast_pattern_npaths(pattern) {
            let path = checked_node(sys::cypher_ast_pattern_get_path(pattern, index))?;
            if is_instance(path, sys::CYPHER_AST_NAMED_PATH) {
                return unsupported("a named path in CREATE is not executable in Query engine");
            }
            ensure_instance(path, sys::CYPHER_AST_PATTERN_PATH, "pattern path")?;
            let elements = sys::cypher_ast_pattern_path_nelements(path);
            let mut previous: Option<usize> = None;
            for element in (0..elements).step_by(2) {
                let node = checked_node(sys::cypher_ast_pattern_path_get_element(path, element))?;
                let current = create_graph_node(node, parameters, plan, by_binding)?;
                if let Some(previous) = previous {
                    let rel =
                        checked_node(sys::cypher_ast_pattern_path_get_element(path, element - 1))?;
                    ensure_instance(rel, sys::CYPHER_AST_REL_PATTERN, "relationship pattern")?;
                    if !sys::cypher_ast_rel_pattern_get_varlength(rel).is_null() {
                        return unsupported(
                            "CREATE does not support variable-length relationships in Query engine",
                        );
                    }
                    if sys::cypher_ast_rel_pattern_nreltypes(rel) != 1 {
                        return unsupported("a relationship in CREATE must have exactly one type");
                    }
                    let edge_type = reltype_name(checked_node(
                        sys::cypher_ast_rel_pattern_get_reltype(rel, 0),
                    )?)?;
                    validate_component("edge_type", &edge_type)?;
                    let metadata = EdgeMetadata {
                        properties: relationship_properties(rel, parameters, None, true)?,
                    };
                    let (src, dst) = match sys::cypher_ast_rel_pattern_get_direction(rel) {
                        sys::cypher_rel_direction::CYPHER_REL_OUTBOUND => (previous, current),
                        sys::cypher_rel_direction::CYPHER_REL_INBOUND => (current, previous),
                        _ => return unsupported("a relationship in CREATE must have a direction"),
                    };
                    plan.edges.push(CreateGraphEdge {
                        binding: rel_identifier(rel)?,
                        edge_type,
                        src,
                        dst,
                        set: EdgeMetadata::default(),
                        metadata,
                        merge: false,
                        introduced: [true, true],
                    });
                }
                previous = Some(current);
            }
        }
        Ok(())
    }
}

/// The `nodes` slot a `CREATE` pattern names: a variable already declared in
/// the clause, or a new node (an integer `id` stays in its metadata, where
/// the writer turns it into the vertex's identity if no node holds it).
fn create_graph_node(
    node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    plan: &mut CreateGraphPlan,
    by_binding: &mut BTreeMap<String, usize>,
) -> Result<usize> {
    unsafe {
        ensure_instance(node, sys::CYPHER_AST_NODE_PATTERN, "node pattern")?;
        let binding = node_identifier(node)?;
        let mut labels = BTreeSet::new();
        for idx in 0..sys::cypher_ast_node_pattern_nlabels(node) {
            let label = label_name(checked_node(sys::cypher_ast_node_pattern_get_label(
                node, idx,
            ))?)?;
            validate_component("label", &label)?;
            labels.insert(label);
        }
        let raw = sys::cypher_ast_node_pattern_get_properties(node);
        let properties = if raw.is_null() {
            BTreeMap::new()
        } else {
            row_node_properties(raw, parameters)?
        };
        if let Some(slot) = binding.as_ref().and_then(|b| by_binding.get(b)) {
            if !labels.is_empty() || !properties.is_empty() {
                return unsupported(format!(
                    "variable `{}` is already declared in this CREATE; it cannot add labels or properties",
                    binding.unwrap_or_default()
                ));
            }
            return Ok(*slot);
        }
        plan.nodes
            .push((CreateNodeRef::New, VertexMetadata { labels, properties }));
        let slot = plan.nodes.len() - 1;
        if let Some(binding) = binding {
            by_binding.insert(binding, slot);
        }
        Ok(slot)
    }
}

/// `RETURN 1 AS x`: every projection a literal or parameter. `None` when one is
/// not, leaving the statement to the row engine and its error.
fn lower_constant_return(
    clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<CatalogQuery>> {
    unsafe {
        if sys::cypher_ast_return_is_distinct(clause)
            || sys::cypher_ast_return_has_include_existing(clause)
            || !sys::cypher_ast_return_get_order_by(clause).is_null()
            || !sys::cypher_ast_return_get_skip(clause).is_null()
            || !sys::cypher_ast_return_get_limit(clause).is_null()
        {
            return Ok(None);
        }
        let mut columns = Vec::new();
        let mut values = Vec::new();
        for idx in 0..sys::cypher_ast_return_nprojections(clause) {
            let projection = checked_node(sys::cypher_ast_return_get_projection(clause, idx))?;
            let expression = checked_node(sys::cypher_ast_projection_get_expression(projection))?;
            let (value, name) = if is_instance(expression, sys::CYPHER_AST_NULL) {
                (QueryValue::Null, "null".to_string())
            } else {
                let Ok(value) = scalar_property_value(expression, parameters) else {
                    return Ok(None);
                };
                let name = row_expression_name(&RowExpression::Literal(value.clone()));
                (QueryValue::Property(value), name)
            };
            columns.push(QueryColumn::new(projection_column_name(projection, name)?));
            values.push(value);
        }
        Ok(Some(CatalogQuery::Constant {
            columns,
            row: QueryRow::new(values),
        }))
    }
}

/// `CALL db.labels()`, `db.relationshipTypes()`, `db.propertyKeys()` or
/// `dbms.components()`, optionally `YIELD`ing some of their columns.
fn lower_catalog_call(clause: *const AstNode) -> Result<Option<CatalogQuery>> {
    let Some((procedure, bindings)) = catalog_call_bindings(clause)? else {
        return Ok(None);
    };
    // A renamed column is bound by `CatalogPipeline`.
    if bindings.iter().any(|(column, name)| column != name) {
        return Ok(None);
    }
    Ok(Some(CatalogQuery::Procedure {
        procedure,
        yielded: bindings.into_iter().map(|(column, _)| column).collect(),
    }))
}

/// Each column a catalog `CALL` yields and the name it is bound to.
type CatalogBindings = Vec<(String, String)>;

/// A catalog `CALL`'s procedure and each column it yields with the name it
/// is bound to (every column, bound to its own name, without `YIELD`).
fn catalog_call_bindings(
    clause: *const AstNode,
) -> Result<Option<(CatalogProcedure, CatalogBindings)>> {
    unsafe {
        let name = c_string(sys::cypher_ast_proc_name_get_value(checked_node(
            sys::cypher_ast_call_get_proc_name(clause),
        )?));
        let procedure = match name.to_ascii_lowercase().as_str() {
            "db.labels" => CatalogProcedure::Labels,
            "db.relationshiptypes" => CatalogProcedure::RelationshipTypes,
            "db.propertykeys" => CatalogProcedure::PropertyKeys,
            "dbms.components" => CatalogProcedure::Components,
            "hydradb.showindexes" => CatalogProcedure::ShowIndexes,
            "hydradb.showconstraints" => CatalogProcedure::ShowConstraints,
            _ => return Ok(None),
        };
        if sys::cypher_ast_call_narguments(clause) != 0 {
            return unsupported(format!("{name}() takes no arguments"));
        }
        let available = procedure.columns();
        let mut bindings = Vec::new();
        for idx in 0..sys::cypher_ast_call_nprojections(clause) {
            let projection = checked_node(sys::cypher_ast_call_get_projection(clause, idx))?;
            let column = identifier_name(checked_node(
                sys::cypher_ast_projection_get_expression(projection),
            )?)?;
            if !available.contains(&column.as_str()) {
                return unsupported(format!(
                    "{name}() yields {}, not {column}",
                    available.join(", ")
                ));
            }
            let alias = sys::cypher_ast_projection_get_alias(projection);
            let bound = if alias.is_null() {
                column.clone()
            } else {
                identifier_name(alias)?
            };
            bindings.push((column, bound));
        }
        if bindings.is_empty() {
            bindings = available
                .iter()
                .map(|column| (column.to_string(), column.to_string()))
                .collect();
        }
        Ok(Some((procedure, bindings)))
    }
}

/// A catalog procedure whose rows feed more clauses (`CALL db.labels() YIELD
/// label AS l WHERE … RETURN …`): the procedure's rows, written as literals,
/// are unwound ahead of the rest of the statement, which the engine runs as
/// any other read.
// ponytail: the rows and the rest are read on two snapshots, as two
// statements would be; one snapshot needs the catalog as a row source.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CatalogPipeline {
    procedure: CatalogProcedure,
    /// Each yielded column and the name it is bound to.
    bindings: Vec<(String, String)>,
    /// The statement after the `CALL` clause, as parsed.
    tail: String,
}

impl CatalogPipeline {
    /// The procedure call that produces the rows `query` takes.
    pub(crate) fn source(&self) -> CatalogQuery {
        CatalogQuery::Procedure {
            procedure: self.procedure,
            yielded: self
                .bindings
                .iter()
                .map(|(column, _)| column.clone())
                .collect(),
        }
    }

    /// The statement over `rows`, the procedure's rows in `source`'s columns.
    pub(crate) fn query(&self, rows: &[QueryRow]) -> Result<String> {
        const ROW: &str = "__hydradb_catalog_row";
        let mut out = String::from("UNWIND [");
        for (index, row) in rows.iter().enumerate() {
            if index > 0 {
                out.push_str(", ");
            }
            out.push('{');
            for (position, ((column, _), value)) in
                self.bindings.iter().zip(&row.values).enumerate()
            {
                if position > 0 {
                    out.push_str(", ");
                }
                out.push_str(column);
                out.push_str(": ");
                push_catalog_literal(&mut out, value)?;
            }
            out.push('}');
        }
        out.push_str("] AS ");
        out.push_str(ROW);
        out.push_str(" WITH ");
        for (position, (column, bound)) in self.bindings.iter().enumerate() {
            if position > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("{ROW}.{column} AS `{}`", bound.replace('`', "``")));
        }
        out.push(' ');
        out.push_str(&self.tail);
        Ok(out)
    }
}

fn push_catalog_literal(out: &mut String, value: &QueryValue) -> Result<()> {
    match value {
        QueryValue::Null => out.push_str("null"),
        QueryValue::Property(VertexPropertyValue::String(text)) => out.push_str(&format!(
            "'{}'",
            text.replace('\\', "\\\\").replace('\'', "\\'")
        )),
        QueryValue::List(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                push_catalog_literal(out, item)?;
            }
            out.push(']');
        }
        QueryValue::Property(VertexPropertyValue::List(items)) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                push_catalog_literal(out, &QueryValue::Property(item.clone()))?;
            }
            out.push(']');
        }
        QueryValue::Property(VertexPropertyValue::Integer(value)) | QueryValue::Count(value) => {
            out.push_str(&value.to_string())
        }
        QueryValue::Property(VertexPropertyValue::SignedInteger(value)) => {
            out.push_str(&value.to_string())
        }
        QueryValue::Property(VertexPropertyValue::Bool(value)) | QueryValue::Bool(value) => {
            out.push_str(if *value { "true" } else { "false" })
        }
        QueryValue::Float(value) | QueryValue::Property(VertexPropertyValue::Float(value))
            if value.0.is_finite() =>
        {
            out.push_str(&format!("{:?}", value.0))
        }
        QueryValue::Map(entries) => {
            out.push('{');
            for (index, (key, value)) in entries.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("`{}`: ", key.replace('`', "``")));
                push_catalog_literal(out, value)?;
            }
            out.push('}');
        }
        other => return unsupported(format!("catalog value {other:?} cannot feed later clauses")),
    }
    Ok(())
}

/// A statement opening with a catalog procedure `CALL` that renames a column
/// or is followed by more clauses (`parse_catalog_query` answers the rest).
pub(crate) fn parse_catalog_pipeline(query: &str) -> Result<Option<CatalogPipeline>> {
    let head = query.trim_start();
    if !["CALL", "SHOW"].iter().any(|keyword| {
        head.get(..4)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(keyword))
    }) {
        return Ok(None);
    }
    with_parsed_cypher(query, ParsedCypher::catalog_pipeline)
}

/// A merged path's new end (`MergePathRows`): its variable, labels,
/// constant properties and per-row ones.
type PatternEnd = (
    String,
    BTreeSet<String>,
    BTreeMap<String, VertexPropertyValue>,
    Vec<(String, RowExpression)>,
);

/// `CREATE`/`MERGE` after `MATCH`: every path must be one relationship between
/// two already-matched variables, written bare — `(a)-[:T {p: 1}]->(b)`.
fn lower_connect_bound(
    clause: *const AstNode,
    create: bool,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Vec<RowMutationAction>> {
    let clause_name = if create { "CREATE" } else { "MERGE" };
    unsafe {
        let paths = if create {
            if sys::cypher_ast_create_is_unique(clause) {
                return unsupported("CREATE UNIQUE is not executable in Query engine");
            }
            let pattern = checked_node(sys::cypher_ast_create_get_pattern(clause))?;
            (0..sys::cypher_ast_pattern_npaths(pattern))
                .map(|index| checked_node(sys::cypher_ast_pattern_get_path(pattern, index)))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![checked_node(sys::cypher_ast_merge_get_pattern_path(
                clause,
            ))?]
        };
        let merge_actions = if create {
            None
        } else {
            lower_merge_actions(clause, parameters)?
        };
        let with_merge_actions = |mut actions: Vec<RowMutationAction>| {
            if let Some((on_create, on_match)) = merge_actions.clone() {
                actions.push(RowMutationAction::MergeActions {
                    on_create,
                    on_match,
                });
            }
            actions
        };
        // `MERGE (x:L {k: row.v})`: a lone node, merged per row.
        if let [path] = paths.as_slice() {
            if !create && sys::cypher_ast_pattern_path_nelements(*path) == 1 {
                let element = checked_node(sys::cypher_ast_pattern_path_get_element(*path, 0))?;
                let mut deferred = Vec::new();
                let node = lower_row_node_pattern_deferring(element, parameters, &mut deferred)?;
                let binding = node.binding.clone().unwrap_or_default();
                let row_properties = deferred
                    .into_iter()
                    .map(|predicate| match predicate {
                        RowPredicate::Compare {
                            left: RowExpression::Property { property, .. },
                            op: RowComparisonOp::Eq,
                            right,
                        } => Ok((property, right)),
                        _ => unsupported("MERGE node properties must be values"),
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut properties = node.properties;
                if let Some(id) = node.id {
                    properties.insert("id".to_string(), VertexPropertyValue::Integer(id));
                }
                return Ok(with_merge_actions(vec![RowMutationAction::MergeNodeRows {
                    binding,
                    labels: node.labels,
                    properties,
                    row_properties,
                }]));
            }
        }
        let mut actions = Vec::new();
        for path in paths {
            // A node with an id at one end (`(a)-[:T]->(q:Q {id: row.id})`):
            // merged by its id first, per row, then connected like a matched
            // one. The id names the node, so this is MERGE as under a
            // uniqueness constraint on `id`.
            let mut ends = [None, None];
            // An end that is a node pattern without an id: the whole path is
            // merged per row (`MergePathRows`).
            let mut pattern_ends: [Option<PatternEnd>; 2] = [None, None];
            // MERGE only: a CREATE means a new node, which a node named by
            // an id may not be (and rows may name the same one twice).
            if !create && sys::cypher_ast_pattern_path_nelements(path) == 3 {
                for (end, element) in [(0usize, 0u32), (1, 2)] {
                    let node =
                        checked_node(sys::cypher_ast_pattern_path_get_element(path, element))?;
                    let has_more = sys::cypher_ast_node_pattern_nlabels(node) > 0
                        || !sys::cypher_ast_node_pattern_get_properties(node).is_null();
                    if !has_more {
                        continue;
                    }
                    let mut deferred = Vec::new();
                    let lowered =
                        lower_row_node_pattern_deferring(node, parameters, &mut deferred)?;
                    let row_properties = deferred
                        .into_iter()
                        .map(|predicate| match predicate {
                            RowPredicate::Compare {
                                left: RowExpression::Property { property, .. },
                                op: RowComparisonOp::Eq,
                                right,
                            } => Ok((property, right)),
                            _ => {
                                unsupported(format!("{clause_name} node properties must be values"))
                            }
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let has_id = lowered.id.is_some()
                        || row_properties.iter().any(|(property, _)| property == "id");
                    if !has_id {
                        let binding = lowered
                            .binding
                            .clone()
                            .unwrap_or_else(|| format!("\0merged:{node:p}"));
                        pattern_ends[end] =
                            Some((binding, lowered.labels, lowered.properties, row_properties));
                        continue;
                    }
                    let binding = lowered
                        .binding
                        .clone()
                        .unwrap_or_else(|| format!("\0merged:{node:p}"));
                    let mut properties = lowered.properties;
                    if let Some(id) = lowered.id {
                        properties.insert("id".to_string(), VertexPropertyValue::Integer(id));
                    }
                    actions.push(RowMutationAction::MergeNodeRows {
                        binding: binding.clone(),
                        labels: lowered.labels,
                        properties,
                        row_properties,
                    });
                    ends[end] = Some(binding);
                }
            }
            let mut row_properties = Vec::new();
            let undirected = !create
                && sys::cypher_ast_pattern_path_nelements(path) == 3
                && sys::cypher_ast_rel_pattern_get_direction(checked_node(
                    sys::cypher_ast_pattern_path_get_element(path, 1),
                )?) == sys::cypher_rel_direction::CYPHER_REL_BIDIRECTIONAL;
            let edge = lower_create_edge_path_skipping(
                path,
                parameters,
                clause_name,
                Some(&mut row_properties),
                [
                    ends[0].is_some() || pattern_ends[0].is_some(),
                    ends[1].is_some() || pattern_ends[1].is_some(),
                ],
                undirected,
            )?;
            if let [Some(_), Some(_)] = &pattern_ends {
                return unsupported(format!(
                    "{clause_name} after MATCH needs one end matched or named by an id in Query engine"
                ));
            }
            if let Some(merged_end) = pattern_ends.iter().position(Option::is_some) {
                if undirected {
                    return unsupported(format!(
                        "undirected relationships are not executable in Query engine {clause_name} reaching a new node"
                    ));
                }
                if edge.hop_range.is_some() {
                    return unsupported(format!(
                        "{clause_name} does not support variable-length relationships in Query engine"
                    ));
                }
                // The other end must be a matched variable, written bare.
                let anchor_end = 1 - merged_end;
                let anchor_node = match (anchor_end, edge.reversed) {
                    (0, false) | (1, true) => &edge.src,
                    _ => &edge.dst,
                };
                let anchor = (ends[anchor_end].is_none()
                    && anchor_node.id.is_none()
                    && anchor_node.labels.is_empty()
                    && anchor_node.properties.is_empty())
                .then(|| anchor_node.binding.clone())
                .flatten();
                let Some(anchor) = anchor else {
                    return unsupported(format!(
                        "{clause_name} after MATCH reaches a new node from a matched variable in Query engine"
                    ));
                };
                // Left to right is source to target unless written `<-`.
                let anchor_is_src = (anchor_end == 0) != edge.reversed;
                let (node, labels, properties, node_row_properties) =
                    pattern_ends[merged_end].take().expect("found above");
                actions.push(RowMutationAction::MergePathRows {
                    anchor,
                    anchor_is_src,
                    edge_type: edge.edge_type.clone(),
                    relationship: edge.binding.clone(),
                    edge_properties: edge.properties.clone(),
                    edge_row_properties: row_properties,
                    node,
                    labels,
                    properties,
                    row_properties: node_row_properties,
                });
                continue;
            }
            let bare = |node: &RowNodePattern| {
                (node.id.is_none() && node.labels.is_empty() && node.properties.is_empty())
                    .then(|| node.binding.clone())
                    .flatten()
            };
            let reversed = edge.reversed;
            let (first, second) = if reversed {
                (&edge.dst, &edge.src)
            } else {
                (&edge.src, &edge.dst)
            };
            let [first_merged, second_merged] = ends;
            let (src, dst) = (
                first_merged.or_else(|| bare(first)),
                second_merged.or_else(|| bare(second)),
            );
            let (src, dst) = if reversed { (dst, src) } else { (src, dst) };
            let (Some(src), Some(dst)) = (src, dst) else {
                return unsupported(format!(
                    "{clause_name} after MATCH connects matched variables, or nodes named by an id, in Query engine; write other new nodes in their own statement"
                ));
            };
            {
                if edge.hop_range.is_some() {
                    return unsupported(format!(
                        "{clause_name} does not support variable-length relationships in Query engine"
                    ));
                }
                actions.push(RowMutationAction::ConnectBound {
                    edge_metadata: edge_metadata_from_edge_pattern(&edge),
                    edge_type: edge.edge_type,
                    src,
                    dst,
                    merge: !create,
                    undirected,
                    binding: edge.binding.clone(),
                    row_properties,
                });
            }
        }
        Ok(with_merge_actions(actions))
    }
}

/// A MERGE's `ON CREATE SET` and `ON MATCH SET` items as SET actions;
/// `None` when it has neither.
fn lower_merge_actions(
    clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<(Vec<RowMutationAction>, Vec<RowMutationAction>)>> {
    unsafe {
        if sys::cypher_ast_merge_nactions(clause) == 0 {
            return Ok(None);
        }
        let (mut on_create, mut on_match) = (Vec::new(), Vec::new());
        for index in 0..sys::cypher_ast_merge_nactions(clause) {
            let action = checked_node(sys::cypher_ast_merge_get_action(clause, index))?;
            if is_instance(action, sys::CYPHER_AST_ON_CREATE) {
                let items = (0..sys::cypher_ast_on_create_nitems(action))
                    .map(|i| checked_node(sys::cypher_ast_on_create_get_item(action, i)))
                    .collect::<Result<Vec<_>>>()?;
                on_create.extend(lower_set_items(&items, parameters)?);
            } else {
                let items = (0..sys::cypher_ast_on_match_nitems(action))
                    .map(|i| checked_node(sys::cypher_ast_on_match_get_item(action, i)))
                    .collect::<Result<Vec<_>>>()?;
                on_match.extend(lower_set_items(&items, parameters)?);
            }
        }
        Ok(Some((on_create, on_match)))
    }
}

/// The node of a one-element path such as `(n:Person {id: 7})`, or `None` for a
/// path with relationships.
fn lone_node_of_path(
    path: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<RowNodePattern>> {
    unsafe {
        ensure_instance(path, sys::CYPHER_AST_PATTERN_PATH, "pattern path")?;
        if sys::cypher_ast_pattern_path_nelements(path) != 1 {
            return Ok(None);
        }
        let node = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
        Ok(Some(lower_create_node_pattern(node, parameters)?))
    }
}

fn lower_delete_actions(
    delete_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Vec<RowMutationAction>> {
    unsafe {
        let detach = sys::cypher_ast_delete_has_detach(delete_clause);
        let expression_count = sys::cypher_ast_delete_nexpressions(delete_clause);
        if expression_count == 0 {
            return unsupported("DELETE requires at least one expression");
        }
        let mut actions = Vec::with_capacity(expression_count as usize);
        for idx in 0..expression_count {
            let expression =
                checked_node(sys::cypher_ast_delete_get_expression(delete_clause, idx))?;
            if is_instance(expression, sys::CYPHER_AST_IDENTIFIER) {
                actions.push(RowMutationAction::DeleteBinding {
                    binding: identifier_name(expression)?,
                    detach,
                });
            } else if is_instance(expression, sys::CYPHER_AST_LABELS_OPERATOR) {
                // `DELETE n:Person`: labels go with REMOVE (Neo4j: InvalidDelete).
                return Err(parse_error(
                    "DELETE cannot remove a label; use REMOVE n:Label (InvalidDelete)",
                ));
            } else {
                // `DELETE friends[0]`, `DELETE m.key`: a node, relationship or
                // path found per row. A constant is never one (`DELETE 1 + 1`).
                let expression = lower_row_expression(expression, parameters)?;
                if matches!(expression, RowExpression::Literal(_)) {
                    return unsupported(
                        "DELETE takes nodes, relationships and paths (InvalidArgumentType)",
                    );
                }
                actions.push(RowMutationAction::DeleteExpression { expression, detach });
            }
        }
        Ok(actions)
    }
}

fn lower_set_actions(
    set_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Vec<RowMutationAction>> {
    unsafe {
        let item_count = sys::cypher_ast_set_nitems(set_clause);
        if item_count == 0 {
            return unsupported("SET requires at least one item");
        }
        let items = (0..item_count)
            .map(|idx| checked_node(sys::cypher_ast_set_get_item(set_clause, idx)))
            .collect::<Result<Vec<_>>>()?;
        lower_set_items(&items, parameters)
    }
}

/// The actions of `SET` items, from a SET clause or a MERGE's ON CREATE /
/// ON MATCH.
fn lower_set_items(
    items: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Vec<RowMutationAction>> {
    unsafe {
        let mut actions = Vec::with_capacity(items.len());
        // The current run of `x.p = …` items, and the variable it sets.
        let mut run = Vec::new();
        let mut run_binding = None::<String>;
        for &item in items {
            if is_instance(item, sys::CYPHER_AST_SET_PROPERTY) {
                let property = checked_node(sys::cypher_ast_set_property_get_property(item))?;
                let Some((binding, property)) = property_expression_binding(property)? else {
                    return unsupported("SET property requires <node>.<property>");
                };
                let expression = checked_node(sys::cypher_ast_set_property_get_expression(item))?;
                if run_binding.as_deref() != Some(binding.as_str()) {
                    push_set_run(&mut actions, std::mem::take(&mut run));
                    run_binding = Some(binding.clone());
                }
                run.push(set_item_action(binding, property, expression, parameters)?);
                continue;
            }
            push_set_run(&mut actions, std::mem::take(&mut run));
            run_binding = None;
            // `SET n += {p: v, ...}` sets each entry; a null entry removes it.
            // `SET n = {…}` first removes every property, then does the same.
            let merge = is_instance(item, sys::CYPHER_AST_MERGE_PROPERTIES);
            if merge || is_instance(item, sys::CYPHER_AST_SET_ALL_PROPERTIES) {
                let (identifier, map) = if merge {
                    (
                        sys::cypher_ast_merge_properties_get_identifier(item),
                        sys::cypher_ast_merge_properties_get_expression(item),
                    )
                } else {
                    (
                        sys::cypher_ast_set_all_properties_get_identifier(item),
                        sys::cypher_ast_set_all_properties_get_expression(item),
                    )
                };
                let binding = identifier_name(checked_node(identifier)?)?;
                let map = checked_node(map)?;
                if !is_instance(map, sys::CYPHER_AST_MAP)
                    && !is_instance(map, sys::CYPHER_AST_PARAMETER)
                {
                    // A node, relationship or computed map, evaluated per row.
                    actions.push(RowMutationAction::SetPropertiesFrom {
                        binding,
                        expression: lower_row_expression(map, parameters)?,
                        replace: !merge,
                    });
                    continue;
                }
                if !merge {
                    run.push(RowMutationAction::ClearProperties {
                        binding: binding.clone(),
                        keeps_id: false,
                    });
                }
                if is_instance(map, sys::CYPHER_AST_PARAMETER) {
                    for (property, value) in map_parameter_entries(map, parameters)? {
                        if property == "id" {
                            run.push(RowMutationAction::KeepNodeId {
                                binding: binding.clone(),
                                expression: value,
                            });
                            continue;
                        }
                        validate_component("property", &property)?;
                        run.push(set_property_action(binding.clone(), property, value)?);
                    }
                    push_map_run(&mut actions, std::mem::take(&mut run));
                    continue;
                }
                for entry in 0..sys::cypher_ast_map_nentries(map) {
                    let property =
                        prop_name(checked_node(sys::cypher_ast_map_get_key(map, entry))?)?;
                    let value = checked_node(sys::cypher_ast_map_get_value(map, entry))?;
                    run.push(set_item_action(
                        binding.clone(),
                        property,
                        value,
                        parameters,
                    )?);
                }
                push_map_run(&mut actions, std::mem::take(&mut run));
                continue;
            }
            if is_instance(item, sys::CYPHER_AST_SET_LABELS) {
                let binding = identifier_name(checked_node(
                    sys::cypher_ast_set_labels_get_identifier(item),
                )?)?;
                let mut labels = BTreeSet::new();
                for label_idx in 0..sys::cypher_ast_set_labels_nlabels(item) {
                    let label = label_name(checked_node(sys::cypher_ast_set_labels_get_label(
                        item, label_idx,
                    ))?)?;
                    validate_component("label", &label)?;
                    labels.insert(label);
                }
                if labels.is_empty() {
                    return unsupported("SET label item has no labels");
                }
                actions.push(RowMutationAction::SetLabels { binding, labels });
                continue;
            }
            return unsupported(format!("unsupported SET item {}", node_type_name(item)));
        }
        push_set_run(&mut actions, run);
        Ok(actions)
    }
}

/// One `x.p = value` SET item, a property or a map entry: `id` gives the
/// node's identity again (`KeepNodeId`), anything else sets or removes.
fn set_item_action(
    binding: String,
    property: String,
    expression: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowMutationAction> {
    if property == "id" && !is_instance(expression, unsafe { sys::CYPHER_AST_NULL }) {
        return Ok(RowMutationAction::KeepNodeId {
            binding,
            expression: lower_row_expression(expression, parameters)?,
        });
    }
    if property == "id" {
        return unsupported("SET cannot update node id");
    }
    validate_component("property", &property)?;
    set_or_remove_property(binding, property, expression, parameters)
}

/// Appends one `x += {…}` / `x = {…}` item, its `ClearProperties` told
/// whether the map gives the node's `id` again.
fn push_map_run(actions: &mut Vec<RowMutationAction>, mut run: Vec<RowMutationAction>) {
    let keeps = run
        .iter()
        .any(|action| matches!(action, RowMutationAction::KeepNodeId { .. }));
    if let Some(RowMutationAction::ClearProperties { keeps_id, .. }) = run.first_mut() {
        *keeps_id = keeps;
        // One step: the clear and the items after it count as one
        // assignment of the map (`VertexMutationApplyState::cleared`).
        actions.push(RowMutationAction::SetRun(run));
        return;
    }
    push_set_run(actions, run);
}

/// Appends a run of SET items applied as one step: as a `SetRun` when a
/// value after the first item reads node or relationship data (which an
/// earlier item may have changed, through this variable or another bound to
/// the same entity), else item by item, which is then the same.
fn push_set_run(actions: &mut Vec<RowMutationAction>, run: Vec<RowMutationAction>) {
    let snapshot = run.iter().skip(1).any(|action| {
        let (RowMutationAction::SetPropertyExpression { expression, .. }
        | RowMutationAction::KeepNodeId { expression, .. }) = action
        else {
            return false;
        };
        let mut read = BTreeSet::new();
        expression_metadata_reads(expression, &mut read);
        !read.is_empty()
    });
    if snapshot {
        actions.push(RowMutationAction::SetRun(run));
    } else {
        actions.extend(run);
    }
}

/// SET actions with every `SetRun` opened into its items, for the template
/// paths: they evaluate every value before writing and refuse a value that
/// reads a node they write, so the order of evaluation cannot matter there.
fn set_items_in_order(actions: Vec<RowMutationAction>) -> impl Iterator<Item = RowMutationAction> {
    actions.into_iter().flat_map(|action| match action {
        RowMutationAction::SetRun(items) => items,
        action => vec![action],
    })
}

/// `SET x.p = value`, where a null value removes the property, as in Cypher.
fn set_or_remove_property(
    binding: String,
    property: String,
    expression: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowMutationAction> {
    if is_instance(expression, unsafe { sys::CYPHER_AST_NULL }) {
        return Ok(RowMutationAction::RemoveProperty { binding, property });
    }
    set_property_action(
        binding,
        property,
        lower_row_expression(expression, parameters)?,
    )
}

/// `SET x.p = <lowered value>`: a constant (or a list of constants) is stored
/// as is, anything else is evaluated per row.
fn set_property_action(
    binding: String,
    property: String,
    expression: RowExpression,
) -> Result<RowMutationAction> {
    Ok(match expression {
        RowExpression::Literal(value) => RowMutationAction::SetProperty {
            binding,
            property,
            value,
        },
        // `SET n.xs = [1, 2, 3]`: a constant list is a constant value too.
        RowExpression::List(items)
            if items
                .iter()
                .all(|item| matches!(item, RowExpression::Literal(_))) =>
        {
            RowMutationAction::SetProperty {
                binding,
                property,
                value: storable_list(
                    items
                        .into_iter()
                        .filter_map(|item| match item {
                            RowExpression::Literal(value) => Some(value),
                            _ => None,
                        })
                        .collect(),
                )?,
            }
        }
        expression => RowMutationAction::SetPropertyExpression {
            binding,
            property,
            expression,
        },
    })
}

fn lower_remove_actions(remove_clause: *const AstNode) -> Result<Vec<RowMutationAction>> {
    unsafe {
        let item_count = sys::cypher_ast_remove_nitems(remove_clause);
        if item_count == 0 {
            return unsupported("REMOVE requires at least one item");
        }
        let mut actions = Vec::with_capacity(item_count as usize);
        for idx in 0..item_count {
            let item = checked_node(sys::cypher_ast_remove_get_item(remove_clause, idx))?;
            if is_instance(item, sys::CYPHER_AST_REMOVE_PROPERTY) {
                let property = checked_node(sys::cypher_ast_remove_property_get_property(item))?;
                let Some((binding, property)) = property_expression_binding(property)? else {
                    return unsupported("REMOVE property requires <node>.<property>");
                };
                if property == "id" {
                    return unsupported("REMOVE cannot remove node id");
                }
                validate_component("property", &property)?;
                actions.push(RowMutationAction::RemoveProperty { binding, property });
                continue;
            }
            if is_instance(item, sys::CYPHER_AST_REMOVE_LABELS) {
                let binding = identifier_name(checked_node(
                    sys::cypher_ast_remove_labels_get_identifier(item),
                )?)?;
                let mut labels = BTreeSet::new();
                for label_idx in 0..sys::cypher_ast_remove_labels_nlabels(item) {
                    let label = label_name(checked_node(
                        sys::cypher_ast_remove_labels_get_label(item, label_idx),
                    )?)?;
                    validate_component("label", &label)?;
                    labels.insert(label);
                }
                if labels.is_empty() {
                    return unsupported("REMOVE label item has no labels");
                }
                actions.push(RowMutationAction::RemoveLabels { binding, labels });
                continue;
            }
            return unsupported(format!("unsupported REMOVE item {}", node_type_name(item)));
        }
        Ok(actions)
    }
}

/// RETURN or WITH items, each lowered to a projection and its column name.
/// The projections and columns of a RETURN or WITH. An expression over
/// aggregates (`toString(min(n.id))`) is lowered with each aggregate replaced
/// by a hidden variable, the aggregate itself pushed to `hidden` for a WITH
/// to compute first (see `split_post_aggregate_return`).
fn lower_projection_items(
    items: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
    hidden: &mut Vec<RowProjection>,
) -> Result<(Vec<RowProjection>, Vec<QueryColumn>)> {
    unsafe {
        let mut projections = Vec::with_capacity(items.len());
        let mut columns = Vec::with_capacity(items.len());
        for &projection in items {
            let expression = checked_node(sys::cypher_ast_projection_get_expression(projection))?;
            if is_count_star(expression)? {
                projections.push(RowProjection::CountAll);
                columns.push(QueryColumn::new(projection_column_name(
                    projection, "count(*)",
                )?));
                continue;
            }
            if let Some((function, expression, fallback_name)) =
                lower_row_aggregate_expression(expression, parameters)?
            {
                columns.push(QueryColumn::new(projection_column_name(
                    projection,
                    fallback_name,
                )?));
                projections.push(RowProjection::Aggregate {
                    function,
                    expression,
                });
                continue;
            }
            if contains_aggregate(expression)? {
                let before = hidden.len();
                let lowered = lower_post_aggregate_expression(expression, parameters, hidden)?;
                if hidden.len() > before {
                    // Unaliased, the column is named from the lowered
                    // expression with each hidden column's aggregate put back.
                    let mut name = row_expression_name(&lowered);
                    for (index, aggregate) in hidden.iter().enumerate().skip(before) {
                        name = name.replace(
                            &post_aggregate_column(index),
                            &hidden_aggregate_name(aggregate),
                        );
                    }
                    columns.push(QueryColumn::new(projection_column_name(projection, name)?));
                    projections.push(RowProjection::Expression {
                        expression: lowered,
                    });
                    continue;
                }
            }

            if let Some(binding) = node_id_expression_binding(expression)? {
                columns.push(QueryColumn::new(projection_column_name(
                    projection,
                    format!("{binding}.id"),
                )?));
                projections.push(RowProjection::NodeId { binding });
                continue;
            }
            if is_instance(expression, sys::CYPHER_AST_IDENTIFIER) {
                let binding = identifier_name(expression)?;
                columns.push(QueryColumn::new(projection_column_name(
                    projection,
                    binding.clone(),
                )?));
                projections.push(RowProjection::Variable { binding });
                continue;
            }
            let Some((binding, property)) = property_expression_binding(expression)? else {
                // ponytail: the column is named from the lowered expression
                // (`toLower(n.name)`), not the text as typed (`TOLOWER(n.name)`)
                // as Neo4j names it; alias it to be sure of the name.
                let expression = lower_row_expression(expression, parameters)?;
                columns.push(QueryColumn::new(projection_column_name(
                    projection,
                    row_expression_name(&expression),
                )?));
                projections.push(RowProjection::Expression { expression });
                continue;
            };
            columns.push(QueryColumn::new(projection_column_name(
                projection,
                format!("{binding}.{property}"),
            )?));
            projections.push(RowProjection::Property { binding, property });
        }
        if !hidden.is_empty() {
            use_grouping_key_columns(&mut projections, &columns);
        }
        Ok((projections, columns))
    }
}

/// Neo4j's rules for an ORDER BY item of an aggregating RETURN or WITH: an
/// aggregate in it must be one the projection computes (`ORDER BY sum(x)`
/// beside `min(x)` is an UndefinedVariable), and what is around it may read
/// a column, a grouping key written as a variable or `v.p`, or, in an item
/// without an aggregate, an expression the projection groups by, which Neo4j
/// reads as that key's column (`RETURN type(r), count(*) ORDER BY type(r)`;
/// refused until 2026-12-24). Anything else reading the rows before the
/// grouping is AmbiguousAggregationExpression.
unsafe fn check_aggregating_sort(
    node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    readable: &BTreeSet<String>,
    computed: &[RowProjection],
    grouped: &[(RowExpression, String)],
) -> Result<()> {
    if node.is_null() {
        return Ok(());
    }
    if !grouped.is_empty() && !contains_aggregate_call(node)? && !is_count_star(node)? {
        if let Ok(lowered) = lower_row_expression(node, parameters) {
            if grouped.iter().any(|(key, _)| *key == lowered) {
                return Ok(());
            }
        }
    }
    if is_count_star(node)? || contains_aggregate_call(node)? {
        let aggregate = if is_count_star(node)? {
            RowProjection::CountAll
        } else {
            let Some((function, expression, _)) = lower_row_aggregate_expression(node, parameters)?
            else {
                return Ok(());
            };
            RowProjection::Aggregate {
                function,
                expression,
            }
        };
        return if computed.contains(&aggregate) {
            Ok(())
        } else {
            Err(parse_error(
                "ORDER BY after aggregation can use only an aggregate the projection \
                 computes (UndefinedVariable)",
            ))
        };
    }
    if is_instance(node, sys::CYPHER_AST_IDENTIFIER) {
        let name = identifier_name(node)?;
        return if readable.contains(&name) {
            Ok(())
        } else {
            Err(parse_error(format!(
                "`{name}` is not a column or grouping key of the aggregation it sorts \
                 (AmbiguousAggregationExpression)"
            )))
        };
    }
    if let Some((binding, property)) = property_expression_binding(node)? {
        let key = format!("{binding}.{property}");
        return if readable.contains(&key) || readable.contains(&binding) {
            Ok(())
        } else {
            Err(parse_error(format!(
                "`{key}` is not a column or grouping key of the aggregation it sorts \
                 (AmbiguousAggregationExpression)"
            )))
        };
    }
    for index in 0..sys::cypher_astnode_nchildren(node) {
        check_aggregating_sort(
            sys::cypher_astnode_get_child(node, index),
            parameters,
            readable,
            computed,
            grouped,
        )?;
    }
    Ok(())
}

/// Whether `node` itself is an aggregate function call.
unsafe fn contains_aggregate_call(node: *const AstNode) -> Result<bool> {
    Ok(is_instance(node, sys::CYPHER_AST_APPLY_OPERATOR)
        && row_aggregate_function(&function_name(checked_node(
            sys::cypher_ast_apply_operator_get_func_name(node),
        )?)?)
        .is_some())
}

/// Whether a projection list aggregates (an aggregate, or one wrapped).
fn aggregates_in(projections: &[RowProjection], hidden: &[RowProjection]) -> bool {
    !hidden.is_empty()
        || projections.iter().any(|projection| {
            matches!(
                projection,
                RowProjection::CountAll | RowProjection::Aggregate { .. }
            )
        })
}

/// The ORDER BY of a RETURN or WITH that aggregates. It sorts the grouped
/// rows, so a sort that is not a column is lowered over the grouping's
/// columns: an aggregate in it becomes a hidden column (`ORDER BY max(n.age)`,
/// `ORDER BY me.age + count(you.age)`) and a grouping key reads its column.
/// `true` with it when a sort needs the grouping stage split out first.
fn lower_aggregating_order_by(
    order_by: *const AstNode,
    items: &[*const AstNode],
    parameters: &BTreeMap<String, VertexPropertyValue>,
    projections: &[RowProjection],
    columns: &[QueryColumn],
    hidden: &mut Vec<RowProjection>,
) -> Result<(Vec<RowSort>, bool)> {
    if order_by.is_null() {
        return Ok((Vec::new(), false));
    }
    // What a sort may read around an aggregate: the projection's columns and
    // its grouping keys written as a variable or `v.p`; and which aggregates
    // the projection computes, itself or inside an expression.
    let mut readable: BTreeSet<String> = columns.iter().map(|c| c.name.clone()).collect();
    let mut computed: Vec<RowProjection> = hidden.clone();
    computed.extend(
        projections
            .iter()
            .filter(|p| matches!(p, RowProjection::CountAll | RowProjection::Aggregate { .. }))
            .cloned(),
    );
    unsafe {
        for &item in items {
            let expression = checked_node(sys::cypher_ast_projection_get_expression(item))?;
            if contains_aggregate(expression)? {
                continue;
            }
            if is_instance(expression, sys::CYPHER_AST_IDENTIFIER) {
                readable.insert(identifier_name(expression)?);
            } else if let Some((binding, property)) = property_expression_binding(expression)? {
                readable.insert(format!("{binding}.{property}"));
            }
        }
    }
    let keys = grouping_keys(projections, columns);
    let mut sorts = Vec::new();
    let mut after_grouping = false;
    unsafe {
        for idx in 0..sys::cypher_ast_order_by_nitems(order_by) {
            let item = checked_node(sys::cypher_ast_order_by_get_item(order_by, idx))?;
            let expression = checked_node(sys::cypher_ast_sort_item_get_expression(item))?;
            let ascending = sys::cypher_ast_sort_item_is_ascending(item);
            if is_instance(expression, sys::CYPHER_AST_IDENTIFIER) {
                sorts.push(RowSort {
                    expression: lower_sort_expression(expression)?,
                    ascending,
                });
                continue;
            }
            // A projected expression stands for its column only in an item
            // with no aggregate of its own: `ORDER BY a.x + b.x + count(*)`
            // beside `RETURN a.x + b.x, count(*)` stays ambiguous (TCK
            // ReturnOrderBy6 [5]).
            let grouped: &[(RowExpression, String)] = if contains_aggregate(expression)? {
                &[]
            } else {
                &keys.0
            };
            check_aggregating_sort(expression, parameters, &readable, &computed, grouped)?;
            let mut lowered = lower_post_aggregate_expression(expression, parameters, hidden)?;
            substitute_grouping_keys(&mut lowered, &keys);
            let column = match &lowered {
                RowExpression::Variable { binding }
                    if columns.iter().any(|column| column.name == *binding) =>
                {
                    Some(binding.clone())
                }
                _ => None,
            };
            sorts.push(RowSort {
                expression: match column {
                    Some(name) => RowSortExpression::Column { name },
                    None => {
                        after_grouping = true;
                        RowSortExpression::Expression {
                            expression: lowered,
                        }
                    }
                },
                ascending,
            });
        }
    }
    Ok((sorts, after_grouping))
}

/// `RETURN c.k AS k, c.k * 10 + count(*) AS v`: the expression around an
/// aggregate runs after the grouping, over its columns, so the grouping keys
/// it repeats read their columns (`k * 10 + ⟨count⟩`). A node key renames
/// its variable (`RETURN a AS x, {n: a.name, c: count(*)}` reads `x.name`).
/// Anything else it reads is not a grouping key, which Cypher refuses before
/// this (`reject_ambiguous_aggregation`).
fn use_grouping_key_columns(projections: &mut [RowProjection], columns: &[QueryColumn]) {
    let keys = grouping_keys(projections, columns);
    for projection in projections.iter_mut() {
        if let RowProjection::Expression {
            expression: lowered,
        } = projection
        {
            if row_expression_reads_post_aggregate(lowered) {
                substitute_grouping_keys(lowered, &keys);
            }
        }
    }
}

/// The grouping keys of a projection list as the expressions they project,
/// each with its column, and the variables projected whole, renamed.
type GroupingKeys = (Vec<(RowExpression, String)>, BTreeMap<String, String>);

fn grouping_keys(projections: &[RowProjection], columns: &[QueryColumn]) -> GroupingKeys {
    let mut keys = Vec::new();
    let mut variables = BTreeMap::new();
    for (projection, column) in projections.iter().zip(columns) {
        match projection {
            RowProjection::Property { binding, property } => keys.push((
                RowExpression::Property {
                    binding: binding.clone(),
                    property: property.clone(),
                },
                column.name.clone(),
            )),
            RowProjection::NodeId { binding } => keys.push((
                RowExpression::NodeId {
                    binding: binding.clone(),
                },
                column.name.clone(),
            )),
            RowProjection::Expression { expression }
                if !row_expression_reads_post_aggregate(expression) =>
            {
                keys.push((expression.clone(), column.name.clone()))
            }
            RowProjection::Variable { binding } => {
                variables.insert(binding.clone(), column.name.clone());
            }
            _ => {}
        }
    }
    (keys, variables)
}

/// Rewrites `node` to read the grouping keys' columns (`use_grouping_key_columns`).
fn substitute_grouping_keys(node: &mut RowExpression, keys: &GroupingKeys) {
    substitute_grouping(Some(node), None, keys);
}

/// `WITH DISTINCT a.name AS name WHERE a.name = 'B'`: after a DISTINCT or
/// aggregating WITH, its WHERE reads what the WITH projected, so an
/// expression it repeats reads that column (TCK WithWhere1 [2]), as an
/// ORDER BY does. Only names the projection leaves out of scope are
/// replaced; a column of the same name keeps its own meaning.
fn substitute_projected_reads(
    node: &mut RowPredicate,
    projections: &[RowProjection],
    columns: &[QueryColumn],
) {
    let column = |name: &str| columns.iter().any(|column| column.name == name);
    let (keys, variables) = grouping_keys(projections, columns);
    let keys = keys
        .into_iter()
        .filter(|(key, _)| {
            let mut read = BTreeSet::new();
            expression_metadata_reads(key, &mut read);
            // An id read is recorded as `id_read(binding)`.
            !read.is_empty()
                && !read
                    .iter()
                    .any(|read| column(read.split('\0').next().unwrap_or(read)))
        })
        .collect();
    let variables = variables
        .into_iter()
        .filter(|(binding, _)| !column(binding))
        .collect();
    substitute_grouping(None, Some(node), &(keys, variables));
}

fn substitute_grouping(
    target: Option<&mut RowExpression>,
    target_predicate: Option<&mut RowPredicate>,
    (keys, variables): &GroupingKeys,
) {
    fn expression(
        node: &mut RowExpression,
        keys: &[(RowExpression, String)],
        variables: &BTreeMap<String, String>,
    ) {
        if let Some((_, column)) = keys.iter().find(|(key, _)| key == node) {
            *node = RowExpression::Variable {
                binding: column.clone(),
            };
            return;
        }
        match node {
            RowExpression::Property { binding, .. }
            | RowExpression::NodeId { binding }
            | RowExpression::Variable { binding } => {
                if let Some(column) = variables.get(binding.as_str()) {
                    *binding = column.clone();
                }
            }
            RowExpression::Literal(_) => {}
            RowExpression::Function { arguments, .. } => {
                for argument in arguments {
                    expression(argument, keys, variables);
                }
            }
            RowExpression::Arithmetic { left, right, .. } => {
                expression(left, keys, variables);
                expression(right, keys, variables);
            }
            RowExpression::Case { branches, default } => {
                for (condition, value) in branches {
                    predicate(condition, keys, variables);
                    expression(value, keys, variables);
                }
                if let Some(default) = default {
                    expression(default, keys, variables);
                }
            }
            RowExpression::List(items) => {
                for item in items {
                    expression(item, keys, variables);
                }
            }
            RowExpression::Map(entries) => {
                for (_, value) in entries {
                    expression(value, keys, variables);
                }
            }
            RowExpression::ListComprehension {
                variable,
                list,
                predicate: condition,
                map,
                ..
            } => {
                expression(list, keys, variables);
                // Inside, the comprehension's own variable shadows a key's.
                let mut inner = variables.clone();
                inner.remove(variable.as_str());
                let inner_keys: Vec<_> = keys
                    .iter()
                    .filter(|(key, _)| !mentions(key, variable))
                    .cloned()
                    .collect();
                if let Some(condition) = condition {
                    predicate(condition, &inner_keys, &inner);
                }
                if let Some(map) = map {
                    expression(map, &inner_keys, &inner);
                }
            }
            RowExpression::Reduce {
                accumulator,
                init,
                variable,
                list,
                step,
            } => {
                expression(init, keys, variables);
                expression(list, keys, variables);
                let mut inner = variables.clone();
                inner.remove(accumulator.as_str());
                inner.remove(variable.as_str());
                let inner_keys: Vec<_> = keys
                    .iter()
                    .filter(|(key, _)| !mentions(key, accumulator) && !mentions(key, variable))
                    .cloned()
                    .collect();
                expression(step, &inner_keys, &inner);
            }
        }
    }
    fn predicate(
        node: &mut RowPredicate,
        keys: &[(RowExpression, String)],
        variables: &BTreeMap<String, String>,
    ) {
        match node {
            RowPredicate::Compare { left, right, .. } => {
                expression(left, keys, variables);
                expression(right, keys, variables);
            }
            RowPredicate::StartsWith { expression: e, .. }
            | RowPredicate::EndsWith { expression: e, .. }
            | RowPredicate::Contains { expression: e, .. }
            | RowPredicate::IsNull { expression: e, .. }
            | RowPredicate::In { expression: e, .. } => expression(e, keys, variables),
            RowPredicate::StringMatch {
                expression: e,
                pattern,
                ..
            } => {
                expression(e, keys, variables);
                expression(pattern, keys, variables);
            }
            RowPredicate::InList {
                expression: e,
                list,
            } => {
                expression(e, keys, variables);
                expression(list, keys, variables);
            }
            RowPredicate::And(left, right) | RowPredicate::Or(left, right) => {
                predicate(left, keys, variables);
                predicate(right, keys, variables);
            }
            RowPredicate::Not(inner) => predicate(inner, keys, variables),
            RowPredicate::Pattern { .. } => {}
        }
    }
    fn mentions(node: &RowExpression, name: &str) -> bool {
        match node {
            RowExpression::Property { binding, .. }
            | RowExpression::NodeId { binding }
            | RowExpression::Variable { binding } => binding == name,
            _ => true,
        }
    }
    if let Some(node) = target {
        expression(node, keys, variables);
    }
    if let Some(node) = target_predicate {
        predicate(node, keys, variables);
    }
}

fn lower_return_window(
    return_clause: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<QueryWindow> {
    unsafe {
        lower_window(
            sys::cypher_ast_return_get_skip(return_clause),
            sys::cypher_ast_return_get_limit(return_clause),
            parameters,
        )
    }
}

fn lower_window(
    skip_node: *const AstNode,
    limit_node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<QueryWindow> {
    let skip = if skip_node.is_null() {
        0
    } else {
        window_u64_expression(checked_node(skip_node)?, "SKIP", parameters)?
    };
    let limit = if limit_node.is_null() {
        None
    } else {
        Some(window_usize_expression(
            checked_node(limit_node)?,
            "LIMIT",
            parameters,
        )?)
    };
    Ok(QueryWindow { skip, limit })
}

fn lower_return_order_by(return_clause: *const AstNode) -> Result<Vec<RowSort>> {
    lower_order_by(unsafe { sys::cypher_ast_return_get_order_by(return_clause) })
}

fn lower_order_by(order_by: *const AstNode) -> Result<Vec<RowSort>> {
    unsafe {
        if order_by.is_null() {
            return Ok(Vec::new());
        }
        ensure_instance(order_by, sys::CYPHER_AST_ORDER_BY, "ORDER BY")?;
        let item_count = sys::cypher_ast_order_by_nitems(order_by);
        let mut items = Vec::with_capacity(item_count as usize);
        for idx in 0..item_count {
            let item = checked_node(sys::cypher_ast_order_by_get_item(order_by, idx))?;
            ensure_instance(item, sys::CYPHER_AST_SORT_ITEM, "sort item")?;
            let expression = checked_node(sys::cypher_ast_sort_item_get_expression(item))?;
            items.push(RowSort {
                expression: lower_sort_expression(expression)?,
                ascending: sys::cypher_ast_sort_item_is_ascending(item),
            });
        }
        Ok(items)
    }
}

/// `RETURN n AS m ORDER BY m.name` and `RETURN n {.name} AS m ORDER BY
/// m.name`: a property of an alias reads the projection, which the rows
/// before it do not bind as `m`. As Neo4j, the alias wins over a variable of
/// the same name; `n AS n` and aggregates are left as they are (the
/// aggregating sort has its own rules).
fn resolve_order_by_aliases(
    order_by: Vec<RowSort>,
    projections: &[RowProjection],
    columns: &[QueryColumn],
) -> Vec<RowSort> {
    order_by
        .into_iter()
        .map(|sort| {
            // `m.id` lowers as a node-id sort, `m.name` as a property one.
            let (binding, property, node_id) = match &sort.expression {
                RowSortExpression::Property { binding, property } => {
                    (binding, property.clone(), false)
                }
                RowSortExpression::NodeId { binding } => (binding, "id".to_string(), true),
                _ => return sort,
            };
            let Some(projection) = columns
                .iter()
                .position(|column| column.name == *binding)
                .and_then(|index| projections.get(index))
            else {
                return sort;
            };
            let field = |base: RowExpression| RowSortExpression::Expression {
                expression: RowExpression::Function {
                    function: RowFunction::Field,
                    arguments: vec![
                        base,
                        RowExpression::Literal(VertexPropertyValue::String(property.clone())),
                    ],
                },
            };
            let expression = match projection {
                RowProjection::Variable { binding: source } if source == binding => return sort,
                RowProjection::Variable { binding: source } if node_id => {
                    RowSortExpression::NodeId {
                        binding: source.clone(),
                    }
                }
                RowProjection::Variable { binding: source } => RowSortExpression::Property {
                    binding: source.clone(),
                    property: property.clone(),
                },
                RowProjection::Property {
                    binding: source,
                    property: source_property,
                } => field(RowExpression::Property {
                    binding: source.clone(),
                    property: source_property.clone(),
                }),
                RowProjection::Expression { expression } => field(expression.clone()),
                _ => return sort,
            };
            RowSort {
                expression,
                ascending: sort.ascending,
            }
        })
        .collect()
}

fn validate_distinct_order_by(
    order_by: &[RowSort],
    projections: &[RowProjection],
    columns: &[QueryColumn],
) -> Result<()> {
    for sort in order_by {
        if distinct_order_expression_is_projected(&sort.expression, projections, columns) {
            continue;
        }
        return unsupported(
            "ORDER BY expressions with RETURN DISTINCT must be projected by the RETURN clause",
        );
    }
    Ok(())
}

fn distinct_order_expression_is_projected(
    expression: &RowSortExpression,
    projections: &[RowProjection],
    columns: &[QueryColumn],
) -> bool {
    if let RowSortExpression::Column { name } = expression {
        return columns.iter().any(|column| column.name == *name);
    }
    if let Some(binding) = sort_expression_binding(expression) {
        // `RETURN DISTINCT m ORDER BY m.name`: m is projected whole, a
        // variable or a value (`n {.name} AS m`), so the sort reads only it.
        if projections.iter().zip(columns).any(|(projection, column)| {
            matches!(
                projection,
                RowProjection::Variable { .. }
                    | RowProjection::Expression { .. }
                    | RowProjection::Property { .. }
            ) && column.name == binding
        }) {
            return true;
        }
    }
    projections
        .iter()
        .any(|projection| row_projection_matches_sort_expression(projection, expression))
}

/// The variable a `<binding>.id` or `<binding>.<property>` sort reads.
fn sort_expression_binding(expression: &RowSortExpression) -> Option<&str> {
    match expression {
        RowSortExpression::NodeId { binding } | RowSortExpression::Property { binding, .. } => {
            Some(binding)
        }
        RowSortExpression::Column { .. }
        | RowSortExpression::CountAll
        | RowSortExpression::Expression { .. } => None,
    }
}

pub(crate) fn row_projection_matches_sort_expression(
    projection: &RowProjection,
    expression: &RowSortExpression,
) -> bool {
    match (projection, expression) {
        (RowProjection::NodeId { binding: left }, RowSortExpression::NodeId { binding: right }) => {
            left == right
        }
        (
            RowProjection::Property {
                binding: left_binding,
                property: left_property,
            },
            RowSortExpression::Property {
                binding: right_binding,
                property: right_property,
            },
        ) => left_binding == right_binding && left_property == right_property,
        (RowProjection::CountAll, RowSortExpression::CountAll) => true,
        (
            RowProjection::Expression { expression: left },
            RowSortExpression::Expression { expression: right },
        ) => left == right,
        _ => false,
    }
}

fn lower_sort_expression(expression: *const AstNode) -> Result<RowSortExpression> {
    if is_count_star(expression)? {
        return Ok(RowSortExpression::CountAll);
    }
    if let Some(binding) = node_id_expression_binding(expression)? {
        return Ok(RowSortExpression::NodeId { binding });
    }
    if let Some((binding, property)) = property_expression_binding(expression)? {
        return Ok(RowSortExpression::Property { binding, property });
    }
    unsafe {
        if is_instance(expression, sys::CYPHER_AST_IDENTIFIER) {
            return Ok(RowSortExpression::Column {
                name: identifier_name(expression)?,
            });
        }
    }
    let Some(expression) = lower_computed_expression(expression, &BTreeMap::new())? else {
        return unsupported(
            "ORDER BY currently supports projected aliases, <binding>.<property>, functions or count(*)",
        );
    };
    Ok(RowSortExpression::Expression { expression })
}

fn lower_row_predicate(
    predicate: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowPredicate> {
    unsafe {
        if is_instance(predicate, sys::CYPHER_AST_COMPARISON) {
            let length = sys::cypher_ast_comparison_get_length(predicate);
            if length == 0 {
                return unsupported("empty WHERE comparison is not executable");
            }
            let mut combined = None;
            for idx in 0..length {
                let left = checked_node(sys::cypher_ast_comparison_get_argument(predicate, idx))?;
                let right =
                    checked_node(sys::cypher_ast_comparison_get_argument(predicate, idx + 1))?;
                let op =
                    row_comparison_op(sys::cypher_ast_comparison_get_operator(predicate, idx))?;
                let next = RowPredicate::Compare {
                    left: lower_row_expression(left, parameters)?,
                    op,
                    right: lower_row_expression(right, parameters)?,
                };
                combined = Some(match combined {
                    Some(prev) => RowPredicate::And(Box::new(prev), Box::new(next)),
                    None => next,
                });
            }
            return combined.ok_or_else(|| unsupported_value("empty WHERE comparison"));
        }

        if is_instance(predicate, sys::CYPHER_AST_BINARY_OPERATOR) {
            let op = sys::cypher_ast_binary_operator_get_operator(predicate);
            let left = checked_node(sys::cypher_ast_binary_operator_get_argument1(predicate))?;
            let right = checked_node(sys::cypher_ast_binary_operator_get_argument2(predicate))?;
            if op == sys::CYPHER_OP_AND || op == sys::CYPHER_OP_OR || op == sys::CYPHER_OP_XOR {
                ensure_boolean_operand(left)?;
                ensure_boolean_operand(right)?;
            }
            if op == sys::CYPHER_OP_AND {
                return Ok(RowPredicate::And(
                    Box::new(lower_row_predicate(left, parameters)?),
                    Box::new(lower_row_predicate(right, parameters)?),
                ));
            }
            if op == sys::CYPHER_OP_OR {
                return Ok(RowPredicate::Or(
                    Box::new(lower_row_predicate(left, parameters)?),
                    Box::new(lower_row_predicate(right, parameters)?),
                ));
            }
            // `a XOR b` as `(a OR b) AND NOT (a AND b)`: the same three-valued
            // answer, null whenever either side is null.
            if op == sys::CYPHER_OP_XOR {
                let a = lower_row_predicate(left, parameters)?;
                let b = lower_row_predicate(right, parameters)?;
                return Ok(RowPredicate::And(
                    Box::new(RowPredicate::Or(Box::new(a.clone()), Box::new(b.clone()))),
                    Box::new(RowPredicate::Not(Box::new(RowPredicate::And(
                        Box::new(a),
                        Box::new(b),
                    )))),
                ));
            }
            if op == sys::CYPHER_OP_STARTS_WITH
                || op == sys::CYPHER_OP_ENDS_WITH
                || op == sys::CYPHER_OP_CONTAINS
            {
                let pattern = lower_row_expression(right, parameters)?;
                if !matches!(
                    pattern,
                    RowExpression::Literal(VertexPropertyValue::String(_))
                ) {
                    return Ok(RowPredicate::StringMatch {
                        expression: lower_row_expression(left, parameters)?,
                        op: if op == sys::CYPHER_OP_STARTS_WITH {
                            RowStringOp::StartsWith
                        } else if op == sys::CYPHER_OP_ENDS_WITH {
                            RowStringOp::EndsWith
                        } else {
                            RowStringOp::Contains
                        },
                        pattern,
                    });
                }
            }
            if op == sys::CYPHER_OP_STARTS_WITH {
                let RowExpression::Literal(VertexPropertyValue::String(prefix)) =
                    lower_row_expression(right, parameters)?
                else {
                    return unsupported("STARTS WITH requires a string literal or parameter");
                };
                return Ok(RowPredicate::StartsWith {
                    expression: lower_row_expression(left, parameters)?,
                    prefix,
                });
            }
            if op == sys::CYPHER_OP_ENDS_WITH || op == sys::CYPHER_OP_CONTAINS {
                let RowExpression::Literal(VertexPropertyValue::String(pattern)) =
                    lower_row_expression(right, parameters)?
                else {
                    return unsupported(
                        "ENDS WITH and CONTAINS require a string literal or parameter",
                    );
                };
                let expression = lower_row_expression(left, parameters)?;
                return Ok(if op == sys::CYPHER_OP_ENDS_WITH {
                    RowPredicate::EndsWith {
                        expression,
                        suffix: pattern,
                    }
                } else {
                    RowPredicate::Contains {
                        expression,
                        substring: pattern,
                    }
                });
            }
            if op == sys::CYPHER_OP_IN {
                let expression = lower_row_expression(left, parameters)?;
                // A list of constants keeps its own form, which index seeks
                // and the planner read.
                if is_instance(right, sys::CYPHER_AST_COLLECTION) {
                    let values = (0..sys::cypher_ast_collection_length(right))
                        .map(|idx| {
                            scalar_property_value(
                                checked_node(sys::cypher_ast_collection_get(right, idx))?,
                                parameters,
                            )
                        })
                        .collect::<Result<Vec<_>>>();
                    if let Ok(values) = values {
                        return Ok(RowPredicate::In { expression, values });
                    }
                }
                // So is a list parameter of scalars (`n.id IN $ids`).
                if is_instance(right, sys::CYPHER_AST_PARAMETER) {
                    if let Some(RowExpression::List(items)) =
                        composite_parameter_expression(&parameter_name(right)?)
                    {
                        let values = items
                            .into_iter()
                            .map(|item| match item {
                                RowExpression::Literal(value) => Some(value),
                                _ => None,
                            })
                            .collect::<Option<Vec<_>>>();
                        if let Some(values) = values {
                            return Ok(RowPredicate::In { expression, values });
                        }
                    }
                }
                return Ok(RowPredicate::InList {
                    expression,
                    list: lower_row_expression(right, parameters)?,
                });
            }
            if let Ok(op) = row_comparison_op(op) {
                return Ok(RowPredicate::Compare {
                    left: lower_row_expression(left, parameters)?,
                    op,
                    right: lower_row_expression(right, parameters)?,
                });
            }
        }

        if is_instance(predicate, sys::CYPHER_AST_PATTERN_PATH) {
            return lower_pattern_predicate(predicate, parameters);
        }
        if is_carrier_call(predicate, EXISTS_QUERY_FUNCTION) {
            return lower_exists_query(predicate, parameters, SubqueryValue::Exists);
        }
        if is_instance(predicate, sys::CYPHER_AST_APPLY_OPERATOR)
            && sys::cypher_ast_apply_operator_narguments(predicate) == 1
            && function_name(checked_node(sys::cypher_ast_apply_operator_get_func_name(
                predicate,
            ))?)?
                == EXISTS_SUBQUERY_FUNCTION
        {
            let argument = checked_node(sys::cypher_ast_apply_operator_get_argument(predicate, 0))?;
            if is_instance(argument, sys::CYPHER_AST_PATTERN_COMPREHENSION) {
                return lower_exists_subquery(argument, parameters);
            }
        }
        if is_instance(predicate, sys::CYPHER_AST_APPLY_OPERATOR)
            && sys::cypher_ast_apply_operator_narguments(predicate) == 1
            && function_name(checked_node(sys::cypher_ast_apply_operator_get_func_name(
                predicate,
            ))?)?
            .eq_ignore_ascii_case("exists")
        {
            let argument = checked_node(sys::cypher_ast_apply_operator_get_argument(predicate, 0))?;
            if is_instance(argument, sys::CYPHER_AST_PATTERN_PATH) {
                return lower_pattern_predicate(argument, parameters);
            }
        }

        if is_instance(predicate, sys::CYPHER_AST_UNARY_OPERATOR) {
            let op = sys::cypher_ast_unary_operator_get_operator(predicate);
            if op == sys::CYPHER_OP_NOT {
                let arg = checked_node(sys::cypher_ast_unary_operator_get_argument(predicate))?;
                ensure_boolean_operand(arg)?;
                return Ok(RowPredicate::Not(Box::new(lower_row_predicate(
                    arg, parameters,
                )?)));
            }
            if op == sys::CYPHER_OP_IS_NULL || op == sys::CYPHER_OP_IS_NOT_NULL {
                let arg = checked_node(sys::cypher_ast_unary_operator_get_argument(predicate))?;
                return Ok(RowPredicate::IsNull {
                    expression: lower_row_expression(arg, parameters)?,
                    negated: op == sys::CYPHER_OP_IS_NOT_NULL,
                });
            }
        }
    }
    // Any other expression is a condition by its value: `WHERE n.active`,
    // `CASE WHEN a.isBlocked …`. True only for `true`; a missing value is
    // null, which keeps no row, as in Cypher.
    Ok(RowPredicate::Compare {
        left: lower_row_expression(predicate, parameters)?,
        op: RowComparisonOp::Eq,
        right: RowExpression::Literal(VertexPropertyValue::Bool(true)),
    })
}

/// A pattern predicate's variable-length walks, as `mark_variable_length_semantics`
/// marks a MATCH's: an existence check is blind to duplicates, so an unnamed
/// relationship of at most one minimum hop may follow endpoint reachability;
/// any other (a property map names it, `*2..`, a name) walks trails, which
/// never reuse a relationship and check every hop (`(x)-[:K*3]-()` on one
/// `K` edge reached by a walk is false, as in Neo4j). Unnamed patterns that
/// could bind the same relationship carry its identity
/// (`mark_clause_identities`).
fn mark_existence_walks(patterns: &mut [RowPattern]) {
    for pattern in patterns.iter_mut() {
        let edge = match pattern {
            RowPattern::Edge(edge)
            | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) => edge,
            RowPattern::Node(_) => continue,
        };
        if let Some((min_hops, _)) = edge.hop_range {
            edge.distinct_endpoints = edge.binding.is_none() && min_hops <= 1;
        }
    }
    // A relationship at most once within the pattern, as in a MATCH:
    // `(x)-[:K]-()-[:K]-(x)` over one `K` edge is false.
    mark_clause_identities(patterns);
}

fn lower_pattern_predicate(
    path: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowPredicate> {
    // A row value in a property map (`WITH x, 1 AS one WHERE
    // (x)-[:R {w: one}]->()`) joins the check's condition, as in
    // `EXISTS { }`.
    let mut deferred = Vec::new();
    let mut patterns = lower_pattern_path_deferring(path, parameters, &mut deferred)?;
    mark_existence_walks(&mut patterns);
    let predicate = deferred
        .into_iter()
        .reduce(|left, right| and_row_predicates(Some(left), right));
    Ok(RowPredicate::Pattern {
        key: format!("\0pattern:{path:p}"),
        patterns,
        predicate: predicate.map(Box::new),
        subquery: None,
    })
}

/// The name `rewrite_cypher_5` gives an `EXISTS { … }` subquery, whose one
/// argument is a pattern comprehension carrying its pattern and WHERE:
/// `EXISTS { MATCH p WHERE w }` arrives as `__hydradb_exists([p WHERE w | 1])`.
pub(crate) const EXISTS_SUBQUERY_FUNCTION: &str = "__hydradb_exists";
/// `__hydradb_exists_query('<inner query>', x, y)`: `cypher_rewrite`'s
/// `EXISTS { … }` beyond one pattern, importing `x` and `y`.
pub(crate) const EXISTS_QUERY_FUNCTION: &str = "__hydradb_exists_query";

/// `COUNT { … }` and `COLLECT { … }`, carried as `EXISTS_QUERY_FUNCTION`.
pub(crate) const COUNT_QUERY_FUNCTION: &str = "__hydradb_count_query";
pub(crate) const COLLECT_QUERY_FUNCTION: &str = "__hydradb_collect_query";

/// A subquery carrier (`EXISTS_QUERY_FUNCTION` and its siblings) as a
/// pattern predicate whose subquery runs per row; the batched resolver
/// stores its answer under the predicate's key.
fn lower_exists_query(
    apply: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    value: SubqueryValue,
) -> Result<RowPredicate> {
    unsafe {
        let argument =
            |index: u32| checked_node(sys::cypher_ast_apply_operator_get_argument(apply, index));
        let text = c_string(sys::cypher_ast_string_get_value(argument(0)?));
        let imports = (1..sys::cypher_ast_apply_operator_narguments(apply))
            .map(|index| identifier_name(argument(index)?))
            .collect::<Result<BTreeSet<_>>>()?;
        let (arms, union_all) = lower_subquery_text(&text, parameters, &imports, None)?;
        // `COLLECT { }` lists its subquery's one column; `COUNT { }` counts
        // its rows, distinct over every column across a `UNION`.
        let columns: Vec<String> = arms
            .first()
            .and_then(|stages| stages.last())
            .map(|stage| {
                stage
                    .columns
                    .iter()
                    .map(|column| column.name.clone())
                    .collect()
            })
            .unwrap_or_default();
        let outputs = match value {
            SubqueryValue::Collect if columns.len() != 1 => {
                return unsupported("COLLECT { } must return exactly one column");
            }
            SubqueryValue::Collect | SubqueryValue::Count | SubqueryValue::Rows => columns,
            SubqueryValue::Exists => Vec::new(),
        };
        Ok(RowPredicate::Pattern {
            key: format!("\0subquery:{apply:p}"),
            patterns: Vec::new(),
            predicate: None,
            subquery: Some(Box::new(RowSubquery {
                arms,
                union_all,
                outputs,
                imports: imports.into_iter().collect(),
                optional: false,
                value,
            })),
        })
    }
}

/// `COUNT { }` / `COLLECT { }` as a value: their predicate (true once
/// resolved) carries the subquery to the batched resolver, which stores the
/// answer under its key, read here.
fn lower_subquery_value(
    apply: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    value: SubqueryValue,
) -> Result<RowExpression> {
    let predicate = lower_exists_query(apply, parameters, value)?;
    let RowPredicate::Pattern { key, .. } = &predicate else {
        unreachable!("lower_exists_query lowers to a pattern predicate");
    };
    let answer = RowExpression::Variable {
        binding: key.clone(),
    };
    Ok(RowExpression::Case {
        branches: vec![(predicate, answer)],
        default: None,
    })
}

/// Whether `node` calls the function `name` (a `cypher_rewrite` carrier).
fn is_carrier_call(node: *const AstNode, name: &str) -> bool {
    unsafe {
        is_instance(node, sys::CYPHER_AST_APPLY_OPERATOR)
            && checked_node(sys::cypher_ast_apply_operator_get_func_name(node))
                .and_then(function_name)
                .is_ok_and(|function| function == name)
    }
}

/// `EXISTS { MATCH p WHERE w }`: a pattern predicate whose matches must also
/// satisfy `w`. Property values in `p` that are not constants join `w`.
fn lower_exists_subquery(
    comprehension: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowPredicate> {
    unsafe {
        let path = checked_node(sys::cypher_ast_pattern_comprehension_get_pattern(
            comprehension,
        ))?;
        let mut deferred = Vec::new();
        let mut patterns = lower_pattern_path_deferring(path, parameters, &mut deferred)?;
        mark_existence_walks(&mut patterns);
        let mut predicate = None;
        for conjunct in deferred {
            predicate = Some(and_row_predicates(predicate, conjunct));
        }
        let condition = sys::cypher_ast_pattern_comprehension_get_predicate(comprehension);
        if !condition.is_null() {
            predicate = Some(and_row_predicates(
                predicate,
                lower_row_predicate(condition, parameters)?,
            ));
        }
        Ok(RowPredicate::Pattern {
            key: format!("\0pattern:{comprehension:p}"),
            patterns,
            predicate: predicate.map(Box::new),
            subquery: None,
        })
    }
}

fn and_row_predicates(left: Option<RowPredicate>, right: RowPredicate) -> RowPredicate {
    match left {
        Some(left) => RowPredicate::And(Box::new(left), Box::new(right)),
        None => right,
    }
}

fn row_comparison_op(op: *const sys::cypher_operator_t) -> Result<RowComparisonOp> {
    unsafe {
        if op == sys::CYPHER_OP_EQUAL {
            Ok(RowComparisonOp::Eq)
        } else if op == sys::CYPHER_OP_NEQUAL {
            Ok(RowComparisonOp::Ne)
        } else if op == sys::CYPHER_OP_LT {
            Ok(RowComparisonOp::Lt)
        } else if op == sys::CYPHER_OP_GT {
            Ok(RowComparisonOp::Gt)
        } else if op == sys::CYPHER_OP_LTE {
            Ok(RowComparisonOp::Lte)
        } else if op == sys::CYPHER_OP_GTE {
            Ok(RowComparisonOp::Gte)
        } else {
            unsupported("comparison operator is not executable in Query engine")
        }
    }
}

/// The hidden column a WITH computes the `index`th wrapped aggregate into:
/// a name no query can write.
fn post_aggregate_column(index: usize) -> String {
    format!("\0aggregate-{index}")
}

thread_local! {
    /// The aggregates of the projection being lowered by
    /// `lower_post_aggregate_expression`: while set, `lower_computed_expression`
    /// turns an aggregate it meets into a hidden column pushed here, so any
    /// expression may wrap one (`count(a) > 0`, `{n: count(b)}`,
    /// `[x IN collect(r) WHERE x IS NOT NULL]`).
    static POST_AGGREGATE: std::cell::RefCell<Option<Vec<RowProjection>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `lower` with `hidden` collecting the aggregates it meets.
fn with_post_aggregate<T>(
    hidden: &mut Vec<RowProjection>,
    lower: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let previous = POST_AGGREGATE.with(|cell| cell.replace(Some(std::mem::take(hidden))));
    let result = lower();
    *hidden = POST_AGGREGATE
        .with(|cell| cell.replace(previous))
        .unwrap_or_default();
    result
}

/// An aggregate met while `POST_AGGREGATE` is set, as its hidden column. Its
/// argument is lowered with the hook off: `count(count(x))` stays an error.
fn hide_post_aggregate(
    expression: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<RowExpression>> {
    if POST_AGGREGATE.with(|cell| cell.borrow().is_none()) {
        return Ok(None);
    }
    let projection = if is_count_star(expression)? {
        Some(RowProjection::CountAll)
    } else {
        let hidden = POST_AGGREGATE.with(|cell| cell.replace(None));
        let lowered = lower_row_aggregate_expression(expression, parameters);
        POST_AGGREGATE.with(|cell| *cell.borrow_mut() = hidden);
        lowered?.map(|(function, expression, _)| RowProjection::Aggregate {
            function,
            expression,
        })
    };
    Ok(projection.map(|projection| {
        POST_AGGREGATE.with(|cell| {
            let mut cell = cell.borrow_mut();
            let hidden = cell.as_mut().expect("checked above");
            hidden.push(projection);
            RowExpression::Variable {
                binding: post_aggregate_column(hidden.len() - 1),
            }
        })
    }))
}

/// The column name of a hidden aggregate: `count(*)`, `count(a)`.
fn hidden_aggregate_name(projection: &RowProjection) -> String {
    match projection {
        RowProjection::Aggregate {
            function,
            expression,
        } => format!(
            "{}({})",
            aggregate_function_name(*function),
            row_expression_name(expression)
        ),
        _ => "count(*)".to_string(),
    }
}

/// Whether an expression contains an aggregate call anywhere.
fn contains_aggregate(node: *const AstNode) -> Result<bool> {
    unsafe {
        if is_count_star(node)? {
            return Ok(true);
        }
        if is_instance(node, sys::CYPHER_AST_APPLY_OPERATOR)
            && row_aggregate_function(&function_name(checked_node(
                sys::cypher_ast_apply_operator_get_func_name(node),
            )?)?)
            .is_some()
        {
            return Ok(true);
        }
        for index in 0..sys::cypher_astnode_nchildren(node) {
            let child = sys::cypher_astnode_get_child(node, index);
            if !child.is_null() && contains_aggregate(child)? {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// `lower_row_expression` for an expression that may contain aggregates:
/// each aggregate becomes a hidden variable and is pushed to `hidden`.
fn lower_post_aggregate_expression(
    expression: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    hidden: &mut Vec<RowProjection>,
) -> Result<RowExpression> {
    let mut hide = |projection: RowProjection| {
        hidden.push(projection);
        RowExpression::Variable {
            binding: post_aggregate_column(hidden.len() - 1),
        }
    };
    if is_count_star(expression)? {
        return Ok(hide(RowProjection::CountAll));
    }
    if let Some((function, expression, _)) = lower_row_aggregate_expression(expression, parameters)?
    {
        return Ok(hide(RowProjection::Aggregate {
            function,
            expression,
        }));
    }
    unsafe {
        let mut lower = |node: *const AstNode| {
            lower_post_aggregate_expression(checked_node(node)?, parameters, hidden)
        };
        if is_instance(expression, sys::CYPHER_AST_SUBSCRIPT_OPERATOR) {
            return Ok(RowExpression::Function {
                function: RowFunction::ListIndex,
                arguments: vec![
                    lower(sys::cypher_ast_subscript_operator_get_expression(
                        expression,
                    ))?,
                    lower(sys::cypher_ast_subscript_operator_get_subscript(expression))?,
                ],
            });
        }
        if is_instance(expression, sys::CYPHER_AST_UNARY_OPERATOR) {
            let op = sys::cypher_ast_unary_operator_get_operator(expression);
            if op == sys::CYPHER_OP_IS_NULL || op == sys::CYPHER_OP_IS_NOT_NULL {
                return Ok(RowExpression::Function {
                    function: if op == sys::CYPHER_OP_IS_NULL {
                        RowFunction::IsNull
                    } else {
                        RowFunction::IsNotNull
                    },
                    arguments: vec![lower(sys::cypher_ast_unary_operator_get_argument(
                        expression,
                    ))?],
                });
            }
        }
        if is_instance(expression, sys::CYPHER_AST_APPLY_OPERATOR) {
            let name = function_name(checked_node(sys::cypher_ast_apply_operator_get_func_name(
                expression,
            ))?)?;
            if let Some((function, min, max)) = RowFunction::lookup(&name) {
                let count = sys::cypher_ast_apply_operator_narguments(expression) as usize;
                if count < min || count > max {
                    return unsupported(format!("{name}() takes {min} to {max} arguments"));
                }
                let mut arguments = Vec::with_capacity(count);
                for idx in 0..count {
                    arguments.push(lower(sys::cypher_ast_apply_operator_get_argument(
                        expression, idx as u32,
                    ))?);
                }
                return Ok(RowExpression::Function {
                    function,
                    arguments,
                });
            }
        }
        if is_instance(expression, sys::CYPHER_AST_BINARY_OPERATOR) {
            let op = sys::cypher_ast_binary_operator_get_operator(expression);
            let op = [
                (sys::CYPHER_OP_PLUS, RowArithmeticOp::Add),
                (sys::CYPHER_OP_MINUS, RowArithmeticOp::Subtract),
                (sys::CYPHER_OP_MULT, RowArithmeticOp::Multiply),
                (sys::CYPHER_OP_DIV, RowArithmeticOp::Divide),
                (sys::CYPHER_OP_MOD, RowArithmeticOp::Modulo),
            ]
            .into_iter()
            .find(|(candidate, _)| *candidate == op);
            if let Some((_, op)) = op {
                return Ok(RowExpression::Arithmetic {
                    op,
                    left: Box::new(lower(sys::cypher_ast_binary_operator_get_argument1(
                        expression,
                    ))?),
                    right: Box::new(lower(sys::cypher_ast_binary_operator_get_argument2(
                        expression,
                    ))?),
                });
            }
        }
    }
    with_post_aggregate(hidden, || lower_row_expression(expression, parameters))
}

/// `RETURN k, toString(min(x)) AS m ORDER BY k` as
/// `WITH k, min(x) AS ⟨hidden⟩ RETURN k, toString(⟨hidden⟩) AS m ORDER BY k`:
/// the WITH groups and aggregates, the RETURN evaluates over its columns.
/// ORDER BY may name only RETURN columns, which both forms project.
fn split_post_aggregate_return(
    query: &mut ParsedRowQuery,
    hidden: Vec<RowProjection>,
) -> Result<RowWithStage> {
    // ORDER BY reads the grouping stage's columns: a sort that is not a
    // column was lowered over them (`lower_aggregating_order_by`).
    Ok(split_post_aggregate_projections(
        &mut query.projections,
        &query.columns,
        hidden,
    ))
}

/// The stage that computes `hidden`'s aggregates, grouped by the projections
/// that read none; those become plain column reads in `projections`.
fn split_post_aggregate_projections(
    projections_after: &mut [RowProjection],
    columns_after: &[QueryColumn],
    hidden: Vec<RowProjection>,
) -> RowWithStage {
    let mut projections = Vec::new();
    let mut columns = Vec::new();
    for (projection, column) in projections_after.iter_mut().zip(columns_after) {
        if matches!(projection, RowProjection::Expression { expression }
            if row_expression_reads_post_aggregate(expression))
        {
            continue;
        }
        projections.push(std::mem::replace(
            projection,
            RowProjection::Variable {
                binding: column.name.clone(),
            },
        ));
        columns.push(column.clone());
    }
    for (index, aggregate) in hidden.into_iter().enumerate() {
        projections.push(aggregate);
        columns.push(QueryColumn::new(post_aggregate_column(index)));
    }
    RowWithStage {
        projections,
        columns,
        distinct: false,
        order_by: Vec::new(),
        window: QueryWindow::default(),
        predicate: None,
        unwind: Vec::new(),
        then_match: Vec::new(),
        call: None,
    }
}

fn row_expression_reads_post_aggregate(expression: &RowExpression) -> bool {
    match expression {
        RowExpression::Variable { binding } => binding.starts_with("\0aggregate-"),
        RowExpression::Function { arguments, .. } | RowExpression::List(arguments) => {
            arguments.iter().any(row_expression_reads_post_aggregate)
        }
        RowExpression::Map(entries) => entries
            .iter()
            .any(|(_, value)| row_expression_reads_post_aggregate(value)),
        RowExpression::ListComprehension {
            list,
            predicate,
            map,
            ..
        } => {
            row_expression_reads_post_aggregate(list)
                || predicate
                    .as_deref()
                    .is_some_and(predicate_reads_post_aggregate)
                || map
                    .as_deref()
                    .is_some_and(row_expression_reads_post_aggregate)
        }
        RowExpression::Reduce {
            init, list, step, ..
        } => {
            row_expression_reads_post_aggregate(init)
                || row_expression_reads_post_aggregate(list)
                || row_expression_reads_post_aggregate(step)
        }
        RowExpression::Arithmetic { left, right, .. } => {
            row_expression_reads_post_aggregate(left) || row_expression_reads_post_aggregate(right)
        }
        RowExpression::Case { branches, default } => {
            branches.iter().any(|(condition, value)| {
                predicate_reads_post_aggregate(condition)
                    || row_expression_reads_post_aggregate(value)
            }) || default
                .as_deref()
                .is_some_and(row_expression_reads_post_aggregate)
        }
        RowExpression::NodeId { .. }
        | RowExpression::Property { .. }
        | RowExpression::Literal(_) => false,
    }
}

fn predicate_reads_post_aggregate(predicate: &RowPredicate) -> bool {
    match predicate {
        RowPredicate::Compare { left, right, .. } => {
            row_expression_reads_post_aggregate(left) || row_expression_reads_post_aggregate(right)
        }
        RowPredicate::StartsWith { expression, .. }
        | RowPredicate::EndsWith { expression, .. }
        | RowPredicate::Contains { expression, .. }
        | RowPredicate::IsNull { expression, .. }
        | RowPredicate::In { expression, .. } => row_expression_reads_post_aggregate(expression),
        RowPredicate::InList { expression, list }
        | RowPredicate::StringMatch {
            expression,
            pattern: list,
            ..
        } => {
            row_expression_reads_post_aggregate(expression)
                || row_expression_reads_post_aggregate(list)
        }
        RowPredicate::And(left, right) | RowPredicate::Or(left, right) => {
            predicate_reads_post_aggregate(left) || predicate_reads_post_aggregate(right)
        }
        RowPredicate::Not(inner) => predicate_reads_post_aggregate(inner),
        RowPredicate::Pattern { .. } => false,
    }
}

fn lower_row_expression(
    expression: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowExpression> {
    if let Some(binding) = node_id_expression_binding(expression)? {
        return Ok(RowExpression::NodeId { binding });
    }
    if let Some((binding, property)) = property_expression_binding(expression)? {
        return Ok(RowExpression::Property { binding, property });
    }
    if is_instance(expression, unsafe { sys::CYPHER_AST_IDENTIFIER }) {
        return Ok(RowExpression::Variable {
            binding: identifier_name(expression)?,
        });
    }
    if let Some(lowered) = lower_computed_expression(expression, parameters)? {
        refuse_static_type_mismatch(&lowered)?;
        return Ok(fold_constant(lowered));
    }
    if is_instance(expression, unsafe { sys::CYPHER_AST_PARAMETER }) {
        if let Some(lowered) = composite_parameter_expression(&parameter_name(expression)?) {
            return Ok(lowered);
        }
    }
    Ok(RowExpression::Literal(scalar_property_value(
        expression, parameters,
    )?))
}

tokio::task_local! {
    /// Whether this statement lowers an integer `id` in a pattern as the
    /// vertex it names (`RowNodePattern::id`, the fast id seeks). True unless
    /// the cell holds a node whose integer `id` another node held first
    /// (`keys::shared_integer_ids`): then `{id: N}` is an ordinary property,
    /// matched through the identity and the `id` index together.
    pub(crate) static INTEGER_IDS_PINNED: bool;
}

tokio::task_local! {
    /// Whether a lone node merged by an `id` that is an ordinary property (the
    /// cell's ids are shared) may still take the template pipeline. Its plan
    /// writer updates every node the id matches when no row is read after it,
    /// and otherwise refuses before the statement commits; the shard then
    /// lowers the statement again with this false, for the general path
    /// (`GraphShard::execute_opencypher`).
    pub(crate) static SHARED_ID_MERGE_TEMPLATE: bool;
}

/// The refusal the template's plan writer gives a MERGE matching several
/// nodes whose rows it cannot fan out (`SHARED_ID_MERGE_TEMPLATE`).
pub(crate) const MERGE_MATCHED_SEVERAL: &str = "MERGE matched several nodes";

/// See `INTEGER_IDS_PINNED`; true outside a statement's scope.
pub(crate) fn integer_ids_pinned() -> bool {
    INTEGER_IDS_PINNED
        .try_with(|pinned| *pinned)
        .unwrap_or(true)
}

thread_local! {
    /// The list and map parameters of the query being lowered. Lowering is
    /// synchronous and its signatures carry scalar parameters only, so these
    /// travel beside them for the length of one parse (`with_composite_parameters`).
    static COMPOSITE_PARAMETERS: std::cell::RefCell<BTreeMap<String, QueryParameterValue>> =
        const { std::cell::RefCell::new(BTreeMap::new()) };
}

/// Runs `parse` with `parameters`' lists and maps visible to lowering.
pub fn with_composite_parameters<T>(
    parameters: &BTreeMap<String, QueryParameterValue>,
    parse: impl FnOnce() -> T,
) -> T {
    if parameters.is_empty() {
        return parse();
    }
    struct Restore(BTreeMap<String, QueryParameterValue>);
    impl Drop for Restore {
        fn drop(&mut self) {
            COMPOSITE_PARAMETERS.with(|cell| *cell.borrow_mut() = std::mem::take(&mut self.0));
        }
    }
    let _restore = Restore(
        COMPOSITE_PARAMETERS
            .with(|cell| std::mem::replace(&mut *cell.borrow_mut(), parameters.clone())),
    );
    parse()
}

/// `$name` as a list or map expression, when it names a composite parameter.
fn composite_parameter_expression(name: &str) -> Option<RowExpression> {
    fn lower(value: &QueryParameterValue) -> RowExpression {
        match value {
            QueryParameterValue::Null => null_expression(),
            QueryParameterValue::Scalar(value) => RowExpression::Literal(
                crate::query::algebra::canonical_parameter_value(value.clone()),
            ),
            QueryParameterValue::List(items) => {
                RowExpression::List(items.iter().map(lower).collect())
            }
            QueryParameterValue::Map(fields) => RowExpression::Map(
                fields
                    .iter()
                    .map(|(key, value)| (key.clone(), lower(value)))
                    .collect(),
            ),
        }
    }
    COMPOSITE_PARAMETERS.with(|cell| {
        let parameters = cell.borrow();
        parameters
            .get(name)
            .or_else(|| parameters.get(&format!("${name}")))
            .map(lower)
    })
}

/// The entries of a map parameter (`CREATE (n $props)`, `SET n += $props`),
/// in key order. A parameter that is not a map is a type error.
fn map_parameter_entries(
    node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Vec<(String, RowExpression)>> {
    let name = parameter_name(node)?;
    match composite_parameter_expression(&name) {
        Some(RowExpression::Map(entries)) => Ok(entries),
        Some(_) => Err(unsupported_value(format!(
            "parameter ${name} must be a map of properties (TypeError)"
        ))),
        None if parameters.contains_key(&name) => Err(unsupported_value(format!(
            "parameter ${name} must be a map of properties (TypeError)"
        ))),
        None => Err(GraphError::MissingQueryParameter {
            dialect: "OpenCypher",
            name,
        }),
    }
}

/// A scalar function call or arithmetic, or `None` for anything else.
fn lower_computed_expression(
    expression: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<RowExpression>> {
    if let Some(hidden) = hide_post_aggregate(expression, parameters)? {
        return Ok(Some(hidden));
    }
    unsafe {
        // `n:A:B`: a label check, in WHERE or as a value.
        if is_instance(expression, sys::CYPHER_AST_LABELS_OPERATOR) {
            let mut arguments = vec![lower_row_expression(
                checked_node(sys::cypher_ast_labels_operator_get_expression(expression))?,
                parameters,
            )?];
            for idx in 0..sys::cypher_ast_labels_operator_nlabels(expression) {
                let label = label_name(checked_node(sys::cypher_ast_labels_operator_get_label(
                    expression, idx,
                ))?)?;
                arguments.push(RowExpression::Literal(VertexPropertyValue::String(label)));
            }
            return Ok(Some(RowExpression::Function {
                function: RowFunction::HasLabels,
                arguments,
            }));
        }
        // `exists((a)-[:T]->(b))` as a value. A bare pattern is a value only
        // under NOT, AND, OR or a CASE condition, as Neo4j 5 has it.
        // `EXISTS { … }` as a value, the same way.
        if is_carrier_call(expression, EXISTS_QUERY_FUNCTION) {
            return lower_predicate_value(expression, parameters).map(Some);
        }
        if is_carrier_call(expression, COUNT_QUERY_FUNCTION) {
            return lower_subquery_value(expression, parameters, SubqueryValue::Count).map(Some);
        }
        if is_carrier_call(expression, COLLECT_QUERY_FUNCTION) {
            return lower_subquery_value(expression, parameters, SubqueryValue::Collect).map(Some);
        }
        if is_instance(expression, sys::CYPHER_AST_APPLY_OPERATOR)
            && sys::cypher_ast_apply_operator_narguments(expression) == 1
            && function_name(checked_node(sys::cypher_ast_apply_operator_get_func_name(
                expression,
            ))?)?
                == EXISTS_SUBQUERY_FUNCTION
        {
            return lower_predicate_value(expression, parameters).map(Some);
        }
        if is_instance(expression, sys::CYPHER_AST_APPLY_OPERATOR)
            && sys::cypher_ast_apply_operator_narguments(expression) == 1
            && function_name(checked_node(sys::cypher_ast_apply_operator_get_func_name(
                expression,
            ))?)?
            .eq_ignore_ascii_case("exists")
            && is_instance(
                checked_node(sys::cypher_ast_apply_operator_get_argument(expression, 0))?,
                sys::CYPHER_AST_PATTERN_PATH,
            )
        {
            return lower_predicate_value(expression, parameters).map(Some);
        }
        if is_instance(expression, sys::CYPHER_AST_APPLY_OPERATOR) {
            let name = function_name(checked_node(sys::cypher_ast_apply_operator_get_func_name(
                expression,
            ))?)?;
            // `nullIf(a, b)` (Neo4j 5): null when `a = b` is true, else `a`;
            // as that CASE, so it compares as `=` does (null against
            // anything is not equal).
            if name.eq_ignore_ascii_case("nullif")
                && sys::cypher_ast_apply_operator_narguments(expression) == 2
                && !sys::cypher_ast_apply_operator_get_distinct(expression)
            {
                let argument = |idx| {
                    lower_row_expression(
                        checked_node(sys::cypher_ast_apply_operator_get_argument(expression, idx))?,
                        parameters,
                    )
                };
                let (value, other) = (argument(0)?, argument(1)?);
                return Ok(Some(RowExpression::Case {
                    branches: vec![(
                        RowPredicate::Compare {
                            left: value.clone(),
                            op: RowComparisonOp::Eq,
                            right: other,
                        },
                        null_expression(),
                    )],
                    default: Some(Box::new(value)),
                }));
            }
            let Some((function, min, max)) = RowFunction::lookup(&name) else {
                return unsupported(format!(
                    "function {name}() is not executable in Query engine"
                ));
            };
            if sys::cypher_ast_apply_operator_get_distinct(expression) {
                return unsupported(format!("DISTINCT is not valid in {name}()"));
            }
            let count = sys::cypher_ast_apply_operator_narguments(expression) as usize;
            if count < min || count > max {
                return unsupported(format!("{name}() takes {min} to {max} arguments"));
            }
            let mut arguments = Vec::with_capacity(count);
            for idx in 0..count {
                arguments.push(lower_row_expression(
                    checked_node(sys::cypher_ast_apply_operator_get_argument(
                        expression, idx as u32,
                    ))?,
                    parameters,
                )?);
            }
            return Ok(Some(RowExpression::Function {
                function,
                arguments,
            }));
        }
        if is_instance(expression, sys::CYPHER_AST_CASE) {
            return lower_case_expression(expression, parameters).map(Some);
        }
        // `null` as a value: a CASE with no branches and no ELSE is null.
        if is_instance(expression, sys::CYPHER_AST_NULL) {
            return Ok(Some(null_expression()));
        }
        // ALL/ANY/NONE/SINGLE are list comprehensions to the parser too, so
        // they must be told apart first: lowered as a comprehension they
        // returned the filtered list instead of a boolean.
        let quantifier = [
            (sys::CYPHER_AST_ANY, RowFunction::AnyTrue),
            (sys::CYPHER_AST_ALL, RowFunction::AllTrue),
            (sys::CYPHER_AST_NONE, RowFunction::NoneTrue),
            (sys::CYPHER_AST_SINGLE, RowFunction::SingleTrue),
        ]
        .into_iter()
        .find(|(kind, _)| is_instance(expression, *kind));
        if let Some((_, function)) = quantifier {
            let variable = identifier_name(checked_node(
                sys::cypher_ast_list_comprehension_get_identifier(expression),
            )?)?;
            let list = lower_row_expression(
                checked_node(sys::cypher_ast_list_comprehension_get_expression(
                    expression,
                ))?,
                parameters,
            )?;
            let predicate =
                checked_node(sys::cypher_ast_list_comprehension_get_predicate(expression))?;
            return Ok(Some(RowExpression::Function {
                function,
                arguments: vec![RowExpression::ListComprehension {
                    key: format!("\0comprehension:{expression:p}"),
                    variable,
                    list: Box::new(list),
                    predicate: None,
                    map: Some(Box::new(lower_predicate_value(predicate, parameters)?)),
                }],
            }));
        }
        if is_instance(expression, sys::CYPHER_AST_REDUCE) {
            let lower = |node: *const AstNode| -> Result<Box<RowExpression>> {
                Ok(Box::new(lower_row_expression(
                    checked_node(node)?,
                    parameters,
                )?))
            };
            return Ok(Some(RowExpression::Reduce {
                accumulator: identifier_name(checked_node(
                    sys::cypher_ast_reduce_get_accumulator(expression),
                )?)?,
                init: lower(sys::cypher_ast_reduce_get_init(expression))?,
                variable: identifier_name(checked_node(sys::cypher_ast_reduce_get_identifier(
                    expression,
                ))?)?,
                list: lower(sys::cypher_ast_reduce_get_expression(expression))?,
                step: lower(sys::cypher_ast_reduce_get_eval(expression))?,
            }));
        }
        if is_instance(expression, sys::CYPHER_AST_LIST_COMPREHENSION) {
            let variable = identifier_name(checked_node(
                sys::cypher_ast_list_comprehension_get_identifier(expression),
            )?)?;
            let list = lower_row_expression(
                checked_node(sys::cypher_ast_list_comprehension_get_expression(
                    expression,
                ))?,
                parameters,
            )?;
            let predicate = sys::cypher_ast_list_comprehension_get_predicate(expression);
            let map = sys::cypher_ast_list_comprehension_get_eval(expression);
            return Ok(Some(RowExpression::ListComprehension {
                key: format!("\0comprehension:{expression:p}"),
                variable,
                list: Box::new(list),
                predicate: if predicate.is_null() {
                    None
                } else {
                    Some(Box::new(lower_row_predicate(predicate, parameters)?))
                },
                map: if map.is_null() {
                    None
                } else {
                    Some(Box::new(lower_row_expression(map, parameters)?))
                },
            }));
        }
        if is_instance(expression, sys::CYPHER_AST_COLLECTION) {
            return (0..sys::cypher_ast_collection_length(expression))
                .map(|idx| {
                    lower_row_expression(
                        checked_node(sys::cypher_ast_collection_get(expression, idx))?,
                        parameters,
                    )
                })
                .collect::<Result<Vec<_>>>()
                .map(|elements| Some(RowExpression::List(elements)));
        }
        if is_instance(expression, sys::CYPHER_AST_MAP) {
            return (0..sys::cypher_ast_map_nentries(expression))
                .map(|idx| {
                    Ok((
                        prop_name(checked_node(sys::cypher_ast_map_get_key(expression, idx))?)?,
                        lower_row_expression(
                            checked_node(sys::cypher_ast_map_get_value(expression, idx))?,
                            parameters,
                        )?,
                    ))
                })
                .collect::<Result<Vec<_>>>()
                .map(|entries| Some(RowExpression::Map(entries)));
        }
        // `n {.name, .*, key: expr, var}` (see `RowFunction::MapProjection`):
        // `.name` reads as `n.name` does, so hydration and deleted-entity
        // checks are the field's own.
        if is_instance(expression, sys::CYPHER_AST_MAP_PROJECTION) {
            let base_node =
                checked_node(sys::cypher_ast_map_projection_get_expression(expression))?;
            // Neo4j's grammar takes a variable here (`m.b {.c}` is a syntax
            // error there), so nothing else is answered.
            if !is_instance(base_node, sys::CYPHER_AST_IDENTIFIER) {
                return unsupported("a map projection is of a variable (SyntaxError)");
            }
            let base = lower_row_expression(base_node, parameters)?;
            let mut arguments = vec![base.clone()];
            for index in 0..sys::cypher_ast_map_projection_nselectors(expression) {
                let selector = checked_node(sys::cypher_ast_map_projection_get_selector(
                    expression, index,
                ))?;
                let key = |name: String| RowExpression::Literal(VertexPropertyValue::String(name));
                if is_instance(selector, sys::CYPHER_AST_MAP_PROJECTION_LITERAL) {
                    arguments.push(key(prop_name(checked_node(
                        sys::cypher_ast_map_projection_literal_get_prop_name(selector),
                    )?)?));
                    arguments.push(lower_row_expression(
                        checked_node(sys::cypher_ast_map_projection_literal_get_expression(
                            selector,
                        ))?,
                        parameters,
                    )?);
                } else if is_instance(selector, sys::CYPHER_AST_MAP_PROJECTION_PROPERTY) {
                    let name = prop_name(checked_node(
                        sys::cypher_ast_map_projection_property_get_prop_name(selector),
                    )?)?;
                    arguments.push(key(name.clone()));
                    arguments.push(RowExpression::Function {
                        function: RowFunction::Field,
                        arguments: vec![base.clone(), key(name)],
                    });
                } else if is_instance(selector, sys::CYPHER_AST_MAP_PROJECTION_IDENTIFIER) {
                    let name = identifier_name(checked_node(
                        sys::cypher_ast_map_projection_identifier_get_identifier(selector),
                    )?)?;
                    arguments.push(key(name.clone()));
                    arguments.push(RowExpression::Variable { binding: name });
                } else if is_instance(selector, sys::CYPHER_AST_MAP_PROJECTION_ALL_PROPERTIES) {
                    arguments.push(key(MAP_PROJECTION_ALL.to_string()));
                    arguments.push(base.clone());
                } else {
                    return unsupported("map projection selector");
                }
            }
            return Ok(Some(RowExpression::Function {
                function: RowFunction::MapProjection,
                arguments,
            }));
        }
        // `n.born.year`, `date(x).month`: a field of a computed value. (A
        // field of a variable is `RowExpression::Property`.)
        if is_instance(expression, sys::CYPHER_AST_PROPERTY_OPERATOR) {
            let base = checked_node(sys::cypher_ast_property_operator_get_expression(expression))?;
            let field = prop_name(checked_node(
                sys::cypher_ast_property_operator_get_prop_name(expression),
            )?)?;
            return Ok(Some(RowExpression::Function {
                function: RowFunction::Field,
                arguments: vec![
                    lower_row_expression(base, parameters)?,
                    RowExpression::Literal(VertexPropertyValue::String(field)),
                ],
            }));
        }
        if is_instance(expression, sys::CYPHER_AST_UNARY_OPERATOR) {
            let op = sys::cypher_ast_unary_operator_get_operator(expression);
            if op == sys::CYPHER_OP_IS_NULL || op == sys::CYPHER_OP_IS_NOT_NULL {
                let argument =
                    checked_node(sys::cypher_ast_unary_operator_get_argument(expression))?;
                return Ok(Some(RowExpression::Function {
                    function: if op == sys::CYPHER_OP_IS_NULL {
                        RowFunction::IsNull
                    } else {
                        RowFunction::IsNotNull
                    },
                    arguments: vec![lower_row_expression(argument, parameters)?],
                }));
            }
            if op == sys::CYPHER_OP_NOT {
                return lower_predicate_value(expression, parameters).map(Some);
            }
            // A numeric literal or a parameter stays a constant
            // (`scalar_property_value`: `-0` and `-9223372036854775808` exact);
            // anything else is negated per row.
            if op == sys::CYPHER_OP_UNARY_MINUS || op == sys::CYPHER_OP_UNARY_PLUS {
                let argument =
                    checked_node(sys::cypher_ast_unary_operator_get_argument(expression))?;
                if ![
                    sys::CYPHER_AST_INTEGER,
                    sys::CYPHER_AST_FLOAT,
                    sys::CYPHER_AST_PARAMETER,
                ]
                .into_iter()
                .any(|kind| is_instance(argument, kind))
                {
                    return Ok(Some(RowExpression::Function {
                        function: if op == sys::CYPHER_OP_UNARY_MINUS {
                            RowFunction::Negate
                        } else {
                            RowFunction::UnaryPlus
                        },
                        arguments: vec![lower_row_expression(argument, parameters)?],
                    }));
                }
            }
        }
        if is_instance(expression, sys::CYPHER_AST_COMPARISON) {
            return lower_predicate_value(expression, parameters).map(Some);
        }
        if is_instance(expression, sys::CYPHER_AST_SUBSCRIPT_OPERATOR) {
            return Ok(Some(RowExpression::Function {
                function: RowFunction::ListIndex,
                arguments: vec![
                    lower_row_expression(
                        checked_node(sys::cypher_ast_subscript_operator_get_expression(
                            expression,
                        ))?,
                        parameters,
                    )?,
                    lower_row_expression(
                        checked_node(sys::cypher_ast_subscript_operator_get_subscript(expression))?,
                        parameters,
                    )?,
                ],
            }));
        }
        if is_instance(expression, sys::CYPHER_AST_SLICE_OPERATOR) {
            // A missing bound is the list's start or end, not null: an explicit
            // null bound makes the slice null, as in Neo4j.
            let bound = |node: *const AstNode, missing: i64| -> Result<RowExpression> {
                if node.is_null() {
                    Ok(RowExpression::Literal(VertexPropertyValue::from_i64(
                        missing,
                    )))
                } else {
                    lower_row_expression(node, parameters)
                }
            };
            return Ok(Some(RowExpression::Function {
                function: RowFunction::ListSlice,
                arguments: vec![
                    lower_row_expression(
                        checked_node(sys::cypher_ast_slice_operator_get_expression(expression))?,
                        parameters,
                    )?,
                    bound(sys::cypher_ast_slice_operator_get_start(expression), 0)?,
                    bound(sys::cypher_ast_slice_operator_get_end(expression), i64::MAX)?,
                ],
            }));
        }
        if is_instance(expression, sys::CYPHER_AST_BINARY_OPERATOR)
            && sys::cypher_ast_binary_operator_get_operator(expression) == sys::CYPHER_OP_REGEX
        {
            return Ok(Some(RowExpression::Function {
                function: RowFunction::RegexMatch,
                arguments: vec![
                    lower_row_expression(
                        checked_node(sys::cypher_ast_binary_operator_get_argument1(expression))?,
                        parameters,
                    )?,
                    lower_row_expression(
                        checked_node(sys::cypher_ast_binary_operator_get_argument2(expression))?,
                        parameters,
                    )?,
                ],
            }));
        }
        if is_instance(expression, sys::CYPHER_AST_BINARY_OPERATOR) {
            let op = sys::cypher_ast_binary_operator_get_operator(expression);
            let op = if op == sys::CYPHER_OP_POW {
                RowArithmeticOp::Power
            } else if op == sys::CYPHER_OP_PLUS {
                RowArithmeticOp::Add
            } else if op == sys::CYPHER_OP_MINUS {
                RowArithmeticOp::Subtract
            } else if op == sys::CYPHER_OP_MULT {
                RowArithmeticOp::Multiply
            } else if op == sys::CYPHER_OP_DIV {
                RowArithmeticOp::Divide
            } else if op == sys::CYPHER_OP_MOD {
                RowArithmeticOp::Modulo
            } else if [
                sys::CYPHER_OP_AND,
                sys::CYPHER_OP_OR,
                sys::CYPHER_OP_XOR,
                sys::CYPHER_OP_STARTS_WITH,
                sys::CYPHER_OP_ENDS_WITH,
                sys::CYPHER_OP_CONTAINS,
                sys::CYPHER_OP_IN,
                sys::CYPHER_OP_EQUAL,
                sys::CYPHER_OP_NEQUAL,
                sys::CYPHER_OP_LT,
                sys::CYPHER_OP_GT,
                sys::CYPHER_OP_LTE,
                sys::CYPHER_OP_GTE,
            ]
            .contains(&op)
            {
                return lower_predicate_value(expression, parameters).map(Some);
            } else {
                return Ok(None);
            };
            let left = checked_node(sys::cypher_ast_binary_operator_get_argument1(expression))?;
            let right = checked_node(sys::cypher_ast_binary_operator_get_argument2(expression))?;
            return Ok(Some(RowExpression::Arithmetic {
                op,
                left: Box::new(lower_row_expression(left, parameters)?),
                right: Box::new(lower_row_expression(right, parameters)?),
            }));
        }
        Ok(None)
    }
}

fn null_expression() -> RowExpression {
    RowExpression::Case {
        branches: Vec::new(),
        default: None,
    }
}

/// Evaluates a call or arithmetic on literals once, at parse time, so
/// `n.name CONTAINS toLower('X')` is a plain CONTAINS with its fast paths.
fn lower_case_expression(
    expression: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowExpression> {
    unsafe {
        let subject = sys::cypher_ast_case_get_expression(expression);
        let subject = if subject.is_null() {
            None
        } else {
            Some(lower_row_expression(subject, parameters)?)
        };
        let mut branches = Vec::new();
        for idx in 0..sys::cypher_ast_case_nalternatives(expression) {
            let when = checked_node(sys::cypher_ast_case_get_predicate(expression, idx))?;
            let then = checked_node(sys::cypher_ast_case_get_value(expression, idx))?;
            let condition = match &subject {
                Some(subject) => RowPredicate::Compare {
                    left: subject.clone(),
                    op: RowComparisonOp::Eq,
                    right: lower_row_expression(when, parameters)?,
                },
                None => lower_row_predicate(when, parameters)?,
            };
            branches.push((condition, lower_row_expression(then, parameters)?));
        }
        let default = sys::cypher_ast_case_get_default(expression);
        let default = if default.is_null() {
            None
        } else {
            Some(Box::new(lower_row_expression(default, parameters)?))
        };
        Ok(RowExpression::Case { branches, default })
    }
}

/// A boolean expression used as a value (`RETURN a.x > 1`, `CASE p IS NULL
/// WHEN true …`): true, false, or null when the predicate is, as Cypher's
/// three-valued logic has it.
fn lower_predicate_value(
    expression: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowExpression> {
    // A pattern inside is answered per batch of rows before the stage that
    // evaluates it projects (`projection_pattern_predicates`).
    let predicate = lower_row_predicate(expression, parameters)?;
    Ok(RowExpression::Case {
        branches: vec![
            (
                predicate.clone(),
                RowExpression::Literal(VertexPropertyValue::Bool(true)),
            ),
            (
                RowPredicate::Not(Box::new(predicate)),
                RowExpression::Literal(VertexPropertyValue::Bool(false)),
            ),
        ],
        default: None,
    })
}

/// Whether `expression` is built only from values a row holds, literals,
/// arithmetic, lists, maps and calls other than `rand()`: one value per row,
/// whenever it is evaluated (a join key computed once per row then means
/// what the comparison means).
fn evaluates_once_per_row(expression: &RowExpression) -> bool {
    match expression {
        RowExpression::Literal(_)
        | RowExpression::Variable { .. }
        | RowExpression::Property { .. }
        | RowExpression::NodeId { .. } => true,
        RowExpression::Function {
            function: RowFunction::Rand | RowFunction::RandomUuid,
            ..
        } => false,
        RowExpression::Function { arguments, .. } | RowExpression::List(arguments) => {
            arguments.iter().all(evaluates_once_per_row)
        }
        RowExpression::Arithmetic { left, right, .. } => {
            evaluates_once_per_row(left) && evaluates_once_per_row(right)
        }
        RowExpression::Map(entries) => entries
            .iter()
            .all(|(_, value)| evaluates_once_per_row(value)),
        _ => false,
    }
}

/// A planned-time value for the type check: `constant_value`, and a list of
/// such values. Literals, parameters (lowered into literals) and calls of
/// them that folded (`fold_constant`) all have one; anything reading a row
/// does not.
fn static_value(expression: &RowExpression) -> Option<QueryValue> {
    match expression {
        RowExpression::List(items) => items
            .iter()
            .map(static_value)
            .collect::<Option<Vec<_>>>()
            .map(QueryValue::List),
        RowExpression::Map(entries) => entries
            .iter()
            .map(|(key, value)| Some((key.clone(), static_value(value)?)))
            .collect::<Option<_>>()
            .map(QueryValue::Map),
        // `null` (`null_expression`).
        RowExpression::Case {
            branches,
            default: None,
        } if branches.is_empty() => Some(QueryValue::Null),
        expression => constant_value(expression),
    }
}

/// A function or operator whose operands are all known when the query is
/// planned (literals, parameters, calls of them: `toFloat(true)`, `'x' * 2`,
/// `date('2024-01-01') + 1`, `toFloat($p)` with a boolean `$p`) and of the
/// wrong type is a compile-time `SyntaxError` in Neo4j, its semantic check
/// typing them before anything runs, even in a branch that never would; the
/// same call on a stored value fails as it runs, a `TypeError`.
fn refuse_static_type_mismatch(lowered: &RowExpression) -> Result<()> {
    let outcome = match lowered {
        RowExpression::Function {
            function,
            arguments,
        } if !arguments.is_empty() => arguments
            .iter()
            .map(static_value)
            .collect::<Option<Vec<_>>>()
            .and_then(|values| function.apply(&values).err()),
        RowExpression::Arithmetic { op, left, right } => static_value(left)
            .zip(static_value(right))
            .and_then(|(left, right)| op.apply(&left, &right).err()),
        _ => None,
    };
    // Only a mismatch of types, which planning can see; a value's own
    // failure (an integer too large, text that is no number) is found as
    // the query runs, a `TypeError` in Neo4j too.
    const TYPE_MISMATCHES: [&str; 3] = [
        "got an argument of the wrong type",
        "applies to numbers",
        "needs a temporal value and a duration",
    ];
    match outcome {
        Some(GraphError::UnsupportedQuery { feature, .. })
            if TYPE_MISMATCHES
                .iter()
                .any(|mismatch| feature.contains(mismatch)) =>
        {
            Err(parse_error(feature.replace("(TypeError)", "(SyntaxError)")))
        }
        _ => Ok(()),
    }
}

/// `WITH true AS b RETURN toFloat(b)`: Neo4j types what a `WITH` projects,
/// so a mismatch on a value passed through it is a compile-time
/// `SyntaxError` too. A column a `WITH` projects from values known when
/// planning holds that value on every row; each stage's constants are
/// rebuilt from what it projects (a `WITH` drops everything else), and a
/// stage that binds names otherwise (`MATCH`, `CALL`) passes none on, so no
/// name can carry a stale value. `fold_with_constants` checks the stages'
/// and the `RETURN`'s projections over them.
fn refuse_with_typed_mismatches(query: &ParsedRowQuery) -> Result<()> {
    for arm in &query.union_arms {
        refuse_with_typed_mismatches(arm)?;
    }
    let mut constants = BTreeMap::<String, RowExpression>::new();
    let project = |projections: &[RowProjection],
                   columns: &[QueryColumn],
                   constants: &BTreeMap<String, RowExpression>|
     -> Result<BTreeMap<String, RowExpression>> {
        let mut next = BTreeMap::new();
        for (projection, column) in projections.iter().zip(columns) {
            match projection {
                RowProjection::Expression { expression } => {
                    let folded = fold_with_constants(expression, constants)?;
                    if static_value(&folded).is_some() {
                        next.insert(column.name.clone(), folded);
                    }
                }
                RowProjection::Variable { binding } => {
                    if let Some(value) = constants.get(binding) {
                        next.insert(column.name.clone(), value.clone());
                    }
                }
                RowProjection::Aggregate { expression, .. } => {
                    fold_with_constants(expression, constants)?;
                }
                _ => {}
            }
        }
        Ok(next)
    };
    for stage in &query.with_stages {
        constants = project(&stage.projections, &stage.columns, &constants)?;
        for (_, name) in &stage.unwind {
            constants.remove(name);
        }
        if !stage.then_match.is_empty() || stage.call.is_some() {
            constants.clear();
        }
    }
    project(&query.projections, &query.columns, &constants)?;
    Ok(())
}

/// `expression` with the constants' variables replaced and what that makes
/// constant folded, refusing a type mismatch planning can now see
/// (`refuse_static_type_mismatch`). Only functions and arithmetic are
/// entered, through lists and maps: a CASE, a comprehension or a reduce
/// binds or branches, and is left as it is.
fn fold_with_constants(
    expression: &RowExpression,
    constants: &BTreeMap<String, RowExpression>,
) -> Result<RowExpression> {
    if constants.is_empty() {
        return Ok(expression.clone());
    }
    let folded = match expression {
        RowExpression::Variable { binding } => {
            return Ok(constants
                .get(binding)
                .cloned()
                .unwrap_or_else(|| expression.clone()))
        }
        RowExpression::Function {
            function,
            arguments,
        } => RowExpression::Function {
            function: *function,
            arguments: arguments
                .iter()
                .map(|argument| fold_with_constants(argument, constants))
                .collect::<Result<_>>()?,
        },
        RowExpression::Arithmetic { op, left, right } => RowExpression::Arithmetic {
            op: *op,
            left: Box::new(fold_with_constants(left, constants)?),
            right: Box::new(fold_with_constants(right, constants)?),
        },
        RowExpression::List(items) => RowExpression::List(
            items
                .iter()
                .map(|item| fold_with_constants(item, constants))
                .collect::<Result<_>>()?,
        ),
        RowExpression::Map(entries) => RowExpression::Map(
            entries
                .iter()
                .map(|(key, value)| Ok((key.clone(), fold_with_constants(value, constants)?)))
                .collect::<Result<_>>()?,
        ),
        _ => return Ok(expression.clone()),
    };
    refuse_static_type_mismatch(&folded)?;
    Ok(fold_constant(folded))
}

/// A constant expression's value: a literal, or a map of them.
fn constant_value(expression: &RowExpression) -> Option<QueryValue> {
    match expression {
        RowExpression::Literal(value) => Some(QueryValue::Property(value.clone())),
        RowExpression::Map(entries) => entries
            .iter()
            .map(|(key, value)| Some((key.clone(), constant_value(value)?)))
            .collect::<Option<_>>()
            .map(QueryValue::Map),
        _ => None,
    }
}

fn fold_constant(expression: RowExpression) -> RowExpression {
    let literal = constant_value;
    let folded = match &expression {
        // Drawn per row, so never a constant; nor is `date()`, today.
        RowExpression::Function {
            function: RowFunction::Rand | RowFunction::Timestamp | RowFunction::RandomUuid,
            ..
        } => None,
        RowExpression::Function {
            function:
                RowFunction::Date
                | RowFunction::LocalTime
                | RowFunction::Time
                | RowFunction::LocalDateTime
                | RowFunction::DateTime,
            arguments,
        } if arguments.is_empty() => None,
        RowExpression::Function {
            function:
                RowFunction::DateNow
                | RowFunction::LocalTimeNow
                | RowFunction::TimeNow
                | RowFunction::LocalDateTimeNow
                | RowFunction::DateTimeNow,
            ..
        } => None,
        RowExpression::Function {
            function,
            arguments,
        } => arguments
            .iter()
            .map(literal)
            .collect::<Option<Vec<_>>>()
            .and_then(|values| function.apply(&values).ok()),
        RowExpression::Arithmetic { op, left, right } => literal(left)
            .zip(literal(right))
            .and_then(|(left, right)| op.apply(&left, &right).ok()),
        _ => None,
    };
    match folded.as_ref().and_then(property_of) {
        Some(value) if !matches!(folded, Some(QueryValue::List(_))) => {
            RowExpression::Literal(value)
        }
        _ => expression,
    }
}

fn lower_row_aggregate_expression(
    expression: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Option<(RowAggregateFunction, RowExpression, String)>> {
    unsafe {
        if !is_instance(expression, sys::CYPHER_AST_APPLY_OPERATOR) {
            return Ok(None);
        }
        let function_node = checked_node(sys::cypher_ast_apply_operator_get_func_name(expression))?;
        let function_name = function_name(function_node)?;
        let Some(function) = row_aggregate_function(&function_name) else {
            return Ok(None);
        };
        let function = match (
            function,
            sys::cypher_ast_apply_operator_get_distinct(expression),
        ) {
            (function, false) => function,
            (RowAggregateFunction::Count, true) => RowAggregateFunction::CountDistinct,
            (RowAggregateFunction::Collect, true) => RowAggregateFunction::CollectDistinct,
            (RowAggregateFunction::PercentileDisc, true) => {
                RowAggregateFunction::PercentileDiscDistinct
            }
            (RowAggregateFunction::PercentileCont, true) => {
                RowAggregateFunction::PercentileContDistinct
            }
            (RowAggregateFunction::Sum, true) => RowAggregateFunction::SumDistinct,
            (RowAggregateFunction::Avg, true) => RowAggregateFunction::AvgDistinct,
            (RowAggregateFunction::StDev, true) => RowAggregateFunction::StDevDistinct,
            (RowAggregateFunction::StDevP, true) => RowAggregateFunction::StDevPDistinct,
            (function @ (RowAggregateFunction::Min | RowAggregateFunction::Max), true) => function,
            (_, true) => {
                return unsupported(
                    "DISTINCT aggregate arguments are executable only in count(), collect() and the percentiles",
                )
            }
        };
        let argument_count = sys::cypher_ast_apply_operator_narguments(expression);
        if function.is_percentile() {
            if argument_count != 2 {
                return unsupported(format!(
                    "{} aggregate expects exactly two arguments",
                    aggregate_function_name(function)
                ));
            }
            let value = lower_row_expression(
                checked_node(sys::cypher_ast_apply_operator_get_argument(expression, 0))?,
                parameters,
            )?;
            let percentile = lower_row_expression(
                checked_node(sys::cypher_ast_apply_operator_get_argument(expression, 1))?,
                parameters,
            )?;
            // A constant out of range is refused before running, as in Neo4j.
            if let RowExpression::Literal(literal) = &percentile {
                percentile_in_range(Some(literal), "SyntaxError")?;
            } else if percentile == null_expression() {
                percentile_in_range(None, "SyntaxError")?;
            }
            let distinct = if function.is_distinct_percentile() {
                "DISTINCT "
            } else {
                ""
            };
            let name = format!(
                "{}({distinct}{}, {})",
                aggregate_function_name(function),
                row_expression_name(&value),
                row_expression_name(&percentile)
            );
            return Ok(Some((
                function,
                RowExpression::List(vec![value, percentile]),
                name,
            )));
        }
        if argument_count != 1 {
            return unsupported(format!(
                "{} aggregate expects exactly one argument",
                aggregate_function_name(function)
            ));
        }
        let argument = checked_node(sys::cypher_ast_apply_operator_get_argument(expression, 0))?;
        // A bare variable may be a node or a value a WITH computed; which one
        // is only known per row, so sum(n) of a node fails when it runs.
        let expression = lower_row_expression(argument, parameters)?;
        let distinct = if matches!(
            function,
            RowAggregateFunction::CountDistinct
                | RowAggregateFunction::CollectDistinct
                | RowAggregateFunction::SumDistinct
                | RowAggregateFunction::AvgDistinct
                | RowAggregateFunction::StDevDistinct
                | RowAggregateFunction::StDevPDistinct
        ) {
            "DISTINCT "
        } else {
            ""
        };
        let fallback_name = format!(
            "{}({distinct}{})",
            aggregate_function_name(function),
            row_expression_name(&expression)
        );
        Ok(Some((function, expression, fallback_name)))
    }
}

fn row_aggregate_function(name: &str) -> Option<RowAggregateFunction> {
    [
        ("count", RowAggregateFunction::Count),
        ("sum", RowAggregateFunction::Sum),
        ("avg", RowAggregateFunction::Avg),
        ("min", RowAggregateFunction::Min),
        ("max", RowAggregateFunction::Max),
        ("collect", RowAggregateFunction::Collect),
        ("stdev", RowAggregateFunction::StDev),
        ("stdevp", RowAggregateFunction::StDevP),
        ("percentiledisc", RowAggregateFunction::PercentileDisc),
        ("percentilecont", RowAggregateFunction::PercentileCont),
    ]
    .into_iter()
    .find_map(|(candidate, function)| name.eq_ignore_ascii_case(candidate).then_some(function))
}

fn aggregate_function_name(function: RowAggregateFunction) -> &'static str {
    match function {
        RowAggregateFunction::Count | RowAggregateFunction::CountDistinct => "count",
        RowAggregateFunction::Sum | RowAggregateFunction::SumDistinct => "sum",
        RowAggregateFunction::Avg | RowAggregateFunction::AvgDistinct => "avg",
        RowAggregateFunction::Min => "min",
        RowAggregateFunction::Max => "max",
        RowAggregateFunction::Collect | RowAggregateFunction::CollectDistinct => "collect",
        RowAggregateFunction::StDev | RowAggregateFunction::StDevDistinct => "stDev",
        RowAggregateFunction::StDevP | RowAggregateFunction::StDevPDistinct => "stDevP",
        RowAggregateFunction::PercentileDisc | RowAggregateFunction::PercentileDiscDistinct => {
            "percentileDisc"
        }
        RowAggregateFunction::PercentileCont | RowAggregateFunction::PercentileContDistinct => {
            "percentileCont"
        }
    }
}

impl RowAggregateFunction {
    pub(crate) fn is_percentile(self) -> bool {
        matches!(
            self,
            Self::PercentileDisc
                | Self::PercentileCont
                | Self::PercentileDiscDistinct
                | Self::PercentileContDistinct
        )
    }

    pub(crate) fn is_distinct_percentile(self) -> bool {
        matches!(
            self,
            Self::PercentileDiscDistinct | Self::PercentileContDistinct
        )
    }
}

/// A percentile's `p` as a number from 0 to 1, else Neo4j's error, tagged
/// with `class` (a constant is refused before running, a value while).
pub(crate) fn percentile_in_range(value: Option<&VertexPropertyValue>, class: &str) -> Result<f64> {
    let number = match value {
        Some(VertexPropertyValue::Integer(value)) => Some(*value as f64),
        Some(VertexPropertyValue::SignedInteger(value)) => Some(*value as f64),
        Some(VertexPropertyValue::Float(value)) => Some(value.0),
        _ => None,
    };
    match number {
        Some(number) if (0.0..=1.0).contains(&number) => Ok(number),
        _ => {
            let shown = match value {
                None => "NULL".to_string(),
                Some(value) => cypher_string(value),
            };
            unsupported(format!(
                "Invalid input '{shown}' is not a valid argument, must be a number in the range 0.0 to 1.0 ({class})"
            ))
        }
    }
}

fn row_expression_name(expression: &RowExpression) -> String {
    if *expression == null_expression() {
        return "null".to_string();
    }
    match expression {
        RowExpression::NodeId { binding } => format!("{binding}.id"),
        RowExpression::Variable { binding } => binding.clone(),
        RowExpression::Property { binding, property } => format!("{binding}.{property}"),
        RowExpression::Literal(VertexPropertyValue::Integer(value)) => value.to_string(),
        RowExpression::Literal(VertexPropertyValue::SignedInteger(value)) => value.to_string(),
        RowExpression::Literal(VertexPropertyValue::Bool(value)) => value.to_string(),
        RowExpression::Literal(VertexPropertyValue::Float(value)) => value.0.to_string(),
        RowExpression::Literal(VertexPropertyValue::String(value)) => format!("'{value}'"),
        RowExpression::Literal(value) => {
            let constructor = match value {
                VertexPropertyValue::Date(_) => "date",
                VertexPropertyValue::LocalTime(_) => "localtime",
                VertexPropertyValue::Time(_) => "time",
                VertexPropertyValue::LocalDateTime(_) => "localdatetime",
                VertexPropertyValue::Duration(_) => "duration",
                _ => "datetime",
            };
            format!(
                "{constructor}('{}')",
                temporal::render(value).unwrap_or_default()
            )
        }
        RowExpression::List(elements) => format!(
            "[{}]",
            elements
                .iter()
                .map(row_expression_name)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        RowExpression::ListComprehension {
            variable,
            list,
            map,
            ..
        } => format!(
            "[{variable} IN {}{}]",
            row_expression_name(list),
            map.as_deref().map_or_else(String::new, |map| format!(
                " | {}",
                row_expression_name(map)
            ))
        ),
        RowExpression::Reduce {
            accumulator,
            init,
            variable,
            list,
            step,
        } => format!(
            "reduce({accumulator} = {}, {variable} IN {} | {})",
            row_expression_name(init),
            row_expression_name(list),
            row_expression_name(step)
        ),
        RowExpression::Map(entries) => format!(
            "{{{}}}",
            entries
                .iter()
                .map(|(key, value)| format!("{key}: {}", row_expression_name(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        RowExpression::Function {
            function: RowFunction::HasLabels,
            arguments,
        } if !arguments.is_empty() => {
            let mut name = row_expression_name(&arguments[0]);
            for label in &arguments[1..] {
                if let RowExpression::Literal(VertexPropertyValue::String(label)) = label {
                    name.push(':');
                    name.push_str(label);
                }
            }
            name
        }
        // Neo4j names an unaliased `n {.name}` after its base: `n`.
        RowExpression::Function {
            function: RowFunction::MapProjection,
            arguments,
        } if !arguments.is_empty() => row_expression_name(&arguments[0]),
        RowExpression::Function {
            function: RowFunction::Field,
            arguments,
        } => match arguments.as_slice() {
            [base, RowExpression::Literal(VertexPropertyValue::String(field))] => {
                format!("{}.{field}", row_expression_name(base))
            }
            _ => "field".to_string(),
        },
        RowExpression::Function {
            function,
            arguments,
        } => format!(
            "{}({})",
            function.name(),
            arguments
                .iter()
                .map(row_expression_name)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        RowExpression::Arithmetic { op, left, right } => format!(
            "{} {} {}",
            row_expression_name(left),
            op.symbol(),
            row_expression_name(right)
        ),
        RowExpression::Case { .. } => "CASE".to_string(),
    }
}

#[cfg(feature = "client-api")]
struct UnwindEdgeTemplate {
    edge_type: String,
    source_field: String,
    destination_field: Option<String>,
    destination_binding: Option<String>,
    relationship_binding: Option<String>,
}

#[cfg(feature = "client-api")]
fn unwind_edge_template(
    pattern: *const AstNode,
    unwind_alias: &str,
    require_destination_field: bool,
) -> Result<UnwindEdgeTemplate> {
    unsafe {
        ensure_instance(pattern, sys::CYPHER_AST_PATTERN, "UNWIND edge pattern")?;
        if sys::cypher_ast_pattern_npaths(pattern) != 1 {
            return unsupported("UNWIND batch requires exactly one edge pattern");
        }
        let path = checked_node(sys::cypher_ast_pattern_get_path(pattern, 0))?;
        ensure_instance(path, sys::CYPHER_AST_PATTERN_PATH, "UNWIND edge path")?;
        if sys::cypher_ast_pattern_path_nelements(path) != 3 {
            return unsupported("UNWIND batch supports one-hop relationships only");
        }
        let left = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
        let relationship = checked_node(sys::cypher_ast_pattern_path_get_element(path, 1))?;
        let right = checked_node(sys::cypher_ast_pattern_path_get_element(path, 2))?;
        ensure_instance(left, sys::CYPHER_AST_NODE_PATTERN, "UNWIND source node")?;
        ensure_instance(
            relationship,
            sys::CYPHER_AST_REL_PATTERN,
            "UNWIND relationship",
        )?;
        ensure_instance(
            right,
            sys::CYPHER_AST_NODE_PATTERN,
            "UNWIND destination node",
        )?;
        if !sys::cypher_ast_rel_pattern_get_varlength(relationship).is_null()
            || !sys::cypher_ast_rel_pattern_get_properties(relationship).is_null()
            || sys::cypher_ast_rel_pattern_nreltypes(relationship) != 1
        {
            return unsupported(
                "UNWIND batch requires one fixed relationship type without properties",
            );
        }
        let edge_type = reltype_name(checked_node(sys::cypher_ast_rel_pattern_get_reltype(
            relationship,
            0,
        ))?)?;
        let relationship_binding = rel_identifier(relationship)?;
        let left_field = unwind_node_id_field(left, unwind_alias, true)?;
        let right_field = unwind_node_id_field(right, unwind_alias, require_destination_field)?;
        let left_binding = node_identifier(left)?;
        let right_binding = node_identifier(right)?;
        match sys::cypher_ast_rel_pattern_get_direction(relationship) {
            sys::cypher_rel_direction::CYPHER_REL_OUTBOUND => Ok(UnwindEdgeTemplate {
                edge_type,
                source_field: left_field
                    .ok_or_else(|| unsupported_value("UNWIND source requires an id field"))?,
                destination_field: right_field,
                destination_binding: right_binding,
                relationship_binding,
            }),
            sys::cypher_rel_direction::CYPHER_REL_INBOUND => Ok(UnwindEdgeTemplate {
                edge_type,
                source_field: right_field
                    .ok_or_else(|| unsupported_value("UNWIND source requires an id field"))?,
                destination_field: left_field,
                destination_binding: left_binding,
                relationship_binding,
            }),
            sys::cypher_rel_direction::CYPHER_REL_BIDIRECTIONAL => {
                unsupported("UNWIND batch does not support undirected relationships")
            }
        }
    }
}

#[cfg(feature = "client-api")]
fn unwind_node_id_field(
    node: *const AstNode,
    unwind_alias: &str,
    required: bool,
) -> Result<Option<String>> {
    unsafe {
        if sys::cypher_ast_node_pattern_nlabels(node) != 0 {
            return unsupported("UNWIND batch node patterns do not support labels");
        }
        let properties = sys::cypher_ast_node_pattern_get_properties(node);
        if properties.is_null() {
            if required {
                return unsupported("UNWIND batch node requires an id property");
            }
            return Ok(None);
        }
        ensure_instance(properties, sys::CYPHER_AST_MAP, "UNWIND node properties")?;
        if sys::cypher_ast_map_nentries(properties) != 1 {
            return unsupported("UNWIND batch node supports only the id property");
        }
        let key = prop_name(checked_node(sys::cypher_ast_map_get_key(properties, 0))?)?;
        if key != "id" {
            return unsupported("UNWIND batch node property must be id");
        }
        let value = checked_node(sys::cypher_ast_map_get_value(properties, 0))?;
        let Some((binding, field)) = property_expression_binding(value)? else {
            return unsupported("UNWIND batch node id must read a field from the row map");
        };
        if binding != unwind_alias {
            return unsupported("UNWIND batch node id references the wrong row alias");
        }
        Ok(Some(field))
    }
}

fn lower_create_edge_path(
    path: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    clause: &str,
) -> Result<RowEdgePattern> {
    lower_create_edge_path_with_row_values(path, parameters, clause, None)
}

/// `lower_create_edge_path`, collecting relationship property values that
/// come from the row into `row_values` instead of refusing them.
fn lower_create_edge_path_with_row_values(
    path: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    clause: &str,
    row_values: Option<&mut Vec<(String, RowExpression)>>,
) -> Result<RowEdgePattern> {
    lower_create_edge_path_skipping(path, parameters, clause, row_values, [false, false], false)
}

/// `lower_create_edge_path_with_row_values`, leaving out the ends (left,
/// right) already lowered on their own (`lower_connect_bound`'s merged
/// nodes, whose properties may be row values): those come back as bare
/// nodes.
fn lower_create_edge_path_skipping(
    path: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    clause: &str,
    row_values: Option<&mut Vec<(String, RowExpression)>>,
    skip: [bool; 2],
    undirected_merge: bool,
) -> Result<RowEdgePattern> {
    unsafe {
        ensure_instance(path, sys::CYPHER_AST_PATTERN_PATH, "pattern path")?;
        if sys::cypher_ast_pattern_path_nelements(path) != 3 {
            return unsupported(format!(
                "only one-hop edge patterns are executable in Query engine {clause}"
            ));
        }

        let left = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
        let rel = checked_node(sys::cypher_ast_pattern_path_get_element(path, 1))?;
        let right = checked_node(sys::cypher_ast_pattern_path_get_element(path, 2))?;
        ensure_instance(left, sys::CYPHER_AST_NODE_PATTERN, "left node pattern")?;
        ensure_instance(rel, sys::CYPHER_AST_REL_PATTERN, "relationship pattern")?;
        ensure_instance(right, sys::CYPHER_AST_NODE_PATTERN, "right node pattern")?;

        let varlength = sys::cypher_ast_rel_pattern_get_varlength(rel);
        let hop_range = if varlength.is_null() {
            None
        } else {
            Some(lower_hop_range(varlength)?)
        };
        let properties = relationship_properties(rel, parameters, row_values, true)?;
        if sys::cypher_ast_rel_pattern_nreltypes(rel) != 1 {
            return unsupported(format!(
                "relationship pattern must have exactly one type in Query engine {clause}"
            ));
        }

        let edge_type_node = checked_node(sys::cypher_ast_rel_pattern_get_reltype(rel, 0))?;
        let edge_type = reltype_name(edge_type_node)?;
        let binding = rel_identifier(rel)?;
        let lower_end = |node, skipped: bool| {
            if skipped {
                Ok(RowNodePattern {
                    binding: None,
                    id: None,
                    labels: BTreeSet::new(),
                    properties: BTreeMap::new(),
                    hydrate: false,
                    hydrate_ids_only: false,
                    seeks: Vec::new(),
                    join_on: Vec::new(),
                })
            } else {
                lower_create_node_pattern(node, parameters)
            }
        };
        let left_node = lower_end(left, skip[0])?;
        let right_node = lower_end(right, skip[1])?;

        // A MERGE between bound nodes may leave the direction open
        // (`ConnectBound::undirected`): it is written left to right.
        let direction = match sys::cypher_ast_rel_pattern_get_direction(rel) {
            sys::cypher_rel_direction::CYPHER_REL_BIDIRECTIONAL if undirected_merge => {
                sys::cypher_rel_direction::CYPHER_REL_OUTBOUND
            }
            direction => direction,
        };
        match direction {
            sys::cypher_rel_direction::CYPHER_REL_OUTBOUND => Ok(RowEdgePattern {
                binding,
                edge_type,
                src: left_node,
                dst: right_node,
                properties,
                hop_range,
                skip_self_loops: false,
                distinct_endpoints: true,
                identity_needed: false,
                reversed: false,
                join_on: Vec::new(),
            }),
            sys::cypher_rel_direction::CYPHER_REL_INBOUND => Ok(RowEdgePattern {
                binding,
                edge_type,
                src: right_node,
                dst: left_node,
                properties,
                hop_range,
                skip_self_loops: false,
                distinct_endpoints: true,
                identity_needed: false,
                reversed: true,
                join_on: Vec::new(),
            }),
            sys::cypher_rel_direction::CYPHER_REL_BIDIRECTIONAL => unsupported(format!(
                "undirected relationships are not executable in Query engine {clause}"
            )),
        }
    }
}

fn lower_row_patterns(
    pattern: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Vec<RowPattern>> {
    unsafe {
        ensure_instance(pattern, sys::CYPHER_AST_PATTERN, "pattern")?;
        let path_count = sys::cypher_ast_pattern_npaths(pattern);
        if path_count == 0 {
            return unsupported("MATCH requires at least one path pattern");
        }

        let mut patterns = Vec::new();
        for path_idx in 0..path_count {
            let path = checked_node(sys::cypher_ast_pattern_get_path(pattern, path_idx))?;
            patterns.extend(lower_pattern_path(path, parameters)?);
        }
        Ok(patterns)
    }
}

/// A MATCH's paths: its patterns, and its `shortestPath(...)` parts, whose
/// endpoints join the patterns as node patterns.
fn lower_match_patterns(
    pattern: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    deferred: &mut Vec<RowPredicate>,
) -> Result<(Vec<RowPattern>, Vec<RowShortestPath>, Vec<RowNamedPath>)> {
    unsafe {
        ensure_instance(pattern, sys::CYPHER_AST_PATTERN, "pattern")?;
        let path_count = sys::cypher_ast_pattern_npaths(pattern);
        if path_count == 0 {
            return unsupported("MATCH requires at least one path pattern");
        }
        let mut patterns = Vec::new();
        let mut shortest_paths = Vec::new();
        let mut named_paths = Vec::new();
        for path_idx in 0..path_count {
            let path = checked_node(sys::cypher_ast_pattern_get_path(pattern, path_idx))?;
            let (binding, inner) = if is_instance(path, sys::CYPHER_AST_NAMED_PATH) {
                let name = identifier_name(checked_node(
                    sys::cypher_ast_named_path_get_identifier(path),
                )?)?;
                (
                    Some(name),
                    checked_node(sys::cypher_ast_named_path_get_path(path))?,
                )
            } else {
                (None, path)
            };
            if !is_instance(inner, sys::CYPHER_AST_SHORTEST_PATH) {
                let mut lowered = lower_pattern_path_deferring(inner, parameters, deferred)?;
                if let Some(binding) = binding {
                    named_paths.push(name_path_parts(inner, binding, &mut lowered)?);
                }
                patterns.extend(lowered);
                continue;
            }
            let all = !sys::cypher_ast_shortest_path_is_single(inner);
            let inner = checked_node(sys::cypher_ast_shortest_path_get_path(inner))?;
            if sys::cypher_ast_pattern_path_nelements(inner) != 3 {
                return unsupported("shortestPath takes one relationship pattern");
            }
            let reversed = sys::cypher_ast_rel_pattern_get_direction(checked_node(
                sys::cypher_ast_pattern_path_get_element(inner, 1),
            )?) == sys::cypher_rel_direction::CYPHER_REL_INBOUND;
            let edge = match lower_row_edge_path_segment(inner, 0, parameters)? {
                RowPattern::Edge(edge) => RowEdgeAlternatives {
                    edge_types: Some(vec![edge.edge_type.clone()]),
                    edge,
                    undirected: false,
                },
                RowPattern::EdgeAlternatives(alternatives) => alternatives,
                RowPattern::Node(_) => {
                    return unsupported("shortestPath takes one relationship pattern")
                }
            };
            match edge.edge.hop_range {
                Some((min_hops, _)) if min_hops <= 1 => {}
                Some(_) => return unsupported(
                    "shortestPath with a minimum length above 1 is not executable in Query engine",
                ),
                None => return unsupported("shortestPath requires a variable-length relationship"),
            }
            if edge.edge.binding.is_some() || !edge.edge.properties.is_empty() {
                return unsupported(
                    "shortestPath relationship variables and properties are not executable in Query engine",
                );
            }
            patterns.push(RowPattern::Node(edge.edge.src.clone()));
            patterns.push(RowPattern::Node(edge.edge.dst.clone()));
            shortest_paths.push(RowShortestPath {
                binding,
                edge,
                reversed,
                all,
            });
        }
        Ok((patterns, shortest_paths, named_paths))
    }
}

/// The `RowNamedPath` of `p = <path>`, naming the anonymous parts of the
/// lowered `patterns` (one per relationship, or one node) by their position
/// in the path, so the patterns that share a node share its name.
fn name_path_parts(
    path: *const AstNode,
    binding: String,
    patterns: &mut [RowPattern],
) -> Result<RowNamedPath> {
    let hidden = |part: &str| format!("{PATH_PART_PREFIX}{binding}:{part}");
    let name = |slot: &mut Option<String>, part: String| slot.get_or_insert(part).clone();
    let mut named = RowNamedPath {
        binding: binding.clone(),
        nodes: Vec::new(),
        relationships: Vec::new(),
    };
    if let [RowPattern::Node(node)] = patterns {
        named.nodes.push(name(&mut node.binding, hidden("n0")));
        return Ok(named);
    }
    for (index, pattern) in patterns.iter_mut().enumerate() {
        let edge = match pattern {
            RowPattern::Edge(edge)
            | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) => edge,
            RowPattern::Node(_) => {
                return unsupported("a named path alternates nodes and relationships")
            }
        };
        // Lowering put the right-hand node first for `<-`.
        let inbound = unsafe {
            sys::cypher_ast_rel_pattern_get_direction(checked_node(
                sys::cypher_ast_pattern_path_get_element(path, 2 * index as u32 + 1),
            )?) == sys::cypher_rel_direction::CYPHER_REL_INBOUND
        };
        let (left, right) = if inbound {
            (&mut edge.dst, &mut edge.src)
        } else {
            (&mut edge.src, &mut edge.dst)
        };
        let left = name(&mut left.binding, hidden(&format!("n{index}")));
        let right = name(&mut right.binding, hidden(&format!("n{}", index + 1)));
        if index == 0 {
            named.nodes.push(left);
        }
        named.nodes.push(right);
        named
            .relationships
            .push(name(&mut edge.binding, hidden(&format!("r{index}"))));
    }
    Ok(named)
}

/// Whether a MATCH clause has a path variable or a shortest path.
fn match_names_a_path(clause: *const AstNode) -> bool {
    unsafe {
        let Ok(pattern) = checked_node(sys::cypher_ast_match_get_pattern(clause)) else {
            return false;
        };
        (0..sys::cypher_ast_pattern_npaths(pattern)).any(|index| {
            checked_node(sys::cypher_ast_pattern_get_path(pattern, index)).is_ok_and(|path| {
                is_instance(path, sys::CYPHER_AST_NAMED_PATH)
                    || is_instance(path, sys::CYPHER_AST_SHORTEST_PATH)
            })
        })
    }
}

fn lower_pattern_path(
    path: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<Vec<RowPattern>> {
    strictly(|deferred| lower_pattern_path_deferring(path, parameters, deferred))
}

fn lower_pattern_path_deferring(
    path: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    deferred: &mut Vec<RowPredicate>,
) -> Result<Vec<RowPattern>> {
    unsafe {
        let mut patterns = Vec::new();
        ensure_instance(path, sys::CYPHER_AST_PATTERN_PATH, "pattern path")?;
        // Both are pattern paths to the parser, so without these checks
        // the name or the shortest-path selection would be dropped.
        if is_instance(path, sys::CYPHER_AST_NAMED_PATH) {
            return unsupported("path variables (p = ...) are not executable in Query engine");
        }
        if is_instance(path, sys::CYPHER_AST_SHORTEST_PATH) {
            return unsupported(
                "shortestPath and allShortestPaths are not executable in Query engine; use the algo.SPpaths procedure",
            );
        }
        let element_count = sys::cypher_ast_pattern_path_nelements(path);
        match element_count {
            1 => {
                let node = checked_node(sys::cypher_ast_pattern_path_get_element(path, 0))?;
                ensure_instance(node, sys::CYPHER_AST_NODE_PATTERN, "node pattern")?;
                patterns.push(RowPattern::Node(lower_row_node_pattern_deferring(
                    node, parameters, deferred,
                )?));
            }
            count if count >= 3 && count % 2 == 1 => {
                let edge_count = (count - 1) / 2;
                for edge_idx in 0..edge_count {
                    patterns.push(lower_row_edge_path_segment_deferring(
                        path, edge_idx, parameters, deferred,
                    )?);
                }
            }
            _ => {
                return unsupported(
                    "MATCH paths must alternate node and relationship patterns in Query engine",
                );
            }
        }
        Ok(patterns)
    }
}

fn lower_create_node_pattern(
    node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowNodePattern> {
    unsafe {
        ensure_instance(node, sys::CYPHER_AST_NODE_PATTERN, "node pattern")?;
        let binding = node_identifier(node)?;
        let mut labels = BTreeSet::new();
        for idx in 0..sys::cypher_ast_node_pattern_nlabels(node) {
            let label = checked_node(sys::cypher_ast_node_pattern_get_label(node, idx))?;
            let label = label_name(label)?;
            validate_component("label", &label)?;
            labels.insert(label);
        }
        let properties = sys::cypher_ast_node_pattern_get_properties(node);
        let properties = if properties.is_null() {
            BTreeMap::new()
        } else {
            row_node_properties(properties, parameters)?
        };
        let id = match properties.get("id") {
            Some(VertexPropertyValue::Integer(id)) => pinned_vertex_id(*id),
            // A text `id` is an ordinary (indexed) property, as in Neo4j;
            // an integer one names the vertex unless ids are shared
            // (`INTEGER_IDS_PINNED`).
            Some(_) => None,
            None => None,
        };
        Ok(RowNodePattern {
            binding,
            id,
            labels,
            properties,
            hydrate: true,
            hydrate_ids_only: false,
            seeks: Vec::new(),
            join_on: Vec::new(),
        })
    }
}

fn lower_row_edge_path_segment(
    path: *const AstNode,
    edge_idx: u32,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<RowPattern> {
    strictly(|deferred| lower_row_edge_path_segment_deferring(path, edge_idx, parameters, deferred))
}

fn lower_row_edge_path_segment_deferring(
    path: *const AstNode,
    edge_idx: u32,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    deferred: &mut Vec<RowPredicate>,
) -> Result<RowPattern> {
    unsafe {
        let left_idx = edge_idx.saturating_mul(2);
        let rel_idx = left_idx + 1;
        let right_idx = left_idx + 2;
        let left = checked_node(sys::cypher_ast_pattern_path_get_element(path, left_idx))?;
        let rel = checked_node(sys::cypher_ast_pattern_path_get_element(path, rel_idx))?;
        let right = checked_node(sys::cypher_ast_pattern_path_get_element(path, right_idx))?;
        ensure_instance(left, sys::CYPHER_AST_NODE_PATTERN, "left node pattern")?;
        ensure_instance(rel, sys::CYPHER_AST_REL_PATTERN, "relationship pattern")?;
        ensure_instance(right, sys::CYPHER_AST_NODE_PATTERN, "right node pattern")?;

        let varlength = sys::cypher_ast_rel_pattern_get_varlength(rel);
        let hop_range = if varlength.is_null() {
            None
        } else {
            let (min_hops, max_hops) = lower_hop_bounds(varlength)?;
            if min_hops > max_hops {
                // `*3..2`, `*..0`: an empty range matches nothing (Neo4j), so
                // the clause's WHERE is false; the walk left is zero hops.
                deferred.push(RowPredicate::Compare {
                    left: RowExpression::Literal(VertexPropertyValue::Bool(true)),
                    op: RowComparisonOp::Eq,
                    right: RowExpression::Literal(VertexPropertyValue::Bool(false)),
                });
                Some((0, 0))
            } else {
                Some((min_hops, max_hops))
            }
        };
        let raw = sys::cypher_ast_rel_pattern_get_properties(rel);
        if !raw.is_null() && is_instance(raw, sys::CYPHER_AST_PARAMETER) {
            return unsupported(
                "Parameter maps cannot be used in MATCH patterns (use a literal map or WHERE instead)",
            );
        }
        // A property whose value is not a constant — `-[r:R {k: row.k}]->` —
        // means `r.k = row.k` (pattern properties are equalities), pushed to
        // `deferred` for the clause's WHERE, as a node pattern's are.
        let mut row_values = Vec::new();
        let properties = relationship_properties(rel, parameters, Some(&mut row_values), false)?;
        let mut edge_types = Vec::new();
        for idx in 0..sys::cypher_ast_rel_pattern_nreltypes(rel) {
            let edge_type = reltype_name(checked_node(sys::cypher_ast_rel_pattern_get_reltype(
                rel, idx,
            ))?)?;
            validate_component("edge_type", &edge_type)?;
            if !edge_types.contains(&edge_type) {
                edge_types.push(edge_type);
            }
        }
        let mut binding = rel_identifier(rel)?;
        // An anonymous relationship with a property map is named too: matched
        // without a name, its properties were never read and every
        // relationship failed them (`MATCH (u)-[:F {w: 3}]->(v)` found none,
        // where `[f:F {w: 3}]` found them all).
        if binding.is_none() && !properties.is_empty() {
            binding = Some(format!("{HIDDEN_BINDING_PREFIX}{rel:p}"));
        }
        let mut join_on = Vec::new();
        if !row_values.is_empty() {
            let name = binding
                .get_or_insert_with(|| format!("{HIDDEN_BINDING_PREFIX}{rel:p}"))
                .clone();
            for (property, expression) in row_values {
                // A value a row carries as it is (`row.k`, `x`, `m.k`): matched
                // per distinct value (`RowEdgePattern::join_on`).
                let other = match &expression {
                    RowExpression::Property { binding, property } => {
                        Some((binding.clone(), property.clone()))
                    }
                    RowExpression::Variable { binding } => Some((binding.clone(), String::new())),
                    _ => None,
                };
                if let Some((other, other_property)) = other {
                    join_on.push(RowJoinKey {
                        property: property.clone(),
                        other,
                        other_property,
                        expression: None,
                    });
                }
                if hop_range.is_none() {
                    deferred.push(RowPredicate::Compare {
                        left: RowExpression::Property {
                            binding: name.clone(),
                            property,
                        },
                        op: RowComparisonOp::Eq,
                        right: expression,
                    });
                    continue;
                }
                // Variable length: the property holds for every hop, and `r`
                // is the list of them, so `all(x IN r WHERE x.k = …)` is true
                // (Cypher's three-valued ALL: a null or different hop fails,
                // zero hops hold vacuously), as `lower_predicate_value` forms
                // a predicate's value.
                let hop = format!("{HIDDEN_BINDING_PREFIX}hop:{rel:p}:{property}");
                let equal = RowPredicate::Compare {
                    left: RowExpression::Property {
                        binding: hop.clone(),
                        property: property.clone(),
                    },
                    op: RowComparisonOp::Eq,
                    right: expression,
                };
                let value = RowExpression::Case {
                    branches: vec![
                        (
                            equal.clone(),
                            RowExpression::Literal(VertexPropertyValue::Bool(true)),
                        ),
                        (
                            RowPredicate::Not(Box::new(equal)),
                            RowExpression::Literal(VertexPropertyValue::Bool(false)),
                        ),
                    ],
                    default: None,
                };
                deferred.push(RowPredicate::Compare {
                    left: RowExpression::Function {
                        function: RowFunction::AllTrue,
                        arguments: vec![RowExpression::ListComprehension {
                            key: format!("\0comprehension:{hop}"),
                            variable: hop,
                            list: Box::new(RowExpression::Variable {
                                binding: name.clone(),
                            }),
                            predicate: None,
                            map: Some(Box::new(value)),
                        }],
                    },
                    op: RowComparisonOp::Eq,
                    right: RowExpression::Literal(VertexPropertyValue::Bool(true)),
                });
            }
        }
        let left_node = lower_row_node_pattern_deferring(left, parameters, deferred)?;
        let right_node = lower_row_node_pattern_deferring(right, parameters, deferred)?;
        let direction = sys::cypher_ast_rel_pattern_get_direction(rel);
        let undirected = direction == sys::cypher_rel_direction::CYPHER_REL_BIDIRECTIONAL;
        let (src, dst) = if direction == sys::cypher_rel_direction::CYPHER_REL_INBOUND {
            (right_node, left_node)
        } else {
            (left_node, right_node)
        };
        let mut edge = RowEdgePattern {
            binding,
            edge_type: String::new(),
            src,
            dst,
            properties,
            hop_range,
            skip_self_loops: false,
            distinct_endpoints: true,
            identity_needed: false,
            reversed: direction == sys::cypher_rel_direction::CYPHER_REL_INBOUND,
            join_on,
        };
        if let ([edge_type], false) = (edge_types.as_slice(), undirected) {
            edge.edge_type = edge_type.clone();
            return Ok(RowPattern::Edge(edge));
        }
        Ok(RowPattern::EdgeAlternatives(RowEdgeAlternatives {
            edge,
            edge_types: (!edge_types.is_empty()).then_some(edge_types),
            undirected,
        }))
    }
}

fn edge_metadata_from_edge_pattern(edge: &RowEdgePattern) -> EdgeMetadata {
    EdgeMetadata {
        properties: edge.properties.clone(),
    }
}

fn relationship_properties(
    rel: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    row_values: Option<&mut Vec<(String, RowExpression)>>,
    written: bool,
) -> Result<BTreeMap<String, VertexPropertyValue>> {
    unsafe {
        let properties = sys::cypher_ast_rel_pattern_get_properties(rel);
        if properties.is_null() {
            return Ok(BTreeMap::new());
        }
        if is_instance(properties, sys::CYPHER_AST_PARAMETER) {
            return map_parameter_constants(properties, parameters);
        }
        let Some(row_values) = row_values else {
            return property_map(properties, parameters, "relationship property map", written);
        };
        // Constants as properties; anything else (`f.id`) evaluated per row.
        ensure_instance(properties, sys::CYPHER_AST_MAP, "relationship property map")?;
        let mut constants = BTreeMap::new();
        for idx in 0..sys::cypher_ast_map_nentries(properties) {
            let key = prop_name(checked_node(sys::cypher_ast_map_get_key(properties, idx))?)?;
            validate_component("property", &key)?;
            let value = checked_node(sys::cypher_ast_map_get_value(properties, idx))?;
            if written && is_null_value(value) {
                continue;
            }
            match property_map_value(value, parameters) {
                Ok(constant) => {
                    constants.insert(key, constant);
                }
                Err(constant_error) => {
                    let Ok(expression) = lower_row_expression(value, parameters) else {
                        return Err(constant_error);
                    };
                    row_values.push((key, expression));
                }
            }
        }
        Ok(constants)
    }
}

/// The maximum of `*` and `*2..`: no bound in the query, so the traversal
/// runs to completion within the node's hop limit, or fails.
pub const UNBOUNDED_HOPS: u8 = u8::MAX;

fn lower_hop_range(range: *const AstNode) -> Result<(u8, u8)> {
    let (min_hops, max_hops) = lower_hop_bounds(range)?;
    if min_hops > max_hops {
        return unsupported("invalid variable-length hop range");
    }
    Ok((min_hops, max_hops))
}

/// A hop range's bounds as written, `*3..2` included.
fn lower_hop_bounds(range: *const AstNode) -> Result<(u8, u8)> {
    unsafe {
        ensure_instance(range, sys::CYPHER_AST_RANGE, "variable-length range")?;
        let start = sys::cypher_ast_range_get_start(range);
        let end = sys::cypher_ast_range_get_end(range);
        let min_hops = if start.is_null() {
            1
        } else {
            integer_u8(start, "minimum hop count")?
        };
        let max_hops = if end.is_null() {
            UNBOUNDED_HOPS
        } else {
            integer_u8(end, "maximum hop count")?
        };
        Ok((min_hops, max_hops))
    }
}

/// Runs a `_deferring` lowering where pattern properties must be constants:
/// anything it would defer to the WHERE is refused instead.
fn strictly<T>(lower: impl FnOnce(&mut Vec<RowPredicate>) -> Result<T>) -> Result<T> {
    let mut deferred = Vec::new();
    let lowered = lower(&mut deferred)?;
    if !deferred.is_empty() {
        return unsupported(
            "pattern property values must be literals or parameters here; use WHERE",
        );
    }
    Ok(lowered)
}

/// A node pattern. A property whose value is not a constant —
/// `(t:Tag {id: knownTagId})` — means `t.id = knownTagId`: that comparison is
/// pushed to `deferred` for the clause's WHERE.
fn lower_row_node_pattern_deferring(
    node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    deferred: &mut Vec<RowPredicate>,
) -> Result<RowNodePattern> {
    unsafe {
        ensure_instance(node, sys::CYPHER_AST_NODE_PATTERN, "node pattern")?;
        // Every anonymous node gets a binding no query can name: labels and
        // properties are checked through a binding's metadata, and the middle
        // node of `(a)-->()-->(b)` is what joins its two edges. Unbound, the
        // edges shared nothing and were planned as a cross join of a full edge
        // scan (the openCypher front end normalises `()` to a named node too).
        let binding =
            node_identifier(node)?.unwrap_or_else(|| format!("{HIDDEN_BINDING_PREFIX}{node:p}"));
        let mut labels = BTreeSet::new();
        for idx in 0..sys::cypher_ast_node_pattern_nlabels(node) {
            let label = checked_node(sys::cypher_ast_node_pattern_get_label(node, idx))?;
            let label = label_name(label)?;
            validate_component("label", &label)?;
            labels.insert(label);
        }
        let properties = sys::cypher_ast_node_pattern_get_properties(node);
        let properties = if properties.is_null() {
            BTreeMap::new()
        } else {
            ensure_instance(properties, sys::CYPHER_AST_MAP, "node property map")?;
            let mut constants = BTreeMap::new();
            for idx in 0..sys::cypher_ast_map_nentries(properties) {
                let key = prop_name(checked_node(sys::cypher_ast_map_get_key(properties, idx))?)?;
                validate_component("property", &key)?;
                let value = checked_node(sys::cypher_ast_map_get_value(properties, idx))?;
                if constants.contains_key(&key) {
                    return unsupported("duplicate property in map");
                }
                match scalar_property_value(value, parameters) {
                    Ok(constant) => {
                        constants.insert(key, constant);
                    }
                    Err(constant_error) => {
                        let Ok(expression) = lower_row_expression(value, parameters) else {
                            return Err(constant_error);
                        };
                        deferred.push(RowPredicate::Compare {
                            left: RowExpression::Property {
                                binding: binding.clone(),
                                property: key,
                            },
                            op: RowComparisonOp::Eq,
                            right: expression,
                        });
                    }
                }
            }
            constants
        };
        let id = match properties.get("id") {
            Some(VertexPropertyValue::Integer(id)) => pinned_vertex_id(*id),
            // A text `id` is an ordinary (indexed) property, as in Neo4j;
            // an integer one names the vertex unless ids are shared
            // (`INTEGER_IDS_PINNED`).
            Some(_) => None,
            None => None,
        };
        Ok(RowNodePattern {
            binding: Some(binding),
            id,
            labels,
            properties,
            hydrate: true,
            hydrate_ids_only: false,
            seeks: Vec::new(),
            join_on: Vec::new(),
        })
    }
}

/// A CREATE node's properties: a literal map, or a map parameter
/// (`CREATE (n $props)`), which Neo4j accepts in CREATE only.
fn row_node_properties(
    properties: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<BTreeMap<String, VertexPropertyValue>> {
    if unsafe { is_instance(properties, sys::CYPHER_AST_PARAMETER) } {
        return map_parameter_constants(properties, parameters);
    }
    property_map(properties, parameters, "node property map", true)
}

/// A map parameter's entries as stored values: constants, or lists of them.
fn map_parameter_constants(
    node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<BTreeMap<String, VertexPropertyValue>> {
    let mut constants = BTreeMap::new();
    for (key, value) in map_parameter_entries(node, parameters)? {
        validate_component("property", &key)?;
        // `CREATE (n $props)` with `props.x = null` leaves `x` unset.
        if value == null_expression() {
            continue;
        }
        let value = match value {
            RowExpression::Literal(value) => value,
            RowExpression::List(items) => storable_list(
                items
                    .into_iter()
                    .map(|item| match item {
                        RowExpression::Literal(value) => Ok(value),
                        _ => Err(unsupported_value(
                            "Property values can only be of primitive types or arrays thereof (TypeError)",
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?,
            )?,
            _ => {
                return Err(unsupported_value(
                    "Property values can only be of primitive types or arrays thereof (TypeError)",
                ))
            }
        };
        constants.insert(key, value);
    }
    Ok(constants)
}

/// A `null` literal, or a parameter whose value is `null`.
fn is_null_value(node: *const AstNode) -> bool {
    unsafe {
        is_instance(node, sys::CYPHER_AST_NULL)
            || (is_instance(node, sys::CYPHER_AST_PARAMETER)
                && parameter_name(node).is_ok_and(|name| {
                    composite_parameter_expression(&name) == Some(null_expression())
                }))
    }
}

/// A pattern's literal property map. A written one (`written`: CREATE)
/// leaves out a `null` value, as Cypher does (`CREATE ({a: 1, b: null})`
/// stores `a` only); in a pattern that matches, `{b: null}` matches nothing
/// and is left to the caller.
fn property_map(
    properties: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
    expected: &str,
    written: bool,
) -> Result<BTreeMap<String, VertexPropertyValue>> {
    unsafe {
        ensure_instance(properties, sys::CYPHER_AST_MAP, expected)?;
        let mut result = BTreeMap::new();
        let mut keys = BTreeSet::new();
        for idx in 0..sys::cypher_ast_map_nentries(properties) {
            let key = checked_node(sys::cypher_ast_map_get_key(properties, idx))?;
            let key = prop_name(key)?;
            validate_component("property", &key)?;
            if !keys.insert(key.clone()) {
                return unsupported("duplicate property in map");
            }
            let value = checked_node(sys::cypher_ast_map_get_value(properties, idx))?;
            if written && is_null_value(value) {
                continue;
            }
            if result
                .insert(key, property_map_value(value, parameters)?)
                .is_some()
            {
                return unsupported("duplicate property in map");
            }
        }
        Ok(result)
    }
}

/// A value in a pattern's property map (`CREATE (n {tags: ['a', 'b']})`):
/// a constant, or a list of constants stored as one list property — from a
/// literal or a list parameter. Elsewhere a list is an expression, not a
/// constant, so this lives apart from `scalar_property_value`.
fn property_map_value(
    node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<VertexPropertyValue> {
    unsafe {
        if is_instance(node, sys::CYPHER_AST_COLLECTION) {
            return storable_list(
                (0..sys::cypher_ast_collection_length(node))
                    .map(|idx| {
                        scalar_property_value(
                            checked_node(sys::cypher_ast_collection_get(node, idx))?,
                            parameters,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        if is_instance(node, sys::CYPHER_AST_PARAMETER)
            && parameter_value(node, parameters).is_err()
        {
            if let Some(RowExpression::List(items)) =
                composite_parameter_expression(&parameter_name(node)?)
            {
                return storable_list(
                    items
                        .into_iter()
                        .map(|item| match item {
                            RowExpression::Literal(value) => Ok(value),
                            _ => unsupported("a list property holds simple values only"),
                        })
                        .collect::<Result<Vec<_>>>()?,
                );
            }
        }
        scalar_property_value(node, parameters)
    }
}

/// A list stored as a property: one kind of simple value, no nulls (a null
/// element is refused before this, as a non-simple value).
fn storable_list(values: Vec<VertexPropertyValue>) -> Result<VertexPropertyValue> {
    VertexPropertyValue::list(values).ok_or_else(|| {
        unsupported_value(
            "a list property must hold one kind of simple value, without nulls or lists (TypeError)",
        )
    })
}

fn scalar_property_value(
    node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<VertexPropertyValue> {
    unsafe {
        if is_instance(node, sys::CYPHER_AST_PARAMETER) {
            return parameter_value(node, parameters).cloned();
        }
        if is_instance(node, sys::CYPHER_AST_INTEGER) {
            return Ok(VertexPropertyValue::Integer(integer_vertex_id(
                node, parameters,
            )?));
        }
        if is_instance(node, sys::CYPHER_AST_FLOAT) {
            let value = c_string(sys::cypher_ast_float_get_valuestr(node));
            return value
                .parse::<f64>()
                .map(|value| VertexPropertyValue::Float(QueryFloat(value)))
                .map_err(|err| parse_error(format!("invalid float literal {value}: {err}")));
        }
        if is_instance(node, sys::CYPHER_AST_STRING) {
            return Ok(VertexPropertyValue::String(c_string(
                sys::cypher_ast_string_get_value(node),
            )));
        }
        if is_instance(node, sys::CYPHER_AST_TRUE) {
            return Ok(VertexPropertyValue::Bool(true));
        }
        if is_instance(node, sys::CYPHER_AST_FALSE) {
            return Ok(VertexPropertyValue::Bool(false));
        }
        if is_instance(node, sys::CYPHER_AST_UNARY_OPERATOR) {
            let op = sys::cypher_ast_unary_operator_get_operator(node);
            let arg = checked_node(sys::cypher_ast_unary_operator_get_argument(node))?;
            let value = scalar_property_value(arg, parameters)?;
            if op == sys::CYPHER_OP_UNARY_PLUS {
                return match value {
                    VertexPropertyValue::Integer(_)
                    | VertexPropertyValue::SignedInteger(_)
                    | VertexPropertyValue::Float(_) => Ok(value),
                    _ => unsupported("unary plus requires a numeric property value"),
                };
            }
            if op == sys::CYPHER_OP_UNARY_MINUS {
                return match value {
                    VertexPropertyValue::Float(value) => {
                        Ok(VertexPropertyValue::Float(QueryFloat(-value.0)))
                    }
                    // An integer's negation is an integer: `-0` is `0`
                    // (TCK Literals2 [5]); only `-0.0` is a negative zero.
                    VertexPropertyValue::Integer(0) => Ok(VertexPropertyValue::Integer(0)),
                    VertexPropertyValue::Integer(value) => {
                        let value = if value == (1_u64 << 63) {
                            Some(i64::MIN)
                        } else {
                            i64::try_from(value).ok().and_then(i64::checked_neg)
                        };
                        value
                            .map(VertexPropertyValue::SignedInteger)
                            .ok_or_else(|| GraphError::UnsupportedQuery {
                                dialect: "OpenCypher",
                                feature: "integer literal exceeds the signed 64-bit range"
                                    .to_string(),
                            })
                    }
                    // `-(-9223372036854775808)` is past the range, as in Neo4j.
                    VertexPropertyValue::SignedInteger(i64::MIN) => {
                        unsupported("long overflow (ArithmeticError)")
                    }
                    VertexPropertyValue::SignedInteger(value) => {
                        Ok(VertexPropertyValue::Integer(value.unsigned_abs()))
                    }
                    _ => unsupported("unary minus requires a numeric property value"),
                };
            }
            return unsupported("property value unary operator must be plus or minus");
        }
        // A call on constants, such as `date('2015-07-21')`, is its value.
        if is_instance(node, sys::CYPHER_AST_APPLY_OPERATOR) {
            let lowered = lower_computed_expression(node, parameters)?;
            if let Some(RowExpression::Literal(value)) = lowered {
                return Ok(value);
            }
            if let Some(RowExpression::Function {
                function,
                arguments,
            }) = lowered
            {
                let constants = arguments
                    .iter()
                    .map(constant_value)
                    .collect::<Option<Vec<_>>>();
                if let Some(constants) = constants {
                    if let Some(value) = property_of(&function.apply(&constants)?) {
                        return Ok(value);
                    }
                }
            }
        }
        // Operators on constants, such as `1 + 1` or `'a' + 'b'`, are their
        // value (`fold_constant`). A NaN or infinite result stays refused, as
        // a non-finite parameter is, so no pattern matches on one.
        if is_instance(node, sys::CYPHER_AST_BINARY_OPERATOR) {
            if let RowExpression::Literal(value) = lower_row_expression(node, parameters)? {
                if !matches!(&value, VertexPropertyValue::Float(float) if !float.0.is_finite()) {
                    return Ok(value);
                }
            }
        }
    }
    unsupported(
        "property values support integer, float, boolean and string literals, and functions and operators of them",
    )
}

fn integer_vertex_id(
    node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<VertexId> {
    unsafe {
        if is_instance(node, sys::CYPHER_AST_PARAMETER) {
            let name = parameter_name(node)?;
            return match parameter_value_by_name(&name, parameters)? {
                VertexPropertyValue::Integer(value) => Ok(*value),
                VertexPropertyValue::SignedInteger(_) => {
                    unsupported(format!("parameter ${name} cannot be a negative node id"))
                }
                _ => unsupported(format!("parameter ${name} must be an integer")),
            };
        }
        ensure_instance(node, sys::CYPHER_AST_INTEGER, "integer literal")?;
        let value = c_string(sys::cypher_ast_integer_get_valuestr(node));
        if value.starts_with('-') {
            return unsupported("node id cannot be negative");
        }
        parse_cypher_integer(&value)
            .and_then(|value| VertexId::try_from(value).ok())
            .ok_or_else(|| parse_error(format!("invalid node id integer literal {value}")))
    }
}

/// A Cypher integer literal: decimal, `0x…` hexadecimal or `0o…` octal.
fn parse_cypher_integer(text: &str) -> Option<i128> {
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let value = if let Some(hex) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        i128::from_str_radix(hex, 16).ok()?
    } else if let Some(octal) = digits
        .strip_prefix("0o")
        .or_else(|| digits.strip_prefix("0O"))
    {
        i128::from_str_radix(octal, 8).ok()?
    } else {
        digits.parse::<i128>().ok()?
    };
    Some(if negative { -value } else { value })
}

fn window_u64_expression(
    node: *const AstNode,
    field: &str,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<u64> {
    let value = constant_integer_expression(node, field, parameters)?;
    u64::try_from(value).map_err(|_| unsupported_value(format!("{field} cannot be negative")))
}

fn window_usize_expression(
    node: *const AstNode,
    field: &str,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<usize> {
    let value = window_u64_expression(node, field, parameters)?;
    usize::try_from(value).map_err(|_| unsupported_value(format!("{field} exceeds platform usize")))
}

fn constant_integer_expression(
    node: *const AstNode,
    field: &str,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<i128> {
    unsafe {
        if is_instance(node, sys::CYPHER_AST_PARAMETER) {
            let name = parameter_name(node)?;
            return match parameter_value_by_name(&name, parameters)? {
                VertexPropertyValue::Integer(value) => Ok(i128::from(*value)),
                VertexPropertyValue::SignedInteger(value) => Ok(i128::from(*value)),
                _ => unsupported(format!("{field} parameter ${name} must be an integer")),
            };
        }
        if is_instance(node, sys::CYPHER_AST_INTEGER) {
            let value = c_string(sys::cypher_ast_integer_get_valuestr(node));
            return parse_cypher_integer(&value)
                .ok_or_else(|| parse_error(format!("invalid {field} integer literal {value}")));
        }

        if is_instance(node, sys::CYPHER_AST_UNARY_OPERATOR) {
            let op = sys::cypher_ast_unary_operator_get_operator(node);
            let arg = checked_node(sys::cypher_ast_unary_operator_get_argument(node))?;
            let value = constant_integer_expression(arg, field, parameters)?;
            if op == sys::CYPHER_OP_UNARY_PLUS {
                return Ok(value);
            }
            if op == sys::CYPHER_OP_UNARY_MINUS {
                return value.checked_neg().ok_or_else(|| {
                    unsupported_value(format!("{field} constant expression overflowed"))
                });
            }
            return unsupported(format!("{field} supports only constant integer arithmetic"));
        }

        if is_instance(node, sys::CYPHER_AST_BINARY_OPERATOR) {
            let op = sys::cypher_ast_binary_operator_get_operator(node);
            let left = checked_node(sys::cypher_ast_binary_operator_get_argument1(node))?;
            let right = checked_node(sys::cypher_ast_binary_operator_get_argument2(node))?;
            let left = constant_integer_expression(left, field, parameters)?;
            let right = constant_integer_expression(right, field, parameters)?;
            let value = if op == sys::CYPHER_OP_PLUS {
                left.checked_add(right)
            } else if op == sys::CYPHER_OP_MINUS {
                left.checked_sub(right)
            } else if op == sys::CYPHER_OP_MULT {
                left.checked_mul(right)
            } else if op == sys::CYPHER_OP_DIV {
                if right == 0 {
                    return unsupported(format!("{field} division by zero"));
                }
                left.checked_div(right)
            } else if op == sys::CYPHER_OP_MOD {
                if right == 0 {
                    return unsupported(format!("{field} modulo by zero"));
                }
                left.checked_rem(right)
            } else {
                return unsupported(format!("{field} supports only constant integer arithmetic"));
            };
            return value.ok_or_else(|| {
                unsupported_value(format!("{field} constant expression overflowed"))
            });
        }

        // Any other expression without variables, such as
        // `toInteger(ceil(1.7))` or `toInteger(rand() * 9)`: evaluated here,
        // once per execution (the parse cache keeps the syntax tree, never
        // this value), as Neo4j evaluates SKIP and LIMIT once.
        match evaluate_once(&lower_row_expression(node, parameters)?) {
            Some(
                QueryValue::Property(VertexPropertyValue::Integer(value))
                | QueryValue::Count(value),
            ) => Ok(i128::from(value)),
            Some(QueryValue::Property(VertexPropertyValue::SignedInteger(value))) => {
                Ok(i128::from(value))
            }
            Some(_) => Err(unsupported_value(format!(
                "{field} must be an integer (ArgumentError)"
            ))),
            None => unsupported(format!("{field} supports only constant integer arithmetic")),
        }
    }
}

/// The value of an expression of literals, calls and arithmetic only,
/// computed now (`rand()` included); `None` for anything reading a row, or
/// a call that fails.
fn evaluate_once(expression: &RowExpression) -> Option<QueryValue> {
    match expression {
        RowExpression::Literal(value) => Some(QueryValue::Property(value.clone())),
        RowExpression::Function {
            function,
            arguments,
        } => function
            .apply(
                &arguments
                    .iter()
                    .map(evaluate_once)
                    .collect::<Option<Vec<_>>>()?,
            )
            .ok(),
        RowExpression::Arithmetic { op, left, right } => {
            op.apply(&evaluate_once(left)?, &evaluate_once(right)?).ok()
        }
        RowExpression::List(items) => Some(QueryValue::List(
            items.iter().map(evaluate_once).collect::<Option<_>>()?,
        )),
        RowExpression::Map(entries) => Some(QueryValue::Map(
            entries
                .iter()
                .map(|(key, value)| Some((key.clone(), evaluate_once(value)?)))
                .collect::<Option<_>>()?,
        )),
        _ => None,
    }
}

fn integer_u8(node: *const AstNode, field: &str) -> Result<u8> {
    let value = integer_vertex_id(node, &BTreeMap::new())?;
    u8::try_from(value).map_err(|_| unsupported_value(format!("{field} exceeds 255")))
}

fn is_count_star(expression: *const AstNode) -> Result<bool> {
    unsafe {
        if !is_instance(expression, sys::CYPHER_AST_APPLY_ALL_OPERATOR) {
            return Ok(false);
        }
        if sys::cypher_ast_apply_all_operator_get_distinct(expression) {
            return unsupported("count(DISTINCT *) is not executable in the query engine");
        }

        let function = checked_node(sys::cypher_ast_apply_all_operator_get_func_name(expression))?;
        let function = function_name(function)?;
        Ok(function.eq_ignore_ascii_case("count"))
    }
}

fn node_id_expression_binding(expression: *const AstNode) -> Result<Option<String>> {
    match property_expression_binding(expression)? {
        Some((binding, property)) if property == "id" => Ok(Some(binding)),
        _ => Ok(None),
    }
}

fn property_expression_binding(expression: *const AstNode) -> Result<Option<(String, String)>> {
    unsafe {
        if !is_instance(expression, sys::CYPHER_AST_PROPERTY_OPERATOR) {
            return Ok(None);
        }

        let prop = checked_node(sys::cypher_ast_property_operator_get_prop_name(expression))?;
        let property = prop_name(prop)?;

        let base = checked_node(sys::cypher_ast_property_operator_get_expression(expression))?;
        if !is_instance(base, sys::CYPHER_AST_IDENTIFIER) {
            return Ok(None);
        }
        Ok(Some((identifier_name(base)?, property)))
    }
}

fn projection_column_name(
    projection: *const AstNode,
    fallback: impl Into<String>,
) -> Result<String> {
    unsafe {
        let alias = sys::cypher_ast_projection_get_alias(projection);
        if alias.is_null() {
            return Ok(fallback.into());
        }
        // libcypher-parser names an unaliased item by its text; Neo4j names
        // an unaliased map projection by its base (`n {.name}` is `n`),
        // which is the fallback. An alias the parser made starts where the
        // expression does; a written `AS` alias starts after it.
        let expression = sys::cypher_ast_projection_get_expression(projection);
        if !expression.is_null()
            && is_instance(expression, sys::CYPHER_AST_MAP_PROJECTION)
            && sys::cypher_astnode_range(alias).start.offset
                == sys::cypher_astnode_range(expression).start.offset
        {
            return Ok(fallback.into());
        }
        identifier_name(alias)
    }
}

fn node_identifier(node: *const AstNode) -> Result<Option<String>> {
    unsafe {
        let ident = sys::cypher_ast_node_pattern_get_identifier(node);
        if ident.is_null() {
            Ok(None)
        } else {
            Ok(Some(identifier_name(ident)?))
        }
    }
}

fn rel_identifier(rel: *const AstNode) -> Result<Option<String>> {
    unsafe {
        let ident = sys::cypher_ast_rel_pattern_get_identifier(rel);
        if ident.is_null() {
            Ok(None)
        } else {
            Ok(Some(identifier_name(ident)?))
        }
    }
}

fn identifier_name(node: *const AstNode) -> Result<String> {
    unsafe {
        ensure_instance(node, sys::CYPHER_AST_IDENTIFIER, "identifier")?;
        Ok(c_string(sys::cypher_ast_identifier_get_name(node)))
    }
}

fn prop_name(node: *const AstNode) -> Result<String> {
    unsafe {
        ensure_instance(node, sys::CYPHER_AST_PROP_NAME, "property name")?;
        Ok(c_string(sys::cypher_ast_prop_name_get_value(node)))
    }
}

fn label_name(node: *const AstNode) -> Result<String> {
    unsafe {
        ensure_instance(node, sys::CYPHER_AST_LABEL, "label")?;
        Ok(c_string(sys::cypher_ast_label_get_name(node)))
    }
}

fn reltype_name(node: *const AstNode) -> Result<String> {
    unsafe {
        ensure_instance(node, sys::CYPHER_AST_RELTYPE, "relationship type")?;
        Ok(c_string(sys::cypher_ast_reltype_get_name(node)))
    }
}

fn function_name(node: *const AstNode) -> Result<String> {
    unsafe {
        ensure_instance(node, sys::CYPHER_AST_FUNCTION_NAME, "function name")?;
        Ok(c_string(sys::cypher_ast_function_name_get_value(node)))
    }
}

fn parameter_name(node: *const AstNode) -> Result<String> {
    unsafe {
        ensure_instance(node, sys::CYPHER_AST_PARAMETER, "parameter")?;
        let name = c_string(sys::cypher_ast_parameter_get_name(node));
        Ok(name.trim_start_matches('$').to_string())
    }
}

fn parameter_value(
    node: *const AstNode,
    parameters: &BTreeMap<String, VertexPropertyValue>,
) -> Result<&VertexPropertyValue> {
    let name = parameter_name(node)?;
    parameter_value_by_name(&name, parameters)
}

fn parameter_value_by_name<'a>(
    name: &str,
    parameters: &'a BTreeMap<String, VertexPropertyValue>,
) -> Result<&'a VertexPropertyValue> {
    parameters
        .get(name)
        .or_else(|| parameters.get(&format!("${name}")))
        .ok_or_else(|| GraphError::MissingQueryParameter {
            dialect: "OpenCypher",
            name: name.to_string(),
        })
}

fn checked_node(node: *const AstNode) -> Result<*const AstNode> {
    if node.is_null() {
        Err(parse_error("libcypher-parser returned a null AST node"))
    } else {
        Ok(node)
    }
}

fn ensure_instance(
    node: *const AstNode,
    node_type: sys::cypher_astnode_type_t,
    expected: &str,
) -> Result<()> {
    if is_instance(node, node_type) {
        Ok(())
    } else {
        Err(parse_error(format!(
            "expected {expected}, got {}",
            node_type_name(node)
        )))
    }
}

fn is_instance(node: *const AstNode, node_type: sys::cypher_astnode_type_t) -> bool {
    if node.is_null() {
        false
    } else {
        unsafe { sys::cypher_astnode_instanceof(node, node_type) }
    }
}

fn node_type_name(node: *const AstNode) -> String {
    if node.is_null() {
        return "null".to_string();
    }
    unsafe {
        let node_type = sys::cypher_astnode_type(node);
        c_string(sys::cypher_astnode_typestr(node_type))
    }
}

fn c_string(value: *const std::os::raw::c_char) -> String {
    if value.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(value).to_string_lossy().into_owned() }
    }
}

fn unsupported<T>(feature: impl Into<String>) -> Result<T> {
    Err(unsupported_value(feature))
}

fn unsupported_value(feature: impl Into<String>) -> GraphError {
    GraphError::UnsupportedQuery {
        dialect: "OpenCypher",
        feature: feature.into(),
    }
}

fn parse_error(reason: impl Into<String>) -> GraphError {
    GraphError::QueryParse {
        dialect: "OpenCypher",
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nested(open: &str, depth: usize, core: &str, close: &str) -> String {
        format!("RETURN {}{core}{}", open.repeat(depth), close.repeat(depth))
    }

    /// Two hundred thousand levels (400 KB, well under the 1 MiB request cap)
    /// overflow libcypher-parser's C stack and abort the process.
    #[test]
    fn deeply_nested_statement_is_rejected_before_parsing() {
        let started = std::time::Instant::now();
        let error = parse_opencypher_row_query(&nested("(", 200_000, "1", ")")).unwrap_err();
        assert!(matches!(error, GraphError::QueryParse { .. }), "{error}");
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
    }

    /// libcypher-parser puts `EXPLAIN`, `PROFILE`, `CYPHER …` and `USING
    /// PERIODIC COMMIT` beside the statement body, and lowering reads only the
    /// body — so they were dropped and `EXPLAIN … DELETE` deleted.
    #[test]
    fn statement_and_query_options_are_refused_rather_than_dropped() {
        for query in [
            "EXPLAIN MATCH (u {id: 1}) DETACH DELETE u",
            "PROFILE MATCH (u {id: 1}) DETACH DELETE u",
            "EXPLAIN MATCH (u {id: 1})-[:F]->(v) RETURN v.id",
            "CYPHER 3.5 MATCH (u {id: 1})-[:F]->(v) RETURN v.id",
            "USING PERIODIC COMMIT MATCH (u {id: 1})-[:F]->(v) RETURN v.id",
        ] {
            let error = ParsedCypher::parse(query).map(drop).unwrap_err();
            assert!(
                matches!(error, GraphError::UnsupportedQuery { .. }),
                "{query}: {error}"
            );
        }
        ParsedCypher::parse("MATCH (u {id: 1})-[:F]->(v) RETURN v.id").unwrap();
    }

    /// Twenty-two levels take seconds, because the parser re-parses every
    /// nested atom that no operator follows: parse time doubles per level.
    #[test]
    fn moderately_nested_statement_is_rejected_before_its_parse_time_explodes() {
        let started = std::time::Instant::now();
        let error = parse_opencypher_row_query(&nested("(", 22, "1", ")")).unwrap_err();
        assert!(matches!(error, GraphError::QueryParse { .. }), "{error}");
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
    }

    #[test]
    fn nesting_bound_counts_every_construct_the_parser_recurses_on() {
        let limit = MAX_CYPHER_NESTING_DEPTH;
        for (open, core, close) in [
            ("(", "1", ")"),
            ("[", "1", "]"),
            ("{a: ", "1", "}"),
            ("- ", "1", ""),
            ("NOT ", "true", ""),
            ("CASE WHEN true THEN ", "1", " END"),
            ("2 ^ ", "2", ""),
        ] {
            let at_limit = nested(open, limit, core, close);
            let past_limit = nested(open, limit + 1, core, close);
            assert!(
                ensure_cypher_nesting_within_limit(&at_limit).is_ok(),
                "{at_limit}"
            );
            assert!(
                ensure_cypher_nesting_within_limit(&past_limit).is_err(),
                "{past_limit}"
            );
        }
    }

    /// Each repetition nests two levels in the parser. Counting one would let
    /// twice the limit through, and parse time doubles per level.
    #[test]
    fn nesting_bound_counts_operators_hidden_behind_keywords_and_patterns() {
        let repetitions = MAX_CYPHER_NESTING_DEPTH / 2 + 1;
        for (open, core, close) in [
            ("NOT x STARTS WITH (", "'a'", ")"),
            ("(1)--(", "1", ")"),
            ("count(DISTINCT -", "1", ")"),
            ("x[1..-", "1", "]"),
            ("CASE WHEN true THEN -(", "1", ") END"),
            ("- x =~ (", "'a'", ")"),
            ("x < -(", "1", ")"),
            ("2 ^ (a)-->(b {x: ", "1", "})"),
        ] {
            let query = nested(open, repetitions, core, close);
            assert!(
                ensure_cypher_nesting_within_limit(&query).is_err(),
                "{query}"
            );
        }
    }

    #[test]
    fn nesting_bound_ignores_what_the_parser_does_not_nest() {
        let join = |item: &str, count: usize, separator: &str| vec![item; count].join(separator);
        for query in [
            format!("RETURN {}", join("n.x", 200, " - ")),
            format!("RETURN {}", join("n.x", 200, " ^ 2 + ")),
            format!("RETURN [{}]", join("-1", 200, ", ")),
            format!(
                "MATCH (n) WHERE {} RETURN n",
                join("NOT n.x = 1", 100, " AND ")
            ),
            format!(
                "MATCH (n) WHERE {} RETURN n",
                join("n.x IS NOT NULL", 100, " OR ")
            ),
            format!("MATCH (a){} RETURN a", "-[:R]->(b)".repeat(100)),
            format!("MATCH (a){} RETURN a", "<--(b)".repeat(100)),
            format!("CREATE (a){}", "--(b)".repeat(100)),
            format!("RETURN '{}' // {}", "(".repeat(1000), "[".repeat(1000)),
            format!("RETURN 1 /* {} */", "{".repeat(1000)),
            "RETURN 1e-5 - 2E+3 - 0x1F - $p - `(`".to_string(),
        ] {
            ensure_cypher_nesting_within_limit(&query)
                .unwrap_or_else(|error| panic!("{error}: {query}"));
        }
    }

    #[test]
    fn pattern_clauses_do_not_hide_operators_in_the_expressions_around_them() {
        let minuses = "- ".repeat(MAX_CYPHER_NESTING_DEPTH + 1);
        for query in [
            format!("MATCH (a) WHERE {minuses}1 = 1 RETURN a"),
            format!("MERGE (a) ON CREATE SET a.x = {minuses}1"),
            format!("MATCH (a) RETURN {minuses}1"),
            format!("MATCH (a {{x: {minuses}1}}) RETURN a"),
        ] {
            assert!(
                ensure_cypher_nesting_within_limit(&query).is_err(),
                "{query}"
            );
        }
    }

    /// The bound exists to cap this cost: the deepest admitted statements must
    /// parse quickly, and on a 2 MiB stack, the size tokio gives a worker.
    #[test]
    fn deepest_admitted_statements_parse_within_budget_on_a_small_stack() {
        let started = std::time::Instant::now();
        std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                for (open, core, close) in [("(", "1", ")"), ("- ", "1", ""), ("NOT ", "true", "")]
                {
                    let query = nested(open, MAX_CYPHER_NESTING_DEPTH, core, close);
                    ParsedCypher::parse(&query).map(drop).unwrap();
                }
            })
            .unwrap()
            .join()
            .unwrap();
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
    }

    #[test]
    fn lowers_row_query_with_multiple_projections_where_and_order() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u {id: 1})-[:FOLLOWS]->(v) \
             WHERE v.id >= 10 AND v.id <> 12 \
             RETURN u.id AS src, v.id AS dst ORDER BY dst DESC SKIP 1 LIMIT 2",
        )
        .unwrap();
        assert_eq!(
            parsed.columns,
            vec![QueryColumn::new("src"), QueryColumn::new("dst")]
        );
        assert_eq!(
            parsed.projections,
            vec![
                RowProjection::NodeId {
                    binding: "u".to_string(),
                },
                RowProjection::NodeId {
                    binding: "v".to_string(),
                },
            ]
        );
        assert_eq!(
            parsed.order_by,
            vec![RowSort {
                expression: RowSortExpression::Column {
                    name: "dst".to_string(),
                },
                ascending: false,
            }]
        );
        assert_eq!(
            parsed.window,
            QueryWindow {
                skip: 1,
                limit: Some(2),
            }
        );
    }

    #[test]
    fn lowers_starts_with_string_predicate() {
        let parameters = BTreeMap::from([(
            "prefix".to_string(),
            VertexPropertyValue::String("thread-".to_string()),
        )]);
        let parsed = parse_opencypher_row_query_with_parameters(
            "MATCH (s:Source) WHERE s.thread_id STARTS WITH $prefix RETURN s.id",
            &parameters,
        )
        .unwrap();
        assert!(matches!(
            parsed.predicate,
            Some(RowPredicate::StartsWith {
                expression: RowExpression::Property { ref binding, ref property },
                ref prefix,
            }) if binding == "s" && property == "thread_id" && prefix == "thread-"
        ));
    }

    #[test]
    fn cached_cypher_ast_lowers_each_requests_parameters() {
        let query = "MATCH (s:Source) WHERE s.thread_id STARTS WITH $prefix RETURN s.id";
        for expected in ["first-", "second-"] {
            let parameters = BTreeMap::from([(
                "prefix".to_string(),
                VertexPropertyValue::String(expected.to_string()),
            )]);
            let parsed = parse_opencypher_row_query_with_parameters(query, &parameters).unwrap();
            assert!(matches!(
                parsed.predicate,
                Some(RowPredicate::StartsWith { ref prefix, .. }) if prefix == expected
            ));
        }
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn lowers_unwind_detach_delete_vertex_batch() {
        let parsed = parse_opencypher_unwind_batch(
            "UNWIND $vertices AS row MATCH (n {id: row.vertex}) DETACH DELETE n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.parameter, "vertices");
        assert_eq!(
            parsed.kind,
            ParsedUnwindBatchKind::DeleteVertices {
                vertex_field: "vertex".to_string(),
                detach: true,
            }
        );
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn lowers_unwind_relationship_property_delete_batch() {
        let parsed = parse_opencypher_unwind_batch(
            "UNWIND $rows AS row MATCH ()-[r:RELATES {chunk_id: row.chunk_id}]->() DELETE r",
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.parameter, "rows");
        assert_eq!(
            parsed.kind,
            ParsedUnwindBatchKind::DeleteRelationshipsByProperty {
                edge_type: "RELATES".to_string(),
                property: "chunk_id".to_string(),
                value_field: "chunk_id".to_string(),
            }
        );
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn lowers_unwind_create_between_matched_labeled_vertices() {
        let parsed = parse_opencypher_unwind_batch(
            "UNWIND $rows AS row \
             MATCH (s:Source {id: row.source_vertex}), \
                   (r:Source {id: row.related_vertex}) \
             CREATE (s)-[:FORCEFUL_RELATION]->(r)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.parameter, "rows");
        assert_eq!(
            parsed.kind,
            ParsedUnwindBatchKind::CreateEdgesBetweenLabeledVertices {
                edge_type: "FORCEFUL_RELATION".to_string(),
                source_field: "source_vertex".to_string(),
                destination_field: "related_vertex".to_string(),
                source_label: "Source".to_string(),
                destination_label: "Source".to_string(),
            }
        );
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn lowers_unwind_vertex_upsert_batch() {
        let parsed = parse_opencypher_unwind_batch(
            "UNWIND $rows AS row MERGE (n {id: row.vertex}) SET n:Source, n.source_id = row.source_id, n.active = row.active",
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.parameter, "rows");
        assert_eq!(
            parsed.kind,
            ParsedUnwindBatchKind::UpsertVertices {
                label: "Source".to_string(),
                vertex_field: "vertex".to_string(),
                property_fields: BTreeMap::from([
                    ("active".to_string(), "active".to_string()),
                    ("source_id".to_string(), "source_id".to_string()),
                ]),
                update_if_newer_by: None,
                create_only_properties: BTreeSet::new(),
            }
        );
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn lowers_guarded_unwind_vertex_upsert_batch() {
        let parsed = parse_opencypher_unwind_batch(
            "UNWIND $rows AS row MERGE (n {id: row.vertex}) SET n:Source, \
             n.created_at = row.created_at, n.updated_at = row.updated_at, \
             n.__hydradb_update_if_newer_by = row.updated_at, \
             n.__hydradb_create_only_created_at = row.created_at",
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            parsed.kind,
            ParsedUnwindBatchKind::UpsertVertices {
                label: "Source".to_string(),
                vertex_field: "vertex".to_string(),
                property_fields: BTreeMap::from([
                    ("created_at".to_string(), "created_at".to_string()),
                    ("updated_at".to_string(), "updated_at".to_string()),
                ]),
                update_if_newer_by: Some("updated_at".to_string()),
                create_only_properties: BTreeSet::from(["created_at".to_string()]),
            }
        );
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn rejects_a_guard_that_is_also_create_only() {
        let error = parse_opencypher_unwind_batch(
            "UNWIND $rows AS row MERGE (n {id: row.vertex}) SET n:Source, \
             n.updated_at = row.updated_at, \
             n.__hydradb_update_if_newer_by = row.updated_at, \
             n.__hydradb_create_only_updated_at = row.updated_at",
        )
        .unwrap_err();

        assert!(error.to_string().contains("cannot also be create-only"));
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn unwind_merge_outside_the_templates_is_left_to_the_write_path() {
        // No batch template fits; the general write pipeline upserts by id,
        // as a single MERGE with pattern properties does.
        assert_eq!(
            parse_opencypher_unwind_batch(
                "UNWIND $rows AS row MERGE (n:Source {id: row.vertex, source_id: row.source_id})",
            )
            .unwrap(),
            None
        );
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn lowers_unwind_relationship_create_batch() {
        let parsed = parse_opencypher_unwind_batch(
            "UNWIND $rows AS row \
             MATCH (s:Entity {id: row.source_vertex}), \
                   (d:Entity {id: row.destination_vertex}) \
             CREATE (s)-[:RELATES {id: row.relationship_vertex, relationship_id: row.relationship_id, chunk_id: row.chunk_id}]->(d)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.parameter, "rows");
        assert_eq!(
            parsed.kind,
            ParsedUnwindBatchKind::CreateRelationshipsBetweenLabeledVertices {
                edge_type: "RELATES".to_string(),
                source_field: "source_vertex".to_string(),
                destination_field: "destination_vertex".to_string(),
                relationship_id_field: "relationship_vertex".to_string(),
                property_fields: BTreeMap::from([
                    ("chunk_id".to_string(), "chunk_id".to_string()),
                    ("relationship_id".to_string(), "relationship_id".to_string(),),
                ]),
                source_label: "Entity".to_string(),
                destination_label: "Entity".to_string(),
            }
        );
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn lowers_guarded_unwind_relationship_merge_batch() {
        let parsed = parse_opencypher_unwind_batch(
            "UNWIND $rows AS row \
             MATCH (s:Entity {id: row.source_vertex}), \
                   (d:Entity {id: row.destination_vertex}) \
             MERGE (s)-[r:RELATES {id: row.relationship_vertex}]->(d) \
             SET r.timestamp = row.timestamp, r.valid_from = row.valid_from, \
                 r.__hydradb_update_if_newer_by = row.timestamp, \
                 r.__hydradb_create_only_valid_from = row.valid_from",
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            parsed.kind,
            ParsedUnwindBatchKind::MergeRelationshipsBetweenLabeledVertices {
                edge_type: "RELATES".to_string(),
                source_field: "source_vertex".to_string(),
                destination_field: "destination_vertex".to_string(),
                relationship_id_field: "relationship_vertex".to_string(),
                property_fields: BTreeMap::from([
                    ("timestamp".to_string(), "timestamp".to_string()),
                    ("valid_from".to_string(), "valid_from".to_string()),
                ]),
                source_label: "Entity".to_string(),
                destination_label: "Entity".to_string(),
                update_if_newer_by: Some("timestamp".to_string()),
                create_only_properties: BTreeSet::from(["valid_from".to_string()]),
            }
        );
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn lowers_unwind_relationship_merge_batch() {
        let parsed = parse_opencypher_unwind_batch(
            "UNWIND $rows AS row \
             MATCH (s:Entity {id: row.source_vertex}), \
                   (d:Entity {id: row.destination_vertex}) \
             MERGE (s)-[r:RELATES {id: row.relationship_vertex}]->(d) \
             SET r.relationship_id = row.relationship_id, r.chunk_id = row.chunk_id",
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.parameter, "rows");
        assert_eq!(
            parsed.kind,
            ParsedUnwindBatchKind::MergeRelationshipsBetweenLabeledVertices {
                edge_type: "RELATES".to_string(),
                source_field: "source_vertex".to_string(),
                destination_field: "destination_vertex".to_string(),
                relationship_id_field: "relationship_vertex".to_string(),
                property_fields: BTreeMap::from([
                    ("chunk_id".to_string(), "chunk_id".to_string()),
                    ("relationship_id".to_string(), "relationship_id".to_string()),
                ]),
                source_label: "Entity".to_string(),
                destination_label: "Entity".to_string(),
                update_if_newer_by: None,
                create_only_properties: BTreeSet::new(),
            }
        );
    }

    #[cfg(feature = "client-api")]
    #[test]
    fn relationship_merge_keys_beyond_id_are_not_a_batch() {
        // The batch keys a relationship MERGE by `id` alone; a pattern that
        // matches on more is the write path's, which matches all of them.
        assert_eq!(
            parse_opencypher_unwind_batch(
                "UNWIND $rows AS row \
                 MATCH (s:Entity {id: row.source_vertex}), \
                       (d:Entity {id: row.destination_vertex}) \
                 MERGE (s)-[r:RELATES {id: row.relationship_vertex, chunk_id: row.chunk_id}]->(d)",
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn lowers_distinct_row_query() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u {id: 1})-[:FOLLOWS]->(v) RETURN DISTINCT u.id AS src",
        )
        .unwrap();
        assert!(parsed.distinct);
        assert_eq!(parsed.columns, vec![QueryColumn::new("src")]);

        let err = parse_opencypher_row_query(
            "MATCH (u {id: 1})-[:FOLLOWS]->(v) RETURN DISTINCT u.id ORDER BY v.id",
        )
        .unwrap_err();
        assert!(matches!(err, GraphError::UnsupportedQuery { .. }));
    }

    #[test]
    fn lowers_row_query_with_labels_properties_and_property_projection() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u:User {active: true})-[:FOLLOWS]->(v:User {age: 42}) \
             RETURN u.name AS src, v.age AS age ORDER BY v.age DESC",
        )
        .unwrap();
        assert_eq!(parsed.patterns.len(), 1);
        let RowPattern::Edge(pattern) = &parsed.patterns[0] else {
            panic!("expected edge row pattern");
        };
        assert_eq!(pattern.src.labels, BTreeSet::from(["User".to_string()]));
        assert_eq!(
            pattern.src.properties.get("active"),
            Some(&VertexPropertyValue::Bool(true))
        );
        assert_eq!(
            pattern.dst.properties.get("age"),
            Some(&VertexPropertyValue::Integer(42))
        );
        assert_eq!(
            parsed.projections,
            vec![
                RowProjection::Property {
                    binding: "u".to_string(),
                    property: "name".to_string(),
                },
                RowProjection::Property {
                    binding: "v".to_string(),
                    property: "age".to_string(),
                },
            ]
        );
        assert_eq!(
            parsed.order_by,
            vec![RowSort {
                expression: RowSortExpression::Property {
                    binding: "v".to_string(),
                    property: "age".to_string(),
                },
                ascending: false,
            }]
        );
    }

    #[test]
    fn lowers_row_query_with_relationship_properties_and_projection() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u {id: 1})-[r:FOLLOWS {since: 2020, close: true}]->(v) \
             RETURN r.since AS since, v.id AS dst ORDER BY r.since DESC",
        )
        .unwrap();
        assert_eq!(parsed.patterns.len(), 1);
        let RowPattern::Edge(pattern) = &parsed.patterns[0] else {
            panic!("expected edge row pattern");
        };
        assert_eq!(pattern.binding.as_deref(), Some("r"));
        assert_eq!(
            pattern.properties.get("since"),
            Some(&VertexPropertyValue::Integer(2020))
        );
        assert_eq!(
            pattern.properties.get("close"),
            Some(&VertexPropertyValue::Bool(true))
        );
        assert_eq!(
            parsed.projections,
            vec![
                RowProjection::Property {
                    binding: "r".to_string(),
                    property: "since".to_string(),
                },
                RowProjection::NodeId {
                    binding: "v".to_string(),
                },
            ]
        );
        assert_eq!(
            parsed.order_by,
            vec![RowSort {
                expression: RowSortExpression::Property {
                    binding: "r".to_string(),
                    property: "since".to_string(),
                },
                ascending: false,
            }]
        );
        assert_eq!(
            parsed.columns,
            vec![QueryColumn::new("since"), QueryColumn::new("dst")]
        );
    }

    #[test]
    fn lowers_node_only_row_query() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u:User {active: true}) RETURN u.name AS name ORDER BY u.name",
        )
        .unwrap();
        assert_eq!(parsed.patterns.len(), 1);
        let RowPattern::Node(node) = &parsed.patterns[0] else {
            panic!("expected node row pattern");
        };
        assert_eq!(node.binding.as_deref(), Some("u"));
        assert_eq!(node.labels, BTreeSet::from(["User".to_string()]));
        assert_eq!(
            node.properties.get("active"),
            Some(&VertexPropertyValue::Bool(true))
        );
        assert_eq!(
            parsed.projections,
            vec![RowProjection::Property {
                binding: "u".to_string(),
                property: "name".to_string(),
            }]
        );
    }

    #[test]
    fn lowers_multi_match_row_query_as_pattern_pipeline() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u:User {id: 1})-[:FOLLOWS]->(v) \
             MATCH (v)-[:POSTED]->(p:Post) \
             WHERE p.score >= 10 \
             RETURN u.id AS user, p.id AS post ORDER BY post",
        )
        .unwrap();
        assert_eq!(parsed.patterns.len(), 2);
        let RowPattern::Edge(first) = &parsed.patterns[0] else {
            panic!("expected first edge row pattern");
        };
        let RowPattern::Edge(second) = &parsed.patterns[1] else {
            panic!("expected second edge row pattern");
        };
        assert_eq!(first.src.binding.as_deref(), Some("u"));
        assert_eq!(first.dst.binding.as_deref(), Some("v"));
        assert_eq!(second.src.binding.as_deref(), Some("v"));
        assert_eq!(second.dst.binding.as_deref(), Some("p"));
        assert!(parsed.predicate.is_some());
        assert_eq!(
            parsed.columns,
            vec![QueryColumn::new("user"), QueryColumn::new("post")]
        );
    }

    /// WHERE equality on a MATCH's own node becomes a pattern constraint the
    /// planner can seek on; anything that does not hold for every row stays
    /// only in the WHERE.
    #[test]
    fn where_equality_conjuncts_seed_their_node_patterns() {
        let node = |query: &str, binding: &str| {
            let parameters = BTreeMap::from([(
                "city".to_string(),
                VertexPropertyValue::String("c9".to_string()),
            )]);
            let parsed = parse_opencypher_row_query_with_parameters(query, &parameters).unwrap();
            parsed
                .pattern_groups
                .iter()
                .flat_map(|group| group.patterns.iter())
                .flat_map(|pattern| match pattern {
                    RowPattern::Node(node) => vec![node.clone()],
                    RowPattern::Edge(edge)
                    | RowPattern::EdgeAlternatives(RowEdgeAlternatives { edge, .. }) => {
                        vec![edge.src.clone(), edge.dst.clone()]
                    }
                })
                .find(|node| node.binding.as_deref() == Some(binding))
                .unwrap()
        };
        let city = |value: &str| {
            BTreeMap::from([(
                "city".to_string(),
                VertexPropertyValue::String(value.to_string()),
            )])
        };

        let a = node(
            "MATCH (a:P)-[:T]->(b) WHERE a.city = 'c16' AND b.age > 3 RETURN count(*) AS n",
            "a",
        );
        assert_eq!(a.properties, city("c16"));
        assert!(a.hydrate);
        assert_eq!(
            node("MATCH (a)-[:T]->(b) WHERE 'c3' = a.city RETURN b", "a").properties,
            city("c3")
        );
        assert_eq!(
            node("MATCH (a)-[:T]->(b) WHERE a.city = $city RETURN b", "a").properties,
            city("c9")
        );
        assert_eq!(
            node("MATCH (a)-[:T]->(b) WHERE a.id = 7 RETURN b", "a").id,
            Some(7)
        );

        // Not true of every row, so not a constraint.
        for query in [
            "MATCH (a)-[:T]->(b) WHERE a.city = 'x' OR a.age = 1 RETURN b",
            "MATCH (a)-[:T]->(b) WHERE NOT a.city = 'x' RETURN b",
            "MATCH (a)-[:T]->(b) WHERE a.city <> 'x' RETURN b",
            "MATCH (a)-[:T]->(b) WHERE a.city = b.city RETURN b",
        ] {
            let a = node(query, "a");
            assert!(a.properties.is_empty() && a.id.is_none(), "{query}");
        }
        // IN lists and numeric comparisons become seeks, from either side;
        // anything not true of every row does not.
        let seeks = |query: &str| node(query, "a").seeks;
        assert_eq!(
            seeks("MATCH (a:P)-[:T]->(b) WHERE a.city IN ['x', 'y'] AND b.age >= 4 RETURN b"),
            vec![RowPropertySeek::In {
                property: "city".to_string(),
                values: vec![
                    VertexPropertyValue::String("x".to_string()),
                    VertexPropertyValue::String("y".to_string()),
                ],
            }]
        );
        let range =
            |property: &str, value: u64, lower: bool, inclusive: bool| RowPropertySeek::Range {
                property: property.to_string(),
                bound: RowRangeBound {
                    value: VertexPropertyValue::Integer(value),
                    lower,
                    inclusive,
                },
            };
        assert_eq!(
            seeks("MATCH (a:P)-[:T]->(b) WHERE a.age < 20 RETURN b"),
            vec![range("age", 20, false, false)]
        );
        assert_eq!(
            seeks("MATCH (a:P)-[:T]->(b) WHERE 20 <= a.age RETURN b"),
            vec![range("age", 20, true, true)]
        );
        assert_eq!(
            seeks("MATCH (a:P)-[:T]->(b) WHERE a.id < 100 RETURN b"),
            vec![range("id", 100, false, false)]
        );
        for query in [
            "MATCH (a:P)-[:T]->(b) WHERE a.age < 20 OR a.age > 50 RETURN b",
            "MATCH (a:P)-[:T]->(b) WHERE NOT a.age < 20 RETURN b",
            "MATCH (a:P)-[:T]->(b) WHERE a.age <> 20 RETURN b",
            "MATCH (a:P)-[:T]->(b) WHERE a.name < 'm' RETURN b",
        ] {
            assert!(seeks(query).is_empty(), "{query}");
        }

        // An OPTIONAL MATCH's WHERE decides whether it matches, not which rows
        // exist; it is left as it was.
        let b = node(
            "MATCH (a {id: 1}) OPTIONAL MATCH (a)-[:T]->(b) WHERE b.x = 1 RETURN b",
            "b",
        );
        assert!(b.properties.is_empty());
    }

    /// A node's labels and properties are loaded only when something reads
    /// them: its own pattern, or a property, value, sort or predicate.
    #[test]
    fn hydrates_only_nodes_whose_metadata_is_read() {
        let hydrated = |query: &str| {
            let parsed = parse_opencypher_row_query(query).unwrap();
            let mut names = Vec::new();
            for pattern in &parsed.patterns {
                if let RowPattern::Edge(edge) = pattern {
                    for node in [&edge.src, &edge.dst] {
                        if node.hydrate {
                            names.push(node.binding.clone().unwrap_or_default());
                        }
                    }
                }
            }
            names.sort();
            names.dedup();
            names
        };
        let none: Vec<String> = Vec::new();
        let names = |names: &[&str]| {
            names
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            hydrated("MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) RETURN count(*) AS n"),
            none
        );
        // `n.id` reads the node: a node with no integer id answers with its
        // stored `id` property (a text id), so it needs the metadata.
        assert_eq!(
            hydrated("MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) RETURN c.id AS id, b.id AS b"),
            names(&["b", "c"])
        );
        assert_eq!(
            hydrated("MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) RETURN c.name AS n"),
            names(&["c"])
        );
        // Only the id read: integer ids answer without the metadata.
        let ids_only = |query: &str| {
            let parsed = parse_opencypher_row_query(query).unwrap();
            let mut names = Vec::new();
            for pattern in &parsed.patterns {
                if let RowPattern::Edge(edge) = pattern {
                    for node in [&edge.src, &edge.dst] {
                        if node.hydrate_ids_only {
                            names.push(node.binding.clone().unwrap_or_default());
                        }
                    }
                }
            }
            names.sort();
            names.dedup();
            names
        };
        assert_eq!(
            ids_only(
                "MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) RETURN c.id AS id, b.id AS b ORDER BY b.id"
            ),
            names(&["b", "c"])
        );
        assert_eq!(
            ids_only("MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) RETURN c.id AS id, c.name AS n, b"),
            none
        );
        assert_eq!(
            ids_only("MATCH (a {id: 1})-[:T]->(b) WHERE b.x > 1 RETURN b.id"),
            none
        );
        // `:Person` is the pattern's own constraint, which the executor
        // checks (or proves by its access path); nothing else reads `b`.
        assert_eq!(
            hydrated("MATCH (a {id: 1})-[:T]->(b:Person)-[:T]->(c) RETURN count(*) AS n"),
            none
        );
        assert_eq!(
            hydrated("MATCH (a {id: 1})-[:T]->(b)-[:T]->(c) WHERE b.age > 3 RETURN c"),
            names(&["b", "c"])
        );
        assert_eq!(
            hydrated("MATCH (a {id: 1})-[:T]->(b) RETURN count(b) AS n ORDER BY n"),
            none,
            "count of a bare variable counts identities"
        );
        assert_eq!(
            hydrated("MATCH (a {id: 1})-[:T]->(b) RETURN collect(b) AS n"),
            names(&["b"]),
            "a bare variable may become a whole node"
        );
        assert_eq!(
            hydrated(
                "MATCH (a {id: 1})-[:T]->(b) WITH b ORDER BY toLower(b.name) RETURN b.id AS id"
            ),
            names(&["b"])
        );
    }

    #[test]
    fn lowers_passthrough_with_row_query() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u {id: 1})-[r:FOLLOWS]->(v) WITH u, r, v \
             MATCH (v)-[:POSTED]->(p) RETURN p.id AS post",
        )
        .unwrap();
        assert_eq!(parsed.patterns.len(), 2);
        let RowPattern::Edge(first) = &parsed.patterns[0] else {
            panic!("expected first edge row pattern");
        };
        assert_eq!(first.binding.as_deref(), Some("r"));
        assert_eq!(parsed.columns, vec![QueryColumn::new("post")]);

        // Dropping bindings makes the WITH a stage; the MATCH after it runs
        // from the stage's rows.
        let staged = parse_opencypher_row_query(
            "MATCH (u {id: 1})-[r:FOLLOWS]->(v) WITH v \
             MATCH (v)-[:POSTED]->(p) RETURN p.id",
        )
        .unwrap();
        assert_eq!(staged.patterns.len(), 1);
        assert_eq!(staged.with_stages.len(), 1);
        assert_eq!(staged.with_stages[0].then_match.len(), 1);
    }

    #[test]
    fn lowers_optional_match_as_left_join_group() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u:User) OPTIONAL MATCH (u)-[:FOLLOWS]->(v) WHERE v.id <> 99 \
             RETURN u.id AS user, v.id AS followed ORDER BY user",
        )
        .unwrap();
        assert_eq!(parsed.pattern_groups.len(), 2);
        assert!(!parsed.pattern_groups[0].optional);
        assert!(parsed.pattern_groups[1].optional);
        assert!(parsed.pattern_groups[1].predicate.is_some());
        assert_eq!(
            parsed.columns,
            vec![QueryColumn::new("user"), QueryColumn::new("followed")]
        );
    }

    #[test]
    fn lowers_union_row_query_arms() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u:User) RETURN u.id AS id \
             UNION ALL MATCH (m:Moderator) RETURN m.id AS id",
        )
        .unwrap();
        assert!(parsed.union_all);
        assert_eq!(parsed.union_arms.len(), 1);
        assert_eq!(parsed.columns, vec![QueryColumn::new("id")]);
        assert_eq!(parsed.union_arms[0].columns, vec![QueryColumn::new("id")]);

        let windowed = parse_opencypher_row_query(
            "MATCH (u:User) RETURN u.id AS id ORDER BY id DESC LIMIT 2 \
			 UNION ALL MATCH (m:Moderator) RETURN m.id AS id ORDER BY id LIMIT 1",
        )
        .unwrap();
        assert_eq!(windowed.window.limit, Some(2));
        assert_eq!(windowed.union_arms[0].window.limit, Some(1));
        assert!(!windowed.order_by.is_empty());
        assert!(!windowed.union_arms[0].order_by.is_empty());

        let mismatch = parse_opencypher_row_query(
            "MATCH (u:User) RETURN u.id AS id \
             UNION MATCH (m:Moderator) RETURN m.id AS other",
        )
        .unwrap_err();
        assert!(matches!(mismatch, GraphError::UnsupportedQuery { .. }));
    }

    #[test]
    fn lowers_large_union_path_arms_independently() {
        fn path_arm(parameter: &str) -> String {
            let mut query =
                format!("MATCH (n0:Entity{{name:${parameter},tenant_id:$t,sub_tenant_id:$u}})");
            for hop in 0..3 {
                query.push_str(&format!(
                    "-[r{hop}:RELATES]->(n{}:Entity{{tenant_id:$t,sub_tenant_id:$u}})",
                    hop + 1
                ));
            }
            let mut projections = Vec::new();
            for node in 0..=3 {
                for (index, property) in ["name", "type", "identifier", "entity_id", "namespace"]
                    .iter()
                    .enumerate()
                {
                    if node == 0 && *property == "name" {
                        projections.push("n0.name".to_string());
                    } else {
                        projections.push(format!(
                            "n{node}.{property} AS n{node}{}",
                            char::from(b'a' + u8::try_from(index).unwrap())
                        ));
                    }
                }
            }
            for hop in 0..3 {
                for (index, property) in [
                    "canonical_relation",
                    "raw_relation",
                    "chunk_id",
                    "relationship_id",
                    "timestamp",
                    "metadata",
                ]
                .iter()
                .enumerate()
                {
                    projections.push(format!(
                        "r{hop}.{property} AS r{hop}{}",
                        char::from(b'a' + u8::try_from(index).unwrap())
                    ));
                }
            }
            query.push_str(" RETURN ");
            query.push_str(&projections.join(","));
            query.push_str(" LIMIT 50");
            query
        }

        let mut parameters = BTreeMap::from([
            (
                "t".to_string(),
                VertexPropertyValue::String("tenant".to_string()),
            ),
            (
                "u".to_string(),
                VertexPropertyValue::String("collection".to_string()),
            ),
        ]);
        let mut arms = Vec::new();
        for index in 0..10 {
            let parameter = format!("batch_value_{index}");
            parameters.insert(
                parameter.clone(),
                VertexPropertyValue::String(format!("entity-{index}")),
            );
            arms.push(path_arm(&parameter));
        }
        let query = arms.join(" UNION ALL ");

        let parsed = parse_opencypher_row_query_with_parameters(&query, &parameters).unwrap();
        assert!(parsed.union_all);
        assert_eq!(parsed.union_arms.len(), 9);
        assert_eq!(parsed.columns.len(), 38);
        assert_eq!(
            classify_opencypher_query_access(&query).unwrap(),
            OpenCypherQueryAccess::Read
        );
    }

    #[test]
    fn call_subqueries_authorize_by_their_outer_clauses() {
        for (query, access) in [
            (
                "MATCH (n) CALL (n) { MATCH (n)-->(m) RETURN m.x AS v UNION MATCH (n)<--(m) RETURN m.x AS v } RETURN v",
                Some(OpenCypherQueryAccess::Read),
            ),
            (
                "MATCH (n) CALL (n) { MATCH (n)-->(m) RETURN count(m) AS c } SET n.c = c",
                Some(OpenCypherQueryAccess::Write),
            ),
            // Writes inside are refused, not authorized as a read.
            ("MATCH (n) CALL (n) { CREATE (m) RETURN m } RETURN m", None),
        ] {
            let classified = classify_opencypher_query_access(query).ok();
            let lowered = parse_opencypher_row_query(query);
            assert_eq!(classified, access, "{query}");
            if access != Some(OpenCypherQueryAccess::Read) {
                assert!(lowered.is_err(), "{query}");
            }
        }
    }

    /// libcypher-parser's buffer entry point garbles statements past 1 KiB;
    /// a ~3 KiB statement, and one with a long string, must parse whole.
    #[test]
    fn statements_longer_than_a_parser_chunk_parse_whole() {
        let projections = (0..200)
            .map(|i| format!("n.p{i} AS a{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let query = format!("MATCH (n:L) RETURN {projections}");
        assert!(query.len() > 2_048);
        let parsed = parse_opencypher_row_query_with_parameters(&query, &BTreeMap::new()).unwrap();
        assert_eq!(parsed.columns.len(), 200);
        assert_eq!(parsed.columns[199].name, "a199");
        let long = "x".repeat(5_000);
        let query = format!("MATCH (n:L) WHERE n.name = '{long}' RETURN n.id AS id");
        parse_opencypher_row_query_with_parameters(&query, &BTreeMap::new()).unwrap();
    }

    #[test]
    fn top_level_union_splitter_ignores_nested_and_quoted_tokens() {
        let query = "MATCH (n {text: 'UNION ALL', `UNION`: 1}) RETURN n.id AS id \
                     UNION /* separator */ ALL \
                     MATCH (m {text: \"UNION\"}) RETURN m.id AS id";
        let union = split_top_level_union(query).unwrap().unwrap();
        assert!(union.union_all);
        assert_eq!(union.arms.len(), 2);
        assert!(union.arms[0].contains("'UNION ALL'"));
        assert!(union.arms[1].contains("\"UNION\""));

        assert!(
            split_top_level_union("CALL { RETURN 1 UNION ALL RETURN 2 } RETURN 3")
                .unwrap()
                .is_none()
        );
        assert!(
            split_top_level_union("MATCH (n) WHERE n.union = $union RETURN n.union AS value")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn lowers_multi_edge_path_as_joinable_edge_patterns() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u {id: 1})-[:FOLLOWS]->(v)-[:POSTED]->(p) \
             RETURN u.id, v.id, p.id",
        )
        .unwrap();
        assert_eq!(parsed.patterns.len(), 2);
        let RowPattern::Edge(first) = &parsed.patterns[0] else {
            panic!("expected first edge row pattern");
        };
        let RowPattern::Edge(second) = &parsed.patterns[1] else {
            panic!("expected second edge row pattern");
        };
        assert_eq!(first.edge_type, "FOLLOWS");
        assert_eq!(first.src.id, Some(1));
        assert_eq!(first.dst.binding.as_deref(), Some("v"));
        assert_eq!(second.edge_type, "POSTED");
        assert_eq!(second.src.binding.as_deref(), Some("v"));
        assert_eq!(second.dst.binding.as_deref(), Some("p"));
    }

    #[test]
    fn lowers_grouped_aggregate_row_query() {
        let parsed = parse_opencypher_row_query(
            "MATCH (u)-[:FOLLOWS]->(v)-[:POSTED]->(p:Post) \
             RETURN u.id AS user, count(*) AS posts, sum(p.score) AS score, \
             avg(p.score) AS avg_score, collect(p.id) AS post_ids ORDER BY posts DESC",
        )
        .unwrap();
        assert_eq!(
            parsed.columns,
            vec![
                QueryColumn::new("user"),
                QueryColumn::new("posts"),
                QueryColumn::new("score"),
                QueryColumn::new("avg_score"),
                QueryColumn::new("post_ids"),
            ]
        );
        assert_eq!(
            parsed.projections,
            vec![
                RowProjection::NodeId {
                    binding: "u".to_string(),
                },
                RowProjection::CountAll,
                RowProjection::Aggregate {
                    function: RowAggregateFunction::Sum,
                    expression: RowExpression::Property {
                        binding: "p".to_string(),
                        property: "score".to_string(),
                    },
                },
                RowProjection::Aggregate {
                    function: RowAggregateFunction::Avg,
                    expression: RowExpression::Property {
                        binding: "p".to_string(),
                        property: "score".to_string(),
                    },
                },
                RowProjection::Aggregate {
                    function: RowAggregateFunction::Collect,
                    expression: RowExpression::NodeId {
                        binding: "p".to_string(),
                    },
                },
            ]
        );
    }

    #[test]
    fn lowers_mutation_queries() {
        let parsed = parse_opencypher_mutation_query_with_parameters(
            "MATCH (u {id: 1})-[r:FOLLOWS]->(v {id: 2}) \
             SET u.active = true, v:Moderator REMOVE v.name DELETE r",
            &BTreeMap::new(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.patterns.len(), 1);
        let RowPattern::Edge(edge) = &parsed.patterns[0] else {
            panic!("expected edge pattern");
        };
        assert_eq!(edge.binding.as_deref(), Some("r"));
        assert_eq!(edge.edge_type, "FOLLOWS");
        assert_eq!(edge.src.binding.as_deref(), Some("u"));
        assert_eq!(edge.dst.binding.as_deref(), Some("v"));
        assert_eq!(
            parsed.actions,
            vec![
                RowMutationAction::SetProperty {
                    binding: "u".to_string(),
                    property: "active".to_string(),
                    value: VertexPropertyValue::Bool(true),
                },
                RowMutationAction::SetLabels {
                    binding: "v".to_string(),
                    labels: BTreeSet::from(["Moderator".to_string()]),
                },
                RowMutationAction::RemoveProperty {
                    binding: "v".to_string(),
                    property: "name".to_string(),
                },
                RowMutationAction::DeleteBinding {
                    binding: "r".to_string(),
                    detach: false,
                },
            ]
        );

        let merge = parse_opencypher_mutation_query_with_parameters(
            "MERGE (u:User {id: 1})-[:FOLLOWS]->(v {id: 2})",
            &BTreeMap::new(),
        )
        .unwrap()
        .unwrap();
        // The whole pattern is merged: each node by its `id` (a property,
        // kept in the slot), the relationship only between nodes it joins.
        assert_eq!(
            merge.actions,
            vec![RowMutationAction::CreateGraph(CreateGraphPlan {
                nodes: vec![
                    (
                        CreateNodeRef::Merged,
                        VertexMetadata::default()
                            .with_label("User")
                            .with_property("id", VertexPropertyValue::Integer(1)),
                    ),
                    (
                        CreateNodeRef::Merged,
                        VertexMetadata::default()
                            .with_property("id", VertexPropertyValue::Integer(2)),
                    ),
                ],
                extra_properties_set: 0,
                conditional: BTreeMap::new(),
                edges: vec![CreateGraphEdge {
                    binding: None,
                    edge_type: "FOLLOWS".to_string(),
                    src: 0,
                    dst: 1,
                    set: EdgeMetadata::default(),
                    metadata: EdgeMetadata::default(),
                    merge: true,
                    introduced: [true, true],
                }],
                bindings: BTreeMap::from([("u".to_string(), 0), ("v".to_string(), 1)]),
                rows_unread: false,
            })]
        );
    }

    #[test]
    fn lowers_full_signed_integer_literal_range() {
        let parsed = parse_opencypher_row_query(
            "MATCH (n:Score {score: -9223372036854775808}) RETURN n.score",
        )
        .unwrap();
        let RowPattern::Node(node) = &parsed.patterns[0] else {
            panic!("expected node pattern");
        };
        assert_eq!(
            node.properties.get("score"),
            Some(&VertexPropertyValue::SignedInteger(i64::MIN))
        );
    }

    /// The fingerprint's two load-bearing properties, and nothing more: it is
    /// the same for two runs of the same shape, and it never contains a value.
    #[test]
    fn query_fingerprint_is_stable_across_values_and_formatting() {
        let a = query_shape_fingerprint("MATCH (n:Person) WHERE n.id = 42 RETURN n.name");
        let b = query_shape_fingerprint("MATCH (n:Person)\n  WHERE n.id = 7\n  RETURN n.name");
        assert_eq!(
            a, b,
            "literal values and whitespace must not fork the shape"
        );

        let quoted =
            query_shape_fingerprint("MATCH (n:Person) WHERE n.email = 'a@b.test' RETURN n");
        let other = query_shape_fingerprint("MATCH (n:Person) WHERE n.email = 'c@d.test' RETURN n");
        assert_eq!(quoted, other);

        let different = query_shape_fingerprint("MATCH (n:Company) WHERE n.id = 42 RETURN n.name");
        assert_ne!(a, different, "a different label is a different shape");

        // A literal list's length must not fork the shape either, or every
        // batch size becomes its own row in the dashboard.
        assert_eq!(
            query_shape_fingerprint("MATCH (n) WHERE n.id IN [1, 2] RETURN n"),
            query_shape_fingerprint("MATCH (n) WHERE n.id IN [1, 2, 3, 4, 5] RETURN n")
        );

        // Safe to log unredacted: the normalised shape carries no value.
        let shape =
            normalize_query_shape("MATCH (n) WHERE n.email = 'secret@example.test' RETURN n");
        assert!(!shape.contains("secret"), "shape leaked a literal: {shape}");
        assert_eq!(shape, "MATCH (n) WHERE n.email = ? RETURN n");
    }

    #[test]
    fn query_fingerprint_survives_an_unparseable_statement() {
        // The root span opens before anything is parsed, so the fingerprint has
        // to exist for text the parser will reject.
        assert_eq!(
            opencypher_query_fingerprint("MATCH ((("),
            query_shape_fingerprint("MATCH ((("),
        );
    }
}

#[cfg(test)]
mod union_split_tests {
    use super::*;

    fn union_arms(query: &str) -> Option<Vec<&str>> {
        split_top_level_union(query)
            .expect("query splits")
            .map(|union| union.arms)
    }

    #[test]
    fn property_named_union_is_not_a_separator() {
        assert_eq!(union_arms("MATCH (n {id: 1}) RETURN n.union"), None);
        assert_eq!(union_arms("MATCH (n {id: 1}) RETURN n . union"), None);
    }

    #[test]
    fn comment_between_dot_and_union_is_not_a_separator() {
        assert_eq!(
            union_arms("MATCH (n {id: 1}) RETURN n./* comment */union"),
            None
        );
        assert_eq!(
            union_arms("MATCH (n {id: 1}) RETURN n. /* a */ /* b */ union"),
            None
        );
        assert_eq!(
            union_arms("MATCH (n {id: 1}) RETURN n.// comment\nunion"),
            None
        );
        assert_eq!(union_arms("MATCH (n:/* comment */union) RETURN n.id"), None);
        assert_eq!(
            union_arms("MATCH (n {id: 1}) RETURN $/* comment */union"),
            None
        );
    }

    #[test]
    fn comment_between_union_and_dot_is_not_a_separator() {
        assert_eq!(
            union_arms("MATCH (union {id: 1}) RETURN union/* comment */.id"),
            None
        );
    }

    #[test]
    fn comments_around_a_real_union_still_split() {
        assert_eq!(
            union_arms("MATCH (a {id: 1}) RETURN a.id /* left */ UNION /* right */ MATCH (b {id: 2}) RETURN b.id"),
            Some(vec![
                "MATCH (a {id: 1}) RETURN a.id /* left */",
                "/* right */ MATCH (b {id: 2}) RETURN b.id"
            ])
        );
        assert_eq!(
            union_arms("MATCH (a {id: 1}) RETURN a.name /* n. */ UNION ALL MATCH (b {id: 2}) RETURN b.name"),
            Some(vec!["MATCH (a {id: 1}) RETURN a.name /* n. */", "MATCH (b {id: 2}) RETURN b.name"])
        );
    }
}
