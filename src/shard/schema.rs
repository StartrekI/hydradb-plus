//! Indexes and uniqueness constraints a client declared (`CREATE INDEX`,
//! `CREATE CONSTRAINT … IS UNIQUE`), stored per cell as schema rules.
//!
//! Every property is indexed as it is written whatever the rules say, so an
//! index rule changes no lookup: it is a record `SHOW INDEXES` lists and DDL
//! checks names and duplicates against, as in Neo4j. A uniqueness rule is
//! enforced: every change to a vertex's labels or properties goes through
//! `write_vertex_metadata_txn`, which checks the cell's uniqueness rules
//! (`unique_rules_txn`) with reads of the same serializable transaction, so a
//! concurrent duplicate conflicts at commit instead of slipping past.

use std::collections::VecDeque;

use super::*;
use crate::core::state::CountedTxnWrites as _;
use crate::query::cypher_rewrite::{SchemaDdl, SchemaIndexType, SchemaTarget};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SchemaRuleKind {
    Index,
    Constraint,
}

/// One index or constraint. A constraint owns an index of its own name.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SchemaRule {
    pub(crate) id: u64,
    pub(crate) name: String,
    pub(crate) kind: SchemaRuleKind,
    /// An index's type; a constraint's owned index is a range index.
    pub(crate) index_type: SchemaIndexType,
    pub(crate) target: SchemaTarget,
    /// A constraint's owned index id; 0 for an index.
    pub(crate) owned_index_id: u64,
}

/// The token lookup indexes every Neo4j database starts with, under Neo4j's
/// names; listed until dropped (`keys::schema_dropped_default`).
const DEFAULT_LOOKUPS: [(u64, &str, bool); 2] =
    [(1, "index_343aff4e", false), (2, "index_f7700477", true)];
const FIRST_RULE_ID: u64 = 3;
const RULE_MAGIC: &str = "schema-rule-v1";

fn index_type_name(index_type: SchemaIndexType) -> &'static str {
    match index_type {
        SchemaIndexType::Range => "RANGE",
        SchemaIndexType::Text => "TEXT",
        SchemaIndexType::Point => "POINT",
        SchemaIndexType::Lookup => "LOOKUP",
    }
}

fn index_provider(index_type: SchemaIndexType) -> &'static str {
    match index_type {
        SchemaIndexType::Range => "range-1.0",
        SchemaIndexType::Text => "text-2.0",
        SchemaIndexType::Point => "point-1.0",
        SchemaIndexType::Lookup => "token-lookup-1.0",
    }
}

fn encode_rule(rule: &SchemaRule) -> Vec<u8> {
    let mut fields = vec![
        RULE_MAGIC.to_string(),
        rule.id.to_string(),
        match rule.kind {
            SchemaRuleKind::Index => "index",
            SchemaRuleKind::Constraint => "unique",
        }
        .to_string(),
        index_type_name(rule.index_type).to_string(),
        if rule.target.relationship {
            "relationship"
        } else {
            "node"
        }
        .to_string(),
        rule.target
            .label
            .as_deref()
            .map(|label| codec::name_component(label).into_owned())
            .unwrap_or_default(),
        rule.owned_index_id.to_string(),
        codec::name_component(&rule.name).into_owned(),
    ];
    fields.extend(
        rule.target
            .properties
            .iter()
            .map(|property| codec::name_component(property).into_owned()),
    );
    fields.join("\t").into_bytes()
}

fn decode_rule(key: &str, value: &[u8]) -> Result<SchemaRule> {
    let corrupt = |reason: &str| GraphError::CorruptValue {
        key: key.to_string(),
        reason: reason.to_string(),
    };
    let text = std::str::from_utf8(value).map_err(|_| corrupt("schema rule is not UTF-8"))?;
    let fields = text.split('\t').collect::<Vec<_>>();
    let [magic, id, kind, index_type, entity, label, owned, name, properties @ ..] =
        fields.as_slice()
    else {
        return Err(corrupt("schema rule has too few fields"));
    };
    if *magic != RULE_MAGIC {
        return Err(corrupt("unknown schema rule version"));
    }
    let number = |text: &str| {
        text.parse::<u64>()
            .map_err(|_| corrupt("schema rule id is not a number"))
    };
    Ok(SchemaRule {
        id: number(id)?,
        name: codec::name_from_component(name)?.into_owned(),
        kind: match *kind {
            "index" => SchemaRuleKind::Index,
            "unique" => SchemaRuleKind::Constraint,
            _ => return Err(corrupt("unknown schema rule kind")),
        },
        index_type: match *index_type {
            "RANGE" => SchemaIndexType::Range,
            "TEXT" => SchemaIndexType::Text,
            "POINT" => SchemaIndexType::Point,
            "LOOKUP" => SchemaIndexType::Lookup,
            _ => return Err(corrupt("unknown schema index type")),
        },
        target: SchemaTarget {
            relationship: *entity == "relationship",
            label: if label.is_empty() {
                None
            } else {
                Some(codec::name_from_component(label)?.into_owned())
            },
            properties: properties
                .iter()
                .map(|property| codec::name_from_component(property).map(|name| name.into_owned()))
                .collect::<Result<_>>()?,
        },
        owned_index_id: number(owned)?,
    })
}

fn default_lookup(id: u64, name: &str, relationship: bool) -> SchemaRule {
    SchemaRule {
        id,
        name: name.to_string(),
        kind: SchemaRuleKind::Index,
        index_type: SchemaIndexType::Lookup,
        target: SchemaTarget {
            relationship,
            label: None,
            properties: Vec::new(),
        },
        owned_index_id: 0,
    }
}

/// The rules from their records and the dropped defaults, by id.
fn assemble_rules(stored: Vec<SchemaRule>, dropped: &BTreeSet<String>) -> Vec<SchemaRule> {
    let mut rules = DEFAULT_LOOKUPS
        .iter()
        .filter(|(_, name, _)| !dropped.contains(*name))
        .map(|(id, name, relationship)| default_lookup(*id, name, *relationship))
        .chain(stored)
        .collect::<Vec<_>>();
    rules.sort_by_key(|rule| rule.id);
    rules
}

fn dropped_prefix(cell_id: &str) -> String {
    keys::schema_dropped_default(cell_id, "")
}

/// Every rule of the cell, read in `txn` (so a concurrent DDL conflicts).
pub(crate) async fn schema_rules_txn(
    txn: &DbTransaction,
    cell_id: &str,
) -> Result<Vec<SchemaRule>> {
    let prefix = keys::schema_rule_prefix(cell_id);
    let mut stored = Vec::new();
    let mut iter = txn.scan_prefix(prefix.as_bytes(), ..).await?;
    while let Some(kv) = iter.next().await? {
        stored.push(decode_rule(&String::from_utf8_lossy(&kv.key), &kv.value)?);
    }
    let prefix = dropped_prefix(cell_id);
    let mut dropped = BTreeSet::new();
    let mut iter = txn.scan_prefix(prefix.as_bytes(), ..).await?;
    while let Some(kv) = iter.next().await? {
        let key = String::from_utf8_lossy(&kv.key);
        dropped.insert(key[prefix.len()..].to_string());
    }
    Ok(assemble_rules(stored, &dropped))
}

/// A transaction id, its cell and the uniqueness rules it read.
type UniqueRulesEntry = (u128, String, Arc<Vec<SchemaRule>>);

/// Uniqueness rules per transaction (by id): read once, then each vertex
/// write consults them. A transaction's view of the rules cannot change.
// ponytail: a 64-entry list searched linearly; an evicted live transaction
// only reads its rules again.
static UNIQUE_RULES_BY_TXN: std::sync::Mutex<VecDeque<UniqueRulesEntry>> =
    std::sync::Mutex::new(VecDeque::new());

/// The cell's uniqueness constraints, as `txn` sees them: one point read of
/// `keys::schema_unique_rules` (a missing key is a bloom filter miss), which
/// the transaction tracks, so a constraint created concurrently conflicts.
pub(crate) async fn unique_rules_txn(
    txn: &DbTransaction,
    cell_id: &str,
) -> Result<Arc<Vec<SchemaRule>>> {
    if !crate::core::state::UNIQUE_RULES_MAY_EXIST.load(std::sync::atomic::Ordering::Acquire) {
        return Ok(Arc::new(Vec::new()));
    }
    let id = txn.id().as_u128();
    {
        let memo = UNIQUE_RULES_BY_TXN
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some((_, _, rules)) = memo
            .iter()
            .find(|(txn, cell, _)| *txn == id && cell == cell_id)
        {
            return Ok(Arc::clone(rules));
        }
    }
    let key = keys::schema_unique_rules(cell_id);
    let rules = match crate::codec::read_txn_remote(txn, &key).await? {
        None => Vec::new(),
        Some(value) => decode_unique_rules(&key, &value)?,
    };
    let rules = Arc::new(rules);
    let mut memo = UNIQUE_RULES_BY_TXN
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if memo.len() >= 64 {
        memo.pop_front();
    }
    memo.push_back((id, cell_id.to_string(), Arc::clone(&rules)));
    Ok(rules)
}

/// The uniqueness rules record: each rule's own encoding, one per line.
fn encode_unique_rules(rules: &[&SchemaRule]) -> Vec<u8> {
    let mut out = Vec::new();
    for (index, rule) in rules.iter().enumerate() {
        if index > 0 {
            out.push(b'\n');
        }
        out.extend(encode_rule(rule));
    }
    out
}

fn decode_unique_rules(key: &str, value: &[u8]) -> Result<Vec<SchemaRule>> {
    value
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| decode_rule(key, line))
        .collect()
}

/// Rewrites `keys::schema_unique_rules` from `rules` as they will be.
fn write_unique_rules_txn(txn: &DbTransaction, cell_id: &str, rules: &[SchemaRule]) -> Result<()> {
    let unique = rules
        .iter()
        .filter(|rule| rule.kind == SchemaRuleKind::Constraint)
        .collect::<Vec<_>>();
    let key = keys::schema_unique_rules(cell_id);
    if unique.is_empty() {
        txn.counted_delete(key.as_bytes())
    } else {
        txn.counted_put(key.as_bytes(), encode_unique_rules(&unique))
    }
}

/// How a constraint or index is shown in errors: `(:Label {a, b})`.
fn describe_target(target: &SchemaTarget) -> String {
    let label = target.label.as_deref().unwrap_or("<any>");
    let properties = target.properties.join(", ");
    if target.relationship {
        format!("()-[:{label} {{{properties}}}]-()")
    } else {
        format!("(:{label} {{{properties}}})")
    }
}

/// Neo4j's generated name shape (`index_` / `constraint_` and 8 hex digits),
/// from what the rule is about.
fn generated_name(prefix: &str, index_type: SchemaIndexType, target: &SchemaTarget) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let description = format!("{}{}", index_type_name(index_type), describe_target(target));
    for byte in description.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{prefix}_{:08x}", hash as u32)
}

fn refusal(message: String) -> GraphError {
    GraphError::UnsupportedQuery {
        dialect: "OpenCypher",
        feature: message,
    }
}

/// The value a uniqueness check compares for `property` of a vertex: an
/// integer `id` below the automatic range is the vertex itself.
pub(crate) fn constrained_value(
    vertex: VertexId,
    metadata: &VertexMetadata,
    property: &str,
) -> Option<VertexPropertyValue> {
    if property == "id" && vertex < crate::query::opencypher::AUTO_VERTEX_ID_BASE {
        return Some(VertexPropertyValue::Integer(vertex));
    }
    metadata.properties.get(property).cloned()
}

/// A canonical key for equal values (`1` and `1.0` alike): the least of the
/// encodings every equal value shares.
fn canonical_value_key(value: &VertexPropertyValue) -> String {
    crate::shard::query::equivalent_property_index_keys(value)
        .into_iter()
        .min()
        .unwrap_or_default()
}

/// `` `k` = 1`` or `` `a` = 1, `b` = 2``, as Neo4j words a violation.
pub(crate) fn describe_values(properties: &[String], values: &[VertexPropertyValue]) -> String {
    let pairs = properties
        .iter()
        .zip(values)
        .map(|(property, value)| format!("`{property}` = {}", describe_value(value)))
        .collect::<Vec<_>>()
        .join(", ");
    if properties.len() == 1 {
        format!("property {pairs}")
    } else {
        format!("properties {pairs}")
    }
}

fn describe_value(value: &VertexPropertyValue) -> String {
    match value {
        VertexPropertyValue::String(text) => format!("'{text}'"),
        VertexPropertyValue::Float(float) if float.0.fract() == 0.0 && float.0.is_finite() => {
            format!("{:.1}", float.0)
        }
        VertexPropertyValue::Float(float) => float.0.to_string(),
        VertexPropertyValue::Integer(value) => value.to_string(),
        VertexPropertyValue::SignedInteger(value) => value.to_string(),
        VertexPropertyValue::Bool(value) => value.to_string(),
        other => format!("{other:?}"),
    }
}

impl GraphShard {
    /// Runs an index or constraint statement in one transaction of its own.
    pub(crate) async fn execute_schema_ddl(&self, cell_id: &str, ddl: SchemaDdl) -> Result<()> {
        if let SchemaDdl::UnsupportedConstraint(message) = ddl {
            return Err(refusal(message));
        }
        if crate::core::state::in_explicit_transaction() {
            return Err(refusal(
                "index and constraint statements run outside an explicit transaction \
                 (ForbiddenDueToTransactionType)"
                    .to_string(),
            ));
        }
        validate_component("cell_id", cell_id)?;
        let lock = self.acquire_local_write_guard(cell_id, "schema").await?;
        let result = self.execute_schema_ddl_locked(cell_id, ddl).await;
        crate::core::state::finish_local_write(lock, result).await
    }

    async fn execute_schema_ddl_locked(&self, cell_id: &str, ddl: SchemaDdl) -> Result<()> {
        let txn = self.db.begin_txn().await?;
        // An older binary would ignore the rules, and a writer of it would
        // break a constraint unknowingly: they need feature level 3, which
        // such a binary refuses to open. Read once the transaction began: the
        // level is the store's only after its writer opened (`install_writer`
        // records it), which a transaction needs; before, it reads the newest.
        if self.db.feature_level() < crate::core::feature_level::FEATURE_LEVEL_SCHEMA {
            return Err(refusal(
                "index and constraint statements need feature level 3 (set \
                 GRAPH_FEATURE_LEVEL=3 once every node runs this version)"
                    .to_string(),
            ));
        }
        self.validate_write_fence_txn(&txn, cell_id, "schema")
            .await?;
        let rules = schema_rules_txn(&txn, cell_id).await?;
        let by_name = |name: &str| rules.iter().find(|rule| rule.name == name);
        let changed = match ddl {
            SchemaDdl::UnsupportedConstraint(_) => unreachable!("refused before the lock"),
            SchemaDdl::CreateIndex {
                name,
                if_not_exists,
                index_type,
                target,
            } => {
                let same_schema = rules.iter().find(|rule| {
                    rule.target == target
                        && (rule.kind == SchemaRuleKind::Constraint
                            || rule.index_type == index_type)
                });
                let named = name.as_deref().and_then(by_name);
                if let Some(existing) = named.or(same_schema) {
                    if if_not_exists {
                        return Ok(());
                    }
                    let equivalent = existing.target == target
                        && existing.index_type == index_type
                        && existing.kind == SchemaRuleKind::Index
                        && name.as_deref().is_none_or(|name| name == existing.name);
                    return Err(refusal(if equivalent {
                        format!(
                            "An equivalent index already exists, '{}' on {} \
                             (EquivalentSchemaRuleAlreadyExists)",
                            existing.name,
                            describe_target(&existing.target)
                        )
                    } else if existing.kind == SchemaRuleKind::Constraint
                        && existing.target == target
                    {
                        format!(
                            "There is a uniqueness constraint on {}, so an index is already \
                             created that matches this (ConstraintAlreadyExists)",
                            describe_target(&target)
                        )
                    } else if existing.target == target {
                        format!(
                            "There already exists an index {} (IndexAlreadyExists)",
                            describe_target(&target)
                        )
                    } else {
                        format!(
                            "There already exists an index or constraint called '{}' \
                             (IndexAlreadyExists)",
                            existing.name
                        )
                    }));
                }
                let id = next_rule_id(&txn, cell_id, 1).await?;
                let name = name.unwrap_or_else(|| generated_name("index", index_type, &target));
                let rule = SchemaRule {
                    id,
                    name,
                    kind: SchemaRuleKind::Index,
                    index_type,
                    target,
                    owned_index_id: 0,
                };
                txn.counted_put(
                    keys::schema_rule(cell_id, &rule.name).as_bytes(),
                    encode_rule(&rule),
                )?;
                crate::core::state::count_write(|counters| counters.indexes_added += 1);
                true
            }
            SchemaDdl::DropIndex {
                name,
                target,
                if_exists,
            } => {
                let found = match (&name, &target) {
                    (Some(name), _) => by_name(name),
                    (None, Some(target)) => rules
                        .iter()
                        .find(|rule| rule.kind == SchemaRuleKind::Index && &rule.target == target),
                    (None, None) => None,
                };
                match found {
                    Some(rule) if rule.kind == SchemaRuleKind::Index => {
                        drop_rule_txn(&txn, cell_id, rule)?;
                        crate::core::state::count_write(|counters| counters.indexes_removed += 1);
                        true
                    }
                    Some(rule) => {
                        return Err(refusal(format!(
                            "Unable to drop index: Index belongs to constraint: `{}` \
                             (IndexDropFailed)",
                            rule.name
                        )))
                    }
                    None if if_exists => false,
                    None => {
                        return Err(refusal(format!(
                            "Unable to drop index called `{}`. There is no such index \
                             (IndexDropFailed)",
                            name.unwrap_or_else(|| target
                                .as_ref()
                                .map(describe_target)
                                .unwrap_or_default())
                        )))
                    }
                }
            }
            SchemaDdl::CreateUnique {
                name,
                if_not_exists,
                target,
            } => {
                let same_schema = rules.iter().find(|rule| rule.target == target);
                let named = name.as_deref().and_then(by_name);
                if let Some(existing) = named.or(same_schema) {
                    if if_not_exists
                        && (existing.kind == SchemaRuleKind::Constraint || named.is_some())
                    {
                        return Ok(());
                    }
                    return Err(refusal(
                        if existing.kind == SchemaRuleKind::Index && existing.target == target {
                            format!(
                                "There already exists an index {}. A constraint cannot be created \
                             until the index has been dropped (IndexAlreadyExists)",
                                describe_target(&target)
                            )
                        } else if existing.target == target
                            && name.as_deref().is_none_or(|name| name == existing.name)
                        {
                            format!(
                                "An equivalent constraint already exists, '{}' on {} \
                             (EquivalentSchemaRuleAlreadyExists)",
                                existing.name,
                                describe_target(&target)
                            )
                        } else {
                            format!(
                                "Constraint already exists: '{}' on {} (ConstraintAlreadyExists)",
                                existing.name,
                                describe_target(&existing.target)
                            )
                        },
                    ));
                }
                let name = name.unwrap_or_else(|| {
                    generated_name("constraint", SchemaIndexType::Range, &target)
                });
                ensure_existing_unique_txn(&txn, cell_id, &name, &target).await?;
                let owned_index_id = next_rule_id(&txn, cell_id, 2).await?;
                let rule = SchemaRule {
                    id: owned_index_id + 1,
                    name,
                    kind: SchemaRuleKind::Constraint,
                    index_type: SchemaIndexType::Range,
                    target,
                    owned_index_id,
                };
                txn.counted_put(
                    keys::schema_rule(cell_id, &rule.name).as_bytes(),
                    encode_rule(&rule),
                )?;
                let mut after = rules.clone();
                after.push(rule);
                write_unique_rules_txn(&txn, cell_id, &after)?;
                txn.counted_put(keys::schema_unique_marker().as_bytes(), b"1")?;
                crate::core::state::UNIQUE_RULES_MAY_EXIST
                    .store(true, std::sync::atomic::Ordering::Release);
                crate::core::state::count_write(|counters| counters.constraints_added += 1);
                true
            }
            SchemaDdl::DropConstraint {
                name,
                target,
                if_exists,
            } => {
                let found = match (&name, &target) {
                    (Some(name), _) => by_name(name),
                    (None, Some(target)) => rules.iter().find(|rule| {
                        rule.kind == SchemaRuleKind::Constraint && &rule.target == target
                    }),
                    (None, None) => None,
                };
                match found {
                    Some(rule) if rule.kind == SchemaRuleKind::Constraint => {
                        drop_rule_txn(&txn, cell_id, rule)?;
                        let after = rules
                            .iter()
                            .filter(|other| other.name != rule.name)
                            .cloned()
                            .collect::<Vec<_>>();
                        write_unique_rules_txn(&txn, cell_id, &after)?;
                        crate::core::state::count_write(|counters| {
                            counters.constraints_removed += 1
                        });
                        true
                    }
                    None if if_exists => false,
                    _ => {
                        return Err(refusal(format!(
                            "Unable to drop constraint `{0}`: No such constraint {0} \
                             (ConstraintDropFailed)",
                            name.unwrap_or_else(|| target
                                .as_ref()
                                .map(describe_target)
                                .unwrap_or_default())
                        )))
                    }
                }
            }
        };
        if !changed {
            return Ok(());
        }
        crate::codec::commit_txn_strict(txn, self.await_durable_writes).await
    }

    /// Every rule of the cell at the read's snapshot, for `SHOW`.
    pub(crate) async fn schema_rules(&self, cell_id: &str) -> Result<Vec<SchemaRule>> {
        let prefix = keys::schema_rule_prefix(cell_id);
        let mut stored = Vec::new();
        let mut iter = self.scan_remote_prefix(&prefix).await?;
        while let Some(kv) = iter.next().await? {
            stored.push(decode_rule(&String::from_utf8_lossy(&kv.key), &kv.value)?);
        }
        let prefix = dropped_prefix(cell_id);
        let mut dropped = BTreeSet::new();
        let mut iter = self.scan_remote_prefix(&prefix).await?;
        while let Some(kv) = iter.next().await? {
            let key = String::from_utf8_lossy(&kv.key);
            dropped.insert(key[prefix.len()..].to_string());
        }
        Ok(assemble_rules(stored, &dropped))
    }
}

fn drop_rule_txn(txn: &DbTransaction, cell_id: &str, rule: &SchemaRule) -> Result<()> {
    if DEFAULT_LOOKUPS
        .iter()
        .any(|(_, name, _)| *name == rule.name)
    {
        txn.counted_put(
            keys::schema_dropped_default(cell_id, &rule.name).as_bytes(),
            encode_u64(rule.id),
        )
    } else {
        txn.counted_delete(keys::schema_rule(cell_id, &rule.name).as_bytes())
    }
}

/// Takes `count` consecutive rule ids and returns the first.
async fn next_rule_id(txn: &DbTransaction, cell_id: &str, count: u64) -> Result<u64> {
    let key = keys::schema_last_id(cell_id);
    let last = read_counter_txn(txn, &key).await?.max(FIRST_RULE_ID - 1);
    txn.counted_put(key.as_bytes(), encode_u64(last + count))?;
    Ok(last + 1)
}

/// Refuses a uniqueness constraint the stored vertices already break, as
/// Neo4j does, naming two of them.
async fn ensure_existing_unique_txn(
    txn: &DbTransaction,
    cell_id: &str,
    name: &str,
    target: &SchemaTarget,
) -> Result<()> {
    let Some(label) = &target.label else {
        return Ok(());
    };
    if target.relationship {
        if let Some((first, second, values)) = super::write::existing_relationship_duplicate_txn(
            txn,
            cell_id,
            label,
            &target.properties,
        )
        .await?
        {
            return Err(refusal(format!(
                "Unable to create Constraint( name='{name}', type='RELATIONSHIP UNIQUENESS', \
                 schema={} ): Both Relationship({first}) and Relationship({second}) have the \
                 type `{label}` and {} (ConstraintCreationFailed)",
                describe_target(target),
                describe_values(&target.properties, &values)
            )));
        }
        return Ok(());
    }
    let prefix = keys::vertex_label_prefix(cell_id, label);
    let mut seen = BTreeMap::<Vec<String>, VertexId>::new();
    let mut iter = txn.scan_prefix(prefix.as_bytes(), ..).await?;
    while let Some(kv) = iter.next().await? {
        let key = String::from_utf8_lossy(&kv.key).into_owned();
        let vertex = decode_u64(&key, &kv.value)?;
        let record_key = keys::vertex(cell_id, vertex);
        let Some(value) = crate::codec::read_txn_remote(txn, &record_key).await? else {
            continue;
        };
        let metadata = decode_vertex_metadata(&record_key, &value)?;
        let Some(values) = target
            .properties
            .iter()
            .map(|property| constrained_value(vertex, &metadata, property))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let canonical = values.iter().map(canonical_value_key).collect::<Vec<_>>();
        if let Some(first) = seen.insert(canonical, vertex) {
            return Err(refusal(format!(
                "Unable to create Constraint( name='{name}', type='UNIQUENESS', schema={} ): \
                 Both Node({first}) and Node({vertex}) have the label `{label}` and {} \
                 (ConstraintCreationFailed)",
                describe_target(target),
                describe_values(&target.properties, &values)
            )));
        }
    }
    Ok(())
}

/// `SHOW INDEXES` rows, in `CatalogProcedure::ShowIndexes`'s columns.
pub(crate) fn index_rows(rules: &[SchemaRule]) -> Vec<Vec<QueryValue>> {
    rules
        .iter()
        .map(|rule| {
            let (id, owner) = match rule.kind {
                SchemaRuleKind::Index => (rule.id, QueryValue::Null),
                SchemaRuleKind::Constraint => (rule.owned_index_id, string(&rule.name)),
            };
            vec![
                QueryValue::Property(VertexPropertyValue::Integer(id)),
                string(&rule.name),
                string("ONLINE"),
                QueryValue::Float(QueryFloat(100.0)),
                string(index_type_name(rule.index_type)),
                string(entity_type(&rule.target)),
                labels_or_types(&rule.target),
                properties(&rule.target),
                string(index_provider(rule.index_type)),
                owner,
                QueryValue::Null,
                QueryValue::Null,
                QueryValue::Null,
                QueryValue::Map(BTreeMap::from([
                    (
                        "indexProvider".to_string(),
                        string(index_provider(rule.index_type)),
                    ),
                    ("indexConfig".to_string(), QueryValue::Map(BTreeMap::new())),
                ])),
                string(""),
                string(&create_statement(rule)),
            ]
        })
        .collect()
}

/// `SHOW CONSTRAINTS` rows, in `CatalogProcedure::ShowConstraints`'s columns.
pub(crate) fn constraint_rows(rules: &[SchemaRule]) -> Vec<Vec<QueryValue>> {
    rules
        .iter()
        .filter(|rule| rule.kind == SchemaRuleKind::Constraint)
        .map(|rule| {
            vec![
                QueryValue::Property(VertexPropertyValue::Integer(rule.id)),
                string(&rule.name),
                string(if rule.target.relationship {
                    "RELATIONSHIP_UNIQUENESS"
                } else {
                    "UNIQUENESS"
                }),
                string(entity_type(&rule.target)),
                labels_or_types(&rule.target),
                properties(&rule.target),
                string(&rule.name),
                QueryValue::Null,
                QueryValue::Map(BTreeMap::from([
                    ("indexProvider".to_string(), string("range-1.0")),
                    ("indexConfig".to_string(), QueryValue::Map(BTreeMap::new())),
                ])),
                string(&create_statement(rule)),
            ]
        })
        .collect()
}

fn string(text: &str) -> QueryValue {
    QueryValue::Property(VertexPropertyValue::String(text.to_string()))
}

fn entity_type(target: &SchemaTarget) -> &'static str {
    if target.relationship {
        "RELATIONSHIP"
    } else {
        "NODE"
    }
}

fn labels_or_types(target: &SchemaTarget) -> QueryValue {
    match &target.label {
        Some(label) => QueryValue::List(vec![string(label)]),
        None => QueryValue::Null,
    }
}

fn properties(target: &SchemaTarget) -> QueryValue {
    if target.properties.is_empty() {
        return QueryValue::Null;
    }
    QueryValue::List(target.properties.iter().map(|p| string(p)).collect())
}

fn quoted(name: &str) -> String {
    format!("`{}`", name.replace('`', "``"))
}

/// The statement that would create the rule, as Neo4j's `createStatement`.
fn create_statement(rule: &SchemaRule) -> String {
    let variable = if rule.target.relationship { "r" } else { "n" };
    let pattern = match (&rule.target.label, rule.target.relationship) {
        (Some(label), true) => format!("()-[r:{}]-()", quoted(label)),
        (Some(label), false) => format!("(n:{})", quoted(label)),
        (None, true) => "()-[r]-()".to_string(),
        (None, false) => "(n)".to_string(),
    };
    let properties = rule
        .target
        .properties
        .iter()
        .map(|property| format!("{variable}.{}", quoted(property)))
        .collect::<Vec<_>>()
        .join(", ");
    match rule.kind {
        SchemaRuleKind::Constraint => format!(
            "CREATE CONSTRAINT {} FOR {pattern} REQUIRE ({properties}) IS {}UNIQUE",
            quoted(&rule.name),
            if rule.target.relationship {
                "RELATIONSHIP "
            } else {
                ""
            }
        ),
        SchemaRuleKind::Index if rule.index_type == SchemaIndexType::Lookup => format!(
            "CREATE LOOKUP INDEX {} FOR {pattern} ON EACH {}({variable})",
            quoted(&rule.name),
            if rule.target.relationship {
                "type"
            } else {
                "labels"
            }
        ),
        SchemaRuleKind::Index => format!(
            "CREATE {} INDEX {} FOR {pattern} ON ({properties})",
            index_type_name(rule.index_type),
            quoted(&rule.name)
        ),
    }
}
