use boltr::error::BoltError;
use boltr::types::{
    BoltDate, BoltDateTime, BoltDateTimeZoneId, BoltDict, BoltDuration, BoltLocalDateTime,
    BoltLocalTime, BoltNode, BoltPath, BoltRelationship, BoltTime, BoltUnboundRelationship,
    BoltValue,
};

use super::{ClientBookmark, ClientQueryTarget};
use crate::{
    GraphError, QueryFloat, QueryParameterValue, QueryPath, QueryPathNode, QueryPathRelationship,
    QueryValue, VertexPropertyValue,
};

const MAX_QUERY_PARAMETER_DEPTH: usize = 16;

pub(super) fn highest_matching_bookmark(
    target: &ClientQueryTarget,
    bookmarks: Vec<String>,
) -> std::result::Result<Option<ClientBookmark>, BoltError> {
    let mut highest = None;
    for bookmark in bookmarks {
        let bookmark = ClientBookmark::parse(&bookmark).map_err(graph_error_to_bolt)?;
        if bookmark.target != *target {
            return Err(BoltError::Query {
                code: "Neo.ClientError.Transaction.InvalidBookmark".to_string(),
                message: "bookmark belongs to another graph scope or cell".to_string(),
            });
        }
        if highest
            .as_ref()
            .is_none_or(|current: &ClientBookmark| bookmark.epoch > current.epoch)
        {
            highest = Some(bookmark);
        }
    }
    Ok(highest)
}

pub(super) fn bolt_parameter_to_property(
    name: &str,
    value: &BoltValue,
) -> std::result::Result<VertexPropertyValue, BoltError> {
    match value {
        BoltValue::Boolean(value) => Ok(VertexPropertyValue::Bool(*value)),
        BoltValue::Integer(value) => Ok(VertexPropertyValue::from_i64(*value)),
        BoltValue::Float(value) if value.is_finite() => {
            Ok(VertexPropertyValue::Float(QueryFloat(*value)))
        }
        BoltValue::String(value) => Ok(VertexPropertyValue::String(value.clone())),
        BoltValue::Float(_) => Err(invalid_bolt_parameter(name, "float must be finite")),
        BoltValue::Date(date) if crate::core::temporal::valid_date(date.days) => {
            Ok(VertexPropertyValue::Date(date.days))
        }
        BoltValue::DateTime(value) => i32::try_from(value.tz_offset_seconds)
            .ok()
            .zip(u32::try_from(value.nanoseconds).ok())
            .and_then(|(offset, nanos)| crate::CypherDateTime::new(value.seconds, nanos, offset))
            .map(VertexPropertyValue::DateTime)
            .ok_or_else(|| invalid_bolt_parameter(name, "datetime is out of range")),
        BoltValue::DateTimeZoneId(value) => u32::try_from(value.nanoseconds)
            .ok()
            .and_then(|nanos| {
                crate::core::temporal::datetime_in_zone(value.seconds, nanos, &value.tz_id)
            })
            .map(VertexPropertyValue::DateTime)
            .ok_or_else(|| invalid_bolt_parameter(name, "datetime zone is unknown or out of range")),
        BoltValue::LocalTime(value) if (0..86_400_000_000_000).contains(&value.nanoseconds) => {
            Ok(VertexPropertyValue::LocalTime(value.nanoseconds))
        }
        BoltValue::Time(value) => match i32::try_from(value.tz_offset_seconds) {
            Ok(offset)
                if (0..86_400_000_000_000).contains(&value.nanoseconds)
                    && offset.abs() <= 18 * 3_600 =>
            {
                Ok(VertexPropertyValue::Time(crate::core::temporal::CypherTime {
                    nanos_of_day: value.nanoseconds,
                    offset_seconds: offset,
                }))
            }
            _ => Err(invalid_bolt_parameter(name, "time is out of range")),
        },
        BoltValue::LocalDateTime(value) => u32::try_from(value.nanoseconds)
            .ok()
            .filter(|nanos| *nanos < 1_000_000_000)
            .filter(|_| crate::CypherDateTime::new(value.seconds, 0, 0).is_some())
            .map(|nanos| {
                VertexPropertyValue::LocalDateTime(crate::core::temporal::CypherLocalDateTime {
                    seconds: value.seconds,
                    nanos,
                })
            })
            .ok_or_else(|| invalid_bolt_parameter(name, "local datetime is out of range")),
        BoltValue::Duration(value) => crate::core::temporal::CypherDuration::new(
            value.months,
            value.days,
            value.seconds,
            value.nanoseconds,
        )
        .map(VertexPropertyValue::Duration)
        .ok_or_else(|| invalid_bolt_parameter(name, "duration is out of range")),
        _ => Err(invalid_bolt_parameter(
            name,
            "only boolean, signed integer, finite float, string and temporal parameters are supported",
        )),
    }
}

pub(super) fn bolt_parameter_to_query_value(
    name: &str,
    value: &BoltValue,
) -> std::result::Result<QueryParameterValue, BoltError> {
    bolt_parameter_to_query_value_at_depth(name, value, 0)
}

fn bolt_parameter_to_query_value_at_depth(
    name: &str,
    value: &BoltValue,
    depth: usize,
) -> std::result::Result<QueryParameterValue, BoltError> {
    if depth > MAX_QUERY_PARAMETER_DEPTH {
        return Err(invalid_bolt_parameter(
            name,
            "nested parameter depth exceeds 16",
        ));
    }
    match value {
        BoltValue::List(values) => values
            .iter()
            .map(|value| bolt_parameter_to_query_value_at_depth(name, value, depth + 1))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map(QueryParameterValue::List),
        BoltValue::Dict(values) => values
            .iter()
            .map(|(key, value)| {
                Ok((
                    key.clone(),
                    bolt_parameter_to_query_value_at_depth(name, value, depth + 1)?,
                ))
            })
            .collect::<std::result::Result<std::collections::BTreeMap<_, _>, BoltError>>()
            .map(QueryParameterValue::Map),
        BoltValue::Null => Ok(QueryParameterValue::Null),
        _ => bolt_parameter_to_property(name, value).map(QueryParameterValue::Scalar),
    }
}

fn invalid_bolt_parameter(name: &str, reason: &str) -> BoltError {
    BoltError::Query {
        code: "Neo.ClientError.Statement.TypeError".to_string(),
        message: format!("invalid parameter ${name}: {reason}"),
    }
}

pub(super) fn query_value_to_bolt(value: &QueryValue) -> std::result::Result<BoltValue, BoltError> {
    match value {
        QueryValue::Null => Ok(BoltValue::Null),
        QueryValue::VertexId(value) | QueryValue::Count(value) => i64::try_from(*value)
            .map(BoltValue::Integer)
            .map_err(|_| bolt_integer_overflow(*value)),
        QueryValue::Bool(value) => Ok(BoltValue::Boolean(*value)),
        QueryValue::Float(value) => Ok(BoltValue::Float(value.0)),
        QueryValue::Property(value) => property_value_to_bolt(value),
        QueryValue::List(values) => values
            .iter()
            .map(query_value_to_bolt)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map(BoltValue::List),
        QueryValue::Path(path) => query_path_to_bolt(path).map(BoltValue::Path),
        QueryValue::Node(node) => query_node_to_bolt(node).map(BoltValue::Node),
        QueryValue::Relationship(relationship) => {
            query_relationship_to_bolt(relationship).map(BoltValue::Relationship)
        }
        QueryValue::Map(values) => values
            .iter()
            .map(|(key, value)| Ok((key.clone(), query_value_to_bolt(value)?)))
            .collect::<std::result::Result<BoltDict, BoltError>>()
            .map(BoltValue::Dict),
    }
}

fn query_node_to_bolt(node: &QueryPathNode) -> std::result::Result<BoltNode, BoltError> {
    Ok(BoltNode {
        id: i64::try_from(node.id).map_err(|_| bolt_integer_overflow(node.id))?,
        labels: node.labels.clone(),
        properties: property_map_to_bolt(&node.properties)?,
        element_id: node.id.to_string(),
    })
}

fn query_relationship_to_bolt(
    relationship: &QueryPathRelationship,
) -> std::result::Result<BoltRelationship, BoltError> {
    let integer = |value: u64| i64::try_from(value).map_err(|_| bolt_integer_overflow(value));
    Ok(BoltRelationship {
        // A structural edge has no relationship id; -1 marks it, as in paths.
        id: relationship.id.map_or(Ok(-1), integer)?,
        start_node_id: integer(relationship.src)?,
        end_node_id: integer(relationship.dst)?,
        rel_type: relationship.edge_type.clone(),
        properties: property_map_to_bolt(&relationship.properties)?,
        element_id: relationship_element_id(relationship),
        start_element_id: relationship.src.to_string(),
        end_element_id: relationship.dst.to_string(),
    })
}

fn relationship_element_id(relationship: &QueryPathRelationship) -> String {
    relationship.id.map_or_else(
        || {
            format!(
                "structural:{}:{}:{}",
                relationship.edge_type, relationship.src, relationship.dst
            )
        },
        |id| id.to_string(),
    )
}

fn query_path_to_bolt(path: &QueryPath) -> std::result::Result<BoltPath, BoltError> {
    if path.nodes.len() != path.relationships.len().saturating_add(1) {
        return Err(BoltError::Backend(
            "native path node and relationship counts are inconsistent".to_string(),
        ));
    }
    let nodes = path
        .nodes
        .iter()
        .map(query_node_to_bolt)
        .collect::<std::result::Result<Vec<_>, BoltError>>()?;
    let relationships = path
        .relationships
        .iter()
        .enumerate()
        .map(|(index, relationship)| {
            let id = match relationship.id {
                Some(id) => i64::try_from(id).map_err(|_| bolt_integer_overflow(id))?,
                // Parenthesised: a method call binds tighter than unary minus, so
                // `-1_i64.saturating_sub(n)` is `-(1 - n)`, positive from n = 2,
                // where real relationship ids live.
                None => (-1_i64).saturating_sub(index as i64),
            };
            Ok(BoltUnboundRelationship {
                id,
                rel_type: relationship.edge_type.clone(),
                properties: property_map_to_bolt(&relationship.properties)?,
                element_id: relationship_element_id(relationship),
            })
        })
        .collect::<std::result::Result<Vec<_>, BoltError>>()?;
    let mut indices = Vec::with_capacity(path.relationships.len().saturating_mul(2));
    for (index, relationship) in path.relationships.iter().enumerate() {
        let from = path.nodes[index].id;
        let to = path.nodes[index + 1].id;
        let relationship_index = i64::try_from(index + 1).map_err(|_| {
            BoltError::Backend("native path contains too many relationships for Bolt".to_string())
        })?;
        let signed_index = if relationship.src == from && relationship.dst == to {
            relationship_index
        } else if relationship.src == to && relationship.dst == from {
            -relationship_index
        } else {
            return Err(BoltError::Backend(
                "native path relationship does not connect adjacent nodes".to_string(),
            ));
        };
        indices.push(signed_index);
        indices.push(i64::try_from(index + 1).map_err(|_| {
            BoltError::Backend("native path contains too many nodes for Bolt".to_string())
        })?);
    }
    Ok(BoltPath {
        nodes,
        rels: relationships,
        indices,
    })
}

fn property_map_to_bolt(
    properties: &std::collections::BTreeMap<String, VertexPropertyValue>,
) -> std::result::Result<BoltDict, BoltError> {
    properties
        .iter()
        .map(|(key, value)| Ok((key.clone(), property_value_to_bolt(value)?)))
        .collect()
}

fn property_value_to_bolt(
    value: &VertexPropertyValue,
) -> std::result::Result<BoltValue, BoltError> {
    match value {
        VertexPropertyValue::List(values) => values
            .iter()
            .map(property_value_to_bolt)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map(BoltValue::List),
        VertexPropertyValue::Integer(value) => i64::try_from(*value)
            .map(BoltValue::Integer)
            .map_err(|_| bolt_integer_overflow(*value)),
        VertexPropertyValue::SignedInteger(value) => Ok(BoltValue::Integer(*value)),
        VertexPropertyValue::Bool(value) => Ok(BoltValue::Boolean(*value)),
        VertexPropertyValue::Float(value) => Ok(BoltValue::Float(value.0)),
        VertexPropertyValue::String(value) => Ok(BoltValue::String(value.clone())),
        VertexPropertyValue::Date(days) => Ok(BoltValue::Date(BoltDate { days: *days })),
        VertexPropertyValue::DateTime(value) => Ok(match value.zone {
            Some(zone) => BoltValue::DateTimeZoneId(BoltDateTimeZoneId {
                seconds: value.seconds,
                nanoseconds: value.nanos.into(),
                tz_id: zone.name().to_string(),
            }),
            None => BoltValue::DateTime(BoltDateTime {
                seconds: value.seconds,
                nanoseconds: value.nanos.into(),
                tz_offset_seconds: value.offset_seconds.into(),
            }),
        }),
        VertexPropertyValue::LocalTime(nanoseconds) => Ok(BoltValue::LocalTime(BoltLocalTime {
            nanoseconds: *nanoseconds,
        })),
        VertexPropertyValue::Time(value) => Ok(BoltValue::Time(BoltTime {
            nanoseconds: value.nanos_of_day,
            tz_offset_seconds: value.offset_seconds.into(),
        })),
        VertexPropertyValue::LocalDateTime(value) => {
            Ok(BoltValue::LocalDateTime(BoltLocalDateTime {
                seconds: value.seconds,
                nanoseconds: value.nanos.into(),
            }))
        }
        VertexPropertyValue::Duration(value) => Ok(BoltValue::Duration(BoltDuration {
            months: value.months,
            days: value.days,
            seconds: value.seconds,
            nanoseconds: value.nanos.into(),
        })),
    }
}

fn bolt_integer_overflow(value: u64) -> BoltError {
    BoltError::Query {
        code: "Neo.ClientError.Statement.TypeError".to_string(),
        message: format!("value {value} exceeds Bolt's signed 64-bit integer range"),
    }
}

/// The Neo4j code a refusal's trailing `(Class)` names, if it is one.
fn tagged_error_code(feature: &str) -> Option<&'static str> {
    let class = feature.trim_end().strip_suffix(')')?.rsplit_once('(')?.1;
    Some(match class {
        "SemanticError" => "Neo.ClientError.Statement.SemanticError",
        "TypeError" => "Neo.ClientError.Statement.TypeError",
        "ArithmeticError" => "Neo.ClientError.Statement.ArithmeticError",
        "ArgumentError" => "Neo.ClientError.Statement.ArgumentError",
        "SyntaxError" => "Neo.ClientError.Statement.SyntaxError",
        "ExecutionFailed" => "Neo.DatabaseError.Statement.ExecutionFailed",
        "ConstraintValidationFailed" => "Neo.ClientError.Schema.ConstraintValidationFailed",
        "ConstraintCreationFailed" => "Neo.DatabaseError.Schema.ConstraintCreationFailed",
        "ProcedureCallFailed" => "Neo.ClientError.Procedure.ProcedureCallFailed",
        "EquivalentSchemaRuleAlreadyExists" => {
            "Neo.ClientError.Schema.EquivalentSchemaRuleAlreadyExists"
        }
        "IndexAlreadyExists" => "Neo.ClientError.Schema.IndexAlreadyExists",
        "ConstraintAlreadyExists" => "Neo.ClientError.Schema.ConstraintAlreadyExists",
        "IndexDropFailed" => "Neo.DatabaseError.Schema.IndexDropFailed",
        "ConstraintDropFailed" => "Neo.DatabaseError.Schema.ConstraintDropFailed",
        "ForbiddenDueToTransactionType" => {
            "Neo.ClientError.Transaction.ForbiddenDueToTransactionType"
        }
        _ => return None,
    })
}

pub(super) fn graph_error_to_bolt(error: GraphError) -> BoltError {
    match error {
        GraphError::GraphScopeAccessDenied { .. } => BoltError::Forbidden(error.to_string()),
        // Waited for the store's write lock past `max_write_lock_wait_ms`.
        GraphError::AdmissionRejected {
            operation: "write_lock_wait_ms",
            ..
        } => BoltError::Query {
            code: "Neo.TransientError.Transaction.LockAcquisitionTimeout".to_string(),
            message: error.to_string(),
        },
        GraphError::AdmissionRejected { .. } if error.admission_is_shared() => {
            BoltError::ResourceExhausted(error.to_string())
        }
        // This request's own size: a retry meets the same limit.
        GraphError::AdmissionRejected { .. } => BoltError::Query {
            code: "Neo.ClientError.General.TransactionOutOfMemoryError".to_string(),
            message: error.to_string(),
        },
        GraphError::SnapshotAhead { .. } => BoltError::Query {
            code: "Neo.TransientError.Transaction.BookmarkTimeout".to_string(),
            message: error.to_string(),
        },
        // A refusal whose message names Neo4j's class for it ("long overflow
        // (ArithmeticError)"): that class, so a client can tell bad data from
        // a query it should not resend. They all reached clients as syntax
        // errors.
        GraphError::UnsupportedQuery { ref feature, .. }
            if tagged_error_code(feature).is_some() =>
        {
            BoltError::Query {
                code: tagged_error_code(feature).unwrap_or_default().to_string(),
                message: error.to_string(),
            }
        }
        // What the parser rejects, a misspelling or an undefined variable,
        // is Neo4j's `SyntaxError` unless it names its class; a missing
        // parameter has its own code.
        GraphError::QueryParse { ref reason, .. } => BoltError::Query {
            code: tagged_error_code(reason)
                .unwrap_or("Neo.ClientError.Statement.SyntaxError")
                .to_string(),
            message: error.to_string(),
        },
        GraphError::MissingQueryParameter { .. } => BoltError::Query {
            code: "Neo.ClientError.Statement.ParameterMissing".to_string(),
            message: error.to_string(),
        },
        GraphError::InvalidKeyComponent { .. } | GraphError::UnsupportedQuery { .. } => {
            BoltError::Query {
                code: "Neo.ClientError.Statement.InvalidSyntax".to_string(),
                message: error.to_string(),
            }
        }
        GraphError::DeletedEntityAccess { .. } => BoltError::Query {
            code: "Neo.ClientError.Statement.EntityNotFound".to_string(),
            message: error.to_string(),
        },
        GraphError::QueryTimeout { .. } => BoltError::Query {
            code: "Neo.TransientError.Transaction.Terminated".to_string(),
            message: error.to_string(),
        },
        GraphError::IdempotencyConflict { .. } => BoltError::Query {
            code: "Neo.ClientError.Transaction.Invalid".to_string(),
            message: error.to_string(),
        },
        // Touch point (c). Drivers already know this code: discard the routing
        // table, re-route, retry. Without it a refused write arrives as an
        // opaque backend error and the driver retries into the same wrong node
        // until it gives up. The owner rides in the message, TiKV's
        // `NotLeader { leader_hint }` — and is absent, not guessed, when this
        // node has shed its view and has nothing truthful to point at.
        GraphError::NotCellWriter { .. } => BoltError::Query {
            code: "Neo.ClientError.Cluster.NotALeader".to_string(),
            message: error.to_string(),
        },
        // A routing refusal is transient and belongs to *this node*, so the
        // driver must move to the next router rather than fail the query. A
        // `ClientError` here would be read as "your request is wrong" and end
        // the attempt — which is the wrong answer for a node that has merely
        // shed its view of the fleet (decision 7) while every peer can still
        // answer. `TransientError` is what the drivers' retry logic is built
        // around, and `DatabaseUnavailable` is the honest reason: this node
        // cannot serve, ask another.
        GraphError::RoutingUnavailable { .. } => BoltError::Query {
            code: "Neo.TransientError.General.DatabaseUnavailable".to_string(),
            message: error.to_string(),
        },
        // Refused before anything commits, and gone on a retry: this node
        // does not hold the cell's writer right now (a failover, a lease
        // being taken over), or a read's snapshot was replaced under it. They
        // reached clients as an internal error, which drivers do not retry.
        GraphError::WriteRequiresWriter { .. }
        | GraphError::ReadOnlyShardStorage
        | GraphError::SnapshotExpired { .. }
        | GraphError::SnapshotChanged { .. }
        | GraphError::QueryStatsSnapshotChanged { .. } => BoltError::Query {
            code: "Neo.TransientError.General.DatabaseUnavailable".to_string(),
            message: error.to_string(),
        },
        // A write that lost to concurrent writers on every retry, or read a
        // mark another statement set: nothing was written, and a retry is the
        // fix. Neo4j answers contention with this code, which the drivers'
        // managed transactions retry on their own.
        error if crate::core::state::is_write_contention(&error) => BoltError::Query {
            code: "Neo.TransientError.Transaction.DeadlockDetected".to_string(),
            message: error.to_string(),
        },
        _ => {
            tracing::warn!(target: "slatedb_graph_kernel", error = %error, "Bolt suppressed internal graph error");
            BoltError::Backend("internal query execution error".to_string())
        }
    }
}

#[cfg(test)]
mod structural_relationship_id_tests {
    use super::*;
    use crate::{QueryPathNode, QueryPathRelationship};
    use std::collections::BTreeMap;

    /// A relationship with no stored id gets a synthetic one, which must stay
    /// clear of the non-negative ids real relationships use. Before the
    /// parentheses, the third relationship of a path got id 1.
    #[test]
    fn synthetic_path_relationship_ids_stay_negative_and_distinct() {
        let path = QueryPath {
            nodes: (1..=6)
                .map(|id| QueryPathNode {
                    id,
                    labels: Vec::new(),
                    properties: BTreeMap::new(),
                })
                .collect(),
            relationships: (1..=5)
                .map(|src| QueryPathRelationship {
                    id: None,
                    edge_type: "E".to_string(),
                    src,
                    dst: src + 1,
                    properties: BTreeMap::new(),
                })
                .collect(),
        };
        let ids = query_path_to_bolt(&path)
            .unwrap()
            .rels
            .iter()
            .map(|rel| rel.id)
            .collect::<Vec<_>>();
        assert_eq!(ids, vec![-1, -2, -3, -4, -5]);
    }
}
