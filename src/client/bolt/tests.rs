use super::values::bolt_parameter_to_property;
use super::wire::strict_decode_client_message;
use super::*;
use crate::{
    ClientQueryServiceConfig, ObjectStoreNodeDirectory, ObjectStoreWriterLeaseDirectory,
    PlacementConfig, PlacementView, QueryCellClient, QueryColumn, QueryContext, QueryCursorToken,
    QueryFloat, QueryParameterValue, QueryPath, QueryPathNode, QueryPathRelationship,
    QueryResultPage, QueryResultSet, QueryRow, QueryTransportAction, QueryTransportScopeGrant,
    QueryValue, RoutedGraphCluster, StaticClientDatabaseResolver,
    StaticQueryTransportScopeAuthorizer, StaticQueryTransportTlsServerConfigProvider,
    VertexPropertyValue,
};
use boltr::chunk::{ChunkReader, ChunkWriter};
use boltr::client::BoltSession;
use boltr::message::encode::encode_client_message;
use boltr::message::sig;
use boltr::packstream::marker;
use slatedb::object_store::memory::InMemory;
use slatedb::object_store::ObjectStore;
use std::collections::HashMap;
use tokio::io::{duplex, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

struct BoltTestClient;

#[test]
fn bolt_consistency_metadata_accepts_only_causal_or_strong() {
    assert_eq!(
        bolt_read_consistency(&BoltDict::from([(
            "consistency".to_string(),
            BoltValue::String("strong".to_string()),
        )]))
        .unwrap(),
        Some(ClientReadConsistency::Strong)
    );
    assert_eq!(
        bolt_read_consistency(&BoltDict::from([(
            "tx_metadata".to_string(),
            BoltValue::Dict(BoltDict::from([(
                "hydradb.consistency".to_string(),
                BoltValue::String("causal".to_string()),
            )])),
        )]))
        .unwrap(),
        Some(ClientReadConsistency::Causal)
    );
    assert!(bolt_read_consistency(&BoltDict::from([(
        "consistency".to_string(),
        BoltValue::String("eventual".to_string()),
    )]))
    .is_err());
}

#[async_trait::async_trait]
impl QueryCellClient for BoltTestClient {
    async fn execute_cypher_rows(
        &self,
        _context: QueryContext,
        _query: &str,
    ) -> Result<QueryResultSet> {
        Ok(QueryResultSet::new(
            vec![QueryColumn::new("answer")],
            vec![QueryRow::new(vec![QueryValue::Count(42)])],
        )
        .with_read_epoch(9)
        .with_storage_sequence(9))
    }

    async fn execute_cypher_rows_page(
        &self,
        context: QueryContext,
        query: &str,
        _cursor: Option<QueryCursorToken>,
        _page_size: usize,
    ) -> Result<QueryResultPage> {
        let result = self.execute_cypher_rows(context, query).await?;
        Ok(QueryResultPage::new(result.columns, result.rows, None))
    }

    async fn current_storage_sequence(
        &self,
        _scope: &GraphScope,
        _cell_id: &str,
    ) -> Result<Option<u64>> {
        Ok(Some(9))
    }
}

struct PagedBoltTestClient;

#[async_trait::async_trait]
impl QueryCellClient for PagedBoltTestClient {
    async fn execute_cypher_rows(
        &self,
        _context: QueryContext,
        _query: &str,
    ) -> Result<QueryResultSet> {
        Ok(QueryResultSet::new(
            vec![QueryColumn::new("answer")],
            (1..=5)
                .map(|value| QueryRow::new(vec![QueryValue::Count(value)]))
                .collect(),
        )
        .with_read_epoch(9)
        .with_storage_sequence(9))
    }

    async fn execute_cypher_rows_page(
        &self,
        _context: QueryContext,
        _query: &str,
        cursor: Option<QueryCursorToken>,
        page_size: usize,
    ) -> Result<QueryResultPage> {
        let rows: Vec<_> = (1..=5)
            .map(|value| QueryRow::new(vec![QueryValue::Count(value)]))
            .collect();
        let offset = cursor.map_or(0, |cursor| cursor.offset as usize);
        let end = (offset + page_size).min(rows.len());
        Ok(QueryResultPage::new(
            vec![QueryColumn::new("answer")],
            rows[offset..end].to_vec(),
            (end < rows.len()).then(|| QueryCursorToken::new(end as u64)),
        ))
    }

    async fn current_storage_sequence(
        &self,
        _scope: &GraphScope,
        _cell_id: &str,
    ) -> Result<Option<u64>> {
        Ok(Some(9))
    }
}

struct NativePathBoltTestClient;

#[async_trait::async_trait]
impl QueryCellClient for NativePathBoltTestClient {
    async fn execute_cypher_rows(
        &self,
        _context: QueryContext,
        _query: &str,
    ) -> Result<QueryResultSet> {
        Ok(QueryResultSet::new(
            vec![QueryColumn::new("path")],
            vec![QueryRow::new(vec![QueryValue::Path(Box::new(QueryPath {
                nodes: vec![
                    QueryPathNode {
                        id: 1,
                        labels: vec!["Entity".to_string()],
                        properties: BTreeMap::new(),
                    },
                    QueryPathNode {
                        id: 2,
                        labels: vec!["Entity".to_string()],
                        properties: BTreeMap::new(),
                    },
                ],
                relationships: vec![QueryPathRelationship {
                    id: Some(7),
                    edge_type: "RELATES".to_string(),
                    src: 1,
                    dst: 2,
                    properties: BTreeMap::new(),
                }],
            }))])],
        )
        .with_read_epoch(9)
        .with_storage_sequence(9))
    }

    async fn execute_cypher_rows_page(
        &self,
        context: QueryContext,
        query: &str,
        _cursor: Option<QueryCursorToken>,
        _page_size: usize,
    ) -> Result<QueryResultPage> {
        let result = self.execute_cypher_rows(context, query).await?;
        Ok(QueryResultPage::new(result.columns, result.rows, None))
    }

    async fn current_storage_sequence(
        &self,
        _scope: &GraphScope,
        _cell_id: &str,
    ) -> Result<Option<u64>> {
        Ok(Some(9))
    }
}

struct BlockingBoltTestClient {
    started: std::sync::atomic::AtomicBool,
}

#[async_trait::async_trait]
impl QueryCellClient for BlockingBoltTestClient {
    async fn execute_cypher_rows(
        &self,
        context: QueryContext,
        _query: &str,
    ) -> Result<QueryResultSet> {
        let token = context
            .cancellation_token
            .ok_or_else(|| GraphError::CorruptValue {
                key: "bolt/test/cancellation".to_string(),
                reason: "missing cancellation token".to_string(),
            })?;
        self.started
            .store(true, std::sync::atomic::Ordering::SeqCst);
        token.cancelled().await;
        Err(GraphError::QueryTimeout {
            operation: "bolt_test_cancelled",
            elapsed_ms: 0,
            limit_ms: 0,
        })
    }

    async fn execute_cypher_rows_page(
        &self,
        context: QueryContext,
        query: &str,
        _cursor: Option<QueryCursorToken>,
        _page_size: usize,
    ) -> Result<QueryResultPage> {
        let result = self.execute_cypher_rows(context, query).await?;
        Ok(QueryResultPage::new(result.columns, result.rows, None))
    }

    async fn current_storage_sequence(
        &self,
        _scope: &GraphScope,
        _cell_id: &str,
    ) -> Result<Option<u64>> {
        Ok(Some(9))
    }
}

fn bolt_test_service() -> ClientQueryService {
    bolt_service_for(Arc::new(BoltTestClient))
}

fn bolt_service_for(client: Arc<dyn QueryCellClient>) -> ClientQueryService {
    let authorizer = StaticQueryTransportScopeAuthorizer::new()
        .with_bearer_grant(
            "bolt-secret",
            QueryTransportScopeGrant::read_graph(GraphScope::default()),
        )
        .unwrap();
    ClientQueryService::new(
        client,
        ClientQueryServiceConfig::default()
            .with_required_bearer_token("bolt-secret")
            .with_scope_authorizer(Arc::new(authorizer)),
    )
    .unwrap()
}

fn bolt_test_config() -> BoltServerConfig {
    let resolver = StaticClientDatabaseResolver::single(
        "default",
        ClientQueryTarget::new(GraphScope::default(), "cell-a").unwrap(),
    )
    .unwrap();
    BoltServerConfig::new(Arc::new(resolver)).insecure_allow_plaintext()
}

#[tokio::test]
async fn classic_handshake_selects_highest_supported_version_in_client_order() {
    let (mut client, mut server) = duplex(64);
    let server_task = tokio::spawn(async move { bolt_server_handshake(&mut server).await });
    client.write_all(&BOLT_MAGIC).await.unwrap();
    client
        .write_all(&[
            0, 2, 6, 5, // 5.6 through 5.4
            0, 0, 2, 5, // 5.2
            0, 0, 0, 0, 0, 0, 0, 0,
        ])
        .await
        .unwrap();
    let mut selected = [0_u8; 4];
    client.read_exact(&mut selected).await.unwrap();
    assert_eq!(selected, [0, 0, 4, 5]);
    assert_eq!(server_task.await.unwrap().unwrap(), (5, 4));
}

#[tokio::test]
async fn manifest_handshake_offers_and_validates_bolt_5_range() {
    let (mut client, mut server) = duplex(64);
    let server_task = tokio::spawn(async move { bolt_server_handshake(&mut server).await });
    client.write_all(&BOLT_MAGIC).await.unwrap();
    client
        .write_all(&[
            0, 0, 1, 0xff, // Manifest v1
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ])
        .await
        .unwrap();
    let mut response = [0_u8; 10];
    client.read_exact(&mut response).await.unwrap();
    assert_eq!(response, [0, 0, 1, 0xff, 1, 0, 3, 4, 5, 0]);
    client.write_all(&[0, 0, 4, 5, 0]).await.unwrap();
    assert_eq!(server_task.await.unwrap().unwrap(), (5, 4));
}

#[tokio::test]
async fn a_concrete_version_beside_the_manifest_is_answered_at_once() {
    // As Neo4j's drivers propose: the manifest first, then version ranges.
    let (mut client, mut server) = duplex(64);
    let server_task = tokio::spawn(async move { bolt_server_handshake(&mut server).await });
    client.write_all(&BOLT_MAGIC).await.unwrap();
    client
        .write_all(&[
            0, 0, 1, 0xff, // Manifest v1
            0, 8, 8, 5, // 5.8 down to 5.0
            0, 0, 4, 4, // 4.4
            0, 0, 0, 0,
        ])
        .await
        .unwrap();
    let mut selected = [0_u8; 4];
    client.read_exact(&mut selected).await.unwrap();
    assert_eq!(selected, [0, 0, 4, 5]);
    assert_eq!(server_task.await.unwrap().unwrap(), (5, 4));
}

#[test]
fn bolt_value_conversion_rejects_unsigned_overflow() {
    assert!(query_value_to_bolt(&QueryValue::Count(u64::MAX)).is_err());
    assert_eq!(
        query_value_to_bolt(&QueryValue::Property(VertexPropertyValue::Float(
            QueryFloat(42.5)
        )))
        .unwrap(),
        BoltValue::Float(42.5)
    );
    assert_eq!(
        bolt_parameter_to_property("offset", &BoltValue::Integer(-1)).unwrap(),
        VertexPropertyValue::SignedInteger(-1)
    );
    assert_eq!(
        query_value_to_bolt(&QueryValue::Property(VertexPropertyValue::SignedInteger(
            -1
        )))
        .unwrap(),
        BoltValue::Integer(-1)
    );
}

#[test]
fn bolt_path_conversion_preserves_incoming_relationship_direction() {
    let value = query_value_to_bolt(&QueryValue::Path(Box::new(QueryPath {
        nodes: vec![
            QueryPathNode {
                id: 2,
                labels: vec!["Entity".to_string()],
                properties: BTreeMap::new(),
            },
            QueryPathNode {
                id: 1,
                labels: vec!["Entity".to_string()],
                properties: BTreeMap::new(),
            },
        ],
        relationships: vec![QueryPathRelationship {
            id: Some(9),
            edge_type: "RELATES".to_string(),
            src: 1,
            dst: 2,
            properties: BTreeMap::new(),
        }],
    })))
    .unwrap();
    let BoltValue::Path(path) = value else {
        panic!("path query value must encode as a Bolt path");
    };
    assert_eq!(path.indices, vec![-1, 1]);
    assert_eq!(path.rels[0].id, 9);
    assert_eq!(path.nodes[0].id, 2);
    assert_eq!(path.nodes[1].id, 1);
}

#[test]
fn bolt_parameters_decode_nested_unwind_rows_without_changing_scalar_types() {
    let value = BoltValue::List(vec![BoltValue::Dict(BoltDict::from([
        ("src".to_string(), BoltValue::Integer(7)),
        ("active".to_string(), BoltValue::Boolean(true)),
    ]))]);
    assert_eq!(
        bolt_parameter_to_query_value("rows", &value).unwrap(),
        QueryParameterValue::List(vec![QueryParameterValue::Map(BTreeMap::from([
            (
                "active".to_string(),
                QueryParameterValue::Scalar(VertexPropertyValue::Bool(true)),
            ),
            (
                "src".to_string(),
                QueryParameterValue::Scalar(VertexPropertyValue::Integer(7)),
            ),
        ]))])
    );
}

#[test]
fn strict_decoder_rejects_surplus_fields_and_excessive_nesting() {
    let mut hello = BytesMut::new();
    encode_client_message(
        &mut hello,
        &ClientMessage::Hello {
            extra: BoltDict::new(),
        },
    );
    hello.extend_from_slice(&[marker::NULL]);
    assert!(strict_decode_client_message(&hello)
        .unwrap_err()
        .to_string()
        .contains("trailing"));

    assert!(strict_decode_client_message(&[0xb0, sig::HELLO])
        .unwrap_err()
        .to_string()
        .contains("expected 1"));

    let mut nested = vec![0xb1, sig::HELLO];
    nested.extend(std::iter::repeat_n(0x91, BOLT_MAX_PACKSTREAM_DEPTH + 1));
    nested.push(marker::NULL);
    assert!(strict_decode_client_message(&nested)
        .unwrap_err()
        .to_string()
        .contains("nesting exceeds"));
}

#[tokio::test]
async fn bolt_server_runs_autocommit_queries_and_rejects_fake_transactions() {
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        bolt_test_service(),
        bolt_test_config(),
    )
    .await
    .unwrap();
    let mut session = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    assert_eq!(session.version(), (5, 4));
    let result = session
        .run("MATCH (n {id: 1}) RETURN n.id AS answer")
        .await
        .unwrap();
    assert_eq!(result.columns, vec!["answer"]);
    assert_eq!(result.records, vec![vec![BoltValue::Integer(42)]]);
    assert!(result
        .summary
        .get("bookmark")
        .and_then(BoltValue::as_str)
        .unwrap()
        .starts_with("sgk:1:"));

    // Explicit read transactions: BEGIN, reads, COMMIT (or ROLLBACK). Drivers'
    // managed transactions all go through BEGIN.
    session.begin().await.unwrap();
    let in_transaction = session
        .run("MATCH (n {id: 1}) RETURN n.id AS answer")
        .await
        .unwrap();
    assert_eq!(in_transaction.records, vec![vec![BoltValue::Integer(42)]]);
    session.commit().await.unwrap();
    session.begin().await.unwrap();
    session.rollback().await.unwrap();
    session.begin().await.unwrap();
    assert!(session.begin().await.is_err(), "transactions do not nest");
    session.reset().await.unwrap();
    assert_eq!(
        session
            .run("MATCH (n {id: 1}) RETURN n.id AS answer")
            .await
            .unwrap()
            .records
            .len(),
        1
    );
    session.close().await.unwrap();
    server.stop().await.unwrap();
}

#[tokio::test]
async fn bolt_server_runs_native_path_procedure_calls() {
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        bolt_service_for(Arc::new(NativePathBoltTestClient)),
        bolt_test_config(),
    )
    .await
    .unwrap();
    let mut session = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    let result = session
        .run(
            "CALL algo.MSpaths({sourceLabel: 'Entity', sourceProperty: 'name', \
             sourceValues: ['alpha', 'beta'], targetValues: ['alpha', 'beta'], \
             pairwise: true, relTypes: ['RELATES'], maxLen: 3, \
             relDirection: 'both', pathCount: 5, \
             fairRelationshipVariants: true, resultLimit: 100}) \
             YIELD path RETURN path",
        )
        .await
        .unwrap();
    assert_eq!(result.columns, vec!["path"]);
    assert_eq!(result.records.len(), 1);
    assert!(matches!(result.records[0].as_slice(), [BoltValue::Path(_)]));
    session.close().await.unwrap();
    server.stop().await.unwrap();
}

/// `UNWIND $rows … CREATE (a)-[:R]->(b)` creates a relationship per row,
/// even one identical to an existing relationship (Cypher's multigraph). The
/// batch path wrote structural edges, a set, so repeats created nothing.
#[tokio::test]
async fn unwind_create_batches_create_parallel_relationships() {
    let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let placement = ObjectStoreNodeDirectory::new(["cell-a"], ["node-a"]).unwrap();
    let cluster = RoutedGraphCluster::open_promotable(
        "bolt-parallel-create/data",
        "node-a",
        placement,
        test_placement_view("node-a", &["node-a"]),
        object_store,
    )
    .await
    .unwrap();
    cluster
        .execute_cypher(
            QueryContext::new("cell-a", "setup"),
            "CREATE (:X {id: 1}), (:X {id: 2})",
        )
        .await
        .unwrap();
    let edge = crate::QueryBatchEdge { src: 1, dst: 2 };
    for attempt in 0..2 {
        // Two identical rows in one statement, the statement run twice.
        cluster
            .execute_batch(
                QueryContext::new("cell-a", format!("labeled-{attempt}")),
                crate::QueryBatchOperation::CreateEdgesBetweenLabeledVertices {
                    edge_type: "R".to_string(),
                    edges: vec![edge, edge],
                    source_label: "X".to_string(),
                    destination_label: "X".to_string(),
                },
            )
            .await
            .unwrap();
        cluster
            .execute_batch(
                QueryContext::new("cell-a", format!("unlabeled-{attempt}")),
                crate::QueryBatchOperation::CreateEdges {
                    edge_type: "S".to_string(),
                    edges: vec![edge, edge],
                },
            )
            .await
            .unwrap();
    }
    for edge_type in ["R", "S"] {
        let rows = cluster
            .execute_cypher_rows(
                QueryContext::new("cell-a", format!("count-{edge_type}")),
                &format!("MATCH ({{id: 1}})-[r:{edge_type}]->({{id: 2}}) RETURN count(r)"),
            )
            .await
            .unwrap()
            .rows;
        assert_eq!(rows[0].values, vec![QueryValue::Count(4)], "{edge_type}");
    }
}

#[tokio::test]
async fn bolt_server_answers_catalog_procedures_and_constant_return() {
    let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let placement = ObjectStoreNodeDirectory::new(["cell-a"], ["node-a"]).unwrap();
    let cluster = Arc::new(
        RoutedGraphCluster::open_promotable(
            "bolt-catalog/data",
            "node-a",
            placement,
            test_placement_view("node-a", &["node-a"]),
            object_store,
        )
        .await
        .unwrap(),
    );
    let scope = GraphScope::default();
    let authorizer = StaticQueryTransportScopeAuthorizer::new()
        .with_bearer_grant(
            "bolt-secret",
            QueryTransportScopeGrant::graph(
                scope.clone(),
                [QueryTransportAction::Read, QueryTransportAction::Write],
            ),
        )
        .unwrap();
    let service = ClientQueryService::new(
        cluster.clone(),
        ClientQueryServiceConfig::default()
            .with_required_bearer_token("bolt-secret")
            .with_scope_authorizer(Arc::new(authorizer)),
    )
    .unwrap();
    let resolver = StaticClientDatabaseResolver::single(
        "default",
        ClientQueryTarget::new(scope, "cell-a").unwrap(),
    )
    .unwrap();
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        service,
        BoltServerConfig::new(Arc::new(resolver)).insecure_allow_plaintext(),
    )
    .await
    .unwrap();
    let mut session = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    let _created = session
        .run("CREATE (a:Person {id: 1})-[:KNOWS]->(b:Movie {id: 2})")
        .await
        .unwrap();

    // Reads report the snapshot they ran on; the service builds the bookmark
    // from it, so these must carry one like any MATCH.
    let constant = session.run("RETURN 1 AS ok").await.unwrap();
    assert_eq!(constant.columns, vec!["ok".to_string()]);
    assert_eq!(constant.records.len(), 1);
    let labels = session.run("CALL db.labels()").await.unwrap();
    assert_eq!(labels.columns, vec!["label".to_string()]);
    assert_eq!(labels.records.len(), 2);
    let types = session
        .run("CALL db.relationshipTypes() YIELD relationshipType")
        .await
        .unwrap();
    assert_eq!(types.records.len(), 1);
    let components = session.run("CALL dbms.components()").await.unwrap();
    assert_eq!(
        components.columns,
        ["name", "versions", "edition"].map(String::from).to_vec()
    );
}

#[tokio::test]
async fn bolt_server_executes_autocommit_create_on_routed_cluster() {
    let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let placement = ObjectStoreNodeDirectory::new(["cell-a"], ["node-a"]).unwrap();
    let cluster = Arc::new(
        RoutedGraphCluster::open_promotable(
            "bolt-create/data",
            "node-a",
            placement,
            test_placement_view("node-a", &["node-a"]),
            object_store,
        )
        .await
        .unwrap(),
    );
    let scope = GraphScope::default();
    let authorizer = StaticQueryTransportScopeAuthorizer::new()
        .with_bearer_grant(
            "bolt-secret",
            QueryTransportScopeGrant::graph(
                scope.clone(),
                [
                    QueryTransportAction::Read,
                    QueryTransportAction::Write,
                    QueryTransportAction::Cancel,
                ],
            ),
        )
        .unwrap();
    let service = ClientQueryService::new(
        cluster.clone(),
        ClientQueryServiceConfig::default()
            .with_required_bearer_token("bolt-secret")
            .with_scope_authorizer(Arc::new(authorizer)),
    )
    .unwrap();
    let resolver = StaticClientDatabaseResolver::single(
        "default",
        ClientQueryTarget::new(scope, "cell-a").unwrap(),
    )
    .unwrap();
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        service,
        BoltServerConfig::new(Arc::new(resolver)).insecure_allow_plaintext(),
    )
    .await
    .unwrap();
    let mut session = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    let result = session
        .run("CREATE (a {id: 1})-[:FOLLOWS]->(b {id: 2})")
        .await
        .unwrap();
    assert!(result.columns.is_empty());
    assert!(result.records.is_empty());
    assert!(cluster
        .shard("cell-a")
        .unwrap()
        .edge_exists("cell-a", "FOLLOWS", 1, 2)
        .await
        .unwrap());

    let _ = session
        .run(
            // Node 1 is matched: a CREATE of `{id: 1}` would be a new node
            // (`id` is a property, as in Neo4j).
            "MATCH (a {id: 1}) CREATE (a)-[:FOLLOWS]->({id: 3}), \
             (a)-[:FOLLOWS]->({id: 4})",
        )
        .await
        .unwrap();
    assert_eq!(
        cluster
            .shard("cell-a")
            .unwrap()
            .out_neighbors_batch("cell-a", "FOLLOWS", [1])
            .await
            .unwrap()[0]
            .neighbors,
        vec![2, 3, 4]
    );

    let _ = session
        .run("MATCH ({id: 1})-[r:FOLLOWS]->() DELETE r")
        .await
        .unwrap();
    assert!(cluster
        .shard("cell-a")
        .unwrap()
        .out_neighbors_batch("cell-a", "FOLLOWS", [1])
        .await
        .unwrap()[0]
        .neighbors
        .is_empty());

    let edge_rows = BoltValue::List(vec![
        BoltValue::Dict(BoltDict::from([
            ("src".to_string(), BoltValue::Integer(10)),
            ("dst".to_string(), BoltValue::Integer(20)),
        ])),
        BoltValue::Dict(BoltDict::from([
            ("src".to_string(), BoltValue::Integer(10)),
            ("dst".to_string(), BoltValue::Integer(21)),
        ])),
        BoltValue::Dict(BoltDict::from([
            ("src".to_string(), BoltValue::Integer(11)),
            ("dst".to_string(), BoltValue::Integer(22)),
        ])),
    ]);
    let _ = session
        .run_with_params(
            "UNWIND $edges AS edge \
             CREATE ({id: edge.src})-[:FOLLOWS]->({id: edge.dst})",
            BoltDict::from([("edges".to_string(), edge_rows.clone())]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    let vertex_rows = BoltValue::List(vec![
        BoltValue::Dict(BoltDict::from([
            ("vertex".to_string(), BoltValue::Integer(70)),
            (
                "entity_id".to_string(),
                BoltValue::String("entity-a".to_string()),
            ),
            ("active".to_string(), BoltValue::Boolean(true)),
            (
                "tenant_id".to_string(),
                BoltValue::String("tenant-a".to_string()),
            ),
            (
                "sub_tenant_id".to_string(),
                BoltValue::String("sub-a".to_string()),
            ),
        ])),
        BoltValue::Dict(BoltDict::from([
            ("vertex".to_string(), BoltValue::Integer(71)),
            (
                "entity_id".to_string(),
                BoltValue::String("entity-b".to_string()),
            ),
            ("active".to_string(), BoltValue::Boolean(true)),
            (
                "tenant_id".to_string(),
                BoltValue::String("tenant-a".to_string()),
            ),
            (
                "sub_tenant_id".to_string(),
                BoltValue::String("sub-a".to_string()),
            ),
        ])),
    ]);
    let _ = session
        .run_with_params(
            "UNWIND $rows AS row MERGE (n {id: row.vertex}) \
             SET n:Entity, n.entity_id = row.entity_id, n.active = row.active, \
                 n.tenant_id = row.tenant_id, n.sub_tenant_id = row.sub_tenant_id",
            BoltDict::from([("rows".to_string(), vertex_rows)]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    let upserted = session
        .run("MATCH (n:Entity {entity_id: 'entity-a'}) RETURN n.id AS id, n.active AS active")
        .await
        .unwrap();
    assert_eq!(
        upserted.records,
        vec![vec![BoltValue::Integer(70), BoltValue::Boolean(true)]]
    );
    let _ = session
        .run_with_params(
            "UNWIND $rows AS row MERGE (n {id: row.vertex}) \
             SET n:Entity, n.name = row.name",
            BoltDict::from([(
                "rows".to_string(),
                BoltValue::List(vec![BoltValue::Dict(BoltDict::from([
                    ("vertex".to_string(), BoltValue::Integer(70)),
                    (
                        "name".to_string(),
                        BoltValue::String("Entity A".to_string()),
                    ),
                ]))]),
            )]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    let merged = session
        .run(
            "MATCH (n:Entity {entity_id: 'entity-a'}) \
             RETURN n.active AS active, n.name AS name",
        )
        .await
        .unwrap();
    assert_eq!(
        merged.records,
        vec![vec![
            BoltValue::Boolean(true),
            BoltValue::String("Entity A".to_string()),
        ]]
    );

    let relationship_rows = BoltValue::List(vec![BoltValue::Dict(BoltDict::from([
        ("source_vertex".to_string(), BoltValue::Integer(70)),
        ("destination_vertex".to_string(), BoltValue::Integer(71)),
        ("relationship_vertex".to_string(), BoltValue::Integer(900)),
        (
            "relationship_id".to_string(),
            BoltValue::String("relationship-a".to_string()),
        ),
        (
            "chunk_id".to_string(),
            BoltValue::String("chunk-a".to_string()),
        ),
    ]))]);
    let relationship_query = "UNWIND $rows AS row \
         MATCH (s:Entity {id: row.source_vertex}), \
               (d:Entity {id: row.destination_vertex}) \
         CREATE (s)-[:RELATES {id: row.relationship_vertex, \
                 relationship_id: row.relationship_id, chunk_id: row.chunk_id}]->(d)";
    for _ in 0..2 {
        let _ = session
            .run_with_params(
                relationship_query,
                BoltDict::from([("rows".to_string(), relationship_rows.clone())]),
                BoltDict::new(),
            )
            .await
            .unwrap();
    }
    let updated_relationship_rows = BoltValue::List(vec![BoltValue::Dict(BoltDict::from([
        ("source_vertex".to_string(), BoltValue::Integer(70)),
        ("destination_vertex".to_string(), BoltValue::Integer(71)),
        ("relationship_vertex".to_string(), BoltValue::Integer(900)),
        (
            "relationship_id".to_string(),
            BoltValue::String("relationship-a".to_string()),
        ),
        (
            "chunk_id".to_string(),
            BoltValue::String("chunk-b".to_string()),
        ),
    ]))]);
    let _ = session
        .run_with_params(
            relationship_query,
            BoltDict::from([("rows".to_string(), updated_relationship_rows)]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    let relationship = session
        .run(
            "MATCH ({id: 70})-[r:RELATES {relationship_id: 'relationship-a'}]->({id: 71}) \
             RETURN r.chunk_id AS chunk_id ORDER BY chunk_id",
        )
        .await
        .unwrap();
    assert_eq!(
        relationship.records,
        vec![
            vec![BoltValue::String("chunk-a".to_string())],
            vec![BoltValue::String("chunk-a".to_string())],
            vec![BoltValue::String("chunk-b".to_string())],
        ]
    );
    let merge_created_relationship_rows = BoltValue::List(vec![BoltValue::Dict(BoltDict::from([
        ("source_vertex".to_string(), BoltValue::Integer(70)),
        ("destination_vertex".to_string(), BoltValue::Integer(71)),
        ("relationship_vertex".to_string(), BoltValue::Integer(900)),
        ("replayed".to_string(), BoltValue::Boolean(true)),
    ]))]);
    let _ = session
        .run_with_params(
            "UNWIND $rows AS row \
             MATCH (s:Entity {id: row.source_vertex}), \
                   (d:Entity {id: row.destination_vertex}) \
             MERGE (s)-[r:RELATES {id: row.relationship_vertex}]->(d) \
             SET r.replayed = row.replayed",
            BoltDict::from([("rows".to_string(), merge_created_relationship_rows)]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    let merged_created_relationships = session
        .run(
            "MATCH ({id: 70})-[r:RELATES {id: 900, replayed: true}]->({id: 71}) \
             RETURN count(*) AS count",
        )
        .await
        .unwrap();
    assert_eq!(
        merged_created_relationships.records,
        vec![vec![BoltValue::Integer(3)]]
    );
    let merge_relationship_query = "UNWIND $rows AS row \
         MATCH (s:Entity {id: row.source_vertex}), \
               (d:Entity {id: row.destination_vertex}) \
         MERGE (s)-[r:RELATES {id: row.relationship_vertex}]->(d) \
         SET r.relationship_id = row.relationship_id, r.chunk_id = row.chunk_id";
    let merge_relationship_rows = BoltValue::List(vec![BoltValue::Dict(BoltDict::from([
        ("source_vertex".to_string(), BoltValue::Integer(70)),
        ("destination_vertex".to_string(), BoltValue::Integer(71)),
        ("relationship_vertex".to_string(), BoltValue::Integer(901)),
        (
            "relationship_id".to_string(),
            BoltValue::String("relationship-merge".to_string()),
        ),
        (
            "chunk_id".to_string(),
            BoltValue::String("chunk-a".to_string()),
        ),
    ]))]);
    let _ = session
        .run_with_params(
            merge_relationship_query,
            BoltDict::from([("rows".to_string(), merge_relationship_rows)]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    let merge_update_rows = BoltValue::List(vec![BoltValue::Dict(BoltDict::from([
        ("source_vertex".to_string(), BoltValue::Integer(70)),
        ("destination_vertex".to_string(), BoltValue::Integer(71)),
        ("relationship_vertex".to_string(), BoltValue::Integer(901)),
        (
            "chunk_id".to_string(),
            BoltValue::String("chunk-b".to_string()),
        ),
    ]))]);
    let _ = session
        .run_with_params(
            "UNWIND $rows AS row \
             MATCH (s:Entity {id: row.source_vertex}), \
                   (d:Entity {id: row.destination_vertex}) \
             MERGE (s)-[r:RELATES {id: row.relationship_vertex}]->(d) \
             SET r.chunk_id = row.chunk_id",
            BoltDict::from([("rows".to_string(), merge_update_rows)]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    let merged_relationship = session
        .run(
            "MATCH ({id: 70})-[r:RELATES {relationship_id: 'relationship-merge'}]->({id: 71}) \
             RETURN r.chunk_id AS chunk_id",
        )
        .await
        .unwrap();
    assert_eq!(
        merged_relationship.records,
        vec![vec![BoltValue::String("chunk-b".to_string())]]
    );
    let _ = session
        .run(
            "MATCH (scope:Entity {tenant_id: 'tenant-a', sub_tenant_id: 'sub-a'}) \
                   -[r:RELATES {relationship_id: 'relationship-a'}]->() \
             SET r.superseded_by = 'relationship-b', r.valid_to = 42.5",
        )
        .await
        .unwrap();
    let updated_relationship = session
        .run(
            "MATCH ({id: 70})-[r:RELATES {relationship_id: 'relationship-a'}]->({id: 71}) \
             WHERE r.superseded_by = 'relationship-b' AND r.valid_to = 42.5 \
             RETURN count(*) AS count",
        )
        .await
        .unwrap();
    assert_eq!(
        updated_relationship.records,
        vec![vec![BoltValue::Integer(3)]]
    );
    let _ = session
        .run(
            "MATCH (scope:Entity {tenant_id: 'tenant-a', sub_tenant_id: 'sub-a'}) \
                   -[r:RELATES]->() \
             WHERE r.chunk_id = 'chunk-a' OR r.chunk_id = 'chunk-b' DELETE r",
        )
        .await
        .unwrap();
    let deleted_relationship = session
        .run(
            "MATCH ({id: 70})-[r:RELATES {relationship_id: 'relationship-a'}]->({id: 71}) \
             RETURN count(*) AS count",
        )
        .await
        .unwrap();
    assert_eq!(
        deleted_relationship.records,
        vec![vec![BoltValue::Integer(0)]]
    );
    let _ = session
        .run("CREATE (:Source {id: 60})-[:SEED]->(:Source {id: 61})")
        .await
        .unwrap();
    let shard = cluster.shard("cell-a").unwrap();
    shard
        .write_edge_mutations_batch(
            "cell-a",
            vec![crate::EdgeMutation {
                cell_id: "cell-a".to_string(),
                edge_type: "FORCEFUL_RELATION".to_string(),
                src: 60,
                dst: 61,
                idempotency_key: "bolt-matched-create-direct-check".to_string(),
            }],
        )
        .await
        .unwrap();
    shard
        .delete_edge(crate::EdgeMutation {
            cell_id: "cell-a".to_string(),
            edge_type: "FORCEFUL_RELATION".to_string(),
            src: 60,
            dst: 61,
            idempotency_key: "bolt-matched-create-direct-cleanup".to_string(),
        })
        .await
        .unwrap();
    let matched_edge_rows = BoltValue::List(vec![BoltValue::Dict(BoltDict::from([
        ("source_vertex".to_string(), BoltValue::Integer(60)),
        ("related_vertex".to_string(), BoltValue::Integer(61)),
    ]))]);
    let _ = session
        .run_with_params(
            "UNWIND $rows AS row \
             MATCH (s:Source {id: row.source_vertex}), \
                   (r:Source {id: row.related_vertex}) \
             CREATE (s)-[:FORCEFUL_RELATION]->(r)",
            BoltDict::from([("rows".to_string(), matched_edge_rows)]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert!(cluster
        .shard("cell-a")
        .unwrap()
        .edge_exists("cell-a", "FORCEFUL_RELATION", 60, 61)
        .await
        .unwrap());

    // Write summaries carry `contains-updates`, which drivers report as
    // `SummaryCounters.contains_updates`; a write that changes nothing says
    // so, and a read keeps type "r" with no stats.
    let contains_updates = |summary: &BoltDict| match summary.get("stats") {
        Some(BoltValue::Dict(stats)) => stats.get("contains-updates").cloned(),
        _ => None,
    };
    // A write that goes on to RETURN streams the RETURN's rows: RUN declares
    // its columns (it declared none, and the first page then failed as
    // "result columns changed between cursor pages").
    let returned = session
        .run("UNWIND [1, 2] AS x CREATE (n:Ret {num: x}) RETURN n.num AS num")
        .await
        .unwrap();
    assert_eq!(
        returned.records,
        vec![vec![BoltValue::Integer(1)], vec![BoltValue::Integer(2)]]
    );
    assert_eq!(
        contains_updates(&returned.summary),
        Some(BoltValue::Boolean(true))
    );
    let updated = session
        .run("MATCH (n:Ret) WHERE n.num = 1 SET n.num = 10 RETURN n.num AS num")
        .await
        .unwrap();
    assert_eq!(updated.records, vec![vec![BoltValue::Integer(10)]]);
    let created = session.run("CREATE (:Stat {id: 80})").await.unwrap();
    assert_eq!(
        created.summary.get("type"),
        Some(&BoltValue::String("w".to_string()))
    );
    assert_eq!(
        contains_updates(&created.summary),
        Some(BoltValue::Boolean(true))
    );
    let merged = session.run("MERGE (n {id: 81}) SET n:Stat").await.unwrap();
    assert_eq!(
        contains_updates(&merged.summary),
        Some(BoltValue::Boolean(true))
    );
    let unchanged = session.run("MERGE (n {id: 81}) SET n:Stat").await.unwrap();
    assert_eq!(
        contains_updates(&unchanged.summary),
        Some(BoltValue::Boolean(false))
    );
    let read = session
        .run("MATCH (n:Stat) RETURN count(n) AS count")
        .await
        .unwrap();
    assert_eq!(
        read.summary.get("type"),
        Some(&BoltValue::String("r".to_string()))
    );
    assert_eq!(contains_updates(&read.summary), None);

    // A write transaction commits its writes once, at COMMIT; any number of
    // writes, all or nothing: a RESET (after a failure) or a ROLLBACK leaves
    // none of them written.
    session.begin().await.unwrap();
    let _ = session.run("CREATE (:Tx {id: 90})").await.unwrap();
    let committed = session.commit().await.unwrap();
    assert!(committed.contains_key("bookmark"));
    session.begin().await.unwrap();
    let _ = session.run("CREATE (:Tx {id: 91})").await.unwrap();
    let _ = session.run("CREATE (:Tx {id: 92})").await.unwrap();
    session.reset().await.unwrap();
    session.begin().await.unwrap();
    let _ = session.run("CREATE (:Tx {id: 93})").await.unwrap();
    session.rollback().await.unwrap();
    let written = session
        .run("MATCH (n:Tx) RETURN n.id AS id ORDER BY id")
        .await
        .unwrap();
    assert_eq!(written.records, vec![vec![BoltValue::Integer(90)]]);

    // A row whose endpoint does not exist matches nothing and creates
    // nothing, as in Neo4j; the batch's matched rows still create.
    let _ = session
        .run_with_params(
            "UNWIND $rows AS row \
             MATCH (s:Source {id: row.source_vertex}), \
                   (r:Source {id: row.related_vertex}) \
             CREATE (s)-[:FORCEFUL_RELATION]->(r)",
            BoltDict::from([(
                "rows".to_string(),
                BoltValue::List(vec![
                    BoltValue::Dict(BoltDict::from([
                        ("source_vertex".to_string(), BoltValue::Integer(60)),
                        ("related_vertex".to_string(), BoltValue::Integer(62)),
                    ])),
                    BoltValue::Dict(BoltDict::from([
                        ("source_vertex".to_string(), BoltValue::Integer(61)),
                        ("related_vertex".to_string(), BoltValue::Integer(60)),
                    ])),
                ]),
            )]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert!(!cluster
        .shard("cell-a")
        .unwrap()
        .edge_exists("cell-a", "FORCEFUL_RELATION", 60, 62)
        .await
        .unwrap());
    assert!(cluster
        .shard("cell-a")
        .unwrap()
        .edge_exists("cell-a", "FORCEFUL_RELATION", 61, 60)
        .await
        .unwrap());
    let rows = session
        .run_with_params(
            "UNWIND $sources AS row \
             MATCH ({id: row.src})-[:FOLLOWS]->(v) \
             RETURN row.src AS src, v.id AS dst",
            BoltDict::from([(
                "sources".to_string(),
                BoltValue::List(vec![
                    BoltValue::Dict(BoltDict::from([(
                        "src".to_string(),
                        BoltValue::Integer(10),
                    )])),
                    BoltValue::Dict(BoltDict::from([(
                        "src".to_string(),
                        BoltValue::Integer(11),
                    )])),
                ]),
            )]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert_eq!(rows.columns, vec!["src", "dst"]);
    assert_eq!(
        rows.records,
        vec![
            vec![BoltValue::Integer(10), BoltValue::Integer(20)],
            vec![BoltValue::Integer(10), BoltValue::Integer(21)],
            vec![BoltValue::Integer(11), BoltValue::Integer(22)],
        ]
    );
    let _ = session
        .run_with_params(
            "UNWIND $edges AS edge \
             MATCH ({id: edge.src})-[r:FOLLOWS]->({id: edge.dst}) DELETE r",
            BoltDict::from([("edges".to_string(), edge_rows)]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert!(cluster
        .shard("cell-a")
        .unwrap()
        .edge_exists_batch("cell-a", "FOLLOWS", [(10, 20), (10, 21), (11, 22)])
        .await
        .unwrap()
        .iter()
        .all(|entry| !entry.exists));

    let _ = session
        .run("CREATE ({id: 30})-[:FOLLOWS]->({id: 31})")
        .await
        .unwrap();
    let _ = session
        .run_with_params(
            "UNWIND $vertices AS row MATCH (n {id: row.vertex}) DETACH DELETE n",
            BoltDict::from([(
                "vertices".to_string(),
                BoltValue::List(vec![BoltValue::Dict(BoltDict::from([(
                    "vertex".to_string(),
                    BoltValue::Integer(30),
                )]))]),
            )]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert!(!cluster
        .shard("cell-a")
        .unwrap()
        .edge_exists("cell-a", "FOLLOWS", 30, 31)
        .await
        .unwrap());

    let _ = session
        .run("CREATE ({id: 40})-[:RELATES {chunk_id: 'chunk-a'}]->({id: 41})")
        .await
        .unwrap();
    let _ = session
        // A parallel relationship between the same two nodes.
        .run(
            "MATCH (a {id: 40}), (b {id: 41}) \
             CREATE (a)-[:RELATES {chunk_id: 'chunk-b'}]->(b)",
        )
        .await
        .unwrap();
    let _ = session
        .run_with_params(
            "UNWIND $rows AS row \
             MATCH ()-[r:RELATES {chunk_id: row.chunk_id}]->() DELETE r",
            BoltDict::from([(
                "rows".to_string(),
                BoltValue::List(vec![BoltValue::Dict(BoltDict::from([(
                    "chunk_id".to_string(),
                    BoltValue::String("chunk-a".to_string()),
                )]))]),
            )]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert!(cluster
        .shard("cell-a")
        .unwrap()
        .edge_exists("cell-a", "RELATES", 40, 41)
        .await
        .unwrap());
    let chunk_a = session
        .run(
            "MATCH ({id: 40})-[r:RELATES {chunk_id: 'chunk-a'}]->({id: 41}) \
             RETURN count(*) AS count",
        )
        .await
        .unwrap();
    let chunk_b = session
        .run(
            "MATCH ({id: 40})-[r:RELATES {chunk_id: 'chunk-b'}]->({id: 41}) \
             RETURN count(*) AS count",
        )
        .await
        .unwrap();
    assert_eq!(chunk_a.records, vec![vec![BoltValue::Integer(0)]]);
    assert_eq!(chunk_b.records, vec![vec![BoltValue::Integer(1)]]);

    // `CREATE` makes the nodes it names, as in Neo4j: a row without `dst`
    // reads it as null, so the second node has no `id` (no batch refusal).
    let _ = session
        .run_with_params(
            "UNWIND $edges AS edge \
             CREATE ({id: edge.src})-[:FOLLOWS]->({id: edge.dst})",
            BoltDict::from([(
                "edges".to_string(),
                BoltValue::List(vec![BoltValue::Dict(BoltDict::from([(
                    "src".to_string(),
                    BoltValue::Integer(30),
                )]))]),
            )]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    let created = session
        .run("MATCH ({id: 30})-[:FOLLOWS]->(b) RETURN b.id AS b")
        .await
        .unwrap();
    assert_eq!(created.records, vec![vec![BoltValue::Null]]);

    session.close().await.unwrap();
    server.stop().await.unwrap();
    cluster.close().await.unwrap();
}

#[tokio::test]
async fn bolt_pull_uses_snapshot_backed_server_cursor_pages() {
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        bolt_service_for(Arc::new(PagedBoltTestClient)),
        bolt_test_config().with_prefetch_rows(2),
    )
    .await
    .unwrap();
    let mut session = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    session
        .connection()
        .run(
            "MATCH (n {id: 1}) RETURN n.id AS answer",
            HashMap::new(),
            BoltDict::new(),
        )
        .await
        .unwrap();
    let (first, first_summary) = session.connection().pull_n(1).await.unwrap();
    assert_eq!(first, vec![vec![BoltValue::Integer(1)]]);
    assert_eq!(
        first_summary.get("has_more"),
        Some(&BoltValue::Boolean(true))
    );
    let (remaining, summary) = session.connection().pull_all().await.unwrap();
    assert_eq!(
        remaining,
        vec![
            vec![BoltValue::Integer(2)],
            vec![BoltValue::Integer(3)],
            vec![BoltValue::Integer(4)],
            vec![BoltValue::Integer(5)],
        ]
    );
    assert_eq!(summary.get("has_more"), Some(&BoltValue::Boolean(false)));

    session
        .connection()
        .run(
            "MATCH (n {id: 1}) RETURN n.id AS answer",
            HashMap::new(),
            BoltDict::new(),
        )
        .await
        .unwrap();
    session
        .connection()
        .send(&ClientMessage::Discard {
            extra: BoltDict::from([
                ("n".to_string(), BoltValue::Integer(2)),
                ("qid".to_string(), BoltValue::Integer(-1)),
            ]),
        })
        .await
        .unwrap();
    assert!(matches!(
        session.connection().recv().await.unwrap(),
        ServerMessage::Success { ref metadata }
            if metadata.get("has_more") == Some(&BoltValue::Boolean(true))
    ));
    let (after_discard, _) = session.connection().pull_all().await.unwrap();
    assert_eq!(
        after_discard,
        vec![
            vec![BoltValue::Integer(3)],
            vec![BoltValue::Integer(4)],
            vec![BoltValue::Integer(5)],
        ]
    );

    session
        .connection()
        .run(
            "MATCH (n {id: 1}) RETURN n.id AS answer",
            HashMap::new(),
            BoltDict::new(),
        )
        .await
        .unwrap();
    session
        .connection()
        .send(&ClientMessage::Discard {
            extra: BoltDict::from([
                ("n".to_string(), BoltValue::Integer(-1)),
                ("qid".to_string(), BoltValue::Integer(-1)),
            ]),
        })
        .await
        .unwrap();
    assert!(matches!(
        session.connection().recv().await.unwrap(),
        ServerMessage::Success { ref metadata }
            if metadata.get("has_more") == Some(&BoltValue::Boolean(false))
                && metadata.get("bookmark").and_then(BoltValue::as_str).is_some()
    ));
    session.close().await.unwrap();
    server.stop().await.unwrap();
}

#[tokio::test]
async fn bolt_reset_interrupts_active_query_and_returns_connection_to_ready() {
    let backend = Arc::new(BlockingBoltTestClient {
        started: std::sync::atomic::AtomicBool::new(false),
    });
    let service = bolt_service_for(backend.clone());
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        service.clone(),
        bolt_test_config(),
    )
    .await
    .unwrap();
    let mut session = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    session
        .connection()
        .send(&ClientMessage::Run {
            query: "MATCH (n {id: 1}) RETURN n.id".to_string(),
            parameters: BoltDict::new(),
            extra: BoltDict::new(),
        })
        .await
        .unwrap();
    assert!(matches!(
        session.connection().recv().await.unwrap(),
        ServerMessage::Success { .. }
    ));
    session
        .connection()
        .send(&ClientMessage::pull_all())
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while !backend.started.load(std::sync::atomic::Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    session
        .connection()
        .send(&ClientMessage::pull_all())
        .await
        .unwrap();
    session
        .connection()
        .send(&ClientMessage::Reset)
        .await
        .unwrap();
    assert!(matches!(
        session.connection().recv().await.unwrap(),
        ServerMessage::Ignored
    ));
    assert!(matches!(
        session.connection().recv().await.unwrap(),
        ServerMessage::Ignored
    ));
    assert!(matches!(
        session.connection().recv().await.unwrap(),
        ServerMessage::Success { .. }
    ));
    tokio::time::timeout(Duration::from_secs(1), async {
        while service.active_query_count().await != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    session.close().await.unwrap();
    server.stop().await.unwrap();
}

#[tokio::test]
async fn bolt_reset_after_run_does_not_start_backend_execution() {
    let backend = Arc::new(BlockingBoltTestClient {
        started: std::sync::atomic::AtomicBool::new(false),
    });
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        bolt_service_for(backend.clone()),
        bolt_test_config(),
    )
    .await
    .unwrap();
    let mut session = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    session
        .connection()
        .send(&ClientMessage::Run {
            query: "MATCH (n {id: 1}) RETURN n.id".to_string(),
            parameters: BoltDict::new(),
            extra: BoltDict::new(),
        })
        .await
        .unwrap();
    assert!(matches!(
        session.connection().recv().await.unwrap(),
        ServerMessage::Success { .. }
    ));
    session
        .connection()
        .send(&ClientMessage::Reset)
        .await
        .unwrap();
    assert!(matches!(
        session.connection().recv().await.unwrap(),
        ServerMessage::Success { .. }
    ));
    assert!(!backend.started.load(std::sync::atomic::Ordering::SeqCst));
    session.close().await.unwrap();
    server.stop().await.unwrap();
}

#[tokio::test]
async fn bolt_server_accepts_authenticated_queries_over_tls() {
    let tls = crate::client::client_test_tls_bundle();
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        bolt_test_service(),
        bolt_test_config().with_tls_provider(Arc::new(
            StaticQueryTransportTlsServerConfigProvider::new(tls.server),
        )),
    )
    .await
    .unwrap();
    let tcp = TcpStream::connect(server.local_addr()).await.unwrap();
    let server_name = tokio_rustls::rustls::pki_types::ServerName::try_from("localhost")
        .unwrap()
        .to_owned();
    let mut stream = tokio_rustls::TlsConnector::from(tls.client)
        .connect(server_name, tcp)
        .await
        .unwrap();
    stream.write_all(&BOLT_MAGIC).await.unwrap();
    stream
        .write_all(&[0, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        .await
        .unwrap();
    let mut selected = [0_u8; 4];
    stream.read_exact(&mut selected).await.unwrap();
    assert_eq!(selected, [0, 0, 4, 5]);
    let (read_half, write_half) = tokio::io::split(stream);
    let mut reader = ChunkReader::new(read_half);
    let mut writer = ChunkWriter::new(write_half);

    send_test_bolt_client_message(
        &mut writer,
        &ClientMessage::Hello {
            extra: BoltDict::from([(
                "user_agent".to_string(),
                BoltValue::String("sgk-tls-test".to_string()),
            )]),
        },
    )
    .await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Success { .. }
    ));
    send_test_bolt_client_message(
        &mut writer,
        &ClientMessage::Logon {
            auth: BoltDict::from([
                ("scheme".to_string(), BoltValue::String("basic".to_string())),
                (
                    "principal".to_string(),
                    BoltValue::String("neo4j".to_string()),
                ),
                (
                    "credentials".to_string(),
                    BoltValue::String("bolt-secret".to_string()),
                ),
            ]),
        },
    )
    .await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Success { .. }
    ));
    send_test_bolt_client_message(
        &mut writer,
        &ClientMessage::Run {
            query: "MATCH (n {id: 1}) RETURN n.id AS answer".to_string(),
            parameters: BoltDict::new(),
            extra: BoltDict::new(),
        },
    )
    .await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Success { .. }
    ));
    send_test_bolt_client_message(&mut writer, &ClientMessage::pull_all()).await;
    assert_eq!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Record {
            data: vec![BoltValue::Integer(42)]
        }
    );
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Success { .. }
    ));
    drop(reader);
    drop(writer);
    server.stop().await.unwrap();
}

#[tokio::test]
async fn bolt_server_closes_connections_that_miss_the_authentication_deadline() {
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        bolt_test_service(),
        bolt_test_config()
            .with_authentication_timeout(Duration::from_secs(1))
            .with_idle_timeout(Duration::from_secs(3)),
    )
    .await
    .unwrap();
    let mut stream = TcpStream::connect(server.local_addr()).await.unwrap();
    stream.write_all(&BOLT_MAGIC).await.unwrap();
    stream
        .write_all(&[0, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        .await
        .unwrap();
    let mut selected = [0_u8; 4];
    stream.read_exact(&mut selected).await.unwrap();
    assert_eq!(selected, [0, 0, 4, 5]);

    let (read_half, write_half) = tokio::io::split(stream);
    let mut reader = ChunkReader::new(read_half);
    let mut writer = ChunkWriter::new(write_half);
    send_test_bolt_client_message(
        &mut writer,
        &ClientMessage::Hello {
            extra: BoltDict::new(),
        },
    )
    .await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Success { .. }
    ));

    let read = tokio::time::timeout(Duration::from_secs(2), reader.read_message())
        .await
        .unwrap();
    assert!(read.is_err());
    server.stop().await.unwrap();
}

#[tokio::test]
async fn unauthenticated_reset_logoff_cannot_refresh_authentication_deadline() {
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        bolt_test_service(),
        bolt_test_config()
            .with_authentication_timeout(Duration::from_secs(1))
            .with_idle_timeout(Duration::from_secs(3)),
    )
    .await
    .unwrap();
    let mut stream = TcpStream::connect(server.local_addr()).await.unwrap();
    stream.write_all(&BOLT_MAGIC).await.unwrap();
    stream
        .write_all(&[0, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        .await
        .unwrap();
    let mut selected = [0_u8; 4];
    stream.read_exact(&mut selected).await.unwrap();
    assert_eq!(selected, [0, 0, 4, 5]);

    let (read_half, write_half) = tokio::io::split(stream);
    let mut reader = ChunkReader::new(read_half);
    let mut writer = ChunkWriter::new(write_half);
    send_test_bolt_client_message(
        &mut writer,
        &ClientMessage::Hello {
            extra: BoltDict::new(),
        },
    )
    .await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Success { .. }
    ));

    send_test_bolt_client_message(&mut writer, &ClientMessage::Reset).await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Failure { .. }
    ));
    send_test_bolt_client_message(&mut writer, &ClientMessage::Reset).await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Success { .. }
    ));

    tokio::time::sleep(Duration::from_millis(700)).await;
    send_test_bolt_client_message(&mut writer, &ClientMessage::Logoff).await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Failure { .. }
    ));

    let read = tokio::time::timeout(Duration::from_secs(1), reader.read_message())
        .await
        .unwrap();
    assert!(read.is_err());
    server.stop().await.unwrap();
}
#[tokio::test]
async fn authenticated_bolt_connections_use_the_separate_idle_timeout() {
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        bolt_test_service(),
        bolt_test_config()
            .with_authentication_timeout(Duration::from_secs(1))
            .with_idle_timeout(Duration::from_secs(3)),
    )
    .await
    .unwrap();
    let mut stream = TcpStream::connect(server.local_addr()).await.unwrap();
    stream.write_all(&BOLT_MAGIC).await.unwrap();
    stream
        .write_all(&[0, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        .await
        .unwrap();
    let mut selected = [0_u8; 4];
    stream.read_exact(&mut selected).await.unwrap();
    assert_eq!(selected, [0, 0, 4, 5]);
    let (read_half, write_half) = tokio::io::split(stream);
    let mut reader = ChunkReader::new(read_half);
    let mut writer = ChunkWriter::new(write_half);

    send_test_bolt_client_message(
        &mut writer,
        &ClientMessage::Hello {
            extra: BoltDict::from([(
                "user_agent".to_string(),
                BoltValue::String("sgk-auth-timeout-test".to_string()),
            )]),
        },
    )
    .await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Success { .. }
    ));
    send_test_bolt_client_message(
        &mut writer,
        &ClientMessage::Logon {
            auth: BoltDict::from([
                ("scheme".to_string(), BoltValue::String("basic".to_string())),
                (
                    "principal".to_string(),
                    BoltValue::String("neo4j".to_string()),
                ),
                (
                    "credentials".to_string(),
                    BoltValue::String("bolt-secret".to_string()),
                ),
            ]),
        },
    )
    .await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Success { .. }
    ));

    tokio::time::sleep(Duration::from_millis(1_100)).await;
    send_test_bolt_client_message(&mut writer, &ClientMessage::Reset).await;
    assert!(matches!(
        decode_test_bolt_server_message(&mut reader).await,
        ServerMessage::Success { .. }
    ));
    drop(reader);
    drop(writer);
    server.stop().await.unwrap();
}

/// A placement view over a hand-picked fleet. No store, no heartbeats: an
/// unrefreshed view is `Grace(members)` — decision 8's assume-the-configured-
/// fleet posture — so ownership here is the rendezvous winner over exactly
/// `members`.
fn test_placement_view(local_node_id: &str, members: &[&str]) -> PlacementView {
    PlacementView::new(
        local_node_id,
        members.iter().copied(),
        PlacementConfig::default(),
    )
    .expect("a valid test fleet")
}

fn routing_role(table: &BoltRoutingTable, role: &str) -> Vec<String> {
    table
        .servers
        .iter()
        .find(|server| server.role == role)
        .unwrap_or_else(|| panic!("routing table is missing the {role} role"))
        .addresses
        .clone()
}

async fn routing_table_for(
    provider: &ObjectStoreBoltRoutingTableProvider,
    cell_id: &str,
) -> BoltRoutingTable {
    provider
        .routing_table(
            "default",
            &ClientQueryTarget::new(GraphScope::default(), cell_id).unwrap(),
        )
        .await
        .unwrap()
}

/// Touch point (c): a refused write arrives as a code drivers already act on —
/// discard the routing table, re-route, retry — with the owner carried as a
/// hint. Before this the module had exactly one Neo code and a fenced write was
/// an opaque backend error, so the driver retried into the same wrong node.
#[test]
fn a_write_to_a_non_owner_maps_to_the_not_a_leader_code_with_the_owner_hint() {
    let hinted = graph_error_to_bolt(GraphError::NotCellWriter {
        cell_id: "cell-a".to_string(),
        owner: Some("node-b".to_string()),
    });
    match hinted {
        BoltError::Query { code, message } => {
            assert_eq!(code, "Neo.ClientError.Cluster.NotALeader");
            assert!(message.contains("node-b"), "the hint must reach the driver");
        }
        other => panic!("expected a Neo-coded query error, got {other:?}"),
    }

    // A node that has shed its view refuses with the same code and no hint,
    // rather than guessing at an owner that may itself have shed.
    let shed = graph_error_to_bolt(GraphError::NotCellWriter {
        cell_id: "cell-a".to_string(),
        owner: None,
    });
    match shed {
        BoltError::Query { code, message } => {
            assert_eq!(code, "Neo.ClientError.Cluster.NotALeader");
            assert!(message.contains("unknown"));
        }
        other => panic!("expected a Neo-coded query error, got {other:?}"),
    }
}

/// Contention that outlasted the engine's own retries reaches drivers as a
/// `TransientError`, which their managed transactions retry, not as an
/// internal error.
#[test]
fn write_contention_is_a_transient_error_drivers_retry() {
    match graph_error_to_bolt(GraphError::StatementReadConflict {
        key: "cell/c/meta/shared_integer_ids".to_string(),
        committed_seq: 7,
    }) {
        BoltError::Query { code, .. } => {
            assert_eq!(code, "Neo.TransientError.Transaction.DeadlockDetected");
        }
        other => panic!("expected a retryable Neo error, got {other:?}"),
    }
}

#[test]
fn an_idempotency_conflict_is_visible_and_non_retryable_to_bolt_clients() {
    let error = graph_error_to_bolt(GraphError::IdempotencyConflict {
        operation: "relationship-import",
        idempotency_key: "caller-operation-42".to_string(),
        reason: "this key already stored a result for a different payload",
    });

    match error {
        BoltError::Query { code, message } => {
            assert_eq!(code, "Neo.ClientError.Transaction.Invalid");
            assert!(message.contains("relationship-import"));
            assert!(message.contains("caller-operation-42"));
            assert!(message.contains("different payload"));
        }
        other => panic!("expected a non-retryable Neo client error, got {other:?}"),
    }
}

/// Touch point (a): `WRITE` is the rendezvous owner's address — the same answer
/// `ensure_local_writer` enforces — while `READ` and `ROUTE` still name the
/// whole live fleet.
#[tokio::test]
async fn object_store_routing_names_the_rendezvous_owner_for_writes() {
    let addresses = [
        ("node-a".to_string(), "10.0.0.1:7687".to_string()),
        ("node-b".to_string(), "10.0.0.2:7687".to_string()),
        ("node-c".to_string(), "10.0.0.3:7687".to_string()),
    ];
    let provider = ObjectStoreBoltRoutingTableProvider::new(
        addresses.clone(),
        30,
        test_placement_view("node-a", &["node-a", "node-b", "node-c"]),
    )
    .unwrap();

    let table = routing_table_for(&provider, "cell-a").await;
    assert!(table.ttl_secs > 0 && table.ttl_secs <= 30);

    let every_address = vec![
        "10.0.0.1:7687".to_string(),
        "10.0.0.2:7687".to_string(),
        "10.0.0.3:7687".to_string(),
    ];
    assert_eq!(routing_role(&table, "READ"), every_address);
    assert_eq!(routing_role(&table, "ROUTE"), every_address);

    let scope = GraphScope::default().to_string();
    let owner = hydradb_placement::hash::owner(&scope, "cell-a", &["node-a", "node-b", "node-c"])
        .expect("a non-empty fleet has an owner");
    let owner_address = addresses
        .iter()
        .find(|(node_id, _)| node_id == owner)
        .map(|(_, address)| address.clone())
        .unwrap();
    assert_eq!(routing_role(&table, "WRITE"), vec![owner_address]);
}

#[tokio::test]
async fn object_store_routing_prefers_the_durable_lease_owner() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let leases = Arc::new(ObjectStoreWriterLeaseDirectory::with_duration_and_holder(
        "graph/data",
        store,
        Duration::from_secs(5),
        "holder-b",
    ));
    let scope = GraphScope::default();
    let cell = (0..64)
        .map(|index| format!("cell-{index}"))
        .find(|cell| {
            hydradb_placement::hash::owner(&scope.to_string(), cell, &["node-a", "node-b"])
                == Some("node-a")
        })
        .unwrap();
    leases
        .acquire_or_renew(&scope, &cell, "node-b")
        .await
        .unwrap();
    let provider = ObjectStoreBoltRoutingTableProvider::new(
        [
            ("node-a".to_string(), "10.0.0.1:7687".to_string()),
            ("node-b".to_string(), "10.0.0.2:7687".to_string()),
        ],
        30,
        test_placement_view("node-a", &["node-a", "node-b"]),
    )
    .unwrap()
    .with_writer_lease_directory(leases);

    let table = routing_table_for(&provider, &cell).await;
    assert_eq!(
        routing_role(&table, "WRITE"),
        vec!["10.0.0.2:7687".to_string()]
    );
}

/// The writer is resolved per cell rather than pinned to one node, which is what
/// makes the table an answer to the client's target instead of a fixed
/// preference order. `with_preferred_writer_node` — which pinned it — is gone
/// (decision 9): once ownership is enforced, an override routing writes to a
/// node that then refuses them is a loop no timeout breaks.
#[tokio::test]
async fn object_store_routing_resolves_the_writer_per_cell() {
    let fleet = ["node-a", "node-b", "node-c"];
    let addresses: Vec<(String, String)> = fleet
        .iter()
        .enumerate()
        .map(|(index, node_id)| ((*node_id).to_string(), format!("10.0.0.{}:7687", index + 1)))
        .collect();
    let provider = ObjectStoreBoltRoutingTableProvider::new(
        addresses.clone(),
        30,
        test_placement_view("node-a", &fleet),
    )
    .unwrap();
    let scope = GraphScope::default().to_string();

    let mut writers = std::collections::BTreeSet::new();
    for index in 0..16 {
        let cell_id = format!("cell-{index}");
        let owner = hydradb_placement::hash::owner(&scope, &cell_id, &fleet).unwrap();
        let expected = addresses
            .iter()
            .find(|(node_id, _)| node_id == owner)
            .map(|(_, address)| address.clone())
            .unwrap();
        let table = routing_table_for(&provider, &cell_id).await;
        assert_eq!(routing_role(&table, "WRITE"), vec![expected.clone()]);
        writers.insert(expected);
    }
    assert!(
        writers.len() > 1,
        "sixteen cells over three nodes must not all resolve to one writer: {writers:?}"
    );
}

/// Only the live fleet is advertised, and the writer is chosen from it: a
/// configured node that placement does not consider live is not a reader and
/// cannot become the owner.
#[tokio::test]
async fn object_store_routing_advertises_only_the_live_fleet() {
    let provider = ObjectStoreBoltRoutingTableProvider::new(
        [
            ("node-a".to_string(), "10.0.0.1:7687".to_string()),
            ("node-b".to_string(), "10.0.0.2:7687".to_string()),
            ("node-c".to_string(), "10.0.0.3:7687".to_string()),
        ],
        30,
        test_placement_view("node-a", &["node-a", "node-b"]),
    )
    .unwrap();

    let table = routing_table_for(&provider, "cell-a").await;
    let live = vec!["10.0.0.1:7687".to_string(), "10.0.0.2:7687".to_string()];
    assert_eq!(routing_role(&table, "READ"), live);
    assert_eq!(routing_role(&table, "ROUTE"), live);

    let scope = GraphScope::default().to_string();
    let owner = hydradb_placement::hash::owner(&scope, "cell-a", &["node-a", "node-b"]).unwrap();
    assert!(
        routing_role(&table, "WRITE")
            == vec![if owner == "node-a" {
                "10.0.0.1:7687".to_string()
            } else {
                "10.0.0.2:7687".to_string()
            }],
        "the writer comes from the live set"
    );
}

/// Decision 4's deletion, asserted rather than assumed: nothing listens on any
/// of these addresses and there is no readiness endpoint anywhere, yet the table
/// is built. The old provider opened a TCP connection to every configured node's
/// `/readyz` on every refresh and would have answered "no reachable graph
/// nodes" here.
#[tokio::test]
async fn object_store_routing_builds_a_table_without_probing_any_node() {
    let unbound = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let unbound_address = unbound.local_addr().unwrap().to_string();
    drop(unbound);
    let provider = ObjectStoreBoltRoutingTableProvider::new(
        [("node-a".to_string(), unbound_address.clone())],
        30,
        test_placement_view("node-a", &["node-a"]),
    )
    .unwrap();

    let table = routing_table_for(&provider, "cell-a").await;
    assert_eq!(routing_role(&table, "READ"), vec![unbound_address.clone()]);
    assert_eq!(routing_role(&table, "WRITE"), vec![unbound_address]);
}

/// A node with no live peer it has an address for advertises nothing at all,
/// rather than a stale fleet. This is the posture a shed view produces
/// (decision 7): `LiveView::nodes()` is empty, so there is no reader list and no
/// writer to name.
///
/// The refusal must be **transient**, and that is the half worth pinning. A
/// shed node is one node in trouble while every peer answers normally, so the
/// driver has to move to the next router; a `ClientError` would end the attempt
/// and turn one node's object-store trouble into a failed query.
#[tokio::test]
async fn object_store_routing_advertises_nothing_when_no_live_node_is_addressable() {
    let provider = ObjectStoreBoltRoutingTableProvider::new(
        [("node-a".to_string(), "10.0.0.1:7687".to_string())],
        30,
        test_placement_view("node-z", &["node-z"]),
    )
    .unwrap();

    let error = provider
        .routing_table(
            "default",
            &ClientQueryTarget::new(GraphScope::default(), "cell-a").unwrap(),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(error, GraphError::RoutingUnavailable { .. }),
        "expected a transient routing refusal, got {error:?}"
    );
    match graph_error_to_bolt(error) {
        BoltError::Query { code, .. } => assert_eq!(
            code, "Neo.TransientError.General.DatabaseUnavailable",
            "a driver reads the class of this code to decide whether to try the next router"
        ),
        other => panic!("expected a coded Bolt error, got {other:?}"),
    }
}

/// The other half of the split: a routing *misconfiguration* stays a client
/// error, because no other router will answer differently. Reached by giving the
/// provider an address map that does not cover the fleet the placement view
/// names — `graph-node` builds the directory from the address map's own keys, so
/// only an embedder can construct this.
#[tokio::test]
async fn object_store_routing_reports_a_missing_owner_address_as_a_config_error() {
    let provider = ObjectStoreBoltRoutingTableProvider::new(
        [("node-a".to_string(), "10.0.0.1:7687".to_string())],
        30,
        test_placement_view("node-a", &["node-a", "node-b"]),
    )
    .unwrap();

    // node-b owns some cell over this two-node fleet, and the provider has no
    // address for it. Find that cell rather than assuming which one it is.
    let scope = GraphScope::default();
    let cell = (0..64)
        .map(|n| format!("cell-{n}"))
        .find(|cell| {
            hydradb_placement::hash::owner(&scope.to_string(), cell, &["node-a", "node-b"])
                == Some("node-b")
        })
        .expect("some cell hashes to node-b");

    let error = provider
        .routing_table(
            "default",
            &ClientQueryTarget::new(scope, cell.as_str()).unwrap(),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(error, GraphError::UnsupportedQuery { .. }),
        "a config mismatch is not transient: {error:?}"
    );
}

async fn send_test_bolt_client_message<W>(writer: &mut ChunkWriter<W>, message: &ClientMessage)
where
    W: AsyncWrite + Unpin,
{
    let mut bytes = BytesMut::new();
    encode_client_message(&mut bytes, message);
    writer.write_message(&bytes).await.unwrap();
    writer.flush().await.unwrap();
}

async fn decode_test_bolt_server_message<R>(reader: &mut ChunkReader<R>) -> ServerMessage
where
    R: AsyncRead + Unpin,
{
    boltr::message::decode::decode_server_message(&reader.read_message().await.unwrap()).unwrap()
}

/// One in-process Bolt server over its own store, for the batch differential.
async fn batch_differential_session(name: &str) -> (BoltSession, BoltServerHandle) {
    batch_differential_session_with(name, |config| config).await
}

/// `batch_differential_session` with its server config adjusted.
async fn batch_differential_session_with(
    name: &str,
    configure: impl FnOnce(BoltServerConfig) -> BoltServerConfig,
) -> (BoltSession, BoltServerHandle) {
    let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let placement = ObjectStoreNodeDirectory::new(["cell-a"], ["node-a"]).unwrap();
    let cluster = Arc::new(
        RoutedGraphCluster::open_promotable(
            format!("{name}/data"),
            "node-a",
            placement,
            test_placement_view("node-a", &["node-a"]),
            object_store,
        )
        .await
        .unwrap(),
    );
    let scope = GraphScope::default();
    let authorizer = StaticQueryTransportScopeAuthorizer::new()
        .with_bearer_grant(
            "bolt-secret",
            QueryTransportScopeGrant::graph(
                scope.clone(),
                [QueryTransportAction::Read, QueryTransportAction::Write],
            ),
        )
        .unwrap();
    let service = ClientQueryService::new(
        cluster,
        ClientQueryServiceConfig::default()
            .with_required_bearer_token("bolt-secret")
            .with_scope_authorizer(Arc::new(authorizer)),
    )
    .unwrap();
    let resolver = StaticClientDatabaseResolver::single(
        "default",
        ClientQueryTarget::new(scope, "cell-a").unwrap(),
    )
    .unwrap();
    let server = ClientBoltServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        service,
        configure(BoltServerConfig::new(Arc::new(resolver)).insecure_allow_plaintext()),
    )
    .await
    .unwrap();
    let session = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    (session, server)
}

/// The whole graph, canonical: nodes by labels and properties, relationships
/// by type, end-node labels and properties, and their own properties.
async fn batch_differential_dump(session: &mut BoltSession) -> Vec<String> {
    let mut out = Vec::new();
    for query in [
        "MATCH (n) RETURN labels(n) AS l, properties(n) AS p",
        "MATCH (a)-[r]->(b) RETURN type(r) AS t, labels(a) AS la, properties(a) AS pa, \
         labels(b) AS lb, properties(b) AS pb, properties(r) AS pr",
    ] {
        let result = session.run(query).await.unwrap();
        let mut rows: Vec<String> = result
            .records
            .iter()
            .map(|row| {
                row.iter()
                    .map(batch_differential_canon)
                    .collect::<Vec<_>>()
                    .join(" | ")
            })
            .collect();
        rows.sort();
        out.extend(rows);
        out.push("--".to_string());
    }
    out
}

/// A value with map keys sorted: Cypher maps are unordered.
fn batch_differential_canon(value: &BoltValue) -> String {
    match value {
        BoltValue::Dict(dict) => {
            let mut entries: Vec<String> = dict
                .iter()
                .map(|(key, value)| format!("{key}: {}", batch_differential_canon(value)))
                .collect();
            entries.sort();
            format!("{{{}}}", entries.join(", "))
        }
        BoltValue::List(items) => format!(
            "[{}]",
            items
                .iter()
                .map(batch_differential_canon)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => format!("{other:?}"),
    }
}

/// `UNWIND` rows: each a map of integer fields.
type BatchRows<'a> = Vec<Vec<(&'a str, i64)>>;

fn batch_rows_literal(rows: &[Vec<(&str, i64)>]) -> String {
    let maps: Vec<String> = rows
        .iter()
        .map(|row| {
            let fields: Vec<String> = row.iter().map(|(k, v)| format!("{k}: {v}")).collect();
            format!("{{{}}}", fields.join(", "))
        })
        .collect();
    format!("[{}]", maps.join(", "))
}

fn batch_rows_param(rows: &[Vec<(&str, i64)>]) -> BoltValue {
    BoltValue::List(
        rows.iter()
            .map(|row| {
                BoltValue::Dict(BoltDict::from_iter(
                    row.iter()
                        .map(|(k, v)| (k.to_string(), BoltValue::Integer(*v))),
                ))
            })
            .collect(),
    )
}

/// Every `UNWIND $rows …` shape the client answers as a batch writes exactly
/// what the same rows as a literal list (the general write pipeline) write, in
/// a cell whose integer ids are each one vertex and in one where labels number
/// from the same range (stress check: batched edges between `:L {id}` nodes
/// sharing ids with another label were silently not created), including rows
/// that repeat a key, which the general pipeline applies in order.
#[tokio::test]
async fn unwind_batches_write_what_the_general_pipeline_writes() {
    let r2 = |a: i64, b: i64| vec![("a", a), ("b", b)];
    let statements: Vec<(&str, BatchRows)> =
        vec![
        (
            "UNWIND ROWS AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) CREATE (s)-[:T]->(d)",
            // 1 -> 2 twice: parallel relationships, a row each when read.
            vec![r2(1, 2), r2(2, 3), r2(3, 1), r2(1, 2)],
        ),
        (
            "UNWIND ROWS AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) \
             CREATE (s)-[:R {id: row.r, k: row.k}]->(d)",
            vec![
                vec![("a", 1), ("b", 3), ("r", 70), ("k", 7)],
                vec![("a", 2), ("b", 1), ("r", 71), ("k", 8)],
                vec![("a", 2), ("b", 4), ("r", 71), ("k", 9)],
            ],
        ),
        (
            "UNWIND ROWS AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) \
             MERGE (s)-[m:M {id: row.r}]->(d) SET m.k = row.k",
            vec![
                vec![("a", 3), ("b", 2), ("r", 80), ("k", 1)],
                vec![("a", 3), ("b", 2), ("r", 80), ("k", 2)],
            ],
        ),
        (
            "UNWIND ROWS AS row MERGE (n {id: row.v}) SET n:C, n.p = row.p",
            vec![vec![("v", 2), ("p", 20)], vec![("v", 40), ("p", 40)], vec![("v", 40), ("p", 41)]],
        ),
        (
            "UNWIND ROWS AS row MATCH (a {id: row.a})-[e:T]->(b {id: row.b}) DELETE e",
            vec![r2(2, 3)],
        ),
        (
            "UNWIND ROWS AS row MATCH ()-[r:R {k: row.k}]->() DELETE r",
            vec![vec![("k", 8)]],
        ),
        // A field a row leaves out reads as null, as in the statement: the
        // batch hands such rows to it rather than refusing them.
        (
            "UNWIND ROWS AS row MATCH ()-[r:R {k: row.k}]->() DELETE r",
            vec![vec![("k", 7)], vec![]],
        ),
        (
            "UNWIND ROWS AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) \
             CREATE (s)-[:R {id: row.r, k: row.k}]->(d)",
            vec![vec![("a", 1), ("b", 3), ("r", 72)]],
        ),
        (
            "UNWIND ROWS AS row MATCH (s:B {id: row.a}), (d:B {id: row.b}) \
             MERGE (s)-[m:M {id: row.r}]->(d) SET m.k = row.k",
            vec![vec![("a", 3), ("b", 2), ("r", 81)]],
        ),
        (
            "UNWIND ROWS AS row MATCH (n {id: row.v}) DETACH DELETE n",
            vec![vec![("v", 5)]],
        ),
        // `b` has no `id`: its vertex number is not one.
        (
            "UNWIND ROWS AS row MATCH (a {id: row.a})-[:T]->(b) RETURN row.a AS a, b.id AS b",
            vec![vec![("a", 1)], vec![("a", 6)], vec![("a", 1)]],
        ),
        // Every destination has an id; 1 -> 2 is two relationships.
        (
            "UNWIND ROWS AS row MATCH (a {id: row.a})-[:T]->(b) RETURN row.a AS a, b.id AS b",
            vec![vec![("a", 1)], vec![("a", 3)]],
        ),
        // Reads outside the batch's one shape: the row engine runs them.
        (
            "UNWIND ROWS AS row MATCH (a:B {id: row.a})-[:T]->(b) RETURN row.a AS a, b.id AS b",
            vec![vec![("a", 1)], vec![("a", 6)]],
        ),
        (
            "UNWIND ROWS AS row MATCH (a {id: row.a})-[:T]->(b) RETURN b.id AS b, labels(b) AS l",
            vec![vec![("a", 1)], vec![("a", 2)]],
        ),
        // From 2^62 a number names no vertex: those are numbered automatically.
        (
            "UNWIND ROWS AS row MATCH (n {id: row.v}) DETACH DELETE n",
            (0..4)
                .map(|k| vec![("v", (1_i64 << 62) + k)])
                .chain([vec![("v", -1)]])
                .collect(),
        ),
        // Last: a second node with `id` 1 marks the cell, and every batch after
        // it would run as Cypher.
        (
            "UNWIND ROWS AS row CREATE (a {id: row.a})-[:U]->(b {id: row.b})",
            vec![r2(1, 4), r2(4, 5)],
        ),
    ];
    // Shapes that are not a batch run as Cypher in both sessions.
    let not_batches = [
        "UNWIND ROWS AS row MATCH (a:B {id: row.a})-[:T]->(b) RETURN row.a AS a, b.id AS b",
        "UNWIND ROWS AS row MATCH (a {id: row.a})-[:T]->(b) RETURN b.id AS b, labels(b) AS l",
        "UNWIND ROWS AS row CREATE (a {id: row.a})-[:U]->(b {id: row.b})",
    ];
    for (template, _) in statements.iter().filter(|(t, _)| !not_batches.contains(t)) {
        assert!(
            crate::query::opencypher::parse_opencypher_unwind_batch(
                &template.replace("ROWS", "$rows")
            )
            .unwrap()
            .is_some(),
            "not a batch: {template}"
        );
    }
    let mut diverged = Vec::new();
    let mut refused = Vec::new();
    for shared in [false, true] {
        // Each shape from the same graph: the statements before it, as Cypher.
        for (index, (template, rows)) in statements.iter().enumerate() {
            let name = format!("{shared}-{index}");
            let (mut batch, _b) = batch_differential_session(&format!("batch-{name}")).await;
            let (mut general, _g) = batch_differential_session(&format!("general-{name}")).await;
            for session in [&mut batch, &mut general] {
                // `:B` is numbered 1..6, the ids the statements name; `:A`
                // takes the same ids only when `shared`, so `:B`'s are then
                // stored apart.
                let a_ids = if shared {
                    "range(1, 6)"
                } else {
                    "range(101, 106)"
                };
                let _ = session
                    .run(&format!("UNWIND {a_ids} AS i CREATE (:A {{id: i}})"))
                    .await
                    .unwrap();
                let _ = session
                    .run("UNWIND range(1, 6) AS i CREATE (:B {id: i})")
                    .await
                    .unwrap();
                let _ = session
                    .run("MATCH (a:B {id: 6}) CREATE (a)-[:T]->(:B)")
                    .await
                    .unwrap();
                for (earlier, rows) in &statements[..index] {
                    // A shape only a batch writes leaves both graphs as they were.
                    if session
                        .run(&earlier.replace("ROWS", &batch_rows_literal(rows)))
                        .await
                        .is_err()
                    {
                        session.reset().await.unwrap();
                    }
                }
            }
            let by_batch = batch
                .run_with_params(
                    &template.replace("ROWS", "$rows"),
                    BoltDict::from([("rows".to_string(), batch_rows_param(rows))]),
                    BoltDict::new(),
                )
                .await;
            let by_general = general
                .run(&template.replace("ROWS", &batch_rows_literal(rows)))
                .await;
            if by_batch.is_err() {
                refused.push((shared, index));
                batch.reset().await.unwrap();
            }
            if by_general.is_err() {
                general.reset().await.unwrap();
            }
            if let (Ok(_), Err(BoltError::Query { message, .. })) = (&by_batch, &by_general) {
                if message.contains("not supported") {
                    eprintln!("batch-only shape, shared={shared}: `{template}`: {message}");
                    continue;
                }
            }
            if by_batch.is_ok() != by_general.is_ok() {
                diverged.push(format!(
                    "shared={shared} `{template}`: batch error {:?} / general error {:?}",
                    by_batch.as_ref().err(),
                    by_general.as_ref().err()
                ));
            }
            if let (Ok(left), Ok(right)) = (&by_batch, &by_general) {
                let records = |records: &[Vec<BoltValue>]| {
                    let mut rows: Vec<String> = records
                        .iter()
                        .map(|row| {
                            row.iter()
                                .map(batch_differential_canon)
                                .collect::<Vec<_>>()
                                .join(" | ")
                        })
                        .collect();
                    rows.sort();
                    rows
                };
                if records(&left.records) != records(&right.records) {
                    diverged.push(format!(
                        "shared={shared} `{template}`: batch returned {:?}, general {:?}",
                        records(&left.records),
                        records(&right.records)
                    ));
                }
            }
            let (left, right) = (
                batch_differential_dump(&mut batch).await,
                batch_differential_dump(&mut general).await,
            );
            if left != right {
                diverged.push(format!(
                    "shared={shared} `{template}`:\n    only batch:   {:?}\n    only general: {:?}",
                    left.iter()
                        .filter(|row| !right.contains(row))
                        .collect::<Vec<_>>(),
                    right
                        .iter()
                        .filter(|row| !left.contains(row))
                        .collect::<Vec<_>>()
                ));
            }
        }
    }
    assert!(diverged.is_empty(), "\n{}", diverged.join("\n"));
    // None: `MERGE (n {id})` matching an `:A` and a `:B` node in a marked cell
    // updates both (one row per match), as the statement does, and a batch the
    // cell's ids do not affect (delete by relationship property) still runs.
    assert!(refused.is_empty(), "{refused:?}");
}

/// Bolt's summary `stats` carry Neo4j's counters for what a write changed,
/// through the statement pipeline and an `UNWIND $rows` batch alike (checked
/// against Neo4j 5.26 by `scripts/counters_neo4j.py`).
#[tokio::test]
async fn write_summaries_count_what_the_statement_changed() {
    let (mut session, _server) = batch_differential_session("write-counters").await;
    let stats = |summary: &BoltDict| -> Vec<(String, i64)> {
        let Some(BoltValue::Dict(stats)) = summary.get("stats") else {
            return Vec::new();
        };
        let mut counts: Vec<_> = stats
            .iter()
            .filter_map(|(key, value)| match value {
                BoltValue::Integer(count) => Some((key.clone(), *count)),
                _ => None,
            })
            .collect();
        counts.sort();
        counts
    };
    let owned = |pairs: &[(&str, i64)]| -> Vec<(String, i64)> {
        pairs
            .iter()
            .map(|(key, count)| (key.to_string(), *count))
            .collect()
    };
    let created = session
        .run("CREATE (:A {id: 1, x: 2})-[:R {w: 1}]->(:B:C)")
        .await
        .unwrap();
    assert_eq!(
        stats(&created.summary),
        owned(&[
            ("labels-added", 3),
            ("nodes-created", 2),
            ("properties-set", 3),
            ("relationships-created", 1),
        ])
    );
    let set = session
        .run("MATCH (n:A) SET n.x = 3, n.y = 4 REMOVE n:A SET n:D")
        .await
        .unwrap();
    assert_eq!(
        stats(&set.summary),
        owned(&[
            ("labels-added", 1),
            ("labels-removed", 1),
            ("properties-set", 2)
        ])
    );
    let _ = session
        .run("UNWIND [5, 6] AS i CREATE (:E {id: i})")
        .await
        .unwrap();
    let batched = session
        .run_with_params(
            "UNWIND $rows AS row MATCH (s:E {id: row.a}), (d:E {id: row.b}) CREATE (s)-[:T]->(d)",
            BoltDict::from([(
                "rows".to_string(),
                batch_rows_param(&[vec![("a", 5), ("b", 6)], vec![("a", 6), ("b", 5)]]),
            )]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        stats(&batched.summary),
        owned(&[("relationships-created", 2)])
    );
    let deleted = session.run("MATCH (n:D) DETACH DELETE n").await.unwrap();
    assert_eq!(
        stats(&deleted.summary),
        owned(&[("nodes-deleted", 1), ("relationships-deleted", 1)])
    );
}

/// `count(*)` of `query`'s rows' first column, as an integer.
async fn explicit_count(session: &mut BoltSession, query: &str) -> i64 {
    match session.run(query).await.unwrap().records[0][0] {
        BoltValue::Integer(n) => n,
        ref other => panic!("not a count: {other:?}"),
    }
}

/// An explicit transaction writes nothing until COMMIT, reads its own writes,
/// commits every statement once, and writes nothing on ROLLBACK, on a failed
/// statement, or when its connection drops (what a driver's managed
/// transaction assumes before it retries the whole unit of work).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_transactions_commit_once_and_roll_back_entirely() {
    let (mut tx, server) = batch_differential_session("bolt-explicit-tx").await;
    let mut other = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    let orders = "MATCH (o:Order) RETURN count(o)";

    // Two writes, read back inside, invisible outside until COMMIT.
    tx.begin().await.unwrap();
    let created = tx.run("CREATE (:Order {ref: 'a'})").await.unwrap();
    match created.summary.get("stats") {
        Some(BoltValue::Dict(stats)) => {
            assert_eq!(stats.get("nodes-created"), Some(&BoltValue::Integer(1)));
        }
        other => panic!("a write inside a transaction reports its counters: {other:?}"),
    }
    let _ = tx.run("CREATE (:Order {ref: 'b'})").await.unwrap();
    assert_eq!(
        explicit_count(&mut tx, orders).await,
        2,
        "reads its own writes"
    );
    assert_eq!(
        explicit_count(&mut other, orders).await,
        0,
        "nothing visible before COMMIT"
    );
    let committed = tx.commit().await.unwrap();
    assert!(committed.contains_key("bookmark"));
    assert_eq!(explicit_count(&mut other, orders).await, 2);

    // ROLLBACK after writes: nothing.
    tx.begin().await.unwrap();
    let _ = tx
        .run("CREATE (:Order {ref: 'rolled-back'})")
        .await
        .unwrap();
    tx.rollback().await.unwrap();
    assert_eq!(explicit_count(&mut other, orders).await, 2);

    // A failing statement after a write: RESET ends the transaction, nothing.
    tx.begin().await.unwrap();
    let _ = tx.run("CREATE (:Order {ref: 'failed'})").await.unwrap();
    assert!(tx.run("UNWIND [1, 0] AS d RETURN 1 / d").await.is_err());
    tx.reset().await.unwrap();
    assert_eq!(explicit_count(&mut other, orders).await, 2);

    // The driver's retry: the first attempt fails after its write, the
    // second runs the same unit of work and commits. One order, not two.
    for attempt in 0..2 {
        tx.begin().await.unwrap();
        let _ = tx.run("CREATE (:Order {ref: 'retried'})").await.unwrap();
        if attempt == 0 {
            assert!(tx.run("UNWIND [1, 0] AS d RETURN 1 / d").await.is_err());
            tx.reset().await.unwrap();
        } else {
            tx.commit().await.unwrap();
        }
    }
    assert_eq!(
        explicit_count(
            &mut other,
            "MATCH (o:Order {ref: 'retried'}) RETURN count(o)"
        )
        .await,
        1
    );

    // A connection dropped mid-transaction: nothing.
    tx.begin().await.unwrap();
    let _ = tx.run("CREATE (:Order {ref: 'dropped'})").await.unwrap();
    drop(tx);
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert_eq!(
        explicit_count(
            &mut other,
            "MATCH (o:Order {ref: 'dropped'}) RETURN count(o)"
        )
        .await,
        0
    );
    assert_eq!(explicit_count(&mut other, orders).await, 3);
    other.close().await.unwrap();
    server.stop().await.unwrap();
}

/// Two explicit transactions increment one counter at once. The second's
/// first write waits for the first's COMMIT (it holds the store's write
/// lock), then reads its result: both commit, no increment is lost.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_explicit_transactions_never_lose_an_update() {
    let (mut a, server) = batch_differential_session("bolt-explicit-conflict").await;
    let mut b = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    let _ = a.run("CREATE (:Counter {id: 1, n: 0})").await.unwrap();
    let increment = "MATCH (c:Counter {id: 1}) SET c.n = c.n + 1";
    a.begin().await.unwrap();
    let _ = a.run(increment).await.unwrap();
    let second = tokio::spawn(async move {
        b.begin().await.unwrap();
        let _ = b.run(increment).await.unwrap();
        b.commit().await.unwrap();
        b
    });
    // B is now waiting on A's lock; A commits, then B goes.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(!second.is_finished(), "B's write waits for A's COMMIT");
    a.commit().await.unwrap();
    let b = second.await.unwrap();
    assert_eq!(
        explicit_count(&mut a, "MATCH (c:Counter {id: 1}) RETURN c.n").await,
        2
    );
    a.close().await.unwrap();
    b.close().await.unwrap();
    server.stop().await.unwrap();
}

/// An UNWIND batch longer than the fast path takes (`max_parameters` rows)
/// runs in the general pipeline instead of being refused, as Neo4j runs it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oversized_unwind_batches_run_instead_of_being_refused() {
    let (mut session, server) = batch_differential_session("bolt-oversized-batch").await;
    let _ = session
        .run("UNWIND range(0, 99) AS i CREATE (:Big {id: i})")
        .await
        .unwrap();
    // 3,000 rows of the batch path's own shape (an edge per row between
    // nodes matched by id), three times its row cap.
    let rows: Vec<BoltValue> = (0..3000)
        .map(|i| {
            BoltValue::Dict(BoltDict::from([
                ("a".to_string(), BoltValue::Integer(i % 100)),
                ("b".to_string(), BoltValue::Integer((i * 7) % 100)),
            ]))
        })
        .collect();
    let _ = session
        .run_with_params(
            "UNWIND $rows AS row MATCH (a:Big {id: row.a}), (b:Big {id: row.b}) \
             CREATE (a)-[:K]->(b)",
            std::collections::HashMap::from([("rows".to_string(), BoltValue::List(rows))]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        explicit_count(&mut session, "MATCH (:Big)-[r:K]->(:Big) RETURN count(r)").await,
        3000
    );
    session.close().await.unwrap();
    server.stop().await.unwrap();
}

/// An explicit transaction keeps writing while an ordinary write waits for
/// its store lock. The waiting write holds its permit, writer lane and record
/// claim; the transaction's later statements must not wait for those (they
/// are subsumed by its store lock), or both would wait on each other until
/// the transaction timed out.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_explicit_transaction_never_deadlocks_with_a_waiting_writer() {
    let (mut a, server) = batch_differential_session("bolt-explicit-no-deadlock").await;
    let mut b = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    a.begin().await.unwrap();
    let _ = a.run("MERGE (:D {id: 1})").await.unwrap();
    let waiting = tokio::spawn(async move {
        let _ = b.run("MERGE (d:D {id: 1}) SET d.by = 'b'").await.unwrap();
        b
    });
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    assert!(!waiting.is_finished(), "B waits for A's store lock");
    let more = async {
        let _ = a.run("MATCH (d:D {id: 1}) SET d.x = 1").await.unwrap();
        let _ = a.run("MERGE (:D {id: 1})").await.unwrap();
        let _ = a.run("MERGE (:D {id: 2})").await.unwrap();
        a.commit().await.unwrap();
    };
    tokio::time::timeout(std::time::Duration::from_secs(5), more)
        .await
        .expect("A's statements do not wait on B");
    let b = waiting.await.unwrap();
    assert_eq!(
        explicit_count(&mut a, "MATCH (d:D {id: 1}) RETURN count(d)").await,
        1
    );
    assert_eq!(
        explicit_count(
            &mut a,
            "MATCH (d:D {id: 1}) WHERE d.by = 'b' AND d.x = 1 RETURN count(d)"
        )
        .await,
        1
    );
    a.close().await.unwrap();
    b.close().await.unwrap();
    server.stop().await.unwrap();
}

/// No-wait claims: an ordinary MERGE holds its pattern's claim while it waits
/// for an explicit transaction's store lock; the transaction's MERGE of that
/// pattern fails at once as retryable contention instead of waiting on it (a
/// deadlock), and the ordinary MERGE then creates the one node.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_explicit_merge_on_a_claimed_pattern_fails_fast_instead_of_deadlocking() {
    let (mut a, server) = batch_differential_session("bolt-explicit-no-wait").await;
    let mut b = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    a.begin().await.unwrap();
    let _ = a.run("CREATE (:Other)").await.unwrap(); // A holds the store lock
    let waiting = tokio::spawn(async move {
        let _ = b.run("MERGE (:E {id: 7})").await.unwrap(); // claims E{id:7}, waits
        b
    });
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    assert!(!waiting.is_finished());
    let merged = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        a.run("MERGE (:E {id: 7})"),
    )
    .await
    .expect("A does not wait for B's claim");
    match merged {
        Err(boltr::error::BoltError::Query { code, .. }) => {
            assert_eq!(code, "Neo.TransientError.Transaction.DeadlockDetected");
        }
        other => panic!("A's MERGE fails as retryable contention: {other:?}"),
    }
    a.reset().await.unwrap(); // A rolls back: its CREATE is gone
    let b = waiting.await.unwrap();
    assert_eq!(
        explicit_count(&mut a, "MATCH (e:E {id: 7}) RETURN count(e)").await,
        1
    );
    assert_eq!(
        explicit_count(&mut a, "MATCH (o:Other) RETURN count(o)").await,
        0
    );
    a.close().await.unwrap();
    b.close().await.unwrap();
    server.stop().await.unwrap();
}

/// An explicit transaction left idle while holding its store's lock is ended
/// after `idle_in_transaction_timeout`: other writers go on, and its COMMIT
/// fails with nothing written.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_idle_explicit_transaction_is_ended_and_frees_the_store() {
    let (mut a, server) = batch_differential_session("bolt-explicit-idle").await;
    let mut b = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
        .await
        .unwrap();
    a.begin().await.unwrap();
    let _ = a.run("CREATE (:Idle {by: 'a'})").await.unwrap();
    tokio::time::sleep(
        DEFAULT_BOLT_IDLE_IN_TRANSACTION_TIMEOUT + std::time::Duration::from_secs(1),
    )
    .await;
    let _ = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        b.run("CREATE (:Idle {by: 'b'})"),
    )
    .await
    .expect("the idle transaction released the store")
    .unwrap();
    assert!(
        a.commit().await.is_err(),
        "the ended transaction cannot commit"
    );
    a.reset().await.unwrap();
    assert_eq!(
        explicit_count(&mut b, "MATCH (n:Idle) RETURN count(n)").await,
        1
    );
    a.close().await.unwrap();
    b.close().await.unwrap();
    server.stop().await.unwrap();
}

/// The transaction timeouts are the server's to set: a `tx_timeout` past
/// `max_transaction_timeout` is cut to it, and a zero
/// `idle_in_transaction_timeout` never ends an idle transaction.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_transaction_timeouts_follow_the_server_config() {
    let ms = std::time::Duration::from_millis;
    let (mut a, server) = batch_differential_session_with("bolt-explicit-timeouts", |config| {
        config.with_transaction_timeouts(ms(60_000), ms(600), std::time::Duration::ZERO)
    })
    .await;
    // Idle with its lock for longer than the default idle limit would allow
    // (scaled down: 800 ms against a 600 ms ceiling); asked for a minute.
    a.connection()
        .begin(BoltDict::from([(
            "tx_timeout".to_string(),
            BoltValue::Integer(60_000),
        )]))
        .await
        .unwrap();
    let _ = a.run("CREATE (:Capped)").await.unwrap();
    tokio::time::sleep(ms(1_000)).await;
    assert!(
        a.commit().await.is_err(),
        "the server's ceiling ended the transaction"
    );
    a.reset().await.unwrap();
    // No idle limit, a long timeout: idle for a while, still commits.
    a.begin().await.unwrap();
    let _ = a.run("CREATE (:Kept)").await.unwrap();
    tokio::time::sleep(ms(400)).await;
    a.commit().await.unwrap();
    assert_eq!(
        explicit_count(&mut a, "MATCH (n:Capped) RETURN count(n)").await,
        0
    );
    assert_eq!(
        explicit_count(&mut a, "MATCH (n:Kept) RETURN count(n)").await,
        1
    );
    a.close().await.unwrap();
    server.stop().await.unwrap();
}

/// A write past its deadline is answered by what it did: a write that was
/// still waiting when its `tx_timeout` passed (here for the store's lock,
/// held by an explicit transaction) and then committed reports success, and
/// one stopped before its commit reports the timeout with nothing written.
/// The timeout was returned either way, so a committed write read as failed
/// (seen in a storage outage) and an application retry applied it twice.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_write_past_its_deadline_reports_what_it_did() {
    let (mut holder, server) = batch_differential_session("bolt-late-write").await;
    for (i, hold_ms) in [400_u64, 800, 1_200].into_iter().enumerate() {
        let mut late = BoltSession::connect_basic(server.local_addr(), "neo4j", "bolt-secret")
            .await
            .unwrap();
        holder.begin().await.unwrap();
        let _ = holder.run("CREATE (:Holder)").await.unwrap();
        let write = tokio::spawn(async move {
            let outcome = late
                .run_with_params(
                    &format!("CREATE (:Late {{i: {i}}})"),
                    BoltDict::new(),
                    BoltDict::from([("tx_timeout".to_string(), BoltValue::Integer(200))]),
                )
                .await;
            let ok = outcome.is_ok();
            if !ok {
                late.reset().await.unwrap();
            }
            (ok, outcome.err().map(|e| format!("{e:?}")), late)
        });
        tokio::time::sleep(std::time::Duration::from_millis(hold_ms)).await;
        holder.commit().await.unwrap();
        let (reported_ok, error, mut late) = write.await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let landed = explicit_count(
            &mut late,
            &format!("MATCH (n:Late {{i: {i}}}) RETURN count(n)"),
        )
        .await
            == 1;
        assert_eq!(
            reported_ok,
            landed,
            "hold {hold_ms} ms: reported {} but the write {} ({error:?})",
            if reported_ok { "success" } else { "failure" },
            if landed { "landed" } else { "did not land" }
        );
        late.close().await.unwrap();
    }
    holder.close().await.unwrap();
    server.stop().await.unwrap();
}

/// Conditions refused before anything commits that a retry clears (no writer
/// on this node right now, a read snapshot replaced) are transient to drivers,
/// not internal errors they give up on.
#[test]
fn pre_commit_unavailability_is_transient() {
    for error in [
        GraphError::WriteRequiresWriter {
            operation: "write",
            cell_id: "cell-0".to_string(),
        },
        GraphError::ReadOnlyShardStorage,
        GraphError::SnapshotChanged {
            operation: "build",
            cell_id: "cell-0".to_string(),
            edge_type: "T".to_string(),
            read_epoch: 1,
            current_epoch: 2,
        },
    ] {
        match super::values::graph_error_to_bolt(error) {
            BoltError::Query { code, .. } => {
                assert_eq!(code, "Neo.TransientError.General.DatabaseUnavailable");
            }
            other => panic!("{other:?}"),
        }
    }
}

/// A statement that lost every retry to other writers wrote nothing: drivers
/// must see contention they retry, not an internal error ("cypher statement
/// exhausted retry budget" reached clients as `UnknownError`).
#[test]
fn exhausted_retries_are_retryable_contention() {
    let error = GraphError::RetryExhausted {
        operation: "cypher statement",
        attempts: 32,
    };
    match super::values::graph_error_to_bolt(error) {
        BoltError::Query { code, .. } => {
            assert_eq!(code, "Neo.TransientError.Transaction.DeadlockDetected");
        }
        other => panic!("{other:?}"),
    }
}

/// A writer that waited past `max_write_lock_wait_ms` fails with Neo4j's
/// retryable `LockAcquisitionTimeout`.
#[test]
fn a_lock_wait_timeout_is_neo4js_lock_acquisition_timeout() {
    let error = GraphError::AdmissionRejected {
        operation: "write_lock_wait_ms",
        actual: 200,
        limit: 200,
    };
    assert!(error.admission_is_shared());
    match super::values::graph_error_to_bolt(error) {
        BoltError::Query { code, .. } => {
            assert_eq!(
                code,
                "Neo.TransientError.Transaction.LockAcquisitionTimeout"
            );
        }
        other => panic!("{other:?}"),
    }
}

/// UNWIND batches the general pipeline does not run (a row value in a
/// relationship pattern) run inside explicit transactions too, through the
/// batch path, into the transaction: committed with it, gone on ROLLBACK.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unwind_batches_run_inside_explicit_transactions() {
    let (mut s, server) = batch_differential_session("bolt-explicit-batch").await;
    let _ = s
        .run("CREATE (a:B {id: 1})-[:U {k: 1}]->(b:B {id: 2}), (a)-[:U {k: 2}]->(b)")
        .await
        .unwrap();
    let rows = |k: i64| {
        std::collections::HashMap::from([(
            "rows".to_string(),
            BoltValue::List(vec![BoltValue::Dict(BoltDict::from([(
                "k".to_string(),
                BoltValue::Integer(k),
            )]))]),
        )])
    };
    let delete = "UNWIND $rows AS row MATCH ()-[r:U {k: row.k}]->() DELETE r";
    s.begin().await.unwrap();
    let _ = s
        .run_with_params(delete, rows(1), BoltDict::new())
        .await
        .unwrap();
    s.rollback().await.unwrap();
    assert_eq!(
        explicit_count(&mut s, "MATCH ()-[r:U]->() RETURN count(r)").await,
        2
    );
    s.begin().await.unwrap();
    let _ = s
        .run_with_params(delete, rows(1), BoltDict::new())
        .await
        .unwrap();
    s.commit().await.unwrap();
    assert_eq!(
        explicit_count(&mut s, "MATCH ()-[r:U]->() RETURN count(r)").await,
        1
    );
    s.close().await.unwrap();
    server.stop().await.unwrap();
}

/// A write transaction whose first statement only reads, on a node that has
/// not written yet: the read opens the cell's writer (the transaction reads
/// through its storage transaction from its first statement), instead of
/// failing with "requires writable storage".
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_write_transaction_may_start_with_a_read_on_a_fresh_node() {
    let (mut s, server) = batch_differential_session("bolt-explicit-read-first").await;
    s.begin().await.unwrap();
    assert_eq!(explicit_count(&mut s, "MATCH (n) RETURN count(n)").await, 0);
    let _ = s.run("RETURN 1").await.unwrap();
    let _ = s.run("CREATE (:First)").await.unwrap();
    s.commit().await.unwrap();
    assert_eq!(
        explicit_count(&mut s, "MATCH (n:First) RETURN count(n)").await,
        1
    );
    s.close().await.unwrap();
    server.stop().await.unwrap();
}

/// The fuzz shape that was refused: an UNWIND of row maps whose MERGE (on a
/// shared `id`) matches two nodes, with a SET and no RETURN. Both nodes get
/// the SET (one row per match), as Neo4j does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unwind_merge_matching_several_nodes_sets_each() {
    let (mut s, server) = batch_differential_session("bolt-merge-several").await;
    let _ = s
        .run("CREATE ({id: 5, n: 1}), ({id: 5, n: 2})")
        .await
        .unwrap();
    let rows = BoltValue::List(vec![BoltValue::Dict(BoltDict::from([
        ("v".to_string(), BoltValue::Integer(5)),
        ("p".to_string(), BoltValue::Integer(9)),
    ]))]);
    let _ = s
        .run_with_params(
            "UNWIND $rows AS row MERGE (n {id: row.v}) SET n:C, n.p = row.p",
            std::collections::HashMap::from([("rows".to_string(), rows)]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        explicit_count(
            &mut s,
            "MATCH (n:C) WHERE n.p = 9 AND n.id = 5 RETURN count(n)"
        )
        .await,
        2
    );
    s.close().await.unwrap();
    server.stop().await.unwrap();
}

/// A MERGE followed directly by another clause runs as `MERGE … WITH * …`
/// (Cypher's clauses each run on the rows the one before produced), and a
/// MERGE by an `id` that is an ordinary property (ids shared) gives one row
/// per matched node, as Neo4j does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn merge_then_other_clauses_and_shared_id_merges_fan_out() {
    let (mut s, server) = batch_differential_session("bolt-merge-clauses").await;
    let _ = s
        .run("MERGE (m:M {k: 1}) CREATE (m)-[:T]->(:X)")
        .await
        .unwrap();
    let _ = s
        .run("MERGE (m:M {k: 1}) CREATE (m)-[:T]->(:X)")
        .await
        .unwrap();
    assert_eq!(
        explicit_count(&mut s, "MATCH (:M {k: 1})-[t:T]->(:X) RETURN count(t)").await,
        2
    );
    assert_eq!(
        explicit_count(&mut s, "MATCH (m:M) RETURN count(m)").await,
        1
    );
    let _ = s
        .run("MERGE (a:A {k: 1}) MERGE (b:B {k: 1}) MERGE (a)-[:AB]->(b)")
        .await
        .unwrap();
    let _ = s
        .run("MERGE (a:A {k: 1}) MERGE (b:B {k: 1}) MERGE (a)-[:AB]->(b)")
        .await
        .unwrap();
    assert_eq!(
        explicit_count(&mut s, "MATCH (:A)-[r:AB]->(:B) RETURN count(r)").await,
        1
    );
    // Shared ids: two nodes hold id 5.
    let _ = s
        .run("CREATE ({id: 5, n: 1}), ({id: 5, n: 2})")
        .await
        .unwrap();
    let rows = BoltValue::List(vec![BoltValue::Dict(BoltDict::from([(
        "v".to_string(),
        BoltValue::Integer(5),
    )]))]);
    let returned = s
        .run_with_params(
            "UNWIND $rows AS row MERGE (n {id: row.v}) SET n.seen = true RETURN n.n AS n ORDER BY n",
            std::collections::HashMap::from([("rows".to_string(), rows.clone())]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        returned.records,
        vec![vec![BoltValue::Integer(1)], vec![BoltValue::Integer(2)]]
    );
    let _ = s
        .run_with_params(
            "UNWIND $rows AS row MERGE (n {id: row.v}) CREATE (n)-[:E]->(:Z)",
            std::collections::HashMap::from([("rows".to_string(), rows)]),
            BoltDict::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        explicit_count(&mut s, "MATCH ({id: 5})-[e:E]->(:Z) RETURN count(e)").await,
        2
    );
    s.close().await.unwrap();
    server.stop().await.unwrap();
}

/// A refusal tagged with Neo4j's class reaches the client as that class;
/// untagged ones stay syntax errors.
#[test]
fn tagged_refusals_carry_their_neo4j_class() {
    let code =
        |feature: &str| match super::values::graph_error_to_bolt(GraphError::UnsupportedQuery {
            dialect: "OpenCypher",
            feature: feature.to_string(),
        }) {
            BoltError::Query { code, .. } => code,
            other => panic!("{other:?}"),
        };
    assert_eq!(
        code("long overflow (ArithmeticError)"),
        "Neo.ClientError.Statement.ArithmeticError"
    );
    assert_eq!(
        code("Cannot merge … 'id' (SemanticError)"),
        "Neo.ClientError.Statement.SemanticError"
    );
    assert_eq!(
        code("reduce() needs a list (TypeError)"),
        "Neo.ClientError.Statement.TypeError"
    );
    assert_eq!(
        code("Cannot delete node<3>, because it still has relationships (ConstraintValidationFailed)"),
        "Neo.ClientError.Schema.ConstraintValidationFailed"
    );
    assert_eq!(
        code("CALL { … } IN TRANSACTIONS (in a subquery)"),
        "Neo.ClientError.Statement.InvalidSyntax"
    );
    assert_eq!(
        code("not supported yet"),
        "Neo.ClientError.Statement.InvalidSyntax"
    );
    let parse = |reason: &str| match super::values::graph_error_to_bolt(GraphError::QueryParse {
        dialect: "OpenCypher",
        reason: reason.to_string(),
    }) {
        BoltError::Query { code, .. } => code,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        parse("variable `nope` is not defined (UndefinedVariable)"),
        "Neo.ClientError.Statement.SyntaxError"
    );
    assert_eq!(
        parse("Invalid input 'R'"),
        "Neo.ClientError.Statement.SyntaxError"
    );
    assert_eq!(
        parse("integer literal overflows (ArithmeticError)"),
        "Neo.ClientError.Statement.ArithmeticError"
    );
}
