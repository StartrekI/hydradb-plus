//! `CALL algo.<algorithm>` — the kernels of `crate::graph_algorithms` over
//! one storage snapshot of the chosen relationship types.

use super::*;
use crate::graph_algorithms::{self as kernels, AlgorithmGraph, UNREACHABLE_DEPTH};
use crate::query::path_procedure::{GraphAlgorithm, GraphAlgorithmCall};
use crate::{QueryColumn, QueryResultSet, QueryRow, QueryValue};

impl GraphShard {
    pub(crate) async fn execute_graph_algorithm(
        &self,
        context: QueryContext,
        call: GraphAlgorithmCall,
    ) -> Result<QueryResultSet> {
        if context.read_epoch.is_some() && context.validated_read_epoch().is_none() {
            return Err(GraphError::UnsupportedQuery {
                dialect: "OpenCypher",
                feature: "historical graph epochs are not storage snapshots; execute against a current SlateDB snapshot"
                    .to_string(),
            });
        }
        if context.read_epoch.is_some() {
            return self.execute_graph_algorithm_inner(context, call).await;
        }
        let snapshot = if context.uses_refreshed_reader() {
            self.db.reader_snapshot().await?
        } else {
            self.db.snapshot().await?
        };
        let read_epoch = snapshot.seq();
        let context = context.with_validated_storage_read_epoch(read_epoch, read_epoch);
        GraphStore::scope_snapshot(snapshot, self.execute_graph_algorithm_inner(context, call))
            .await
    }

    async fn execute_graph_algorithm_inner(
        &self,
        context: QueryContext,
        call: GraphAlgorithmCall,
    ) -> Result<QueryResultSet> {
        let cell_id = context.cell_id.as_str();
        validate_component("cell_id", cell_id)?;
        let budget = QueryBudget::new(
            context.max_runtime_ms.or(self.limits.max_query_runtime_ms),
            context.cancellation_token.clone(),
        )
        .with_max_result_bytes(context.max_result_bytes);
        let read_epoch = context
            .validated_read_epoch()
            .unwrap_or(self.current_epoch(cell_id).await?);

        let members = self
            .label_members(
                cell_id,
                &call.node_labels.iter().cloned().collect(),
                read_epoch,
                &budget,
            )
            .await?;
        let vertices = match members {
            Some(members) => members,
            None => self.vertex_record_ids(cell_id, &budget).await?,
        };
        let inside = |vertex: &VertexId| {
            call.node_labels.is_empty() || vertices.binary_search(vertex).is_ok()
        };
        let edge_types = match &call.rel_types {
            Some(types) => types.clone(),
            None => self.edge_types_in_cell(cell_id).await?,
        };
        let weighted = call.algorithm == GraphAlgorithm::ShortestPathDistances;
        let mut edges = Vec::new();
        for edge_type in &edge_types {
            budget.check("graph_algorithm_edges")?;
            // The published CSC plus its WAL tail when graph-indexer has one
            // (§8: reading the edge keys was the whole ~2.5 s GAP floor);
            // otherwise the storage scan.
            let pairs: Vec<(VertexId, VertexId)> = match self
                .compiled_topology(cell_id, edge_type, read_epoch, &budget)
                .await?
            {
                Some((matrix, overlay)) => {
                    let mut pairs: Vec<_> =
                        crate::sparse_kernel::compiled_graphblas_out_edges(&matrix).collect();
                    if let Some(overlay) = overlay {
                        let mut changed = BTreeMap::new();
                        for (src, dst, exists) in overlay.entries() {
                            changed.insert((src, dst), exists);
                        }
                        pairs.retain(|pair| !changed.contains_key(pair));
                        pairs.extend(
                            changed
                                .into_iter()
                                .filter_map(|(pair, exists)| exists.then_some(pair)),
                        );
                    }
                    pairs
                }
                None => self
                    .canonical_adjacency_at(cell_id, edge_type, read_epoch)
                    .await?
                    .into_iter()
                    .flat_map(|(src, destinations)| {
                        destinations.into_iter().map(move |dst| (src, dst))
                    })
                    .collect(),
            };
            let weights = match (&call.weight_property, weighted) {
                (Some(property), true) => {
                    self.type_edge_numbers(cell_id, edge_type, property, &budget)
                        .await?
                }
                _ => BTreeMap::new(),
            };
            for (src, dst) in pairs {
                if !(inside(&src) && inside(&dst)) {
                    continue;
                }
                let weight = weights.get(&(src, dst)).copied().unwrap_or(1.0);
                if weight.is_nan() || weight < 0.0 {
                    return Err(GraphError::UnsupportedQuery {
                        dialect: "OpenCypher",
                        feature: format!(
                            "algo.SSSP needs non-negative weights; edge {src}->{dst} of {edge_type} weighs {weight}"
                        ),
                    });
                }
                edges.push((src, dst, weight));
                self.ensure_query_scan_edges("graph_algorithm_edges", edges.len() as u64)?;
            }
        }

        let max_rows = self.limits.max_query_result_vertices;
        // ponytail: the kernels run to completion once started (no budget
        // checks inside); off the async workers, so they stall only this query.
        let columns: Vec<QueryColumn> = call
            .projections
            .iter()
            .map(|&i| QueryColumn::new(call.algorithm.columns()[i]))
            .collect();
        let metrics = Arc::clone(&self.operation_metrics);
        let operation = call.algorithm.procedure_name();
        let rows = super::query::run_graph_compute(
            metrics,
            operation,
            move || -> Result<Vec<QueryRow>> {
                let graph = AlgorithmGraph::new(vertices, &edges, call.directed);
                let source = match call.source {
                    None => 0,
                    Some(source) => {
                        graph
                            .index_of(source)
                            .ok_or_else(|| GraphError::UnsupportedQuery {
                                dialect: "OpenCypher",
                                feature: format!(
                                    "sourceNode {source} is not a vertex of the {} graph",
                                    call.algorithm.procedure_name()
                                ),
                            })?
                    }
                };
                let values: Vec<QueryValue> = match call.algorithm {
                    GraphAlgorithm::TriangleCount => {
                        let triangles = kernels::triangle_count(&graph);
                        return Ok(vec![QueryRow::new(vec![QueryValue::Count(triangles)])]);
                    }
                    GraphAlgorithm::BreadthFirstSearch => kernels::bfs(&graph, source)
                        .into_iter()
                        .map(|depth| match depth {
                            UNREACHABLE_DEPTH => QueryValue::Null,
                            depth => QueryValue::Count(depth),
                        })
                        .collect(),
                    GraphAlgorithm::PageRank => {
                        kernels::pagerank(&graph, call.damping_factor, call.iterations as usize)
                            .into_iter()
                            .map(|score| QueryValue::Float(QueryFloat(score)))
                            .collect()
                    }
                    GraphAlgorithm::WeaklyConnectedComponents => {
                        kernels::weakly_connected_components(&graph)
                            .into_iter()
                            .map(QueryValue::VertexId)
                            .collect()
                    }
                    GraphAlgorithm::LabelPropagation => {
                        kernels::label_propagation(&graph, call.iterations as usize)
                            .into_iter()
                            .map(QueryValue::VertexId)
                            .collect()
                    }
                    GraphAlgorithm::LocalClusteringCoefficient => {
                        kernels::local_clustering_coefficient(&graph)
                            .into_iter()
                            .map(|coefficient| QueryValue::Float(QueryFloat(coefficient)))
                            .collect()
                    }
                    GraphAlgorithm::ShortestPathDistances => {
                        kernels::shortest_path_distances(&graph, source)
                            .into_iter()
                            .map(|distance| {
                                if distance.is_finite() {
                                    QueryValue::Float(QueryFloat(distance))
                                } else {
                                    QueryValue::Null
                                }
                            })
                            .collect()
                    }
                };
                ensure_limit("graph_algorithm_rows", values.len() as u64, max_rows as u64)?;
                Ok(graph
                    .ids
                    .iter()
                    .zip(values)
                    .map(|(id, value)| {
                        let both = [QueryValue::VertexId(*id), value];
                        QueryRow::new(call.projections.iter().map(|&i| both[i].clone()).collect())
                    })
                    .collect())
            },
        )
        .await?;

        for row in &rows {
            budget.account_result_row(row)?;
        }
        let result = QueryResultSet::new(columns, rows).with_read_epoch(read_epoch);
        Ok(match context.validated_storage_sequence() {
            Some(sequence) => result.with_storage_sequence(sequence),
            None => result,
        })
    }

    /// Every vertex with a record in the cell, ascending.
    pub(super) async fn vertex_record_ids(
        &self,
        cell_id: &str,
        budget: &QueryBudget,
    ) -> Result<Vec<VertexId>> {
        let prefix = keys::vertex_prefix(cell_id);
        let mut iter = self.scan_remote_prefix(&prefix).await?;
        let mut ids = Vec::new();
        while let Some(kv) = iter.next().await? {
            budget.check("graph_algorithm_vertices")?;
            let key = String::from_utf8_lossy(&kv.key);
            if let Some(id) = key
                .strip_prefix(&prefix)
                .and_then(|id| id.parse::<VertexId>().ok())
            {
                ids.push(id);
                self.ensure_query_scan_edges("graph_algorithm_vertices", ids.len() as u64)?;
            }
        }
        Ok(ids)
    }
}
