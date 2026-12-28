//! Whole-graph algorithms over an in-memory snapshot, with the semantics of
//! LDBC Graphalytics v1.0.5 §2.3 (BFS, PageRank, WCC, CDLP, LCC, SSSP) and
//! GAP's triangle count. The definitions, not an implementation, are the
//! reference: each kernel follows the spec's formula and is checked against
//! a direct computation in the tests below.
//!
//! ponytail: single-threaded over a CSR built per call; LAGraph's kernels
//! (SuiteSparse ships them) are the upgrade for graphs where this is slow.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::VertexId;

/// Graphalytics' "infinity" for an unreachable vertex's BFS depth.
pub(crate) const UNREACHABLE_DEPTH: u64 = i64::MAX as u64;

/// A graph as compressed adjacency over dense indexes `0..n`, `ids[i]` being
/// index `i`'s vertex (ascending). Undirected graphs store each edge both ways.
pub(crate) struct AlgorithmGraph {
    pub(crate) ids: Vec<VertexId>,
    directed: bool,
    out_offsets: Vec<usize>,
    out_targets: Vec<usize>,
    out_weights: Vec<f64>,
    in_offsets: Vec<usize>,
    in_targets: Vec<usize>,
}

impl AlgorithmGraph {
    /// `vertices` (any order, repeats allowed) plus every edge endpoint form
    /// the vertex set. A repeated edge keeps its smallest weight; with
    /// `directed` false each edge is stored both ways.
    pub(crate) fn new(
        vertices: impl IntoIterator<Item = VertexId>,
        edges: &[(VertexId, VertexId, f64)],
        directed: bool,
    ) -> Self {
        let mut ids: Vec<VertexId> = vertices
            .into_iter()
            .chain(edges.iter().flat_map(|&(src, dst, _)| [src, dst]))
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let index = |vertex: VertexId| ids.binary_search(&vertex).expect("vertex was collected");
        let mut arcs: Vec<(usize, usize, f64)> = Vec::with_capacity(edges.len() * 2);
        for &(src, dst, weight) in edges {
            let (src, dst) = (index(src), index(dst));
            arcs.push((src, dst, weight));
            if !directed && src != dst {
                arcs.push((dst, src, weight));
            }
        }
        arcs.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)));
        arcs.dedup_by(|later, earlier| (later.0, later.1) == (earlier.0, earlier.1));
        let n = ids.len();
        let (out_offsets, out_targets, out_weights) = {
            let mut offsets = vec![0; n + 1];
            for &(src, _, _) in &arcs {
                offsets[src + 1] += 1;
            }
            for i in 0..n {
                offsets[i + 1] += offsets[i];
            }
            let targets = arcs.iter().map(|&(_, dst, _)| dst).collect();
            let weights = arcs.iter().map(|&(_, _, weight)| weight).collect();
            (offsets, targets, weights)
        };
        let (in_offsets, in_targets) = {
            let mut reversed: Vec<(usize, usize)> = arcs.iter().map(|&(s, d, _)| (d, s)).collect();
            reversed.sort_unstable();
            let mut offsets = vec![0; n + 1];
            for &(dst, _) in &reversed {
                offsets[dst + 1] += 1;
            }
            for i in 0..n {
                offsets[i + 1] += offsets[i];
            }
            (offsets, reversed.into_iter().map(|(_, src)| src).collect())
        };
        Self {
            ids,
            directed,
            out_offsets,
            out_targets,
            out_weights,
            in_offsets,
            in_targets,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.ids.len()
    }

    pub(crate) fn index_of(&self, vertex: VertexId) -> Option<usize> {
        self.ids.binary_search(&vertex).ok()
    }

    fn out(&self, v: usize) -> &[usize] {
        &self.out_targets[self.out_offsets[v]..self.out_offsets[v + 1]]
    }

    fn out_weights(&self, v: usize) -> &[f64] {
        &self.out_weights[self.out_offsets[v]..self.out_offsets[v + 1]]
    }

    fn incoming(&self, v: usize) -> &[usize] {
        &self.in_targets[self.in_offsets[v]..self.in_offsets[v + 1]]
    }

    /// `N(v) = Nin(v) ∪ Nout(v)` without `v`, ascending.
    fn neighbourhood(&self, v: usize) -> Vec<usize> {
        let mut all: Vec<usize> = self
            .out(v)
            .iter()
            .chain(self.incoming(v))
            .copied()
            .filter(|&u| u != v)
            .collect();
        all.sort_unstable();
        all.dedup();
        all
    }
}

/// BFS depth from `source` along outgoing edges (§2.3.1);
/// `UNREACHABLE_DEPTH` where there is no path.
pub(crate) fn bfs(graph: &AlgorithmGraph, source: usize) -> Vec<u64> {
    let mut depth = vec![UNREACHABLE_DEPTH; graph.len()];
    depth[source] = 0;
    let mut frontier = vec![source];
    let mut level = 0;
    while !frontier.is_empty() {
        level += 1;
        let mut next = Vec::new();
        for &v in &frontier {
            for &u in graph.out(v) {
                if depth[u] == UNREACHABLE_DEPTH {
                    depth[u] = level;
                    next.push(u);
                }
            }
        }
        frontier = next;
    }
    depth
}

/// PageRank for a fixed number of iterations (§2.3.2): teleport, importance
/// pushed over outgoing edges, and the sinks' rank spread over all vertices.
pub(crate) fn pagerank(graph: &AlgorithmGraph, damping: f64, iterations: usize) -> Vec<f64> {
    let n = graph.len();
    if n == 0 {
        return Vec::new();
    }
    let size = n as f64;
    let mut rank = vec![1.0 / size; n];
    for _ in 0..iterations {
        let sinks: f64 = (0..n)
            .filter(|&v| graph.out(v).is_empty())
            .map(|v| rank[v])
            .sum();
        let base = (1.0 - damping) / size + damping * sinks / size;
        let next = (0..n)
            .map(|v| {
                let importance: f64 = graph
                    .incoming(v)
                    .iter()
                    .map(|&u| rank[u] / graph.out(u).len() as f64)
                    .sum();
                base + damping * importance
            })
            .collect();
        rank = next;
    }
    rank
}

/// Weakly connected components (§2.3.3): each vertex labelled with the
/// smallest vertex id of its component, edges taken in either direction.
pub(crate) fn weakly_connected_components(graph: &AlgorithmGraph) -> Vec<VertexId> {
    let n = graph.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut v: usize) -> usize {
        while parent[v] != v {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        v
    }
    for v in 0..n {
        for &u in graph.out(v) {
            let (a, b) = (root(&mut parent, v), root(&mut parent, u));
            // The smaller index roots the merged set: indexes ascend with ids.
            if a < b {
                parent[b] = a;
            } else if b < a {
                parent[a] = b;
            }
        }
    }
    (0..n).map(|v| graph.ids[root(&mut parent, v)]).collect()
}

/// Community detection by label propagation (§2.3.4): synchronous; each
/// vertex takes the most frequent label among its incoming and outgoing
/// neighbours (a neighbour reached both ways counts twice in a directed
/// graph), the smallest on ties, and keeps its label without neighbours.
/// Labels start as the vertex ids.
pub(crate) fn label_propagation(graph: &AlgorithmGraph, iterations: usize) -> Vec<VertexId> {
    let n = graph.len();
    let mut labels: Vec<VertexId> = graph.ids.clone();
    let mut seen = Vec::new();
    for _ in 0..iterations {
        let next: Vec<VertexId> = (0..n)
            .map(|v| {
                seen.clear();
                seen.extend(graph.out(v).iter().map(|&u| labels[u]));
                if graph.directed {
                    seen.extend(graph.incoming(v).iter().map(|&u| labels[u]));
                }
                if seen.is_empty() {
                    return labels[v];
                }
                seen.sort_unstable();
                let (mut best, mut best_count) = (seen[0], 0);
                let mut start = 0;
                while start < seen.len() {
                    let end = seen[start..].partition_point(|&l| l == seen[start]) + start;
                    // Ascending labels: a later run wins only with more votes.
                    if end - start > best_count {
                        best = seen[start];
                        best_count = end - start;
                    }
                    start = end;
                }
                best
            })
            .collect();
        labels = next;
    }
    labels
}

/// Local clustering coefficient (§2.3.5):
/// `Σ_{u∈N(v)} |N(v) ∩ Nout(u)| / (|N(v)|·(|N(v)|−1))`, zero when `|N(v)| ≤ 1`.
pub(crate) fn local_clustering_coefficient(graph: &AlgorithmGraph) -> Vec<f64> {
    (0..graph.len())
        .map(|v| {
            let around = graph.neighbourhood(v);
            if around.len() <= 1 {
                return 0.0;
            }
            let links: usize = around
                .iter()
                .map(|&u| {
                    graph
                        .out(u)
                        .iter()
                        .filter(|w| around.binary_search(w).is_ok())
                        .count()
                })
                .sum();
            links as f64 / (around.len() * (around.len() - 1)) as f64
        })
        .collect()
}

/// Single-source shortest paths over non-negative weights along outgoing
/// edges (§2.3.6), by Dijkstra; `f64::INFINITY` where unreachable.
pub(crate) fn shortest_path_distances(graph: &AlgorithmGraph, source: usize) -> Vec<f64> {
    #[derive(PartialEq)]
    struct Entry(f64, usize);
    impl Eq for Entry {}
    impl PartialOrd for Entry {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Entry {
        // Reversed: the heap pops the smallest distance.
        fn cmp(&self, other: &Self) -> Ordering {
            other.0.total_cmp(&self.0).then(other.1.cmp(&self.1))
        }
    }
    let mut distance = vec![f64::INFINITY; graph.len()];
    distance[source] = 0.0;
    let mut heap = BinaryHeap::from([Entry(0.0, source)]);
    while let Some(Entry(at, v)) = heap.pop() {
        if at > distance[v] {
            continue;
        }
        for (&u, &weight) in graph.out(v).iter().zip(graph.out_weights(v)) {
            let through = at + weight;
            if through < distance[u] {
                distance[u] = through;
                heap.push(Entry(through, u));
            }
        }
    }
    distance
}

/// Triangles of the undirected simple graph underneath (direction, repeats
/// and self-loops ignored), each counted once: every vertex keeps only the
/// neighbours ranked above it by (degree, index), and a triangle is found
/// once, at its lowest-ranked vertex — O(m^1.5) merge intersections.
pub(crate) fn triangle_count(graph: &AlgorithmGraph) -> u64 {
    let n = graph.len();
    let around: Vec<Vec<usize>> = (0..n).map(|v| graph.neighbourhood(v)).collect();
    let rank = |v: usize| (around[v].len(), v);
    let forward: Vec<Vec<usize>> = (0..n)
        .map(|v| {
            around[v]
                .iter()
                .copied()
                .filter(|&u| rank(u) > rank(v))
                .collect()
        })
        .collect();
    let mut triangles = 0_u64;
    for v in 0..n {
        for &u in &forward[v] {
            let (a, b) = (&forward[v], &forward[u]);
            let (mut i, mut j) = (0, 0);
            while i < a.len() && j < b.len() {
                match a[i].cmp(&b[j]) {
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                    Ordering::Equal => {
                        triangles += 1;
                        i += 1;
                        j += 1;
                    }
                }
            }
        }
    }
    triangles
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    /// A deterministic mixed graph: chains, a hub, mutual pairs, a self-loop,
    /// isolated vertices and a separate component.
    fn edges() -> Vec<(VertexId, VertexId, f64)> {
        let mut edges = Vec::new();
        for v in 0..40_u64 {
            edges.push((v, (v * 7 + 3) % 40, 1.0 + (v % 5) as f64));
            if v % 3 == 0 {
                edges.push((v, (v + 1) % 40, 0.5));
            }
        }
        edges.extend([
            (5, 6, 2.0),
            (6, 5, 2.0),
            (9, 9, 1.0),
            (100, 101, 1.0),
            (101, 102, 3.0),
        ]);
        // Two triangles sharing an edge, one closed both ways.
        edges.extend([
            (10, 11, 1.0),
            (11, 12, 1.0),
            (12, 10, 1.0),
            (10, 13, 1.0),
            (13, 11, 1.0),
            (11, 10, 1.0),
        ]);
        edges
    }

    fn adjacency(directed: bool) -> BTreeMap<u64, BTreeSet<u64>> {
        let mut out: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
        for (s, d, _) in edges() {
            out.entry(s).or_default().insert(d);
            if !directed && s != d {
                out.entry(d).or_default().insert(s);
            }
        }
        out
    }

    fn graph(directed: bool) -> AlgorithmGraph {
        AlgorithmGraph::new([200, 201], &edges(), directed)
    }

    #[test]
    fn bfs_matches_a_direct_search() {
        for directed in [true, false] {
            let graph = graph(directed);
            let out = adjacency(directed);
            let source = graph.index_of(0).unwrap();
            let got = bfs(&graph, source);
            let mut expected: BTreeMap<u64, u64> = BTreeMap::from([(0, 0)]);
            let mut frontier = vec![0_u64];
            while !frontier.is_empty() {
                let mut next = Vec::new();
                for v in frontier {
                    for &u in out.get(&v).into_iter().flatten() {
                        if !expected.contains_key(&u) {
                            expected.insert(u, expected[&v] + 1);
                            next.push(u);
                        }
                    }
                }
                frontier = next;
            }
            for (i, id) in graph.ids.iter().enumerate() {
                assert_eq!(
                    got[i],
                    expected.get(id).copied().unwrap_or(UNREACHABLE_DEPTH),
                    "{id}"
                );
            }
        }
    }

    #[test]
    fn pagerank_matches_the_graphalytics_formula_and_sums_to_one() {
        let graph = graph(true);
        let out = adjacency(true);
        let ids = graph.ids.clone();
        let n = ids.len() as f64;
        let mut rank: BTreeMap<u64, f64> = ids.iter().map(|&v| (v, 1.0 / n)).collect();
        for _ in 0..20 {
            let sinks: f64 = ids
                .iter()
                .filter(|v| !out.contains_key(v))
                .map(|v| rank[v])
                .sum();
            rank = ids
                .iter()
                .map(|&v| {
                    let importance: f64 = out
                        .iter()
                        .filter(|(_, targets)| targets.contains(&v))
                        .map(|(u, targets)| rank[u] / targets.len() as f64)
                        .sum();
                    (v, 0.15 / n + 0.85 * importance + 0.85 * sinks / n)
                })
                .collect();
        }
        let got = pagerank(&graph, 0.85, 20);
        for (i, id) in ids.iter().enumerate() {
            assert!(
                (got[i] - rank[id]).abs() < 1e-12,
                "{id}: {} vs {}",
                got[i],
                rank[id]
            );
        }
        assert!((got.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn components_cover_each_undirected_component_with_its_smallest_id() {
        let graph = graph(true);
        let undirected = adjacency(false);
        let got = weakly_connected_components(&graph);
        for (i, &id) in graph.ids.iter().enumerate() {
            let mut seen = BTreeSet::from([id]);
            let mut stack = vec![id];
            while let Some(v) = stack.pop() {
                for &u in undirected.get(&v).into_iter().flatten() {
                    if seen.insert(u) {
                        stack.push(u);
                    }
                }
            }
            assert_eq!(got[i], *seen.iter().next().unwrap(), "{id}");
        }
    }

    #[test]
    fn label_propagation_follows_the_graphalytics_rule() {
        for directed in [true, false] {
            let graph = graph(directed);
            let ids = graph.ids.clone();
            let mut outs: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
            let mut ins: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
            let mut pairs: BTreeSet<(u64, u64)> = BTreeSet::new();
            for (s, d, _) in edges() {
                pairs.insert((s, d));
                if !directed && s != d {
                    pairs.insert((d, s));
                }
            }
            for &(s, d) in &pairs {
                outs.entry(s).or_default().push(d);
                ins.entry(d).or_default().push(s);
            }
            let mut labels: BTreeMap<u64, u64> = ids.iter().map(|&v| (v, v)).collect();
            for _ in 0..5 {
                labels = ids
                    .iter()
                    .map(|&v| {
                        let mut votes: BTreeMap<u64, usize> = BTreeMap::new();
                        for u in outs.get(&v).into_iter().flatten() {
                            *votes.entry(labels[u]).or_default() += 1;
                        }
                        if directed {
                            for u in ins.get(&v).into_iter().flatten() {
                                *votes.entry(labels[u]).or_default() += 1;
                            }
                        }
                        let best = votes.values().copied().max();
                        let label = match best {
                            None => labels[&v],
                            Some(best) => *votes.iter().find(|(_, c)| **c == best).unwrap().0,
                        };
                        (v, label)
                    })
                    .collect();
            }
            let got = label_propagation(&graph, 5);
            for (i, id) in ids.iter().enumerate() {
                assert_eq!(got[i], labels[id], "directed={directed} {id}");
            }
        }
    }

    #[test]
    fn clustering_coefficient_matches_its_definition() {
        for directed in [true, false] {
            let graph = graph(directed);
            let out = adjacency(directed);
            let got = local_clustering_coefficient(&graph);
            for (i, &v) in graph.ids.iter().enumerate() {
                let mut around: BTreeSet<u64> = out.get(&v).cloned().unwrap_or_default();
                for (u, targets) in &out {
                    if targets.contains(&v) {
                        around.insert(*u);
                    }
                }
                around.remove(&v);
                let expected = if around.len() <= 1 {
                    0.0
                } else {
                    let links = around
                        .iter()
                        .flat_map(|u| around.iter().map(move |w| (*u, *w)))
                        .filter(|(u, w)| out.get(u).is_some_and(|t| t.contains(w)))
                        .count();
                    links as f64 / (around.len() * (around.len() - 1)) as f64
                };
                assert!((got[i] - expected).abs() < 1e-12, "directed={directed} {v}");
            }
        }
    }

    #[test]
    fn shortest_paths_match_bellman_ford() {
        let graph = graph(true);
        let mut weight: BTreeMap<(u64, u64), f64> = BTreeMap::new();
        for (s, d, w) in edges() {
            let entry = weight.entry((s, d)).or_insert(w);
            *entry = entry.min(w);
        }
        let mut expected: BTreeMap<u64, f64> =
            graph.ids.iter().map(|&v| (v, f64::INFINITY)).collect();
        expected.insert(0, 0.0);
        for _ in 0..graph.len() {
            for (&(s, d), &w) in &weight {
                if expected[&s] + w < expected[&d] {
                    expected.insert(d, expected[&s] + w);
                }
            }
        }
        let got = shortest_path_distances(&graph, graph.index_of(0).unwrap());
        for (i, id) in graph.ids.iter().enumerate() {
            assert_eq!(got[i], expected[id], "{id}");
        }
    }

    #[test]
    fn triangle_count_matches_a_triple_loop() {
        let undirected = adjacency(false);
        let ids: Vec<u64> = undirected.keys().copied().collect();
        let adjacent =
            |a: u64, b: u64| a != b && undirected.get(&a).is_some_and(|t| t.contains(&b));
        let mut expected = 0;
        for (i, &a) in ids.iter().enumerate() {
            for (j, &b) in ids.iter().enumerate().skip(i + 1) {
                for &c in ids.iter().skip(j + 1) {
                    if adjacent(a, b) && adjacent(b, c) && adjacent(a, c) {
                        expected += 1;
                    }
                }
            }
        }
        assert!(expected > 0);
        assert_eq!(triangle_count(&graph(true)), expected);
        assert_eq!(triangle_count(&graph(false)), expected);
    }
}
