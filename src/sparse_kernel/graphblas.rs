//! SuiteSparse:GraphBLAS FFI kernel.
//!
//! Also hosts `CompiledCompactCscMatrix`, the pure-Rust kernel that shares this
//! module's compiled-matrix representation without calling into SuiteSparse.
//! See the module docs in `mod.rs` for how the two relate.

#[cfg(feature = "opencypher")]
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::os::raw::c_int;
use std::ptr::null_mut;
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "opencypher")]
use super::SparseTraversalCount;
use super::{
    graphblas_csc_from_adjacency, Adjacency, GraphBlasCsc, SparseKernelBackend, SparseTraversal,
};
use crate::{GraphError, Result, VertexId};

type GrBInfo = c_int;
type GrBFormat = c_int;
type GrBIndex = u64;
type GrBType = *mut c_void;
type GrBMonoid = *mut c_void;
type GrBSemiring = *mut c_void;
type GrBMatrix = *mut c_void;
type GrBVector = *mut c_void;
type GrBDescriptor = *mut c_void;
type GrBBinaryOp = *mut c_void;

const GRB_SUCCESS: GrBInfo = 0;
const GRB_INVALID_VALUE: GrBInfo = -3;
const GRB_BLOCKING: c_int = 1;
const GRB_MATERIALIZE: c_int = 1;
const GRB_CSC_FORMAT: GrBFormat = 1;
const GRB_INDEX_MAX: u64 = (1_u64 << 60) - 1;
// GxB_NTHREADS, whose value changed between major GraphBLAS releases: 5 through
// v8, 7086 from v9 on. Neither library accepts the other's constant — both
// return GrB_INVALID_VALUE — so `init` tries the current one and falls back.
// Ubuntu 24.04, which both CI and the runtime image build against, still ships
// v7.4; Homebrew ships v10.
//
// v9 also stopped accepting the field on a *descriptor*: GxB_Desc_set_INT32
// returns GrB_INVALID_VALUE for it regardless of the constant used, even though
// the v10 header still lists it under GrB_Desc_Field. Thread count is now only
// settable globally (or per GxB_Context), which is what `init` does below.
const GXB_NTHREADS: c_int = 7086;
const GXB_NTHREADS_LEGACY: c_int = 5;
/// `GxB_JIT_C_CONTROL` and its `GxB_JIT_OFF` / `GxB_JIT_LOAD` / `GxB_JIT_ON`
/// values (GraphBLAS v8+; older libraries have no JIT and reject the option).
const GXB_JIT_C_CONTROL: c_int = 7029;
const GXB_JIT_OFF: i32 = 0;
const GXB_JIT_LOAD: i32 = 3;
const GXB_JIT_ON: i32 = 4;

#[link(name = "graphblas")]
unsafe extern "C" {
    static GrB_BOOL: GrBType;
    static GrB_UINT64: GrBType;
    static GrB_DESC_S: GrBDescriptor;
    static GrB_DESC_SC: GrBDescriptor;
    static GrB_FIRST_UINT64: GrBBinaryOp;
    static GrB_LOR: GrBBinaryOp;
    static GrB_PLUS_UINT64: GrBBinaryOp;
    static GrB_LOR_LAND_SEMIRING_BOOL: GrBSemiring;
    static GrB_PLUS_MONOID_UINT64: GrBMonoid;

    fn GrB_init(mode: c_int) -> GrBInfo;
    fn GrB_Matrix_new(
        matrix: *mut GrBMatrix,
        value_type: GrBType,
        rows: GrBIndex,
        cols: GrBIndex,
    ) -> GrBInfo;
    fn GrB_Matrix_free(matrix: *mut GrBMatrix) -> GrBInfo;
    fn GrB_Matrix_import_BOOL(
        matrix: *mut GrBMatrix,
        value_type: GrBType,
        rows: GrBIndex,
        cols: GrBIndex,
        pointers: *const GrBIndex,
        indices: *const GrBIndex,
        values: *const bool,
        pointers_len: GrBIndex,
        indices_len: GrBIndex,
        values_len: GrBIndex,
        format: GrBFormat,
    ) -> GrBInfo;
    fn GrB_Matrix_wait(matrix: GrBMatrix, waitmode: c_int) -> GrBInfo;
    fn GrB_Vector_new(vector: *mut GrBVector, value_type: GrBType, size: GrBIndex) -> GrBInfo;
    fn GrB_Vector_free(vector: *mut GrBVector) -> GrBInfo;
    fn GrB_Descriptor_new(descriptor: *mut GrBDescriptor) -> GrBInfo;
    fn GrB_Descriptor_free(descriptor: *mut GrBDescriptor) -> GrBInfo;
    fn GrB_Descriptor_set(descriptor: GrBDescriptor, field: c_int, value: c_int) -> GrBInfo;
    // v7 and v8 accept GxB_NTHREADS here; v9 and later reject it, which is how
    // `init` tells whether descriptors can carry a lease.
    fn GxB_Desc_set_INT32(descriptor: GrBDescriptor, field: c_int, value: i32) -> GrBInfo;
    // The v9 spelling of this is GrB_Global_set_INT32 against the GrB_GLOBAL
    // handle, but neither symbol exists before v9, so naming them here fails to
    // *link* on v7 whether or not the call is reached. GxB_Global_Option_set_INT32
    // is exported by v7 through v10 alike.
    fn GxB_Global_Option_set_INT32(field: c_int, value: i32) -> GrBInfo;
    fn GrB_Vector_clear(vector: GrBVector) -> GrBInfo;
    fn GrB_Vector_build_BOOL(
        vector: GrBVector,
        indices: *const GrBIndex,
        values: *const bool,
        nvals: GrBIndex,
        dup: GrBBinaryOp,
    ) -> GrBInfo;
    fn GrB_Vector_build_UINT64(
        vector: GrBVector,
        indices: *const GrBIndex,
        values: *const u64,
        nvals: GrBIndex,
        dup: GrBBinaryOp,
    ) -> GrBInfo;
    fn GrB_Vector_nvals(nvals: *mut GrBIndex, vector: GrBVector) -> GrBInfo;
    fn GrB_Vector_extractTuples_BOOL(
        indices: *mut GrBIndex,
        values: *mut bool,
        nvals: *mut GrBIndex,
        vector: GrBVector,
    ) -> GrBInfo;
    fn GrB_Vector_wait(vector: GrBVector, waitmode: c_int) -> GrBInfo;
    fn GrB_Vector_eWiseAdd_BinaryOp(
        output: GrBVector,
        mask: GrBVector,
        accum: GrBBinaryOp,
        add: GrBBinaryOp,
        left: GrBVector,
        right: GrBVector,
        descriptor: GrBDescriptor,
    ) -> GrBInfo;
    fn GrB_Vector_eWiseMult_BinaryOp(
        output: GrBVector,
        mask: GrBVector,
        accum: GrBBinaryOp,
        multiply: GrBBinaryOp,
        left: GrBVector,
        right: GrBVector,
        descriptor: GrBDescriptor,
    ) -> GrBInfo;
    fn GrB_Vector_reduce_UINT64(
        output: *mut u64,
        accum: GrBBinaryOp,
        monoid: GrBMonoid,
        input: GrBVector,
        descriptor: GrBDescriptor,
    ) -> GrBInfo;
    fn GrB_mxv(
        output: GrBVector,
        mask: GrBVector,
        accum: GrBBinaryOp,
        semiring: GrBSemiring,
        matrix: GrBMatrix,
        input: GrBVector,
        descriptor: GrBDescriptor,
    ) -> GrBInfo;
}

static INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();
// Only consumed by the opencypher-gated inline-count query path.
#[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
static INLINE_WORK_EDGES: OnceLock<usize> = OnceLock::new();

struct Matrix(GrBMatrix);
struct Vector(GrBVector);
struct Descriptor(GrBDescriptor);

pub(crate) struct CompiledGraphBlasMatrix {
    canonical_out: CompiledCompactCscMatrix,
    #[cfg(feature = "opencypher")]
    canonical_in: OnceLock<CompiledCompactCscMatrix>,
    // Resolved once by the constructor and never re-read from configuration.
    kernel: SparseKernelBackend,
    /// The SuiteSparse form, one copy shared by every traversal at once
    /// (`None` for the compact kernel). See the `Sync` impl for why that is
    /// safe and the replicas it replaced were not needed.
    shared: Option<CompiledGraphBlasMatrixInner>,
    /// Scratch for the exact-hop count, one per concurrent count: taken,
    /// used, returned. A count never waits for another traversal.
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    count_scratch: Mutex<Vec<GraphBlasCountScratch>>,
    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    edge_count: usize,
    estimated_resident_bytes: usize,
}

struct CompiledCompactCscMatrix {
    vertices: Vec<VertexId>,
    pointers: CompactOrdinalVec,
    indices: CompactOrdinalVec,
}

enum CompactOrdinalVec {
    U32(Vec<u32>),
    U64(Vec<u64>),
}

struct CompiledGraphBlasMatrixInner {
    matrix: Option<Matrix>,
    ordinal_map: OrdinalMap,
    degree_vector: Option<Vector>,
}

// Scratch buffers for the opencypher-gated inline-count path.
#[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
struct GraphBlasCountScratch {
    frontier: Vector,
    next: Vector,
    degree: Vector,
}

// SAFETY: the matrix and degree vector are built once and materialised
// (`GrB_wait(…, GrB_MATERIALIZE)` in `build_transposed_matrix` and
// `build_degree_vector`; GraphBLAS also runs in blocking mode). GraphBLAS.h on
// GrB_MATERIALIZE: "The object can be safely be used as an input to a
// GraphBLAS method by multiple user threads at the same time … but their
// output matrices C must be different." Every kernel passes these only as
// inputs; outputs are per-call vectors or a pooled `GraphBlasCountScratch`
// that one call holds exclusively. Nothing mutates them after construction.
unsafe impl Send for CompiledGraphBlasMatrixInner {}
unsafe impl Sync for CompiledGraphBlasMatrixInner {}
// SAFETY: a scratch is owned by one call at a time (popped from the pool).
unsafe impl Send for GraphBlasCountScratch {}

impl CompactOrdinalVec {
    fn from_u64(values: Vec<u64>) -> Self {
        if values.iter().all(|value| u32::try_from(*value).is_ok()) {
            Self::U32(values.into_iter().map(|value| value as u32).collect())
        } else {
            Self::U64(values)
        }
    }

    fn from_u32(values: Vec<u32>) -> Self {
        Self::U32(values)
    }

    fn get(&self, index: usize) -> usize {
        match self {
            Self::U32(values) => values[index] as usize,
            Self::U64(values) => values[index] as usize,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::U32(values) => values.len(),
            Self::U64(values) => values.len(),
        }
    }
}

impl CompiledCompactCscMatrix {
    fn from_csc(csc: &GraphBlasCsc) -> Self {
        Self {
            vertices: csc.vertices.clone(),
            pointers: CompactOrdinalVec::from_u64(csc.pointers.clone()),
            indices: CompactOrdinalVec::from_u64(csc.indices.clone()),
        }
    }

    fn from_owned_csc(csc: GraphBlasCsc) -> Self {
        Self {
            vertices: csc.vertices,
            pointers: CompactOrdinalVec::from_u64(csc.pointers),
            indices: CompactOrdinalVec::from_u64(csc.indices),
        }
    }

    fn from_u32_parts(vertices: Vec<VertexId>, pointers: Vec<u32>, indices: Vec<u32>) -> Self {
        Self {
            vertices,
            pointers: CompactOrdinalVec::from_u32(pointers),
            indices: CompactOrdinalVec::from_u32(indices),
        }
    }

    fn dimension(&self) -> usize {
        self.vertices.len()
    }

    fn ordinal(&self, vertex: VertexId) -> Option<usize> {
        self.vertices.binary_search(&vertex).ok()
    }

    fn degree(&self, ordinal: usize) -> u64 {
        self.pointer(ordinal + 1)
            .saturating_sub(self.pointer(ordinal)) as u64
    }

    #[cfg(feature = "opencypher")]
    fn vertex_degree(&self, vertex: VertexId) -> u64 {
        self.ordinal(vertex)
            .map_or(0, |ordinal| self.degree(ordinal))
    }

    fn pointer(&self, ordinal: usize) -> usize {
        self.pointers.get(ordinal)
    }

    fn neighbor_range(&self, ordinal: usize) -> std::ops::Range<usize> {
        self.pointer(ordinal)..self.pointer(ordinal + 1)
    }

    fn neighbor(&self, index: usize) -> usize {
        self.indices.get(index)
    }

    fn contains_edge(&self, src: VertexId, dst: VertexId) -> bool {
        let (Some(src_ordinal), Some(dst_ordinal)) = (self.ordinal(src), self.ordinal(dst)) else {
            return false;
        };
        self.neighbor_range(src_ordinal)
            .any(|index| self.neighbor(index) == dst_ordinal)
    }

    #[cfg(feature = "opencypher")]
    fn neighbors(&self, vertex: VertexId) -> Vec<VertexId> {
        let Some(ordinal) = self.ordinal(vertex) else {
            return Vec::new();
        };
        self.neighbor_range(ordinal)
            .map(|index| self.vertices[self.neighbor(index)])
            .collect()
    }

    #[cfg(feature = "opencypher")]
    fn neighbors_intersecting(
        &self,
        vertex: VertexId,
        allowed: &BTreeSet<VertexId>,
    ) -> Vec<VertexId> {
        let Some(ordinal) = self.ordinal(vertex) else {
            return Vec::new();
        };
        self.neighbor_range(ordinal)
            .map(|index| self.vertices[self.neighbor(index)])
            .filter(|neighbor| allowed.contains(neighbor))
            .collect()
    }

    #[cfg(feature = "opencypher")]
    fn transpose(&self) -> Self {
        let dimension = self.dimension();
        let mut pointers = vec![0_u64; dimension + 1];
        for index in 0..self.indices.len() {
            pointers[self.neighbor(index) + 1] += 1;
        }
        for index in 1..pointers.len() {
            pointers[index] += pointers[index - 1];
        }
        let mut indices = vec![0_u64; self.indices.len()];
        let mut offsets = pointers[..dimension].to_vec();
        for src in 0..dimension {
            for index in self.neighbor_range(src) {
                let dst = self.neighbor(index);
                indices[offsets[dst] as usize] = src as u64;
                offsets[dst] += 1;
            }
        }
        Self {
            vertices: self.vertices.clone(),
            pointers: CompactOrdinalVec::from_u64(pointers),
            indices: CompactOrdinalVec::from_u64(indices),
        }
    }

    fn start_ordinals(&self, starts: &[VertexId]) -> Vec<usize> {
        let mut ordinals = Vec::with_capacity(starts.len());
        for start in starts {
            if let Some(ordinal) = self.ordinal(*start) {
                ordinals.push(ordinal);
            }
        }
        ordinals.sort_unstable();
        ordinals.dedup();
        ordinals
    }

    fn expand(&self, starts: &[VertexId], hops: u8) -> Result<SparseTraversal> {
        if hops == 0 || self.vertices.is_empty() || starts.is_empty() {
            return Ok(compact_empty_traversal());
        }
        let start_ordinals = self.start_ordinals(starts);
        if start_ordinals.is_empty() {
            return Ok(compact_empty_traversal());
        }

        let dimension = self.dimension();
        let mut seen = vec![false; dimension];
        for ordinal in &start_ordinals {
            seen[*ordinal] = true;
        }
        let mut frontier = start_ordinals.clone();

        let mut next_seen = vec![0_u8; dimension];
        let mut edge_visits = 0_u64;
        let mut reached = Vec::new();
        for depth in 1..=hops {
            let marker = depth;
            let mut next = Vec::new();
            for src in &frontier {
                edge_visits = edge_visits.saturating_add(self.degree(*src));
                for index in self.neighbor_range(*src) {
                    let dst = self.neighbor(index);
                    if dst >= dimension || seen[dst] || next_seen[dst] == marker {
                        continue;
                    }
                    next_seen[dst] = marker;
                    next.push(dst);
                }
            }
            if next.is_empty() {
                break;
            }
            for dst in &next {
                seen[*dst] = true;
            }
            // Never a start: starts are `seen` before the first hop.
            reached.extend_from_slice(&next);
            frontier = next;
        }

        for ordinal in start_ordinals {
            seen[ordinal] = false;
        }
        let vertices = ascending_ordinals(seen, reached)
            .into_iter()
            .map(|ordinal| self.vertices[ordinal])
            .collect();
        Ok(SparseTraversal {
            vertices,
            edge_visits,
            backend: SparseKernelBackend::CompactCsc,
        })
    }

    fn expand_range(
        &self,
        starts: &[VertexId],
        min_hops: u8,
        max_hops: u8,
    ) -> Result<SparseTraversal> {
        let (vertices, edge_visits) = self.expand_range_ordinals(starts, min_hops, max_hops)?;
        Ok(SparseTraversal {
            vertices: vertices
                .into_iter()
                .map(|ordinal| self.vertices[ordinal])
                .collect(),
            edge_visits,
            backend: SparseKernelBackend::CompactCsc,
        })
    }

    #[cfg(feature = "opencypher")]
    fn expand_range_count(
        &self,
        starts: &[VertexId],
        min_hops: u8,
        max_hops: u8,
    ) -> Result<SparseTraversalCount> {
        let (_, reached, edge_visits) = self.expand_range_reached(starts, min_hops, max_hops)?;
        Ok(SparseTraversalCount {
            vertices: reached.len() as u64,
            edge_visits,
            backend: SparseKernelBackend::CompactCsc,
        })
    }

    fn expand_range_ordinals(
        &self,
        starts: &[VertexId],
        min_hops: u8,
        max_hops: u8,
    ) -> Result<(Vec<usize>, u64)> {
        let (result_seen, reached, edge_visits) =
            self.expand_range_reached(starts, min_hops, max_hops)?;
        Ok((ascending_ordinals(result_seen, reached), edge_visits))
    }

    /// The bitmap of reached ordinals and the same ordinals in the order
    /// first reached, so a caller pays for what the walk reached rather than
    /// for every vertex in the matrix.
    fn expand_range_reached(
        &self,
        starts: &[VertexId],
        min_hops: u8,
        max_hops: u8,
    ) -> Result<(Vec<bool>, Vec<usize>, u64)> {
        if min_hops > max_hops || self.vertices.is_empty() || starts.is_empty() {
            return Ok((Vec::new(), Vec::new(), 0));
        }
        let mut frontier = self.start_ordinals(starts);
        if frontier.is_empty() {
            return Ok((Vec::new(), Vec::new(), 0));
        }

        let dimension = self.dimension();
        let mut result_seen = vec![false; dimension];
        let mut reached = Vec::new();
        if min_hops == 0 {
            for ordinal in &frontier {
                result_seen[*ordinal] = true;
                reached.push(*ordinal);
            }
        }
        let mut next_seen = vec![0_u8; dimension];
        let mut edge_visits = 0_u64;

        for depth in 1..=max_hops {
            let marker = depth;
            let mut next = Vec::new();
            for src in &frontier {
                edge_visits = edge_visits.saturating_add(self.degree(*src));
                for index in self.neighbor_range(*src) {
                    let dst = self.neighbor(index);
                    if dst >= dimension || next_seen[dst] == marker {
                        continue;
                    }
                    next_seen[dst] = marker;
                    next.push(dst);
                }
            }
            if depth >= min_hops {
                for dst in &next {
                    if !result_seen[*dst] {
                        result_seen[*dst] = true;
                        reached.push(*dst);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }

        Ok((result_seen, reached, edge_visits))
    }
}

/// `reached` in ascending order. Sorting costs k log k for k reached, scanning
/// the bitmap costs the matrix dimension; take whichever is less (a sort is
/// ~16 comparisons an element at the sizes where they cross).
fn ascending_ordinals(seen: Vec<bool>, mut reached: Vec<usize>) -> Vec<usize> {
    if reached.len().saturating_mul(16) < seen.len() {
        reached.sort_unstable();
        return reached;
    }
    seen.into_iter()
        .enumerate()
        .filter_map(|(ordinal, reached)| reached.then_some(ordinal))
        .collect()
}

fn compact_empty_traversal() -> SparseTraversal {
    SparseTraversal {
        vertices: Vec::new(),
        edge_visits: 0,
        backend: SparseKernelBackend::CompactCsc,
    }
}

impl Drop for Matrix {
    fn drop(&mut self) {
        unsafe {
            let _ = GrB_Matrix_free(&mut self.0);
        }
    }
}

impl Drop for Vector {
    fn drop(&mut self) {
        unsafe {
            let _ = GrB_Vector_free(&mut self.0);
        }
    }
}

impl Drop for Descriptor {
    fn drop(&mut self) {
        unsafe {
            let _ = GrB_Descriptor_free(&mut self.0);
        }
    }
}

/// Narrows a configured kernel to one that has a compiled representation.
///
/// Kernel 1 has none, so a matrix compiled under `Adjacency` lands on the
/// compact CSC rung — its closest compiled peer. Callers that honour the
/// `Adjacency` setting skip compilation entirely, so this is only a guard.
fn compiled_kernel(requested: SparseKernelBackend) -> SparseKernelBackend {
    match requested {
        SparseKernelBackend::SuiteSparse => SparseKernelBackend::SuiteSparse,
        SparseKernelBackend::Adjacency | SparseKernelBackend::CompactCsc => {
            SparseKernelBackend::CompactCsc
        }
    }
}

fn compact_csc_query_bytes(one_orientation_bytes: usize) -> usize {
    #[cfg(feature = "opencypher")]
    {
        one_orientation_bytes.saturating_mul(2)
    }
    #[cfg(not(feature = "opencypher"))]
    {
        one_orientation_bytes
    }
}

impl CompiledGraphBlasMatrix {
    pub(crate) fn new(adjacency: &Adjacency, kernel: SparseKernelBackend) -> Result<Self> {
        let csc = graphblas_csc_from_adjacency(adjacency)?;
        Self::new_from_csc(&csc, kernel)
    }

    pub(crate) fn new_from_csc(csc: &GraphBlasCsc, kernel: SparseKernelBackend) -> Result<Self> {
        validate_csc(csc)?;
        let kernel = compiled_kernel(kernel);
        let canonical_out = CompiledCompactCscMatrix::from_csc(csc);
        if kernel == SparseKernelBackend::CompactCsc {
            return Ok(Self {
                canonical_out,
                #[cfg(feature = "opencypher")]
                canonical_in: OnceLock::new(),
                kernel,
                shared: None,
                count_scratch: Mutex::new(Vec::new()),
                edge_count: csc.indices.len(),
                // Reserve both orientations in cache accounting. The reverse
                // CSC is allocated lazily, but allowing it to appear outside
                // the cache budget would make an incoming-path workload break
                // the configured resident-memory bound.
                estimated_resident_bytes: compact_csc_query_bytes(compact_csc_resident_bytes(csc)),
            });
        }
        init()?;
        Ok(Self {
            canonical_out,
            #[cfg(feature = "opencypher")]
            canonical_in: OnceLock::new(),
            kernel,
            shared: Some(build_compiled_inner(csc)?),
            count_scratch: Mutex::new(Vec::new()),
            edge_count: csc.indices.len(),
            estimated_resident_bytes: native_graphblas_resident_bytes(csc)
                .saturating_add(compact_csc_query_bytes(compact_csc_resident_bytes(csc))),
        })
    }

    pub(crate) fn new_from_csc_owned(
        csc: GraphBlasCsc,
        kernel: SparseKernelBackend,
    ) -> Result<Self> {
        validate_csc(&csc)?;
        let kernel = compiled_kernel(kernel);
        if kernel == SparseKernelBackend::CompactCsc {
            let compact_bytes = compact_csc_resident_bytes(&csc);
            let canonical_out = CompiledCompactCscMatrix::from_owned_csc(csc);
            let edge_count = canonical_out.indices.len();
            return Ok(Self {
                canonical_out,
                #[cfg(feature = "opencypher")]
                canonical_in: OnceLock::new(),
                kernel,
                shared: None,
                count_scratch: Mutex::new(Vec::new()),
                edge_count,
                estimated_resident_bytes: compact_csc_query_bytes(compact_bytes),
            });
        }
        Self::new_from_csc(&csc, kernel)
    }

    pub(crate) fn new_from_compact_u32(
        vertices: Vec<VertexId>,
        pointers: Vec<u32>,
        indices: Vec<u32>,
        kernel: SparseKernelBackend,
    ) -> Result<Self> {
        validate_compact_u32_csc(&vertices, &pointers, &indices)?;
        let kernel = compiled_kernel(kernel);
        if kernel == SparseKernelBackend::CompactCsc {
            let one_orientation_bytes = vertices
                .capacity()
                .saturating_mul(std::mem::size_of::<VertexId>())
                .saturating_add(
                    pointers
                        .capacity()
                        .saturating_mul(std::mem::size_of::<u32>()),
                )
                .saturating_add(
                    indices
                        .capacity()
                        .saturating_mul(std::mem::size_of::<u32>()),
                );
            let canonical_out =
                CompiledCompactCscMatrix::from_u32_parts(vertices, pointers, indices);
            let edge_count = canonical_out.indices.len();
            return Ok(Self {
                canonical_out,
                #[cfg(feature = "opencypher")]
                canonical_in: OnceLock::new(),
                kernel,
                shared: None,
                count_scratch: Mutex::new(Vec::new()),
                edge_count,
                estimated_resident_bytes: compact_csc_query_bytes(one_orientation_bytes),
            });
        }
        let csc = GraphBlasCsc {
            vertices,
            pointers: pointers.into_iter().map(u64::from).collect(),
            indices: indices.into_iter().map(u64::from).collect(),
        };
        Self::new_from_csc_owned(csc, kernel)
    }

    /// The kernel this artifact was compiled for. Downstream code asks the
    /// artifact rather than re-reading configuration.
    pub(crate) fn kernel(&self) -> SparseKernelBackend {
        self.kernel
    }

    pub(crate) fn expand(
        &self,
        adjacency: &Adjacency,
        starts: &[VertexId],
        hops: u8,
    ) -> Result<SparseTraversal> {
        if self.kernel == SparseKernelBackend::CompactCsc {
            return self.canonical_out.expand(starts, hops);
        }
        expand_with_compiled(adjacency, starts, hops, self.shared()?)
    }

    pub(crate) fn estimated_resident_bytes(&self) -> usize {
        self.estimated_resident_bytes
    }

    pub(crate) fn contains_edge(&self, src: VertexId, dst: VertexId) -> bool {
        self.canonical_out.contains_edge(src, dst)
    }

    #[cfg(feature = "opencypher")]
    pub(crate) fn in_neighbors(&self, vertex: VertexId) -> Vec<VertexId> {
        self.canonical_in
            .get_or_init(|| self.canonical_out.transpose())
            .neighbors(vertex)
    }

    #[cfg(feature = "opencypher")]
    pub(crate) fn out_neighbors(&self, vertex: VertexId) -> Vec<VertexId> {
        self.canonical_out.neighbors(vertex)
    }

    /// Every edge, as `(src, dst)` in source order.
    #[cfg(feature = "opencypher")]
    pub(crate) fn out_edges(&self) -> impl Iterator<Item = (VertexId, VertexId)> + '_ {
        let csc = &self.canonical_out;
        (0..csc.vertices.len()).flat_map(move |ordinal| {
            csc.neighbor_range(ordinal)
                .map(move |index| (csc.vertices[ordinal], csc.vertices[csc.neighbor(index)]))
        })
    }

    #[cfg(feature = "opencypher")]
    pub(crate) fn in_degree(&self, vertex: VertexId) -> u64 {
        self.canonical_in
            .get_or_init(|| self.canonical_out.transpose())
            .vertex_degree(vertex)
    }

    #[cfg(feature = "opencypher")]
    pub(crate) fn out_degree(&self, vertex: VertexId) -> u64 {
        self.canonical_out.vertex_degree(vertex)
    }

    #[cfg(feature = "opencypher")]
    pub(crate) fn in_neighbors_intersecting(
        &self,
        vertex: VertexId,
        allowed: &BTreeSet<VertexId>,
    ) -> Vec<VertexId> {
        self.canonical_in
            .get_or_init(|| self.canonical_out.transpose())
            .neighbors_intersecting(vertex, allowed)
    }

    #[cfg(feature = "opencypher")]
    pub(crate) fn out_neighbors_intersecting(
        &self,
        vertex: VertexId,
        allowed: &BTreeSet<VertexId>,
    ) -> Vec<VertexId> {
        self.canonical_out.neighbors_intersecting(vertex, allowed)
    }

    /// `*0..` reaches every start at zero hops, edges of the type or not: a
    /// start outside the matrix (no edge of the type) has no ordinal, so the
    /// kernels, which walk ordinals, dropped it.
    pub(crate) fn expand_range(
        &self,
        adjacency: &Adjacency,
        starts: &[VertexId],
        min_hops: u8,
        max_hops: u8,
    ) -> Result<SparseTraversal> {
        let mut traversal = self.expand_range_in_matrix(adjacency, starts, min_hops, max_hops)?;
        if min_hops == 0 {
            traversal.vertices.extend_from_slice(starts);
            traversal.vertices.sort_unstable();
            traversal.vertices.dedup();
        }
        Ok(traversal)
    }

    fn expand_range_in_matrix(
        &self,
        adjacency: &Adjacency,
        starts: &[VertexId],
        min_hops: u8,
        max_hops: u8,
    ) -> Result<SparseTraversal> {
        if self.kernel == SparseKernelBackend::CompactCsc {
            return self.canonical_out.expand_range(starts, min_hops, max_hops);
        }
        expand_range_with_compiled(adjacency, starts, min_hops, max_hops, self.shared()?)
    }

    /// `expand_range`'s count: zero hops count the starts outside the matrix.
    #[cfg(feature = "opencypher")]
    pub(crate) fn expand_range_count(
        &self,
        adjacency: &Adjacency,
        starts: &[VertexId],
        min_hops: u8,
        max_hops: u8,
    ) -> Result<SparseTraversalCount> {
        let mut counted =
            self.expand_range_count_in_matrix(adjacency, starts, min_hops, max_hops)?;
        if min_hops == 0 {
            let outside: BTreeSet<VertexId> = starts
                .iter()
                .copied()
                .filter(|start| self.canonical_out.ordinal(*start).is_none())
                .collect();
            counted.vertices += outside.len() as u64;
        }
        Ok(counted)
    }

    #[cfg(feature = "opencypher")]
    fn expand_range_count_in_matrix(
        &self,
        _adjacency: &Adjacency,
        starts: &[VertexId],
        min_hops: u8,
        max_hops: u8,
    ) -> Result<SparseTraversalCount> {
        if self.kernel == SparseKernelBackend::CompactCsc {
            return self
                .canonical_out
                .expand_range_count(starts, min_hops, max_hops);
        }
        let shared = self.shared()?;
        if min_hops != max_hops {
            return range_count_with_compiled(starts, min_hops, max_hops, shared);
        }
        // A pooled scratch, or a new one when every pooled one is in use.
        let pooled = self
            .count_scratch
            .lock()
            .map_err(|_| graphblas_scratch_lock_error())?
            .pop();
        let mut scratch = match pooled {
            Some(scratch) => scratch,
            None => new_count_scratch(shared.ordinal_map.len())?,
        };
        let counted = exact_hop_count_with_compiled(starts, max_hops, shared, &mut scratch);
        // Returned even after an error: every count resets it before use.
        self.count_scratch
            .lock()
            .map_err(|_| graphblas_scratch_lock_error())?
            .push(scratch);
        counted
    }

    #[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
    pub(crate) fn prefer_inline_count(&self, max_hops: u8) -> bool {
        const DEFAULT_INLINE_WORK_EDGES: usize = 50_000;
        let threshold = *INLINE_WORK_EDGES.get_or_init(|| {
            std::env::var("GRAPHBLAS_INLINE_WORK_EDGES")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(DEFAULT_INLINE_WORK_EDGES)
        });
        self.edge_count.saturating_mul(usize::from(max_hops)) <= threshold
    }

    fn shared(&self) -> Result<&CompiledGraphBlasMatrixInner> {
        self.shared
            .as_ref()
            .ok_or_else(|| GraphError::SparseKernel {
                backend: "SuiteSparseGraphBlas",
                reason: "compiled matrix has no SuiteSparse form".to_string(),
            })
    }
}

#[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
fn graphblas_scratch_lock_error() -> GraphError {
    GraphError::SparseKernel {
        backend: "SuiteSparseGraphBlas",
        reason: "compiled matrix scratch pool lock was poisoned".to_string(),
    }
}

fn compact_csc_resident_bytes(csc: &GraphBlasCsc) -> usize {
    let pointer_bytes = if csc
        .pointers
        .iter()
        .all(|value| u32::try_from(*value).is_ok())
    {
        std::mem::size_of::<u32>()
    } else {
        std::mem::size_of::<u64>()
    };
    let index_bytes = if csc
        .indices
        .iter()
        .all(|value| u32::try_from(*value).is_ok())
    {
        std::mem::size_of::<u32>()
    } else {
        std::mem::size_of::<u64>()
    };
    csc.vertices
        .len()
        .saturating_mul(std::mem::size_of::<VertexId>())
        .saturating_add(csc.pointers.len().saturating_mul(pointer_bytes))
        .saturating_add(csc.indices.len().saturating_mul(index_bytes))
}

fn native_graphblas_resident_bytes(csc: &GraphBlasCsc) -> usize {
    let one_copy = csc
        .vertices
        .len()
        .saturating_mul(std::mem::size_of::<VertexId>().saturating_mul(2))
        .saturating_add(
            csc.pointers
                .len()
                .saturating_mul(std::mem::size_of::<u64>()),
        )
        .saturating_add(
            csc.indices
                .len()
                .saturating_mul(std::mem::size_of::<u64>() + std::mem::size_of::<bool>()),
        );
    one_copy.saturating_mul(2)
}

pub(super) fn expand(
    adjacency: &Adjacency,
    starts: &[VertexId],
    hops: u8,
) -> Result<SparseTraversal> {
    init()?;

    let csc = graphblas_csc_from_adjacency(adjacency)?;
    let compiled = build_compiled_inner(&csc)?;
    expand_with_compiled(adjacency, starts, hops, &compiled)
}

#[cfg(test)]
pub(super) fn expand_range(
    adjacency: &Adjacency,
    starts: &[VertexId],
    min_hops: u8,
    max_hops: u8,
) -> Result<SparseTraversal> {
    init()?;

    let csc = graphblas_csc_from_adjacency(adjacency)?;
    let compiled = build_compiled_inner(&csc)?;
    expand_range_with_compiled(adjacency, starts, min_hops, max_hops, &compiled)
}

fn build_compiled_inner(csc: &GraphBlasCsc) -> Result<CompiledGraphBlasMatrixInner> {
    let _lease = ThreadLease::new(u64::MAX)?;
    let ordinal_map = OrdinalMap::from_vertices(&csc.vertices)?;
    let matrix = if ordinal_map.is_empty() {
        None
    } else {
        Some(build_transposed_matrix(csc)?)
    };
    let degree_vector = if ordinal_map.is_empty() {
        None
    } else {
        Some(build_degree_vector(csc)?)
    };
    Ok(CompiledGraphBlasMatrixInner {
        matrix,
        degree_vector,
        ordinal_map,
    })
}

#[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
fn new_count_scratch(dimension: GrBIndex) -> Result<GraphBlasCountScratch> {
    Ok(GraphBlasCountScratch {
        frontier: vector_from_ordinals(dimension, &[])?,
        next: vector_from_ordinals(dimension, &[])?,
        degree: uint64_vector(dimension)?,
    })
}

fn expand_with_compiled(
    _adjacency: &Adjacency,
    starts: &[VertexId],
    hops: u8,
    compiled: &CompiledGraphBlasMatrixInner,
) -> Result<SparseTraversal> {
    let Some(matrix) = compiled.matrix.as_ref() else {
        return Ok(empty_traversal());
    };
    let Some(degree_vector) = compiled.degree_vector.as_ref() else {
        return Ok(empty_traversal());
    };
    if compiled.ordinal_map.is_empty() || hops == 0 || starts.is_empty() {
        return Ok(empty_traversal());
    }

    let dimension = compiled.ordinal_map.len() as usize;
    let mut is_start = vec![false; dimension];
    let mut start_ordinals = Vec::with_capacity(starts.len());
    for start in starts {
        if let Some(ordinal) = compiled.ordinal_map.try_ordinal(*start) {
            let idx = ordinal as usize;
            if !is_start[idx] {
                is_start[idx] = true;
                start_ordinals.push(ordinal);
            }
        }
    }
    if start_ordinals.is_empty() {
        return Ok(empty_traversal());
    }

    let mut seen = vector_from_ordinals(compiled.ordinal_map.len(), &start_ordinals)?;
    let mut frontier = vector_from_ordinals(compiled.ordinal_map.len(), &start_ordinals)?;
    let mut degree_scratch = uint64_vector(compiled.ordinal_map.len())?;
    let mut edge_visits = 0_u64;

    for hop in 0..hops {
        let (lease, visits) = hop_lease(hop == 0, degree_vector, &frontier, &mut degree_scratch)?;
        edge_visits += visits;
        let next = masked_multiply(
            matrix,
            &frontier,
            &seen,
            compiled.ordinal_map.len(),
            lease.descriptor(Mask::StructureComplement),
        )?;
        let next_count = vector_nvals(&next)?;
        if next_count == 0 {
            break;
        }
        union_into(&mut seen, &next, lease.descriptor(Mask::None))?;
        frontier = next;
    }

    let seen_ordinals = {
        let _lease = ThreadLease::new(vector_nvals(&seen)?)?;
        extract_ordinals(&seen)?
    };
    let mut vertices = Vec::with_capacity(seen_ordinals.len().saturating_sub(starts.len()));
    for ordinal in seen_ordinals {
        let idx = ordinal as usize;
        if idx < is_start.len() && !is_start[idx] {
            vertices.push(compiled.ordinal_map.vertex(ordinal)?);
        }
    }
    vertices.sort_unstable();
    Ok(SparseTraversal {
        vertices,
        edge_visits,
        backend: SparseKernelBackend::SuiteSparse,
    })
}

fn expand_range_with_compiled(
    _adjacency: &Adjacency,
    starts: &[VertexId],
    min_hops: u8,
    max_hops: u8,
    compiled: &CompiledGraphBlasMatrixInner,
) -> Result<SparseTraversal> {
    let range = range_result_vector(starts, min_hops, max_hops, compiled)?;
    let Some(result) = range.result.as_ref() else {
        return Ok(empty_traversal());
    };
    let ordinals = {
        let _lease = ThreadLease::new(vector_nvals(result)?)?;
        extract_ordinals(result)?
    };
    let mut vertices = Vec::with_capacity(ordinals.len());
    for ordinal in ordinals {
        vertices.push(compiled.ordinal_map.vertex(ordinal)?);
    }
    vertices.sort_unstable();
    Ok(SparseTraversal {
        vertices,
        edge_visits: range.edge_visits,
        backend: SparseKernelBackend::SuiteSparse,
    })
}

#[cfg(feature = "opencypher")]
fn range_count_with_compiled(
    starts: &[VertexId],
    min_hops: u8,
    max_hops: u8,
    compiled: &CompiledGraphBlasMatrixInner,
) -> Result<SparseTraversalCount> {
    let range = range_result_vector(starts, min_hops, max_hops, compiled)?;
    let Some(result) = range.result.as_ref() else {
        return Ok(SparseTraversalCount {
            vertices: 0,
            edge_visits: range.edge_visits,
            backend: SparseKernelBackend::SuiteSparse,
        });
    };
    Ok(SparseTraversalCount {
        vertices: vector_nvals(result)?,
        edge_visits: range.edge_visits,
        backend: SparseKernelBackend::SuiteSparse,
    })
}

#[cfg(feature = "opencypher")]
fn exact_hop_count_with_compiled(
    starts: &[VertexId],
    hops: u8,
    compiled: &CompiledGraphBlasMatrixInner,
    scratch: &mut GraphBlasCountScratch,
) -> Result<SparseTraversalCount> {
    let Some(matrix) = compiled.matrix.as_ref() else {
        return Ok(SparseTraversalCount {
            vertices: 0,
            edge_visits: 0,
            backend: SparseKernelBackend::SuiteSparse,
        });
    };
    let Some(degree_vector) = compiled.degree_vector.as_ref() else {
        return Ok(SparseTraversalCount {
            vertices: 0,
            edge_visits: 0,
            backend: SparseKernelBackend::SuiteSparse,
        });
    };
    if starts.is_empty() || compiled.ordinal_map.is_empty() {
        return Ok(SparseTraversalCount {
            vertices: 0,
            edge_visits: 0,
            backend: SparseKernelBackend::SuiteSparse,
        });
    }

    let mut start_ordinals = Vec::with_capacity(starts.len());
    for start in starts {
        if let Some(ordinal) = compiled.ordinal_map.try_ordinal(*start) {
            start_ordinals.push(ordinal);
        }
    }
    start_ordinals.sort_unstable();
    start_ordinals.dedup();
    if start_ordinals.is_empty() {
        return Ok(SparseTraversalCount {
            vertices: 0,
            edge_visits: 0,
            backend: SparseKernelBackend::SuiteSparse,
        });
    }

    reset_bool_vector(&mut scratch.frontier, &start_ordinals)?;
    clear_vector(&mut scratch.next)?;
    if hops == 0 {
        return Ok(SparseTraversalCount {
            vertices: start_ordinals.len() as u64,
            edge_visits: 0,
            backend: SparseKernelBackend::SuiteSparse,
        });
    }

    let mut edge_visits = 0_u64;
    for hop in 0..hops {
        let (lease, visits) = hop_lease(
            hop == 0,
            degree_vector,
            &scratch.frontier,
            &mut scratch.degree,
        )?;
        edge_visits = edge_visits.saturating_add(visits);
        multiply_into(
            matrix,
            &scratch.frontier,
            &mut scratch.next,
            lease.descriptor(Mask::None),
        )?;
        let next_count = vector_nvals(&scratch.next)?;
        std::mem::swap(&mut scratch.frontier, &mut scratch.next);
        if next_count == 0 {
            return Ok(SparseTraversalCount {
                vertices: 0,
                edge_visits,
                backend: SparseKernelBackend::SuiteSparse,
            });
        }
    }

    Ok(SparseTraversalCount {
        vertices: vector_nvals(&scratch.frontier)?,
        edge_visits,
        backend: SparseKernelBackend::SuiteSparse,
    })
}

struct RangeVector {
    result: Option<Vector>,
    edge_visits: u64,
}

fn range_result_vector(
    starts: &[VertexId],
    min_hops: u8,
    max_hops: u8,
    compiled: &CompiledGraphBlasMatrixInner,
) -> Result<RangeVector> {
    let Some(matrix) = compiled.matrix.as_ref() else {
        return Ok(empty_range_vector());
    };
    let Some(degree_vector) = compiled.degree_vector.as_ref() else {
        return Ok(empty_range_vector());
    };
    if min_hops > max_hops || compiled.ordinal_map.is_empty() || starts.is_empty() {
        return Ok(empty_range_vector());
    }

    let mut start_ordinals = Vec::with_capacity(starts.len());
    let mut seen_start = vec![false; compiled.ordinal_map.len() as usize];
    for start in starts {
        if let Some(ordinal) = compiled.ordinal_map.try_ordinal(*start) {
            let idx = ordinal as usize;
            if !seen_start[idx] {
                seen_start[idx] = true;
                start_ordinals.push(ordinal);
            }
        }
    }
    if start_ordinals.is_empty() {
        return Ok(empty_range_vector());
    }

    let dimension = compiled.ordinal_map.len();
    let mut frontier = vector_from_ordinals(dimension, &start_ordinals)?;
    let mut result = if min_hops == 0 {
        vector_from_ordinals(dimension, &start_ordinals)?
    } else {
        vector_from_ordinals(dimension, &[])?
    };
    let mut degree_scratch = uint64_vector(dimension)?;
    let mut edge_visits = 0_u64;

    for depth in 1..=max_hops {
        let (lease, visits) = hop_lease(depth == 1, degree_vector, &frontier, &mut degree_scratch)?;
        edge_visits = edge_visits.saturating_add(visits);
        let next = multiply(matrix, &frontier, dimension, lease.descriptor(Mask::None))?;
        let next_count = vector_nvals(&next)?;
        if depth >= min_hops {
            union_into(&mut result, &next, lease.descriptor(Mask::None))?;
        }
        if next_count == 0 {
            break;
        }
        frontier = next;
    }

    Ok(RangeVector {
        result: Some(result),
        edge_visits,
    })
}

fn empty_range_vector() -> RangeVector {
    RangeVector {
        result: None,
        edge_visits: 0,
    }
}

fn empty_traversal() -> SparseTraversal {
    SparseTraversal {
        vertices: Vec::new(),
        edge_visits: 0,
        backend: SparseKernelBackend::SuiteSparse,
    }
}

// ---------------------------------------------------------------------------
// Thread budget
// ---------------------------------------------------------------------------
//
// GraphBLAS runs one call on an OpenMP team of up to `nthreads` threads, and by
// default `nthreads` is the core count. HydraDB calls it from many user threads
// at once, one per concurrent traversal, so N traversals started N full teams:
// 32 traversals on 10 cores ran ~115 threads spinning in OpenMP barriers. A
// fixed split (threads per call × calls at once = cores) cures that but trades
// one case for the other: with 1 thread per call a lone 20-hop query took 21.7
// ms instead of 14.2, with 10 per call 32 workers got 205 q/s instead of 307.
// No fixed value won both (docs/plans/2026-10-05-graphblas-thread-budget.md).
//
// So threads are leased per GraphBLAS step, one hop of a traversal, from a
// process-wide budget of one per core. A step takes its fair share of the
// budget (total ÷ steps running), capped by what is free and by a per-call
// ceiling, and never less than one, so it never waits. Alone, a query gets the
// whole budget; under load every step falls to one thread, which is the
// calling thread itself, and no team is started at all. Leasing per hop rather
// than per query lets the split follow load as queries come and go: the
// elasticity argument of morsel-driven parallelism (Leis et al., SIGMOD 2014).
//
// A lease is applied through whichever per-call control the linked library
// has: a `GxB_Context` engaged on the calling thread (v8 and later; Homebrew
// ships v10), or a descriptor's thread count (v7; Ubuntu 24.04 ships 7.4),
// which v9 stopped accepting. v7 has no context API, so it is looked up at run
// time instead of being linked.

const GRB_MASK_FIELD: c_int = 1;
const GRB_STRUCTURE: c_int = 4;
const GRB_COMP_STRUCTURE: c_int = 6;

unsafe extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
}

#[cfg(target_vendor = "apple")]
const RTLD_DEFAULT: *mut c_void = (usize::MAX - 1) as *mut c_void;
#[cfg(not(target_vendor = "apple"))]
const RTLD_DEFAULT: *mut c_void = null_mut();

fn symbol(name: &std::ffi::CStr) -> Option<*mut c_void> {
    let address = unsafe { dlsym(RTLD_DEFAULT, name.as_ptr()) };
    (!address.is_null()).then_some(address)
}

type ContextNewFn = unsafe extern "C" fn(*mut *mut c_void) -> GrBInfo;
type ContextSetInt32Fn = unsafe extern "C" fn(*mut c_void, c_int, i32) -> GrBInfo;
type ContextFn = unsafe extern "C" fn(*mut c_void) -> GrBInfo;
type SetBlocktimeFn = unsafe extern "C" fn(c_int);

/// The mask shapes the kernels pass to GraphBLAS.
#[derive(Clone, Copy)]
enum Mask {
    None = 0,
    Structure = 1,
    StructureComplement = 2,
}

/// How a lease's thread count reaches GraphBLAS.
enum Threading {
    /// `contexts[t - 1]` has `nthreads = t`; a lease engages it on its thread.
    Context {
        contexts: Vec<*mut c_void>,
        engage: ContextFn,
        disengage: ContextFn,
    },
    /// `descriptors[t - 1][mask]` carries `nthreads = t`. The global count is
    /// one, so any call made without a descriptor stays on its own thread.
    Descriptor { descriptors: Vec<[Descriptor; 3]> },
    /// Neither control exists: the global count is one and every call runs on
    /// its calling thread.
    SingleThreaded,
}

// SAFETY: built once in `init`, never mutated afterwards. Contexts and
// descriptors are only read by GraphBLAS calls; engaging a context stores its
// pointer in the calling thread's private slot and does not modify it.
unsafe impl Send for Threading {}
unsafe impl Sync for Threading {}

struct ThreadBudget {
    /// `steps << 32 | threads`: steps holding a lease, and threads leased.
    /// `threads` may exceed `total` by the one-thread leases handed out while
    /// the budget is spent; those run on their calling thread, which exists
    /// whether or not the step does.
    state: std::sync::atomic::AtomicU64,
    total: usize,
    per_call: usize,
    /// The smallest team worth starting. A share below it runs on one thread:
    /// a 2-thread team cost about what it saved (a lone 20-hop query took 19.5
    /// ms on 2 threads, 21.7 on 1, 14.3 on 4), and under load several small
    /// teams lost to one thread per hop by up to 1.8×.
    min_team: usize,
    /// Work (edges visited, entries read) worth one more thread from a cold
    /// start; see `hop_lease`.
    work_per_thread: u64,
}

impl ThreadBudget {
    fn new(total: usize, per_call: usize, min_team: usize, work_per_thread: u64) -> Self {
        let per_call = per_call.max(1);
        Self {
            state: std::sync::atomic::AtomicU64::new(0),
            total: total.max(1),
            per_call,
            min_team: min_team.clamp(1, per_call),
            work_per_thread: work_per_thread.max(1),
        }
    }

    /// Threads for one step of `work`: its fair share, within what is free,
    /// the per-call ceiling and what the work can use, or one when that share
    /// is below the smallest team.
    fn reserve(&self, work: u64) -> usize {
        let useful = usize::try_from(work.div_ceil(self.work_per_thread)).unwrap_or(usize::MAX);
        use std::sync::atomic::Ordering;
        let mut state = self.state.load(Ordering::Relaxed);
        loop {
            let steps = (state >> 32) as usize;
            let threads = (state & 0xffff_ffff) as usize;
            let free = self.total.saturating_sub(threads);
            let fair = self.total.div_ceil(steps + 1);
            let share = free.min(fair).min(self.per_call).min(useful);
            let grant = if share >= self.min_team { share } else { 1 };
            let next = state + (1 << 32) + grant as u64;
            match self
                .state
                .compare_exchange_weak(state, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return grant,
                Err(current) => state = current,
            }
        }
    }

    fn release(&self, grant: usize) {
        self.state.fetch_sub(
            (1 << 32) + grant as u64,
            std::sync::atomic::Ordering::AcqRel,
        );
    }

    #[cfg(test)]
    fn leased(&self) -> (usize, usize) {
        let state = self.state.load(std::sync::atomic::Ordering::Relaxed);
        ((state >> 32) as usize, (state & 0xffff_ffff) as usize)
    }
}

struct ThreadControl {
    budget: ThreadBudget,
    threading: Threading,
    /// LLVM libomp's `kmp_set_blocktime`, absent from GNU libgomp. libomp
    /// keeps a finished team spinning for 200 ms by default; across many
    /// calling threads those spinners took the cores the budget had just freed.
    set_blocktime: Option<(SetBlocktimeFn, c_int)>,
}

static THREAD_CONTROL: OnceLock<ThreadControl> = OnceLock::new();

thread_local! {
    /// Threads of the lease this thread holds, zero when it holds none.
    static LEASED_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BLOCKTIME_SET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Threads one GraphBLAS step of `work` may use, held until dropped. A lease
/// taken while this thread already holds one reuses it rather than leasing again.
struct ThreadLease {
    threads: usize,
    owned: bool,
}

impl ThreadLease {
    fn new(work: u64) -> Result<Self> {
        init()?;
        let control = thread_control()?;
        let outer = LEASED_HERE.with(std::cell::Cell::get);
        if outer > 0 {
            return Ok(Self {
                threads: outer,
                owned: false,
            });
        }
        let threads = control.budget.reserve(work);
        if let Threading::Context {
            contexts, engage, ..
        } = &control.threading
        {
            let info = unsafe { engage(contexts[threads - 1]) };
            if info != GRB_SUCCESS {
                control.budget.release(threads);
                return Err(graphblas_error(info, "GxB_Context_engage"));
            }
        }
        if threads > 1 {
            if let Some((set_blocktime, milliseconds)) = control.set_blocktime {
                if !BLOCKTIME_SET.with(std::cell::Cell::get) {
                    unsafe { set_blocktime(milliseconds) };
                    BLOCKTIME_SET.with(|set| set.set(true));
                }
            }
        }
        LEASED_HERE.with(|leased| leased.set(threads));
        Ok(Self {
            threads,
            owned: true,
        })
    }

    /// The descriptor for `mask` that carries this lease's thread count.
    fn descriptor(&self, mask: Mask) -> GrBDescriptor {
        match thread_control().map(|control| &control.threading) {
            Ok(Threading::Descriptor { descriptors }) => {
                descriptors[self.threads - 1][mask as usize].0
            }
            _ => match mask {
                Mask::None => null_mut(),
                Mask::Structure => unsafe { GrB_DESC_S },
                Mask::StructureComplement => unsafe { GrB_DESC_SC },
            },
        }
    }
}

impl Drop for ThreadLease {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }
        LEASED_HERE.with(|leased| leased.set(0));
        if let Ok(control) = thread_control() {
            if let Threading::Context {
                disengage,
                contexts,
                ..
            } = &control.threading
            {
                unsafe {
                    let _ = disengage(contexts[self.threads - 1]);
                }
            }
            control.budget.release(self.threads);
        }
    }
}

fn thread_control() -> Result<&'static ThreadControl> {
    THREAD_CONTROL
        .get()
        .ok_or_else(|| GraphError::SparseKernel {
            backend: "SuiteSparseGraphBlas",
            reason: "GraphBLAS thread control used before init".to_string(),
        })
}

fn graphblas_error(info: GrBInfo, operation: &str) -> GraphError {
    GraphError::SparseKernel {
        backend: "SuiteSparseGraphBlas",
        reason: format!("{operation} returned GraphBLAS status {info}"),
    }
}

fn env_threads(names: &[&str]) -> Option<usize> {
    names
        .iter()
        .find_map(|name| std::env::var(name).ok())
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|threads| *threads > 0)
}

/// Sets a thread-count field, trying the v9+ number and then the older one:
/// each library rejects the other's with GrB_INVALID_VALUE.
unsafe fn set_nthreads(set: impl Fn(c_int) -> GrBInfo) -> GrBInfo {
    let info = set(GXB_NTHREADS);
    if info == GRB_INVALID_VALUE {
        set(GXB_NTHREADS_LEGACY)
    } else {
        info
    }
}

unsafe fn context_threading(per_call: usize) -> Option<Threading> {
    let new: ContextNewFn = std::mem::transmute(symbol(c"GxB_Context_new")?);
    let set: ContextSetInt32Fn = std::mem::transmute(symbol(c"GxB_Context_set_INT32")?);
    let engage: ContextFn = std::mem::transmute(symbol(c"GxB_Context_engage")?);
    let disengage: ContextFn = std::mem::transmute(symbol(c"GxB_Context_disengage")?);
    let mut contexts = Vec::with_capacity(per_call);
    for threads in 1..=per_call {
        let mut context = null_mut();
        if new(&mut context) != GRB_SUCCESS {
            return None;
        }
        if set_nthreads(|field| set(context, field, threads as i32)) != GRB_SUCCESS {
            return None;
        }
        contexts.push(context);
    }
    Some(Threading::Context {
        contexts,
        engage,
        disengage,
    })
}

unsafe fn descriptor_threading(per_call: usize) -> Option<Threading> {
    let mut descriptors = Vec::with_capacity(per_call);
    for threads in 1..=per_call {
        let mut shapes: [Option<Descriptor>; 3] = [None, None, None];
        for (slot, mask) in [(0, 0), (1, GRB_STRUCTURE), (2, GRB_COMP_STRUCTURE)] {
            let mut raw = null_mut();
            if GrB_Descriptor_new(&mut raw) != GRB_SUCCESS {
                return None;
            }
            let descriptor = Descriptor(raw);
            if mask != 0 && GrB_Descriptor_set(descriptor.0, GRB_MASK_FIELD, mask) != GRB_SUCCESS {
                return None;
            }
            if set_nthreads(|field| GxB_Desc_set_INT32(descriptor.0, field, threads as i32))
                != GRB_SUCCESS
            {
                return None;
            }
            shapes[slot] = Some(descriptor);
        }
        let [plain, structure, complement] = shapes;
        descriptors.push([plain?, structure?, complement?]);
    }
    Some(Threading::Descriptor { descriptors })
}

fn init() -> Result<()> {
    match INIT.get_or_init(|| unsafe {
        let info = GrB_init(GRB_BLOCKING);
        if info != GRB_SUCCESS {
            return Err(format!("GrB_init returned GraphBLAS status {info}"));
        }
        // Never compile a kernel inside a query. A runtime JIT compile charges
        // the first call of each new kernel with the compiler's latency, and
        // where the compiler is missing (runtime images, or a toolchain path
        // baked into the library that this host lacks) that call fails with
        // GxB_JIT_ERROR (-7001) before GraphBLAS falls back to its generic
        // kernel. LOAD still runs kernels already compiled into the cache.
        // GRAPHBLAS_JIT=on restores compiling, =off stops loading too. A
        // library without the JIT rejects the option, which is the same thing.
        let jit = match std::env::var("GRAPHBLAS_JIT").as_deref() {
            Ok("on") => GXB_JIT_ON,
            Ok("off") => GXB_JIT_OFF,
            _ => GXB_JIT_LOAD,
        };
        let _ = GxB_Global_Option_set_INT32(GXB_JIT_C_CONTROL, jit);
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let total = env_threads(&["GRAPHBLAS_THREAD_BUDGET"]).unwrap_or(cores);
        // The ceiling for one call. `GRAPHBLAS_NTHREADS` used to set the
        // global count, which with concurrent callers meant the same thing.
        let per_call = env_threads(&["GRAPHBLAS_NTHREADS", "GRAPHBLAS_EXACT_COUNT_THREADS"])
            .unwrap_or(total)
            .min(total)
            .max(1);
        let min_team = env_threads(&["GRAPHBLAS_MIN_TEAM"]).unwrap_or(4);
        // 4k a thread puts a 1-hop's ~10k edges below the smallest team.
        let work_per_thread = env_threads(&["GRAPHBLAS_WORK_PER_THREAD"]).unwrap_or(4_096) as u64;
        let threading = match context_threading(per_call) {
            Some(threading) => threading,
            None => {
                // Calls without a descriptor run single-threaded in both of
                // the remaining modes; descriptors carry the lease otherwise.
                let info = set_nthreads(|field| GxB_Global_Option_set_INT32(field, 1));
                if info != GRB_SUCCESS {
                    return Err(format!(
                        "GxB_Global_Option_set_INT32(GxB_NTHREADS) returned GraphBLAS status {info}"
                    ));
                }
                descriptor_threading(per_call).unwrap_or(Threading::SingleThreaded)
            }
        };
        let per_call = match threading {
            Threading::SingleThreaded => 1,
            _ => per_call,
        };
        // An explicit KMP_BLOCKTIME is the operator's choice and is left alone.
        let set_blocktime = if std::env::var_os("KMP_BLOCKTIME").is_some() {
            None
        } else {
            symbol(c"kmp_set_blocktime").map(|address| {
                // Zero is valid here: sleep as soon as a team finishes.
                let milliseconds = std::env::var("GRAPHBLAS_OMP_BLOCKTIME_MS")
                    .ok()
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(1);
                (
                    std::mem::transmute::<*mut c_void, SetBlocktimeFn>(address),
                    milliseconds.min(c_int::MAX as usize) as c_int,
                )
            })
        };
        tracing::info!(
            threading = match threading {
                Threading::Context { .. } => "context",
                Threading::Descriptor { .. } => "descriptor",
                Threading::SingleThreaded => "single-threaded",
            },
            budget = total,
            per_call,
            min_team,
            work_per_thread,
            blocktime_ms = set_blocktime.map(|(_, milliseconds)| milliseconds),
            "GraphBLAS thread budget"
        );
        let _ = THREAD_CONTROL.set(ThreadControl {
            budget: ThreadBudget::new(total, per_call, min_team, work_per_thread),
            threading,
            set_blocktime,
        });
        Ok(())
    }) {
        Ok(()) => Ok(()),
        Err(reason) => Err(GraphError::SparseKernel {
            backend: "SuiteSparseGraphBlas",
            reason: reason.clone(),
        }),
    }
}

/// The legacy `GRAPH_COMPILED_KERNEL` switch, retained as a fallback default.
///
/// Compilation no longer consults it — constructors take the kernel explicitly.
/// It is read once, by `super::env_default_kernel`, and only when the policy
/// has been left at its default, so benchmark scripts keep working.
pub(crate) fn legacy_compiled_kernel() -> SparseKernelBackend {
    match std::env::var("GRAPH_COMPILED_KERNEL")
        .map(|value| value.trim().to_ascii_lowercase())
        .as_deref()
    {
        Ok("suitesparse" | "graphblas") => SparseKernelBackend::SuiteSparse,
        _ => SparseKernelBackend::CompactCsc,
    }
}

fn build_transposed_matrix(csc: &GraphBlasCsc) -> Result<Matrix> {
    let dimension = csc.vertices.len() as GrBIndex;
    let edge_count = csc.indices.len();
    let values = vec![true; edge_count];
    let mut raw = null_mut();
    if edge_count > 0 {
        unsafe {
            check(
                GrB_Matrix_import_BOOL(
                    &mut raw,
                    GrB_BOOL,
                    dimension,
                    dimension,
                    csc.pointers.as_ptr(),
                    csc.indices.as_ptr(),
                    values.as_ptr(),
                    csc.pointers.len() as GrBIndex,
                    csc.indices.len() as GrBIndex,
                    values.len() as GrBIndex,
                    GRB_CSC_FORMAT,
                ),
                "GrB_Matrix_import_BOOL",
            )?;
            let matrix = Matrix(raw);
            check(
                GrB_Matrix_wait(matrix.0, GRB_MATERIALIZE),
                "GrB_Matrix_wait",
            )?;
            return Ok(matrix);
        }
    }
    unsafe {
        check(
            GrB_Matrix_new(&mut raw, GrB_BOOL, dimension, dimension),
            "GrB_Matrix_new",
        )?;
    }
    Ok(Matrix(raw))
}

fn build_degree_vector(csc: &GraphBlasCsc) -> Result<Vector> {
    let dimension = csc.vertices.len() as GrBIndex;
    let mut raw = null_mut();
    unsafe {
        check(
            GrB_Vector_new(&mut raw, GrB_UINT64, dimension),
            "GrB_Vector_new",
        )?;
    }
    let vector = Vector(raw);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for ordinal in 0..csc.vertices.len() {
        let degree = csc.pointers[ordinal + 1] - csc.pointers[ordinal];
        if degree == 0 {
            continue;
        }
        indices.push(ordinal as GrBIndex);
        values.push(degree);
    }
    if !indices.is_empty() {
        unsafe {
            check(
                GrB_Vector_build_UINT64(
                    vector.0,
                    indices.as_ptr(),
                    values.as_ptr(),
                    indices.len() as GrBIndex,
                    GrB_PLUS_UINT64,
                ),
                "GrB_Vector_build_UINT64",
            )?;
            check(
                GrB_Vector_wait(vector.0, GRB_MATERIALIZE),
                "GrB_Vector_wait",
            )?;
        }
    }
    Ok(vector)
}

fn vector_from_ordinals(dimension: GrBIndex, ordinals: &[GrBIndex]) -> Result<Vector> {
    let mut raw = null_mut();
    unsafe {
        check(
            GrB_Vector_new(&mut raw, GrB_BOOL, dimension),
            "GrB_Vector_new",
        )?;
    }
    let vector = Vector(raw);
    if ordinals.is_empty() {
        return Ok(vector);
    }
    let values = vec![true; ordinals.len()];
    unsafe {
        check(
            GrB_Vector_build_BOOL(
                vector.0,
                ordinals.as_ptr(),
                values.as_ptr(),
                ordinals.len() as GrBIndex,
                GrB_LOR,
            ),
            "GrB_Vector_build_BOOL",
        )?;
    }
    Ok(vector)
}

#[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
fn clear_vector(vector: &mut Vector) -> Result<()> {
    unsafe {
        check(GrB_Vector_clear(vector.0), "GrB_Vector_clear")?;
    }
    Ok(())
}

#[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
fn reset_bool_vector(vector: &mut Vector, ordinals: &[GrBIndex]) -> Result<()> {
    clear_vector(vector)?;
    if ordinals.is_empty() {
        return Ok(());
    }
    let values = vec![true; ordinals.len()];
    unsafe {
        check(
            GrB_Vector_build_BOOL(
                vector.0,
                ordinals.as_ptr(),
                values.as_ptr(),
                ordinals.len() as GrBIndex,
                GrB_LOR,
            ),
            "GrB_Vector_build_BOOL",
        )?;
    }
    Ok(())
}

fn uint64_vector(dimension: GrBIndex) -> Result<Vector> {
    let mut raw = null_mut();
    unsafe {
        check(
            GrB_Vector_new(&mut raw, GrB_UINT64, dimension),
            "GrB_Vector_new",
        )?;
    }
    Ok(Vector(raw))
}

/// `seen`-masked product; `descriptor` must use the mask's structural
/// complement. The output is owned before `GrB_mxv` runs, so a failed multiply
/// frees it instead of leaking it.
fn masked_multiply(
    matrix: &Matrix,
    input: &Vector,
    seen: &Vector,
    dimension: GrBIndex,
    descriptor: GrBDescriptor,
) -> Result<Vector> {
    let output = uninitialised_bool_vector(dimension)?;
    unsafe {
        check(
            GrB_mxv(
                output.0,
                seen.0,
                null_mut(),
                GrB_LOR_LAND_SEMIRING_BOOL,
                matrix.0,
                input.0,
                descriptor,
            ),
            "GrB_mxv",
        )?;
    }
    Ok(output)
}

fn multiply(
    matrix: &Matrix,
    input: &Vector,
    dimension: GrBIndex,
    descriptor: GrBDescriptor,
) -> Result<Vector> {
    let output = uninitialised_bool_vector(dimension)?;
    unsafe {
        check(
            GrB_mxv(
                output.0,
                null_mut(),
                null_mut(),
                GrB_LOR_LAND_SEMIRING_BOOL,
                matrix.0,
                input.0,
                descriptor,
            ),
            "GrB_mxv",
        )?;
    }
    Ok(output)
}

fn uninitialised_bool_vector(dimension: GrBIndex) -> Result<Vector> {
    let mut raw = null_mut();
    unsafe {
        check(
            GrB_Vector_new(&mut raw, GrB_BOOL, dimension),
            "GrB_Vector_new",
        )?;
    }
    Ok(Vector(raw))
}

#[cfg_attr(not(feature = "opencypher"), allow(dead_code))]
fn multiply_into(
    matrix: &Matrix,
    input: &Vector,
    output: &mut Vector,
    descriptor: GrBDescriptor,
) -> Result<()> {
    clear_vector(output)?;
    unsafe {
        check(
            GrB_mxv(
                output.0,
                null_mut(),
                null_mut(),
                GrB_LOR_LAND_SEMIRING_BOOL,
                matrix.0,
                input.0,
                descriptor,
            ),
            "GrB_mxv",
        )?;
    }
    Ok(())
}

fn union_into(seen: &mut Vector, next: &Vector, descriptor: GrBDescriptor) -> Result<()> {
    unsafe {
        check(
            GrB_Vector_eWiseAdd_BinaryOp(
                seen.0,
                null_mut(),
                null_mut(),
                GrB_LOR,
                seen.0,
                next.0,
                descriptor,
            ),
            "GrB_Vector_eWiseAdd_BinaryOp",
        )?;
    }
    Ok(())
}

/// The lease for one hop and the edges it visits. Only a traversal's first hop
/// is sized by its edges: it wakes a sleeping team, which costs more than a
/// small hop saves (a 1-hop query, ~10k edges, ran 10-27% faster at 4-8
/// workers on one thread). Later hops find the team still spinning from the
/// hop before and gain from it even at a few thousand edges: sizing them too
/// (4k edges a thread) took a lone 10-hop count from 4.5 to 8.2 ms.
fn hop_lease(
    first: bool,
    degree_vector: &Vector,
    frontier: &Vector,
    scratch: &mut Vector,
) -> Result<(ThreadLease, u64)> {
    let lease = ThreadLease::new(if first {
        vector_nvals(frontier)?
    } else {
        u64::MAX
    })?;
    let visits = frontier_edge_visits_graphblas(
        degree_vector,
        frontier,
        scratch,
        lease.descriptor(Mask::Structure),
    )?;
    if !first {
        return Ok((lease, visits));
    }
    drop(lease);
    Ok((ThreadLease::new(visits)?, visits))
}

fn frontier_edge_visits_graphblas(
    degree_vector: &Vector,
    frontier: &Vector,
    scratch: &mut Vector,
    descriptor: GrBDescriptor,
) -> Result<u64> {
    unsafe {
        check(GrB_Vector_clear(scratch.0), "GrB_Vector_clear")?;
        check(
            GrB_Vector_eWiseMult_BinaryOp(
                scratch.0,
                frontier.0,
                null_mut(),
                GrB_FIRST_UINT64,
                degree_vector.0,
                degree_vector.0,
                descriptor,
            ),
            "GrB_Vector_eWiseMult_BinaryOp",
        )?;
        let mut edge_visits = 0_u64;
        check(
            GrB_Vector_reduce_UINT64(
                &mut edge_visits,
                null_mut(),
                GrB_PLUS_MONOID_UINT64,
                scratch.0,
                descriptor,
            ),
            "GrB_Vector_reduce_UINT64",
        )?;
        Ok(edge_visits)
    }
}

fn vector_nvals(vector: &Vector) -> Result<u64> {
    let mut nvals = 0_u64;
    unsafe {
        check(GrB_Vector_nvals(&mut nvals, vector.0), "GrB_Vector_nvals")?;
    }
    Ok(nvals)
}

fn extract_ordinals(vector: &Vector) -> Result<Vec<GrBIndex>> {
    let mut nvals = 0_u64;
    unsafe {
        check(GrB_Vector_nvals(&mut nvals, vector.0), "GrB_Vector_nvals")?;
    }
    let mut indices = vec![0_u64; nvals as usize];
    let mut capacity = nvals;
    unsafe {
        check(
            GrB_Vector_extractTuples_BOOL(
                indices.as_mut_ptr(),
                null_mut(),
                &mut capacity,
                vector.0,
            ),
            "GrB_Vector_extractTuples_BOOL",
        )?;
    }
    indices.truncate(capacity as usize);
    Ok(indices)
}

fn check(info: GrBInfo, operation: &'static str) -> Result<()> {
    if info == GRB_SUCCESS {
        return Ok(());
    }
    Err(GraphError::SparseKernel {
        backend: "SuiteSparseGraphBlas",
        reason: format!("{operation} returned GraphBLAS status {info}"),
    })
}

fn validate_csc(csc: &GraphBlasCsc) -> Result<()> {
    if csc.vertices.len() as u64 > GRB_INDEX_MAX {
        return Err(GraphError::SparseKernel {
            backend: "SuiteSparseGraphBlas",
            reason: format!(
                "{} local vertices exceed GraphBLAS index limit",
                csc.vertices.len()
            ),
        });
    }
    if csc.pointers.len() != csc.vertices.len() + 1 {
        return Err(GraphError::SparseKernel {
            backend: "SuiteSparseGraphBlas",
            reason: format!(
                "CSC pointer count {} does not match vertex count {}",
                csc.pointers.len(),
                csc.vertices.len()
            ),
        });
    }
    if csc.pointers.first().copied() != Some(0) {
        return Err(GraphError::SparseKernel {
            backend: "SuiteSparseGraphBlas",
            reason: "CSC first pointer must be zero".to_string(),
        });
    }
    for window in csc.pointers.windows(2) {
        if window[0] > window[1] {
            return Err(GraphError::SparseKernel {
                backend: "SuiteSparseGraphBlas",
                reason: "CSC pointers must be monotonic".to_string(),
            });
        }
    }
    if csc.pointers.last().copied().unwrap_or(0) as usize != csc.indices.len() {
        return Err(GraphError::SparseKernel {
            backend: "SuiteSparseGraphBlas",
            reason: format!(
                "CSC edge count {} does not match index count {}",
                csc.pointers.last().copied().unwrap_or(0),
                csc.indices.len()
            ),
        });
    }
    let dimension = csc.vertices.len() as u64;
    if let Some(index) = csc
        .indices
        .iter()
        .copied()
        .find(|index| *index >= dimension)
    {
        return Err(GraphError::SparseKernel {
            backend: "SuiteSparseGraphBlas",
            reason: format!("CSC row index {index} exceeds dimension {dimension}"),
        });
    }
    for window in csc.vertices.windows(2) {
        if window[0] >= window[1] {
            return Err(GraphError::SparseKernel {
                backend: "SuiteSparseGraphBlas",
                reason: "CSC vertices must be sorted and unique".to_string(),
            });
        }
    }
    Ok(())
}

fn validate_compact_u32_csc(
    vertices: &[VertexId],
    pointers: &[u32],
    indices: &[u32],
) -> Result<()> {
    if pointers.len() != vertices.len() + 1 {
        return Err(GraphError::SparseKernel {
            backend: "CompactCsc",
            reason: format!(
                "CSC pointer count {} does not match vertex count {}",
                pointers.len(),
                vertices.len()
            ),
        });
    }
    if pointers.first().copied() != Some(0) {
        return Err(GraphError::SparseKernel {
            backend: "CompactCsc",
            reason: "CSC first pointer must be zero".to_string(),
        });
    }
    for window in pointers.windows(2) {
        if window[0] > window[1] {
            return Err(GraphError::SparseKernel {
                backend: "CompactCsc",
                reason: "CSC pointers must be monotonic".to_string(),
            });
        }
    }
    if pointers.last().copied().unwrap_or(0) as usize != indices.len() {
        return Err(GraphError::SparseKernel {
            backend: "CompactCsc",
            reason: format!(
                "CSC edge count {} does not match index count {}",
                pointers.last().copied().unwrap_or(0),
                indices.len()
            ),
        });
    }
    if let Some(index) = indices
        .iter()
        .copied()
        .find(|index| *index as usize >= vertices.len())
    {
        return Err(GraphError::SparseKernel {
            backend: "CompactCsc",
            reason: format!("CSC row index {index} exceeds dimension {}", vertices.len()),
        });
    }
    for window in vertices.windows(2) {
        if window[0] >= window[1] {
            return Err(GraphError::SparseKernel {
                backend: "CompactCsc",
                reason: "CSC vertices must be sorted and unique".to_string(),
            });
        }
    }
    Ok(())
}

struct OrdinalMap {
    by_ordinal: Vec<VertexId>,
}

impl OrdinalMap {
    fn from_vertices(vertices: &[VertexId]) -> Result<Self> {
        if vertices.len() as u64 > GRB_INDEX_MAX {
            return Err(GraphError::SparseKernel {
                backend: "SuiteSparseGraphBlas",
                reason: format!(
                    "{} local vertices exceed GraphBLAS index limit",
                    vertices.len()
                ),
            });
        }
        for window in vertices.windows(2) {
            if window[0] >= window[1] {
                return Err(GraphError::SparseKernel {
                    backend: "SuiteSparseGraphBlas",
                    reason: "ordinal vertices must be sorted and unique".to_string(),
                });
            }
        }
        let by_ordinal = vertices.to_vec();
        Ok(Self { by_ordinal })
    }

    fn len(&self) -> GrBIndex {
        self.by_ordinal.len() as GrBIndex
    }

    fn is_empty(&self) -> bool {
        self.by_ordinal.is_empty()
    }

    fn try_ordinal(&self, vertex: VertexId) -> Option<GrBIndex> {
        self.by_ordinal
            .binary_search(&vertex)
            .ok()
            .map(|idx| idx as GrBIndex)
    }

    fn vertex(&self, ordinal: GrBIndex) -> Result<VertexId> {
        self.by_ordinal
            .get(ordinal as usize)
            .copied()
            .ok_or_else(|| GraphError::SparseKernel {
                backend: "SuiteSparseGraphBlas",
                reason: format!("GraphBLAS returned invalid local ordinal {ordinal}"),
            })
    }
}

#[cfg(test)]
mod thread_budget_tests {
    use super::*;

    #[test]
    fn a_lone_step_gets_the_per_call_ceiling_and_release_returns_it() {
        let budget = ThreadBudget::new(10, 10, 4, 1);
        assert_eq!(budget.reserve(u64::MAX), 10);
        assert_eq!(budget.leased(), (1, 10));
        budget.release(10);
        assert_eq!(budget.leased(), (0, 0));
        let capped = ThreadBudget::new(10, 4, 4, 1);
        assert_eq!(
            capped.reserve(u64::MAX),
            4,
            "the per-call ceiling bounds a lone step"
        );
    }

    #[test]
    fn a_step_leases_no_more_threads_than_its_work_can_use() {
        let budget = ThreadBudget::new(10, 10, 4, 65_536);
        assert_eq!(
            budget.reserve(10_000),
            1,
            "a 1-hop's edges run on one thread"
        );
        assert_eq!(budget.reserve(0), 1, "an empty step still runs");
        budget.release(1);
        budget.release(1);
        assert_eq!(budget.reserve(6 * 65_536), 6);
        budget.release(6);
        assert_eq!(
            budget.reserve(2 * 65_536),
            1,
            "two threads' work is below a team"
        );
        budget.release(1);
        assert_eq!(budget.leased(), (0, 0));
    }

    #[test]
    fn concurrent_steps_split_the_budget_and_never_get_zero() {
        let budget = ThreadBudget::new(10, 10, 4, 1);
        let first = budget.reserve(u64::MAX);
        let second = budget.reserve(u64::MAX);
        // The first took everything; the second still runs, on its own thread.
        assert_eq!((first, second), (10, 1));
        budget.release(first);
        // Re-leasing beside a running step takes the fair half, not the rest.
        let third = budget.reserve(u64::MAX);
        assert_eq!(third, 5);
        let grants: Vec<usize> = (0..20).map(|_| budget.reserve(u64::MAX)).collect();
        assert!(grants.iter().all(|grant| *grant >= 1));
        let (steps, _) = budget.leased();
        assert_eq!(steps, 22);
        for grant in grants.into_iter().chain([second, third]) {
            budget.release(grant);
        }
        assert_eq!(budget.leased(), (0, 0));
    }

    #[test]
    fn a_share_below_the_smallest_team_runs_on_one_thread() {
        let budget = ThreadBudget::new(10, 10, 4, 1);
        // Two at once each get a team of five; a third's share (four) is
        // still a team; a fourth's would be two, so it runs on one thread.
        let grants: Vec<usize> = (0..4).map(|_| budget.reserve(u64::MAX)).collect();
        assert_eq!(
            grants,
            vec![10, 1, 1, 1],
            "a lone step took the whole budget first"
        );
        for grant in grants {
            budget.release(grant);
        }
        let a = budget.reserve(u64::MAX);
        budget.release(a);
        let (b, c) = (budget.reserve(u64::MAX), budget.reserve(u64::MAX));
        assert_eq!((b, c), (10, 1));
        budget.release(b);
        let d = budget.reserve(u64::MAX);
        assert_eq!(d, 5, "beside one running step the fair share is half");
        let e = budget.reserve(u64::MAX);
        assert_eq!(e, 4, "share four is still a team");
        let f = budget.reserve(u64::MAX);
        assert_eq!(f, 1, "a share of one or two runs single-threaded");
        for grant in [c, d, e, f] {
            budget.release(grant);
        }
        assert_eq!(budget.leased(), (0, 0));
        let small = ThreadBudget::new(10, 2, 4, 1);
        assert_eq!(
            small.reserve(u64::MAX),
            2,
            "a ceiling below four is its own smallest team"
        );
    }

    #[test]
    fn leased_threads_stay_within_the_budget_plus_one_per_extra_step() {
        let budget = std::sync::Arc::new(ThreadBudget::new(8, 8, 4, 1));
        std::thread::scope(|scope| {
            for _ in 0..16 {
                let budget = std::sync::Arc::clone(&budget);
                scope.spawn(move || {
                    for _ in 0..2_000 {
                        let grant = budget.reserve(u64::MAX);
                        let (steps, threads) = budget.leased();
                        // Over budget only by one-thread steps, each on its own caller.
                        assert!(threads <= 8 + steps, "{threads} threads for {steps} steps");
                        assert!((1..=8).contains(&grant));
                        budget.release(grant);
                    }
                });
            }
        });
        assert_eq!(budget.leased(), (0, 0));
    }

    /// v7 (Ubuntu) must land on descriptors and v8+ (Homebrew) on contexts:
    /// either way a lease reaches GraphBLAS, never the single-threaded floor.
    #[test]
    fn the_linked_library_gets_a_per_call_thread_control() {
        init().expect("GraphBLAS init");
        let mode = match &thread_control().expect("thread control").threading {
            Threading::Context { .. } => "context",
            Threading::Descriptor { .. } => "descriptor",
            Threading::SingleThreaded => "single-threaded",
        };
        eprintln!("GraphBLAS thread control: {mode}");
        assert_ne!(mode, "single-threaded");
    }

    #[test]
    fn a_nested_lease_on_one_thread_reuses_the_outer_one() {
        let outer = ThreadLease::new(u64::MAX).expect("lease");
        let inner = ThreadLease::new(u64::MAX).expect("nested lease");
        assert!(!inner.owned);
        assert_eq!(inner.threads, outer.threads);
        drop(inner);
        assert_eq!(LEASED_HERE.with(std::cell::Cell::get), outer.threads);
        drop(outer);
        assert_eq!(LEASED_HERE.with(std::cell::Cell::get), 0);
    }
}
