//! Query snapshots: an immutable, `Send + Sync` copy of a world's bodies and
//! shapes plus a bounding volume hierarchy over every shape, answering the
//! world's read queries (body reads, ray and shape casts, overlaps) without
//! the world. Built by a [`SnapshotBuilder`] once per step on the world's
//! thread; read from any thread.
//!
//! - Bodies and shapes are columns indexed by slot (Box3D's body and shape
//!   arrays, free slots included). Ids carry slot and generation, so a stale
//!   or foreign id reads as invalid.
//! - The hierarchy is rebuilt from scratch each build (binned SAH over every
//!   shape's broad-phase box): no incremental path, the cost is the same when
//!   everything moved.
//! - Per-shape narrow phase is Box3D's own (`ext/snapshot.c`), with the same
//!   origin re-centering as the world queries, so a hit is bit-identical to
//!   the world's for the same step. Hits arrive in hierarchy order, not the
//!   world's tree order (static, kinematic, dynamic): closest-hit results
//!   agree, the order of all-hit callbacks does not.
//! - Geometry the rows point at (hulls, meshes, height fields, multi-material
//!   tables) is owned by the builder's cache, not the world: hulls are cloned
//!   once per distinct world hull, meshes and height fields held by `Arc`. An
//!   entry the world dropped is freed once no snapshot built before the drop
//!   is alive, so a snapshot outlives the shapes, bodies or world it copied.
//! - Buffers come from a pool and go back to it when a snapshot drops: after
//!   warm-up a build allocates nothing.

use crate::hull::for_each_hull_edge;
use crate::id::{BodyId, ShapeId};
use crate::math::{from_mat3, from_pos, from_quat, from_v3, pos, v3};
use crate::query::{QueryFilter, RayHit, ShapeProxy};
use crate::shape::ShapeType;
use crate::world::Resource;
use crate::{BodyType, HeightField, MassData, Mesh, Pos, Quat, Vec3, World, sys};
use glam::Vec3A;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use sys::ext::{BODY_AWAKE, BODY_LIVE, SHAPE_LIVE, SHAPE_SENSOR, b3xShapeRow};

/// Shapes per leaf of the hierarchy.
const LEAF_SIZE: usize = 4;
/// SAH bins per split.
const BINS: usize = 16;
/// Traversal stack depth. A binned build splits every node with more than
/// `LEAF_SIZE` items in two non-empty halves, so depth stays far below this
/// for any shape count Box3D supports.
const STACK: usize = 128;

/// A hierarchy node. `count == 0`: internal, children at `index` and
/// `index + 1`. Otherwise a leaf over `items[index .. index + count]`.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Node {
    lo: Vec3,
    count: u32,
    hi: Vec3,
    index: u32,
}

/// The pooled buffers of one snapshot.
#[derive(Default)]
struct Buffers {
    transform: Vec<sys::b3WorldTransform>,
    linear_velocity: Vec<sys::b3Vec3>,
    angular_velocity: Vec<sys::b3Vec3>,
    world_center: Vec<sys::b3Pos>,
    mass_data: Vec<sys::b3MassData>,
    body_user_data: Vec<u64>,
    body_generation: Vec<u16>,
    body_type: Vec<u8>,
    body_flags: Vec<u8>,
    shape_start: Vec<i32>,
    shape_list: Vec<i32>,
    shapes: Vec<b3xShapeRow>,
    nodes: Vec<Node>,
    items: Vec<u32>,
}

impl Buffers {
    fn bytes(&self) -> usize {
        fn b<T>(v: &Vec<T>) -> usize {
            v.capacity() * size_of::<T>()
        }
        b(&self.transform)
            + b(&self.linear_velocity)
            + b(&self.angular_velocity)
            + b(&self.world_center)
            + b(&self.mass_data)
            + b(&self.body_user_data)
            + b(&self.body_generation)
            + b(&self.body_type)
            + b(&self.body_flags)
            + b(&self.shape_start)
            + b(&self.shape_list)
            + b(&self.shapes)
            + b(&self.nodes)
            + b(&self.items)
    }
}

#[derive(Default)]
struct PoolInner {
    free: Vec<Buffers>,
    /// Sequence numbers of the snapshots alive.
    live: Vec<u64>,
    /// Geometry of a dropped builder, freed with the last snapshot.
    orphans: Vec<Retired>,
}

#[derive(Default)]
struct Pool(Mutex<PoolInner>);

impl Pool {
    fn lock(&self) -> std::sync::MutexGuard<'_, PoolInner> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// A world's bodies and shapes at one step, with a hierarchy over the shapes.
/// Immutable; `Send + Sync`.
pub struct QuerySnapshot {
    buffers: Buffers,
    pool: Arc<Pool>,
    seq: u64,
    world0: u16,
    /// Geometry of mesh and height-field shapes by shape slot, for reads
    /// (debug drawing). Shared with the builder's cache; empty slots `None`.
    resources: Arc<ResourceTable>,
}

// SAFETY: the raw pointers in the rows (hulls, mesh and height-field data,
// material tables) point at geometry the builder's cache owns and frees only
// once no snapshot built before the drop is alive (`PoolInner::live`). The
// geometry is immutable; Box3D's narrow phase only reads it.
unsafe impl Send for QuerySnapshot {}
// SAFETY: as above; the snapshot has no interior mutability.
unsafe impl Sync for QuerySnapshot {}

impl Drop for QuerySnapshot {
    fn drop(&mut self) {
        let buffers = std::mem::take(&mut self.buffers);
        let mut pool = self.pool.lock();
        if let Some(i) = pool.live.iter().position(|&s| s == self.seq) {
            pool.live.swap_remove(i);
        }
        pool.free.push(buffers);
        if pool.live.is_empty() {
            pool.orphans.clear();
        }
    }
}

/// Mesh and height-field resources by shape slot, rebuilt only when one of
/// them changes (copy on write).
#[derive(Default)]
struct ResourceTable(Vec<Option<(u16, Resource)>>);

impl Clone for Resource {
    fn clone(&self) -> Self {
        match self {
            Resource::Mesh(m) => Resource::Mesh(m.clone()),
            Resource::HeightField(h) => Resource::HeightField(h.clone()),
        }
    }
}

impl Clone for ResourceTable {
    fn clone(&self) -> Self {
        ResourceTable(self.0.clone())
    }
}

/// A cached world hull: its clone, and how many shape slots name it.
struct HullEntry {
    clone: *mut sys::b3HullData,
    shapes: u32,
}

/// Per shape slot: what the cache holds for it.
#[derive(Default)]
struct ShapeEntry {
    generation: u16,
    /// The world hull this slot's shape names (key of `hulls`), or null.
    hull: usize,
    /// Mesh or height-field data pointer, or null.
    resource: usize,
    /// Multi-material table copy (empty for single material shapes).
    materials: Box<[sys::b3SurfaceMaterial]>,
}

/// Geometry no longer named by the world, freed once every snapshot built
/// before `seq` has dropped.
// Held only to be dropped.
#[allow(dead_code)]
enum Retired {
    Hull(*mut sys::b3HullData),
    Resources(Arc<ResourceTable>),
    Materials(Box<[sys::b3SurfaceMaterial]>),
}

/// Builds [`QuerySnapshot`]s of one world. Keeps the geometry cache and the
/// buffer pool; use one builder per world, on the world's thread.
pub struct SnapshotBuilder {
    pool: Arc<Pool>,
    seq: u64,
    entries: Vec<ShapeEntry>,
    hulls: HashMap<usize, HullEntry>,
    resources: Arc<ResourceTable>,
    retired: Vec<(u64, Retired)>,
    /// Build scratch: each item's box (lo, hi), partitioned along with the items, so the
    /// build reads them in order instead of through the shape rows.
    boxes: Vec<[Vec3A; 2]>,
    /// Each item's bin at the current split.
    bins: Vec<u8>,
    tasks: Vec<Task>,
    missing: Vec<u32>,
}

// SAFETY: the hull clones are owned by the builder (freed with b3DestroyHull,
// which is thread-safe); nothing else in it is tied to a thread.
unsafe impl Send for SnapshotBuilder {}

impl Default for SnapshotBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SnapshotBuilder {
    pub fn new() -> Self {
        // SAFETY: plain getters.
        let (row, geometry) = unsafe { (sys::ext::b3x_ShapeRowSize(), sys::ext::b3x_GeometrySize()) };
        assert_eq!(row as usize, size_of::<b3xShapeRow>(), "b3xShapeRow layout");
        assert_eq!(geometry as usize, size_of::<sys::ext::b3xGeometry>(), "b3xGeometry layout");
        Self {
            pool: Arc::default(),
            seq: 0,
            entries: Vec::new(),
            hulls: HashMap::new(),
            resources: Arc::default(),
            retired: Vec::new(),
            boxes: Vec::new(),
            bins: Vec::new(),
            tasks: Vec::new(),
            missing: Vec::new(),
        }
    }

    /// Snapshot `world` as it stands.
    pub fn build(&mut self, world: &World) -> QuerySnapshot {
        self.seq += 1;
        let seq = self.seq;
        let mut buffers = {
            let mut pool = self.pool.lock();
            // Free what no snapshot alive can read: retired at `r`, read only by
            // snapshots built before `r`.
            let oldest = pool.live.iter().copied().min().unwrap_or(u64::MAX);
            self.retired.retain(|&(r, _)| oldest < r);
            pool.live.push(seq);
            pool.free.pop().unwrap_or_default()
        };
        let (mut body_slots, mut shape_slots) = (0, 0);
        // SAFETY: a live world (`&World`).
        unsafe { sys::ext::b3x_WorldSlots(world.raw(), &mut body_slots, &mut shape_slots) };
        let (nb, ns) = (body_slots.max(0) as usize, shape_slots.max(0) as usize);
        let b = &mut buffers;
        fill(&mut b.transform, nb);
        fill(&mut b.linear_velocity, nb);
        fill(&mut b.angular_velocity, nb);
        fill(&mut b.world_center, nb);
        fill(&mut b.mass_data, nb);
        fill(&mut b.body_user_data, nb);
        fill(&mut b.body_generation, nb);
        fill(&mut b.body_type, nb);
        fill(&mut b.body_flags, nb);
        fill(&mut b.shape_start, nb + 1);
        fill(&mut b.shape_list, ns);
        b.shapes.clear();
        b.shapes.reserve(ns);
        let columns = sys::ext::b3xBodyColumns {
            transform: b.transform.as_mut_ptr(),
            linearVelocity: b.linear_velocity.as_mut_ptr(),
            angularVelocity: b.angular_velocity.as_mut_ptr(),
            worldCenter: b.world_center.as_mut_ptr(),
            massData: b.mass_data.as_mut_ptr(),
            userData: b.body_user_data.as_mut_ptr(),
            generation: b.body_generation.as_mut_ptr(),
            type_: b.body_type.as_mut_ptr(),
            flags: b.body_flags.as_mut_ptr(),
            shapeStart: b.shape_start.as_mut_ptr(),
            shapeList: b.shape_list.as_mut_ptr(),
        };
        // SAFETY: every column holds `nb` entries (`shape_start` nb + 1,
        // `shape_list` ns) and `shapes` has room for `ns` rows, which the call
        // initializes.
        unsafe {
            sys::ext::b3x_ExportWorld(world.raw(), body_slots, columns, shape_slots, b.shapes.as_mut_ptr());
            b.shapes.set_len(ns);
        }
        self.own_geometry(world, &mut buffers.shapes, seq);
        self.build_tree(&mut buffers);
        QuerySnapshot {
            buffers,
            pool: self.pool.clone(),
            seq,
            world0: world.index0(),
            resources: self.resources.clone(),
        }
    }

    /// Bytes the builder's cache holds beyond the snapshots (hull clones and
    /// material tables, not the meshes and height fields it shares).
    pub fn cache_bytes(&self) -> usize {
        let hulls: usize = self
            .hulls
            .values()
            // SAFETY: a clone the cache owns.
            .map(|h| unsafe { (*h.clone).byteCount.max(0) as usize })
            .sum();
        let materials: usize =
            self.entries.iter().map(|e| e.materials.len() * size_of::<sys::b3SurfaceMaterial>()).sum();
        hulls + materials + self.entries.capacity() * size_of::<ShapeEntry>()
    }

    /// Point every row at geometry the cache owns: release what slots no
    /// longer name first (so a world hull freed and reallocated at the same
    /// address is never matched to the old clone), then take what is new.
    fn own_geometry(&mut self, world: &World, rows: &mut [b3xShapeRow], seq: u64) {
        if self.entries.len() < rows.len() {
            self.entries.resize_with(rows.len(), ShapeEntry::default);
        }
        let mut resources_changed = false;
        let Self { entries, hulls, retired, .. } = self;
        for (slot, entry) in entries.iter_mut().enumerate() {
            let row = rows.get(slot);
            let (hull, resource) = row.map_or((0, 0), |r| geometry_source(r));
            let same = row.is_some_and(|r| r.bodyIndex >= 0 && r.generation == entry.generation);
            if entry.hull != 0 && !(same && entry.hull == hull) {
                let h = hulls.get_mut(&entry.hull).expect("cached hull");
                h.shapes -= 1;
                if h.shapes == 0 {
                    let clone = h.clone;
                    hulls.remove(&entry.hull);
                    retired.push((seq, Retired::Hull(clone)));
                }
                entry.hull = 0;
            }
            if entry.resource != 0 && !(same && entry.resource == resource) {
                entry.resource = 0;
                resources_changed = true;
            }
            let multi = row.is_some_and(|r| !r.materials.is_null());
            if !entry.materials.is_empty() && !(same && multi) {
                retired.push((seq, Retired::Materials(std::mem::take(&mut entry.materials))));
            }
        }

        self.missing.clear();
        for (slot, row) in rows.iter_mut().enumerate() {
            if row.bodyIndex < 0 {
                continue;
            }
            if row.type_ as sys::b3ShapeType == sys::b3ShapeType_b3_compoundShape {
                // Not snapshotted: its data is the world's alone. No query reaches it.
                row.flags &= !SHAPE_LIVE;
            }
            let entry = &mut self.entries[slot];
            entry.generation = row.generation;
            let (hull, resource) = geometry_source(row);
            if hull != 0 {
                if entry.hull == 0 {
                    let h = self.hulls.entry(hull).or_insert_with(|| HullEntry {
                        // SAFETY: the world's live hull for a live shape.
                        clone: unsafe { sys::b3CloneHull(hull as *const sys::b3HullData) },
                        shapes: 0,
                    });
                    h.shapes += 1;
                    entry.hull = hull;
                }
                let clone = self.hulls[&hull].clone;
                // The hull pointer is the union's first member.
                row.geometry.0[..8].copy_from_slice(&(clone as usize as u64).to_ne_bytes());
            }
            if resource != 0 && entry.resource == 0 {
                entry.resource = resource;
                self.missing.push(slot as u32);
                resources_changed = true;
            }
            if !row.materials.is_null() {
                let n = row.materialCount.max(0) as usize;
                // SAFETY: the shape's own table of `materialCount` entries.
                let src = unsafe { std::slice::from_raw_parts(row.materials, n) };
                let differs = entry.materials.len() != n
                    || entry.materials.iter().zip(src).any(|(a, b)| a.userMaterialId != b.userMaterialId);
                if differs {
                    let old = std::mem::replace(&mut entry.materials, src.into());
                    if !old.is_empty() {
                        self.retired.push((seq, Retired::Materials(old)));
                    }
                }
                row.materials = entry.materials.as_ptr();
            }
        }

        if resources_changed {
            let mut table = (*self.resources).clone();
            table.0.resize_with(rows.len().max(table.0.len()), || None);
            for (slot, entry) in self.entries.iter().enumerate() {
                if entry.resource == 0 {
                    table.0[slot] = None;
                }
            }
            let by_shape: HashMap<u64, &Resource> =
                world.resources.iter().map(|r| (r.shape.to_bits(), &r.resource)).collect();
            for &slot in &self.missing {
                let id = shape_id(world.index0(), slot as usize, rows[slot as usize].generation);
                let found = by_shape.get(&id.to_bits()).map(|&r| r.clone());
                debug_assert!(found.is_some(), "mesh or height-field shape {id:?} without its resource");
                table.0[slot as usize] = found.map(|r| (rows[slot as usize].generation, r));
            }
            let old = std::mem::replace(&mut self.resources, Arc::new(table));
            self.retired.push((seq, Retired::Resources(old)));
        }
    }

    fn build_tree(&mut self, b: &mut Buffers) {
        b.items.clear();
        b.nodes.clear();
        self.boxes.clear();
        let (mut lo, mut hi) = (Vec3A::INFINITY, Vec3A::NEG_INFINITY);
        let (mut clo, mut chi) = (lo, hi);
        for (slot, row) in b.shapes.iter().enumerate() {
            if row.flags & SHAPE_LIVE != 0 {
                b.items.push(slot as u32);
                let a = &row.fatAABB;
                let (l, h) = (Vec3A::from(from_v3(a.lowerBound)), Vec3A::from(from_v3(a.upperBound)));
                self.boxes.push([l, h]);
                lo = lo.min(l);
                hi = hi.max(h);
                clo = clo.min(l + h);
                chi = chi.max(l + h);
            }
        }
        if b.items.is_empty() {
            return;
        }
        self.bins.clear();
        self.bins.resize(b.items.len(), 0);
        b.nodes.push(Node { lo: lo.into(), hi: hi.into(), count: 0, index: 0 });
        self.tasks.clear();
        self.tasks.push(Task { node: 0, start: 0, end: b.items.len() as u32, clo, chi });
        // Each split hands its children their boxes and center bounds (from its bins), so a
        // node reads its items twice: binning, partition.
        while let Some(t) = self.tasks.pop() {
            let (s, e) = (t.start as usize, t.end as usize);
            if e - s <= LEAF_SIZE {
                let n = &mut b.nodes[t.node as usize];
                n.count = t.end - t.start;
                n.index = t.start;
                continue;
            }
            let split = binned_split(&mut b.items[s..e], &mut self.boxes[s..e], &mut self.bins[s..e], t.clo, t.chi);
            let mid = t.start + split.count as u32;
            let first = b.nodes.len() as u32;
            let n = &mut b.nodes[t.node as usize];
            n.count = 0;
            n.index = first;
            for (k, (start, end)) in [(t.start, mid), (mid, t.end)].into_iter().enumerate() {
                let [lo, hi, clo, chi] = split.sides[k];
                b.nodes.push(Node { lo: lo.into(), hi: hi.into(), count: 0, index: 0 });
                self.tasks.push(Task { node: first + k as u32, start, end, clo, chi });
            }
        }
    }
}

/// A node to split: its items `start..end`, their doubled centers' bounds `clo..chi`.
struct Task {
    node: u32,
    start: u32,
    end: u32,
    clo: Vec3A,
    chi: Vec3A,
}

/// [`binned_split`]'s answer: the left count, and per side its box and doubled
/// centers' bounds (`[lo, hi, clo, chi]`).
struct Split {
    count: usize,
    sides: [[Vec3A; 4]; 2],
}

impl Drop for SnapshotBuilder {
    fn drop(&mut self) {
        // Snapshots alive may read anything the cache holds: hand it to the
        // pool, which frees it with the last of them.
        let mut owned: Vec<Retired> = self.retired.drain(..).map(|(_, r)| r).collect();
        owned.extend(self.hulls.drain().map(|(_, h)| Retired::Hull(h.clone)));
        owned.extend(self.entries.iter_mut().filter(|e| !e.materials.is_empty()).map(|e| Retired::Materials(std::mem::take(&mut e.materials))));
        let mut pool = self.pool.lock();
        if !pool.live.is_empty() {
            pool.orphans.append(&mut owned);
        }
    }
}

// SAFETY: a hull clone is plain memory freed by b3DestroyHull, from any thread.
unsafe impl Send for Retired {}

impl Drop for Retired {
    fn drop(&mut self) {
        if let Retired::Hull(h) = *self {
            // SAFETY: a clone the cache owned, retired and read by no snapshot.
            unsafe { sys::b3DestroyHull(h) };
        }
    }
}

fn fill<T: Default + Clone>(v: &mut Vec<T>, n: usize) {
    v.clear();
    v.resize(n, T::default());
}

/// The world hull pointer (hull shapes) and the mesh or height-field data
/// pointer (those shapes) a row names; 0 otherwise.
fn geometry_source(row: &b3xShapeRow) -> (usize, usize) {
    if row.bodyIndex < 0 {
        return (0, 0);
    }
    let first = usize::from_ne_bytes(row.geometry.0[..size_of::<usize>()].try_into().unwrap());
    match row.type_ as sys::b3ShapeType {
        sys::b3ShapeType_b3_hullShape => (first, 0),
        sys::b3ShapeType_b3_meshShape | sys::b3ShapeType_b3_heightShape => (0, first),
        _ => (0, 0),
    }
}

/// Partition `items` (and their `boxes`) by the cheapest of the binned SAH
/// splits along the longest axis of the doubled centers' bounds `clo..chi`.
/// Without a usable plane (all centers in one bin) the range splits in half.
fn binned_split(items: &mut [u32], boxes: &mut [[Vec3A; 2]], bins: &mut [u8], clo: Vec3A, chi: Vec3A) -> Split {
    let n = items.len();
    let extent = chi - clo;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };
    let width = extent[axis];
    let scale = if width > 0.0 { BINS as f32 / width } else { 0.0 };
    let base = clo[axis];
    let mut counts = [0u32; BINS];
    let mut blo = [Vec3A::INFINITY; BINS];
    let mut bhi = [Vec3A::NEG_INFINITY; BINS];
    let mut bclo = [Vec3A::INFINITY; BINS];
    let mut bchi = [Vec3A::NEG_INFINITY; BINS];
    for (b, bin) in boxes.iter().zip(bins.iter_mut()) {
        let c = b[0] + b[1];
        let k = (((c[axis] - base) * scale) as usize).min(BINS - 1);
        *bin = k as u8;
        counts[k] += 1;
        blo[k] = blo[k].min(b[0]);
        bhi[k] = bhi[k].max(b[1]);
        bclo[k] = bclo[k].min(c);
        bchi[k] = bchi[k].max(c);
    }
    let area = |lo: Vec3A, hi: Vec3A| {
        let d = (hi - lo).max(Vec3A::ZERO);
        d.x * d.y + d.y * d.z + d.z * d.x
    };
    // Right-to-left sweep: cost of the right side of each plane.
    let mut right = [0.0f32; BINS];
    let (mut lo, mut hi, mut count) = (Vec3A::INFINITY, Vec3A::NEG_INFINITY, 0u32);
    for k in (1..BINS).rev() {
        lo = lo.min(blo[k]);
        hi = hi.max(bhi[k]);
        count += counts[k];
        right[k] = if count > 0 { area(lo, hi) * count as f32 } else { 0.0 };
    }
    let (mut lo, mut hi, mut count) = (Vec3A::INFINITY, Vec3A::NEG_INFINITY, 0u32);
    let (mut best, mut best_cost) = (0usize, f32::INFINITY);
    for k in 0..BINS - 1 {
        lo = lo.min(blo[k]);
        hi = hi.max(bhi[k]);
        count += counts[k];
        if count == 0 || count as usize == n {
            continue;
        }
        let cost = area(lo, hi) * count as f32 + right[k + 1];
        if cost < best_cost {
            best_cost = cost;
            best = k + 1;
        }
    }
    if best == 0 {
        // One bin holds every center: halve, each side's bounds from its items.
        let mid = n / 2;
        let side = |r: &[[Vec3A; 2]]| {
            let mut s = [Vec3A::INFINITY, Vec3A::NEG_INFINITY, Vec3A::INFINITY, Vec3A::NEG_INFINITY];
            for b in r {
                s = [s[0].min(b[0]), s[1].max(b[1]), s[2].min(b[0] + b[1]), s[3].max(b[0] + b[1])];
            }
            s
        };
        return Split { count: mid, sides: [side(&boxes[..mid]), side(&boxes[mid..])] };
    }
    let mut sides = [[Vec3A::INFINITY, Vec3A::NEG_INFINITY, Vec3A::INFINITY, Vec3A::NEG_INFINITY]; 2];
    for k in 0..BINS {
        let s = &mut sides[usize::from(k >= best)];
        if counts[k] > 0 {
            *s = [s[0].min(blo[k]), s[1].max(bhi[k]), s[2].min(bclo[k]), s[3].max(bchi[k])];
        }
    }
    // Partition: items in bins below `best` first.
    let best = best as u8;
    let (mut i, mut j) = (0, n);
    while i < j {
        if bins[i] < best {
            i += 1;
        } else {
            j -= 1;
            items.swap(i, j);
            boxes.swap(i, j);
            bins.swap(i, j);
        }
    }
    Split { count: i, sides }
}

/// `b3ToVec3`: the float origin the world's tree traverses with.
#[cfg(not(feature = "double-precision"))]
fn to_vec3(p: Pos) -> Vec3 {
    p
}
#[cfg(feature = "double-precision")]
fn to_vec3(p: Pos) -> Vec3 {
    p.as_vec3()
}

fn shape_id(world0: u16, slot: usize, generation: u16) -> ShapeId {
    ShapeId::from_bits(((slot as u64 + 1) << 32) | ((world0 as u64) << 16) | generation as u64)
}

fn body_id(world0: u16, slot: usize, generation: u16) -> BodyId {
    BodyId::from_bits(((slot as u64 + 1) << 32) | ((world0 as u64) << 16) | generation as u64)
}

/// `b3ShouldQueryCollide`.
fn query_collides(shape: &sys::b3Filter, filter: &QueryFilter) -> bool {
    shape.categoryBits & filter.mask_bits != 0 && shape.maskBits & filter.category_bits != 0
}

/// Does the segment `o + t d`, `t` in `[0, t_max]`, touch the box?
fn segment_hits(lo: Vec3, hi: Vec3, o: Vec3, d: Vec3, t_max: f32) -> bool {
    let (mut t0, mut t1) = (0.0f32, t_max);
    for k in 0..3 {
        if d[k].abs() < 1e-30 {
            if o[k] < lo[k] || o[k] > hi[k] {
                return false;
            }
            continue;
        }
        let inv = 1.0 / d[k];
        let (mut a, mut b) = ((lo[k] - o[k]) * inv, (hi[k] - o[k]) * inv);
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        t0 = t0.max(a);
        t1 = t1.min(b);
        if t0 > t1 {
            return false;
        }
    }
    true
}

/// A live body of a snapshot.
#[derive(Clone, Copy)]
pub struct SnapshotBody<'a> {
    snap: &'a QuerySnapshot,
    slot: usize,
}

impl<'a> SnapshotBody<'a> {
    pub fn id(&self) -> BodyId {
        body_id(self.snap.world0, self.slot, self.snap.buffers.body_generation[self.slot])
    }
    pub fn transform(&self) -> (Pos, Quat) {
        let t = self.snap.buffers.transform[self.slot];
        (from_pos(t.p), from_quat(t.q))
    }
    pub fn position(&self) -> Pos {
        from_pos(self.snap.buffers.transform[self.slot].p)
    }
    pub fn rotation(&self) -> Quat {
        from_quat(self.snap.buffers.transform[self.slot].q)
    }
    pub fn linear_velocity(&self) -> Vec3 {
        from_v3(self.snap.buffers.linear_velocity[self.slot])
    }
    pub fn angular_velocity(&self) -> Vec3 {
        from_v3(self.snap.buffers.angular_velocity[self.slot])
    }
    /// Center of mass, world space.
    pub fn world_center(&self) -> Pos {
        from_pos(self.snap.buffers.world_center[self.slot])
    }
    pub fn mass(&self) -> f32 {
        self.snap.buffers.mass_data[self.slot].mass
    }
    pub fn mass_data(&self) -> MassData {
        let m = self.snap.buffers.mass_data[self.slot];
        MassData { mass: m.mass, center: from_v3(m.center), rotational_inertia: from_mat3(m.inertia) }
    }
    pub fn is_awake(&self) -> bool {
        self.snap.buffers.body_flags[self.slot] & BODY_AWAKE != 0
    }
    pub fn user_data(&self) -> u64 {
        self.snap.buffers.body_user_data[self.slot]
    }
    pub fn body_type(&self) -> BodyType {
        match self.snap.buffers.body_type[self.slot] as sys::b3BodyType {
            sys::b3BodyType_b3_staticBody => BodyType::Static,
            sys::b3BodyType_b3_kinematicBody => BodyType::Kinematic,
            _ => BodyType::Dynamic,
        }
    }
    /// The body's shapes, in the world's order.
    pub fn shapes(&self) -> impl Iterator<Item = ShapeId> + 'a {
        let b = &self.snap.buffers;
        let (s, e) = (b.shape_start[self.slot] as usize, b.shape_start[self.slot + 1] as usize);
        let (snap, world0) = (self.snap, self.snap.world0);
        b.shape_list[s..e].iter().map(move |&i| shape_id(world0, i as usize, snap.buffers.shapes[i as usize].generation))
    }
}

/// A shape of a snapshot.
#[derive(Clone, Copy)]
pub struct SnapshotShape<'a> {
    snap: &'a QuerySnapshot,
    slot: usize,
}

impl<'a> SnapshotShape<'a> {
    fn row(&self) -> &'a b3xShapeRow {
        &self.snap.buffers.shapes[self.slot]
    }
    pub fn id(&self) -> ShapeId {
        shape_id(self.snap.world0, self.slot, self.row().generation)
    }
    pub fn body(&self) -> SnapshotBody<'a> {
        SnapshotBody { snap: self.snap, slot: self.row().bodyIndex as usize }
    }
    pub fn user_data(&self) -> u64 {
        self.row().userData
    }
    /// The shape's own material's friction ([`World::shape_friction`]).
    pub fn friction(&self) -> f32 {
        self.row().friction
    }
    /// The shape's own material's restitution ([`World::shape_restitution`]).
    pub fn restitution(&self) -> f32 {
        self.row().restitution
    }
    pub fn is_sensor(&self) -> bool {
        self.row().flags & SHAPE_SENSOR != 0
    }
    pub fn shape_type(&self) -> ShapeType {
        ShapeType::from_raw(self.row().type_ as sys::b3ShapeType)
    }
    /// The broad-phase box (what [`QuerySnapshot::overlap_aabb`] tests).
    pub fn fat_aabb(&self) -> (Vec3, Vec3) {
        let a = self.row().fatAABB;
        (from_v3(a.lowerBound), from_v3(a.upperBound))
    }
    /// Center and radius, body-local.
    pub fn sphere(&self) -> Option<(Vec3, f32)> {
        (self.row().type_ as sys::b3ShapeType == sys::b3ShapeType_b3_sphereShape).then(|| {
            // SAFETY: a sphere row holds a b3Sphere at the union's start.
            let s = unsafe { *(self.row().geometry.0.as_ptr() as *const sys::b3Sphere) };
            (from_v3(s.center), s.radius)
        })
    }
    /// Both centers and the radius, body-local.
    pub fn capsule(&self) -> Option<(Vec3, Vec3, f32)> {
        (self.row().type_ as sys::b3ShapeType == sys::b3ShapeType_b3_capsuleShape).then(|| {
            // SAFETY: a capsule row holds a b3Capsule at the union's start.
            let c = unsafe { *(self.row().geometry.0.as_ptr() as *const sys::b3Capsule) };
            (from_v3(c.center1), from_v3(c.center2), c.radius)
        })
    }
    /// Calls `f` for each edge of a hull shape (body-local); `false` for other shapes.
    pub fn hull_edges(&self, f: impl FnMut(Vec3, Vec3)) -> bool {
        if self.row().type_ as sys::b3ShapeType != sys::b3ShapeType_b3_hullShape {
            return false;
        }
        let ptr = usize::from_ne_bytes(self.row().geometry.0[..size_of::<usize>()].try_into().unwrap());
        // SAFETY: the cache's clone, alive while this snapshot is.
        if let Some(data) = unsafe { (ptr as *const sys::b3HullData).as_ref() } {
            for_each_hull_edge(data, f);
        }
        true
    }
    pub fn mesh(&self) -> Option<&'a Mesh> {
        match self.snap.resources.0.get(self.slot)? {
            Some((g, Resource::Mesh(m))) if *g == self.row().generation => Some(m),
            _ => None,
        }
    }
    pub fn mesh_scale(&self) -> Vec3 {
        if self.row().type_ as sys::b3ShapeType != sys::b3ShapeType_b3_meshShape {
            return Vec3::ONE;
        }
        // SAFETY: a mesh row holds a b3Mesh at the union's start.
        let m = unsafe { *(self.row().geometry.0.as_ptr() as *const sys::b3Mesh) };
        from_v3(m.scale)
    }
    pub fn height_field(&self) -> Option<&'a HeightField> {
        match self.snap.resources.0.get(self.slot)? {
            Some((g, Resource::HeightField(h))) if *g == self.row().generation => Some(h),
            _ => None,
        }
    }
}

impl QuerySnapshot {
    /// Builds since the builder was made: later snapshots have larger numbers.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Bytes of the snapshot's own buffers (capacity).
    pub fn bytes(&self) -> usize {
        self.buffers.bytes()
    }

    pub fn body_slots(&self) -> usize {
        self.buffers.body_generation.len()
    }

    pub fn shape_count(&self) -> usize {
        self.buffers.items.len()
    }

    /// The body `id` names, if it was live when the snapshot was built.
    pub fn body(&self, id: BodyId) -> Option<SnapshotBody<'_>> {
        let slot = self.slot_of(id.to_bits())?;
        let b = &self.buffers;
        (slot < b.body_flags.len() && b.body_flags[slot] & BODY_LIVE != 0 && b.body_generation[slot] == id.to_bits() as u16)
            .then_some(SnapshotBody { snap: self, slot })
    }

    /// Every live body, by slot.
    pub fn bodies(&self) -> impl Iterator<Item = SnapshotBody<'_>> {
        (0..self.body_slots())
            .filter(|&s| self.buffers.body_flags[s] & BODY_LIVE != 0)
            .map(move |slot| SnapshotBody { snap: self, slot })
    }

    /// The shape `id` names, if it existed when the snapshot was built.
    pub fn shape(&self, id: ShapeId) -> Option<SnapshotShape<'_>> {
        let slot = self.slot_of(id.to_bits())?;
        let row = self.buffers.shapes.get(slot)?;
        (row.bodyIndex >= 0 && row.generation == id.to_bits() as u16).then_some(SnapshotShape { snap: self, slot })
    }

    fn slot_of(&self, bits: u64) -> Option<usize> {
        let index1 = (bits >> 32) as u32;
        ((bits >> 16) as u16 == self.world0 && index1 >= 1).then(|| index1 as usize - 1)
    }

    fn hit(&self, slot: u32, out: &sys::b3CastOutput) -> RayHit {
        let row = &self.buffers.shapes[slot as usize];
        let index = out.materialIndex.clamp(0, (row.materialCount - 1).max(0)) as usize;
        let user_material_id = if row.materials.is_null() {
            row.userMaterialId
        } else {
            // SAFETY: the cache's copy of `materialCount` entries.
            unsafe { (*row.materials.add(index)).userMaterialId }
        };
        RayHit {
            shape: shape_id(self.world0, slot as usize, row.generation),
            point: from_pos(out.point),
            normal: from_v3(out.normal),
            fraction: out.fraction,
            user_material_id,
            triangle_index: out.triangleIndex,
            child_index: out.childIndex,
        }
    }

    /// Walk the leaves whose boxes `test` accepts, calling `leaf` per shape
    /// slot. `leaf` returns `false` to stop.
    #[inline]
    fn walk(&self, mut test: impl FnMut(Vec3, Vec3) -> bool, mut leaf: impl FnMut(u32) -> bool) {
        let nodes = &self.buffers.nodes;
        if nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; STACK];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let n = nodes[stack[top] as usize];
            if !test(n.lo, n.hi) {
                continue;
            }
            if n.count == 0 {
                debug_assert!(top + 2 <= STACK);
                stack[top] = n.index + 1;
                stack[top + 1] = n.index;
                top += 2;
                continue;
            }
            for &slot in &self.buffers.items[n.index as usize..(n.index + n.count) as usize] {
                if !leaf(slot) {
                    return;
                }
            }
        }
    }

    /// [`World::cast_ray`] over the snapshot: same callback protocol (`-1`
    /// ignore, `0` stop, a fraction clips, `1` continue).
    pub fn cast_ray<F: FnMut(&RayHit) -> f32>(&self, origin: Pos, translation: Vec3, filter: QueryFilter, mut f: F) {
        let o = to_vec3(origin);
        let mut max_fraction = 1.0f32;
        let rows = &self.buffers.shapes;
        let transforms = &self.buffers.transform;
        let mut stop = false;
        let mut stack = [0u32; STACK];
        let nodes = &self.buffers.nodes;
        if nodes.is_empty() {
            return;
        }
        let mut top = 1;
        while top > 0 && !stop {
            top -= 1;
            let n = nodes[stack[top] as usize];
            if !segment_hits(n.lo, n.hi, o, translation, max_fraction) {
                continue;
            }
            if n.count == 0 {
                stack[top] = n.index + 1;
                stack[top + 1] = n.index;
                top += 2;
                continue;
            }
            for &slot in &self.buffers.items[n.index as usize..(n.index + n.count) as usize] {
                let row = &rows[slot as usize];
                let (a, b) = (from_v3(row.fatAABB.lowerBound), from_v3(row.fatAABB.upperBound));
                if !query_collides(&row.filter, &filter) || !segment_hits(a, b, o, translation, max_fraction) {
                    continue;
                }
                let input = sys::b3RayCastInput { origin: v3(o), translation: v3(translation), maxFraction: max_fraction };
                // SAFETY: a live row; its geometry is the cache's.
                let out = unsafe { sys::ext::b3x_RayCastShape(row, transforms[row.bodyIndex as usize], pos(origin), &input) };
                if !out.hit {
                    continue;
                }
                let value = f(&self.hit(slot, &out));
                if value == 0.0 {
                    stop = true;
                    break;
                }
                if 0.0 < value && value <= max_fraction {
                    max_fraction = value;
                }
            }
        }
    }

    /// [`World::cast_ray_closest`] over the snapshot.
    pub fn cast_ray_closest(&self, origin: Pos, translation: Vec3, filter: QueryFilter) -> Option<RayHit> {
        let mut best: Option<RayHit> = None;
        self.cast_ray(origin, translation, filter, |hit| {
            best = Some(*hit);
            hit.fraction
        });
        best
    }

    /// [`World::cast_shape`] over the snapshot.
    pub fn cast_shape<F: FnMut(&RayHit) -> f32>(
        &self,
        origin: Pos,
        proxy: &ShapeProxy<'_>,
        translation: Vec3,
        filter: QueryFilter,
        mut f: F,
    ) {
        // SAFETY: a valid proxy.
        let start = unsafe { sys::ext::b3x_ProxyBox(proxy.raw(), pos(origin)) };
        let (blo, bhi) = (from_v3(start.lowerBound), from_v3(start.upperBound));
        let (half, center) = (0.5 * (bhi - blo), 0.5 * (blo + bhi));
        let mut max_fraction = 1.0f32;
        let rows = &self.buffers.shapes;
        let transforms = &self.buffers.transform;
        let nodes = &self.buffers.nodes;
        if nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; STACK];
        let mut top = 1;
        let mut stop = false;
        while top > 0 && !stop {
            top -= 1;
            let n = nodes[stack[top] as usize];
            if !segment_hits(n.lo - half, n.hi + half, center, translation, max_fraction) {
                continue;
            }
            if n.count == 0 {
                stack[top] = n.index + 1;
                stack[top + 1] = n.index;
                top += 2;
                continue;
            }
            for &slot in &self.buffers.items[n.index as usize..(n.index + n.count) as usize] {
                let row = &rows[slot as usize];
                let (a, b) = (from_v3(row.fatAABB.lowerBound), from_v3(row.fatAABB.upperBound));
                if !query_collides(&row.filter, &filter) || !segment_hits(a - half, b + half, center, translation, max_fraction) {
                    continue;
                }
                let input = sys::b3ShapeCastInput {
                    proxy: *proxy.raw(),
                    translation: v3(translation),
                    maxFraction: max_fraction,
                    canEncroach: false,
                };
                // SAFETY: a live row; its geometry is the cache's.
                let out =
                    unsafe { sys::ext::b3x_ShapeCastShape(row, transforms[row.bodyIndex as usize], pos(origin), &input) };
                if !out.hit {
                    continue;
                }
                let value = f(&self.hit(slot, &out));
                if value == 0.0 {
                    stop = true;
                    break;
                }
                if 0.0 < value && value <= max_fraction {
                    max_fraction = value;
                }
            }
        }
    }

    /// [`World::overlap_aabb`] over the snapshot: every shape whose broad-phase
    /// box overlaps `[lower, upper]`.
    pub fn overlap_aabb<F: FnMut(ShapeId) -> bool>(&self, lower: Vec3, upper: Vec3, filter: QueryFilter, mut f: F) {
        let (lo, hi) = (lower.min(upper), upper.max(lower));
        let rows = &self.buffers.shapes;
        let overlaps = |a: Vec3, b: Vec3| a.cmple(hi).all() && b.cmpge(lo).all();
        self.walk(overlaps, |slot| {
            let row = &rows[slot as usize];
            if !query_collides(&row.filter, &filter) {
                return true;
            }
            let (a, b) = (from_v3(row.fatAABB.lowerBound), from_v3(row.fatAABB.upperBound));
            !overlaps(a, b) || f(shape_id(self.world0, slot as usize, row.generation))
        });
    }

    /// [`World::overlap_shape`] over the snapshot.
    pub fn overlap_shape<F: FnMut(ShapeId) -> bool>(&self, origin: Pos, proxy: &ShapeProxy<'_>, filter: QueryFilter, mut f: F) {
        // SAFETY: a valid proxy.
        let b = unsafe { sys::ext::b3x_ProxyBox(proxy.raw(), pos(origin)) };
        let (lo, hi) = (from_v3(b.lowerBound), from_v3(b.upperBound));
        let rows = &self.buffers.shapes;
        let transforms = &self.buffers.transform;
        let overlaps = |a: Vec3, b: Vec3| a.cmple(hi).all() && b.cmpge(lo).all();
        self.walk(overlaps, |slot| {
            let row = &rows[slot as usize];
            let (a, b) = (from_v3(row.fatAABB.lowerBound), from_v3(row.fatAABB.upperBound));
            if !overlaps(a, b) || !query_collides(&row.filter, &filter) {
                return true;
            }
            // SAFETY: a live row; its geometry is the cache's.
            let hit = unsafe { sys::ext::b3x_OverlapShape(row, transforms[row.bodyIndex as usize], pos(origin), proxy.raw()) };
            !hit || f(shape_id(self.world0, slot as usize, row.generation))
        });
    }
}
