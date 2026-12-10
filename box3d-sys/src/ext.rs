//! box3d-rs C extensions (`ext/snapshot.h`), declared by hand: a read-only
//! world export and the world queries' per-shape narrow phase, for query
//! snapshots (`box3d::snapshot`).

use crate::{b3AABB, b3CastOutput, b3Filter, b3MassData, b3Pos, b3RayCastInput, b3ShapeCastInput, b3ShapeProxy, b3SurfaceMaterial, b3Vec3, b3WorldId, b3WorldTransform};

/// `b3xShapeRow::flags`: the shape has a broad-phase proxy (queries see it).
pub const SHAPE_LIVE: u8 = 0x01;
/// `b3xShapeRow::flags`: a sensor shape.
pub const SHAPE_SENSOR: u8 = 0x02;
/// Body flags: the slot holds a body.
pub const BODY_LIVE: u8 = 0x01;
/// Body flags: the body is awake.
pub const BODY_AWAKE: u8 = 0x02;

/// `b3xGeometry`: the geometry union of `b3Shape` (capsule, sphere, hull
/// pointer, mesh, height field pointer, compound pointer). The pointer
/// variants start at offset 0.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default)]
pub struct b3xGeometry(pub [u8; 32]);

/// `b3xShapeRow`: one shape slot.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct b3xShapeRow {
    pub fatAABB: b3AABB,
    pub filter: b3Filter,
    pub userData: u64,
    pub userMaterialId: u64,
    pub friction: f32,
    pub restitution: f32,
    pub materials: *const b3SurfaceMaterial,
    pub geometry: b3xGeometry,
    pub bodyIndex: i32,
    pub materialCount: i32,
    pub generation: u16,
    pub type_: u8,
    pub flags: u8,
}

/// `b3xBodyColumns`: one entry per body slot in each column.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct b3xBodyColumns {
    pub transform: *mut b3WorldTransform,
    pub linearVelocity: *mut b3Vec3,
    pub angularVelocity: *mut b3Vec3,
    pub worldCenter: *mut b3Pos,
    pub massData: *mut b3MassData,
    pub userData: *mut u64,
    pub generation: *mut u16,
    pub type_: *mut u8,
    pub flags: *mut u8,
    pub shapeStart: *mut i32,
    pub shapeList: *mut i32,
}

unsafe extern "C" {
    pub fn b3x_WorldSlots(worldId: b3WorldId, bodySlots: *mut i32, shapeSlots: *mut i32);
    pub fn b3x_ExportWorld(worldId: b3WorldId, bodySlots: i32, columns: b3xBodyColumns, shapeSlots: i32, shapes: *mut b3xShapeRow);
    pub fn b3x_RayCastShape(shape: *const b3xShapeRow, bodyTransform: b3WorldTransform, origin: b3Pos, input: *const b3RayCastInput) -> b3CastOutput;
    pub fn b3x_ShapeCastShape(shape: *const b3xShapeRow, bodyTransform: b3WorldTransform, origin: b3Pos, localInput: *const b3ShapeCastInput) -> b3CastOutput;
    pub fn b3x_OverlapShape(shape: *const b3xShapeRow, bodyTransform: b3WorldTransform, origin: b3Pos, proxy: *const b3ShapeProxy) -> bool;
    pub fn b3x_ProxyBox(proxy: *const b3ShapeProxy, origin: b3Pos) -> b3AABB;
    pub fn b3x_ShapeRowSize() -> i32;
    pub fn b3x_GeometrySize() -> i32;
}
