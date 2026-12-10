// Read-only world export and stateless narrow phase for query snapshots
// (box3d-rs `snapshot` module). Not part of upstream Box3D: compiled by
// box3d-sys/build.rs with access to the internal headers.

#pragma once

#include "box3d/types.h"
#include "box3d/collision.h"

#include <stdbool.h>
#include <stdint.h>

// A shape's geometry, laid out as the union inside b3Shape.
typedef union b3xGeometry
{
	b3Capsule capsule;
	b3Sphere sphere;
	const b3HullData* hull;
	b3Mesh mesh;
	const b3HeightFieldData* heightField;
	const b3CompoundData* compound;
} b3xGeometry;

enum
{
	b3x_shapeLive = 0x01,
	b3x_shapeSensor = 0x02,

	b3x_bodyLive = 0x01,
	b3x_bodyAwake = 0x02,
};

// One shape slot. A slot without b3x_shapeLive is free or has no broad-phase proxy
// (its body is disabled): queries never see it.
typedef struct b3xShapeRow
{
	// The broad-phase (fat) box: the box world queries test.
	b3AABB fatAABB;
	b3Filter filter;
	uint64_t userData;
	// The inline material's id, friction and restitution (b3Shape_GetFriction and
	// b3Shape_GetRestitution read the inline material).
	uint64_t userMaterialId;
	float friction;
	float restitution;
	// Multi material shapes: the shape's own array, live until the shape is destroyed.
	const b3SurfaceMaterial* materials;
	b3xGeometry geometry;
	int bodyIndex;
	int materialCount;
	uint16_t generation;
	uint8_t type;
	uint8_t flags;
} b3xShapeRow;

// Body columns, one entry per body slot.
typedef struct b3xBodyColumns
{
	b3WorldTransform* transform;
	b3Vec3* linearVelocity;
	b3Vec3* angularVelocity;
	b3Pos* worldCenter;
	b3MassData* massData;
	uint64_t* userData;
	uint16_t* generation;
	uint8_t* type;
	uint8_t* flags;
	// bodySlots + 1 entries: body i's shapes are shapeList[shapeStart[i] .. shapeStart[i + 1]]
	// (shape slots in the body's own order).
	int* shapeStart;
	// shapeSlots entries.
	int* shapeList;
} b3xBodyColumns;

// Slot counts (live and free) of the world's bodies and shapes.
B3_API void b3x_WorldSlots( b3WorldId worldId, int* bodySlots, int* shapeSlots );

// Fill bodySlots body entries and shapeSlots shape rows (counts from b3x_WorldSlots).
B3_API void b3x_ExportWorld( b3WorldId worldId, int bodySlots, b3xBodyColumns columns, int shapeSlots, b3xShapeRow* shapes );

// The narrow phase of the world queries for one shape, as b3World_CastRay, b3World_CastShape and
// b3World_OverlapShape run it: the body's transform is re-centered on the query origin. Hit
// points are returned in world space (offset by the origin).
B3_API b3CastOutput b3x_RayCastShape( const b3xShapeRow* shape, b3WorldTransform bodyTransform, b3Pos origin,
									  const b3RayCastInput* input );
B3_API b3CastOutput b3x_ShapeCastShape( const b3xShapeRow* shape, b3WorldTransform bodyTransform, b3Pos origin,
										const b3ShapeCastInput* localInput );
B3_API bool b3x_OverlapShape( const b3xShapeRow* shape, b3WorldTransform bodyTransform, b3Pos origin,
							  const b3ShapeProxy* proxy );

// The broad-phase box b3World_OverlapShape and b3World_CastShape bound an origin relative proxy with.
B3_API b3AABB b3x_ProxyBox( const b3ShapeProxy* proxy, b3Pos origin );

B3_API int b3x_ShapeRowSize( void );
B3_API int b3x_GeometrySize( void );
