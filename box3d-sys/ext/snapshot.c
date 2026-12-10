// Read-only world export and stateless narrow phase for query snapshots. See snapshot.h.

#include "snapshot.h"

#include "aabb.h"
#include "body.h"
#include "physics_world.h"
#include "shape.h"

#include "box3d/box3d.h"

#include <string.h>

#include <stddef.h>

// The union inside b3Shape holds the same members, so it is as large and ends the struct.
_Static_assert( sizeof( b3Shape ) - offsetof( b3Shape, capsule ) >= sizeof( b3xGeometry ), "geometry union" );

void b3x_WorldSlots( b3WorldId worldId, int* bodySlots, int* shapeSlots )
{
	b3World* world = b3GetWorldFromId( worldId );
	*bodySlots = world->bodies.count;
	*shapeSlots = world->shapes.count;
}

void b3x_ExportWorld( b3WorldId worldId, int bodySlots, b3xBodyColumns columns, int shapeSlots, b3xShapeRow* shapes )
{
	b3World* world = b3GetWorldFromId( worldId );
	B3_ASSERT( bodySlots == world->bodies.count && shapeSlots == world->shapes.count );

	for ( int i = 0; i < shapeSlots; ++i )
	{
		const b3Shape* shape = world->shapes.data + i;
		b3xShapeRow* row = shapes + i;
		memset( row, 0, sizeof( *row ) );
		row->bodyIndex = B3_NULL_INDEX;
		if ( shape->id == B3_NULL_INDEX )
		{
			continue;
		}

		row->fatAABB = world->fatAABBs.data[i];
		row->filter = shape->filter;
		row->userData = (uint64_t)(uintptr_t)shape->userData;
		row->userMaterialId = shape->material.userMaterialId;
		row->friction = shape->material.friction;
		row->restitution = shape->material.restitution;
		row->materials = shape->materials;
		memcpy( &row->geometry, &shape->capsule, sizeof( row->geometry ) );
		row->bodyIndex = shape->bodyId;
		row->materialCount = shape->materialCount;
		row->generation = shape->generation;
		row->type = (uint8_t)shape->type;
		row->flags = ( shape->proxyKey != B3_NULL_INDEX ? b3x_shapeLive : 0 ) |
					 ( shape->sensorIndex != B3_NULL_INDEX ? b3x_shapeSensor : 0 );
	}

	int next = 0;
	for ( int i = 0; i < bodySlots; ++i )
	{
		const b3Body* body = world->bodies.data + i;
		columns.shapeStart[i] = next;
		columns.generation[i] = body->generation;
		if ( body->setIndex == B3_NULL_INDEX )
		{
			columns.flags[i] = 0;
			columns.type[i] = 0;
			columns.transform[i] = b3Transform_identity;
			columns.linearVelocity[i] = b3Vec3_zero;
			columns.angularVelocity[i] = b3Vec3_zero;
			columns.worldCenter[i] = b3Vec3_zero;
			columns.massData[i] = (b3MassData){ 0 };
			columns.userData[i] = 0;
			continue;
		}

		// The public getters, so every value is the one a body read of the live world returns.
		b3BodyId id = { i + 1, world->worldId, body->generation };
		columns.transform[i] = b3Body_GetTransform( id );
		columns.linearVelocity[i] = b3Body_GetLinearVelocity( id );
		columns.angularVelocity[i] = b3Body_GetAngularVelocity( id );
		columns.worldCenter[i] = b3Body_GetWorldCenter( id );
		columns.massData[i] = b3Body_GetMassData( id );
		columns.userData[i] = (uint64_t)(uintptr_t)b3Body_GetUserData( id );
		columns.type[i] = (uint8_t)body->type;
		columns.flags[i] = b3x_bodyLive | ( b3Body_IsAwake( id ) ? b3x_bodyAwake : 0 );

		int shapeId = body->headShapeId;
		while ( shapeId != B3_NULL_INDEX && next < shapeSlots )
		{
			columns.shapeList[next++] = shapeId;
			shapeId = world->shapes.data[shapeId].nextShapeId;
		}
	}
	columns.shapeStart[bodySlots] = next;
}

// A stack shape carrying only what the narrow phase reads: its type and geometry.
static b3Shape b3MakeQueryShape( const b3xShapeRow* row )
{
	b3Shape shape;
	memset( &shape, 0, sizeof( shape ) );
	shape.type = (b3ShapeType)row->type;
	memcpy( &shape.capsule, &row->geometry, sizeof( row->geometry ) );
	return shape;
}

b3CastOutput b3x_RayCastShape( const b3xShapeRow* row, b3WorldTransform bodyTransform, b3Pos origin, const b3RayCastInput* input )
{
	b3Shape shape = b3MakeQueryShape( row );
	b3Transform transform = b3ToRelativeTransform( bodyTransform, origin );
	b3RayCastInput localInput = *input;
	localInput.origin = b3Vec3_zero;
	b3CastOutput output = b3RayCastShape( &shape, transform, &localInput );
	if ( output.hit )
	{
		b3Pos point = b3OffsetPos( origin, output.point );
		memcpy( &output.point, &point, sizeof( output.point ) );
	}
	return output;
}

b3CastOutput b3x_ShapeCastShape( const b3xShapeRow* row, b3WorldTransform bodyTransform, b3Pos origin,
								 const b3ShapeCastInput* localInput )
{
	b3Shape shape = b3MakeQueryShape( row );
	b3Transform transform = b3ToRelativeTransform( bodyTransform, origin );
	b3CastOutput output = b3ShapeCastShape( &shape, transform, localInput );
	if ( output.hit )
	{
		b3Pos point = b3OffsetPos( origin, output.point );
		memcpy( &output.point, &point, sizeof( output.point ) );
	}
	return output;
}

bool b3x_OverlapShape( const b3xShapeRow* row, b3WorldTransform bodyTransform, b3Pos origin, const b3ShapeProxy* proxy )
{
	b3Shape shape = b3MakeQueryShape( row );
	b3Transform transform = b3ToRelativeTransform( bodyTransform, origin );
	return b3OverlapShape( &shape, transform, proxy );
}

b3AABB b3x_ProxyBox( const b3ShapeProxy* proxy, b3Pos origin )
{
	return b3OffsetAABB( b3MakeAABB( proxy->points, proxy->count, proxy->radius ), origin );
}

int b3x_ShapeRowSize( void )
{
	return (int)sizeof( b3xShapeRow );
}

int b3x_GeometrySize( void )
{
	return (int)sizeof( b3xGeometry );
}
