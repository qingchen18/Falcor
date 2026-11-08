#include "Boundary.slangh"
cbuffer PerFrame { uint2 screenDim; };
Texture2D<float4> gReceiverPosition,gReceiverNormal;
Texture2D<uint2> gReceiverSurface;
RWStructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
groupshared float3 anchorPosition,anchorNormal;
groupshared float anchorFootprint;
groupshared uint anchorInstance,tileFlags;

[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID)
{
    uint2 origin=gid.xy*8u;
    if(tid.x==0u && tid.y==0u)
    {
        float4 n=gReceiverNormal[origin];
        anchorPosition=gReceiverPosition[origin].xyz;anchorNormal=n.xyz;
        anchorFootprint=n.w;anchorInstance=gReceiverSurface[origin].x;tileFlags=0u;
    }
    GroupMemoryBarrierWithGroupSync();
    bool same=false,occupied=false;
    if(all(id.xy<screenDim))
    {
        float4 n=gReceiverNormal[id.xy];float3 p=gReceiverPosition[id.xy].xyz;
        occupied=n.w>0.f;
        same=occupied && anchorFootprint>0.f && gReceiverSurface[id.xy].x==anchorInstance &&
            dot(n.xyz,anchorNormal)>.99999f && abs(dot(p-anchorPosition,anchorNormal))<=max(2e-5f,anchorFootprint*.025f);
    }
    uint flags=WaveActiveBitOr(uint(!same) | (uint(occupied)<<1u));
    if(WaveIsFirstLane()) InterlockedOr(tileFlags,flags);
    GroupMemoryBarrierWithGroupSync();
    if(tid.x==0u && tid.y==0u)
    {
        BoundaryPrimaryTile tile;tile.normal=anchorNormal;tile.instanceID=anchorInstance;
        tile.planeDistance=dot(anchorPosition,anchorNormal);tile.footprint=anchorFootprint;
        tile.valid=uint((tileFlags&1u)==0u);tile.occupied=tileFlags>>1u;
        gBoundaryPrimaryTiles[gid.y*((screenDim.x+7u)/8u)+gid.x]=tile;
    }
}
