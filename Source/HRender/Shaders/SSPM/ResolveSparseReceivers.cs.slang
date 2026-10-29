#include "Surface.slangh"
cbuffer PerFrame
{
    uint2 screenDim; uint capacity;
    float3 cameraPosition, cameraU, cameraV, cameraW;
};
RWTexture2D<uint> gRareOwners;
Texture2D<float4> gTerminalPosition,gTerminalNormal;
Texture2D<uint2> gTerminalSurface;
RWStructuredBuffer<GameSparseReceiver> gRareReceivers;
RWStructuredBuffer<uint> gAllocator;
RWStructuredBuffer<uint> gRareTiles;
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(any(id.xy>=screenDim)) return;
    uint owner=gRareOwners[id.xy];
    if(owner==0xffffffffu) return;
    owner&=0x7fffffffu;
    uint2 source=uint2(owner%screenDim.x,owner/screenDim.x);
    float4 n=gTerminalNormal[source];
    float3 p;
    if(!gamePlaneSample(id.xy,screenDim,cameraPosition,cameraU,cameraV,cameraW,
        gTerminalPosition[source].xyz,n.xyz,p)) {gRareOwners[id.xy]=0xffffffffu;return;}
    uint slot;
    InterlockedAdd(gAllocator[0],1u,slot);
    if(slot>=capacity)
    {InterlockedAdd(gAllocator[1],1u);gRareOwners[id.xy]=0xffffffffu;return;}
    GameSparseReceiver r={};
    r.position=p;r.footprint=n.w;r.normal=n.xyz;r.instanceID=gTerminalSurface[source].x;
    gRareReceivers[slot]=r;
    gRareOwners[id.xy]=slot;
    // The mask is a current-frame query accelerator, never a radiance cache.
    uint2 tileMin = uint2(max(int2(id.xy)-int2(4),int2(0)))/8u;
    uint2 tileMax = min(id.xy+4u,screenDim-1u)/8u;
    uint tileWidth = (screenDim.x+7u)/8u;
    for (uint y=tileMin.y; y<=tileMax.y; ++y)
    for (uint x=tileMin.x; x<=tileMax.x; ++x) InterlockedOr(gRareTiles[y*tileWidth+x],1u);
}
