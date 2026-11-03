#include "Boundary.slangh"

cbuffer PerFrame { uint capacity; uint2 screenDim; float4x4 viewProjMat; float3 chartCenter; float chartSide; };
StructuredBuffer<uint> gBoundaryAllocator;
StructuredBuffer<BoundaryPatch> gBoundaryPatches;
StructuredBuffer<BoundaryCell> gBoundaryCells;
StructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
RWStructuredBuffer<float4> gGlobalPageFluxArea;
groupshared float4 samples[64];

// 用本帧已分类的可见接收面约束粗层。被方块遮住的墙和混合轮廓块只用细层。
bool visibleOnPlane(BoundaryPatch patch, uint2 cell)
{
    uint resolution, face, row;
    boundaryChartFrame(cell,resolution,face,row);
    float3 u,v,axis;
    boundaryCubeAxes(face,u,v,axis);
    float2 uv=(float2(cell.x,cell.y-row)+.5f)/float(resolution)-.5f;
    float3 world=chartCenter+(u*uv.x-v*uv.y)*chartSide;
    world+=axis*(dot(patch.position-world,patch.normal)/dot(axis,patch.normal));
    float4 h=mul(viewProjMat,float4(world,1.f));
    if (h.w<=0.f) return false;
    float3 ndc=h.xyz/h.w;
    float2 screen=ndc.xy*float2(.5f,-.5f)+.5f;
    if (any(screen<0.f) || any(screen>=1.f) || ndc.z<0.f || ndc.z>1.f) return false;
    uint2 tile=uint2(screen*float2(screenDim))/8u;
    BoundaryPrimaryTile primary=gBoundaryPrimaryTiles[tile.y*((screenDim.x+7u)/8u)+tile.x];
    return primary.valid!=0u && primary.instanceID==patch.instanceID && dot(patch.normal,primary.normal)>.9999f &&
           abs(dot(world,primary.normal)-primary.planeDistance)<=max(2e-5f,patch.footprint*.05f);
}

// 一个父单元覆盖一个真实的 8×8 表面块。没有光子到达的有效单元仍贡献面积。
[numthreads(64,1,1)]
void pool(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint page = group.x;
    if (page >= min(capacity, gBoundaryAllocator[0])) return;
    BoundaryPatch patch = gBoundaryPatches[page];
    if (!boundaryWorldPatch(patch, screenDim) || !boundaryNearPixel(patch.tile * 8u)) return;
    BoundaryCell cell = gBoundaryCells[page * 64u + lane];
    uint2 coordinate=patch.tile*8u+uint2(lane%8u,lane/8u);
    samples[lane] = cell.area>0.f && visibleOnPlane(patch,coordinate) ? float4(asfloat(cell.indirectBits), cell.area) : float4(0.f);
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint stride = 32u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride) samples[lane] += samples[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) gGlobalPageFluxArea[page] = samples[0];
}
