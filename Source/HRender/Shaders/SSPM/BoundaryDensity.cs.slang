#include "Boundary.slangh"
cbuffer PerFrame { uint2 screenDim; uint capacity; uint indirectRadius; };
Texture2D<float4> gPosW,gTerminalNormal,gReceiverPosition,gReceiverNormal,gPhotonRadiance;
Texture2D<uint2> gTerminalSurface,gReceiverSurface;
ByteAddressBuffer gIndirectFluxBits;
StructuredBuffer<uint> gBoundaryPageIDs,gBoundaryAllocator;
StructuredBuffer<BoundaryPatch> gBoundaryPatches;
StructuredBuffer<BoundaryCell> gBoundaryCells;
StructuredBuffer<uint2> gBoundaryDemand;
StructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
RWStructuredBuffer<float4> gBoundaryFinal;
groupshared float3 narrowFlux[484],indirectFlux[484];
groupshared float areas[484];
groupshared uint neighbors[9];

[numthreads(8,8,1)]
void main(uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID)
{
    uint page=gid.x;
    if(page>=min(capacity,gBoundaryAllocator[0])) return;
    BoundaryPatch patch=gBoundaryPatches[page];
    uint2 demand=gBoundaryDemand[patch.tableAddress];
    if(all(demand==0u)) return;
    GameReceiver r=boundaryPatchReceiver(patch);
    uint thread=tid.y*8u+tid.x;
    if(thread<9u)
    {
        int2 tile=int2(patch.tile)+int2(int(thread%3u)-1,int(thread/3u)-1);
        uint found=0xffffffffu;
        if(all(tile>=0)&&all(tile<int2((screenDim+7u)/8u)))
        {
            uint address=(uint(tile.y)*((screenDim.x+7u)/8u)+uint(tile.x))*kBoundaryLanes;
            [unroll] for(uint lane=0;lane<kBoundaryLanes;++lane)
            {
                uint other=gBoundaryPageIDs[address+lane];
                if(other==0xffffffffu) continue;
                GameReceiver s=boundaryPatchReceiver(gBoundaryPatches[other]);
                if(boundarySamePlane(r,s)) {found=other;break;}
            }
        }
        neighbors[thread]=found;
    }
    GroupMemoryBarrierWithGroupSync();
    for(uint i=thread;i<484u;i+=64u)
    {
        int2 pixel=int2(patch.tile*8u)+int2(i%22u,i/22u)-7;
        float3 narrow={},indirect={};float area=0.f;
        if(all(pixel>=0)&&all(pixel<int2(screenDim)))
        {
            if(boundaryPrimaryFast(r.position,r.normal,r.instanceID,r.footprint,pixel,screenDim,
                gBoundaryPrimaryTiles,gReceiverPosition,gReceiverNormal,gReceiverSurface))
            {
                float4 value=gPhotonRadiance[pixel];narrow=value.rgb;area=value.w;
                indirect=asfloat(gIndirectFluxBits.Load3((uint(pixel.y)*screenDim.x+uint(pixel.x))*12u));
            }
            else
            {
                int2 tile=pixel/8-int2(patch.tile)+1;
                uint other=neighbors[uint(tile.y)*3u+uint(tile.x)];
                if(other!=0xffffffffu)
                {
                    BoundaryCell cell=gBoundaryCells[other*64u+(uint(pixel.y)%8u)*8u+uint(pixel.x)%8u];
                    narrow=asfloat(cell.narrowBits);indirect=asfloat(cell.indirectBits);area=cell.area;
                }
            }
        }
        narrowFlux[i]=narrow;indirectFlux[i]=indirect;areas[i]=area;
    }
    GroupMemoryBarrierWithGroupSync();
    if((demand[thread/32u]&(1u<<(thread%32u)))==0u) return;
    uint center=(tid.y+7u)*22u+tid.x+7u;
    float3 narrow={},indirect={};float narrowArea=0.f,indirectArea=0.f;
    [loop] for(int y=-7;y<=7;++y)
    [loop] for(int x=-7;x<=7;++x)
    {
        uint q=uint(int(center)+y*22+x);
        if(abs(x)<=int(indirectRadius) && abs(y)<=int(indirectRadius)) {indirect+=indirectFlux[q];indirectArea+=areas[q];}
        if(abs(x)<=3 && abs(y)<=3) {narrow+=narrowFlux[q];narrowArea+=areas[q];}
    }
    float3 result=(narrowArea>0.f?narrow/narrowArea:float3(0.f))+
                  (indirectArea>0.f?indirect/indirectArea:float3(0.f));
    uint cell=page*64u+thread;
    // 查询点是已经由相机射线确认的真实终点。密度场在有限表面的边缘
    // 仍可用相邻有效接收单元的通量/面积求值，不要求双线性网格中心恰好
    // 落在三角形内；不存在的接收单元依然不沉积、不贡献几何面积。
    gBoundaryFinal[cell]=float4(result,narrowArea+indirectArea);
}
