#include "Boundary.slangh"
cbuffer PerFrame { uint2 screenDim; uint capacity; float4x4 viewProjMat; float3 chartCenter; float chartSide; };
Texture2D<float4> gPosW,gTerminalNormal,gReceiverPosition,gReceiverNormal;
Texture2D<uint2> gTerminalSurface,gReceiverSurface;
RWStructuredBuffer<uint> gBoundaryOwners,gBoundaryPageIDs,gBoundaryAllocator;
RWStructuredBuffer<BoundaryPatch> gBoundaryPatches;
StructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
RWStructuredBuffer<uint2> gBoundaryDemand;

[numthreads(8,8,1)]
void tag(uint3 id:SV_DispatchThreadID)
{
    if(any(id.xy>=screenDim)) return;
    uint owner=id.y*screenDim.x+id.x;
    GameReceiver r=boundaryTerminal(owner,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
    if(!r.valid) return;
    bool world=false;
    float4 h=mul(viewProjMat,float4(r.position,1.f));
#if HRENDER_SURFACE_BOUNDARY>=3
    world=true;
    float2 gridCoordinate={};
    if(h.w>0.f && all(isfinite(h)))
    {
        float3 ndc=h.xyz/h.w;
        float2 coordinate=ndc.xy*float2(.5f,-.5f)+.5f;
        if(all(coordinate>=0.f)&&all(coordinate<1.f)&&ndc.z>=0.f&&ndc.z<=1.f)
        {
            world=false;gridCoordinate=coordinate*float2(screenDim);
            int2 primary=min(int2(coordinate*float2(screenDim)),int2(screenDim)-1);
            if(boundaryPrimaryFast(r.position,r.normal,r.instanceID,r.footprint,primary,screenDim,
                gBoundaryPrimaryTiles,gReceiverPosition,gReceiverNormal,gReceiverSurface)) return;
        }
    }
    if(world) gridCoordinate=boundaryChartCoordinate(r.position,r.normal,chartCenter,chartSide);
    int2 center=int2(gridCoordinate),base=int2(floor(gridCoordinate-.5f));
    if(world) r.footprint=boundaryChartFootprint(r.normal,chartSide);
#else
    if(h.w<=0.f || !all(isfinite(h))) return;
    float3 ndc=h.xyz/h.w;
    float2 coordinate=ndc.xy*float2(.5f,-.5f)+.5f;
    if(any(coordinate<0.f)||any(coordinate>=1.f)||ndc.z<0.f||ndc.z>1.f) return;
    int2 base=int2(floor(coordinate*float2(screenDim)-.5f));
    int2 center=min(int2(coordinate*float2(screenDim)),int2(screenDim)-1);
    if(boundaryPrimaryFast(r.position,r.normal,r.instanceID,r.footprint,center,screenDim,
        gBoundaryPrimaryTiles,gReceiverPosition,gReceiverNormal,gReceiverSurface)) return;
#endif
    InterlockedAdd(gBoundaryAllocator[3],1u);
    int2 tile=center/8;
    int2 dimensions=int2((boundaryGridDimensions(screenDim,world)+7u)/8u);
    // 7/8 像素间接核与双线性 halo；相邻块也建立真实几何接收单元。
    [loop] for(int y=-1;y<=1;++y)
    [loop] for(int x=-1;x<=1;++x)
    {
        int2 t=tile+int2(x,y);
        if(!boundaryPatchPixelValid(t*8,tile*8,screenDim,world)) continue;
        if(!world)
        {
            BoundaryPrimaryTile primary=gBoundaryPrimaryTiles[uint(t.y)*uint(dimensions.x)+uint(t.x)];
            if(primary.valid!=0u && primary.instanceID==r.instanceID && dot(primary.normal,r.normal)>.9999f &&
                abs(dot(r.position,primary.normal)-primary.planeDistance)<=max(2e-5f,r.footprint*.05f)) continue;
        }
        uint address=boundaryPatchAddress(uint2(t*8),screenDim,world);
        uint stored=0xffffffffu;
        uint slots=world?kBoundaryWorldLanes:kBoundaryLanes;
        [unroll] for(uint lane=0;lane<(HRENDER_SURFACE_BOUNDARY>=3?kBoundaryWorldLanes:kBoundaryLanes);++lane)
        {
            if(lane>=slots) break;
            uint previous;
            InterlockedCompareExchange(gBoundaryOwners[address+lane],0xffffffffu,owner,previous);
            if(previous==0xffffffffu) {stored=address+lane;break;}
            GameReceiver other=boundaryTerminal(previous,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
            if(boundarySamePlane(r,other)) {InterlockedMin(gBoundaryOwners[address+lane],owner);stored=address+lane;break;}
        }
        if(stored==0xffffffffu) InterlockedAdd(gBoundaryAllocator[1],1u);
        else
        {
            [unroll] for(int qy=0;qy<2;++qy)
            [unroll] for(int qx=0;qx<2;++qx)
            {
                int2 q=boundaryClampPatchPixel(base+int2(qx,qy),center,screenDim,world);
                if(all(q/8==t))
                {
                    uint bit=(uint(q.y)%8u)*8u+uint(q.x)%8u;
                    InterlockedOr(gBoundaryDemand[stored][bit/32u],1u<<(bit%32u));
                }
            }
        }
    }
}

[numthreads(64,1,1)]
void allocate(uint3 id:SV_DispatchThreadID)
{
    bool world=false;
    uint count=boundaryWorldBase(screenDim);
#if HRENDER_SURFACE_BOUNDARY>=3
    world=id.x>=count;
    count+=(kBoundaryCubeSide/8u)*(6u*kBoundaryCubeSide/8u)*kBoundaryWorldLanes;
#endif
    uint2 dimensions=(boundaryGridDimensions(screenDim,world)+7u)/8u;
    uint tilesX=dimensions.x;
    if(id.x>=count) return;
    uint owner=gBoundaryOwners[id.x];
    if(owner==0xffffffffu) return;
    uint page;
    InterlockedAdd(gBoundaryAllocator[0],1u,page);
    if(page>=capacity) {InterlockedAdd(gBoundaryAllocator[4],1u);return;}
    if(world) InterlockedOr(gBoundaryAllocator[2],1u);
    gBoundaryPageIDs[id.x]=page;
    uint tile=(id.x-(world?boundaryWorldBase(screenDim):0u))/(world?kBoundaryWorldLanes:kBoundaryLanes);
    GameReceiver r=boundaryTerminal(owner,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
#if HRENDER_SURFACE_BOUNDARY>=3
    if(world) r.footprint=boundaryChartFootprint(r.normal,chartSide);
#endif
    BoundaryPatch patch;patch.tile=uint2(tile%tilesX,tile/tilesX);patch.owner=owner;patch.tableAddress=id.x;
    patch.position=r.position;patch.normal=r.normal;patch.instanceID=r.instanceID;patch.footprint=r.footprint;
    gBoundaryPatches[page]=patch;
}
