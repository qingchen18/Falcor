#include "Boundary.slangh"
cbuffer PerFrame { uint2 screenDim; uint capacity; float4x4 viewProjMat; };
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
    float4 h=mul(viewProjMat,float4(r.position,1.f));
    if(h.w<=0.f || !all(isfinite(h))) return;
    float3 ndc=h.xyz/h.w;
    float2 coordinate=ndc.xy*float2(.5f,-.5f)+.5f;
    if(any(coordinate<0.f)||any(coordinate>=1.f)||ndc.z<0.f||ndc.z>1.f) return;
    int2 base=int2(floor(coordinate*float2(screenDim)-.5f));
    int2 center=min(int2(coordinate*float2(screenDim)),int2(screenDim)-1);
    if(boundaryPrimaryFast(r.position,r.normal,r.instanceID,r.footprint,center,screenDim,
        gBoundaryPrimaryTiles,gReceiverPosition,gReceiverNormal,gReceiverSurface)) return;
    InterlockedAdd(gBoundaryAllocator[3],1u);
    int2 tile=int2(coordinate*float2(screenDim))/8;
    int2 dimensions=int2((screenDim+7u)/8u);
    // 7 像素间接核与双线性 halo；相邻块也建立真实几何接收单元。
    [loop] for(int y=-1;y<=1;++y)
    [loop] for(int x=-1;x<=1;++x)
    {
        int2 t=tile+int2(x,y);
        if(any(t<0)||any(t>=dimensions)) continue;
        BoundaryPrimaryTile primary=gBoundaryPrimaryTiles[uint(t.y)*uint(dimensions.x)+uint(t.x)];
        if(primary.valid!=0u && primary.instanceID==r.instanceID && dot(primary.normal,r.normal)>.9999f &&
            abs(dot(r.position,primary.normal)-primary.planeDistance)<=max(2e-5f,r.footprint*.05f)) continue;
        uint address=(uint(t.y)*uint(dimensions.x)+uint(t.x))*kBoundaryLanes;
        uint stored=0xffffffffu;
        [unroll] for(uint lane=0;lane<kBoundaryLanes;++lane)
        {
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
                int2 q=clamp(base+int2(qx,qy),int2(0),int2(screenDim)-1);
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
    uint tilesX=(screenDim.x+7u)/8u;
    uint count=tilesX*((screenDim.y+7u)/8u)*kBoundaryLanes;
    if(id.x>=count) return;
    uint owner=gBoundaryOwners[id.x];
    if(owner==0xffffffffu) return;
    uint page;
    InterlockedAdd(gBoundaryAllocator[0],1u,page);
    if(page>=capacity) {InterlockedAdd(gBoundaryAllocator[4],1u);return;}
    gBoundaryPageIDs[id.x]=page;
    uint tile=id.x/kBoundaryLanes;
    GameReceiver r=boundaryTerminal(owner,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
    BoundaryPatch patch;patch.tile=uint2(tile%tilesX,tile/tilesX);patch.owner=owner;patch.tableAddress=id.x;
    patch.position=r.position;patch.normal=r.normal;patch.instanceID=r.instanceID;patch.footprint=r.footprint;
    gBoundaryPatches[page]=patch;
}
