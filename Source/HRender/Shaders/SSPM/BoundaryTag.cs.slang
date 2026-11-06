#include "Boundary.slangh"
cbuffer PerFrame { uint2 screenDim; uint capacity; float4x4 viewProjMat; float3 chartCenter; float chartSide; uint allocationDomain; };
Texture2D<float4> gPosW,gTerminalNormal,gReceiverPosition,gReceiverNormal;
Texture2D<uint2> gTerminalSurface,gReceiverSurface;
#if HRENDER_SURFACE_BOUNDARY >= 6
Texture2D<float4> gCameraPath;
#endif
RWStructuredBuffer<uint> gBoundaryOwners,gBoundaryPageIDs,gBoundaryAllocator;
RWStructuredBuffer<BoundaryPatch> gBoundaryPatches;
StructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
RWStructuredBuffer<uint2> gBoundaryDemand;

void registerReceiver(uint owner,GameReceiver r,bool world,float2 gridCoordinate,bool near,uint multiplicity=1u)
{
    int2 center=int2(gridCoordinate),base=int2(floor(gridCoordinate-.5f));
    if(world) r.footprint=boundaryChartFootprint(r.normal,chartSide,near);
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
            GameReceiver other=boundaryTerminal(previous & ~kGrazingReceiverBit,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
            if(boundarySamePlane(r,other)) {InterlockedMin(gBoundaryOwners[address+lane],owner);stored=address+lane;break;}
        }
        if(stored==0xffffffffu) InterlockedAdd(gBoundaryAllocator[1],multiplicity);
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

#if HRENDER_SURFACE_BOUNDARY == 7
void registerNearWave(uint owner,GameReceiver r,float2 coordinate,uint2 local,uint ownerFlag)
{
    // 仅合并注册输入完全一致的平面/格点；不读取光子、颜色或历史。
    // center/base共同决定四个双线性需求格，不能只按8x8块合并。
    int2 center=int2(coordinate),base=int2(floor(coordinate-.5f));
    uint centerKey=uint(center.y)*kBoundaryNearCubeSide+uint(center.x);
    uint baseKey=uint(base.y+1)*(kBoundaryNearCubeSide+2u)+uint(base.x+1);
    uint4 mask=WaveMatch(uint4(centerKey,baseKey,r.instanceID,asuint(r.normal.x))) &
        WaveMatch(uint4(asuint(r.normal.y),asuint(r.normal.z),asuint(dot(r.position,r.normal)),ownerFlag));
    uint index=local.y*8u+local.x;
    uint bit=1u<<(index&31u);
    uint2 own=index<32u?uint2(bit,0u):uint2(0u,bit);
    uint2 members=WaveMultiPrefixBitOr(own,mask)|own;
    uint last=mask.w!=0u?96u+firstbithigh(mask.w):mask.z!=0u?64u+firstbithigh(mask.z):
        mask.y!=0u?32u+firstbithigh(mask.y):firstbithigh(mask.x);
    if(WaveGetLaneIndex()!=last) return;
    // 用组内位置位图找真正最小owner，不假设硬件lane按屏幕像素排序。
    uint minimum=members.x!=0u?firstbitlow(members.x):32u+firstbitlow(members.y);
    uint groupBase=owner-local.y*screenDim.x-local.x;
    uint representative=groupBase+(minimum/8u)*screenDim.x+minimum%8u;
    GameReceiver selected=boundaryTerminal(representative,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
    uint multiplicity=countbits(mask.x)+countbits(mask.y)+countbits(mask.z)+countbits(mask.w);
    registerReceiver(representative|ownerFlag,selected,true,coordinate,true,multiplicity);
}
#endif

[numthreads(8,8,1)]
void tag(uint3 id:SV_DispatchThreadID)
{
    if(any(id.xy>=screenDim)) return;
    uint owner=id.y*screenDim.x+id.x;
    GameReceiver r=boundaryTerminal(owner,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
    if(!r.valid) return;
    bool world=false,primary=false,near=false;
    float2 gridCoordinate={};
    float4 h=mul(viewProjMat,float4(r.position,1.f));
#if HRENDER_SURFACE_BOUNDARY>=3
    world=true;
    if(h.w>0.f && all(isfinite(h)))
    {
        float3 ndc=h.xyz/h.w;
        float2 coordinate=ndc.xy*float2(.5f,-.5f)+.5f;
        if(all(coordinate>=0.f)&&all(coordinate<1.f)&&ndc.z>=0.f&&ndc.z<=1.f)
        {
            world=false;gridCoordinate=coordinate*float2(screenDim);
            int2 pixel=min(int2(gridCoordinate),int2(screenDim)-1);
            primary=boundaryPrimaryFast(r.position,r.normal,r.instanceID,r.footprint,pixel,screenDim,
                gBoundaryPrimaryTiles,gReceiverPosition,gReceiverNormal,gReceiverSurface);
        }
    }
#if HRENDER_SURFACE_BOUNDARY >= 6
    // 仅首次漫反射终点与针孔像素具有本阶段使用的几何足迹关系。
    // 折射/镜面后的终点沿用V2，不能用错误的针孔尺度触发过量细化。
    bool firstDiffuse=gCameraPath[id.xy].x<1.5f;
    float nearWeight=firstDiffuse ? boundaryNearWeight(r,chartSide,viewProjMat) : 0.f;
    near=nearWeight>0.f;
    uint ownerFlag=0u;
#if HRENDER_SURFACE_BOUNDARY == 7
    near=near && primary;
#if HRENDER_ADAPTIVE_GUIDE
    // 每个 8×8 块只投一个几何样本，在普通接收面提前返回之前统计分母。
    if(all((id.xy & 7u)==0u))
    {
        InterlockedAdd(gBoundaryAllocator[5],1u);
        if(near) InterlockedAdd(gBoundaryAllocator[6],uint(round(nearWeight*255.f)));
    }
#endif
#if HRENDER_CAUSTIC_FOOTPRINT
    if (firstDiffuse && primary)
    {
        ownerFlag=near ? 0u : kGrazingReceiverBit;
        near=boundaryGlobalWeight(r,chartSide,viewProjMat,screenDim,nearWeight)>0.f;
    }
#endif
#endif
#endif
    if(primary && !near) return;
    if(world) gridCoordinate=boundaryChartCoordinate(r.position,r.normal,chartCenter,chartSide);
#else
    if(h.w<=0.f || !all(isfinite(h))) return;
    float3 ndc=h.xyz/h.w;
    float2 coordinate=ndc.xy*float2(.5f,-.5f)+.5f;
    if(any(coordinate<0.f)||any(coordinate>=1.f)||ndc.z<0.f||ndc.z>1.f) return;
    gridCoordinate=coordinate*float2(screenDim);
    int2 pixel=min(int2(gridCoordinate),int2(screenDim)-1);
    primary=boundaryPrimaryFast(r.position,r.normal,r.instanceID,r.footprint,pixel,screenDim,
        gBoundaryPrimaryTiles,gReceiverPosition,gReceiverNormal,gReceiverSurface);
    if(primary) return;
#endif
#if HRENDER_SURFACE_BOUNDARY == 7
    // 只合并统计计数；不改变任何接收面、需求位图或光子估计。
    uint affected=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) InterlockedAdd(gBoundaryAllocator[3],affected);
#else
    InterlockedAdd(gBoundaryAllocator[3],1u);
#endif
    // 原屏内/512世界表示独立保留，近景域不足时仍可回退到原有几何估计。
    if(!primary) registerReceiver(owner,r,world,gridCoordinate,false);
#if HRENDER_SURFACE_BOUNDARY >= 6
    if(near)
    {
        float2 nearCoordinate=boundaryChartCoordinate(r.position,r.normal,chartCenter,chartSide,true);
#if HRENDER_SURFACE_BOUNDARY == 7
        registerNearWave(owner,r,nearCoordinate,id.xy&uint2(7u),ownerFlag);
#else
        registerReceiver(owner,r,true,nearCoordinate,true);
#endif
    }
#endif
}

[numthreads(64,1,1)]
void allocate(uint3 id:SV_DispatchThreadID)
{
    bool world=false;
    uint count=boundaryWorldBase(screenDim);
#if HRENDER_SURFACE_BOUNDARY>=3
    world=id.x>=count;
    uint2 worldDimensions=boundaryGridDimensions(screenDim,true)/8u;
    count+=worldDimensions.x*worldDimensions.y*kBoundaryWorldLanes;
#endif
    uint2 dimensions=(boundaryGridDimensions(screenDim,world)+7u)/8u;
    uint tilesX=dimensions.x;
    if(id.x>=count) return;
    uint owner=gBoundaryOwners[id.x];
    if(owner==0xffffffffu) return;
    uint tile=(id.x-(world?boundaryWorldBase(screenDim):0u))/(world?kBoundaryWorldLanes:kBoundaryLanes);
    bool near=world && boundaryNearPixel(uint2(tile%tilesX,tile/tilesX)*8u);
#if HRENDER_SURFACE_BOUNDARY >= 6
    // 两次分配之间有显式UAV屏障，近景需求不能挤占原有接收表示。
    uint domain=near ? ((owner&kGrazingReceiverBit)!=0u?2u:1u) : 0u;
    if(domain!=allocationDomain) return;
#endif
    uint page;
    InterlockedAdd(gBoundaryAllocator[0],1u,page);
    if(page>=capacity) {InterlockedAdd(gBoundaryAllocator[4],1u);return;}
    gBoundaryPageIDs[id.x]=page;
    if(world) InterlockedOr(gBoundaryAllocator[2],near?2u:1u);
    GameReceiver r=boundaryTerminal(owner & ~kGrazingReceiverBit,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
#if HRENDER_SURFACE_BOUNDARY>=3
    if(world) r.footprint=boundaryChartFootprint(r.normal,chartSide,near);
#endif
    BoundaryPatch patch;patch.tile=uint2(tile%tilesX,tile/tilesX);patch.owner=owner;patch.tableAddress=id.x;
    patch.position=r.position;patch.normal=r.normal;patch.instanceID=r.instanceID;patch.footprint=r.footprint;
    gBoundaryPatches[page]=patch;
}
