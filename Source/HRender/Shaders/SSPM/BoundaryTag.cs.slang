#include "Boundary.slangh"
#if HRENDER_PLANAR_GLOBAL
#include "PlanarGlobalAtlas.slangh"
#endif
cbuffer PerFrame { uint2 screenDim; uint capacity; float4x4 viewProjMat; float3 chartCenter; float chartSide; uint allocationDomain; uint cacheGeneration; };
Texture2D<float4> gPosW,gTerminalNormal,gReceiverPosition,gReceiverNormal;
Texture2D<uint2> gTerminalSurface,gReceiverSurface;
#if HRENDER_SURFACE_BOUNDARY >= 6
Texture2D<float4> gCameraPath;
#endif
RWStructuredBuffer<uint> gBoundaryOwners,gBoundaryPageIDs,gBoundaryAllocator;
RWStructuredBuffer<BoundaryPatch> gBoundaryPatches;
StructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
RWStructuredBuffer<uint2> gBoundaryDemand;
#if HRENDER_INDEXED_BOUNDARY_DEPOSITS
RWStructuredBuffer<uint> gBoundaryDepositKeys;
#endif

uint claimBoundaryPage(uint address, uint slots, uint owner, GameReceiver receiver)
{
    [unroll] for (uint lane = 0; lane < (HRENDER_SURFACE_BOUNDARY >= 3 ? kBoundaryWorldLanes : kBoundaryLanes); ++lane)
    {
        if (lane >= slots) break;
        uint slot = address + lane;
        uint previous;
#if HRENDER_GLOBAL_PAGE_HALO
        // Once installed, owners only decrease. A populated slot doesn't
        // need another compare-exchange, and a higher owner can't replace it.
        previous = gBoundaryOwners[slot];
        if (previous == 0xffffffffu)
#endif
            InterlockedCompareExchange(gBoundaryOwners[slot], 0xffffffffu, owner, previous);
        if (previous == 0xffffffffu) return slot;
        GameReceiver other = boundaryTerminal(previous & ~kGrazingReceiverBit, screenDim, gPosW, gTerminalNormal, gTerminalSurface);
        if (!boundarySamePlane(receiver, other)) continue;
#if HRENDER_GLOBAL_PAGE_HALO
        if (owner < previous)
#endif
            InterlockedMin(gBoundaryOwners[slot], owner);
        return slot;
    }
    return 0xffffffffu;
}

void markBoundaryDemand(uint slot, int2 tile, int2 base, int2 center, bool world)
{
    [unroll] for (int y = 0; y < 2; ++y)
    [unroll] for (int x = 0; x < 2; ++x)
    {
        int2 pixel = boundaryClampPatchPixel(base + int2(x, y), center, screenDim, world);
        if (all(pixel / 8 == tile))
        {
            uint bit = (uint(pixel.y) % 8u) * 8u + uint(pixel.x) % 8u;
            InterlockedOr(gBoundaryDemand[slot][bit / 32u], 1u << (bit % 32u));
        }
    }
}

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
        uint slots=world?kBoundaryWorldLanes:kBoundaryLanes;
        uint stored = claimBoundaryPage(address, slots, owner, r);
        if(stored==0xffffffffu) InterlockedAdd(gBoundaryAllocator[1],multiplicity);
        else markBoundaryDemand(stored, t, base, center, world);
    }
}

#if HRENDER_GLOBAL_PAGE_HALO
bool registerNearSeed(uint owner, GameReceiver receiver, float2 coordinate, uint multiplicity)
{
    int2 center = int2(coordinate);
    if (any(center < 0) || any(center >= int2(boundaryGridDimensions(screenDim, true)))) return false;
    int2 tile = center / 8;
    receiver.footprint = boundaryChartFootprint(receiver.normal, chartSide, true);
    uint address = boundaryPatchAddress(uint2(center), screenDim, true);
    uint slot = claimBoundaryPage(address, kBoundaryWorldLanes, owner, receiver);
    if (slot == 0xffffffffu) return false;

    // Before allocation the page-ID buffer is a read-only seed list for
    // expandNear. Only exactly coplanar centers may share an expansion.
    uint seed = gBoundaryPageIDs[slot];
    if (seed == 0xffffffffu)
        InterlockedCompareExchange(gBoundaryPageIDs[slot], 0xffffffffu, owner, seed);
    if (seed != 0xffffffffu)
    {
        GameReceiver other = boundaryTerminal(seed & ~kGrazingReceiverBit, screenDim, gPosW, gTerminalNormal, gTerminalSurface);
        if (other.instanceID != receiver.instanceID || any(other.normal != receiver.normal) ||
            dot(other.position - receiver.position, receiver.normal) != 0.f) return false;
        if (owner < seed) InterlockedMin(gBoundaryPageIDs[slot], owner);
    }

    int2 base = int2(floor(coordinate - .5f));
    int2 first = boundaryClampPatchPixel(base, center, screenDim, true) / 8;
    int2 last = boundaryClampPatchPixel(base + 1, center, screenDim, true) / 8;
    for (int y = first.y; y <= last.y; ++y)
    for (int x = first.x; x <= last.x; ++x)
    {
        int2 target = int2(x, y);
        uint targetSlot = slot;
        if (any(target != tile))
            targetSlot = claimBoundaryPage(boundaryPatchAddress(uint2(target * 8), screenDim, true),
                                           kBoundaryWorldLanes, owner, receiver);
        if (targetSlot == 0xffffffffu) InterlockedAdd(gBoundaryAllocator[1], multiplicity);
        else markBoundaryDemand(targetSlot, target, base, center, true);
    }
    return true;
}

[numthreads(64, 1, 1)]
void expandNear(uint3 id : SV_DispatchThreadID)
{
    const uint across = kBoundaryNearCubeSide / 8u;
    const uint rowBase = 6u * kBoundaryCubeSide;
    if (id.x >= 6u * across * across * kBoundaryWorldLanes) return;
    uint firstNear = boundaryPatchAddress(uint2(0u, rowBase), screenDim, true);
    uint owner = gBoundaryPageIDs[firstNear + id.x];
    if (owner == 0xffffffffu) return;

    uint index = id.x / kBoundaryWorldLanes;
    int2 tile = int2(index % across, index / across + rowBase / 8u);
    GameReceiver receiver = boundaryTerminal(owner & ~kGrazingReceiverBit, screenDim, gPosW, gTerminalNormal, gTerminalSurface);
    receiver.footprint = boundaryChartFootprint(receiver.normal, chartSide, true);
    [loop] for (int y = -1; y <= 1; ++y)
    [loop] for (int x = -1; x <= 1; ++x)
    {
        int2 target = tile + int2(x, y);
        if ((x == 0 && y == 0) || !boundaryPatchPixelValid(target * 8, tile * 8, screenDim, true)) continue;
        uint slot = claimBoundaryPage(boundaryPatchAddress(uint2(target * 8), screenDim, true),
                                      kBoundaryWorldLanes, owner, receiver);
        if (slot == 0xffffffffu) InterlockedAdd(gBoundaryAllocator[1], 1u);
    }
}
#endif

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
#if HRENDER_GLOBAL_PAGE_HALO
    if (registerNearSeed(representative | ownerFlag, selected, coordinate, multiplicity)) return;
#endif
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
#if HRENDER_GLOBAL_REFRACTED_SUPPORT
    else if (primary)
    {
        // 新增块只用于后续 Global 的密度估计，优先级与掠射补充块相同。
        ownerFlag = kGrazingReceiverBit;
        near = boundaryRefractedGlobalWeight(r, id.xy, chartSide, screenDim, gPosW, gTerminalNormal,
                                             gTerminalSurface, gCameraPath) > 0.f;
    }
#endif
#endif
#endif
#endif
#if HRENDER_PLANAR_GLOBAL
    if (globalAtlasSupports(r.instanceID)) near = false;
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
#if HRENDER_INDEXED_BOUNDARY_DEPOSITS
    InterlockedOr(gBoundaryDepositKeys[id.x / 4u], boundaryInstanceKey(r.instanceID) << ((id.x % 4u) * 8u));
#endif
#if HRENDER_SURFACE_BOUNDARY>=3
    if(world) r.footprint=boundaryChartFootprint(r.normal,chartSide,near);
#endif
    BoundaryPatch patch;patch.tile=uint2(tile%tilesX,tile/tilesX);patch.owner=owner;patch.tableAddress=id.x;
    patch.position=r.position;patch.normal=r.normal;patch.instanceID=r.instanceID;patch.footprint=r.footprint;
    gBoundaryPatches[page]=patch;
}

#if HRENDER_BOUNDARY_GEOMETRY_CACHE
RWStructuredBuffer<BoundaryGeometryCacheEntry> gBoundaryGeometryCache;
RWStructuredBuffer<uint> gBoundaryCacheFlags, gBoundaryCacheCounters;

[numthreads(64, 1, 1)]
void prepareGeometryCache(uint3 id : SV_DispatchThreadID)
{
    uint page = id.x;
    if (page >= min(capacity, gBoundaryAllocator[0])) return;
    BoundaryPatch patch = gBoundaryPatches[page];
    if (!boundaryWorldPatch(patch, screenDim))
    {
        gBoundaryCacheFlags[page] = 0u;
        return;
    }

    uint slot = patch.tableAddress - boundaryWorldBase(screenDim);
    uint4 geometry = uint4(asuint(patch.normal), patch.instanceID);
    uint plane = asuint(dot(patch.normal, patch.position));
    BoundaryGeometryCacheEntry entry = gBoundaryGeometryCache[slot];
    bool reused = entry.generation == cacheGeneration && entry.plane == plane && all(entry.geometry == geometry);
    gBoundaryCacheFlags[page] = reused ? 2u : 1u;
    if (!reused)
    {
        BoundaryGeometryCacheEntry reset = {geometry, plane, cacheGeneration, uint2(0u)};
        gBoundaryGeometryCache[slot] = reset;
    }
    uint reuseCount = WaveActiveCountBits(reused);
    uint rebuildCount = WaveActiveCountBits(!reused);
    if (WaveIsFirstLane())
    {
        if (reuseCount) InterlockedAdd(gBoundaryCacheCounters[0], reuseCount);
        if (rebuildCount) InterlockedAdd(gBoundaryCacheCounters[1], rebuildCount);
    }
}
#endif
