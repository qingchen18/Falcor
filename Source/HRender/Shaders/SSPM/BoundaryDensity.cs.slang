#include "Boundary.slangh"
#if HRENDER_PLANAR_GLOBAL
#include "PlanarGlobalAtlas.slangh"
#endif
#include "PhotonKernel.slangh"
#ifndef HRENDER_BOUNDARY_DOMAIN
#define HRENDER_BOUNDARY_DOMAIN 0
#endif
cbuffer PerFrame { uint2 screenDim; uint capacity; uint indirectRadius;
    float4x4 viewProjMat; float3 chartCenter; float chartSide; };
Texture2D<float4> gPosW,gTerminalNormal,gReceiverPosition,gReceiverNormal,gPhotonRadiance;
Texture2D<uint2> gTerminalSurface,gReceiverSurface;
ByteAddressBuffer gIndirectFluxBits;
StructuredBuffer<uint> gBoundaryPageIDs,gBoundaryAllocator;
StructuredBuffer<BoundaryPatch> gBoundaryPatches;
StructuredBuffer<BoundaryCell> gBoundaryCells;
StructuredBuffer<uint2> gBoundaryDemand;
StructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
RWStructuredBuffer<float4> gBoundaryFinal;
#if HRENDER_FULL_TERMINAL_FIELD
ByteAddressBuffer gFieldState;
#endif
groupshared float3 narrowFlux[kDensityWidth*kDensityWidth],indirectFlux[kDensityWidth*kDensityWidth];
groupshared float areas[kDensityWidth*kDensityWidth];
groupshared uint neighbors[9];
#if HRENDER_SURFACE_BOUNDARY == 4 || HRENDER_SURFACE_BOUNDARY >= 6
groupshared float4 indirectHorizontal[8u*kDensityWidth];
#endif
#if HRENDER_SURFACE_GLOBAL && HRENDER_BOUNDARY_DOMAIN == 2
StructuredBuffer<float4> gGlobalPageFluxArea;
groupshared float4 parentFluxArea[25];
groupshared float3 firstBounceHorizontal[8u*kDensityWidth];

// 在粗表面格上做 [1,2,1]/4 卷积，并在相邻格心之间连续插值。
float4 parentWeights(float f)
{
    return .25f * float4(1.f-f, 2.f-f, 1.f+f, f);
}

float4 coarseIndirect(uint2 local, float fullPageArea, out float confidence)
{
    float2 p = (float2(local) + .5f) / 8.f - .5f;
    int2 base = int2(floor(p)) + 1;
    float4 wx = parentWeights(frac(p.x)), wy = parentWeights(frac(p.y));
    float4 total = {};
    float fullSupport = 0.f;
    [unroll] for (int y = 0; y < 4; ++y)
    [unroll] for (int x = 0; x < 4; ++x)
    {
        float4 parent = parentFluxArea[(base.y+y)*5+base.x+x];
        float w = wx[x]*wy[y];
        if (parent.w >= .999f*fullPageArea)
        {
            total += w*parent;
            fullSupport += w;
        }
    }
    // 缺块、有限表面或分配失败都减小几何置信度；权重与光子颜色、命中数无关。
    confidence = smoothstep(.92f, .995f, fullSupport);
    return total;
}
#endif

// 世界格与针孔像素之间的局部雅可比。用其逆矩阵的行长将原核的
// 二阶矩换算到世界图两轴，不能把相同格数误认为相同的表面带宽。
float2 worldPixelScale(BoundaryPatch patch,uint2 pixel)
{
    uint resolution,face,rowBase;boundaryChartFrame(pixel,resolution,face,rowBase);
    float3 u,v,f;boundaryCubeAxes(face,u,v,f);
    float denominator=dot(patch.normal,f);
    float cellSize=chartSide/float(resolution);
    float3 du=(u-f*dot(patch.normal,u)/denominator)*cellSize;
    float3 dv=(-v+f*dot(patch.normal,v)/denominator)*cellSize;
    float2 q=(float2(pixel.x,pixel.y-rowBase)+.5f)/float(resolution)-.5f;
    float3 position=chartCenter+(u*q.x-v*q.y)*chartSide;
    position+=f*dot(patch.normal,patch.position-position)/denominator;
    float4 h=mul(viewProjMat,float4(position,1.f));
    float4 a=mul(viewProjMat,float4(du,0.f)),b=mul(viewProjMat,float4(dv,0.f));
    if(abs(h.w)<1e-6f) return float2(1.f);
    float2 x=(a.xy*h.w-h.xy*a.w)/(h.w*h.w)*float2(screenDim)*float2(.5f,-.5f);
    float2 y=(b.xy*h.w-h.xy*b.w)/(h.w*h.w)*float2(screenDim)*float2(.5f,-.5f);
    float determinant=abs(x.x*y.y-x.y*y.x);
    if(determinant<1e-8f) return float2(1.f);
    // 有界 halo 不因掠射视角扩成无限邻域；最小带宽受单格分辨率限制。
    return clamp(float2(length(y),length(x))/determinant,float2(.01f),float2(1.f));
}

float chartKernelWeight(int offset,uint radius,float scale,bool smooth)
{
    float support=float(radius)+(smooth?1.5f:.5f);
    float halfWidth=max(.5f,support*scale);
    float a=max(float(offset)-.5f,-halfWidth),b=min(float(offset)+.5f,halfWidth);
    if(b<=a) return 0.f;
    if(!smooth) return b-a;
    float r=float(radius),s=r+1.f,target=r*(r+1.f)/3.f;
    float m2=s*(s+1.f)/3.f,m4=s*(s+1.f)*(3.f*s*s+3.f*s-1.f)/15.f;
    float coefficient=(m2-target)/(m4-target*m2);
    // 对单元覆盖积分；通量和有效面积使用完全相同的正权重。
    float actualScale=halfWidth/support;
    return max(0.f,(b-a)-coefficient*(b*b*b-a*a*a)/(3.f*actualScale*actualScale));
}

[numthreads(8,8,1)]
void main(uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID)
{
    uint page=gid.x;
    if(page>=min(capacity,gBoundaryAllocator[0])) return;
    BoundaryPatch patch=gBoundaryPatches[page];
#if HRENDER_PLANAR_GLOBAL
#if HRENDER_SSLPM_CAUSTIC
    if (globalAtlasSupports(patch.instanceID)) return;
#elif HRENDER_FULL_TERMINAL_FIELD
    if (globalAtlasSupports(patch.instanceID) && gFieldState.Load(76u) != 0u) return;
#endif
#endif
    bool world=boundaryWorldPatch(patch,screenDim);
#if HRENDER_BOUNDARY_DOMAIN == 1
    if(world) return;
#elif HRENDER_BOUNDARY_DOMAIN == 2
    if(!world) return;
#endif
    uint2 demand=gBoundaryDemand[patch.tableAddress];
    if(all(demand==0u)) return;
    GameReceiver r=boundaryPatchReceiver(patch);
    uint thread=tid.y*8u+tid.x;
#if HRENDER_SURFACE_GLOBAL && HRENDER_BOUNDARY_DOMAIN == 2
    bool nearPage = boundaryNearPixel(patch.tile*8u);
    if (nearPage && thread < 25u)
    {
        int2 tile = int2(patch.tile) + int2(thread%5u,thread/5u) - 2;
        float4 parent = {};
        if (boundaryPatchPixelValid(tile*8, int2(patch.tile)*8, screenDim, true))
        {
            uint address = boundaryPatchAddress(uint2(tile*8), screenDim, true);
            [unroll] for (uint lane=0; lane<kBoundaryWorldLanes; ++lane)
            {
                uint other = gBoundaryPageIDs[address+lane];
                if (other==0xffffffffu) continue;
                if (!boundarySamePlane(r,boundaryPatchReceiver(gBoundaryPatches[other]))) continue;
                parent = gGlobalPageFluxArea[other];
                break;
            }
        }
        parentFluxArea[thread] = parent;
    }
#endif
    if(thread<9u)
    {
        int2 tile=int2(patch.tile)+int2(int(thread%3u)-1,int(thread/3u)-1);
        uint found=0xffffffffu;
        if(boundaryPatchPixelValid(tile*8,int2(patch.tile)*8,screenDim,world))
        {
            uint address=boundaryPatchAddress(uint2(tile*8),screenDim,world);
            uint slots=world?kBoundaryWorldLanes:kBoundaryLanes;
            [unroll] for(uint lane=0;lane<(HRENDER_SURFACE_BOUNDARY>=3?kBoundaryWorldLanes:kBoundaryLanes);++lane)
            {
                if(lane>=slots) break;
                uint other=gBoundaryPageIDs[address+lane];
                if(other==0xffffffffu) continue;
                GameReceiver s=boundaryPatchReceiver(gBoundaryPatches[other]);
                if(boundarySamePlane(r,s)) {found=other;break;}
            }
        }
        neighbors[thread]=found;
    }
    GroupMemoryBarrierWithGroupSync();
    for(uint i=thread;i<kDensityWidth*kDensityWidth;i+=64u)
    {
        int2 pixel=int2(patch.tile*8u)+int2(i%kDensityWidth,i/kDensityWidth)-int(kDensityHalo);
        float3 narrow={},indirect={};float area=0.f;
        if(boundaryPatchPixelValid(pixel,int2(patch.tile)*8,screenDim,world))
        {
            if(!world && boundaryPrimaryFast(r.position,r.normal,r.instanceID,r.footprint,pixel,screenDim,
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
#if HRENDER_SURFACE_BOUNDARY == 4 || HRENDER_SURFACE_BOUNDARY >= 6
    if(world)
    {
        // 保留V1的间接Global带宽。所有行（含无输出需求的halo行）先做横向
        // 通量/面积卷积，再由输出线程纵向卷积；与原二维权重代数等价。
        for(uint i=thread;i<8u*kDensityWidth;i+=64u)
        {
            uint center=(i/8u)*kDensityWidth+(i%8u)+kDensityHalo;
            float3 flux={};float area=0.f;
#if HRENDER_SURFACE_GLOBAL && HRENDER_BOUNDARY_DOMAIN == 2
            float3 firstBounce={};
#endif
            [loop] for(int x=-int(globalKernelRadius(indirectRadius));x<=int(globalKernelRadius(indirectRadius));++x)
            {
                float weight=globalKernelWeight(x,indirectRadius);
                flux+=indirectFlux[uint(int(center)+x)]*weight;
                area+=areas[uint(int(center)+x)]*weight;
#if HRENDER_SURFACE_GLOBAL && HRENDER_BOUNDARY_DOMAIN == 2
                if (nearPage) firstBounce += narrowFlux[uint(int(center)+x)]*weight;
#endif
            }
            indirectHorizontal[i]=float4(flux,area);
#if HRENDER_SURFACE_GLOBAL && HRENDER_BOUNDARY_DOMAIN == 2
            if (nearPage) firstBounceHorizontal[i]=firstBounce;
#endif
        }
        GroupMemoryBarrierWithGroupSync();
    }
#endif
    if((demand[thread/32u]&(1u<<(thread%32u)))==0u) return;
    uint center=(tid.y+kDensityHalo)*kDensityWidth+tid.x+kDensityHalo;
    float3 narrow={},indirect={};float narrowArea=0.f,indirectArea=0.f;
    float2 scale=float2(1.f);
    int2 halo=int2(kDensityHalo);
    bool separableGlobal=false;
#if HRENDER_SURFACE_BOUNDARY>=4
    if(world)
    {
        scale=worldPixelScale(patch,patch.tile*8u+tid.xy);
#if HRENDER_SURFACE_BOUNDARY >= 6
        // 只为独立近景域设置1格半宽下限；原512世界域保留V2估计。
        if(boundaryNearPixel(patch.tile*8u+tid.xy)) scale=max(scale,float2(1.f/3.5f));
#endif
#if HRENDER_SURFACE_BOUNDARY == 4 || HRENDER_SURFACE_BOUNDARY >= 6
        separableGlobal=true;
        uint centerRow=(tid.y+kDensityHalo)*8u+tid.x;
#if HRENDER_SURFACE_GLOBAL && HRENDER_BOUNDARY_DOMAIN == 2
        float3 firstBounce={};
#endif
        [loop] for(int y=-int(globalKernelRadius(indirectRadius));y<=int(globalKernelRadius(indirectRadius));++y)
        {
            float weight=globalKernelWeight(y,indirectRadius);
            float4 row=indirectHorizontal[uint(int(centerRow)+y*8)];
            indirect+=row.xyz*weight;indirectArea+=row.w*weight;
#if HRENDER_SURFACE_GLOBAL && HRENDER_BOUNDARY_DOMAIN == 2
            if (nearPage) firstBounce += firstBounceHorizontal[uint(int(centerRow)+y*8)]*weight;
#endif
        }
#if HRENDER_SURFACE_GLOBAL && HRENDER_BOUNDARY_DOMAIN == 2
        if (nearPage)
        {
            float cellSide=chartSide/float(kBoundaryNearCubeSide);
            float3 n=abs(r.normal);
            float pageArea=64.f*cellSide*cellSide/max(max(n.x,n.y),n.z);
            float confidence;
            float4 coarse=coarseIndirect(tid.xy,pageArea,confidence);
            float4 result={};
            if (indirectArea>0.f)
            {
                float3 fine=indirect/indirectArea;
                float3 broad=coarse.w>0.f ? coarse.xyz/coarse.w : fine;
                result=float4(firstBounce/indirectArea+lerp(fine,broad,confidence),1.f+confidence);
            }
            gBoundaryFinal[page*64u+thread]=result;
            return;
        }
#endif
        halo=int2(3); // 仅剩直接/焦散的7x7细尺度估计。
#else
        // 缩到实际非零支持，避免仍遍历原来过宽的17x17世界邻域。
        float support=float(indirectRadius)+(HRENDER_SMOOTH_GLOBAL?1.5f:.5f);
        halo=min(halo,int2(ceil(max(float2(.5f),max(3.5f,support)*scale)+.5f)));
#endif
    }
#endif
    bool estimateNarrow = true;
#if HRENDER_FULL_TERMINAL_FIELD
    // 完整光束场统一在终点求值；稀疏接收面只保留 Global。
    estimateNarrow = gFieldState.Load(76u) == 0u;
#endif
    [loop] for(int y=-halo.y;y<=halo.y;++y)
    [loop] for(int x=-halo.x;x<=halo.x;++x)
    {
        uint q=uint(int(center)+y*int(kDensityWidth)+x);
        if(!separableGlobal && abs(x)<=int(globalKernelRadius(indirectRadius)) && abs(y)<=int(globalKernelRadius(indirectRadius)))
        {
            float weight=globalKernelWeight(x,indirectRadius)*globalKernelWeight(y,indirectRadius);
#if HRENDER_SURFACE_BOUNDARY == 5
            if(world) weight=chartKernelWeight(x,indirectRadius,scale.x,HRENDER_SMOOTH_GLOBAL!=0)*
                             chartKernelWeight(y,indirectRadius,scale.y,HRENDER_SMOOTH_GLOBAL!=0);
#endif
            indirect+=indirectFlux[q]*weight;indirectArea+=areas[q]*weight;
        }
        if(estimateNarrow && abs(x)<=3 && abs(y)<=3)
        {
            float weight=1.f;
#if HRENDER_SURFACE_BOUNDARY>=4
            if(world) weight=chartKernelWeight(x,3u,scale.x,false)*chartKernelWeight(y,3u,scale.y,false);
#endif
            narrow+=narrowFlux[q]*weight;narrowArea+=areas[q]*weight;
        }
    }
    float3 result=(narrowArea>0.f?narrow/narrowArea:float3(0.f))+
                  (indirectArea>0.f?indirect/indirectArea:float3(0.f));
#if HRENDER_SURFACE_BOUNDARY == 7
    // 引导版本的焦散保留主图原7x7窄核；近景域仅提供后续Global照明。
    if(world && boundaryNearPixel(patch.tile*8u+tid.xy)) result=indirectArea>0.f?indirect/indirectArea:float3(0.f);
#endif
    uint cell=page*64u+thread;
    // 查询点是已经由相机射线确认的真实终点。密度场在有限表面的边缘
    // 仍可用相邻有效接收单元的通量/面积求值，不要求双线性网格中心恰好
    // 落在三角形内；不存在的接收单元依然不沉积、不贡献几何面积。
    gBoundaryFinal[cell]=float4(result,narrowArea+indirectArea);
}
