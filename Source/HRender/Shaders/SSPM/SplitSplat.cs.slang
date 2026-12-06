#include "Surface.slangh"
#include "Boundary.slangh"
#include "PhotonKernel.slangh"
#if HRENDER_PLANAR_GLOBAL
#include "PlanarGlobalAtlas.slangh"
#endif
// Current-frame photon density estimation before camera composition. Indirect
// support is separable and restricted to the receiver surface on both axes.
// Bandwidth and normalization never depend on measured photon brightness.
cbuffer PerFrame {
    uint2 screenDim; uint gIndirectRadius; float3 gCameraPosition;
#if HRENDER_SKIP_EMPTY_DENSITY && !HRENDER_TRACK_NARROW_DEPOSITS
    uint gBeamCapacity;
#endif
#if HRENDER_CAUSTIC_FOOTPRINT
    float3 gCameraForward; float3 gPixelAxis; float gCausticWorldRadius;
#endif
};
#if HRENDER_SKIP_EMPTY_DENSITY
ByteAddressBuffer gBeamWorkArgs;
#endif

bool hasNarrowScreenFlux()
{
#if HRENDER_TRACK_NARROW_DEPOSITS
    return gBeamWorkArgs.Load(kNarrowDepositFlagOffset) != 0u;
#elif HRENDER_SKIP_EMPTY_DENSITY
    // 完整终点光束先记录全部有效焦散。只有光束缓冲溢出才写入主图窄核。
    return gBeamWorkArgs.Load(16u) > gBeamCapacity;
#else
    return true;
#endif
}
#if HRENDER_SURFACE_BOUNDARY
#define gFastDensity 1
#else
#define gFastDensity HRENDER_FAST_DENSITY
#endif
#define gDensityMode HRENDER_DENSITY_MODE
Texture2D<float4> gPosW;
Texture2D<float4> gPhotonRadiance;
ByteAddressBuffer gIndirectFluxBits;
Texture2D<float4> gReceiverPosition;
Texture2D<float4> gReceiverNormal;
Texture2D<uint2> gReceiverSurface;
Texture2D<float4> gIndirectHorizontal;
Texture2D<float4> gDirectHorizontal;
ByteAddressBuffer gBoundaryHorizontal;
RWTexture2D<float4> gHorizontalOutput;
RWTexture2D<float4> gDirectOutput;
RWByteAddressBuffer gBoundaryOutput;
RWTexture2D<float4> gPhotonRadianceFinal;
#if HRENDER_CAUSTIC_FOOTPRINT
static const int kCausticTaps = 5;

float causticRadius(uint2 pixel)
{
    float3 p=gReceiverPosition[pixel].xyz;
    float3 n=gReceiverNormal[pixel].xyz;
    float3 ray=p-gCameraPosition;
    float denom=dot(n,ray);
    if (abs(denom)<1e-9f) return 4.5f;
    // 针孔像素沿当前轴在接收平面上的微分，掠射轴覆盖更长的世界距离。
    float3 tangent=gPixelAxis-ray*(dot(n,gPixelAxis)/denom);
    float pixelLength=abs(dot(ray,gCameraForward))*length(tangent);
    return clamp(gCausticWorldRadius/max(1e-9f,pixelLength),4.5f,float(kCausticTaps));
}

float causticWeight(int offset,float radius)
{
    float q=float(offset)/radius;
    return max(0.f,1.f-q*q)/radius;
}
#else
static const int kCausticTaps = 3;
float causticRadius(uint2 pixel) {return 3.f;}
float causticWeight(int offset,float radius) {return 1.f;}
#endif
#if HRENDER_SURFACE_BOUNDARY >= 2
StructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
groupshared uint continuousPlane;

void classifyDensityGroup(uint2 tile,uint thread,bool horizontal)
{
    if(thread==0u)
    {
        uint2 dimensions=(screenDim+7u)/8u;
        BoundaryPrimaryTile center=gBoundaryPrimaryTiles[tile.y*dimensions.x+tile.x];
        bool same=center.valid!=0u;
        [unroll] for(int direction=-1;direction<=1;direction+=2)
        {
            int2 q=int2(tile)+(horizontal?int2(direction,0):int2(0,direction));
            if(any(q<0)||any(q>=int2(dimensions))) {same=false;continue;}
            BoundaryPrimaryTile other=gBoundaryPrimaryTiles[uint(q.y)*dimensions.x+uint(q.x)];
            same=same && other.valid!=0u && center.instanceID==other.instanceID &&
                dot(center.normal,other.normal)>.99999f &&
                abs(center.planeDistance-other.planeDistance)<=max(2e-5f,min(center.footprint,other.footprint)*.025f);
        }
        continuousPlane=same?1u:0u;
#if HRENDER_SKIP_EMPTY_DENSITY
        if (same && center.occupied == 0u) continuousPlane = 2u;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
}
#endif

// One-axis halo: under 13 KiB of shared storage, with O(radius) work per pixel.
groupshared float3 positions[8*kDensityWidth], normals[8*kDensityWidth], narrowFlux[196];
groupshared float4 indirectFlux[8*kDensityWidth];
groupshared float footprints[8*kDensityWidth];
groupshared uint instances[8*kDensityWidth];
#if HRENDER_SURFACE_FLUX
groupshared float narrowArea[196];
#endif

void loadReceiver(uint i,int2 p)
{
#if HRENDER_SURFACE_BOUNDARY >= 2
    if(continuousPlane!=0u) {footprints[i]=1.f;return;}
#endif
    bool inside=all(p>=0)&&all(p<int2(screenDim));
    float4 n=inside?gReceiverNormal[p]:float4(0.f);
    footprints[i]=n.w;normals[i]=n.xyz;
    positions[i]=inside?gReceiverPosition[p].xyz:float3(0.f);
    instances[i]=n.w>0.f?gReceiverSurface[p].x:0xffffffffu;
}

bool same(uint c,uint q)
{
#if HRENDER_SURFACE_BOUNDARY >= 2
    if(continuousPlane!=0u) return true;
#endif
    return footprints[q]>0.f && gameSameSurface(positions[c],normals[c],instances[c],
        positions[q],normals[q],instances[q],footprints[c],float(gIndirectRadius+1u));
}

float receiverArea(uint i)
{
    // 原足迹是保守对角线，投影面积还需补回一个视角余弦。
    // 常数比例在分子分母中约掉；仅使用当前帧几何。
    float cosine=max(.1f,abs(dot(normals[i],normalize(gCameraPosition-positions[i]))));
    return max(1e-12f,footprints[i]*footprints[i]*cosine);
}

[numthreads(8,8,1)]
void horizontal(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID)
{
    bool narrowNeeded = hasNarrowScreenFlux();
#if HRENDER_PLANAR_GLOBAL
    if (!narrowNeeded && gGlobalAtlasState[0] == 0u) return;
#endif
#if HRENDER_SURFACE_BOUNDARY >= 2
    classifyDensityGroup(gid.xy,tid.y*8u+tid.x,true);
#endif
#if HRENDER_SKIP_EMPTY_DENSITY
    if (continuousPlane == 2u)
    {
        if (all(id.xy < screenDim))
        {
            gHorizontalOutput[id.xy] = float4(0.f);
            gDirectOutput[id.xy] = float4(0.f);
        }
        return;
    }
#endif
    for(uint i=tid.y*8u+tid.x;i<8u*kDensityWidth;i+=64u)
    {
        int2 p=int2(gid.xy*8u)+int2(i%kDensityWidth,i/kDensityWidth)-int2(kDensityHalo,0);
        loadReceiver(i,p);
        bool inside=all(p>=0)&&all(p<int2(screenDim));
        indirectFlux[i]=inside?float4(asfloat(gIndirectFluxBits.Load3((uint(p.y)*screenDim.x+uint(p.x))*12u)),1.f):float4(0.f);
#if HRENDER_SURFACE_FLUX
        // 零光子单元也保留几何面积，不用命中数选择归一化分母。
        indirectFlux[i].w=inside?gPhotonRadiance[p].w:0.f;
#endif
        if(gDensityMode==1u) indirectFlux[i].w=inside&&footprints[i]>0.f?receiverArea(i):0.f;
        if(gFastDensity!=0u && narrowNeeded) narrowFlux[i]=inside?gPhotonRadiance[p].rgb:float3(0.f);
#if HRENDER_SURFACE_BOUNDARY
        if (narrowNeeded) narrowArea[i]=inside?gPhotonRadiance[p].w:0.f;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if(any(id.xy>=screenDim)) return;
    uint c=tid.y*kDensityWidth+tid.x+kDensityHalo;
    float4 sum={},nearSum={};int radius=int(globalKernelRadius(gIndirectRadius));uint boundary=0u;
    if(footprints[c]>0.f)
        [loop] for(int x=-radius;x<=radius;++x)
        {
            uint q=uint(int(c)+x);
            bool accepted=same(c,q);
            if(accepted)
            {
                sum+=indirectFlux[q]*globalKernelWeight(x,gIndirectRadius);
                if(gDensityMode==2u && abs(x)<=3) nearSum+=indirectFlux[q];
            }
            else if(gDensityMode==2u)
            {
                uint distance=uint(abs(x));
                if(distance>0u) boundary=boundary==0u?distance:min(boundary,distance);
            }
        }
    if(gDensityMode==2u)
    {
        // w 的整数部分仍为几何支持数；小数部分精确编码到横向边界的距离。
        // 标记完全不读取光子值，不按噪声选择带宽。
        sum.w+=float(boundary)/16.f+nearSum.w/256.f;
        // RGB 保持完整 FP32；窄核的整数几何质量编码在原来的 w 中。
        gBoundaryOutput.Store3((id.y*screenDim.x+id.x)*12u,asuint(nearSum.rgb));
    }
    gHorizontalOutput[id.xy]=sum;
    if(gFastDensity!=0u && narrowNeeded)
    {
        float3 direct={};
        float area=0.f;
        float radiusX=causticRadius(id.xy);
        [unroll] for(int x=-kCausticTaps;x<=kCausticTaps;++x)
        {
            uint q=uint(int(c)+x);
            float weight=causticWeight(x,radiusX);
#if HRENDER_SURFACE_BOUNDARY
            if(!same(c,q)) continue;
            area+=weight*narrowArea[q];
#endif
            direct+=weight*narrowFlux[q];
        }
#if HRENDER_SURFACE_BOUNDARY
        gDirectOutput[id.xy]=float4(direct,area);
#else
        gDirectOutput[id.xy]=float4(direct,1.f);
#endif
    }
}

[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID)
{
    bool narrowNeeded = hasNarrowScreenFlux();
#if HRENDER_PLANAR_GLOBAL
    if (!narrowNeeded && gGlobalAtlasState[0] == 0u)
    {
        if (all(id.xy < screenDim))
        {
            gPhotonRadianceFinal[id.xy] = float4(0.f, 0.f, 0.f, 1.f);
            gDirectOutput[id.xy] = float4(0.f, 0.f, 0.f, 1.f);
        }
        return;
    }
#endif
#if HRENDER_SURFACE_BOUNDARY >= 2
    classifyDensityGroup(gid.xy,tid.y*8u+tid.x,false);
#endif
#if HRENDER_SKIP_EMPTY_DENSITY
    if (continuousPlane == 2u)
    {
        if (all(id.xy < screenDim))
        {
            gPhotonRadianceFinal[id.xy] = float4(0.f, 0.f, 0.f, 1.f);
            gDirectOutput[id.xy] = float4(0.f, 0.f, 0.f, 1.f);
        }
        return;
    }
#endif
    for(uint i=tid.y*8u+tid.x;i<8u*kDensityWidth;i+=64u)
    {
        int2 p=int2(gid.xy*8u)+int2(i%8u,i/8u)-int2(0,kDensityHalo);
        loadReceiver(i,p);
        bool inside=all(p>=0)&&all(p<int2(screenDim));
        indirectFlux[i]=inside?gIndirectHorizontal[p]:float4(0.f);
    }
    uint directStride=gFastDensity!=0u?8u:14u;
    uint directCount=gFastDensity!=0u?8u*(8u+2u*uint(kCausticTaps)):196u;
    for(uint i=tid.y*8u+tid.x;narrowNeeded && i<directCount;i+=64u)
    {
        int2 p=int2(gid.xy*8u)+int2(i%directStride,i/directStride)-(gFastDensity!=0u?int2(0,kCausticTaps):int2(3,3));
        bool inside=all(p>=0)&&all(p<int2(screenDim));
        narrowFlux[i]=inside?(gFastDensity!=0u?gDirectHorizontal[p].rgb:gPhotonRadiance[p].rgb):float3(0.f);
#if HRENDER_SURFACE_FLUX
        narrowArea[i]=inside?(gFastDensity!=0u?gDirectHorizontal[p].w:gPhotonRadiance[p].w):0.f;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if(any(id.xy>=screenDim)) return;
    uint c=(tid.y+kDensityHalo)*8u+tid.x;
    uint small=(tid.y+uint(kCausticTaps))*directStride+tid.x+(gFastDensity!=0u?0u:3u);
    float3 narrow={};float4 wide={};
    if(gFastDensity!=0u && narrowNeeded)
    {
        float area=0.f;
        float radiusY=causticRadius(id.xy);
        [unroll] for(int y=-kCausticTaps;y<=kCausticTaps;++y)
        {
            float weight=causticWeight(y,radiusY);
#if HRENDER_SURFACE_BOUNDARY
            if(!same(c,uint(int(c)+y*8))) continue;
            area+=weight*narrowArea[uint(int(small)+y*8)];
#endif
            narrow+=weight*narrowFlux[uint(int(small)+y*8)];
        }
#if HRENDER_SURFACE_BOUNDARY
        narrow=area>0.f?narrow/area:float3(0.f);
#endif
    }
    else if (narrowNeeded)
    {
#if HRENDER_SURFACE_FLUX
        float area=0.f;
#endif
        [unroll] for(int y=-3;y<=3;++y)
        [unroll] for(int x=-3;x<=3;++x)
        {
            uint q=uint(int(small)+y*14+x);
            narrow+=narrowFlux[q];
#if HRENDER_SURFACE_FLUX
            area+=narrowArea[q];
#endif
        }
#if HRENDER_SURFACE_FLUX
        narrow=area>0.f?narrow/area:float3(0.f);
#endif
    }
    int radius=int(globalKernelRadius(gIndirectRadius));uint verticalMask=0u,verticalBoundary=0u;
    if(footprints[c]>0.f)
    {
        [loop] for(int y=-radius;y<=radius;++y)
        {
            uint q=uint(int(c)+y*8);
            bool accepted=same(c,q);
            if(accepted)
            {
                float4 value=indirectFlux[q];
                if(gDensityMode==2u) value.w=floor(value.w);
                wide+=value*globalKernelWeight(y,gIndirectRadius);
                if(gDensityMode==2u) verticalMask|=1u<<uint(y+7);
            }
            else if(gDensityMode==2u)
            {
                uint distance=uint(abs(y));
                if(distance>0u) verticalBoundary=verticalBoundary==0u?distance:min(verticalBoundary,distance);
            }
        }
    }
    // Constant-field edge correction uses geometry alone. The factor 49 keeps
    // the published estimator's radiometric scale without fitting exposure.
#if HRENDER_SURFACE_FLUX
    float3 indirect=wide.w>0.f?wide.rgb/wide.w:float3(0.f);
#else
    float3 indirect=wide.w>0.f?wide.rgb*(49.f/wide.w):float3(0.f);
#endif
    if(gDensityMode==1u) indirect*=receiverArea(c);
    if(gDensityMode==2u && footprints[c]>0.f)
    {
        uint boundary=uint(indirectFlux[c].w*16.f)&15u;
        boundary=boundary==0u?verticalBoundary:(verticalBoundary==0u?boundary:min(boundary,verticalBoundary));
        float blend=boundary==0u?0.f:.75f*saturate((5.f-float(boundary))*.25f);
        if(blend>0.f)
        {
            float4 nearSum={};
            [unroll] for(int y=-3;y<=3;++y)
                if((verticalMask&(1u<<uint(y+7)))!=0u)
                {
                    uint q=uint(int(c)+y*8);
                    uint pixel=(uint(int(id.y)+y)*screenDim.x+id.x)*12u;
                    nearSum.rgb+=asfloat(gBoundaryHorizontal.Load3(pixel));
                    nearSum.w+=float(uint(indirectFlux[q].w*256.f)&15u);
                }
            float3 nearEstimate=nearSum.w>0.f?nearSum.rgb*(49.f/nearSum.w):float3(0.f);
            // 始终保留几何预定的宽核权重；没有按黑点触发的补色或回退。
            indirect=lerp(indirect,nearEstimate,blend);
        }
    }
#if HRENDER_SURFACE_BOUNDARY
    #if HRENDER_SURFACE_BOUNDARY == 7
    gDirectOutput[id.xy]=float4(footprints[c]>0.f?narrow:float3(0.f),1.f);
    #endif
    // 接收图与折射后的相机终点是两种映射，不能借用终点的有效标记。
    gPhotonRadianceFinal[id.xy]=float4(footprints[c]>0.f?narrow+indirect:float3(0.f),1.f);
#else
    gPhotonRadianceFinal[id.xy]=float4(gPosW[id.xy].w>.5f?narrow+indirect:float3(0.f),1.f);
#endif
}
