// 本帧光子照度的分级求值；不读取最终 RGB，不跨物体插值，不使用历史。
#include "Boundary.slangh"
cbuffer GridFrame { uint2 screenDim; uint receiverCount; float4x4 viewProjMat; float3 cameraPosition; };
Texture2D<float4> receiverPosition,receiverNormal;
Texture2D<uint2> receiverSurface;
Texture2D<uint> safeMask;
Texture2D<float4> coarseFlux;
RWTexture2D<float4> outputFlux;
#if HRENDER_WORLD_FOOTPRINT == 2
RWStructuredBuffer<uint4> receiverBounds;
StructuredBuffer<BoundaryPrimaryTile> primaryTiles;

[numthreads(64,1,1)]
void clearBounds(uint3 id:SV_DispatchThreadID)
{
    if(id.x<receiverCount) receiverBounds[id.x]=uint4(screenDim,0u,0u);
}

void extendBounds(uint instanceID,uint2 lo,uint2 hi)
{
    if(instanceID>=receiverCount) return;
    InterlockedMin(receiverBounds[instanceID].x,lo.x);
    InterlockedMin(receiverBounds[instanceID].y,lo.y);
    InterlockedMax(receiverBounds[instanceID].z,hi.x);
    InterlockedMax(receiverBounds[instanceID].w,hi.y);
}

[numthreads(8,8,1)]
void gatherBounds(uint3 id:SV_DispatchThreadID)
{
    uint2 lo=id.xy*8u;
    if(any(lo>=screenDim)) return;
    uint2 hi=min(lo+7u,screenDim-1u);
    BoundaryPrimaryTile tile=primaryTiles[boundaryAddress(lo,screenDim)/kBoundaryLanes];
    if(tile.valid!=0u) extendBounds(tile.instanceID,lo,hi);
    else for(uint y=lo.y;y<=hi.y;++y) for(uint x=lo.x;x<=hi.x;++x)
        if(receiverNormal[uint2(x,y)].w>0.f)
            extendBounds(receiverSurface[uint2(x,y)].x,uint2(x,y),uint2(x,y));
}

Texture2D<float> monoFine,monoCoarse;
float3 coarseValue(int2 p) {return coarseFlux[p].rgb+monoCoarse[p];}

float visibilityDepth(float4 p:SV_Position):SV_Depth
{
    uint2 pixel=uint2(p.xy);
    float4 normal=receiverNormal[pixel];
    if(normal.w<=0.f) return 0.f;
    float3 position=receiverPosition[pixel].xyz;
    float3 ray=normalize(position-cameraPosition);
    BoundaryPrimaryTile tile=primaryTiles[boundaryAddress(pixel,screenDim)/kBoundaryLanes];
    float tolerance=max(2e-5f,(tile.valid!=0u?tile.footprint:normal.w)*.15f);
    // 两次法线相容检查各容许约 0.0045 弧度，0.01 保守包含它们的偏差。
    // 掠射角无法安全界定深度范围时保持开放，仍由原来的逐片元表面检查裁决。
    float cosine=abs(dot(ray,normal.xyz))-.01f;
    if(cosine<=0.f) return 1.f;
    float4 h=mul(viewProjMat,float4(position+ray*(tolerance/cosine),1.f));
    if(h.w<=0.f || !all(isfinite(h))) return 1.f;
    return saturate(h.z/h.w+2e-6f);
}
#endif

float4 maskVertex(uint id:SV_VertexID):SV_Position
{
    return float4(float2((id<<1u)&2u,id&2u)*float2(2.f,-2.f)+float2(-1.f,1.f),0.f,1.f);
}

uint maskPixel(float4 p:SV_Position):SV_Target0
{
    uint2 pixel=uint2(p.xy);
    float4 normal=receiverNormal[pixel];float3 position=receiverPosition[pixel].xyz;
    uint instanceID=receiverSurface[pixel].x;
    int2 base=int2(floor((float2(pixel)-2.f)/4.f));
    bool safe=normal.w>0.f;
    [unroll] for(uint i=0u;i<4u;++i)
    {
        int2 q=(base+int2(i&1u,i>>1u))*4+2;
        if(any(q<0)||any(q>=int2(screenDim))) {safe=false;continue;}
        float4 other=receiverNormal[q];float3 delta=receiverPosition[q].xyz-position;
        safe=safe && other.w>0.f && receiverSurface[q].x==instanceID && dot(normal.xyz,other.xyz)>.99999f &&
            abs(dot(delta,normal.xyz))<=max(2e-5f,min(normal.w,other.w)*.05f) &&
            abs(dot(delta,other.xyz))<=max(2e-5f,min(normal.w,other.w)*.05f);
    }
    if(safe) discard; // 初始 mask=1/stencil=0；仅不安全的边界改写为 mask=0/stencil=1。
    return 0u;
}

[numthreads(8,8,1)]
void reconstruct(uint3 id:SV_DispatchThreadID)
{
#if HRENDER_WORLD_FOOTPRINT == 2
    if(any(id.xy>=screenDim)) return;
    float3 value=outputFlux[id.xy].rgb+monoFine[id.xy];
    if(safeMask[id.xy]!=0u)
    {
        float2 q=(float2(id.xy)-2.f)/4.f;int2 base=int2(floor(q));float2 t=frac(q);
        value+=lerp(lerp(coarseValue(base),coarseValue(base+int2(1,0)),t.x),
                    lerp(coarseValue(base+int2(0,1)),coarseValue(base+int2(1,1)),t.x),t.y);
    }
    outputFlux[id.xy]=float4(value,0.f);
#else
    if(any(id.xy>=screenDim)||safeMask[id.xy]==0u) return;
    float2 q=(float2(id.xy)-2.f)/4.f;int2 base=int2(floor(q));float2 t=frac(q);
    float3 value=lerp(lerp(coarseFlux[base].rgb,coarseFlux[base+int2(1,0)].rgb,t.x),
        lerp(coarseFlux[base+int2(0,1)].rgb,coarseFlux[base+int2(1,1)].rgb,t.x),t.y);
    outputFlux[id.xy]+=float4(value,0.f);
#endif
}
