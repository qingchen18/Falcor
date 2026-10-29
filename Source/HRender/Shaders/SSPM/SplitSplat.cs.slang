#include "Surface.slangh"
// Current-frame photon density estimation before camera composition. Indirect
// support is separable and restricted to the receiver surface on both axes.
// Bandwidth and normalization never depend on measured photon brightness.
cbuffer PerFrame { uint2 screenDim; uint gIndirectRadius; };
Texture2D<float4> gPosW;
Texture2D<float4> gPhotonRadiance;
ByteAddressBuffer gIndirectFluxBits;
Texture2D<float4> gReceiverPosition;
Texture2D<float4> gReceiverNormal;
Texture2D<uint2> gReceiverSurface;
Texture2D<float4> gIndirectHorizontal;
RWTexture2D<float4> gHorizontalOutput;
RWTexture2D<float4> gPhotonRadianceFinal;

// One-axis halo: under 11 KiB of shared storage, with O(radius) work per pixel.
groupshared float3 positions[176], normals[176], narrowFlux[196];
groupshared float4 indirectFlux[176];
groupshared float footprints[176];
groupshared uint instances[176];

void loadReceiver(uint i,int2 p)
{
    bool inside=all(p>=0)&&all(p<int2(screenDim));
    float4 n=inside?gReceiverNormal[p]:float4(0.f);
    footprints[i]=n.w;normals[i]=n.xyz;
    positions[i]=inside?gReceiverPosition[p].xyz:float3(0.f);
    instances[i]=n.w>0.f?gReceiverSurface[p].x:0xffffffffu;
}

bool same(uint c,uint q)
{
    return footprints[q]>0.f && gameSameSurface(positions[c],normals[c],instances[c],
        positions[q],normals[q],instances[q],footprints[c],float(gIndirectRadius+1u));
}

[numthreads(8,8,1)]
void horizontal(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID)
{
    for(uint i=tid.y*8u+tid.x;i<176u;i+=64u)
    {
        int2 p=int2(gid.xy*8u)+int2(i%22u,i/22u)-int2(7,0);
        loadReceiver(i,p);
        bool inside=all(p>=0)&&all(p<int2(screenDim));
        indirectFlux[i]=inside?float4(asfloat(gIndirectFluxBits.Load3((uint(p.y)*screenDim.x+uint(p.x))*12u)),1.f):float4(0.f);
    }
    GroupMemoryBarrierWithGroupSync();
    if(any(id.xy>=screenDim)) return;
    uint c=tid.y*22u+tid.x+7u;
    float4 sum={};int radius=int(gIndirectRadius);
    if(footprints[c]>0.f)
        [loop] for(int x=-radius;x<=radius;++x)
        {
            uint q=uint(int(c)+x);
            if(same(c,q)) sum+=indirectFlux[q];
        }
    gHorizontalOutput[id.xy]=sum;
}

[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID)
{
    for(uint i=tid.y*8u+tid.x;i<176u;i+=64u)
    {
        int2 p=int2(gid.xy*8u)+int2(i%8u,i/8u)-int2(0,7);
        loadReceiver(i,p);
        bool inside=all(p>=0)&&all(p<int2(screenDim));
        indirectFlux[i]=inside?gIndirectHorizontal[p]:float4(0.f);
    }
    for(uint i=tid.y*8u+tid.x;i<196u;i+=64u)
    {
        int2 p=int2(gid.xy*8u)+int2(i%14u,i/14u)-3;
        bool inside=all(p>=0)&&all(p<int2(screenDim));
        narrowFlux[i]=inside?gPhotonRadiance[p].rgb:float3(0.f);
    }
    GroupMemoryBarrierWithGroupSync();
    if(any(id.xy>=screenDim)) return;
    uint c=(tid.y+7u)*8u+tid.x;
    uint small=(tid.y+3u)*14u+tid.x+3u;
    float3 narrow={};float4 wide={};
    [unroll] for(int y=-3;y<=3;++y)
    [unroll] for(int x=-3;x<=3;++x) narrow+=narrowFlux[uint(int(small)+y*14+x)];
    int radius=int(gIndirectRadius);
    if(footprints[c]>0.f)
    {
        [loop] for(int y=-radius;y<=radius;++y)
        {
            uint q=uint(int(c)+y*8);
            if(same(c,q)) wide+=indirectFlux[q];
        }
    }
    // Constant-field edge correction uses geometry alone. The factor 49 keeps
    // the published estimator's radiometric scale without fitting exposure.
    float3 indirect=wide.w>0.f?wide.rgb*(49.f/wide.w):float3(0.f);
    gPhotonRadianceFinal[id.xy]=float4(gPosW[id.xy].w>.5f?narrow+indirect:float3(0.f),1.f);
}
