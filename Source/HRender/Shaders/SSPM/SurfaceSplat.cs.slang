#include "Surface.slangh"
cbuffer PerFrame { uint2 screenDim; uint gSurfaceMode; };
Texture2D<float4> gSecondaryPosition;
Texture2D<float4> gReceiverPosition;
Texture2D<float4> gReceiverNormal;
Texture2D<uint2> gReceiverSurface;
Texture2D<float4> gPhotonRadiance;
Texture2D<uint> gReceiverOwners;
Texture2D<float4> gTerminalNormal;
Texture2D<uint2> gTerminalSurface;
Texture2D<float4> gSecondaryFlux;
RWTexture2D<float4> gPhotonRadianceFinal;
RWTexture2D<float4> gSecondaryFinal;

// An 8x8 group loads its 14x14 footprint once, including the three-pixel halo.
groupshared float4 positions[196], normals[196], fluxes[196];
groupshared float4 secondaryPositions[196], secondaryNormals[196], secondaryFluxes[196];
groupshared uint instances[196], secondaryInstances[196];
groupshared uint simplePlane, minFootprintBits, maxEdgeBits, maxNormalDeltaBits, maxPlaneErrorBits;

float4 gatherReceiver(uint centerIndex, float3 center, float3 normal, uint instanceID, float footprint)
{
    float4 sum = {};
    [unroll] for (int y=-3; y<=3; ++y)
    [unroll] for (int x=-3; x<=3; ++x)
    {
        uint q=uint(int(centerIndex)+y*14+x);
        if (normals[q].w>0.f && gameSameSurface(center,normal,instanceID,positions[q].xyz,
            normals[q].xyz,instances[q],footprint,5.f)) sum+=fluxes[q];
        if (gSurfaceMode>=3u && secondaryNormals[q].w>0.f &&
            gameSameSurface(center,normal,instanceID,secondaryPositions[q].xyz,
                secondaryNormals[q].xyz,secondaryInstances[q],footprint,5.f)) sum+=secondaryFluxes[q];
    }
    return sum;
}

[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID, uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    if (tid.x==0u && tid.y==0u)
    {
        simplePlane=1u;minFootprintBits=asuint(3.402823466e38f);
        maxEdgeBits=0u;maxNormalDeltaBits=0u;maxPlaneErrorBits=0u;
    }
    for (uint i=tid.y*8u+tid.x;i<196u;i+=64u)
    {
        int2 q=int2(gid.xy*8u)+int2(i%14u,i/14u)-int2(3);
        bool inside=all(q>=0)&&all(q<int2(screenDim));
        float4 n=inside ? gReceiverNormal[q] : float4(0.f);
        normals[i]=n;
        positions[i]=n.w>0.f ? gReceiverPosition[q] : float4(0.f);
        instances[i]=n.w>0.f ? gReceiverSurface[q].x : 0xffffffffu;
        fluxes[i]=n.w>0.f ? gPhotonRadiance[q] : float4(0.f);
        GameReceiver r={};
        if (inside && gSurfaceMode>=3u)
            r=gameSecondaryReceiver(uint2(q),screenDim,gReceiverOwners,gSecondaryPosition,gTerminalNormal,gTerminalSurface);
        secondaryPositions[i]=float4(r.position,0.f);
        secondaryNormals[i]=float4(r.normal,r.valid ? r.footprint : 0.f);
        secondaryInstances[i]=r.instanceID;
        secondaryFluxes[i]=r.valid ? gSecondaryFlux[q] : float4(0.f);
    }
    GroupMemoryBarrierWithGroupSync();
    const uint reference=7u*14u+7u;
    bool good=normals[reference].w>0.f;
    float minFoot=3.402823466e38f,maxEdge=0.f,maxNormal=0.f,maxPlane=0.f;
    for (uint i=tid.y*8u+tid.x;i<196u;i+=64u)
    {
        good=good && normals[i].w>0.f && instances[i]==instances[reference];
        if (normals[i].w>0.f)
        {
            minFoot=min(minFoot,normals[i].w);
            maxNormal=max(maxNormal,length(normals[i].xyz-normals[reference].xyz));
            maxPlane=max(maxPlane,abs(dot(positions[i].xyz-positions[reference].xyz,normals[reference].xyz)));
            if (i%14u<13u && normals[i+1u].w>0.f) maxEdge=max(maxEdge,length(positions[i+1u].xyz-positions[i].xyz));
            if (i/14u<13u && normals[i+14u].w>0.f) maxEdge=max(maxEdge,length(positions[i+14u].xyz-positions[i].xyz));
        }
        if (secondaryNormals[i].w>0.f && secondaryInstances[i]==instances[reference]) good=false;
    }
    bool waveGood=WaveActiveAllTrue(good);
    float waveFoot=WaveActiveMin(minFoot),waveEdge=WaveActiveMax(maxEdge);
    float waveNormal=WaveActiveMax(maxNormal),wavePlane=WaveActiveMax(maxPlane);
    if (WaveIsFirstLane())
    {
        InterlockedAnd(simplePlane,uint(waveGood));
        InterlockedMin(minFootprintBits,asuint(waveFoot));
        InterlockedMax(maxEdgeBits,asuint(waveEdge));
        InterlockedMax(maxNormalDeltaBits,asuint(waveNormal));
        InterlockedMax(maxPlaneErrorBits,asuint(wavePlane));
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(id.xy>=screenDim)) return;
    uint c=(tid.y+3u)*14u+tid.x+3u;
    float4 sum={};
    float edge=asfloat(maxEdgeBits),minimumFootprint=asfloat(minFootprintBits);
    float normalDelta=asfloat(maxNormalDeltaBits),planeError=asfloat(maxPlaneErrorBits);
    // A conservative bound proves every original per-tap surface test passes:
    // max pair distance <= 6*max edge, plane error <= 2*E + deltaN*distance.
    bool simple=simplePlane!=0u && normalDelta<.01f && 6.f*edge<=5.f*minimumFootprint &&
        2.f*planeError+normalDelta*6.f*edge<=max(2e-5f,.15f*minimumFootprint);
    if (simple)
    {
        [unroll] for(int y=-3;y<=3;++y)
        [unroll] for(int x=-3;x<=3;++x) sum+=fluxes[uint(int(c)+y*14+x)];
    }
    else if (normals[c].w>0.f)
        sum=gatherReceiver(c,positions[c].xyz,normals[c].xyz,instances[c],normals[c].w);
    gPhotonRadianceFinal[id.xy]=sum;
    if (gSurfaceMode>=3u)
    {
        float4 secondary={};
        if (secondaryNormals[c].w>0.f)
            secondary=gatherReceiver(c,secondaryPositions[c].xyz,secondaryNormals[c].xyz,
                secondaryInstances[c],secondaryNormals[c].w);
        gSecondaryFinal[id.xy]=secondary;
    }
}
