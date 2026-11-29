// Test harness for the same compiled grouping functions used by the real window.
#include "../../Source/HRender/Shaders/SSPM/CausticScanline.slang"

cbuffer Probe
{
    float4 row0, row1, row2, row3;
    uint2 roiOrigin, roiSize;
    uint beamCount, integrationOrder;
    float fluxScale, inverseMeanPhotonFlux;
};
RWStructuredBuffer<CausticBeamRecord> compactBeams;
StructuredBuffer<CausticBeamRecord> filmBeams;
StructuredBuffer<float2> diskNodes;
RWByteAddressBuffer filmBits;

[numthreads(64,1,1)]
void replayKeys(uint3 group:SV_GroupID, uint lane:SV_GroupIndex)
{
    uint i=groupThread(group,lane);
    if (i<beamCount) groupKeys[i]=footprintKey(groupInput[i],float4x4(row0,row1,row2,row3));
}

[numthreads(64,1,1)]
void exportGroups(uint3 group:SV_GroupID, uint lane:SV_GroupIndex)
{
    uint i=groupThread(group,lane);
    if (i>=groupDrawArgs.Load(4u)) return;
    uint owner=groupOrder[i];
    compactBeams[i]=combinedFootprint(owner,groupInput[owner]);
}

float3 filmProject(float3 p, float w)
{
    float4 v=float4(p,w);
    return float3(dot(row0,v),dot(row1,v),dot(row3,v));
}

groupshared float3 clipCenter,clipU,clipV;
groupshared float packetFlux;
groupshared uint packetOrder;

[numthreads(32,1,1)]
void integrateFootprints(uint3 group:SV_GroupID, uint lane:SV_GroupIndex)
{
    uint id=group.y*kGroupWidth+group.x;
    if (id>=beamCount) return;
    if (!lane)
    {
        CausticBeamRecord b=filmBeams[id];
        clipCenter=filmProject(b.center,1.f); clipU=filmProject(b.major,0.f); clipV=filmProject(b.minor,0.f);
        packetFlux=b.flux.x;
        // Each quadrature point should carry comparable flux after many photons merge.
        uint powerBin=uint(ceil(log2(max(1.f,packetFlux*inverseMeanPhotonFlux))));
        packetOrder=min(131072u,integrationOrder << min(powerBin,9u));
        if (clipCenter.z>abs(clipU.z)+abs(clipV.z))
        {
            float2 lo=float2(screenDim),hi=0.f;
            for (uint corner=0u; corner<4u; ++corner)
            {
                float3 h=clipCenter+((corner&1u)?clipU:-clipU)+((corner&2u)?clipV:-clipV);
                float2 xy=(h.xy/h.z*float2(.5f,-.5f)+.5f)*float2(screenDim);
                lo=min(lo,xy); hi=max(hi,xy);
            }
            if (any(hi<float2(roiOrigin)-.01f) || any(lo>float2(roiOrigin+roiSize)+.01f)) packetOrder=0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint k=lane; k<packetOrder; k+=32u)
    {
        float2 q=diskNodes[packetOrder-256u+k];
        float3 h=clipCenter+q.x*clipU+q.y*clipV;
        if (h.z<=0.f) continue;
        float2 p=(h.xy/h.z*float2(.5f,-.5f)+.5f)*float2(screenDim)-float2(roiOrigin);
        if (any(p<0.f) || any(p>=float2(roiSize))) continue;
        uint2 xy=uint2(p);
        uint64_t prior;
        filmBits.InterlockedAdd64(8u*(xy.y*roiSize.x+xy.x),uint64_t(packetFlux*(fluxScale/packetOrder)+.5f),prior);
    }
}
