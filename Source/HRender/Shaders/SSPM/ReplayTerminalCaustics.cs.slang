#include "Boundary.slangh"
#include "CausticBeamRecord.slangh"

cbuffer PerFrame
{
    uint2 screenDim;
    float4x4 viewProjMat;
    float3 chartCenter;
    float chartSide;
    uint capacity;
};

StructuredBuffer<CausticBeamRecord> beams;
#if HRENDER_PARTIAL_TERMINAL_FIELD
StructuredBuffer<uint> rejectedBeamIndices;
StructuredBuffer<uint> fieldCounters;
#else
RWByteAddressBuffer beamArgs;
#endif
Texture2D<float4> gDiffuseDepth, gReceiverNormal;
Texture2D<uint2> gReceiverSurface;
StructuredBuffer<uint> gBoundaryPageIDs, gBoundaryAllocator;
StructuredBuffer<BoundaryPatch> gBoundaryPatches;
StructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
RWStructuredBuffer<BoundaryCell> gBoundaryCells;

#include "PhotonChartDeposit.slangh"

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
#if HRENDER_PARTIAL_TERMINAL_FIELD
    if (id.x >= fieldCounters[7]) return;
    CausticBeamRecord beam = beams[rejectedBeamIndices[id.x]];
#else
    if (id.x >= min(beamArgs.Load(16u), capacity)) return;
    CausticBeamRecord beam = beams[id.x];
#endif
    accumulateChart(beam.center, beam.normal, beam.instanceID, beam.flux, false, false);

    float4 projected = mul(viewProjMat, float4(beam.center, 1.f));
    if (!all(isfinite(projected)) || projected.w <= 0.f) return;
    float3 ndc = projected.xyz / projected.w;
    float2 coord = ndc.xy * float2(.5f, -.5f) + .5f;
    if (any(coord < 0.f) || any(coord >= 1.f) || ndc.z < 0.f || ndc.z > 1.f) return;

    uint2 pixel = uint2(coord * float2(screenDim));
    if (boundaryPrimaryFast(beam.center, beam.normal, beam.instanceID, 0.f, int2(pixel), screenDim,
        gBoundaryPrimaryTiles, gDiffuseDepth, gReceiverNormal, gReceiverSurface)) return;

    uint cell = boundaryDepositCell(pixel, beam.center, beam.normal, beam.instanceID);
    if (cell != ~0u) accumulateBoundary(cell, beam.flux, false);
}
