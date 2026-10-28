cbuffer AuxBuildCB
{
    uint2 screenDim;
    float4x4 viewProjMat;
    float normalThreshold;
    float planeTolerance;
    uint maxRadius;
    uint enabled;
    uint maxPatches;
    uint maxNodes;
};
#include "ReceiverQuery.slangh"
#include "AuxiliaryTypes.slangh"
Texture2D<float4> sspmV6TerminalTriangle0;
Texture2D<float4> sspmV6TerminalTriangle1;
Texture2D<float4> sspmV6TerminalTriangle2;
Texture2D<uint> sspmV6TerminalPrimitive;
RWTexture2D<uint> gAuxHeads;
RWStructuredBuffer<uint2> gAuxNodes;
RWStructuredBuffer<AuxiliaryReceiverPatch> gAuxPatches;
RWStructuredBuffer<uint> gAuxCounters;
RWTexture2D<float4> gAuxInfo;

float clipDistance(float3 position, uint boundary, float4 rectangle)
{
    float4 clip = mul(viewProjMat, float4(position, 1.f));
    if (boundary == 0u) return clip.x - rectangle.x * clip.w;
    if (boundary == 1u) return rectangle.y * clip.w - clip.x;
    if (boundary == 2u) return clip.y - rectangle.z * clip.w;
    if (boundary == 3u) return rectangle.w * clip.w - clip.y;
    if (boundary == 4u) return clip.z;
    if (boundary == 5u) return clip.w - clip.z;
    return clip.w - 1e-6f;
}

float triangleSupportArea(uint2 pixel, int2 lo, int2 hi)
{
    float4 a = sspmV6TerminalTriangle0[pixel];
    float4 b = sspmV6TerminalTriangle1[pixel];
    float4 c = sspmV6TerminalTriangle2[pixel];
    if (a.w <= .5f || b.w <= .5f || c.w <= .5f) return 0.f;
    float3 polygon[12];
    float3 scratch[12];
    polygon[0] = a.xyz; polygon[1] = b.xyz; polygon[2] = c.xyz;
    uint count = 3u;
    float4 rectangle = float4(float(lo.x) / screenDim.x * 2.f - 1.f,
                              float(hi.x) / screenDim.x * 2.f - 1.f,
                              1.f - float(hi.y) / screenDim.y * 2.f,
                              1.f - float(lo.y) / screenDim.y * 2.f);
    for (uint boundary = 0u; boundary < 7u; ++boundary)
    {
        if (count < 3u) return 0.f;
        uint nextCount = 0u;
        float3 previous = polygon[count - 1u];
        float previousDistance = clipDistance(previous, boundary, rectangle);
        for (uint i = 0u; i < count; ++i)
        {
            float3 current = polygon[i];
            float currentDistance = clipDistance(current, boundary, rectangle);
            bool previousInside = previousDistance >= 0.f;
            bool currentInside = currentDistance >= 0.f;
            if (previousInside != currentInside)
                scratch[nextCount++] = lerp(previous, current, previousDistance / (previousDistance - currentDistance));
            if (currentInside) scratch[nextCount++] = current;
            previous = current;
            previousDistance = currentDistance;
        }
        count = nextCount;
        for (uint i = 0u; i < count; ++i) polygon[i] = scratch[i];
    }
    float area = 0.f;
    for (uint i = 1u; i + 1u < count; ++i)
        area += .5f * length(cross(polygon[i] - polygon[0], polygon[i + 1u] - polygon[0]));
    return area;
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint2 pixel = tid.xy;
    if (any(pixel >= screenDim) || enabled == 0u) return;
    float2 texel;
    int2 center;
    if (!projectTerminal(pixel, texel, center)) return;
    if (bilinearSupportWeight(pixel, texel) > queryMinimumWeight() || hasQueryGeometry(pixel, center, maxRadius)) return;
    int r = int(maxRadius);
    int2 lo = max(center - r, int2(0));
    int2 hi = min(center + r + 1, int2(screenDim));
    float area = triangleSupportArea(pixel, lo, hi);
    if (!(area > 1e-12f) || !isfinite(area)) { InterlockedAdd(gAuxCounters[5], 1u); return; }
    uint patchIndex;
    InterlockedAdd(gAuxCounters[0], 1u, patchIndex);
    if (patchIndex >= maxPatches) { InterlockedAdd(gAuxCounters[2], 1u); return; }
    uint nodeCount = uint((hi.x - lo.x) * (hi.y - lo.y));
    uint firstNode;
    InterlockedAdd(gAuxCounters[1], nodeCount, firstNode);
    if (firstNode + nodeCount > maxNodes) { InterlockedAdd(gAuxCounters[3], nodeCount); return; }
    AuxiliaryReceiverPatch patch;
    patch.identity = uint4(sspmTerminalSurface[pixel], sspmV6TerminalPrimitive[pixel], pixel.y * screenDim.x + pixel.x);
    patch.normalArea = float4(sspmTerminalNormal[pixel].xyz, area);
    patch.position = gPosW[pixel];
    patch.pixelBounds = uint4(uint2(lo), uint2(hi));
    gAuxPatches[patchIndex] = patch;
    gAuxInfo[pixel] = float4(area, float(patchIndex + 1u), float(maxRadius), 1.f);
    uint node = firstNode;
    for (int y = lo.y; y < hi.y; ++y)
        for (int x = lo.x; x < hi.x; ++x)
        {
            uint previous;
            InterlockedExchange(gAuxHeads[int2(x, y)], node, previous);
            gAuxNodes[node] = uint2(patchIndex, previous);
            ++node;
        }
}
