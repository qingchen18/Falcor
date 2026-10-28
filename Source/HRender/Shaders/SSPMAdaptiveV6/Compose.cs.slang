#include "Utils/Math/MathConstants.slangh"
cbuffer ComposeCB
{
    uint2 screenDim;
    float4x4 viewProjMat;
    float normalThreshold;
    float planeTolerance;
    uint minRadius;
    uint maxRadius;
    uint targetPhotons;
    bool enableCoverage;
    bool crossfitBandwidth;
};
#include "ReceiverQuery.slangh"
Texture2D<float4> gThp;
Texture2D<float4> gEmissive;
Texture2D<float4> gDiffuseRadianceHitDist;
Texture2D<float4> gIrradiance;
Texture2D<float4> sspmCausticFluxFold0;
Texture2D<float4> sspmCausticFluxFold1;
Texture2D<float4> sspmGlobalFluxFold0;
Texture2D<float4> sspmGlobalFluxFold1;
Texture2D<float4> gAuxInfo;
Texture2D<float4> gAuxCausticFlux;
Texture2D<float4> gAuxGlobalFlux;
RWTexture2D<float4> gOutput;
RWTexture2D<float4> gQueryInfo;
RWTexture2D<float4> gQueryCoordinates;

bool queryBilinear(uint2 pixel, float2 texel, out float3 irradiance, out float supportArea, out float weight)
{
    irradiance = {};
    supportArea = 0.f;
    int2 base = int2(floor(texel));
    float2 fraction = texel - floor(texel);
    weight = 0.f;
    for (uint y = 0u; y < 2u; ++y)
        for (uint x = 0u; x < 2u; ++x)
        {
            int2 q = base + int2(x, y);
            if (!receiverMatches(q, gPosW[pixel].xyz, sspmTerminalNormal[pixel].xyz, sspmTerminalSurface[pixel])) continue;
            float tap = (x ? fraction.x : 1.f - fraction.x) * (y ? fraction.y : 1.f - fraction.y);
            irradiance += gIrradiance[q].rgb * tap;
            supportArea += gReceiverNormalArea[q].w * tap;
            weight += tap;
        }
    if (weight <= queryMinimumWeight()) { irradiance = {}; supportArea = 0.f; return false; }
    irradiance /= weight;
    supportArea /= weight;
    return true;
}

bool queryRawFlux(uint2 pixel, int2 center, out float3 irradiance, out float supportArea,
                  out uint minimumSelected, out uint maximumSelected)
{
    irradiance = {};
    supportArea = 0.f;
    minimumSelected = min(maxRadius, 7u);
    maximumSelected = 0u;
    float3 c0 = {}, c1 = {}, g0 = {}, g1 = {};
    float4 counts = {};
    bool4 done = bool4(false);
    uint limit = min(maxRadius, 7u);
    uint firstRadius = min(minRadius, limit);
    for (uint radius = 0u; radius <= limit; ++radius)
    {
        int r = int(radius);
        for (int y = -r; y <= r; ++y)
            for (int x = -r; x <= r; ++x)
            {
                if (max(abs(x), abs(y)) != r) continue;
                int2 q = center + int2(x, y);
                if (!receiverMatches(q, gPosW[pixel].xyz, sspmTerminalNormal[pixel].xyz, sspmTerminalSurface[pixel])) continue;
                // Empty bins contribute their geometry area too. This is a
                // power-density query, not neighboring reconstructed RGB.
                supportArea += gReceiverNormalArea[q].w;
                float4 vc0 = sspmCausticFluxFold0[q], vc1 = sspmCausticFluxFold1[q];
                float4 vg0 = sspmGlobalFluxFold0[q], vg1 = sspmGlobalFluxFold1[q];
                c0 += vc0.rgb; c1 += vc1.rgb; g0 += vg0.rgb; g1 += vg1.rgb;
                counts += float4(vc0.w, vc1.w, vg0.w, vg1.w);
            }
        if (radius < firstRadius || supportArea <= 0.f) continue;
        float4 selectionCounts = crossfitBandwidth ? counts : counts + counts.yxwz;
        float selectionTarget = crossfitBandwidth ? .5f * float(targetPhotons) : float(targetPhotons);
        bool4 stop = !done && (selectionCounts >= selectionTarget || radius == limit);
        if (stop.x) irradiance += .5f * c1 / supportArea;
        if (stop.y) irradiance += .5f * c0 / supportArea;
        if (stop.z) irradiance += .5f * g1 / supportArea;
        if (stop.w) irradiance += .5f * g0 / supportArea;
        if (any(stop)) { minimumSelected = min(minimumSelected, radius); maximumSelected = radius; }
        done = done || stop;
        if (all(done)) break;
    }
    return supportArea > 0.f;
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= screenDim)) return;
    uint2 pixel = tid.xy;
    float3 irradiance = {};
    float4 diagnostic = {};
    float4 coordinates = {};
    float2 texel;
    int2 center;
    if (projectTerminal(pixel, texel, center))
    {
        float area, bilinearWeight;
        bool supported = queryBilinear(pixel, texel, irradiance, area, bilinearWeight);
        // These are the discrete inputs actually used above. Exporting them
        // permits a separate CPU rounding-bound audit without changing the
        // image tolerance when legal FMA evaluation crosses a tap boundary.
        coordinates = float4(texel, bilinearWeight, 1.f);
        if (supported) diagnostic = float4(1.f, area, 0.f, 0.f);
        else if (enableCoverage)
        {
            uint minimumSelected, maximumSelected;
            if (queryRawFlux(pixel, center, irradiance, area, minimumSelected, maximumSelected))
                diagnostic = float4(2.f, area, float(minimumSelected), float(maximumSelected));
            else
            {
                float4 aux = gAuxInfo[pixel];
                if (aux.w > .5f && aux.x > 0.f)
                {
                    irradiance = (gAuxCausticFlux[pixel].rgb + gAuxGlobalFlux[pixel].rgb) / aux.x;
                    diagnostic = float4(3.f, aux.x, aux.z, aux.z);
                }
            }
        }
    }
    float3 color = gEmissive[pixel].rgb;
    if (gPosW[pixel].w > .5f)
        color += gThp[pixel].rgb * gDiffuseRadianceHitDist[pixel].rgb * (M_1_PI * irradiance);
    gOutput[pixel] = float4(all(isfinite(color)) ? max(color, 0.f) : float3(0.f), 1.f);
    gQueryInfo[pixel] = diagnostic;
    gQueryCoordinates[pixel] = coordinates;
}
