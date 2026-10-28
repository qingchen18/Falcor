// A pilot fold selects a support; only the independent OTHER fold supplies
// its incident-power estimate. Geometry and area never depend on photon data.
Texture2D<float4> gReceiverPosition;
Texture2D<float4> gReceiverNormalArea;
Texture2D<uint2> gReceiverSurface;
Texture2D<float4> sspmCausticFluxFold0;
Texture2D<float4> sspmCausticFluxFold1;
Texture2D<float4> sspmGlobalFluxFold0;
Texture2D<float4> sspmGlobalFluxFold1;
RWTexture2D<float4> gIrradiance;

cbuffer SurfaceCB
{
    uint2 screenDim;
    uint minRadius;
    uint maxRadius;
    uint targetPhotons; // Full-budget equivalent; each pilot gets half.
    bool crossfitBandwidth;
    float normalThreshold;
    // Relative to sqrt(center receiver pixel area), not absolute world units.
    float planeTolerance;
};

[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint2 pixel = dispatchThreadID.xy;
    if (any(pixel >= screenDim)) return;
    float4 center = gReceiverPosition[pixel];
    float4 centerNormalArea = gReceiverNormalArea[pixel];
    gIrradiance[pixel] = {};
    if (center.w == 0.f || centerNormalArea.w <= 0.f ||
        !all(isfinite(center)) || !all(isfinite(centerNormalArea))) return;
    uint2 surface = gReceiverSurface[pixel];
    uint limit = min(maxRadius, 7u);
    uint firstRadius = min(minRadius, limit);
    float distanceTolerance = max(1e-6f, planeTolerance * sqrt(centerNormalArea.w));
    float pilotTarget = .5f * float(targetPhotons);
    float3 powerCaustic0 = {}, powerCaustic1 = {};
    float3 powerGlobal0 = {}, powerGlobal1 = {};
    float4 counts = {}; // c0, c1, g0, g1 pilot counts.
    float area = 0.f;
    float3 irradiance = {};
    bool4 done = bool4(false);
    uint maximumSelectedRadius = 0u;

    // Visit each geometric bin exactly once, including bins with no photons.
    // Four independent stopping tests are crossed with the opposite fold's
    // numerator. This removes same-sample stopping bias without an empirical
    // k-nearest-neighbor correction for these discrete, surface-clipped rings.
    for (uint radius = 0u; radius <= limit; ++radius)
    {
        int r = int(radius);
        for (int y = -r; y <= r; ++y)
        for (int x = -r; x <= r; ++x)
        {
            if (max(abs(x), abs(y)) != r) continue;
            int2 neighbor = int2(pixel) + int2(x, y);
            if (any(neighbor < 0) || any(neighbor >= int2(screenDim))) continue;
            float4 position = gReceiverPosition[neighbor];
            float4 normalArea = gReceiverNormalArea[neighbor];
            if (position.w == 0.f || normalArea.w <= 0.f ||
                any(gReceiverSurface[neighbor] != surface) ||
                dot(centerNormalArea.xyz, normalArea.xyz) < normalThreshold ||
                abs(dot(centerNormalArea.xyz, position.xyz - center.xyz)) > distanceTolerance) continue;
            if (!all(isfinite(position)) || !all(isfinite(normalArea))) continue;
            // Accepted support is geometry-only. In particular a zero-count
            // bin contributes its area rather than being selected away.
            area += normalArea.w;
            float4 c0 = sspmCausticFluxFold0[neighbor];
            float4 c1 = sspmCausticFluxFold1[neighbor];
            float4 g0 = sspmGlobalFluxFold0[neighbor];
            float4 g1 = sspmGlobalFluxFold1[neighbor];
            powerCaustic0 += c0.rgb;
            powerCaustic1 += c1.rgb;
            powerGlobal0 += g0.rgb;
            powerGlobal1 += g1.rgb;
            counts += float4(c0.w, c1.w, g0.w, g1.w);
        }
        if (radius < firstRadius || area <= 0.f) continue;
        // The disabled setting is a controlled same-sample ablation: combine
        // fold counts, select once per class, and average fold powers there.
        float4 selectionCounts = crossfitBandwidth ? counts : counts + counts.yxwz;
        float selectionTarget = crossfitBandwidth ? pilotTarget : float(targetPhotons);
        bool4 stop = !done && (selectionCounts >= selectionTarget || radius == limit);
        if (stop.x) irradiance += .5f * powerCaustic1 / area;
        if (stop.y) irradiance += .5f * powerCaustic0 / area;
        if (stop.z) irradiance += .5f * powerGlobal1 / area;
        if (stop.w) irradiance += .5f * powerGlobal0 / area;
        if (any(stop)) maximumSelectedRadius = radius;
        done = done || stop;
        if (all(done)) break;
    }
    if (all(isfinite(irradiance)))
        gIrradiance[pixel] = float4(irradiance, float(maximumSelectedRadius));
}
