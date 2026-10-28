// The inputs contain photon power per visible receiver pixel, never radiance,
// cosine-weighted power, or the legacy SSPM research scale.
Texture2D<float4> gReceiverPosition;
Texture2D<float4> gReceiverNormalArea;
Texture2D<uint2> gReceiverSurface;
Texture2D<float4> gCausticFlux;
Texture2D<float4> gGlobalFlux;
RWTexture2D<float4> gIrradiance;

cbuffer SurfaceCB
{
    uint2 screenDim;
    uint minRadius;
    uint maxRadius;
    uint targetPhotons;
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
    float3 powerCaustic = {};
    float3 powerGlobal = {};
    float countCaustic = 0.f;
    float countGlobal = 0.f;
    float area = 0.f;
    float3 irradianceCaustic = {};
    float3 irradianceGlobal = {};
    uint radiusCaustic = limit;
    uint radiusGlobal = limit;
    bool causticDone = false;
    bool globalDone = false;

    // Each accepted bin is visited once. Radius selection uses actual photon
    // counts independently for caustic/global, while the identical accepted
    // support contributes to numerator and surface-area denominator.
    // There are no group barriers: early exits and per-pixel radii are safe.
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
            float4 caustic = gCausticFlux[neighbor];
            float4 global = gGlobalFlux[neighbor];
            if (!all(isfinite(caustic)) || !all(isfinite(global)) ||
                any(caustic < 0.f) || any(global < 0.f)) continue;
            area += normalArea.w;
            powerCaustic += caustic.rgb;
            powerGlobal += global.rgb;
            countCaustic += caustic.w;
            countGlobal += global.w;
        }
        if (radius < firstRadius || area <= 0.f) continue;
        if (!causticDone && (countCaustic >= float(targetPhotons) || radius == limit))
        {
            irradianceCaustic = powerCaustic / area;
            radiusCaustic = radius;
            causticDone = true;
        }
        if (!globalDone && (countGlobal >= float(targetPhotons) || radius == limit))
        {
            irradianceGlobal = powerGlobal / area;
            radiusGlobal = radius;
            globalDone = true;
        }
        if (causticDone && globalDone) break;
    }
    float3 irradiance = irradianceCaustic + irradianceGlobal;
    if (all(isfinite(irradiance)))
        gIrradiance[pixel] = float4(irradiance, float(max(radiusCaustic, radiusGlobal)));
}
