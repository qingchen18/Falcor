#include "Utils/Math/MathConstants.slangh"
cbuffer ComposeCB
{
    uint2 screenDim;
    float4x4 viewProjMat;
    float normalThreshold;
    float planeTolerance;
};
Texture2D<float4> gPosW;
Texture2D<float4> gThp;
Texture2D<float4> gEmissive;
Texture2D<float4> gDiffuseRadianceHitDist;
Texture2D<float4> gPathInfo;
Texture2D<uint2> sspmTerminalSurface;
Texture2D<float4> sspmTerminalNormal;
Texture2D<float4> gReceiverPosition;
Texture2D<float4> gReceiverNormalArea;
Texture2D<uint2> gReceiverSurface;
Texture2D<float4> gIrradiance;
RWTexture2D<float4> gOutput;

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= screenDim)) return;
    uint2 pixel = tid.xy;
    float3 irradiance = float3(0.f);
    float4 position = gPosW[pixel];
    float4 terminalNormal = sspmTerminalNormal[pixel];
    float4 projected = mul(viewProjMat, float4(position.xyz, 1.f));
    if (position.w > .5f && terminalNormal.w > .5f && all(isfinite(projected)) && projected.w > 0.f)
    {
        float3 ndc = projected.xyz / projected.w;
        float2 uv = ndc.xy * float2(.5f, -.5f) + .5f;
        if (all(uv >= 0.f) && all(uv < 1.f) && ndc.z >= 0.f && ndc.z <= 1.f)
        {
            // Manually reconstruct the four bilinear taps and reject geometry
            // mismatches before renormalizing. Never interpolate across a wall,
            // another instance/material, a depth edge, or an atlas miss.
            float2 texel = uv * float2(screenDim) - .5f;
            // A primary diffuse hit is already at this exact pinhole pixel.
            // Reprojection would introduce unnecessary FMA/reciprocal rounding
            // next to invalid atlas pixels. Optical chains still need the
            // projected terminal point instead of the primary pixel domain.
            if (gPathInfo[pixel].x == 1.f) texel = float2(pixel);
            int2 base = int2(floor(texel));
            float2 fraction = texel - floor(texel);
            float totalWeight = 0.f;
            uint2 surface = sspmTerminalSurface[pixel];
            for (uint y = 0; y < 2; ++y)
                for (uint x = 0; x < 2; ++x)
                {
                    int2 q = base + int2(x, y);
                    if (any(q < 0) || any(q >= int2(screenDim))) continue;
                    float4 receiver = gReceiverPosition[q];
                    float4 normalArea = gReceiverNormalArea[q];
                    float3 delta = position.xyz - receiver.xyz;
                    float footprint = sqrt(max(0.f, normalArea.w));
                    if (receiver.w <= .5f || !all(gReceiverSurface[q] == surface) || footprint <= 0.f ||
                        dot(terminalNormal.xyz, normalArea.xyz) < normalThreshold ||
                        abs(dot(normalArea.xyz, delta)) > max(1e-6f, planeTolerance * footprint)) continue;
                    float weight = (x ? fraction.x : 1.f - fraction.x) * (y ? fraction.y : 1.f - fraction.y);
                    irradiance += gIrradiance[q].rgb * weight;
                    totalWeight += weight;
                }
            // A projected pixel center can differ by a few ulps between FMA
            // and separate arithmetic. Never amplify that numerical sliver at
            // an invalid atlas boundary into a full-strength lighting sample.
            float minimumWeight = max(1e-4f, 16.f * 1.1920928955078125e-7f * float(max(screenDim.x, screenDim.y)));
            irradiance = totalWeight > minimumWeight ? irradiance / totalWeight : float3(0.f);
        }
    }
    float3 color = gEmissive[pixel].rgb;
    if (position.w > .5f)
        color += gThp[pixel].rgb * gDiffuseRadianceHitDist[pixel].rgb * (M_1_PI * irradiance);
    gOutput[pixel] = float4(all(isfinite(color)) ? max(color, 0.f) : float3(0.f), 1.f);
}
