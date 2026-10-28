// Retain legacy half-resolution nearest gather, throughput and 0..8 frame average.
cbuffer CB
{
    uint2 gDimensions;
    uint gFrameCount;
    uint gHistoryFrames;
    uint gFreezeAfterHistory;
};
Texture2D<float4> gRadiance2x;
Texture2D<float4> gThp;
RWTexture2D<float4> gPhotonImage;
RWTexture2D<float4> gSpecularRadianceHitDist;

[numthreads(8, 8, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gDimensions)) return;
    const float4 gathered = gRadiance2x[pixel / 2u];
    float3 radiance = gathered.xyz * gThp[pixel].xyz;
    gSpecularRadianceHitDist[pixel] = float4(radiance, gathered.w);
    if (gFrameCount > 0)
    {
        if (gFreezeAfterHistory != 0 && gFrameCount > gHistoryFrames) return;
        radiance = (gPhotonImage[pixel].xyz * float(gFrameCount) + radiance) / float(gFrameCount + 1u);
    }
    gPhotonImage[pixel] = float4(radiance, 1.f);
}
