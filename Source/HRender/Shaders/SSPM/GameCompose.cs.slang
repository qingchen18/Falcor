// Keep the thesis flux normalization fixed; apply camera throughput exactly once.
cbuffer PerFrame { uint weightedCamera; };
Texture2D<float4> gSpecularRadianceHitDist;
Texture2D<float4> gDiffuseRadianceHitDist;
Texture2D<float4> gPosW;
Texture2D<float> gLinDepth;
Texture2D<float4> gThp;
Texture2D<float4> gEmissive;
RWTexture2D<float4> finalOutput;

[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    finalOutput.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    const float pi = 3.14159265358979323846f;
    const float weight = (1.f / pi) * (1.f / (pi * 0.08f * 0.08f)) * 0.05f;
    float z = gLinDepth[id.xy];
    bool valid = gPosW[id.xy].w > .5f && isfinite(z) && z > 0.f && z < 10000.f;
    float3 radiance = gDiffuseRadianceHitDist[id.xy].rgb * gSpecularRadianceHitDist[id.xy].rgb * weight;
    radiance = valid ? radiance : float3(0.f);
    if (weightedCamera != 0u)
        radiance = radiance * gThp[id.xy].rgb + gEmissive[id.xy].rgb;
    finalOutput[id.xy] = float4(radiance, 1.f);
}
