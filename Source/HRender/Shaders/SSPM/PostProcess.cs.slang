// Same projection and raw flux contract as old SSPM, without an otherwise empty DXR pipeline.
cbuffer PerFrame { uint2 screenDim; float4x4 viewProjMat; float wGlobal; };
Texture2D<float4> gPosW;
Texture2D<float4> gThp;
Texture2D<float4> gDiffuseRadianceHitDist;
Texture2D<float4> gEmissive;
Texture2D<float4> gPhotonRadianceFinal;
SamplerState gSampler;
RWTexture2D<float4> gSpecularRadianceHitDist;
RWTexture2D<float4> gPhotonImage;
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim)) return;
    float4 flux = float4(0.f);
    float4 position = gPosW[id.xy];
    float4 projected = mul(viewProjMat, float4(position.xyz,1.f));
    if (position.w > 0.5f && all(isfinite(projected)) && projected.w > 0.f)
    {
        float3 ndc = projected.xyz / projected.w;
        float2 coord = ndc.xy * float2(0.5f,-0.5f) + 0.5f;
        if (all(coord >= 0.f) && all(coord <= 1.f) && ndc.z >= 0.f && ndc.z <= 1.f)
            flux = gPhotonRadianceFinal.SampleLevel(gSampler, coord, 0);
    }
    gSpecularRadianceHitDist[id.xy] = flux;
    // Explicit P4 diagnostic output. Old gPhotonImage writes were commented out.
    // This does not replace or modify the raw-flux input to NRD.
    float4 albedoDepth = gDiffuseRadianceHitDist[id.xy];
    float3 color = flux.rgb * albedoDepth.rgb * (wGlobal * 0.05f / 3.14159265358979323846f) * gThp[id.xy].rgb;
    color += gEmissive[id.xy].rgb;
    gPhotonImage[id.xy] = float4(all(isfinite(color)) ? color : float3(0.f), 1.f);
}
