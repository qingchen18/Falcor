Texture2D<float4> gAlbedo;
Texture2D<float4> gFlux;
Texture2D<float4> gPosition;
Texture2D<float> gViewZ;
RWTexture2D<float4> gOutput;
cbuffer FinalShadingCB { uint gInputIsRadiance; };

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    gOutput.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) return;
    // Preserve HRender 5.2's research normalization, independently of the gather radius.
    const float pi = 3.14159265358979323846f;
    const float weight = (1.f / pi) * (1.f / (pi * 0.08f * 0.08f)) * 0.05f;
    float z = gViewZ[tid.xy];
    bool valid = gPosition[tid.xy].w > 0.5f && isfinite(z) && z > 0.f && z < 10000.f;
    float3 radiance = gInputIsRadiance != 0 ? gFlux[tid.xy].rgb : gAlbedo[tid.xy].rgb * gFlux[tid.xy].rgb * weight;
    gOutput[tid.xy] = float4(valid ? radiance : float3(0.f), 1.f);
}
