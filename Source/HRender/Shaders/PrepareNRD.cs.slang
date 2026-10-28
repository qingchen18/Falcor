Texture2D<float> gSourceViewZ;
Texture2D<float4> gPosition;
RWTexture2D<float> gViewZ;
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    gViewZ.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) return;
    float z = gSourceViewZ[tid.xy];
    // NRD's denoising range is 10000. Zero depth would be interpreted as near geometry.
    gViewZ[tid.xy] = gPosition[tid.xy].w > 0.5f && isfinite(z) && z > 0.f && z < 10000.f ? z : 1000000.f;
}
