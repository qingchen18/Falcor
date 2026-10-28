// Optional old 11x11 bilateral filter, using actual desktop dimensions and a defined diagnostic input.
cbuffer PerFrame { uint2 screenDim; float sigma; float rangeSigma; };
Texture2D<float4> gInput;
RWTexture2D<float4> gFilteredImage;
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim)) return;
    float3 center = gInput[id.xy].rgb;
    float3 sum = float3(0.f);
    float weights = 0.f;
    for (int y = -5; y <= 5; ++y)
    for (int x = -5; x <= 5; ++x)
    {
        int2 other = clamp(int2(id.xy) + int2(x,y), int2(0), int2(screenDim)-1);
        float3 color = gInput[other].rgb;
        float3 difference = color - center;
        float weight = exp(-0.5f * (float(x*x+y*y)/(sigma*sigma) + dot(difference,difference)/(rangeSigma*rangeSigma)));
        weights += weight;
        sum += weight * color;
    }
    gFilteredImage[id.xy] = float4(sum / max(weights, 1e-20f), 1.f);
}
