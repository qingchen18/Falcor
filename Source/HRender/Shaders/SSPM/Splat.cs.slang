// The active old splat sums a 7x7 neighborhood. Its world-radius test was commented out.
cbuffer PerFrame { uint2 screenDim; };
Texture2D<float4> gPosW;
Texture2D<float4> gPhotonRadiance;
RWTexture2D<float4> gPhotonRadianceFinal;
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim)) return;
    float4 sum = float4(0.f);
    if (gPosW[id.xy].w > 0.5f)
    {
        [unroll] for (int y = -3; y <= 3; ++y)
        [unroll] for (int x = -3; x <= 3; ++x)
        {
            int2 other = int2(id.xy) + int2(x,y);
            if (all(other >= 0) && all(other < int2(screenDim))) sum += gPhotonRadiance[other];
        }
    }
    gPhotonRadianceFinal[id.xy] = sum;
}
