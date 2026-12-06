Texture2D<float4> gSrc;

cbuffer ToneMapCB
{
    float exposureScale;
    uint useAces;
};

float3 acesFilm(float3 x)
{
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float4 main(float2 texC : TEXCOORD, float4 posH : SV_POSITION) : SV_TARGET
{
    int2 px = int2(posH.xy);
    float3 c = max(0.f, gSrc[px].rgb * exposureScale);
    if (useAces != 0u) c = acesFilm(c);
    return float4(c, 1.f);
}
