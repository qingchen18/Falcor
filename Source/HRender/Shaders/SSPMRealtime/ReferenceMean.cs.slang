Texture2D<float4> gInput;
RWTexture2D<float4> gMean;
cbuffer MeanCB { uint2 screenDim; uint samples; };
[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    if (any(id.xy>=screenDim)) return;
    float3 value=gInput[id.xy].rgb;
    if (samples>0u) value=lerp(gMean[id.xy].rgb,value,rcp(float(samples+1u)));
    gMean[id.xy]=float4(value,1);
}
