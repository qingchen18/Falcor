cbuffer ResolveCB { uint2 screenDim; };
ByteAddressBuffer gCausticBits;
ByteAddressBuffer gGlobalBits;
RWTexture2D<float4> gCausticFlux;
RWTexture2D<float4> gGlobalFlux;

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= screenDim)) return;
    uint address = (tid.y * screenDim.x + tid.x) * 16u;
    uint4 caustic = gCausticBits.Load4(address);
    uint4 global = gGlobalBits.Load4(address);
    // RGB is incident power, alpha is the actual photon count (no filter weight).
    gCausticFlux[tid.xy] = float4(asfloat(caustic.xyz), float(caustic.w));
    gGlobalFlux[tid.xy] = float4(asfloat(global.xyz), float(global.w));
}
