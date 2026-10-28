cbuffer ResolveCB { uint2 screenDim; };
ByteAddressBuffer gCausticBits;
ByteAddressBuffer gGlobalBits;
RWTexture2D<float4> gCausticFlux;
RWTexture2D<float4> gGlobalFlux;
RWTexture2D<float4> sspmCausticFluxFold0;
RWTexture2D<float4> sspmCausticFluxFold1;
RWTexture2D<float4> sspmGlobalFluxFold0;
RWTexture2D<float4> sspmGlobalFluxFold1;

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= screenDim)) return;
    uint address = (tid.y * screenDim.x + tid.x) * 32u;
    uint4 c0 = gCausticBits.Load4(address);
    uint4 c1 = gCausticBits.Load4(address + 16u);
    uint4 g0 = gGlobalBits.Load4(address);
    uint4 g1 = gGlobalBits.Load4(address + 16u);
    // Each fold's RGB estimates the FULL source power, normalized by that
    // source's actual fold quota. Alpha is its unscaled photon count.
    sspmCausticFluxFold0[tid.xy] = float4(asfloat(c0.xyz), float(c0.w));
    sspmCausticFluxFold1[tid.xy] = float4(asfloat(c1.xyz), float(c1.w));
    sspmGlobalFluxFold0[tid.xy] = float4(asfloat(g0.xyz), float(g0.w));
    sspmGlobalFluxFold1[tid.xy] = float4(asfloat(g1.xyz), float(g1.w));
    // Compatibility diagnostics average the two unbiased power estimates,
    // while keeping the count of all deposited photons, even for odd N.
    gCausticFlux[tid.xy] = float4(.5f * (asfloat(c0.xyz) + asfloat(c1.xyz)), float(c0.w + c1.w));
    gGlobalFlux[tid.xy] = float4(.5f * (asfloat(g0.xyz) + asfloat(g1.xyz)), float(g0.w + g1.w));
}
