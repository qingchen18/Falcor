cbuffer PerFrame { uint2 screenDim; uint gSecondLayer; };
ByteAddressBuffer gFluxBits;
ByteAddressBuffer gSecondaryFluxBits;
RWTexture2D<float4> gPhotonRadiance;
RWTexture2D<float4> gSecondaryFlux;
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim)) return;
    uint address = (id.y * screenDim.x + id.x) * 12u;
    // Old clear alpha was one; it is summed by the subsequent 7x7 gather.
    gPhotonRadiance[id.xy] = float4(asfloat(gFluxBits.Load3(address)), 1.f);
    if (gSecondLayer != 0u) gSecondaryFlux[id.xy] = float4(asfloat(gSecondaryFluxBits.Load3(address)), 1.f);
}
