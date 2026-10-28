#include "AuxiliaryPower.slangh"

cbuffer AuxPrecisionProbeCB
{
    uint eventCount;
    uint powerBits;
};
RWByteAddressBuffer gProbeWrite;
ByteAddressBuffer gProbeRead;
RWStructuredBuffer<uint4> gProbeReduced;

[numthreads(64, 1, 1)]
void scatter(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= eventCount) return;
    float p = asfloat(powerBits);
    float3 power = float3(p, .5f * p, .25f * p);
    // Constant equal events make arrival order irrelevant, while exercising
    // the real UAV CAS path. Bucket 0 is the old single accumulation chain.
    auxiliaryAccumulate(gProbeWrite, 0u, power);
    auxiliaryAccumulate(gProbeWrite, 1u + (tid.x & (kAuxPrivatePowerShards - 1u)), power);
}

[numthreads(1, 1, 1)]
void resolve(uint3 tid : SV_DispatchThreadID)
{
    // Buckets 1..8 use exactly the same tree and uint count reduction as the
    // auxiliary receiver resolve; the CPU only reads its GPU-produced result.
    gProbeReduced[0] = auxiliaryReducePower8(gProbeRead, 16u);
}
