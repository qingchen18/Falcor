#include "FixedBudget.slangh"
#if DENSITY_MOMENTS
#include "FixedBudgetMoments.slangh"
#endif

StructuredBuffer<DensityPhoton> gPhotons;
StructuredBuffer<uint> gCounters;
RWStructuredBuffer<uint64_t> gBinKeys;
RWStructuredBuffer<uint> gOffsets;
RWStructuredBuffer<uint> gMaxFlux;
RWStructuredBuffer<uint2> gAssignments;
RWStructuredBuffer<uint> gOrder;
RWStructuredBuffer<uint> gPhotonCdf;
RWStructuredBuffer<DensityBin> gBins;
#if DENSITY_MOMENTS
RWStructuredBuffer<float3> gMoments;
#endif
#if DENSITY_PACKED
RWStructuredBuffer<uint64_t> gParentKeys;
RWStructuredBuffer<uint> gParentMasks;
RWStructuredBuffer<uint> gParentChildren;
#endif
RWStructuredBuffer<uint> gActiveBins;
RWStructuredBuffer<uint> gTotals;
RWStructuredBuffer<uint> gFailure;
RWByteAddressBuffer gArgs;

[numthreads(1, 1, 1)]
void prepareArgs()
{
    uint count = min(gCounters[1], capacity);
    gArgs.Store3(0, uint3((count + 255u) / 256u, 1u, 1u));
}

uint insertBin(uint64_t key)
{
    if (key == uint64_t(0)) return kInvalid;
    uint slot = densityHash(key);
    for (uint i = 0; i < 64u; ++i)
    {
        uint64_t previous;
        InterlockedCompareExchange(gBinKeys[slot], uint64_t(0), key, previous);
        if (previous == uint64_t(0))
        {
            uint index;
            InterlockedAdd(gTotals[3], 1u, index);
            gActiveBins[index] = slot;
            return slot;
        }
        if (previous == key) return slot;
        slot = (slot + 1u) & (kDensityBinSlots - 1u);
    }
    return kInvalid;
}

[numthreads(256, 1, 1)]
void countBins(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= min(gCounters[1], capacity)) return;
    DensityPhoton photon = gPhotons[id.x];
    uint component = (photon.kind & 2u) != 0u ? 0u : 1u;
    float3 cell = floor(photon.position / densityStep(component));
    uint64_t key = uint64_t(0);
    if (all(isfinite(cell)) && all(abs(cell) <= 1048575.f)) key = densityKey(int3(cell), component);
    uint4 peers = WaveMatch(uint(key)) & WaveMatch(uint(key >> 32u));
    uint leader = peers.x != 0u ? firstbitlow(peers.x) : peers.y != 0u ? 32u + firstbitlow(peers.y) :
        peers.z != 0u ? 64u + firstbitlow(peers.z) : 96u + firstbitlow(peers.w);
    uint slot = kInvalid;
    if (WaveGetLaneIndex() == leader) slot = insertBin(key);
    slot = WaveReadLaneAt(slot, leader);
    if (slot == kInvalid)
    {
        InterlockedOr(gFailure[0], 8u);
        gAssignments[id.x] = uint2(kInvalid, 0u);
        return;
    }
    float mass = dot(photon.power, kDensityLuma);
    uint index = 0;
    uint rank = WaveMultiPrefixSum(1u, peers);
    uint count = countbits(peers.x) + countbits(peers.y) + countbits(peers.z) + countbits(peers.w);
    if (WaveGetLaneIndex() == leader) InterlockedAdd(gOffsets[slot], count, index);
    index = WaveReadLaneAt(index, leader) + rank;
    if (WaveActiveAllEqual(slot)) mass = WaveActiveMax(mass);
    if (!WaveActiveAllEqual(slot) || WaveIsFirstLane()) InterlockedMax(gMaxFlux[slot], asuint(mass));
    gAssignments[id.x] = uint2(slot, index);
}

[numthreads(256, 1, 1)]
void scatterBins(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= min(gCounters[1], capacity)) return;
    uint2 assignment = gAssignments[id.x];
    if (assignment.x != kInvalid) gOrder[gOffsets[assignment.x] + assignment.y] = id.x;
}

[numthreads(1, 1, 1)]
void prepareSummaryArgs()
{
    uint count = gTotals[3];
    gArgs.Store3(12, uint3(min(count, kDensityBinRow), (count + kDensityBinRow - 1u) / kDensityBinRow, 1u));
}

#if DENSITY_PACKED
void addParentChild(uint childSlot)
{
    uint64_t childKey = gBinKeys[childSlot];
    int3 cell = int3(uint(childKey) & 2097151u, uint(childKey >> 21u) & 2097151u,
        uint(childKey >> 42u) & 2097151u) - 1048576;
    uint64_t key = densityKey(cell >> 1, uint(childKey >> 63u));
    uint slot = densityHash(key);
    for (uint attempt = 0u; attempt < 64u; ++attempt)
    {
        uint64_t previous;
        InterlockedCompareExchange(gParentKeys[slot], uint64_t(0), key, previous);
        if (previous == uint64_t(0) || previous == key)
        {
            if (previous == uint64_t(0)) InterlockedAdd(gTotals[5], 1u);
            uint child = densityChild(cell);
            gParentChildren[slot * 8u + child] = childSlot;
            InterlockedOr(gParentMasks[slot], 1u << child);
            return;
        }
        slot = (slot + 1u) & (kDensityBinSlots - 1u);
    }
    InterlockedOr(gFailure[0], 512u);
}
#endif

[numthreads(32, 1, 1)]
void summarizeBins(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint activeBin = group.y * kDensityBinRow + group.x;
    if (activeBin >= gTotals[3]) return;
    uint slot = gActiveBins[activeBin];
    uint begin = gOffsets[slot], end = gOffsets[slot + 1u];
    if (begin == end) return;
    if (WaveGetLaneCount() < 32u)
    {
        if (lane == 0u) InterlockedOr(gFailure[0], 16u);
        return;
    }
    DensityBin bin = (DensityBin)0;
    bin.minimum = bin.normalMin = float3(3.402823e38f);
    bin.maximum = bin.normalMax = -bin.minimum;
    DensityPhoton first = gPhotons[gOrder[begin]];
    uint2 surface = densitySurface(first);
    bin.instance = surface.x;
    bin.material = surface.y;
    bin.side = densitySide(first);
    bin.planeAnchor = first.position;
    bin.planeNormal = normalize(first.normal);
#if DENSITY_MOMENTS
    DensityMoments moments = (DensityMoments)0;
    float invRadius = 1.f / densityRadius((first.kind & 2u) != 0u ? 0u : 1u);
#endif
    // Integer intervals are strictly positive and cannot wrap. The renderer
    // uses the represented probability, including quantization, in the PDF.
    uint unitLimit = min(65535u, 0xffffffffu / (end - begin));
    float maxFlux = asfloat(gMaxFlux[slot]);
    for (uint base = begin; base < end; base += 32u)
    {
        uint address = base + lane;
        bool active = address < end;
        DensityPhoton p = active ? gPhotons[gOrder[address]] : first;
        float3 n = normalize(p.normal);
        float relative = maxFlux > 0.f ? saturate(dot(p.power, kDensityLuma) / maxFlux) : 0.f;
        uint mass = active ? max(1u, uint(round(relative * float(unitLimit)))) : 0u;
        uint prefix = WavePrefixSum(mass) + mass;
        if (active) gPhotonCdf[address] = bin.totalWeight + prefix;
        bin.totalWeight += WaveActiveSum(mass);
        bin.minimum = min(bin.minimum, WaveActiveMin(active ? p.position : float3(3.402823e38f)));
        bin.maximum = max(bin.maximum, WaveActiveMax(active ? p.position : float3(-3.402823e38f)));
        bin.normalMin = min(bin.normalMin, WaveActiveMin(active ? n : float3(3.402823e38f)));
        bin.normalMax = max(bin.normalMax, WaveActiveMax(active ? n : float3(-3.402823e38f)));
        float3 delta = p.position - first.position;
        bin.planeDepth = max(bin.planeDepth, WaveActiveMax(abs(dot(delta, bin.planeNormal))));
        bin.planeReach = max(bin.planeReach, WaveActiveMax(dot(delta, delta)));
        float3 flux = active ? p.power * .5f : float3(0.f);
        bin.flux += WaveActiveSum(flux);
#if DENSITY_MOMENTS
        DensityMoments values = densityPhotonMoments(flux, densityTangent(delta, bin.planeNormal) * invRadius);
        [unroll] for (uint i = 1u; i < kDensityMomentCount; ++i) moments.value[i] += WaveActiveSum(values.value[i]);
#endif
        if (WaveActiveAnyTrue(active && (any(densitySurface(p) != surface) || densitySide(p) != bin.side))) bin.mixedSurface = 1u;
    }
    if (lane == 0u)
    {
        bin.planeReach = sqrt(bin.planeReach);
        gBins[slot] = bin;
#if DENSITY_MOMENTS
        if (bin.mixedSurface == 0u)
        {
            moments.value[0] = bin.flux;
            [unroll] for (uint i = 0u; i < kDensityMomentCount; ++i) gMoments[slot * kDensityMomentCount + i] = moments.value[i];
        }
#endif
#if DENSITY_PACKED
        addParentChild(slot);
#endif
        InterlockedMax(gTotals[4], end - begin);
        if (!all(isfinite(bin.flux))) InterlockedOr(gFailure[0], 32u);
    }
}
