#include "FixedBudgetMoments.slangh"

StructuredBuffer<Terminal> gTerminals;
StructuredBuffer<DensityPhoton> gPhotons;
StructuredBuffer<uint64_t> gBinKeys;
StructuredBuffer<uint> gOffsets;
StructuredBuffer<uint> gOrder;
StructuredBuffer<uint> gPhotonCdf;
StructuredBuffer<DensityBin> gBins;
StructuredBuffer<float3> gMoments;
StructuredBuffer<uint64_t> gParentKeys;
StructuredBuffer<uint> gParentMasks;
StructuredBuffer<uint> gParentChildren;
RWStructuredBuffer<uint> gTotals;
RWStructuredBuffer<uint> gFailure;
RWStructuredBuffer<uint> gQueryStatus;
RWStructuredBuffer<float4> gProbe;
RWTexture2DArray<float4> gCaustic;
RWTexture2DArray<float4> gGlobal;

static const uint kLocalRanges = 512u;
static const uint kCompactTileWidth = 8u;
groupshared uint sSlots[kLocalRanges];
groupshared float sMassCdf[kLocalRanges];
#if DENSITY_ADAPTIVE
groupshared float sRangeRadius[kLocalRanges];
#endif
groupshared float3 sPositions[32];
groupshared float3 sNormals[32];
groupshared uint3 sSurfaces[32];
groupshared uint sRemaining;
groupshared uint sMembers;
groupshared ReceiverBounds sReceiver;

#if DENSITY_POOL
struct PoolPhoton
{
    float3 position;
    float3 normal;
    float3 flux;
    uint3 surface;
#if DENSITY_ADAPTIVE
    float radius;
#endif
};
groupshared PoolPhoton sPool[128];
#endif

struct LocalQuery
{
    uint count;
    uint photons;
    float mass;
    DensityMoments exact;
#if DENSITY_POOL && DENSITY_ADAPTIVE
    bool resolveDenseCaustic;
#endif
};

uint compactSlot(uint64_t key)
{
    if (key == uint64_t(0)) return kInvalid;
    uint slot = densityHash(key);
    for (uint attempt = 0u; attempt < 64u; ++attempt)
    {
#if DENSITY_PACKED
        uint64_t current = gParentKeys[slot];
#else
        uint64_t current = gBinKeys[slot];
#endif
        if (current == key) return slot;
        if (current == uint64_t(0)) break;
        slot = (slot + 1u) & (kDensityBinSlots - 1u);
    }
    return kInvalid;
}

void addRange(inout LocalQuery query, uint slot, ReceiverBounds receiver, uint component, bool useMoments)
{
    DensityBin bin = (DensityBin)0;
    float2 bounds = 0.f;
    float radius = densityRadius(component);
    float bandwidth = radius;
    uint photons = 0u;
    if (slot != kInvalid)
    {
        bin = gBins[slot];
        photons = gOffsets[slot + 1u] - gOffsets[slot];
#if DENSITY_ADAPTIVE
        if (component == 0u && bin.mixedSurface == 0u)
        {
            // Deposit-attached bandwidth. Every photon retains its unit-area
            // normalized kernel as receiver position or camera angle changes.
            const float targetPhotons = 96.f;
            float expected = float(photons) * M_PI / (densityCellScale * densityCellScale);
            bandwidth *= clamp(sqrt(targetPhotons / max(targetPhotons, expected)), .2f, 1.f);
        }
#endif
        bounds = contributionBounds(receiver, bin, bandwidth);
    }
    bool sampleRange = bounds.y > 0.f;
#if DENSITY_MOMENTS
    // The polynomial is exact in this tangent frame. Curved or mixed
    // surfaces stay in the same weighted sampler as support boundaries.
    bool certified = useMoments && bandwidth == radius && bounds.x > 0.f && receiver.normalSpread == 0.f
        && all(receiver.normal == bin.planeNormal);
    if (WaveActiveAnyTrue(certified))
    {
        DensityMoments translated = (DensityMoments)0;
        if (certified)
        {
            DensityMoments moments;
            [unroll] for (uint i = 0u; i < kDensityMomentCount; ++i) moments.value[i] = gMoments[slot * kDensityMomentCount + i];
            float2 offset = densityTangent(bin.planeAnchor - receiver.center, receiver.normal) / radius;
            translated = shiftDensityMoments(moments, offset);
        }
        [unroll] for (uint i = 0u; i < kDensityMomentCount; ++i) query.exact.value[i] += WaveActiveSum(translated.value[i]);
        sampleRange = sampleRange && !certified;
    }
#endif
    uint active = WaveActiveCountBits(sampleRange);
    if (active == 0u) return;
#if DENSITY_POOL && DENSITY_ADAPTIVE
    query.resolveDenseCaustic = query.resolveDenseCaustic || WaveActiveAnyTrue(sampleRange && bandwidth < .65f * radius);
#endif
    float mass = sampleRange ? dot(bin.flux, kDensityLuma) * bounds.y : 0.f;
    float cumulative = query.mass + WavePrefixSum(mass) + mass;
    uint index = query.count + WavePrefixCountBits(sampleRange);
    if (sampleRange)
    {
        if (index < kLocalRanges)
        {
            sSlots[index] = slot;
            sMassCdf[index] = cumulative;
#if DENSITY_ADAPTIVE
            sRangeRadius[index] = bandwidth;
#endif
        }
    }
    query.count += active;
    query.photons += WaveActiveSum(sampleRange ? photons : 0u);
    query.mass = WaveReadLaneAt(cumulative, firstbithigh(WaveActiveBallot(sampleRange).x));
}

LocalQuery queryRanges(ReceiverBounds receiver, uint component, bool useMoments, uint lane)
{
    LocalQuery query = (LocalQuery)0;
    float radius = densityRadius(component);
    float step = densityStep(component);
#if DENSITY_PACKED
    step *= 2.f;
#endif
    float reach = radius * 1.001f;
    int3 lower = int3(clamp(floor((receiver.minimum - reach) / step), -1048575.f, 1048575.f));
    int3 upper = int3(clamp(floor((receiver.maximum + reach) / step), -1048575.f, 1048575.f));
    float3 normal = abs(receiver.normal);
    uint w = normal.x >= max(normal.y, normal.z) ? 0u : normal.y >= normal.z ? 1u : 2u;
    uint u = (w + 1u) % 3u, v = (w + 2u) % 3u;
    uint columns = uint(upper[u] - lower[u] + 1);
    uint area = columns * uint(upper[v] - lower[v] + 1);
    if (any(upper - lower > int3(7)) || any(upper < lower))
    {
        if (lane == 0u) InterlockedOr(gFailure[0], 2048u);
        return query;
    }
    float3 magnitude = abs(receiver.center);
    float margin = 2e-6f * max(1.f, max(magnitude.x, max(magnitude.y, magnitude.z)));
    float slab = radius * .01f + receiver.planeSpread + receiver.normalSpread * reach + margin;
    float halfWidth = (slab + .5f * step * (normal[u] + normal[v])) / normal[w];
    for (uint base = 0u; base < area; base += 32u)
    {
        uint address = base + lane;
        int3 cell = {};
        cell[u] = lower[u] + int(address % columns);
        cell[v] = lower[v] + int(address / columns);
        float du = (float(cell[u]) + .5f) * step - receiver.center[u];
        float dv = (float(cell[v]) + .5f) * step - receiver.center[v];
        float center = receiver.center[w] - (du * receiver.normal[u] + dv * receiver.normal[v]) / receiver.normal[w];
        int first = max(lower[w], int(clamp(floor((center - halfWidth) / step), -1048576.f, 1048576.f)));
        int last = min(upper[w], int(clamp(floor((center + halfWidth) / step), -1048576.f, 1048576.f)));
        int depthCount = address < area ? max(0, last - first + 1) : 0;
        int maxDepth = WaveActiveMax(depthCount);
        for (int offset = 0; offset < maxDepth; ++offset)
        {
            cell[w] = first + offset;
            uint slot = offset < depthCount ? compactSlot(densityKey(cell, component)) : kInvalid;
#if DENSITY_PACKED
            uint children = slot != kInvalid ? gParentMasks[slot] : 0u;
            uint activeChildren = WaveActiveBitOr(children);
            while (activeChildren != 0u)
            {
                uint child = firstbitlow(activeChildren);
                uint childSlot = (children & (1u << child)) != 0u ? gParentChildren[slot * 8u + child] : kInvalid;
                addRange(query, childSlot, receiver, component, useMoments);
                activeChildren &= activeChildren - 1u;
            }
#else
            addRange(query, slot, receiver, component, useMoments);
#endif
        }
    }
    if (query.count > kLocalRanges)
    {
        if (lane == 0u) InterlockedOr(gFailure[0], 1024u);
        query.count = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    return query;
}

uint compactRandom(inout uint state)
{
    state += 0x9e3779b9u;
    return qualitySeedHash(state);
}

float compactUnit(inout uint state)
{
    return float(compactRandom(state) >> 8u) * (1.f / 16777216.f);
}

uint compactSampleRange(LocalQuery query, float u, out float pdf)
{
    const float uniformMix = .02f;
    uint index;
    if (query.mass <= 0.f || u < uniformMix)
    {
        float uniform = query.mass > 0.f ? u / uniformMix : u;
        index = min(query.count - 1u, uint(uniform * float(query.count)));
    }
    else
    {
        float target = min((u - uniformMix) / (1.f - uniformMix), .99999988f) * query.mass;
        uint lo = 0u, hi = query.count - 1u;
        while (lo < hi)
        {
            uint mid = (lo + hi) / 2u;
            if (sMassCdf[mid] <= target) lo = mid + 1u;
            else hi = mid;
        }
        index = lo;
    }
    float prior = index == 0u ? 0.f : sMassCdf[index - 1u];
    pdf = query.mass > 0.f ? uniformMix / float(query.count)
        + (1.f - uniformMix) * max(0.f, sMassCdf[index] - prior) / query.mass : 1.f / float(query.count);
    return index;
}

float compactBandwidth(uint index, float radius)
{
#if DENSITY_ADAPTIVE
    return sRangeRadius[index];
#else
    return radius;
#endif
}

uint compactSamplePhoton(uint slot, uint bits, out float pdf)
{
    uint begin = gOffsets[slot], end = gOffsets[slot + 1u];
    uint total = gBins[slot].totalWeight;
    uint target = uint((uint64_t(bits) * uint64_t(total)) >> 32u);
    uint lo = begin, hi = end - 1u;
    while (lo < hi)
    {
        uint mid = (lo + hi) / 2u;
        if (gPhotonCdf[mid] <= target) lo = mid + 1u;
        else hi = mid;
    }
    uint prior = lo == begin ? 0u : gPhotonCdf[lo - 1u];
    pdf = float(gPhotonCdf[lo] - prior) / float(total);
    return gOrder[lo];
}

void preparePool(LocalQuery query, uint lane, uint state, float radius)
{
#if DENSITY_POOL
    if (query.photons <= densitySamples || query.count == 0u) return;
    uint poolCount = densitySamples * min(4u, 128u / densitySamples);
    for (uint i = lane; i < poolCount; i += 32u)
    {
        float u = (float(i) + compactUnit(state)) / float(poolCount);
        float rangePdf, photonPdf;
        uint index = compactSampleRange(query, u, rangePdf);
        DensityPhoton photon = gPhotons[compactSamplePhoton(sSlots[index], compactRandom(state), photonPdf)];
        PoolPhoton candidate;
        candidate.position = photon.position;
        candidate.normal = normalize(photon.normal);
        candidate.flux = .5f * photon.power / (rangePdf * photonPdf);
        candidate.surface = uint3(densitySurface(photon), densitySide(photon));
#if DENSITY_ADAPTIVE
        candidate.radius = compactBandwidth(index, radius);
#endif
        sPool[i] = candidate;
    }
    GroupMemoryBarrierWithGroupSync();
#endif
}

float3 compactExact(LocalQuery query, Terminal terminal, float3 normal, float radius)
{
    float3 sum = {}, correction = {};
    for (uint i = 0u; i < query.count; ++i)
    {
        uint slot = sSlots[i];
        for (uint j = gOffsets[slot]; j < gOffsets[slot + 1u]; ++j)
        {
            DensityPhoton photon = gPhotons[gOrder[j]];
            float3 term = .5f * photon.power * densityWeight(photon, terminal, normal, compactBandwidth(i, radius));
            float3 corrected = term - correction;
            precise float3 next = sum + corrected;
            correction = (next - sum) - corrected;
            sum = next;
        }
    }
    return sum;
}

#if DENSITY_POOL
float3 compactPoolContribution(uint index, Terminal terminal, float3 normal, float radius)
{
    PoolPhoton photon = sPool[index];
#if DENSITY_ADAPTIVE
    radius = photon.radius;
#endif
    if (any(photon.surface != uint3(terminal.key.xy, densitySide(terminal)))) return float3(0.f);
    float3 delta = photon.position - terminal.position.xyz;
    float gap = dot(delta, normal);
    if (abs(gap) > radius * .01f || dot(photon.normal, normal) < kDensityNormalMin) return float3(0.f);
    return photon.flux * densityKernel(max(0.f, dot(delta, delta) - gap * gap), radius);
}
#endif

float3 compactEstimate(LocalQuery query, Terminal terminal, float3 normal, float radius, uint state)
{
    if (query.photons <= densitySamples) return compactExact(query, terminal, normal, radius);
    if (query.count == 0u) return float3(0.f);
    float3 sum = {};
#if DENSITY_POOL
    uint perStratum = min(4u, 128u / densitySamples);
#if DENSITY_ADAPTIVE
    if (query.resolveDenseCaustic)
    {
        // Integrate the already-fetched proposals for narrow kernels. The
        // resulting extra ALU does not increase the candidate fetch budget.
        uint poolCount = densitySamples * perStratum;
        for (uint j = 0u; j < poolCount; ++j) sum += compactPoolContribution(j, terminal, normal, radius);
        return sum / float(poolCount);
    }
#endif
#endif
    for (uint i = 0u; i < densitySamples; ++i)
    {
#if DENSITY_POOL
        // Each receiver independently selects one of the weighted proposals
        // in each stratum. Integrating out this selection gives the pool mean.
        uint sampleIndex = i * perStratum + min(perStratum - 1u, uint(compactUnit(state) * float(perStratum)));
        sum += compactPoolContribution(sampleIndex, terminal, normal, radius);
#else
        float u = (float(i) + compactUnit(state)) / float(densitySamples);
        float rangePdf, photonPdf;
        uint index = compactSampleRange(query, u, rangePdf);
        DensityPhoton photon = gPhotons[compactSamplePhoton(sSlots[index], compactRandom(state), photonPdf)];
        sum += photon.power * (.5f * densityWeight(photon, terminal, normal, compactBandwidth(index, radius)) / (rangePdf * photonPdf));
#endif
    }
    return sum / float(densitySamples);
}

void processTile(uint2 pixel, uint lane, uint branch, inout float3 full[2], inout float3 direct[2],
    inout float3 moments[2], inout float3 emission)
{
    Terminal terminal = (Terminal)0;
    bool inside = all(pixel < screenDim);
    uint address = terminalIndex(pixel, branch);
    if (inside) terminal = gTerminals[address];
    emission += terminal.emission.rgb;
    bool valid = inside && terminal.position.w != 0.f;
    float3 normal = valid ? normalize(terminal.normal.xyz) : float3(0.f);
    float3 position = terminal.position.xyz;
    sPositions[lane] = position;
    sNormals[lane] = normal;
    sSurfaces[lane] = uint3(terminal.key.xy, densitySide(terminal));
    float maxOffset = 1.4f * min(radiusC, radiusG) * densityCellScale;
    uint validMask = WaveActiveBallot(valid).x;
    if (lane == 0u) sRemaining = validMask;
    GroupMemoryBarrierWithGroupSync();
    for (uint cohort = 0u; cohort < 32u; ++cohort)
    {
        uint remaining = WaveReadLaneFirst(sRemaining);
        if (remaining == 0u) break;
        if (lane == 0u)
        {
            uint leader = firstbitlow(remaining);
            ReceiverBounds receiver = (ReceiverBounds)0;
            receiver.minimum = receiver.maximum = receiver.center = sPositions[leader];
            receiver.normal = sNormals[leader];
            receiver.surface = sSurfaces[leader];
            uint members = 1u << leader;
            uint candidates = remaining & ~members;
            while (candidates != 0u)
            {
                uint i = firstbitlow(candidates);
                candidates &= candidates - 1u;
                float3 p = sPositions[i];
                float3 delta = p - receiver.center;
                // Density depends on the terminal. The per-pixel optical
                // throughput is applied after the shared query.
                if (!all(sSurfaces[i] == receiver.surface) || any(abs(delta) > maxOffset)) continue;
                members |= 1u << i;
                receiver.minimum = min(receiver.minimum, p);
                receiver.maximum = max(receiver.maximum, p);
                receiver.normalSpread = max(receiver.normalSpread, length(sNormals[i] - receiver.normal));
                receiver.planeSpread = max(receiver.planeSpread, abs(dot(delta, receiver.normal)));
            }
            sReceiver = receiver;
            sMembers = members;
            sRemaining = remaining & ~members;
        }
        GroupMemoryBarrierWithGroupSync();
        ReceiverBounds receiver = sReceiver;
        bool member = (sMembers & (1u << lane)) != 0u;
        [unroll] for (uint component = 0u; component < 2u; ++component)
        {
            float radius = densityRadius(component);
            uint rng = qualitySeedHash(address ^ qualitySeedHash(seed + 17u * epoch) ^ (component * 0xab591fab));
#if DENSITY_COMPACT_PROBE
            LocalQuery reference = queryRanges(receiver, component, false, lane);
            if (lane == 0u) InterlockedMax(gTotals[2], reference.photons);
            preparePool(reference, lane, rng ^ 0x92D68CA2u, radius);
            if (member)
            {
                full[component] = compactExact(reference, terminal, normal, radius);
                direct[component] = compactEstimate(reference, terminal, normal, radius, rng);
            }
            GroupMemoryBarrierWithGroupSync();
#endif
            bool useMoments = densityMode != 1u;
            LocalQuery query = queryRanges(receiver, component, useMoments, lane);
            preparePool(query, lane, rng ^ 0x92D68CA2u, radius);
            if (member)
            {
                float3 estimate = compactEstimate(query, terminal, normal, radius, rng);
#if DENSITY_MOMENTS
                float2 offset = densityTangent(position - receiver.center, receiver.normal) / radius;
                estimate += evaluateDensityMoments(query.exact, offset, radius);
#endif
                moments[component] = estimate;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
#if DENSITY_COMPACT_PROBE
    float3 factor = terminal.throughput.rgb * terminal.albedo.rgb * M_1_PI;
    [unroll] for (uint c = 0u; c < 2u; ++c)
    {
        full[c] *= factor;
        direct[c] *= factor;
        moments[c] *= factor;
    }
#endif
}

[WaveSize(32)]
[numthreads(32, 1, 1)]
void gatherCompact(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint2 pixel = (group.xy + densityTileOrigin) * uint2(kCompactTileWidth, kDensityTileSide) + uint2(lane & 7u, lane >> 3u);
    float3 full[2] = {}, direct[2] = {}, moments[2] = {}, emission = {};
    processTile(pixel, lane, group.z, full, direct, moments, emission);
    if (any(pixel >= screenDim)) return;
    if (!all(isfinite(moments[0])) || !all(isfinite(moments[1]))) InterlockedOr(gFailure[0], 256u);
    gCaustic[uint3(pixel, group.z)] = float4(moments[0], 0.f);
    gGlobal[uint3(pixel, group.z)] = float4(moments[1], 0.f);
    gQueryStatus[terminalIndex(pixel, group.z)] = 0u;
}

[WaveSize(32)]
[numthreads(32, 1, 1)]
void probeCompact(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint2 pixel = (group.xy + densityTileOrigin) * uint2(kCompactTileWidth, kDensityTileSide) + uint2(lane & 7u, lane >> 3u);
    float3 full[2] = {}, direct[2] = {}, moments[2] = {}, emission = {};
    processTile(pixel, lane, 0u, full, direct, moments, emission);
    float3 nextFull[2] = {}, nextDirect[2] = {}, nextMoments[2] = {};
    processTile(pixel, lane, 1u, nextFull, nextDirect, nextMoments, emission);
    if (any(pixel < densityRoi.xy) || any(pixel >= densityRoi.xy + densityRoi.zw)) return;
    uint2 offset = pixel - densityRoi.xy;
    uint base = 7u * (offset.y * densityRoi.z + offset.x);
    [unroll] for (uint c = 0u; c < 2u; ++c)
    {
        if (!all(isfinite(full[c] + nextFull[c])) || !all(isfinite(direct[c] + nextDirect[c])) ||
            !all(isfinite(moments[c] + nextMoments[c]))) InterlockedOr(gFailure[0], 256u);
        gProbe[base + c] = float4(full[c] + nextFull[c], 0.f);
        gProbe[base + 2u + c] = float4(direct[c] + nextDirect[c], 0.f);
        gProbe[base + 4u + c] = float4(moments[c] + nextMoments[c], 0.f);
    }
    gProbe[base + 6u] = float4(emission, 0.f);
}
