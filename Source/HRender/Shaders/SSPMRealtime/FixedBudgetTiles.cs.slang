#include "FixedBudget.slangh"

StructuredBuffer<Terminal> gTerminals;
StructuredBuffer<Photon> gPhotons;
StructuredBuffer<uint64_t> gBinKeys;
StructuredBuffer<uint> gOffsets;
StructuredBuffer<uint> gOrder;
StructuredBuffer<uint> gPhotonCdf;
StructuredBuffer<DensityBin> gBins;
RWStructuredBuffer<uint> gGroupIndex;
RWStructuredBuffer<DensityGroup> gGroups;
RWStructuredBuffer<DensityChoice> gChoices;
RWStructuredBuffer<uint> gTotals;
RWStructuredBuffer<uint> gFailure;
RWStructuredBuffer<uint> gQueryStatus;
RWStructuredBuffer<float4> gProbe;
RWTexture2DArray<float4> gCaustic;
RWTexture2DArray<float4> gGlobal;

uint findBin(int3 cell, uint component)
{
    uint64_t key = densityKey(cell, component);
    if (key == uint64_t(0)) return kInvalid;
    uint slot = densityHash(key);
    for (uint i = 0; i < 64u; ++i)
    {
        uint64_t current = gBinKeys[slot];
        if (current == key) return slot;
        if (current == uint64_t(0)) break;
        slot = (slot + 1u) & (kDensityBinSlots - 1u);
    }
    return kInvalid;
}

DensityGroup buildGroup(ReceiverBounds receiver, uint component)
{
    DensityGroup result = (DensityGroup)0;
    float radius = densityRadius(component);
    float step = densityStep(component);
    float reach = radius * 1.001f;
    int3 lower = int3(clamp(floor((receiver.minimum - reach) / step), -1048575.f, 1048575.f));
    int3 upper = int3(clamp(floor((receiver.maximum + reach) / step), -1048575.f, 1048575.f));
    // Any accepted photon is within reach and inside the receiver tangent slab.
    // Solve the interval on the dominant normal axis before looking up cells.
    float3 absNormal = abs(receiver.normal);
    uint w = absNormal.x >= max(absNormal.y, absNormal.z) ? 0u : absNormal.y >= absNormal.z ? 1u : 2u;
    uint u = (w + 1u) % 3u, v = (w + 2u) % 3u;
    float margin = 2e-6f * max(1.f, max(abs(receiver.center.x), max(abs(receiver.center.y), abs(receiver.center.z))));
    float slab = radius * .01f + receiver.planeSpread + receiver.normalSpread * reach + margin;
    float halfWidth = (slab + .5f * step * (absNormal[u] + absNormal[v])) / absNormal[w];
    for (uint pass = 0u; pass < 2u; ++pass)
    {
        uint write = result.begin;
        float direct = 0.f, residual = 0.f;
        for (int row = lower[v]; row <= upper[v]; ++row)
        for (int column = lower[u]; column <= upper[u]; ++column)
        {
            float du = (float(column) + .5f) * step - receiver.center[u];
            float dv = (float(row) + .5f) * step - receiver.center[v];
            float center = receiver.center[w] - (du * receiver.normal[u] + dv * receiver.normal[v]) / receiver.normal[w];
            int first = max(lower[w], int(clamp(floor((center - halfWidth) / step), -1048576.f, 1048576.f)));
            int last = min(upper[w], int(clamp(floor((center + halfWidth) / step), -1048576.f, 1048576.f)));
            for (int depth = first; depth <= last; ++depth)
            {
                int3 cell = {};
                cell[u] = column;
                cell[v] = row;
                cell[w] = depth;
                uint slot = findBin(cell, component);
                if (slot == kInvalid) continue;
                DensityBin bin = gBins[slot];
                float2 bounds = contributionBounds(receiver, bin, radius);
                if (bounds.y <= 0.f) continue;
                if (pass == 0u)
                {
                    ++result.count;
                    result.photons += gOffsets[slot + 1u] - gOffsets[slot];
                    result.base += bin.flux * bounds.x;
                }
                else
                {
                    float mass = dot(bin.flux, kDensityLuma);
                    direct += mass * bounds.y;
                    residual += mass * (bounds.y - bounds.x);
                    DensityChoice choice = {slot, bounds.x, direct, residual};
                    gChoices[write++] = choice;
                }
            }
        }
        if (pass == 0u)
        {
            if (result.count == 0u) return result;
            InterlockedMax(gTotals[2], result.photons);
            InterlockedAdd(gTotals[1], result.count, result.begin);
            if (result.begin >= densityChoiceCapacity || result.count > densityChoiceCapacity - result.begin)
            {
                InterlockedOr(gFailure[0], 64u);
                return (DensityGroup)0;
            }
        }
    }
    return result;
}

groupshared float4 sPosition[16];
groupshared float3 sNormal[16];
groupshared uint4 sKey[16];
groupshared float3 sCell[16];
groupshared uint sLeader[16];
groupshared uint sIndex[16];

[numthreads(4, 4, 1)]
void prepareTiles(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint lane : SV_GroupIndex)
{
    uint2 pixel = (group.xy + densityTileOrigin) * kDensityTileSide + local.xy;
    bool inside = all(pixel < screenDim);
    uint address = terminalIndex(pixel, group.z);
    Terminal terminal = (Terminal)0;
    if (inside) terminal = gTerminals[address];
    sPosition[lane] = terminal.position;
    sKey[lane] = uint4(terminal.key.xy, densitySide(terminal), terminal.key.w);
    sNormal[lane] = terminal.position.w != 0.f ? normalize(terminal.normal.xyz) : float3(0.f);
    sCell[lane] = floor(terminal.position.xyz / min(radiusC, radiusG));
    GroupMemoryBarrierWithGroupSync();

    uint leader = kInvalid;
    if (terminal.position.w != 0.f)
    {
        for (uint i = 0u; i <= lane; ++i)
        {
            if (sPosition[i].w != 0.f && all(sKey[i] == sKey[lane]) && all(sCell[i] == sCell[lane]))
            {
                leader = i;
                break;
            }
        }
    }
    sLeader[lane] = leader;
    sIndex[lane] = kInvalid;
    if (leader == lane)
    {
        uint index;
        InterlockedAdd(gTotals[0], 1u, index);
        if (index < densityGroupCapacity) sIndex[lane] = index;
        else InterlockedOr(gFailure[0], 128u);
    }
    GroupMemoryBarrierWithGroupSync();
    uint index = leader == kInvalid ? kInvalid : sIndex[leader];
    if (inside) gGroupIndex[address] = index;
    if (leader != lane || index == kInvalid) return;

    ReceiverBounds receiver = (ReceiverBounds)0;
    receiver.minimum = receiver.maximum = receiver.center = sPosition[lane].xyz;
    receiver.normal = sNormal[lane];
    receiver.surface = sKey[lane].xyz;
    for (uint i = lane + 1u; i < 16u; ++i)
    {
        if (sLeader[i] != lane) continue;
        float3 p = sPosition[i].xyz;
        receiver.minimum = min(receiver.minimum, p);
        receiver.maximum = max(receiver.maximum, p);
        receiver.normalSpread = max(receiver.normalSpread, length(sNormal[i] - receiver.normal));
        receiver.planeSpread = max(receiver.planeSpread, abs(dot(p - receiver.center, receiver.normal)));
    }
    gGroups[2u * index] = buildGroup(receiver, 0u);
    gGroups[2u * index + 1u] = buildGroup(receiver, 1u);
}

uint randomBits(inout uint state)
{
    state += 0x9e3779b9u;
    return qualitySeedHash(state);
}

float randomFloat(inout uint state) { return float(randomBits(state) >> 8u) * (1.f / 16777216.f); }

float choiceCdf(uint i, bool residual)
{
    DensityChoice choice = gChoices[i];
    return residual ? choice.residualCdf : choice.directCdf;
}

uint chooseRange(DensityGroup group, bool residual, float total, inout uint state, out float pdf)
{
    // Preserve support even when a tiny weight is lost in the float prefix.
    const float uniformMix = .02f;
    float u = randomFloat(state);
    uint i;
    if (u < uniformMix)
        i = group.begin + min(group.count - 1u, uint(u * float(group.count) / uniformMix));
    else
    {
        float target = min((u - uniformMix) / (1.f - uniformMix), .99999988f) * total;
        uint lo = group.begin, hi = group.begin + group.count - 1u;
        while (lo < hi)
        {
            uint mid = (lo + hi) / 2u;
            if (choiceCdf(mid, residual) <= target) lo = mid + 1u;
            else hi = mid;
        }
        i = lo;
    }
    float previous = i == group.begin ? 0.f : choiceCdf(i - 1u, residual);
    pdf = uniformMix / float(group.count) + (1.f - uniformMix) * (choiceCdf(i, residual) - previous) / total;
    return i;
}

uint choosePhoton(uint slot, inout uint state, out float pdf)
{
    uint begin = gOffsets[slot], end = gOffsets[slot + 1u];
    uint total = gBins[slot].totalWeight;
    uint target = uint((uint64_t(randomBits(state)) * uint64_t(total)) >> 32u);
    uint lo = begin, hi = end - 1u;
    while (lo < hi)
    {
        uint mid = (lo + hi) / 2u;
        if (gPhotonCdf[mid] <= target) lo = mid + 1u;
        else hi = mid;
    }
    uint previous = lo == begin ? 0u : gPhotonCdf[lo - 1u];
    pdf = float(gPhotonCdf[lo] - previous) / float(total);
    return gOrder[lo];
}

float3 sumExact(DensityGroup group, Terminal terminal, float3 normal, float radius)
{
    float3 result = {}, correction = {};
    for (uint i = 0u; i < group.count; ++i)
    {
        uint slot = gChoices[group.begin + i].slot;
        for (uint j = gOffsets[slot]; j < gOffsets[slot + 1u]; ++j)
        {
            Photon photon = gPhotons[gOrder[j]];
            float3 term = (.5f * densityWeight(photon, terminal, normal, radius)) * photon.power;
            float3 corrected = term - correction;
            precise float3 next = result + corrected;
            correction = (next - result) - corrected;
            result = next;
        }
    }
    return result;
}

struct DensityDraw { uint photon; float scale; float lower; };

DensityDraw drawPhoton(DensityGroup group, bool residual, float total, inout uint state)
{
    float rangePdf, photonPdf;
    DensityChoice choice = gChoices[chooseRange(group, residual, total, state, rangePdf)];
    uint photon = choosePhoton(choice.slot, state, photonPdf);
    DensityDraw draw = {photon, .5f / (rangePdf * photonPdf), residual ? choice.lower : 0.f};
    return draw;
}

float3 evaluateDraw(DensityDraw draw, Terminal terminal, float3 normal, float radius)
{
    Photon photon = gPhotons[draw.photon];
    return photon.power * ((densityWeight(photon, terminal, normal, radius) - draw.lower) * draw.scale);
}

float3 estimate(DensityGroup group, uint cohort, Terminal terminal, float3 normal, float radius, bool residual, uint state)
{
    if (group.photons <= densitySamples) return sumExact(group, terminal, normal, radius);
    float total = choiceCdf(group.begin + group.count - 1u, residual);
    float3 base = residual ? group.base : float3(0.f);
    if (total <= 0.f) return base;
    float3 sum = {};
#if DENSITY_COOPERATIVE
    {
        uint4 peers = WaveMatch(cohort);
        uint lanes = countbits(peers.x) + countbits(peers.y) + countbits(peers.z) + countbits(peers.w);
        if (lanes > 1u)
        {
            uint rank = WaveMultiPrefixSum(1u, peers);
            for (uint i = 0u; i < densitySamples; i += lanes)
            {
                DensityDraw local = (DensityDraw)0;
                if (i + rank < densitySamples) local = drawPhoton(group, residual, total, state);
                uint left = densitySamples - i;
                for (uint word = 0u; word < 4u && left > 0u; ++word)
                {
                    uint mask = peers[word];
                    while (mask != 0u && left > 0u)
                    {
                        uint lane = word * 32u + firstbitlow(mask);
                        DensityDraw draw = {WaveReadLaneAt(local.photon, lane), WaveReadLaneAt(local.scale, lane),
                            WaveReadLaneAt(local.lower, lane)};
                        sum += evaluateDraw(draw, terminal, normal, radius);
                        mask &= mask - 1u;
                        --left;
                    }
                }
            }
            return base + sum / float(densitySamples);
        }
    }
#endif
    for (uint i = 0u; i < densitySamples; ++i) sum += evaluateDraw(drawPhoton(group, residual, total, state), terminal, normal, radius);
    return base + sum / float(densitySamples);
}

uint samplerSeed(uint address, uint component)
{
    return qualitySeedHash(address ^ qualitySeedHash(seed + 17u * epoch) ^ (component * 0xab591fab));
}

[numthreads(8, 8, 1)]
void gatherTiles(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim)) return;
    uint address = terminalIndex(id.xy, id.z);
    uint group = gGroupIndex[address];
    float3 caustic = {}, global = {};
    if (group != kInvalid)
    {
        Terminal terminal = gTerminals[address];
        float3 normal = normalize(terminal.normal.xyz);
        bool residual = densityMode == 2u;
        caustic = estimate(gGroups[2u * group], group, terminal, normal, radiusC, residual, samplerSeed(address, 0u));
        global = estimate(gGroups[2u * group + 1u], group, terminal, normal, radiusG, residual, samplerSeed(address, 1u));
    }
    if (!all(isfinite(caustic)) || !all(isfinite(global))) InterlockedOr(gFailure[0], 256u);
    gCaustic[id] = float4(caustic, 0.f);
    gGlobal[id] = float4(global, 0.f);
    gQueryStatus[address] = 0u;
}

[numthreads(8, 8, 1)]
void probeTiles(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= densityRoi.zw)) return;
    uint2 pixel = densityRoi.xy + id.xy;
    float3 output[6] = {};
    float3 emission = {};
    for (uint branch = 0u; branch < 2u; ++branch)
    {
        uint address = terminalIndex(pixel, branch);
        Terminal terminal = gTerminals[address];
        emission += terminal.emission.rgb;
        uint group = gGroupIndex[address];
        if (group == kInvalid) continue;
        float3 normal = normalize(terminal.normal.xyz);
        float3 factor = terminal.throughput.rgb * terminal.albedo.rgb * M_1_PI;
        for (uint c = 0u; c < 2u; ++c)
        {
            DensityGroup choices = gGroups[2u * group + c];
            float radius = densityRadius(c);
            uint rng = samplerSeed(address, c);
            output[c] += factor * sumExact(choices, terminal, normal, radius);
            output[2u + c] += factor * estimate(choices, group, terminal, normal, radius, false, rng);
            output[4u + c] += factor * estimate(choices, group, terminal, normal, radius, true, rng);
        }
    }
    uint base = 7u * (id.y * densityRoi.z + id.x);
    for (uint i = 0u; i < 6u; ++i)
    {
        if (!all(isfinite(output[i]))) InterlockedOr(gFailure[0], 256u);
        gProbe[base + i] = float4(output[i], 0.f);
    }
    gProbe[base + 6u] = float4(emission, 0.f);
}
