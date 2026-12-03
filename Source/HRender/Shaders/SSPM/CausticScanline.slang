#include "CausticBeamRecord.slangh"
#if SCANLINE_NATIVE
#include "Utils/NVAPI.slangh"
#endif

static const uint kScanWidth = 32u;
static const uint kStatsStride = 7u;
static const uint kInvalidInstance = ~0u;
static const uint kBandTiles = SCANLINE_BAND_TILES;
static const uint kBandWidth = kBandTiles * kScanWidth;
static const uint kDispatchWidth = 4096u;
static const uint kBeamsPerGroup = 8u;
static const uint kRowsPerBeam = 8u;

cbuffer ScanFrame
{
    uint2 screenDim;
    float planeCellScale;
    float4x4 viewProj;
    float3 cameraPosition, cameraU, cameraV, cameraW;
    float3 sceneCenter;
};

struct ReceiverRun
{
    float3 normal;
    uint instance;
    int plane;
    uint limits;
};

StructuredBuffer<CausticBeamRecord> beams;
Texture2D<float4> receiverPosition, receiverNormal;
Texture2D<uint2> receiverSurface;
RWStructuredBuffer<ReceiverRun> receivers;
RWByteAddressBuffer differences;
RWTexture2D<float4> outputFlux;
#if SCANLINE_JOIN
RWStructuredBuffer<uint2> runBounds;
#endif
#if SCANLINE_COMPUTE
ByteAddressBuffer scanDrawArgs;
RWByteAddressBuffer scanDispatchArgs;
#endif
#if SCANLINE_STATS
RWStructuredBuffer<uint> stats;
RWStructuredBuffer<uint> beamFlags;
#endif

int planeCell(float3 position, float3 normal)
{
    return int(round(dot(position - sceneCenter, normal) * planeCellScale));
}

#if SCREEN_GROUPS || SCREEN_TILED
StructuredBuffer<CausticBeamRecord> groupInput;
ByteAddressBuffer groupInputArgs;
RWStructuredBuffer<uint> groupOrder;
RWByteAddressBuffer groupDrawArgs, groupDispatchArgs;
static const uint kGroupWidth = 4096u;

[numthreads(1, 1, 1)]
void prepareGroups()
{
    uint groups = (groupInputArgs.Load(4u) + 63u) / 64u;
    groupDispatchArgs.Store3(0u, uint3(min(groups, kGroupWidth), (groups+kGroupWidth-1u)/kGroupWidth, 1u));
    groupDrawArgs.Store4(0u, uint4(4u, 0u, 0u, 0u));
    groupDrawArgs.Store4(16u, uint4(0u));
}

uint groupThread(uint3 group, uint lane) { return (group.y*kGroupWidth + group.x)*64u + lane; }

void appendDraw(uint id)
{
    uint base = 0u, count = WaveActiveCountBits(true);
    if (WaveIsFirstLane()) groupDrawArgs.InterlockedAdd(4u, count, base);
    groupOrder[WaveReadLaneFirst(base) + WavePrefixCountBits(true)] = id;
}
#if SCREEN_GROUPS
#include "ScreenFootprintGroups.slangh"
#endif
#endif

uint pixelIndex(uint2 pixel)
{
    return pixel.y * screenDim.x + pixel.x;
}

bool matches(ReceiverRun receiver, CausticBeamRecord beam, int plane)
{
    return receiver.instance == beam.instanceID && all(receiver.normal == beam.normal) && receiver.plane == plane;
}

float3 cameraRay(float2 pixelCenter)
{
    float2 ndc = pixelCenter / float2(screenDim) * float2(2.f, -2.f) + float2(-1.f, 1.f);
    return cameraW + ndc.x * cameraU + ndc.y * cameraV;
}

#if SCREEN_TILED
#include "ScreenFootprintTiles.slangh"
#endif

#if SCREEN_BANDS
#include "ScreenFootprintBands.slangh"
#endif
#if SCREEN_IMPACT_PYRAMID
#include "ScreenImpactPyramid.slangh"
#endif
#if SCREEN_LINE_PYRAMID
#include "ScaleSpaceLinePyramid.slangh"
#endif

[numthreads(kScanWidth, 1, 1)]
[WaveSize(32)]
void buildReceivers(uint3 id : SV_DispatchThreadID)
{
    ReceiverRun receiver = {};
    receiver.instance = kInvalidInstance;
    if (id.x < screenDim.x)
    {
        float4 normal = receiverNormal[id.xy];
        if (normal.w > 0.f)
        {
            receiver.normal = normal.xyz;
            receiver.instance = receiverSurface[id.xy].x;
            receiver.plane = planeCell(receiverPosition[id.xy].xyz, normal.xyz);
#if SCREEN_BANDS
            // Every valid pixel participates. Hash collisions only enlarge these conservative bounds.
            uint boundsKey = planeHash(receiver)&4095u;
            if (!WaveActiveAllEqual(boundsKey) || WaveIsFirstLane())
            {
                uint firstX = id.x & ~31u;
                InterlockedMax(planeBounds[boundsKey].x,~firstX);
                InterlockedMax(planeBounds[boundsKey].y,~id.y);
                InterlockedMax(planeBounds[boundsKey].z,min(firstX+31u,screenDim.x-1u));
                InterlockedMax(planeBounds[boundsKey].w,id.y);
            }
            if (all((id.xy & 7u) == 4u))
            {
                uint bucket = planeBucket(receiver);
                InterlockedAdd(planeVotes[bucket].x, 1u);
                InterlockedMax(planeVotes[bucket].y, ~pixelIndex(id.xy));
            }
#endif
        }
    }
#if SCANLINE_RANGES
    uint lane = WaveGetLaneIndex();
    uint previous = max(lane, 1u) - 1u;
    uint priorInstance = WaveReadLaneAt(receiver.instance, previous);
    int priorPlane = WaveReadLaneAt(receiver.plane, previous);
    float3 priorNormal = WaveReadLaneAt(receiver.normal, previous);
    bool startsRun = lane == 0u || receiver.instance != priorInstance || receiver.plane != priorPlane || any(receiver.normal != priorNormal);
    uint starts = WaveActiveBallot(startsRun).x;
    uint throughLane = ~0u >> (31u - lane);
    uint next = starts & ~throughLane;
    uint start = uint(firstbithigh(starts & throughLane));
    uint end = next == 0u ? kScanWidth : uint(firstbitlow(next));
    receiver.limits = start | (end << 5u);
#endif
    if (id.x < screenDim.x) receivers[pixelIndex(id.xy)] = receiver;
}

#if SCANLINE_JOIN
uint tileIndex(uint2 pixel)
{
    return pixel.y * ((screenDim.x + kScanWidth - 1u) / kScanWidth) + pixel.x / kScanWidth;
}

groupshared uint2 tileBreaks[kBandTiles];

[numthreads(kBandTiles, 1, 1)]
void joinReceiverRuns(uint3 tile : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint x = tile.x * kScanWidth;
    uint right = min(x + kScanWidth, screenDim.x);
    uint2 breaks = ~0u;
    bool starts = true;
    if (x < right)
    {
        ReceiverRun first = receivers[pixelIndex(uint2(x, tile.y))];
        ReceiverRun last = receivers[pixelIndex(uint2(right - 1u, tile.y))];
        if (lane != 0u)
        {
            ReceiverRun previous = receivers[pixelIndex(uint2(x - 1u, tile.y))];
            starts = first.instance != previous.instance || first.plane != previous.plane || any(first.normal != previous.normal);
        }
        uint firstEnd = x + (first.limits >> 5u);
        uint lastStart = x + (last.limits & (kScanWidth - 1u));
        if (starts) breaks = uint2(x, lastStart);
        else
        {
            if (firstEnd < right) breaks.x = firstEnd;
            if (lastStart > x) breaks.y = lastStart;
        }
    }
    tileBreaks[lane] = breaks;
    GroupMemoryBarrierWithGroupSync();
    if (x >= right) return;

    // 每块只记录首段的左边界和末段的右边界，块内边界沿用像素元数据。
    uint begin = x, end = min(screenDim.x, (group.x + 1u) * kBandWidth);
    if (!starts)
    {
        for (uint i = lane; i > 0u; --i)
        {
            uint previous = tileBreaks[i - 1u].y;
            if (previous != ~0u) { begin = previous; break; }
        }
    }
    for (uint i = lane + 1u; i < kBandTiles; ++i)
    {
        uint next = tileBreaks[i].x;
        if (next != ~0u) { end = next; break; }
    }
    runBounds[tileIndex(uint2(x, tile.y))] = uint2(begin, end);
}
#endif

uint2 receiverInterval(uint2 pixel, ReceiverRun receiver)
{
    uint tile = pixel.x & ~(kScanWidth - 1u);
    uint start = receiver.limits & (kScanWidth - 1u), end = receiver.limits >> 5u;
    uint2 bounds = uint2(tile + start, min(screenDim.x, tile + end));
#if SCANLINE_JOIN
    if (start == 0u || end == kScanWidth)
    {
        uint2 joined = runBounds[tileIndex(pixel)];
        if (start == 0u) bounds.x = joined.x;
        if (end == kScanWidth) bounds.y = joined.y;
    }
#endif
    return bounds;
}

struct BeamSlope
{
    float3 ray, dualU, dualV, offset;
    float height, denominator;
    float2 numerator;
    float quadratic;
};

BeamSlope rowSlope(CausticBeamRecord beam)
{
    BeamSlope slope;
    slope.ray = cameraU * (2.f / float(screenDim.x));
    slope.dualU = cross(beam.minor, beam.normal);
    slope.dualU /= dot(beam.major, slope.dualU);
    slope.dualV = cross(beam.normal, beam.major);
    slope.dualV /= dot(beam.minor, slope.dualV);
    slope.offset = cameraPosition - beam.center;
    slope.height = -dot(slope.offset, beam.normal);
    slope.denominator = dot(slope.ray, beam.normal);
    float3 n = slope.offset * slope.denominator + slope.ray * slope.height;
    slope.numerator = float2(dot(n, slope.dualU), dot(n, slope.dualV));
    slope.quadratic = slope.denominator * slope.denominator - dot(slope.numerator, slope.numerator);
    return slope;
}

// The numerator is quadratic on a row. The squared denominator is common to all
// matching beams on the receiver, and is applied after their coefficients are summed.
float3 polynomialAt(CausticBeamRecord beam, BeamSlope slope, float2 pixelCenter)
{
    float3 ray = cameraRay(pixelCenter);
    float denominator = dot(ray, beam.normal);
    float3 n = slope.offset * denominator + ray * slope.height;
    float2 numerator = float2(dot(n, slope.dualU), dot(n, slope.dualV));
    return float3(slope.quadratic, 2.f * (denominator * slope.denominator - dot(numerator, slope.numerator)),
                  denominator * denominator - dot(numerator, numerator));
}

#if SCANLINE_RANGES
bool projectRows(float4 c, float4 u, float4 v, float quadratic, out float4 bounds)
{
    bounds = 0.f;
    float minW = c.w - abs(u.w) - abs(v.w);
    float minZ = c.z - abs(u.z) - abs(v.z);
    float minFar = c.w - c.z - abs(u.w - u.z) - abs(v.w - v.z);
    if (!(minW > 1e-6f && minZ >= 0.f && minFar >= 0.f && quadratic < 0.f && isfinite(quadratic))) return false;
    float4 p0 = c - u - v, p1 = c + u - v, p2 = c - u + v, p3 = c + u + v;
    float2 q0 = p0.xy / p0.w, q1 = p1.xy / p1.w, q2 = p2.xy / p2.w, q3 = p3.xy / p3.w;
    bounds = float4(min(min(q0, q1), min(q2, q3)), max(max(q0, q1), max(q2, q3)));
#if SCANLINE_COMPUTE
    float visibleWidth = min(1.f, bounds.z) - max(-1.f, bounds.x);
    // 短足迹没有跨块写入收益，使用同核光栅。
    if (visibleWidth * (.5f * float(screenDim.x)) < float(kScanWidth)) return false;
#endif
    return true;
}
#endif

struct Vertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint beam : TEXCOORD1;
    nointerpolation uint interval : TEXCOORD2;
    nointerpolation float3 density : TEXCOORD3;
    nointerpolation float projectedCenter : TEXCOORD4;
};

Vertex vsMain(uint vertex : SV_VertexID, uint id : SV_InstanceID)
{
#if SCREEN_GROUPS
    id = groupOrder[id];
    CausticBeamRecord beam = combinedFootprint(id, beams[id]);
#else
#if SCREEN_TILED
    id = groupOrder[id];
#endif
    CausticBeamRecord beam = beams[id];
#endif
    Vertex output = {};
    output.beam = id;
    float area = length(cross(beam.major, beam.minor));
    if (!(area > 1e-20f) || !isfinite(area))
    {
        output.position = float4(2.f, 2.f, 0.f, 1.f);
        return output;
    }
    output.density = beam.flux * (0.6366197724f / area);
    output.uv = float2((vertex & 1u) != 0u ? 1.f : -1.f, (vertex & 2u) != 0u ? 1.f : -1.f);
    float4 c = mul(viewProj, float4(beam.center, 1.f));
    float4 u = mul(viewProj, float4(beam.major, 0.f));
    float4 v = mul(viewProj, float4(beam.minor, 0.f));
    output.position = c + output.uv.x * u + output.uv.y * v;
#if SCANLINE_RANGES
    float4 bounds;
    if (projectRows(c, u, v, rowSlope(beam).quadratic, bounds))
    {
#if SCANLINE_COMPUTE
        output.position = float4(2.f, 2.f, 0.f, 1.f);
#else
        // A one-pixel-wide strip schedules one fragment for each covered screen row.
        float x = (vertex & 1u) == 0u ? -1.f : -1.f + 2.f / float(screenDim.x);
        float edgeY = (vertex & 2u) == 0u ? bounds.y - 1.f / float(screenDim.y) : bounds.w + 1.f / float(screenDim.y);
        output.position = float4(x, edgeY, 0.f, 1.f);
        output.interval = 1u;
        output.projectedCenter = (c.x / c.w * .5f + .5f) * float(screenDim.x);
#endif
    }
#endif
    return output;
}

#if SCANLINE_STATS
void countPixels(uint address, uint count)
{
    uint old;
    InterlockedAdd(stats[address], count, old);
    if (old + count < old) InterlockedAdd(stats[address + 1u], 1u);
}
#endif

#if SCANLINE_RANGES
void addDifference(uint address, float value)
{
#if SCANLINE_NATIVE
    differences.InterlockedAddF32(address, value);
#else
    uint before = differences.Load(address), expected;
    do
    {
        expected = before;
        differences.InterlockedCompareExchange(address, expected, asuint(asfloat(expected) + value), before);
    } while (before != expected);
#endif
}

void writeEndpoint(uint2 pixel, float3 a, float3 b, float3 c)
{
    uint base = pixelIndex(pixel) * 36u;
    [unroll] for (uint i = 0u; i < 3u; ++i)
    {
        addDifference(base + 4u * i, a[i]);
        addDifference(base + 12u + 4u * i, b[i]);
        addDifference(base + 24u + 4u * i, c[i]);
    }
}

void scatterRow(uint id, uint y, CausticBeamRecord beam, BeamSlope slope, int plane, float origin, float3 density)
{
#if SCANLINE_STATS
    InterlockedAdd(stats[y * kStatsStride + 3u], 1u);
    uint covered = 0u, intervals = 0u, endpoints = 0u;
#endif
    float row = float(y) + .5f;
    float3 poly = polynomialAt(beam, slope, float2(origin, row));
    float center = -.5f * poly.y / poly.x;
    float peak = (poly.x * center + poly.y) * center + poly.z;
    if (!(peak > 0.f)) return;
    float radius = sqrt(peak / -poly.x);
    // Projected bounds use pixel centers; the right endpoint is exclusive.
    float centerIndex = origin + center - .5f;
    uint left = uint(clamp(ceil(centerIndex - radius), 0.f, float(screenDim.x)));
    uint right = uint(clamp(floor(centerIndex + radius) + 1.f, 0.f, float(screenDim.x)));
    while (left < right)
    {
        uint2 pixel = uint2(left, y);
        ReceiverRun receiver = receivers[pixelIndex(pixel)];
        uint2 bounds = receiverInterval(pixel, receiver);
        uint runEnd = max(left + 1u, bounds.y);
        uint end = min(right, runEnd);
        if (matches(receiver, beam, plane))
        {
#if SCANLINE_JOIN
            float anchor = .5f * float(bounds.x + bounds.y);
#else
            float anchor = float(left & ~(kScanWidth - 1u)) + .5f * float(kScanWidth);
#endif
            float3 local = polynomialAt(beam, slope, float2(anchor, row));
            float3 a = local.x * density, b = local.y * density, c = local.z * density;
            writeEndpoint(pixel, a, b, c);
            if (end < runEnd) writeEndpoint(uint2(end, y), -a, -b, -c);
#if SCANLINE_STATS
            covered += end - left;
            ++intervals;
            endpoints += end < runEnd ? 2u : 1u;
#endif
        }
        left = end;
    }
#if SCANLINE_STATS
    if (intervals != 0u)
    {
        InterlockedAdd(stats[y * kStatsStride], intervals);
        countPixels(y * kStatsStride + 1u, covered);
        InterlockedAdd(stats[y * kStatsStride + 6u], endpoints);
        InterlockedOr(beamFlags[id], 1u);
    }
#endif
}

#if SCANLINE_COMPUTE
[numthreads(1, 1, 1)]
void prepareRowDispatch()
{
    uint groups = (scanDrawArgs.Load(4u) + kBeamsPerGroup - 1u) / kBeamsPerGroup;
    scanDispatchArgs.Store3(0u, uint3(min(kDispatchWidth, groups), (groups + kDispatchWidth - 1u) / kDispatchWidth, 1u));
}

struct RowSetup
{
    CausticBeamRecord beam;
    BeamSlope slope;
    float3 density;
    float origin;
    uint2 rows;
    int plane;
};
groupshared RowSetup rowSetups[kBeamsPerGroup];

[numthreads(kRowsPerBeam, kBeamsPerGroup, 1)]
void scatterRows(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    uint id = (group.y * kDispatchWidth + group.x) * kBeamsPerGroup + local.y;
    if (local.x == 0u)
    {
        RowSetup setup = {};
        if (id < scanDrawArgs.Load(4u))
        {
            CausticBeamRecord beam = beams[id];
            float area = length(cross(beam.major, beam.minor));
            if (area > 1e-20f && isfinite(area))
            {
                float4 c = mul(viewProj, float4(beam.center, 1.f));
                float4 u = mul(viewProj, float4(beam.major, 0.f));
                float4 v = mul(viewProj, float4(beam.minor, 0.f));
                BeamSlope slope = rowSlope(beam);
                float4 bounds;
                if (projectRows(c, u, v, slope.quadratic, bounds))
                {
                    setup.beam = beam;
                    setup.slope = slope;
                    setup.density = beam.flux * (0.6366197724f / area);
                    setup.origin = (c.x / c.w * .5f + .5f) * float(screenDim.x);
                    float2 rowRange = (.5f - .5f * bounds.wy) * float(screenDim.y);
                    setup.rows = uint2(clamp(float2(floor(rowRange.x), ceil(rowRange.y)), 0.f, float(screenDim.y)));
                    setup.plane = planeCell(beam.center, beam.normal);
                }
            }
        }
        rowSetups[local.y] = setup;
    }
    GroupMemoryBarrierWithGroupSync();
    RowSetup setup = rowSetups[local.y];
    for (uint y = setup.rows.x + local.x; y < setup.rows.y; y += kRowsPerBeam)
        scatterRow(id, y, setup.beam, setup.slope, setup.plane, setup.origin, setup.density);
}
#endif

float3 prefixWithinRun(float3 value, uint start)
{
    float3 inclusive = WavePrefixSum(value) + value;
    float3 previous = WaveReadLaneAt(inclusive, max(start, 1u) - 1u);
    return start == 0u ? inclusive : inclusive - previous;
}

struct Coefficients
{
    float3 a, b, c;
};

Coefficients localPrefix(uint2 pixel, out ReceiverRun receiver)
{
    receiver = {};
    receiver.instance = kInvalidInstance;
    Coefficients value = {};
    if (pixel.x < screenDim.x)
    {
        uint index = pixelIndex(pixel);
        receiver = receivers[index];
        uint base = index * 36u;
        value.a = asfloat(differences.Load3(base));
        value.b = asfloat(differences.Load3(base + 12u));
        value.c = asfloat(differences.Load3(base + 24u));
    }
    uint start = receiver.limits & (kScanWidth - 1u);
    value.a = prefixWithinRun(value.a, start);
    value.b = prefixWithinRun(value.b, start);
    value.c = prefixWithinRun(value.c, start);
    return value;
}

void writeResolved(uint2 pixel, ReceiverRun receiver, Coefficients value, float x)
{
    float d = dot(cameraRay(float2(pixel) + .5f), receiver.normal);
    float3 numerator = max(0.f, (value.a * x + value.b) * x + value.c);
    if (abs(d) > 1e-12f) outputFlux[pixel] += float4(numerator / (d * d), 0.f);
}

[numthreads(kScanWidth, 1, 1)]
[WaveSize(32)]
void resolveRows(uint3 id : SV_DispatchThreadID)
{
    ReceiverRun receiver;
    Coefficients value = localPrefix(id.xy, receiver);
    if (receiver.instance == kInvalidInstance) return;
    float x = float(WaveGetLaneIndex()) + .5f - .5f * float(kScanWidth);
    writeResolved(id.xy, receiver, value, x);
}

#if SCANLINE_JOIN
groupshared Coefficients tails[kBandTiles], carries[kBandTiles];

void resolveJoinedPixel(uint2 pixel, uint tile, ReceiverRun receiver, Coefficients value)
{
    if (receiver.instance == kInvalidInstance) return;
    if ((receiver.limits & (kScanWidth - 1u)) == 0u)
    {
        Coefficients carry = carries[tile];
        value.a += carry.a;
        value.b += carry.b;
        value.c += carry.c;
    }
    uint2 bounds = receiverInterval(pixel, receiver);
    float x = float(pixel.x) + .5f - .5f * float(bounds.x + bounds.y);
    writeResolved(pixel, receiver, value, x);
}

[numthreads(kBandWidth / 2u, 1, 1)]
[WaveSize(32)]
void resolveJoinedRows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint band = group.x * kBandWidth;
    uint2 left = uint2(band + lane, group.y), right = left + uint2(kBandWidth / 2u, 0u);
    uint leftTile = lane / kScanWidth, rightTile = leftTile + kBandTiles / 2u;
    ReceiverRun leftReceiver, rightReceiver;
    Coefficients leftValue = localPrefix(left, leftReceiver), rightValue = localPrefix(right, rightReceiver);
    if (WaveGetLaneIndex() == kScanWidth - 1u)
    {
        tails[leftTile] = leftValue;
        tails[rightTile] = rightValue;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < kBandTiles)
    {
        uint2 firstPixel = uint2(band + lane * kScanWidth, group.y);
        Coefficients carry = {};
        if (firstPixel.x < screenDim.x)
        {
            uint start = runBounds[tileIndex(firstPixel)].x;
            // 跨块只传递首段所属接收面，从该段的起点块开始累加。
            for (uint i = (start - band) / kScanWidth; i < lane; ++i)
            {
                carry.a += tails[i].a;
                carry.b += tails[i].b;
                carry.c += tails[i].c;
            }
        }
        carries[lane] = carry;
    }
    GroupMemoryBarrierWithGroupSync();
    resolveJoinedPixel(left, leftTile, leftReceiver, leftValue);
    resolveJoinedPixel(right, rightTile, rightReceiver, rightValue);
}
#endif
#endif

float4 psMain(Vertex input) : SV_Target0
{
    CausticBeamRecord beam = beams[input.beam];
    int plane = planeCell(beam.center, beam.normal);
#if SCANLINE_RANGES && !SCANLINE_COMPUTE
    if (input.interval != 0u)
    {
        if (!IsHelperLane())
            scatterRow(input.beam, uint(input.position.y), beam, rowSlope(beam), plane, input.projectedCenter, input.density);
        return 0.f;
    }
#endif
    uint2 pixel = uint2(input.position.xy);
    if (!matches(receivers[pixelIndex(pixel)], beam, plane)) return 0.f;
    float weight = max(0.f, 1.f - dot(input.uv, input.uv));
#if SCANLINE_STATS
    if (weight > 0.f)
    {
        countPixels(pixel.y * kStatsStride + 4u, 1u);
        InterlockedOr(beamFlags[input.beam], 2u);
    }
#endif
    return float4(input.density * weight, 0.f);
}
