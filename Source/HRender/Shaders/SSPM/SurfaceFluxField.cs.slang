#define HRENDER_WORLD_FOOTPRINT 2
#ifndef FIELD_RGB
#define FIELD_RGB 0
#endif
#include "CausticBeamRecord.slangh"
#if FIELD_NATIVE_ATOMIC
#include "Utils/NVAPI.slangh"
#endif
StructuredBuffer<CausticBeamRecord> beams;
RWByteAddressBuffer drawArgs;
RWStructuredBuffer<uint> owners,planeIDs,counters,accepted;
#if FIELD_NATIVE_ATOMIC
RWByteAddressBuffer difference;
uint readDifference(uint index) { return difference.Load(index * 4u); }
void writeDifference(uint index, uint value) { difference.Store(index * 4u, value); }
#else
RWStructuredBuffer<uint> difference;
uint readDifference(uint index) { return difference[index]; }
void writeDifference(uint index, uint value) { difference[index] = value; }
#endif
RWStructuredBuffer<float> scratch;
RWStructuredBuffer<float4> verification;
RWStructuredBuffer<float> expectedFlux;
RWByteAddressBuffer fieldArgs;
static const uint kFieldMapCells = FIELD_SIDE * FIELD_SIDE;
static const float3 kFieldLuma = float3(.2126f, .7152f, .0722f);

uint fieldChannels()
{
#if FIELD_RGB
    // The first 40 counters hold statistics and plane owners.
    return counters[40] != 0u ? 3u : 1u;
#else
    return 1u;
#endif
}

float3 unpackField(float3 packed)
{
    // Neutral beams only write the first map. Colored beams also write G-R and B-R.
    return float3(packed.x, packed.x + packed.y, packed.x + packed.z);
}
struct InstanceBounds {float4 center;float4 extent;};
StructuredBuffer<InstanceBounds> instanceBounds;
struct PlaneTransform
{
    float3 x;
    float sideX;
    float3 y;
    float sideY;
};
#if FIELD_SHARED_TRANSFORMS
RWStructuredBuffer<PlaneTransform> planeTransforms;
#endif
#if FIELD_INDEX_BEAMS
RWStructuredBuffer<uint> beamSlots;
#endif
#if FIELD_LOCAL_DENSITY
#if FIELD_NATIVE_ATOMIC
RWByteAddressBuffer localDensity;
uint readLocalDensityBits(uint index) { return localDensity.Load(index * 4u); }
void clearLocalDensity(uint index) { localDensity.Store(index * 4u, 0u); }
#else
RWStructuredBuffer<uint> localDensity;
uint readLocalDensityBits(uint index) { return localDensity[index]; }
void clearLocalDensity(uint index) { localDensity[index] = 0u; }
#endif
#endif
cbuffer FieldFrame
{
    float3 worldCenter;
    float worldSide;
    uint capacity;
    uint2 screenDim;
#if FIELD_LOCAL_DENSITY
    bool readLocalDensity;
#endif
};
Texture2D<float4> receiverPosition,receiverNormal;
Texture2D<uint2> receiverSurface;
RWTexture2D<float4> outputFlux;
#if FIELD_CULL_TERMINAL_RANGE
RWStructuredBuffer<uint3> receiverMin, receiverMax;
static const uint kCulledBeamSlot = 0xfffffffeu;

uint orderedCoordinate(float value)
{
    uint bits = asuint(value);
    return (bits & 0x80000000u) != 0u ? ~bits : bits ^ 0x80000000u;
}

float worldCoordinate(uint value)
{
    return asfloat((value & 0x80000000u) != 0u ? value ^ 0x80000000u : ~value);
}

void mergeReceiverRange(uint instance, float3 lower, float3 upper)
{
    [unroll] for (uint axis = 0u; axis < 3u; ++axis)
    {
        uint lo = orderedCoordinate(lower[axis]), hi = orderedCoordinate(upper[axis]);
        if (lo < receiverMin[instance][axis]) InterlockedMin(receiverMin[instance][axis], lo);
        if (hi > receiverMax[instance][axis]) InterlockedMax(receiverMax[instance][axis], hi);
    }
}

[numthreads(8, 8, 1)]
void gatherReceiverRange(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim) || receiverNormal[id.xy].w <= 0.f) return;
    uint instance = receiverSurface[id.xy].x;
    uint count, stride;
    receiverMin.GetDimensions(count, stride);
    float3 position = receiverPosition[id.xy].xyz;
    if (instance >= count || !all(isfinite(position))) return;
    if (WaveActiveAllEqual(instance))
    {
        float3 lower = WaveActiveMin(position), upper = WaveActiveMax(position);
        if (WaveIsFirstLane()) mergeReceiverRange(instance, lower, upper);
    }
    else mergeReceiverRange(instance, position, position);
}

bool missesReceiverRange(CausticBeamRecord beam, float2 radius)
{
    uint3 lo = receiverMin[beam.instanceID], hi = receiverMax[beam.instanceID];
    if (any(lo > hi)) return true;
    float3 lower = float3(worldCoordinate(lo.x), worldCoordinate(lo.y), worldCoordinate(lo.z));
    float3 upper = float3(worldCoordinate(hi.x), worldCoordinate(hi.y), worldCoordinate(hi.z));
    // 半轴长度和覆盖任意离散方向。每轴再留出双线性插值所需的 1.5 个格点宽度。
    float extent = max(length(instanceBounds[beam.instanceID].extent.xyz), worldSide * 1e-5f);
    float reach = radius.x + radius.y + 3.f * extent / float(FIELD_SIDE - 4) + worldSide * 1e-6f;
    return any(beam.center + reach < lower) || any(beam.center - reach > upper);
}

void acceptCulledBeam(uint id)
{
    expectedFlux[id] = 0.f;
    accepted[id] = 1u;
    uint count = WaveActiveCountBits(true);
    if (WaveIsFirstLane())
    {
        InterlockedAdd(counters[1], count);
        InterlockedAdd(counters[5], count);
    }
}
#endif
#if FIELD_TERMINAL
#if FIELD_RGB
RWTexture2D<float4> terminalFlux;
#else
RWTexture2D<float> terminalFlux;
#endif
bool hasCompleteField() { return counters[1] != 0u && counters[1] == drawArgs.Load(16u); }
#endif
#if FIELD_PARTIAL_TERMINAL
RWStructuredBuffer<uint> rejectedBeamIndices;
#endif

uint hashPlane(uint instance,float3 n)
{
    int3 q=int3(round(n*4096.f));
    uint h=instance*747796405u+uint(q.x)*2891336453u+uint(q.y)*277803737u+uint(q.z)*1597334677u;
    h^=h>>16;return h&127u;
}
bool samePlane(CausticBeamRecord b,uint instance,float3 n,float3 p)
{return b.instanceID==instance && dot(b.normal,n)>.999999f && abs(dot(b.center-p,n))<worldSide*1e-6f;}
uint findPlane(uint instance,float3 n,float3 p)
{
    uint start=hashPlane(instance,n);
    for(uint i=0;i<16u;++i)
    {
        uint slot=(start+i)&127u,owner=owners[slot];
        if(owner==~0u)return ~0u;
        if(samePlane(beams[owner],instance,n,p))return slot;
    }
    return ~0u;
}
void basis(float3 n,out float3 u,out float3 v)
{u=normalize(cross(n,abs(n.z)<.9f?float3(0,0,1):float3(0,1,0)));v=cross(n,u);}
float2 rotate(float2 p,uint angle)
{float s,c;sincos(float(angle)*3.14159265359f/8.f,s,c);return float2(c*p.x+s*p.y,-s*p.x+c*p.y);}
PlaneTransform makePlaneTransform(uint instance, float3 normal, uint angle)
{
    float3 u,v;basis(normal,u,v);float s,c;sincos(float(angle)*3.14159265359f/8.f,s,c);
    float3 x=c*u+s*v,y=-s*u+c*v;InstanceBounds b=instanceBounds[instance];
    float2 side=max(float2(dot(abs(x),b.extent.xyz),dot(abs(y),b.extent.xyz)),worldSide*1e-5f);
    side*=float(FIELD_SIDE)/float(FIELD_SIDE-4); // two guard texels for bilinear readout
    return {x, side.x, y, side.y};
}

void projectPlane(PlaneTransform transform, uint instance, float3 p, out float2 coordinate, out float2 side)
{
    float3 delta = p - instanceBounds[instance].center.xyz;
    side = float2(transform.sideX, transform.sideY);
    coordinate = (float2(dot(delta, transform.x), dot(delta, transform.y)) / side + .5f) * FIELD_SIDE;
}

[numthreads(256,1,1)]
void discover(uint3 id:SV_DispatchThreadID)
{
    if(id.x>=min(drawArgs.Load(16),capacity))return;
    CausticBeamRecord b=beams[id.x];
    bool supported = instanceBounds[b.instanceID].center.w != 0.f;
    bool colored = b.flux.x != b.flux.y || b.flux.x != b.flux.z;
#if FIELD_RGB
    bool hasColor = WaveActiveAnyTrue(supported && colored);
    if (WaveIsFirstLane() && hasColor) InterlockedOr(counters[40], 1u);
#else
    supported = supported && !colored;
#endif
    if (!supported)
    {
#if FIELD_CULL_TERMINAL_RANGE && FIELD_INDEX_BEAMS
        beamSlots[id.x] = ~0u;
#endif
        return;
    }
#if FIELD_CULL_TERMINAL_RANGE && FIELD_INDEX_BEAMS
    // Both direct and refracted screen receivers have already expanded this instance range.
    float2 lengths = float2(length(b.major), length(b.minor));
    if (all(isfinite(b.center)) && all(isfinite(lengths)) && missesReceiverRange(b, lengths))
    {
        beamSlots[id.x] = kCulledBeamSlot;
        return;
    }
#endif
    uint start=hashPlane(b.instanceID,b.normal);
    for(uint i=0;i<16u;++i)
    {
        uint slot=(start+i)&127u,old=owners[slot];
        if(old==~0u)InterlockedCompareExchange(owners[slot],~0u,id.x,old);
        if(old==~0u || samePlane(beams[old],b.instanceID,b.normal,b.center))
        {
#if FIELD_INDEX_BEAMS
            beamSlots[id.x] = slot;
#endif
            return;
        }
    }
#if FIELD_INDEX_BEAMS
    beamSlots[id.x] = ~0u;
#endif
}
[numthreads(128,1,1)]
void allocate(uint3 id:SV_DispatchThreadID)
{
#if FIELD_SHARED_TRANSFORMS
    uint owner = owners[id.x];
    if (owner != ~0u)
    {
        CausticBeamRecord beam = beams[owner];
        // 每个接收平面每个方向只计算一次投影，所有光束和终点共用。
        [unroll] for (uint angle = 0u; angle < 8u; ++angle)
            planeTransforms[id.x * 8u + angle] = makePlaneTransform(beam.instanceID, beam.normal, angle);
    }
#endif
    // Stable hash-slot order, independent of thread scheduling.
    if(id.x!=0u)return;
    uint count=0;
    for(uint i=0;i<128u;++i)if(owners[i]!=~0u)
    {planeIDs[i]=count;if(count<32u)counters[8u+count]=owners[i];++count;}
    counters[0]=count;
    uint maps=min(count,32u)*8u*fieldChannels();
    fieldArgs.Store3(0u,uint3(FIELD_SIDE*FIELD_SIDE/256u,1u,maps));
    fieldArgs.Store3(12u,uint3(1u,FIELD_SIDE,maps));
    fieldArgs.Store3(24u,uint3(FIELD_SIDE/16u,FIELD_SIDE/16u,maps));
}
[numthreads(256,1,1)]
void clearField(uint3 id:SV_DispatchThreadID)
{
    uint address = id.z * FIELD_SIDE * FIELD_SIDE + id.x;
    writeDifference(address, 0u);
#if FIELD_LOCAL_DENSITY
    clearLocalDensity(address);
#endif
}
void add(uint address,float value)
{
#if FIELD_WAVE_MERGE
    // The key includes the receiver plane, direction and corner cell.
    uint4 peers = WaveMatch(address);
    float merged = WaveMultiPrefixSum(value, peers) + value;
    uint last = peers.w != 0u ? 96u + firstbithigh(peers.w) : peers.z != 0u ? 64u + firstbithigh(peers.z) :
        peers.y != 0u ? 32u + firstbithigh(peers.y) : firstbithigh(peers.x);
    if (WaveGetLaneIndex() != last) return;
    value = merged;
#endif
#if FIELD_NATIVE_ATOMIC
    difference.InterlockedAddF32(address * 4u, value);
#else
    uint old=difference[address],expected;
    do {expected=old;InterlockedCompareExchange(difference[address],expected,asuint(asfloat(expected)+value),old);}while(old!=expected);
#endif
}
void corner(uint base,int2 p,float value)
{
    // The last row/column is outside the sampled field; its cancellation is unnecessary.
    if(all(p>=0) && all(p<FIELD_SIDE))add(base+p.y*FIELD_SIDE+p.x,value);
}
#if FIELD_KERNEL_BOXES == 1
// 紧凑核匹配参考核的积分及两个主轴的二阶矩。
static const uint kernelBoxes = 1u;
static const float2 widths[kernelBoxes] = {float2(.7174906762f)};
static const float weights[kernelBoxes] = {1.f};
#elif FIELD_KERNEL_BOXES == 2
static const uint kernelBoxes = 2u;
static const float2 widths[kernelBoxes] = {float2(.8f),float2(.6f)};
static const float weights[kernelBoxes] = {.5528316803f,.4471683197f};
#elif FIELD_KERNEL_BOXES == 3
static const uint kernelBoxes = 3u;
static const float2 widths[kernelBoxes] = {float2(.86f,.6f),float2(.6f,.86f),float2(.4f,.4f)};
static const float weights[kernelBoxes] = {.4550960371f,.4550960371f,.0898079259f};
#else
static const uint kernelBoxes = 5u;
static const float2 widths[kernelBoxes]={float2(1,.4),float2(.4,1),float2(.8,.6),float2(.6,.8),float2(.35,.35)};
static const float weights[kernelBoxes]={.1518538435f,.1518538435f,.3355584155f,.3355584155f,.0251754819f};
#endif
#if FIELD_FRACTIONAL_COVERAGE
struct AxisCoverage
{
    int4 index;
    float4 delta;
    float coveredFraction;
};

AxisCoverage fractionalCoverage(float center, float halfWidth)
{
    AxisCoverage result = {};
    float lo = center - halfWidth;
    float hi = center + halfWidth;
    if (hi <= lo)
    {
        if (center < 0.f || center >= FIELD_SIDE) return result;
        int cell = int(floor(center));
        result.index = int4(cell, cell + 1, 0, 0);
        result.delta = float4(1.f, -1.f, 0.f, 0.f);
        result.coveredFraction = 1.f;
        return result;
    }

    float a = max(lo, 0.f);
    float b = min(hi, float(FIELD_SIDE));
    if (a >= b) return result;

    // 单轴最多四个差分值。先合并落在同一单元边界的项，再对两轴做外积。
    int i = int(floor(a));
    int j = int(floor(b));
    float span = hi - lo;
    result.coveredFraction = (b - a) / span;
    if (i == j)
    {
        result.index = int4(i, i + 1, 0, 0);
        result.delta = float4(1.f, -1.f, 0.f, 0.f) * result.coveredFraction;
    }
    else if (i + 1 == j)
    {
        float start = 1.f - frac(a);
        float end = frac(b);
        result.index = int4(i, j, j + 1, 0);
        result.delta = float4(start, end - start, -end, 0.f) / span;
    }
    else
    {
        result.index = int4(i, i + 1, j, j + 1);
        result.delta = float4(1.f - frac(a), frac(a), frac(b) - 1.f, -frac(b)) / span;
    }
    return result;
}

#if FIELD_LOCAL_DENSITY
void addLocalDensity(uint base, int2 cell, float value)
{
    if (value <= 0.f || any(cell >= FIELD_SIDE)) return;
    // 与纵向扫描的输出使用同一转置布局，合成时保持连续读取。
    uint address = base + cell.x * FIELD_SIDE + cell.y;
#if FIELD_NATIVE_ATOMIC
    localDensity.InterlockedAddF32(address * 4u, value);
#else
    uint old = localDensity[address], expected;
    do
    {
        expected = old;
        InterlockedCompareExchange(localDensity[address], expected, asuint(asfloat(expected) + value), old);
    } while (old != expected);
#endif
}
#endif

float scatterFractional(uint base, float2 center, float2 halfWidth, float flux, float cellArea, out bool local)
{
    local = false;
    AxisCoverage x = fractionalCoverage(center.x, halfWidth.x);
    AxisCoverage y = fractionalCoverage(center.y, halfWidth.y);
    if (x.coveredFraction <= 0.f || y.coveredFraction <= 0.f) return 0.f;
    float density = flux / cellArea;
#if FIELD_LOCAL_DENSITY
    if (x.index.w == 0 && y.index.w == 0)
    {
        // 单轴至多两格时，前缀积分就是两个分量的部分和。
        float2 xWeight = float2(x.delta.x, max(0.f, x.delta.x + x.delta.y));
        float2 yWeight = float2(y.delta.x, max(0.f, y.delta.x + y.delta.y));
        [unroll] for (uint row = 0u; row < 2u; ++row)
            [unroll] for (uint col = 0u; col < 2u; ++col)
                addLocalDensity(base, int2(x.index.x + int(col), y.index.x + int(row)), density * yWeight[row] * xWeight[col]);
        local = true;
        return flux * x.coveredFraction * y.coveredFraction;
    }
#endif
    [unroll] for (uint row = 0; row < 4; ++row)
    {
        if (y.delta[row] == 0.f) continue;
        [unroll] for (uint col = 0; col < 4; ++col)
        {
            float value = density * y.delta[row] * x.delta[col];
            if (value != 0.f) corner(base, int2(x.index[col], y.index[row]), value);
        }
    }
    // 域外部分不参与可见表面积分，分母仍是完整连续矩形面积。
    return flux * x.coveredFraction * y.coveredFraction;
}
#endif

[numthreads(256,1,1)]
void scatter(uint3 id:SV_DispatchThreadID)
{
    if(id.x>=min(drawArgs.Load(16),capacity))return;
#if FIELD_CULL_TERMINAL_RANGE && FIELD_INDEX_BEAMS
    if (beamSlots[id.x] == kCulledBeamSlot)
    {
        acceptCulledBeam(id.x);
        return;
    }
#endif
    CausticBeamRecord b=beams[id.x];
#if !FIELD_RGB
    if(b.flux.x!=b.flux.y || b.flux.x!=b.flux.z){InterlockedAdd(counters[2],1u);return;}
#endif
    if(instanceBounds[b.instanceID].center.w==0.f){InterlockedAdd(counters[3],1u);return;}
#if FIELD_INDEX_BEAMS
    uint slot = beamSlots[id.x];
#else
    uint slot=findPlane(b.instanceID,b.normal,b.center);
#endif
    if(slot==~0u || planeIDs[slot]>=32u){InterlockedAdd(counters[3],1u);return;}
    float2 lengths = float2(length(b.major), length(b.minor));
#if FIELD_CULL_TERMINAL_RANGE && !FIELD_INDEX_BEAMS
    if (all(isfinite(lengths)) && missesReceiverRange(b, lengths))
    {
        acceptCulledBeam(id.x);
        return;
    }
#endif
    float3 u,v;
#if FIELD_SHARED_TRANSFORMS
    PlaneTransform axisZero = planeTransforms[slot * 8u];
    u = axisZero.x; v = axisZero.y;
#else
    float3 planeNormal = beams[owners[slot]].normal;
    basis(planeNormal,u,v);
#endif
    float2 major=float2(dot(b.major,u),dot(b.major,v));
    float theta=atan2(major.y,major.x);uint angle=uint(int(round(theta*8.f/3.14159265359f))&7);
    float2 center,side;
#if FIELD_SHARED_TRANSFORMS
    PlaneTransform transform = planeTransforms[slot * 8u + angle];
#else
    PlaneTransform transform = makePlaneTransform(b.instanceID, planeNormal, angle);
#endif
    projectPlane(transform, b.instanceID, b.center, center, side);
    float2 radius=lengths*FIELD_SIDE/side;
    // Every accepted beam deposits its entire flux. A subcell support uses a whole cell;
    // the consequent bias is explicitly measured, never hidden by deleting photons.
    if(!all(isfinite(radius)) || !all(isfinite(center)) || any(radius>1e8f))
    {InterlockedAdd(counters[4],1u);return;}
    uint channels = fieldChannels();
    uint base=(planeIDs[slot]*8u+angle)*kFieldMapCells*channels;
    float total=0.f;
#if FIELD_FRACTIONAL_COVERAGE
    float cellArea = side.x * side.y / float(FIELD_SIDE * FIELD_SIDE);
    bool localUsed = false;
#endif
    [unroll]for(uint i=0;i<kernelBoxes;++i)
    {
#if FIELD_FRACTIONAL_COVERAGE
        total += scatterFractional(base, center, radius * widths[i], b.flux.x * weights[i], cellArea, localUsed);
#if FIELD_RGB
        if (channels == 3u)
        {
            [unroll] for (uint channel = 1u; channel < 3u; ++channel)
            {
                float delta = (b.flux[channel] - b.flux.x) * weights[i];
                if (delta != 0.f)
                {
                    bool unused;
                    total += kFieldLuma[channel] * scatterFractional(base + channel * kFieldMapCells,
                        center, radius * widths[i], delta, cellArea, unused);
                }
            }
        }
#endif
#else
        float2 rawLo=floor(center-radius*widths[i]);
        float2 rawHi=max(rawLo+1.f,ceil(center+radius*widths[i]));
        float area=(rawHi.x-rawLo.x)*(rawHi.y-rawLo.y)*side.x*side.y/(FIELD_SIDE*FIELD_SIDE);
        int2 lo=int2(clamp(rawLo,0.f,float(FIELD_SIDE))),hi=int2(clamp(rawHi,0.f,float(FIELD_SIDE)));
        if(any(lo>=hi))continue;
        float value=b.flux.x*weights[i]/area;
        total+=value*float((hi.x-lo.x)*(hi.y-lo.y))*side.x*side.y/(FIELD_SIDE*FIELD_SIDE);
        corner(base,lo,value);corner(base,int2(hi.x,lo.y),-value);
        corner(base,int2(lo.x,hi.y),-value);corner(base,hi,value);
#endif
    }
    expectedFlux[id.x]=total;accepted[id.x]=1u;
    uint count=WaveActiveCountBits(true);if(WaveIsFirstLane())InterlockedAdd(counters[1],count);
#if FIELD_LOCAL_DENSITY
    uint localCount = WaveActiveCountBits(localUsed);
    if (WaveIsFirstLane() && localCount != 0u) InterlockedAdd(counters[6], localCount);
#endif
}
groupshared float waveTotals[FIELD_SIDE];
#if FIELD_TERMINAL
#if FIELD_PARTIAL_TERMINAL
[numthreads(256,1,1)]
void compactRejected(uint3 id : SV_DispatchThreadID)
{
    uint recorded = min(drawArgs.Load(16u), capacity);
    if (id.x >= recorded || counters[1] >= recorded || accepted[id.x] != 0u) return;
    uint start = 0u;
    uint count = WaveActiveCountBits(true);
    if (WaveIsFirstLane()) InterlockedAdd(counters[7], count, start);
    rejectedBeamIndices[WaveReadLaneFirst(start) + WavePrefixCountBits(true)] = id.x;
}
#endif

[numthreads(1,1,1)]
void prepareFallback(uint3 id : SV_DispatchThreadID)
{
    uint recorded = min(drawArgs.Load(16u), capacity);
    bool complete = hasCompleteField();
#if FIELD_PARTIAL_TERMINAL
    uint replayCount = counters[7];
    uint classifyCount = replayCount;
#else
    uint replayCount = complete ? 0u : recorded;
    uint classifyCount = recorded > counters[1] ? recorded : 0u;
#endif
    bool fallback = classifyCount != 0u;
    // classifyFlux, fullscreen mask/depth, and reconstruct. Empty work uses zero groups/vertices.
    fieldArgs.Store3(36u, uint3((classifyCount + 255u) / 256u, 1u, 1u));
    fieldArgs.Store4(48u, uint4(fallback ? 3u : 0u, 1u, 0u, 0u));
    uint2 groups = (screenDim + 7u) / 8u;
    fieldArgs.Store3(64u, uint3(fallback ? groups.x : 0u, groups.y, 1u));
    fieldArgs.Store(76u, uint(complete));
    fieldArgs.Store3(80u, uint3((replayCount + 255u) / 256u, 1u, 1u));
}
#endif
float prefix(float value,uint lane)
{
    float result=WavePrefixSum(value)+value;
    if(WaveGetLaneIndex()==WaveGetLaneCount()-1u)waveTotals[lane/WaveGetLaneCount()]=result;
    GroupMemoryBarrierWithGroupSync();
    uint waves=FIELD_SIDE/WaveGetLaneCount();
    if(waves<=WaveGetLaneCount())
    {
        if(lane<WaveGetLaneCount())
        {
            float sum=lane<waves?waveTotals[lane]:0.f;
            float inclusive=WavePrefixSum(sum)+sum;
            if(lane<waves)waveTotals[lane]=inclusive;
        }
        GroupMemoryBarrierWithGroupSync();
        return result+(lane/WaveGetLaneCount()>0u?waveTotals[lane/WaveGetLaneCount()-1u]:0.f);
    }
    // Unusual sub-32-lane devices retain a correct bounded fallback.
    float offset=0.f;for(uint i=0;i<lane/WaveGetLaneCount();++i)offset+=waveTotals[i];
    return result+offset;
}
[numthreads(FIELD_SIDE,1,1)]
void scanRows(uint3 g:SV_GroupID,uint lane:SV_GroupIndex)
{
    if(g.z>=min(counters[0],32u)*8u*fieldChannels())return;
    uint address=(g.z*FIELD_SIDE+g.y)*FIELD_SIDE+lane;
    float value = prefix(asfloat(readDifference(address)), lane);
#if FIELD_LOCAL_DENSITY
    if (readLocalDensity) value += asfloat(readLocalDensityBits(address));
#endif
    scratch[address] = value;
}
groupshared float transposeTile[16][17];
[numthreads(16,16,1)]
void transposeField(uint3 g:SV_GroupID,uint3 lane:SV_GroupThreadID)
{
    uint2 p=g.xy*16u+lane.xy;
    transposeTile[lane.y][lane.x]=scratch[(g.z*FIELD_SIDE+p.y)*FIELD_SIDE+p.x];
    GroupMemoryBarrierWithGroupSync();
    uint2 q=g.yx*16u+lane.xy;
    writeDifference((g.z*FIELD_SIDE+q.y)*FIELD_SIDE+q.x,asuint(transposeTile[lane.x][lane.y]));
}
float sampleField(uint base,int2 p)
{
    if(any(p<0)||any(p>=FIELD_SIDE))return 0.f;
    return scratch[base+p.x*FIELD_SIDE+p.y];
}
float3 readFieldDensity(uint instance, float3 normal, float3 position)
{
    uint slot = findPlane(instance, normal, position);
    if (slot == ~0u || planeIDs[slot] >= 32u) return 0.f;
    float3 packed = 0.f;
    uint channels = fieldChannels();
    [unroll]for(uint a=0;a<8u;++a)
    {
        float2 xy,side;
#if FIELD_SHARED_TRANSFORMS
        PlaneTransform transform = planeTransforms[slot * 8u + a];
#else
        PlaneTransform transform = makePlaneTransform(instance, beams[owners[slot]].normal, a);
#endif
        projectPlane(transform, instance, position, xy, side);
        xy-=.5f;
        int2 b=int2(floor(xy));float2 t=frac(xy);
        uint base=(planeIDs[slot]*8u+a)*kFieldMapCells*channels;
        for (uint channel = 0u; channel < channels; ++channel)
        {
            uint offset = base + channel * kFieldMapCells;
            packed[channel] += lerp(lerp(sampleField(offset,b),sampleField(offset,b+int2(1,0)),t.x),
                                    lerp(sampleField(offset,b+int2(0,1)),sampleField(offset,b+1),t.x),t.y);
        }
    }
    return max(float3(0.f), unpackField(packed));
}

[numthreads(8,8,1)]
void resolve(uint3 id:SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim)) return;
#if FIELD_TERMINAL
    if (hasCompleteField()) return; // 同一份焦散由实际终点读取。
#endif
    float4 normal = receiverNormal[id.xy];
    if (normal.w <= 0.f) return;
    float3 value = readFieldDensity(receiverSurface[id.xy].x, normal.xyz, receiverPosition[id.xy].xyz);
    outputFlux[id.xy] += float4(value, 0.f);
}

#if FIELD_TERMINAL
[numthreads(8,8,1)]
void resolveTerminal(uint3 id:SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim)) return;
    float4 normal = receiverNormal[id.xy];
    float4 position = receiverPosition[id.xy];
    bool hasField = FIELD_PARTIAL_TERMINAL ? counters[1] != 0u : hasCompleteField();
    bool valid = hasField && normal.w > 0.f && position.w > .5f;
#if FIELD_RGB
    terminalFlux[id.xy] = valid ? float4(readFieldDensity(receiverSurface[id.xy].x, normal.xyz, position.xyz), 1.f)
                                : float4(0.f, 0.f, 0.f, -1.f);
#else
    terminalFlux[id.xy] = valid ? readFieldDensity(receiverSurface[id.xy].x, normal.xyz, position.xyz).x : -1.f;
#endif
}
#endif

groupshared float4 verifyShared[256];
[numthreads(256,1,1)]
void validate(uint3 id:SV_DispatchThreadID,uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    float source=0.f,integral=0.f,negative=0.f,fullSource=0.f;
    if(id.x<min(drawArgs.Load(16),capacity) && accepted[id.x]!=0u)
    {
        source=expectedFlux[id.x];
        fullSource = FIELD_RGB ? dot(beams[id.x].flux, kFieldLuma) : beams[id.x].flux.x;
    }
    if(id.x<min(counters[0],32u)*8u*FIELD_SIDE*FIELD_SIDE)
    {
        uint map=id.x/(FIELD_SIDE*FIELD_SIDE);CausticBeamRecord b=beams[counters[8u+map/8u]];
        PlaneTransform transform = makePlaneTransform(b.instanceID, b.normal, map % 8u);
        float cellArea = transform.sideX * transform.sideY / kFieldMapCells;
        uint channels = fieldChannels();
        uint address = map * kFieldMapCells * channels + id.x % kFieldMapCells;
        float3 packed = float3(scratch[address], 0.f, 0.f);
        if (channels == 3u)
        {
            packed.y = scratch[address + kFieldMapCells];
            packed.z = scratch[address + 2u * kFieldMapCells];
        }
        float3 rgb = unpackField(packed);
        integral = dot(rgb, kFieldLuma) * cellArea;
        negative = dot(max(float3(0.f), -rgb), kFieldLuma) * cellArea;
    }
    verifyShared[lane]=float4(source,integral,negative,fullSource);GroupMemoryBarrierWithGroupSync();
    for(uint n=128u;n>0u;n>>=1u)
    {if(lane<n)verifyShared[lane]+=verifyShared[lane+n];GroupMemoryBarrierWithGroupSync();}
    if(lane==0u)verification[group.x]=verifyShared[0];
}

// Diagnostic replay: widen the same input records before either G or J reconstruction.
// This is not a quality control and is excluded from ordinary launchers.
RWStructuredBuffer<CausticBeamRecord> replayBeams;
cbuffer ReplayFrame {uint replayCapacity;float replayScale;};
[numthreads(256,1,1)]
void scaleReplay(uint3 id:SV_DispatchThreadID)
{
    if(id.x>=min(drawArgs.Load(16),replayCapacity))return;
    CausticBeamRecord b=replayBeams[id.x];b.major*=replayScale;b.minor*=replayScale;replayBeams[id.x]=b;
}
