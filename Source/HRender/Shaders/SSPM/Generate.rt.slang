// Desktop port of HRender 5.2 SSPM photon generation.
// Local compatibility sampling and safe float-CAS screen accumulation live outside Falcor core.
#include "Utils/Math/MathConstants.slangh"
#include "Surface.slangh"
#include "Boundary.slangh"
#if HRENDER_PLANAR_GLOBAL
#define HRENDER_PLANAR_GLOBAL_DEPOSIT 1
#include "PlanarGlobalAtlas.slangh"
#endif
#ifndef HRENDER_PURE_SCREEN_GI
#define HRENDER_PURE_SCREEN_GI 0
#endif
#if HRENDER_PURE_SCREEN_GI
#include "PureScreenGIDeposit.slangh"
#endif
import HRender.Shaders.LegacySampling;
import HRender.Shaders.TransportSampling;
import Scene.Raytracing;
import Scene.RaytracingInline;
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;
import Scene.Material.MaterialFactory;
import Rendering.Materials.StandardMaterialInstance;
import Rendering.Lights.LightHelpers;
import Utils.Color.ColorHelpers;
#ifndef HRENDER_GENERAL_PBR
#define HRENDER_GENERAL_PBR 0
#endif
#ifndef HRENDER_USE_ENVMAP_SAMPLER
#define HRENDER_USE_ENVMAP_SAMPLER 0
#endif
#if HRENDER_GENERAL_PBR
import Rendering.Materials.InteriorListHelpers;
#if HRENDER_USE_ENVMAP_SAMPLER
import Rendering.Lights.EnvMapSampler;
#endif
#endif
#if HRENDER_PHOTON_SER || HRENDER_PHOTON_PREFIX_DEPTH
import Utils.NVAPI;
#endif
#if HRENDER_SCATTER_SAMPLING
#include "Scatter.slangh"
#endif

cbuffer PerFrame
{
    uint2 screenDim;
    float4x4 viewProjMat;
    uint gFrameCount;
    float3 chartCenter;
    float chartSide;
    uint gRandomSeed;
    uint gMaxRecursion;
    uint gSamplingMode;
    float gGlobalRejection;
    float gEmissiveScale;
    float gSpecRoughCutoff;
    float gAnalyticInvPdf;
    float gDepthTolerance;
    bool gEnableGlobal;
    bool gEnableCaustic;
    uint gRouletteMode;
    bool gSkipPhotonDeposits;
    uint gStratifiedEmission;
    uint gPhotonsPerAnalytic;
#if HRENDER_WORLD_FOOTPRINT
    uint gMeshEmissionCount;
#endif
#if HRENDER_RECORD_GLOBAL_DEPOSITS
    uint gGlobalReplayInstance;
    uint gGlobalReplayCapacity;
#endif
#if HRENDER_PHOTON_PREFIX_DEPTH
    uint gPhotonPrefixRays;
    bool gPhotonPrefixReady;
    bool gProfilePhotonPrefix;
#endif
#if HRENDER_COMPACT_PHOTON_TAIL
    uint gPhotonSplitDepth;
    uint gPhotonContinuationPhase;
#endif
#if HRENDER_PHOTON_TAIL_POLICY
    float gPhotonTailRetention;
#endif
#if HRENDER_PHOTON_TAIL_POLICY == 2
    uint gTailDemandSamples;
#endif
#if HRENDER_STRUCTURED_CAUSTICS
    uint gStructuredResolution;
    uint gStructuredLightID;
#endif
#if HRENDER_SURFACE_BOUNDARY == 7
    uint gGuidePhase;
    uint gGuidePilotCount;
    uint gGuideLogicalCount;
    uint2 gGuideMainDispatch;
#endif
    uint gPathShift;
    uint4 gPathScrambles[8];
#if HRENDER_SCATTER_SAMPLING
    float gScatterCellSize;
#endif
#if HRENDER_PURE_SCREEN_GI
    uint2 gGiDim;
    float3 gPureGiSceneCenter;
#endif
#if HRENDER_GENERAL_PBR
    float4 gTargetSphere;
    float gParallelStandoff;
    uint gEnvLightID;
    uint gGuideEmissiveBase;
#if HRENDER_USE_ENVMAP_SAMPLER
    EnvMapSampler gEnvMapSampler;
#endif
#endif
};

Texture2D<int> gLightSample;
#if HRENDER_ORDER_PHOTON_EMISSION
StructuredBuffer<uint> gPhotonEmissionOrder;

uint2 orderedEmissionIndex(uint2 index, uint2 dimensions)
{
    uint tilesAcross = dimensions.x / 16u;
    uint logical = ((index.y / 16u) * tilesAcross + index.x / 16u) * 256u +
        (index.y % 16u) * 16u + index.x % 16u;
    uint batch = logical & ~4095u;
    // 不重排最后一个非完整组，确保即使调度尺寸改变也不会遗漏任何配额。
    if (batch + 4096u > dimensions.x * dimensions.y) return index;
    uint original = batch + gPhotonEmissionOrder[logical - batch];
    uint block = original / 256u;
    uint within = original % 256u;
    return uint2((block % tilesAcross) * 16u + within % 16u, (block / tilesAcross) * 16u + within / 16u);
}
#endif
#if HRENDER_STRUCTURED_CAUSTICS
StructuredBuffer<uint2> gStructuredCells;
#endif
#if HRENDER_STATIC_SAMPLING >= 0
// 仅专用实验路径固定采样策略，消除每个光子命中的动态 BSDF 分支。
#define gSamplingMode HRENDER_STATIC_SAMPLING
#endif
#if HRENDER_RETENTION_ONE
#define gGlobalRejection 1.f
#endif
#include "PathSequence.slangh"
StructuredBuffer<uint> gNumPhotonsPerEmissive;
Texture2D<float4> gDiffuseDepth;
#if HRENDER_GAME_SURFACE || HRENDER_SURFACE_BOUNDARY
Texture2D<float4> gReceiverNormal;
Texture2D<uint2> gReceiverSurface;
#endif
#if HRENDER_GAME_SURFACE >= 3
Texture2D<uint> gReceiverOwners;
Texture2D<float4> gSecondaryPosition;
RWByteAddressBuffer gSecondaryFluxBits;
#endif
#if HRENDER_GAME_SURFACE >= 3 || HRENDER_SURFACE_BOUNDARY >= 2
Texture2D<float4> gTerminalNormal;
Texture2D<uint2> gTerminalSurface;
#endif
#if HRENDER_SURFACE_BOUNDARY >= 2
Texture2D<float4> gPosW;
StructuredBuffer<uint> gBoundaryPageIDs;
StructuredBuffer<BoundaryPatch> gBoundaryPatches;
RWStructuredBuffer<BoundaryCell> gBoundaryCells;
StructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
#if HRENDER_SURFACE_BOUNDARY>=3
StructuredBuffer<uint> gBoundaryAllocator;
#endif

#include "PhotonChartDeposit.slangh"
#endif
#if HRENDER_SURFACE_BOUNDARY == 7
#include "NearGuide.slangh"
#endif
#if HRENDER_GAME_SURFACE >= 4
Texture2D<uint> gRareOwners;
RWStructuredBuffer<GameSparseReceiver> gRareReceivers;
#endif
RWByteAddressBuffer gFluxBits;
#if HRENDER_SPLIT_ESTIMATE
RWByteAddressBuffer gIndirectFluxBits;
#endif
RWStructuredBuffer<uint> gCounters;
#if HRENDER_RECORD_GLOBAL_DEPOSITS
struct GlobalReplayRecord
{
    float3 position;
    uint primitive;
    float3 normal;
    uint bounce;
    float3 flux;
    uint reserved;
};
RWStructuredBuffer<GlobalReplayRecord> gGlobalReplayRecords;
RWByteAddressBuffer gGlobalReplayCount;
#endif
#if HRENDER_SCATTER_SAMPLING == 1
RWStructuredBuffer<uint> gScatterRanks;
#endif
#if HRENDER_PHOTON_DIAGNOSTICS
RWByteAddressBuffer gDiagnosticMoments;
#endif

#if HRENDER_CAUSTIC_FOOTPRINT
#include "CausticBeam.slangh"
#include "CausticBeamRecord.slangh"
RWStructuredBuffer<CausticBeamRecord> gBeams;
#if HRENDER_RECORD_PATH_FOLDS
RWStructuredBuffer<uint> gPathFolds;
#endif
#if HRENDER_CACHE_FILM_BEAMS
RWStructuredBuffer<ProjectedCausticBeam> gFilmBeams;
#endif
RWByteAddressBuffer gBeamDrawArgs;
#if HRENDER_WORLD_FOOTPRINT == 2 && !HRENDER_FULL_TERMINAL_FIELD && !HRENDER_SSLPM_CAUSTIC
StructuredBuffer<uint4> gBeamReceiverBounds;
#endif
#endif

#if HRENDER_GENERAL_PBR && HRENDER_PURE_SCREEN_GI && HRENDER_SURFACE_BOUNDARY == 7 && HRENDER_PATH_SEQUENCE && HRENDER_GLOBAL_COMPONENT != 1
#define HRENDER_RECEIVER_CONNECTION 1
#else
#define HRENDER_RECEIVER_CONNECTION 0
#endif

struct RayData
{
#if HRENDER_RECEIVER_CONNECTION
    float3 receiverFlux;
    uint receiverDepth;
#endif
#if HRENDER_PHOTON_PREFIX_DEPTH
    uint photonPrefixSlot;
#endif
#if HRENDER_CAUSTIC_FOOTPRINT
    uint beamInstance, beamPrimitive, beamBary;
    float beamEta; // 正数表示折射，负数表示反射，零表示不能延拓。
#endif
    float3 thp;
    float3 origin;
    bool terminated;
    float3 direction;
#if HRENDER_SURFACE_BOUNDARY
    // C2 复用原漫反射状态字携带实例索引，避免扩大 DXR payload。
    // 0 表示非漫反射；其余值为 instanceID+1，所有原来的真假判断保持一致。
    uint diffuseHit;
#else
    bool diffuseHit;
#endif
    HRenderPhotonGenerator sg;
#if HRENDER_PHOTON_PATH_STATS
    uint pathStatBounce;
#endif
    float3 normal;
#if HRENDER_SCATTER_SAMPLING
    uint scatterBounce;
#endif
#if HRENDER_GAME_SURFACE
    uint instanceID;
#endif
#if HRENDER_INDEPENDENT_DEPOSIT
    bool independentArrival;
#endif
#if HRENDER_PHOTON_DIAGNOSTICS
    bool rejectedDiffuseReceiver;
#endif
#if HRENDER_GENERAL_PBR
    InteriorList interiorList;
    bool skippedFalseHit;
#endif
};

#if HRENDER_PHOTON_PREFIX_DEPTH
static const uint kEmptyPrefix = ~0u;
static const uint kMissPrefix = ~1u;
struct PhotonPrefixHit
{
    uint4 geometry; // TLAS 实例下标、几何体下标、三角形下标、正背面。
    float3 origin;
    float3 direction;
    float2 barycentrics;
    float distance;
};
RWStructuredBuffer<PhotonPrefixHit> gPhotonPrefixHits;
RWStructuredBuffer<uint4> gPhotonPrefixCounters;

void countPhotonPrefix(uint slot, uint bounce, bool reused)
{
    if (!gProfilePhotonPrefix) return;
    uint shard = WaveReadLaneFirst(slot / 32u) & (HRENDER_PHOTON_PREFIX_SHARDS - 1u);
    [unroll] for (uint depth = 0u; depth < HRENDER_PHOTON_PREFIX_DEPTH; ++depth)
    {
        uint tracedCount = WaveActiveCountBits(bounce == depth && !reused);
        uint reusedCount = WaveActiveCountBits(bounce == depth && reused);
        if (WaveIsFirstLane())
        {
            if (tracedCount) InterlockedAdd(gPhotonPrefixCounters[shard][depth * 2u], tracedCount);
            if (reusedCount) InterlockedAdd(gPhotonPrefixCounters[shard][depth * 2u + 1u], reusedCount);
        }
    }
}
#endif

#if HRENDER_COMPACT_PHOTON_TAIL
struct PhotonContinuation
{
#if HRENDER_RECEIVER_CONNECTION
    uint hasReceiverSample;
#endif
    float3 origin;
    float3 direction;
    float3 throughput;
    float3 lightFlux;
    HRenderPhotonGenerator generator;
    uint diffuseEvents;
#if HRENDER_SPLIT_AT_FIRST_DIFFUSE
    uint nextBounce;
#endif
#if HRENDER_PHOTON_TAIL_POLICY
    float tailWeight;
#endif
#if HRENDER_GENERAL_PBR
    InteriorList interiorList;
#endif
};
RWStructuredBuffer<PhotonContinuation> gPhotonContinuations;
RWByteAddressBuffer gPhotonContinuationCount;
#endif

#if HRENDER_PHOTON_TAIL_POLICY == 2
StructuredBuffer<uint> gTailReceiverDemand;
#endif

#if HRENDER_PHOTON_PATH_STATS
RWStructuredBuffer<uint> gPhotonPathCounts;

uint pathStatAddress(uint key)
{
    uint2 launch = DispatchRaysIndex().xy;
    uint shard = ((launch.x / WaveGetLaneCount()) ^ launch.y) % PHOTON_PATH_STAT_SHARDS;
    return key * PHOTON_PATH_STAT_SHARDS + shard;
}

void countPathEvent(uint bounce, uint event)
{
    uint key = bounce * PHOTON_PATH_STAT_VALUES + event;
    uint4 lanes = WaveMatch(key);
    uint leader = lanes.x ? firstbitlow(lanes.x) : lanes.y ? 32u + firstbitlow(lanes.y) :
        lanes.z ? 64u + firstbitlow(lanes.z) : 96u + firstbitlow(lanes.w);
    uint4 counts = countbits(lanes);
    if (WaveGetLaneIndex() == leader) InterlockedAdd(gPhotonPathCounts[pathStatAddress(key)], counts.x + counts.y + counts.z + counts.w);
}

void recordPathArrival(uint bounce, uint component, float3 flux)
{
    countPathEvent(bounce, 4u + component);
    float energy = luminance(flux);
    if (!(energy > 0.f) || !isfinite(energy)) return;
    uint key = bounce * PHOTON_PATH_STAT_VALUES + 9u + component;
    uint4 lanes = WaveMatch(key);
    float total = WaveMultiPrefixSum(energy, lanes) + energy;
    uint last = lanes.w ? 96u + firstbithigh(lanes.w) : lanes.z ? 64u + firstbithigh(lanes.z) :
        lanes.y ? 32u + firstbithigh(lanes.y) : firstbithigh(lanes.x);
    if (WaveGetLaneIndex() != last) return;
    uint address = pathStatAddress(key);
    uint value = gPhotonPathCounts[address], previous;
    do
    {
        previous = value;
        InterlockedCompareExchange(gPhotonPathCounts[address], previous, asuint(asfloat(previous) + total), value);
    } while (value != previous);
}
#endif

void countEvent(uint index)
{
#if HRENDER_STATISTICS_MODE == 1
    uint ignored;
    InterlockedAdd(gCounters[index], 1u, ignored);
#elif HRENDER_STATISTICS_MODE == 2
    // Match the counter ID as well as active lanes: the caustic/global call can
    // contain different indices in the same wave.
    uint4 mask = WaveMatch(index);
    uint leader = mask.x != 0u ? firstbitlow(mask.x) : mask.y != 0u ? 32u + firstbitlow(mask.y)
                : mask.z != 0u ? 64u + firstbitlow(mask.z) : 96u + firstbitlow(mask.w);
    uint total = countbits(mask.x) + countbits(mask.y) + countbits(mask.z) + countbits(mask.w);
    if (WaveGetLaneIndex() == leader) InterlockedAdd(gCounters[index], total);
#endif
}

uint makeSeed(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

void atomicAddFloat(uint address, float contribution)
{
    uint expected = gFluxBits.Load(address);
    [loop]
    while (true)
    {
        uint desired = asuint(asfloat(expected) + contribution);
        uint original;
        gFluxBits.InterlockedCompareExchange(address, expected, desired, original);
        if (original == expected) break;
        expected = original;
    }
}

#if HRENDER_PHOTON_DIAGNOSTICS
void recordDiagnostic(uint category, float3 value, uint photonIndex, uint bounce)
{
    if (!all(isfinite(value)) || any(value<0.f)) return;
    // Hash without consuming path random dimensions; shards avoid one hot
    // global floating-point CAS address. This is diagnostic-only work.
    uint bucket=makeSeed(photonIndex ^ (bounce*0x9e3779b9u)) & 1023u;
    uint address=(category*1024u+bucket)*32u;
    [unroll] for(uint channel=0u;channel<6u;++channel)
    {
        uint a=address+(channel<3u?channel:channel+1u)*4u;
        float contribution=channel<3u?value[channel]:value[channel-3u]*value[channel-3u];
        uint expected=gDiagnosticMoments.Load(a);
        [loop] while(true)
        {
            uint original;
            gDiagnosticMoments.InterlockedCompareExchange(a,expected,asuint(asfloat(expected)+contribution),original);
            if(original==expected) break;
            expected=original;
        }
    }
    uint ignored;
    gDiagnosticMoments.InterlockedAdd(address+12u,1u,ignored);
    gDiagnosticMoments.InterlockedMax(address+28u,asuint(max(value.x,max(value.y,value.z))),ignored);
}
#endif

void accumulatePhoton(uint2 pixel, float3 value, uint layer = 0u, bool indirectGlobal = false)
{
    uint address = (pixel.y * screenDim.x + pixel.x) * 12u;
#if HRENDER_DEPOSIT_MODE == 1
    // 缓冲类别、层和像素必须共同匹配，不能合并不同的光子分量。
    uint key=(layer*2u+uint(indirectGlobal))*(screenDim.x*screenDim.y)+pixel.y*screenDim.x+pixel.x;
    uint4 mask=WaveMatch(key);
    float3 total=WaveMultiPrefixSum(value,mask)+value;
    uint last=mask.w!=0u?96u+firstbithigh(mask.w):mask.z!=0u?64u+firstbithigh(mask.z):
              mask.y!=0u?32u+firstbithigh(mask.y):firstbithigh(mask.x);
    if (WaveGetLaneIndex()!=last) return;
    value=total;
#endif
#if HRENDER_SPLIT_ESTIMATE
    if (indirectGlobal)
    {
        [unroll] for(uint channel=0u;channel<3u;++channel)
        {
            uint a=address+4u*channel;
            uint expected=gIndirectFluxBits.Load(a);
            [loop] while(true)
            {
                uint original;
                gIndirectFluxBits.InterlockedCompareExchange(a,expected,asuint(asfloat(expected)+value[channel]),original);
                if(original==expected) break;
                expected=original;
            }
        }
        return;
    }
#endif
#if HRENDER_GAME_SURFACE >= 4
    if (layer == 2u)
    {
        uint slot = gRareOwners[pixel];
        [unroll] for (uint channel = 0u; channel < 3u; ++channel)
        {
            uint expected = gRareReceivers[slot].fluxBits[channel];
            [loop] while (true)
            {
                uint original;
                InterlockedCompareExchange(gRareReceivers[slot].fluxBits[channel], expected,
                    asuint(asfloat(expected) + value[channel]), original);
                if (original == expected) break;
                expected = original;
            }
        }
        return;
    }
#endif
#if HRENDER_GAME_SURFACE >= 3
    if (layer != 0u)
    {
        [unroll] for (uint channel = 0u; channel < 3u; ++channel)
        {
            uint a = address + 4u*channel;
            uint expected = gSecondaryFluxBits.Load(a);
            [loop] while (true)
            {
                uint desired = asuint(asfloat(expected) + value[channel]);
                uint original;
                gSecondaryFluxBits.InterlockedCompareExchange(a, expected, desired, original);
                if (original == expected) break;
                expected = original;
            }
        }
        return;
    }
#endif
#if HRENDER_TRACK_NARROW_DEPOSITS
    if (WaveIsFirstLane()) gBeamDrawArgs.InterlockedOr(kNarrowDepositFlagOffset,1u);
#endif
    atomicAddFloat(address, value.x);
    atomicAddFloat(address + 4u, value.y);
    atomicAddFloat(address + 8u, value.z);
}

#if HRENDER_CAUSTIC_FOOTPRINT
void depositPrimaryCaustic(float2 coordinate, uint2 center, float3 position, float3 normal, uint instanceID, float3 flux)
{
    float2 texel = coordinate - .5f;
    int2 base = int2(floor(texel));
    float2 f = frac(texel);
    float4 weights = float4((1.f-f.x)*(1.f-f.y), f.x*(1.f-f.y), (1.f-f.x)*f.y, f.x*f.y);
    // 中心已在该接收面上。同一连续平面块内，四个落点只需一次几何判定。
    bool oneTile = all(base >= 0) && all(base+1 < int2(screenDim)) &&
                   all((uint2(base)/8u) == (uint2(base+1)/8u)) &&
                   gBoundaryPrimaryTiles[boundaryAddress(center,screenDim)/kBoundaryLanes].valid != 0u;
    if (!oneTile)
    {
        [unroll] for (uint i=0u;i<4u;++i)
        {
            int2 p=base+int2(i&1u,i>>1u);
            if (any(p<0) || any(p>=int2(screenDim)) ||
                !boundaryPrimaryFast(position,normal,instanceID,0.f,p,screenDim,
                                     gBoundaryPrimaryTiles,gDiffuseDepth,gReceiverNormal,gReceiverSurface))
                weights[i]=0.f;
        }
        float sum=dot(weights,float4(1.f));
        if (sum<=0.f) {accumulatePhoton(center,flux);return;}
        weights/=sum;
    }
    [unroll] for (uint i=0u;i<4u;++i)
        if (weights[i]>0.f) accumulatePhoton(uint2(base+int2(i&1u,i>>1u)),flux*weights[i]);
}
#endif

#if HRENDER_CAUSTIC_FOOTPRINT
#if HRENDER_WORLD_FOOTPRINT
#include "WorldFootprint.slangh"
#else
float2 projectBeamAxis(float3 differential,float4 h)
{
    float4 dh=mul(viewProjMat,float4(differential,0.f));
    return (dh.xy-h.xy*dh.w/h.w)*(float2(.5f,-.5f)*float2(screenDim)/h.w);
}

// 将本帧连续光束交给光栅化，不在宽光束内离散打点。
float depositBeam(float2 coordinate,float4 projected,RayData data,CausticBeam beam,float3 flux)
{
    if (!beam.active || !all(isfinite(flux)) || any(flux<0.f)) return 0.f;
    float2 u=projectBeamAxis(beam.originU,projected),v=projectBeamAxis(beam.originV,projected);
    if (!all(isfinite(float4(u,v))))
    {
        return 0.f;
    }
    float xx=.5f*(u.x*u.x+v.x*v.x),yy=.5f*(u.y*u.y+v.y*v.y),xy=.5f*(u.x*u.y+v.x*v.y);
    float gap=sqrt((xx-yy)*(xx-yy)+4.f*xy*xy);
    float l1=.5f*(xx+yy+gap),l2=max(0.f,.5f*(xx+yy-gap));
    countEvent(13);
    if(l1<4.f || !isfinite(l1))
    {
        return 0.f;
    }
    float beamShare=1.f;
#if HRENDER_REFERENCE_ALIGNMENT & 2
    // 从点核连续过渡到光束核；两条路径的通量份额之和始终为一。
    // 只取决于投影几何，不根据本批亮度或光子计数选择。
    beamShare=smoothstep(4.f,36.f,l1);
    if(beamShare<=0.f) return 0.f;
#endif
    uint slot,capacity,stride;
    gBeamDrawArgs.InterlockedAdd(16u,1u,slot);
    gBeams.GetDimensions(capacity,stride);
    if(slot>=capacity)
    {
        return 0.f;
    }
    float2 axis=abs(xy)>1e-7f ? normalize(float2(l1-yy,xy)) : (xx>=yy?float2(1,0):float2(0,1));
    if(l1+4.f>576.f) countEvent(15);
    CausticBeamRecord record;
    record.center=coordinate;
    record.major=axis*sqrt(min(576.f,l1+4.f));
    record.minor=float2(-axis.y,axis.x)*sqrt(min(576.f,l2+4.f));
    record.instanceID=data.diffuseHit-1u;
    record.planeDistance=dot(data.normal,data.origin);
    record.normal=data.normal;
    record.flux=flux*beamShare;
    gBeams[slot]=record;
    countEvent(14);
    return beamShare;
}
#endif
#endif

float3 toWorld(float3 axis, float3 direction)
{
    float3 tangent = normalize(cross(axis, abs(axis.x) < 0.99f ? float3(1,0,0) : float3(0,1,0)));
    float3 bitangent = cross(tangent, axis);
    return direction.x * tangent + direction.y * bitangent + direction.z * axis;
}

// Exactly N equal-area cells, including the final incomplete row. Each row's
// height is proportional to its cell count, so the original uniform PDF holds.
float2 stratifyEmission(uint index, uint count, float2 jitter)
{
    uint columns = max(1u, uint(sqrt(float(count))));
    uint rowStart = (index / columns) * columns;
    uint rowColumns = min(columns, count - rowStart);
    float2 u = float2((float(index - rowStart) + jitter.x) / float(rowColumns),
                     (float(rowStart) + jitter.y * float(rowColumns)) / float(count));
    return min(u, float2(asfloat(0x3f7fffffu)));
}

void terminateMiss(inout RayData data)
{
    data.terminated = true;
#if HRENDER_PHOTON_DIAGNOSTICS
    data.rejectedDiffuseReceiver = false;
#endif
#if HRENDER_INDEPENDENT_DEPOSIT
    data.diffuseHit = false;
    data.independentArrival = false;
#endif
}

[shader("miss")]
void miss(inout RayData data : SV_RayPayload)
{
#if HRENDER_PHOTON_PREFIX_DEPTH
    if (data.photonPrefixSlot != kEmptyPrefix)
    {
        PhotonPrefixHit hit = {uint4(kMissPrefix, 0u, 0u, 0u), WorldRayOrigin(), WorldRayDirection(), float2(0.f), 0.f};
        gPhotonPrefixHits[data.photonPrefixSlot] = hit;
    }
#endif
    terminateMiss(data);
}

#if HRENDER_GENERAL_PBR && HRENDER_PURE_SCREEN_GI

// Proxy for continuation importance. For the uniform world-space target ball,
// the transverse second moment is 2 R^2 / 5. Outgoing rays that face away
// use the distance to the origin of the ray. Zero weight means zero throughput.
float continuationScore(float3 toCenter, float3 throughput, BSDFSample s, bool valid)
{
    if (!valid) return 0.f;
    float3 t = throughput * s.weight;
    float3 offset = toCenter - max(0.f, dot(toCenter, s.wo)) * s.wo;
    float r2 = gTargetSphere.w * gTargetSphere.w;
    return max(t.x,max(t.y,t.z)) / (dot(offset,offset) + 0.4f*r2);
}
#endif
#if HRENDER_RECEIVER_CONNECTION
// One finite forward segment per eligible light vertex. Sampling a
// receiver cell is uniform in index, not uniform in surface area.
// The incidence and inverse-square terms convert its area to solid angle.
void sampleReceiver(inout RayData data, ShadingData sd, const IMaterialInstance material,
                    BSDFProperties properties, float3 source, float3 face)
{
    uint k = pathSequenceHash(data.sg.ordinal ^ pathSequenceHash(gPathShift ^ data.receiverDepth));
    uint2 q = uint2(float2(k >> 8u,pathSequenceHash(k ^ 0x7d391babu) >> 8u) *
                    (1.f / 16777216.f) * float2(gGiDim));
    float4 pa=gScreenGiPosArea[q];
    if (!(pa.w > 1e-16f)) return;
    float3 n=gScreenGiNormInst[q].xyz;
    float3 d=pa.xyz-source;
    float r2=dot(d,d);
    if (!(r2>1e-10f)) return;
    float3 wo=d*rsqrt(r2);
    float cosR=-dot(wo,n);
    float cosE=dot(wo,face);
    if (!(min(cosR,cosE)>0.f)) return;
    float3 ns=properties.guideNormal;
    float denom=abs(dot(sd.V,sd.faceN)*dot(wo,ns));
    if (!(denom>1e-7f)) return;
    // Apply the same adjoint factor as sampleGeneralPbrPhotonMaterial.
    float adj=min(abs(dot(sd.V,ns)*dot(wo,sd.faceN))/denom,2.f);
    HRenderPhotonGenerator local=data.sg;
    float3 f=material.eval(sd,wo,local)*adj;
    float projected=pa.w*float(gGiDim.x*gGiDim.y)*cosR;
    float3 contribution=data.receiverFlux*f*(projected/(r2+projected*M_1_PI));
    if (!all(isfinite(contribution)) || !any(contribution>0.f)) return;
    float3 a=computeRayOrigin(source,face);
    float3 b=computeRayOrigin(pa.xyz,n);
    float3 ab=b-a;
    float span=length(ab);
    if (!(span>0.f) || dot(ab,d)<=0.f) return;
    if (!traceSceneVisibilityRay<1>(Ray(a,ab/span,0.f,span),RAY_FLAG_NONE,0xffu,false)) return;
    uint index=q.y*gGiDim.x+q.x;
    giRecord(index,contribution,-wo,1.f);
#endif
}

void shadePhotonHit(inout RayData data, GeometryInstanceID instanceID, uint primitive, BuiltInTriangleIntersectionAttributes attribs, float3 direction, float hitDist = 0.f)
{
#if HRENDER_PHOTON_PATH_STATS
    countPathEvent(data.pathStatBounce, 3u);
#endif
    VertexData vertex = getVertexData(instanceID, primitive, attribs);
    uint materialID = gScene.getMaterialID(instanceID);
    ShadingData sd = gScene.materials.prepareShadingData(vertex, materialID, -direction);
#if HRENDER_GENERAL_PBR
    if (!data.interiorList.isEmpty() && hitDist > 0.f)
    {
        uint topMaterialID = data.interiorList.getTopMaterialID();
        let topMtl = gScene.materials.getMaterial(topMaterialID);
        let vp = topMtl.getHomogeneousVolumeProperties(gScene.materials, topMaterialID);
        data.thp *= exp(-(vp.sigmaA + vp.sigmaS) * hitDist);
    }
    uint nestedPriority = sd.mtl.getNestedPriority();
    if (!data.interiorList.isTrueIntersection(nestedPriority))
    {
        data.interiorList.handleIntersection(materialID, nestedPriority, sd.frontFacing);
        data.origin = sd.computeRayOrigin(false);
        data.direction = direction;
        data.skippedFalseHit = true;
        return;
    }
    sd.IoR = computeOutsideIoR(data.interiorList, materialID, sd.frontFacing);
#endif
#if HRENDER_PLANAR_GLOBAL
    // Diffuse arrivals reuse the primitive slot after the optical prefix ends.
    data.beamPrimitive = primitive;
#endif
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), hints);
#if HRENDER_PREPARED_MATERIAL
    // Standard 兼容采样原先会再次读取纹理并准备着色坐标系。
    // 此处一次准备，同时供属性查询与原有 BSDF 采样使用。
    bool usePrepared=gSamplingMode==1u && sd.mtl.getMaterialType()==MaterialType::Standard;
    StandardBSDFData preparedData={};
    StandardMaterialInstance prepared=StandardMaterialInstance(sd.frame,preparedData,float3(0.f));
    BSDFProperties properties={};
    if(usePrepared)
    {
        prepared=setupLegacyStandardInstance(gScene.materials,sd,hints);
        properties=prepared.getProperties(sd);
    }
    else properties=material.getProperties(sd);
#else
    let properties = material.getProperties(sd);
#endif
    bool independentReceiver = false;
#if HRENDER_PHOTON_DIAGNOSTICS
    data.rejectedDiffuseReceiver = false;
#endif
#if HRENDER_GAME_SURFACE || HRENDER_SURFACE_BOUNDARY
#if HRENDER_GAME_SURFACE
    data.instanceID = instanceID.index;
#endif
    data.normal = sd.getOrientedFaceNormal();
#else
    data.normal = sd.faceN;
#endif
#if HRENDER_INDEPENDENT_DEPOSIT
    // Keep mixed/glossy, transmissive and metallic material policies unchanged.
#if HRENDER_GENERAL_PBR
    independentReceiver = isGeneralPbrReceiver(sd, properties);
#elif HRENDER_CONSISTENT_TRANSPORT
    independentReceiver = isTransportReceiver(sd);
#else
    if (sd.mtl.getMaterialType() != MaterialType::Standard || float(sd.mtl.getIoR()) <= 1.0001f)
        independentReceiver = properties.roughness > gSpecRoughCutoff && !properties.isTransmissive &&
            any(properties.diffuseReflectionAlbedo > 1e-6f) && all(properties.specularReflectionAlbedo <= 1e-6f);
#endif
#if HRENDER_SURFACE_BOUNDARY
    data.diffuseHit = independentReceiver ? instanceID.index+1u : 0u;
#else
    data.diffuseHit = independentReceiver;
#endif
    data.independentArrival = independentReceiver;
    data.origin = vertex.posW; // Only used if continuation fails; valid continuations overwrite it below.
    if (independentReceiver) countEvent(8);
#endif
    BSDFSample sample = {};
    bool valid;
#if HRENDER_GENERAL_PBR
#if HRENDER_RECEIVER_CONNECTION
    if (data.receiverDepth>0u && independentReceiver && !properties.isTransmissive && data.interiorList.isEmpty())
        sampleReceiver(data,sd,material,properties,vertex.posW,data.normal);
    else data.receiverDepth=0u;
#endif
    valid = sampleGeneralPbrPhotonMaterial(sd, material, properties, independentReceiver, data.sg, sample);
#if HRENDER_PURE_SCREEN_GI

    // Both candidates are drawn from the original BSDF conditional on this
    // vertex. Keep a single continuation and correct its probability. The
    // already-arrived flux is untouched. Pilot paths remain independent.
    if (independentReceiver && gGuidePhase==2u && !properties.isTransmissive)
    {
        BSDFSample other = {};
        bool found = sampleGeneralPbrPhotonMaterial(sd, material, properties, independentReceiver, data.sg, other);
        float3 d = gTargetSphere.xyz - vertex.posW;
        float a = continuationScore(d,data.thp,sample,valid);
        float b = continuationScore(d,data.thp,other,found);
        float sum = a+b;
        float choice = sampleNext1D(data.sg);
        valid = sum > 0.f;
        if (valid)
        {
            bool takeB = a <= 0.f || (b > 0.f && choice * sum >= a);
            if (takeB) sample = other;
            sample.weight *= (0.5f * sum) / (takeB ? b : a);
        }
    }
#endif
#elif HRENDER_CONSISTENT_TRANSPORT
    valid = sampleTransportMaterial(sd, material, data.sg, sample, false);
#else
#if HRENDER_PATH_SEQUENCE == 2
    if(gSamplingMode==1u && sd.mtl.getMaterialType()==MaterialType::Standard &&
        !properties.isTransmissive && properties.roughness>gSpecRoughCutoff &&
        any(properties.diffuseReflectionAlbedo>1e-6f))
        data.sg.startIndirect();
#endif
#if HRENDER_PREPARED_MATERIAL
    if(usePrepared)
        valid=sampleLegacyImportancePrepared(sd,prepared,data.sg,sample);
    else
#endif
#if HRENDER_SCATTER_SAMPLING
    if (gSamplingMode==1u && sd.mtl.getMaterialType()==MaterialType::Standard &&
        !properties.isTransmissive && properties.roughness>gSpecRoughCutoff &&
        any(properties.diffuseReflectionAlbedo>1e-6f)
#if HRENDER_SCATTER_SAMPLING == 3
        && data.scatterBounce<2u
#endif
        )
    {
        int3 cell=int3(floor(vertex.posW/gScatterCellSize));
        uint key=scatterHash(uint(cell.x))^scatterHash(uint(cell.y)^0x68bc21ebu)^scatterHash(uint(cell.z)^0x967a889bu);
        key=scatterHash(key^instanceID.index*0x9e3779b9u^data.scatterBounce*0x85ebca6bu);
        uint2 dispatch=DispatchRaysIndex().xy;
        uint rank=dispatch.y*DispatchRaysDimensions().x+dispatch.x;
#if HRENDER_SCATTER_SAMPLING == 3
        // 发射配额的稳定逻辑编号，不依赖命中线程的原子竞争次序。
        // 只替换前两次漫反射方向，保留镜面前缀与所有原随机维度消耗。
        rank=((dispatch.y/16u)*(DispatchRaysDimensions().x/16u)+dispatch.x/16u)*256u+
             (dispatch.y%16u)*16u+dispatch.x%16u;
#endif
#if HRENDER_SCATTER_SAMPLING == 1
        InterlockedAdd(gScatterRanks[key&262143u],1u,rank);
#endif
        uint scramble=scatterHash(key^gRandomSeed^scatterHash(gFrameCount+0x243f6a88u));
        HRenderScatterGenerator stratified=HRenderScatterGenerator(data.sg,rank,scramble);
        valid=sampleHRenderMaterial(gScene.materials,sd,material,stratified,sample,gSamplingMode,hints);
        data.sg=stratified.base;
    }
    else
#endif
        valid=sampleHRenderMaterial(gScene.materials,sd,material,data.sg,sample,gSamplingMode,hints);
#endif
    if (!valid || !all(isfinite(sample.weight)) || !all(isfinite(sample.wo)) || any(sample.weight < 0.f))
    {
        data.terminated = true;
#if HRENDER_PHOTON_DIAGNOSTICS
        data.rejectedDiffuseReceiver = !properties.isTransmissive && any(properties.diffuseReflectionAlbedo>1e-6f);
#endif
        countEvent(6);
        if (independentReceiver) countEvent(9);
        return;
    }
#if HRENDER_GAME_SURFACE || HRENDER_SURFACE_FLUX
    data.origin = vertex.posW; // Ray offset is applied only when continuing, after depositing the arrival.
#else
    data.origin = sd.computeRayOrigin(!sample.isLobe(LobeType::Transmission));
#endif
    data.direction = sample.wo;
#if HRENDER_CAUSTIC_FOOTPRINT
    if(!independentReceiver && properties.roughness<=(HRENDER_GENERAL_PBR ? 0.12f : .025f))
    {
        data.beamEta=sample.isLobe(LobeType::Transmission) ? transportEta(sd) : -1.f;
        data.beamInstance=instanceID.index;
        data.beamPrimitive=primitive;
        data.beamBary=f32tof16(attribs.barycentrics.x)|(f32tof16(attribs.barycentrics.y)<<16u);
    }
#endif
    data.thp *= sample.weight;
#if HRENDER_GENERAL_PBR
    if (sample.isLobe(LobeType::Transmission) && !sd.mtl.isThinSurface())
        data.interiorList.handleIntersection(materialID, nestedPriority, sd.frontFacing);
#endif
#if HRENDER_GENERAL_PBR || HRENDER_CONSISTENT_TRANSPORT
    data.diffuseHit = independentReceiver;
#else
    data.diffuseHit = independentReceiver || sample.isLobe(LobeType::Diffuse) ||
        (sample.isLobe(LobeType::Reflection) && properties.roughness > gSpecRoughCutoff);
#endif
#if HRENDER_SURFACE_BOUNDARY
    data.diffuseHit = data.diffuseHit!=0u ? instanceID.index+1u : 0u;
#endif
    if (!all(isfinite(data.thp)) || any(data.thp < 0.f))
    {
        data.terminated = true;
#if HRENDER_PHOTON_DIAGNOSTICS
        data.rejectedDiffuseReceiver = !properties.isTransmissive && any(properties.diffuseReflectionAlbedo>1e-6f);
#endif
        countEvent(6);
    }
}

[shader("closesthit")]
void closestHit(inout RayData data : SV_RayPayload, BuiltInTriangleIntersectionAttributes attribs : SV_IntersectionAttributes)
{
#if HRENDER_PHOTON_PREFIX_DEPTH
    if (data.photonPrefixSlot != kEmptyPrefix)
    {
        PhotonPrefixHit hit = {uint4(InstanceIndex(), GeometryIndex(), PrimitiveIndex(), HitKind()),
            WorldRayOrigin(), WorldRayDirection(), attribs.barycentrics, RayTCurrent()};
        gPhotonPrefixHits[data.photonPrefixSlot] = hit;
    }
#endif
    shadePhotonHit(data, getGeometryInstanceID(), PrimitiveIndex(), attribs, WorldRayDirection(), RayTCurrent());
}

[shader("anyhit")]
void anyHit(inout RayData data : SV_RayPayload, BuiltInTriangleIntersectionAttributes attribs : SV_IntersectionAttributes)
{
    GeometryInstanceID instanceID = getGeometryInstanceID();
    VertexData vertex = getVertexData(instanceID, PrimitiveIndex(), attribs);
    if (gScene.materials.alphaTest(vertex, gScene.getMaterialID(instanceID), 0.f)) IgnoreHit();
}

[shader("raygeneration")]
void rayGen()
{
    uint2 launchIndex = DispatchRaysIndex().xy;
    uint2 launchDim = DispatchRaysDimensions().xy;
#if HRENDER_PHOTON_PREFIX_DEPTH
    uint prefixBase = kEmptyPrefix;
    uint physicalRay = launchIndex.y * launchDim.x + launchIndex.x;
    bool mainDispatch = gGuidePhase == 2u;
#if HRENDER_COMPACT_PHOTON_TAIL
    mainDispatch = mainDispatch && gPhotonContinuationPhase == 0u;
#endif
    if (mainDispatch && physicalRay < gPhotonPrefixRays)
    {
        prefixBase = physicalRay * HRENDER_PHOTON_PREFIX_DEPTH;
        if (!gPhotonPrefixReady)
        {
            [unroll] for (uint depth = 0u; depth < HRENDER_PHOTON_PREFIX_DEPTH; ++depth)
                gPhotonPrefixHits[prefixBase + depth].geometry.x = kEmptyPrefix;
        }
    }
#endif
#if HRENDER_SURFACE_BOUNDARY == 7
    uint pilotSample=0u;
    if(gGuidePhase==1u)
    {
        uint pilot=launchIndex.y*launchDim.x+launchIndex.x;
        if(pilot>=gGuidePilotCount || gGuideLogicalCount==0u) return;
        pilotSample=pilot;
        uint logical=nearGuideHash(pilot^gRandomSeed^0xa511e9b3u)%gGuideLogicalCount;
        uint block=logical/256u,within=logical%256u;
        launchDim=gGuideMainDispatch;
        launchIndex=uint2((block*16u)%launchDim.x+within%16u,(block*16u/launchDim.x)*16u+within/16u);
    }
#endif
    RayData data;
    RayDesc ray;
    float3 lightFlux;
    uint seed = 0u;
    bool analytic = false;
    uint lightID = 0u;
    uint guideBin = 0u;
    uint guideSlot = ~0u;
    uint diffuseEvents = 0u;
    uint startBounce = 0u;
    uint hasReceiverSample = 0u;
    float initialTMin = 0.01f;
#if HRENDER_GENERAL_PBR
    uint rejectedHits = 0u;
#endif
#if HRENDER_QUARTER_DIFFUSE_TAIL || HRENDER_PHOTON_TAIL_POLICY
    float tailWeight = 1.f;
#endif
#if HRENDER_CAUSTIC_FOOTPRINT
    CausticBeam beam = {};
#endif
#if HRENDER_STRUCTURED_CAUSTICS
    uint2 meshCell = uint2(0u);
#endif
#if HRENDER_COMPACT_PHOTON_TAIL
    if (gPhotonContinuationPhase != 0u)
    {
        uint slot = launchIndex.y * launchDim.x + launchIndex.x;
        uint capacity, stride;
        gPhotonContinuations.GetDimensions(capacity, stride);
        if (slot >= min(gPhotonContinuationCount.Load(0u), capacity)) return;
        PhotonContinuation continuation = gPhotonContinuations[slot];
        data.terminated = false;
        data.sg = continuation.generator;
        data.thp = continuation.throughput;
        ray.Origin = continuation.origin;
        ray.Direction = continuation.direction;
        lightFlux = continuation.lightFlux;
        diffuseEvents = continuation.diffuseEvents;
#if HRENDER_RECEIVER_CONNECTION
        hasReceiverSample=continuation.hasReceiverSample;
#endif
#if HRENDER_GENERAL_PBR
        data.interiorList = continuation.interiorList;
        data.skippedFalseHit = false;
        initialTMin = 1e-4f;
#endif
#if HRENDER_SPLIT_AT_FIRST_DIFFUSE
        startBounce = continuation.nextBounce;
#else
        startBounce = gPhotonSplitDepth;
#endif
#if HRENDER_PHOTON_TAIL_POLICY
        tailWeight = continuation.tailWeight;
#endif
    }
    else
#endif
    {
#if HRENDER_ORDER_PHOTON_EMISSION
        if (gGuidePhase != 1u) launchIndex = orderedEmissionIndex(launchIndex, launchDim);
#endif
        int lightIndex = gLightSample[launchIndex];
        if (lightIndex == 0) return;
        countEvent(0);
        data.thp = float3(1.f);
        data.origin = float3(0.f);
        data.terminated = false;
        data.direction = float3(0.f);
        data.diffuseHit = false;
        data.normal = float3(0.f);
#if HRENDER_GENERAL_PBR
        data.interiorList = {};
        data.skippedFalseHit = false;
#endif
        seed = makeSeed(launchIndex.y * launchDim.x + launchIndex.x + gRandomSeed);
#if HRENDER_SURFACE_BOUNDARY == 7
        if(gGuidePhase==1u) seed=nearGuideHash(seed^0x68bc21ebu^(pilotSample*0x9e3779b9u));
#endif
        data.sg = HRenderPhotonGenerator(launchIndex, seed + gFrameCount);
#if HRENDER_REFERENCE_ALIGNMENT & 1
        if(gGuidePhase==1u) data.sg.ordinal=pilotSample;
#endif

        analytic = lightIndex < 0;
        lightID = uint(analytic ? -lightIndex - 1 : lightIndex - 1);
#if HRENDER_GENERAL_PBR
        float3 lightPos = float3(0.f);
        float3 lightDir = float3(0.f, 1.f, 0.f);
        float3 lightIntensity = float3(0.f);
        float lightArea = 1.f;
        float openingAngle = M_PI;
        float penumbraAngle = 0.f;
        float cosSubtendedAngle = 1.f;
        float4x4 lightTrans = {};
        uint emitKind = 0u; // 0 point-sphere, 1 cosine-area, 2 point-spot, 3 directional, 4 distant, 5 envmap
        uint emitterPhotonQuota = max(1u, gPhotonsPerAnalytic);
        bool surfaceEmitter = false;

        if (analytic)
        {
            if (lightID == gEnvLightID)
            {
                emitKind = 5u;
            }
            else
            {
                if (lightID >= gScene.getLightCount()) return;
                LightData light = gScene.getLight(lightID);
                LightType ltype = LightType(light.type);
                lightIntensity = light.intensity;
                if (ltype == LightType::Point)
                {
                    lightPos = light.posW;
                    lightDir = light.dirW;
                    openingAngle = light.openingAngle;
                    penumbraAngle = light.penumbraAngle;
                    emitKind = openingAngle < M_PI * 0.5f ? 2u : 0u;
                    guideSlot = lightID;
                }
                else if (ltype == LightType::Directional)
                {
                    lightDir = normalize(light.dirW);
                    emitKind = 3u;
                }
                else if (ltype == LightType::Distant)
                {
                    cosSubtendedAngle = light.cosSubtendedAngle;
                    lightTrans = light.transMat;
                    emitKind = 4u;
                }
                else if (ltype == LightType::Rect || ltype == LightType::Disc || ltype == LightType::Sphere)
                {
                    float2 uSurf = sampleNext2D(data.sg);
                    float3 pObj = 0.f;
                    if (ltype == LightType::Rect)
                    {
                        pObj = float3(uSurf.x * 2.f - 1.f, uSurf.y * 2.f - 1.f, 0.f);
                        lightDir = normalize(mul(light.transMatIT, float4(0.f, 0.f, 1.f, 0.f)).xyz);
                        guideSlot = lightID;
                    }
                    else if (ltype == LightType::Disc)
                    {
                        pObj = float3(sample_disk(uSurf), 0.f);
                        lightDir = normalize(mul(light.transMatIT, float4(0.f, 0.f, 1.f, 0.f)).xyz);
                        guideSlot = lightID;
                    }
                    else
                    {
                        pObj = sample_sphere(uSurf);
                        lightDir = normalize(mul(light.transMatIT, float4(pObj, 0.f)).xyz);
                    }
                    lightPos = mul(light.transMat, float4(pObj, 1.f)).xyz;
                    lightArea = max(1e-6f, light.surfaceArea);
                    emitKind = 1u;
                    surfaceEmitter = true;
                }
                else return;
            }
        }
        else
        {
            LightCollection collection = gScene.lightCollection;
            uint photonCount = gNumPhotonsPerEmissive[lightID];
            if (photonCount == 0u) return;
            emitterPhotonQuota = photonCount;
            EmissiveTriangle triangle = collection.getTriangle(lightID);
            float3 barycentrics = sample_triangle(sampleNext2D(data.sg));
            lightPos = triangle.getPosition(barycentrics);
            lightDir = triangle.normal;
            lightArea = max(1e-8f, triangle.area);
            lightIntensity = gScene.materials.evalEmissive(triangle.materialID, triangle.getTexCoord(barycentrics)) * gEmissiveScale;
            emitKind = 1u;
            surfaceEmitter = true;
            if (gGuideEmissiveBase != ~0u) guideSlot = gGuideEmissiveBase + lightID;
        }

#if HRENDER_SURFACE_BOUNDARY == 7
        // Pilot paths only populate the sampling histogram. Emitters
        // without a guide slot cannot contribute to that distribution.
        if (gGuidePhase == 1u && guideSlot == ~0u) return;
#endif
        const bool useEmissionStrata = (HRENDER_REFERENCE_ALIGNMENT & 1) == 0 && gStratifiedEmission != 0u && analytic &&
            gPhotonsPerAnalytic > 1u && (emitKind == 0u || (emitKind == 2u && penumbraAngle == 0.f) || emitKind == 3u);
        float3 random;
#if HRENDER_PATH_SEQUENCE == 1
        if (useEmissionStrata)
        {
            SampleGenerator emission = SampleGenerator(launchIndex, seed + gFrameCount);
            random = sampleNext3D(emission);
            data.sg.skip(); data.sg.skip(); data.sg.skip();
        }
        else
#endif
            random = sampleNext3D(data.sg);
        if (useEmissionStrata)
        {
            uint logical = ((launchIndex.y / 16u) * (launchDim.x / 16u) + launchIndex.x / 16u) * 256u
                         + (launchIndex.y % 16u) * 16u + launchIndex.x % 16u;
            random.xy = stratifyEmission(logical % gPhotonsPerAnalytic, gPhotonsPerAnalytic, random.xy);
        }

        float guideDensity = 1.f;
#if HRENDER_SURFACE_BOUNDARY == 7
        uint2 guideCell = min(uint2(random.xy * 64.f), uint2(63u));
        guideBin = guideCell.y * 64u + guideCell.x;
        if (guideSlot != ~0u && gGuidePhase == 2u)
            random.xy = nearGuideSample(random.xy, guideSlot, guideDensity);
#endif

        float3 direction = float3(0.f, -1.f, 0.f);
        float directionPdf = 1.f;
        float beamSpatialRadius = 0.f;
        float areaRatio = 1.f;
        float beamSolidAngle = 0.f;

        if (emitKind == 0u)
        {
            direction = toWorld(lightDir, sample_sphere(random.xy));
            directionPdf = M_1_4PI;
            lightFlux = lightIntensity / (float(emitterPhotonQuota) * directionPdf * guideDensity);
            beamSolidAngle = 1.f / (float(emitterPhotonQuota) * directionPdf * guideDensity);
        }
        else if (emitKind == 2u)
        {
            float cosine = cos(openingAngle);
            float3 localDir = sample_cone(random.xy, cosine);
            direction = toWorld(lightDir, localDir);
            directionPdf = 1.f / max(1e-20f, M_2PI * (1.f - cosine));
            float spotFalloff = 1.f;
            if (penumbraAngle > 0.f)
            {
                float theta = acos(clamp(localDir.z, -1.f, 1.f));
                spotFalloff = smoothstep(0.f, penumbraAngle, openingAngle - theta);
            }
            lightFlux = (lightIntensity * spotFalloff) / (float(emitterPhotonQuota) * directionPdf * guideDensity);
            beamSolidAngle = 1.f / (float(emitterPhotonQuota) * directionPdf * guideDensity);
        }
        else if (emitKind == 1u)
        {
            direction = toWorld(lightDir, sample_cosine_hemisphere_polar(random.xy, directionPdf));
            lightFlux = lightIntensity * (lightArea * abs(dot(lightDir, direction))) / (float(emitterPhotonQuota) * max(1e-20f, directionPdf) * guideDensity);
            beamSpatialRadius = sqrt(lightArea / (M_PI * float(emitterPhotonQuota)));
            beamSolidAngle = 1.f / (float(emitterPhotonQuota) * max(1e-20f, directionPdf) * guideDensity);
        }
        else if (emitKind == 3u)
        {
            direction = lightDir;
            float targetR = max(0.05f, gTargetSphere.w);
            // Uniform distance from the world anchor axis, instead of uniform disk area.
            // r=R*u, phi=2pi*v.  dA/du/dv=2pi*R^2*u.  Relative area is 2*u.
            float2 diskU = random.xy;
            areaRatio = 2.f * diskU.x;
            float2 d2 = sample_disk(float2(diskU.x * diskU.x, diskU.y)) * targetR;
            float3 uAxis = normalize(cross(direction, abs(direction.z) < 0.9f ? float3(0, 0, 1) : float3(0, 1, 0)));
            float3 vAxis = cross(direction, uAxis);
            lightPos = gTargetSphere.xyz + uAxis * d2.x + vAxis * d2.y - direction * gParallelStandoff;
            float diskArea = M_PI * targetR * targetR;
            lightFlux = lightIntensity * (diskArea / float(emitterPhotonQuota));
            beamSpatialRadius = targetR / sqrt(float(emitterPhotonQuota));
            beamSolidAngle = 0.f;
        }
        else if (emitKind == 4u)
        {
            float3 localDir = sample_cone(random.xy, cosSubtendedAngle);
            direction = -normalize(mul((float3x3)lightTrans, localDir));
            float targetR = max(0.05f, gTargetSphere.w);
            // Uniform distance from the world anchor axis, instead of uniform disk area.
            // r=R*u, phi=2pi*v.  dA/du/dv=2pi*R^2*u.  Relative area is 2*u.
            float2 diskU = sampleNext2D(data.sg);
            areaRatio = 2.f * diskU.x;
            float2 d2 = sample_disk(float2(diskU.x * diskU.x, diskU.y)) * targetR;
            float3 uAxis = normalize(cross(direction, abs(direction.z) < 0.9f ? float3(0, 0, 1) : float3(0, 1, 0)));
            float3 vAxis = cross(direction, uAxis);
            lightPos = gTargetSphere.xyz + uAxis * d2.x + vAxis * d2.y - direction * gParallelStandoff;
            float diskArea = M_PI * targetR * targetR;
            float solidAngle = max(1e-20f, M_2PI * (1.f - cosSubtendedAngle));
            lightFlux = lightIntensity * (diskArea / float(emitterPhotonQuota));
            beamSpatialRadius = targetR / sqrt(float(emitterPhotonQuota));
            beamSolidAngle = solidAngle / float(emitterPhotonQuota);
        }
        else if (emitKind == 5u)
        {
#if HRENDER_USE_ENVMAP_SAMPLER
            EnvMapSample envS;
            if (!gEnvMapSampler.sample(random.xy, envS) || envS.pdf <= 0.f) return;
            direction = -envS.dir;
            float targetR = max(0.05f, gTargetSphere.w);
            // Uniform distance from the world anchor axis, instead of uniform disk area.
            // r=R*u, phi=2pi*v.  dA/du/dv=2pi*R^2*u.  Relative area is 2*u.
            float2 diskU = sampleNext2D(data.sg);
            areaRatio = 2.f * diskU.x;
            float2 d2 = sample_disk(float2(diskU.x * diskU.x, diskU.y)) * targetR;
            float3 uAxis = normalize(cross(direction, abs(direction.z) < 0.9f ? float3(0, 0, 1) : float3(0, 1, 0)));
            float3 vAxis = cross(direction, uAxis);
            lightPos = gTargetSphere.xyz + uAxis * d2.x + vAxis * d2.y - direction * gParallelStandoff;
            float diskArea = M_PI * targetR * targetR;
            lightFlux = envS.Le * diskArea / (float(emitterPhotonQuota) * envS.pdf);
            beamSpatialRadius = targetR / sqrt(float(emitterPhotonQuota));
            beamSolidAngle = 1.f / (float(emitterPhotonQuota) * envS.pdf);
#else
            return;
#endif
        }

        // Preserve the original source ratio and directional PDF. A parallel
        // caustic beam's spatial area scales with the same Jacobian as its flux.
        lightFlux *= areaRatio;
        beamSpatialRadius *= sqrt(areaRatio);
        if (!all(isfinite(lightFlux)) || all(lightFlux <= 0.f)) { countEvent(6); return; }
        if (surfaceEmitter)
        {
            ray.Origin = computeRayOrigin(lightPos, dot(direction, lightDir) >= 0.f ? lightDir : -lightDir);
            initialTMin = 1e-4f;
        }
        else if (emitKind >= 3u)
        {
            ray.Origin = lightPos;
            initialTMin = 1e-3f;
        }
        else
        {
            ray.Origin = lightPos + 0.01f * direction;
            initialTMin = 0.01f;
        }
        ray.Direction = direction;
#if HRENDER_CAUSTIC_FOOTPRINT
        if (gGuidePhase == 2u && gEnableCaustic)
        {
            if (beamSpatialRadius > 0.f && beamSolidAngle > 0.f)
                beam = emittedAreaBeam(direction, beamSpatialRadius, beamSolidAngle);
            else if (beamSpatialRadius > 0.f)
                beam = emittedParallelBeam(direction, beamSpatialRadius);
            else
            {
                beam = emittedBeam(direction, beamSolidAngle);
                beam.originU = initialTMin * beam.directionU;
                beam.originV = initialTMin * beam.directionV;
            }
        }
#endif
#else
        float inversePdf = gAnalyticInvPdf;
        float3 lightPos = float3(0.f);
        float3 lightDir = float3(0,1,0);
        float3 lightIntensity = float3(0.f);
        float lightArea = 1.f;
        float openingAngle = M_PI;
        float penumbraAngle = 0.f;
        uint kind = 0;
        if (analytic)
        {
            if (lightID >= gScene.getLightCount()) return;
            LightData light = gScene.getLight(lightID);
            if (light.type != uint(LightType::Point)) return;
            lightPos = light.posW;
            lightDir = light.dirW;
            lightIntensity = light.intensity;
            openingAngle = light.openingAngle;
            penumbraAngle = light.penumbraAngle;
            kind = openingAngle < M_PI * 0.5f ? 2u : 0u;
            guideSlot = lightID;
        }
        else
        {
            LightCollection collection = gScene.lightCollection;
            uint photonCount = gNumPhotonsPerEmissive[lightID];
            if (photonCount == 0) return;
            inversePdf = 1.f / float(photonCount);
            EmissiveTriangle triangle = collection.getTriangle(lightID);
            float3 barycentrics = sample_triangle(sampleNext2D(data.sg));
            lightPos = triangle.getPosition(barycentrics);
            lightDir = triangle.normal;
            lightArea = triangle.area;
            lightIntensity = gScene.materials.evalEmissive(triangle.materialID, triangle.getTexCoord(barycentrics)) * gEmissiveScale;
            kind = 1;
        }
        // E 直接使用同一高维点集的发射维度，不能再套入相关的二维格编号。
        const bool useEmissionStrata=(HRENDER_REFERENCE_ALIGNMENT&1)==0 && gStratifiedEmission != 0u && analytic &&
            gPhotonsPerAnalytic > 1u && (kind == 0u || penumbraAngle == 0.f);
        float3 random;
#if HRENDER_PATH_SEQUENCE == 1
        if(useEmissionStrata)
        {
            // 分层编号已由调度布局决定，不能再用相关的 Sobol 坐标作层内抖动。
            // 保留原发射点集，只对后续路径使用低差异序列；维度仍推进三次。
            SampleGenerator emission=SampleGenerator(launchIndex,seed+gFrameCount);
            random=sampleNext3D(emission);
            data.sg.skip();data.sg.skip();data.sg.skip();
        }
        else
#endif
            random=sampleNext3D(data.sg);
        if (useEmissionStrata)
        {
            // Inverse of createLightSamples()'s 16x16 tile mapping. Analytic sources
            // occupy equal contiguous logical quotas even when scene light IDs skip.
            uint logical = ((launchIndex.y / 16u) * (launchDim.x / 16u) + launchIndex.x / 16u) * 256u
                         + (launchIndex.y % 16u) * 16u + launchIndex.x % 16u;
            random.xy = stratifyEmission(logical % gPhotonsPerAnalytic, gPhotonsPerAnalytic, random.xy);
        }
        float guideDensity=1.f;
#if HRENDER_SURFACE_BOUNDARY == 7
        uint2 guideCell=min(uint2(random.xy*64.f),uint2(63u));
        guideBin=guideCell.y*64u+guideCell.x;
        if(analytic && gGuidePhase==2u) random.xy=nearGuideSample(random.xy,lightID,guideDensity);
#endif
        float directionPdf = 0.f;
        float3 direction;
        if (kind == 0)
        {
            direction = sample_sphere(random.xy);
            directionPdf = M_1_4PI;
        }
        else if (kind == 1) direction = sample_cosine_hemisphere_polar(random.xy, directionPdf);
        else
        {
            float cosine = cos(openingAngle - penumbraAngle * random.z);
            direction = sample_cone(random.xy, cosine);
            directionPdf = 1.f / max(1e-20f, M_2PI * (1.f - cosine));
        }
        direction = toWorld(lightDir, direction);
        lightFlux = lightIntensity * inversePdf;
        if (!analytic) lightFlux *= abs(dot(lightDir, direction)) * lightArea;
#if HRENDER_SURFACE_FLUX
        // 解析光源每个包只除本光源的实际配额，不把调度中的空线程算成发射光子。
        if (analytic) lightFlux = lightIntensity / (float(gPhotonsPerAnalytic) * directionPdf);
        else lightFlux /= directionPdf;
#else
        lightFlux /= analytic ? float(launchDim.x * launchDim.y) * directionPdf : directionPdf;
#endif
        lightFlux/=guideDensity;
        if (!all(isfinite(lightFlux))) { countEvent(6); return; }
        ray.Origin = lightPos + 0.01f * direction;
        ray.Direction = direction;
#if HRENDER_CAUSTIC_FOOTPRINT
        beam=emittedBeam(direction,analytic && gGuidePhase==2u && gEnableCaustic ?
            1.f/(float(gPhotonsPerAnalytic)*directionPdf*guideDensity) : 0.f);
        beam.originU=.01f*beam.directionU;
        beam.originV=.01f*beam.directionV;
#endif
#if HRENDER_STRUCTURED_CAUSTICS
        if(analytic && lightID==gStructuredLightID && kind==2u)
        {
            uint2 cell=min(uint2(random.xy*float(gStructuredResolution)),uint2(gStructuredResolution-1u));
            meshCell=gStructuredCells[cell.y*gStructuredResolution+cell.x];
        }
#endif
#endif
    }
    ray.TMin = initialTMin;
    ray.TMax = HRENDER_GENERAL_PBR ? 1e6f : 1000.f;
    bool wasSpecular = false;
#if HRENDER_STRUCTURED_CAUSTICS
    bool firstTransmission=false;
#endif
#if HRENDER_PHOTON_DIAGNOSTICS
    bool specularAfterDiffuse=false;
#endif
    [loop]
    for (uint bounce = startBounce; bounce < gMaxRecursion && !data.terminated; ++bounce)
    {
#if HRENDER_PHOTON_PATH_STATS
        data.pathStatBounce = bounce;
#endif
        float3 photonFlux = lightFlux * data.thp;
#if HRENDER_QUARTER_DIFFUSE_TAIL || HRENDER_PHOTON_TAIL_POLICY
        photonFlux *= tailWeight;
#endif
#if HRENDER_SCATTER_SAMPLING
#if HRENDER_SCATTER_SAMPLING == 3
        data.scatterBounce=diffuseEvents;
#else
        data.scatterBounce=bounce;
#endif
#endif
#if HRENDER_CAUSTIC_FOOTPRINT
        data.beamEta=0.f;
#endif
#if HRENDER_GENERAL_PBR
        data.skippedFalseHit = false;
#if HRENDER_RECEIVER_CONNECTION
        data.receiverFlux=photonFlux;
        data.receiverDepth=(gGuidePhase==2u && bounce+1u<gMaxRecursion && gEnableGlobal && !gSkipPhotonDeposits) ? bounce+1u : 0u;
#endif
#endif
#if HRENDER_PHOTON_PREFIX_DEPTH
        bool reusedPrefix = false;
        data.photonPrefixSlot = kEmptyPrefix;
        if (analytic && (HRENDER_GENERAL_PBR ? rejectedHits == 0u : true) && prefixBase != kEmptyPrefix && bounce < HRENDER_PHOTON_PREFIX_DEPTH)
        {
            uint slot = prefixBase + bounce;
            if (gPhotonPrefixReady)
            {
                PhotonPrefixHit cached = gPhotonPrefixHits[slot];
                // 发射和 BSDF 仍在本帧求值。只在原点和方向逐位一致时复用几何命中。
                reusedPrefix = cached.geometry.x != kEmptyPrefix && all(asuint(cached.origin) == asuint(ray.Origin)) &&
                    all(asuint(cached.direction) == asuint(ray.Direction));
                if (reusedPrefix)
                {
                    if (cached.geometry.x == kMissPrefix) terminateMiss(data);
                    else
                    {
                        BuiltInTriangleIntersectionAttributes attributes = {cached.barycentrics};
                        RayDesc hitRay = ray;
                        hitRay.TMax = cached.distance;
                        HitObject hit = HitObject::MakeHit(gScene.rtAccel, cached.geometry.x, cached.geometry.y,
                            cached.geometry.z, cached.geometry.w, 0u, rayTypeCount, hitRay, attributes);
                        HitObject::Invoke(gScene.rtAccel, hit, data);
                    }
                }
            }
            if (!reusedPrefix) data.photonPrefixSlot = slot;
            countPhotonPrefix(slot, bounce, reusedPrefix);
        }
        if (!reusedPrefix)
        {
#endif
#if HRENDER_PHOTON_PATH_STATS
        uint segmentType = diffuseEvents == 0u ? 1u : 2u;
#if HRENDER_SURFACE_BOUNDARY == 7
        if (gGuidePhase == 1u) segmentType = 0u;
#endif
        countPathEvent(bounce, segmentType);
#endif
#if HRENDER_INLINE_PHOTON_TRACE
        float hitT;
        HitInfo hit = traceSceneRay<1>(Ray(ray.Origin, ray.Direction, ray.TMin, ray.TMax), hitT, RAY_FLAG_NONE, 0xffu, false);
        if (hit.isValid())
        {
            TriangleHit triangle = hit.getTriangleHit();
            BuiltInTriangleIntersectionAttributes attributes = {triangle.barycentrics};
            shadePhotonHit(data, triangle.instanceID, triangle.primitiveIndex, attributes, ray.Direction, hitT);
        }
        else terminateMiss(data);
#elif HRENDER_PHOTON_SER
        HitObject hit = HitObject::TraceRay(gScene.rtAccel, 0, 0xff, 0, rayTypeCount, 0, ray, data);
        ReorderThread(hit, uint(diffuseEvents != 0u), 1u);
        HitObject::Invoke(gScene.rtAccel, hit, data);
#else
        TraceRay(gScene.rtAccel, 0, 0xff, 0, rayTypeCount, 0, ray, data);
#endif
#if HRENDER_PHOTON_PREFIX_DEPTH
        }
#endif
#if HRENDER_GENERAL_PBR
        if (data.skippedFalseHit)
        {
#if HRENDER_CAUSTIC_FOOTPRINT
            if (beam.active)
            {
                float dFalse = length(data.origin - ray.Origin);
                beam.originU += dFalse * beam.directionU;
                beam.originV += dFalse * beam.directionV;
            }
#endif
            if (++rejectedHits > 8u) break;
            ray.Origin = data.origin;
            ray.Direction = data.direction;
            ray.TMin = 0.f;
            --bounce;
            continue;
        }
#endif
#if HRENDER_PHOTON_DIAGNOSTICS
        bool lostArrival = data.terminated && data.rejectedDiffuseReceiver;
#if HRENDER_INDEPENDENT_DEPOSIT
        lostArrival = lostArrival && !data.independentArrival;
#endif
        if (lostArrival) recordDiagnostic(wasSpecular ? 7u : 6u,photonFlux,
            launchIndex.y*launchDim.x+launchIndex.x,bounce);
#endif
#if HRENDER_INDEPENDENT_DEPOSIT
        if (data.terminated && !data.independentArrival) break;
#else
        if (data.terminated) break;
#endif
        bool diffuse = data.diffuseHit;
#if HRENDER_STRUCTURED_CAUSTICS
        if(bounce==0u) firstTransmission=!diffuse && data.beamEta>0.f && data.beamInstance==meshCell.y;
#endif
#if HRENDER_CAUSTIC_FOOTPRINT
        if(beam.active)
        {
            intersectBeam(beam,ray.Direction,length(data.origin-ray.Origin),data.normal);
            if(!diffuse && beam.active)
            {
                if(data.beamEta==0.f) beam.active=false;
                else scatterBeam(beam,GeometryInstanceID(data.beamInstance),data.beamPrimitive,
                    float2(f16tof32(data.beamBary&0xffffu),f16tof32(data.beamBary>>16u)),
                    ray.Direction,data.direction,abs(data.beamEta),data.beamEta>0.f);
            }
        }
#endif
        if (diffuse) ++diffuseEvents;
#if HRENDER_SURFACE_BOUNDARY == 7
        if(gGuidePhase==1u && diffuse)
        {
#if HRENDER_GENERAL_PBR
            if (guideSlot != ~0u)
                InterlockedAdd(gGuideHistogram[guideSlot*8192u+(wasSpecular?0u:4096u)+guideBin],1u);
#elif HRENDER_CAUSTIC_FOOTPRINT
            // 本帧先导统计场景内的真实接收面。相机平移或转头不能重排整批光源路径。
            if(analytic)
                InterlockedAdd(gGuideHistogram[lightID*8192u+(wasSpecular?0u:4096u)+guideBin],1u);
#else
            if(analytic && nearGuideTarget(data.origin,data.normal,data.diffuseHit-1u))
                InterlockedAdd(gGuideHistogram[lightID*8192u+(wasSpecular?0u:4096u)+guideBin],1u);
#endif
            break; // 先导批只建立提议分布，不沉积、不参与最终光照估计。
        }
#endif
#if HRENDER_PHOTON_DIAGNOSTICS
        if(!diffuse && diffuseEvents!=0u) specularAfterDiffuse=true;
        if (diffuse) recordDiagnostic(wasSpecular ? 2u : (bounce==0u ? 0u : 1u),photonFlux,
            launchIndex.y*launchDim.x+launchIndex.x,bounce);
        if(diffuse && !wasSpecular && bounce!=0u)
            recordDiagnostic(specularAfterDiffuse?9u:8u,photonFlux,launchIndex.y*launchDim.x+launchIndex.x,bounce);
#endif
#if HRENDER_PHOTON_PATH_STATS
        if (diffuse) recordPathArrival(bounce, wasSpecular ? 1u : bounce == 0u ? 0u : 2u, photonFlux);
#endif
#if HRENDER_RETENTION_ONE
        // 必定沉积时只推进维度，省去没有用途的随机点计算。
        data.sg.skip();
        float roulette=0.f;
#else
        float roulette = sampleNext1D(data.sg);
#endif
        if (!gSkipPhotonDeposits && diffuse && (roulette <= gGlobalRejection || wasSpecular))
        {
            countEvent(1);
            countEvent(wasSpecular ? 2u : 3u);
            bool globalSelected = true;
#if HRENDER_GLOBAL_COMPONENT == 1
            globalSelected = bounce == 0u;
#elif HRENDER_GLOBAL_COMPONENT == 2
            globalSelected = bounce != 0u;
#endif
            bool storedTerminalBeam = false;
#if HRENDER_WORLD_FOOTPRINT
            uint sourceSamples = analytic ? gPhotonsPerAnalytic : gMeshEmissionCount;
#endif
#if HRENDER_DEFER_TERMINAL_CAUSTIC
            if (wasSpecular && gEnableCaustic)
                storedTerminalBeam = depositWorldBeam(data, beam, photonFlux, sourceSamples) >= 1.f;
#endif
            bool storedPlanarGlobal = false;
#if HRENDER_RECORD_GLOBAL_DEPOSITS
            // 保留投影及表面匹配之前的真实入射光子，诊断不会消费额外随机数。
            if (!wasSpecular && gEnableGlobal && globalSelected && data.diffuseHit - 1u == gGlobalReplayInstance)
            {
                uint slot;
                gGlobalReplayCount.InterlockedAdd(0u, 1u, slot);
                if (slot < gGlobalReplayCapacity)
                    gGlobalReplayRecords[slot] = {data.origin, data.beamPrimitive, data.normal, bounce, photonFlux / gGlobalRejection, 0u};
            }
#endif
#if HRENDER_PLANAR_GLOBAL
            if (!wasSpecular && gEnableGlobal && globalSelected)
                storedPlanarGlobal = depositPlanarGlobal(data.diffuseHit - 1u, data.beamPrimitive, data.origin, data.normal,
                    photonFlux / gGlobalRejection);
#endif
#if HRENDER_PURE_SCREEN_GI
            if (!wasSpecular && gEnableGlobal && globalSelected)
            {
                depositPureScreenGI(hasReceiverSample!=0u,dot(data.origin-ray.Origin,data.origin-ray.Origin),data.diffuseHit - 1u, data.origin, data.normal, -ray.Direction, photonFlux / gGlobalRejection,
                    gGiDim, gPureGiSceneCenter, viewProjMat);
                storedPlanarGlobal = true;
            }
#endif
            if (!storedTerminalBeam && !storedPlanarGlobal && ((wasSpecular && gEnableCaustic) || (!wasSpecular && gEnableGlobal && globalSelected)))
            {
                if (!wasSpecular) photonFlux /= gGlobalRejection;
                // V3让全部Global使用表面支持；首跳D不再和焦散共用稀疏窄核。
                // 旧版本仍按原来的首跳/后续划分，焦散路径与能量分类不变。
                bool broadGlobal=!wasSpecular && (bounce!=0u || HRENDER_SURFACE_BOUNDARY==7);
#if HRENDER_SURFACE_BOUNDARY>=3
                // 独立的接收表示估计同一束本帧通量。最终每个终点只读取一种表示，
                // 不把主图和补充图的两份估计相加，亦不以最终颜色决定沉积。
                accumulateChart(data.origin,data.normal,data.diffuseHit-1u,photonFlux,broadGlobal,bounce==0u);
#endif
                float3 depositPosition = data.origin;
#if HRENDER_GAME_SURFACE
                depositPosition = data.origin;
#endif
                float4 projected = mul(viewProjMat, float4(depositPosition, 1.f));
#if HRENDER_WORLD_FOOTPRINT
                // 仅替代 L-T-D 主表面的这一份焦散。Global、图表、反射和多次镜面路径仍沉积。
#if HRENDER_DEFER_TERMINAL_CAUSTIC
                float primaryBeamWeight = 0.f; // 包容量不足才在这里执行点光子回退。
#elif HRENDER_STRUCTURED_CAUSTICS
                bool meshReplaces=wasSpecular && bounce==1u && firstTransmission && meshCell.x==data.diffuseHit;
                float primaryBeamWeight=meshReplaces?1.f:(wasSpecular?depositWorldBeam(data,beam,photonFlux,sourceSamples):0.f);
#else
                float primaryBeamWeight=wasSpecular?depositWorldBeam(data,beam,photonFlux,sourceSamples):0.f;
#endif
#endif
                if (!all(isfinite(projected)) || projected.w <= 0.f)
                { countEvent(5); }
                else
                {
                    float3 ndc = projected.xyz / projected.w;
                    float2 coord = ndc.xy * float2(0.5f, -0.5f) + 0.5f;
#if HRENDER_CAUSTIC_FOOTPRINT && !HRENDER_WORLD_FOOTPRINT
                    // 光束中心被相机遮挡或略在屏外时，其截面仍可能覆盖可见接收面。
                    // 绘制阶段逐像素验证真实表面，中心可见性仅用于窄束的点沉积回退。
                    float primaryBeamWeight=0.f;
                    float2 beamPixel=coord*float2(screenDim);
                    if(wasSpecular && ndc.z>=0.f && ndc.z<=1.f && all(beamPixel>=-24.f) &&
                        all(beamPixel<float2(screenDim)+24.f))
                        primaryBeamWeight=depositBeam(beamPixel,projected,data,beam,photonFlux);
#endif
                    if (any(coord < 0.f) || any(coord >= 1.f) || ndc.z < 0.f || ndc.z > 1.f)
                    { countEvent(5); }
                    else
                    {
                        uint2 pixel = uint2(coord * float2(screenDim));
                        uint layer = 0u;
                        bool accepted = abs(ndc.z - gDiffuseDepth[pixel].w) <= gDepthTolerance;
#if HRENDER_SURFACE_BOUNDARY >= 2
                        uint arrivalInstance=data.diffuseHit-1u;
                        accepted=boundaryPrimaryFast(data.origin,data.normal,arrivalInstance,0.f,int2(pixel),screenDim,
                            gBoundaryPrimaryTiles,gDiffuseDepth,gReceiverNormal,gReceiverSurface);
#elif HRENDER_SURFACE_BOUNDARY
                        accepted=boundaryPrimary(data.origin,data.normal,data.diffuseHit-1u,
                            gReceiverNormal[pixel].w,int2(pixel),gDiffuseDepth,gReceiverNormal,gReceiverSurface);
#endif
#if HRENDER_SURFACE_BOUNDARY >= 2
                        uint boundaryCell=0xffffffffu;
                        if(!accepted)
                        {
                            boundaryCell = boundaryDepositCell(pixel, data.origin, data.normal, arrivalInstance);
                            accepted = boundaryCell != ~0u;
                        }
#endif
#if HRENDER_GAME_SURFACE
                        float4 n = gReceiverNormal[pixel];
                        accepted = n.w > 0.f && abs(ndc.z - gDiffuseDepth[pixel].w) <= 4.f * gDepthTolerance &&
                            gameSameSurface(gDiffuseDepth[pixel].xyz, n.xyz, gReceiverSurface[pixel].x,
                                            data.origin, data.normal, data.instanceID, n.w, 1.5f);
#if HRENDER_GAME_SURFACE >= 3
                        if (!accepted)
                        {
                            GameReceiver r = gameSecondaryReceiver(pixel, screenDim, gReceiverOwners,
                                gSecondaryPosition, gTerminalNormal, gTerminalSurface);
                            accepted = r.valid && gameSameSurface(r.position, r.normal, r.instanceID,
                                data.origin, data.normal, data.instanceID, r.footprint, 1.5f);
                            if (accepted) layer = 1u;
                        }
#endif
#if HRENDER_GAME_SURFACE >= 4
                        if (!accepted)
                        {
                            uint slot = gRareOwners[pixel];
                            if (slot != 0xffffffffu)
                            {
                                GameSparseReceiver r = gRareReceivers[slot];
                                accepted = gameSameSurface(r.position, r.normal, r.instanceID,
                                    data.origin, data.normal, data.instanceID, r.footprint, 1.5f);
                                if (accepted) layer = 2u;
                            }
                        }
#endif
                        if (!accepted) countEvent(10);
#endif
                        if (accepted)
                        {
#if HRENDER_SURFACE_FLUX
                            // 包已经代表入射通量；到达位置的密度已包含接收几何的 cosine。
                            float3 contribution = photonFlux;
#else
                            float3 contribution = photonFlux * 100.f * abs(dot(ray.Direction, data.normal));
#endif
                            if (all(isfinite(contribution)) && all(contribution >= 0.f))
                            {
#if HRENDER_SURFACE_BOUNDARY >= 2
                                if(boundaryCell!=0xffffffffu) accumulateBoundary(boundaryCell,contribution,broadGlobal);
                                else
#endif
#if HRENDER_CAUSTIC_FOOTPRINT
                                if (wasSpecular && layer==0u)
                                {
                                    if(primaryBeamWeight<1.f) depositPrimaryCaustic(coord*float2(screenDim),pixel,
                                        data.origin,data.normal,data.diffuseHit-1u,contribution*(1.f-primaryBeamWeight));
                                }
                                else
#endif
                                accumulatePhoton(pixel, contribution, layer, broadGlobal);
#if HRENDER_PHOTON_DIAGNOSTICS
                                recordDiagnostic(wasSpecular ? 5u : (bounce==0u ? 3u : 4u),contribution,
                                    launchIndex.y*launchDim.x+launchIndex.x,bounce);
#endif
                                countEvent(4);
                                if (layer == 1u) countEvent(11);
                                if (layer == 2u) countEvent(12);
                            }
                            else countEvent(6);
                        }
                        else countEvent(7);
                    }
                }
            }
        }
#if HRENDER_CAUSTIC_FOOTPRINT
        if (diffuse) beam.active=false;
#endif
#if HRENDER_RECEIVER_CONNECTION
        hasReceiverSample=uint(data.receiverDepth!=0u);
#endif
        if (data.terminated) break; // A valid arrival can outlive an invalid next-direction sample.
#if HRENDER_QUARTER_DIFFUSE_TAIL
        if (diffuse && diffuseEvents == 1u)
        {
            // The first diffuse deposit is already written. Select its tail
            // independently without shifting BSDF or roulette dimensions.
            if ((nearGuideHash(seed ^ 0x3c79ac49u) & 3u) != 0u) break;
            tailWeight = 4.f; // Correct later deposits without changing their base roulette.
        }
#endif
        float survival = min(1.f, max(0.f, luminance(data.thp)));
        // Keep the light-to-first-diffuse caustic prefix unchanged. Only the
        // continuation after a diffuse event uses the alternative RR policy.
        if (gRouletteMode == 4u && diffuseEvents != 0u)
            survival=saturate(length(data.thp));
        else if (gRouletteMode != 0u && diffuseEvents != 0u)
            survival = diffuseEvents < gRouletteMode ? 1.f : saturate(max(data.thp.x, max(data.thp.y, data.thp.z)));
#if HRENDER_PATH_SEQUENCE
        // p=0/1 的终止事件同样不需要随机值，后续维度保持完全一致。
        float termination=0.f;
        if(survival>0.f && survival<1.f) termination=sampleNext1D(data.sg);
        else data.sg.skip();
        if(termination<1.f-survival || survival<=0.f) break;
#else
        if (sampleNext1D(data.sg) < 1.f - survival || survival <= 0.f) break;
#endif
        data.thp /= survival;
#if HRENDER_PHOTON_TAIL_POLICY || HRENDER_PHOTON_PATH_STATS
        if (diffuse && diffuseEvents == 1u && bounce + 1u < gMaxRecursion)
        {
#if HRENDER_PHOTON_PATH_STATS
            countPathEvent(bounce, 7u);
#endif
#if HRENDER_PHOTON_TAIL_POLICY
            float probability = gPhotonTailRetention;
#if HRENDER_PHOTON_TAIL_POLICY == 2
            uint samples = gTailReceiverDemand[data.diffuseHit - 1u];
            float demand = saturate(4.f * sqrt(float(samples) / float(gTailDemandSamples)));
            float throughput = saturate(max(data.thp.x, max(data.thp.y, data.thp.z)));
            // Remaining depth bounds the cost of continuing short-budget paths.
            float cost = min(1.f, float(gMaxRecursion - bounce - 1u) / 8.f);
            float importance = saturate(sqrt(throughput * lerp(.2f, 1.f, demand) / cost));
            probability = clamp(probability + .5f * (importance - .5f), .125f, 1.f);
#endif
            // Use a separate draw and keep the original BSDF and roulette stream unchanged.
            uint scramble = pathSequenceHash(gPathShift ^ 0xb9f51763u);
            float draw = float(pathSequenceHash(data.sg.ordinal ^ scramble) >> 8u) * (1.f / 16777216.f);
            if (draw >= probability) break;
            tailWeight = 1.f / probability;
#endif
#if HRENDER_PHOTON_PATH_STATS
            countPathEvent(bounce, 8u);
#endif
        }
#endif
        if (bounce == 0) wasSpecular = !diffuse;
        wasSpecular = wasSpecular && !diffuse;
#if HRENDER_GAME_SURFACE || HRENDER_SURFACE_FLUX
        ray.Origin = computeRayOrigin(data.origin, dot(data.direction,data.normal)>=0.f ? data.normal : -data.normal);
#else
        ray.Origin = data.origin;
#endif
        ray.Direction = data.direction;
#if HRENDER_GENERAL_PBR
        ray.TMin = 1e-4f;
#endif
#if HRENDER_COMPACT_PHOTON_TAIL
        // 保留原路径的光通量、随机序列和剩余深度。纯镜面前缀留在首批。
#if HRENDER_SPLIT_AT_FIRST_DIFFUSE
        bool splitHere = diffuse && diffuseEvents == 1u;
#else
        bool splitHere = bounce + 1u == gPhotonSplitDepth;
#endif
        if (gPhotonContinuationPhase == 0u && gGuidePhase != 1u && diffuseEvents != 0u &&
            splitHere && bounce + 1u < gMaxRecursion)
        {
            uint first = 0u;
            uint count = WaveActiveCountBits(true);
            if (WaveIsFirstLane()) gPhotonContinuationCount.InterlockedAdd(0u, count, first);
            uint slot = WaveReadLaneFirst(first) + WavePrefixCountBits(true);
            uint capacity, stride;
            gPhotonContinuations.GetDimensions(capacity, stride);
            if (slot < capacity)
            {
                PhotonContinuation continuation;
                continuation.origin = ray.Origin;
                continuation.direction = ray.Direction;
                continuation.throughput = data.thp;
                continuation.lightFlux = lightFlux;
                continuation.generator = data.sg;
                continuation.diffuseEvents = diffuseEvents;
#if HRENDER_RECEIVER_CONNECTION
                continuation.hasReceiverSample=hasReceiverSample;
#endif
#if HRENDER_SPLIT_AT_FIRST_DIFFUSE
                continuation.nextBounce = bounce + 1u;
#endif
#if HRENDER_PHOTON_TAIL_POLICY
                continuation.tailWeight = tailWeight;
#endif
#if HRENDER_GENERAL_PBR
                continuation.interiorList = data.interiorList;
#endif
                gPhotonContinuations[slot] = continuation;
                return;
            }
        }
#endif
    }
}
