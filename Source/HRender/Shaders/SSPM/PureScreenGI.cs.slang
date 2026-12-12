// SS-LPM projected area and directional photon quadrature.
#define GI_NODES 4u

#include "Utils/Math/MathConstants.slangh"

#ifndef HRENDER_FRESNEL_REFLECTION
#define HRENDER_FRESNEL_REFLECTION 0
#endif

static const uint kGiSheetDim = 64u;
static const uint kGiSheetCells = 4096u;
static const uint kSslpmSheetBoundsBase = 100u;

struct PureGiSheetInfo
{
    float3 normal;
    float planeD;
    float3 tu;
    float originU;
    float3 tv;
    float originV;
    float invCellSize;
    float cellArea;
    float planeTol;
    uint owner;
};

cbuffer PureGiCB
{
    uint2 gScreenDim;
    uint2 gGiDim;
    float4x4 gViewProj;
    float3 gCameraPos;
    float gPixelWorldScale;
    float3 gSceneCenter;
    uint gAtrousStep;
    uint gHasRefl;
};

// Receiver & Terminal inputs
Texture2D<float4> gReceiverPos;
Texture2D<float4> gReceiverNorm;
Texture2D<uint2>  gReceiverSurf;
StructuredBuffer<float> gSslpmLeafArea;

Texture2D<float4> gTerminalPos;
Texture2D<float4> gTerminalNorm;
Texture2D<uint2>  gTerminalSurf;
Texture2D<float4> gCameraPath;
Texture2D<float4> gShadingNorm;
Texture2D<float4> gViewWorld;
Texture2D<float4> gCompactMat;

#if HRENDER_FRESNEL_REFLECTION
Texture2D<float4> gReflPos;
Texture2D<float4> gReflNorm;
Texture2D<uint2>  gReflSurf;
RWTexture2D<float4> gReflIndirectOut;
#endif

// 1/2-res Screen GI buffers/textures
RWTexture2D<float4> gScreenGiPosAreaOut;
RWTexture2D<float4> gScreenGiNormInstOut;
Texture2D<float4>   gScreenGiPosArea;
Texture2D<float4>   gScreenGiNormInst;
ByteAddressBuffer   gScreenGiFluxIn;
ByteAddressBuffer   gScreenGiDirFluxIn;
Texture2D<float4>   gScreenGiIrradIn;
Texture2D<float4>   gScreenGiDirIrradIn;
RWTexture2D<float4> gScreenGiIrradOut;
RWTexture2D<float4> gScreenGiDirIrradOut;

// 64x64 Disoccluded Sheet GI buffers
StructuredBuffer<uint> gSheetControl;
StructuredBuffer<PureGiSheetInfo> gSheets;
ByteAddressBuffer gSheetGiFluxIn;
RWStructuredBuffer<float4> gSheetGiIrradOut;
StructuredBuffer<float4>   gSheetGiIrradIn;

// Full-res terminal GI output
RWTexture2D<float4> gPureIndirectOut;

float pureGiUnorderedFloat(uint value)
{
    return asfloat((value & 0x80000000u) != 0u ? (value ^ 0x80000000u) : ~value);
}

float pureGiLum(float3 c)
{
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

float3 pureGiReadFlux3(ByteAddressBuffer buf, uint cellIdx)
{
    uint3 bits = buf.Load3(cellIdx * 12u);
    float3 v = asfloat(bits);
    return all(isfinite(v)) ? max(0.f, v) : 0.f;
}

// The grid stores irradiance and area in RGBA32. The second field
// stores mean direction and sqrt(sum of squared powers / total power).
struct TravelSum
{
    float3 light;
    float support;
};
void giGather(float w,float4 ir,float4 field,inout float4 fluxArea,inout TravelSum range)
{
    float a=w*ir.w;
    float3 flux=a*ir.rgb;
    fluxArea+=float4(flux,a);
    float energy=pureGiLum(flux);
    range.light+=energy*field.rgb;
    range.support+=energy*field.a*field.a;
}
struct SurfaceLookup
{
    float4 light;
    float3 direction;
};
void giRead(float w,float4 ir,float4 field,inout SurfaceLookup sum)
{
    float a=w*ir.w;
    float3 flux=a*ir.rgb;
    sum.light+=float4(flux,a);
    sum.direction+=field.rgb*pureGiLum(flux);
}

float pureGiPairWeight(float3 posP, float3 nP, uint instFlagP, float cellSideP, uint stepScale, float3 posQ, float3 nQ, uint instFlagQ)
{
    bool folP = (instFlagP & 0x80000000u) != 0u;
    bool folQ = (instFlagQ & 0x80000000u) != 0u;
    uint idP = instFlagP & 0x7FFFFFFFu;
    uint idQ = instFlagQ & 0x7FFFFFFFu;

    if (folP && folQ && idP != 0u && idP == idQ)
    {
        float nd = dot(nP, nQ);
        if (nd <= 0.35f) return 0.f;
        float dLen = distance(posQ, posP);
        float sigmaF = min(max(1.6f * cellSideP * float(stepScale), 0.025f), 0.055f);
        float wDist = exp(-(dLen * dLen) / (2.f * sigmaF * sigmaF));
        return wDist * pow(saturate(nd), 3.f);
    }

    float ndot = dot(nP, nQ);
    if (ndot <= 0.25f) return 0.f;
    // Adjacent facets can support each other at the finest two scales.
    // Keep the tighter angular kernel for nonlocal wavelet taps.
    float n2 = saturate(ndot) * saturate(ndot);
    float n4 = n2 * n2;
    float wNorm = stepScale <= 2u ? n4 : n4 * n4;

    float3 d = posQ - posP;
    float dLen = length(d);
    float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, ndot))));
    float planeErr = max(0.f, max(abs(dot(d, nP)), abs(dot(d, nQ))) - 1.15f * dLen * sinHalf);
    // Intrinsic manifold thickness bound scales sub-linearly with wavelet step, preserving forward-photon contact shadows across object steps
    float sigmaP = clamp(2.0f * cellSideP * sqrt(float(max(1u, stepScale))), 0.005f, 0.026f);
    float wPlane = exp(-(planeErr * planeErr) / (2.f * sigmaP * sigmaP));
    float wInst = (idP == idQ || stepScale <= 2u) ? 1.f : 0.15f;
    return wNorm * wPlane * wInst;
}

[numthreads(8, 8, 1)]
void csInitScreenGiGrid(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gGiDim)) return;

    uint2 basePx = id.xy * 2u;
    bool found = false;
    float3 repPos = 0.f;
    float3 repNorm = float3(0.f, 1.f, 0.f);
    uint repInst = 0u;
    bool repFol = false;
    float repFoot = 0.01f;

    [unroll] for (uint ky = 0u; ky < 2u; ++ky)
    {
        [unroll] for (uint kx = 0u; kx < 2u; ++kx)
        {
            uint2 px = min(basePx + uint2(kx, ky), gScreenDim - 1u);
            float4 n4 = gReceiverNorm[px];
            float leafA = gSslpmLeafArea[px.y * gScreenDim.x + px.x];
            if (!found && n4.w > 0.f && leafA > 1e-16f)
            {
                uint2 s2 = gReceiverSurf[px];
                repPos = gReceiverPos[px].xyz;
                repNorm = normalize(n4.xyz);
                repFoot = n4.w;
                repInst = s2.x;
                repFol = (s2.y & 0x80000000u) != 0u;
                found = true;
            }
        }
    }

    if (!found)
    {
        gScreenGiPosAreaOut[id.xy] = 0.f;
        gScreenGiNormInstOut[id.xy] = 0.f;
        return;
    }

    float areaSum = 0.f;
    float3 posSum = 0.f;
    float3 normSum = 0.f;
    float wCnt = 0.f;
    [unroll] for (uint ky = 0u; ky < 2u; ++ky)
    {
        [unroll] for (uint kx = 0u; kx < 2u; ++kx)
        {
            uint2 px = basePx + uint2(kx, ky);
            if (any(px >= gScreenDim)) continue;
            float4 n4 = gReceiverNorm[px];
            float leafA = gSslpmLeafArea[px.y * gScreenDim.x + px.x];
            if (!(n4.w > 0.f) || !(leafA > 1e-16f)) continue;
            uint2 s2 = gReceiverSurf[px];
            float3 n = normalize(n4.xyz);
            float3 p = gReceiverPos[px].xyz;

            bool accept = false;
            if (repFol && s2.x == repInst)
            {
                accept = distance(p, repPos) <= max(3.0f * repFoot, 0.09f) && dot(n, repNorm) >= 0.30f;
            }
            else
            {
                float ndot = dot(n, repNorm);
                if (ndot >= 0.70f)
                {
                    float3 d = p - repPos;
                    float dLen = length(d);
                    float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, ndot))));
                    accept = abs(dot(d, repNorm)) <= 1.25f * dLen * sinHalf + max(2.5f * repFoot, 0.01f);
                }
            }

            if (accept)
            {
                areaSum += leafA;
                posSum += p;
                normSum += n;
                wCnt += 1.f;
            }
        }
    }

    if (wCnt > 0.f && areaSum > 1e-16f)
    {
        uint packedInst = (repInst + 1u) | (repFol ? 0x80000000u : 0u);
        float3 nAvg = dot(normSum, normSum) > 1e-12f ? normalize(normSum) : repNorm;
        gScreenGiPosAreaOut[id.xy] = float4(posSum / wCnt, areaSum);
        gScreenGiNormInstOut[id.xy] = float4(nAvg, asfloat(packedInst));
    }
    else
    {
        gScreenGiPosAreaOut[id.xy] = 0.f;
        gScreenGiNormInstOut[id.xy] = 0.f;
    }
}

[numthreads(8, 8, 1)]
void csResolveScreenGi(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gGiDim)) return;
    float4 pa = gScreenGiPosArea[id.xy];
    if (!(pa.w > 1e-16f))
    {
        gScreenGiIrradOut[id.xy] = 0.f;
        gScreenGiDirIrradOut[id.xy] = 0.f;
        return;
    }

    float camDist = max(length(pa.xyz - gCameraPos), 0.12f);
    float pxSide = max(gPixelWorldScale, 5e-4f) * camDist;
    float effArea = max(pa.w, max(pxSide * pxSide, 1e-7f));

    uint selfIdx = id.y * gGiDim.x + id.x;
    float3 selfE = pureGiReadFlux3(gScreenGiFluxIn, selfIdx) / effArea;
    if (!all(isfinite(selfE))) selfE = 0.f;



    uint4 data=gScreenGiDirFluxIn.Load4(16u*selfIdx);
    float y=max(pureGiLum(selfE)*effArea,1e-25f);
    float3 wi=pureGiLum(selfE)>0.f ? (asfloat(data.xyz)*(2.f/y)-1.f) : 0.f;
    gScreenGiIrradOut[id.xy]=float4(selfE,effArea);
    gScreenGiDirIrradOut[id.xy]=float4(wi,sqrt(max(0.f,asfloat(data.w)/y)));
}

// Statistical bandwidth choice after six dyadic tent passes.
// An interior tent is 64 cells wide in radius. The central kernel mass
// 1/64^2 bounds the second-moment estimate on a regular plane.
// Area loss narrows the effective footprint at folds and silhouettes.
void adaptiveBandwidth(uint2 id, float4 pa, float4 ni)
{
    const int radius=64;
    float4 center=gScreenGiIrradIn[id];
    float4 cDir=gScreenGiDirIrradIn[id];
    float4 total=0.f;
    TravelSum info={};
    float l2=0.f;
    float shot=0.f;
    [unroll] for (int j=-1;j<=1;j++)
    {
        [unroll] for(int i=-1;i<=1;i++)
        {
            int2 xy=int2(id)+int2(i,j)*radius;
            if (any(xy<0)||any(xy>=int2(gGiDim))) continue;
            float4 ir=gScreenGiIrradIn[xy];
            if (!(ir.a>1e-16f)) continue;
            float4 qa=gScreenGiPosArea[xy];
            float4 ng=gScreenGiNormInst[xy];
            if(asuint(ni.w)!=asuint(ng.w)) continue;
            float edge=pureGiPairWeight(pa.xyz,ni.xyz,asuint(ni.w),sqrt(pa.w),radius,qa.xyz,ng.xyz,asuint(ng.w));
            float w=((i==0)?2.f:1.f)*((j==0)?2.f:1.f)*edge;
            float4 field=gScreenGiDirIrradIn[xy];
            float y=pureGiLum(ir.rgb);
            giGather(w,ir,field,total,info);
            l2+=w*ir.a*y*y;
            shot+=w*y*(field.a*field.a)*(1.f/4096.f);
        }
    }
    if(total.a>1e-16f)
    {
        float mean=pureGiLum(total.rgb)/total.a;
        float signal=max(0.f,(l2-shot)/total.a-mean*mean);
        float variance=max(shot/total.a,pureGiLum(center.rgb)*cDir.a*cDir.a/(4096.f*center.a));
        float retain=signal/max(signal+variance,1e-18f);
        float rescale=(1.f-retain)*center.a/total.a;
        total*=rescale;
        info.light*=rescale;
        info.support*=rescale;
        giGather(retain,center,cDir,total,info);
        float denom=max(pureGiLum(total.rgb),1e-25f);
        center.rgb=total.rgb/center.a;
        cDir=float4(info.light/denom,sqrt(max(info.support/denom,0.f)));
    }
    gScreenGiIrradOut[id]=center;
    gScreenGiDirIrradOut[id]=cDir;
}

// Measure distance to the true image boundary before mirroring the primary
// kernel. A reflected tap is not independent evidence on a nearby facet.
float pureGiBorderWeight(int2 q)
{
    int2 border = min(q, int2(gGiDim) - 1 - q);
    return saturate(float(min(border.x, border.y)) / float(gAtrousStep));
}

void pureGiNearby(float w, float3 posP, float3 nP, uint instP, float invRadiusSq, float matchedArea,
    float3 posQ, float4 niQ, float4 qIrrad, float4 qDir, inout float4 nearFlux, inout TravelSum nearMoment)
{
    if ((asuint(niQ.w) & 0x80000000u) != 0u) return;
    // Tilted facets only share part of their incident hemisphere. Tighten
    // the spatial kernel between instances and across separated planes.
    float3 d = posQ - posP;
    float angle = saturate(0.5f + 0.5f * dot(nP, niQ.xyz));
    float gap = dot(d, nP + niQ.xyz);
    float scale = asuint(niQ.w) == instP ? 1.f : 4.f;
    float radial = saturate(1.f - (dot(d, d) + gap * gap) * invRadiusSq * scale);


    // Carry the four coefficients in the respective local frames. An
    // oblique tap contributes in proportion to its angular overlap.

    // Pair the two supported areas harmonically so that a large, oblique
    // cell cannot dominate a thin receiver by its projected area alone.
    float influence = matchedArea / max(matchedArea + qIrrad.a, 1e-16f);
    giGather(w * angle * radial * influence, qIrrad, qDir, nearFlux, nearMoment);
}

[numthreads(8, 8, 1)]
void csAtrousScreenGi(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gGiDim)) return;
    float4 pa = gScreenGiPosArea[id.xy];
    if (!(pa.w > 1e-16f))
    {
        gScreenGiIrradOut[id.xy] = 0.f;
        gScreenGiDirIrradOut[id.xy] = 0.f;
        return;
    }

    if(gAtrousStep==3u)
    {
        adaptiveBandwidth(id.xy,pa,gScreenGiNormInst[id.xy]);
        return;
    }
    float3 posP = pa.xyz;
    float4 niP = gScreenGiNormInst[id.xy];
    float3 nP = niP.xyz;
    uint instP = asuint(niP.w);
    float cellSideP = sqrt(pa.w);

    // Only the two coarsest scales use the wider estimate. The final
    // short strides must not gather from the outer ring again.
    bool coarse = gAtrousStep >= 16u && (instP & 0x80000000u) == 0u;
    float invRadiusSq = rcp(min(16.f * pa.w * float(gAtrousStep * gAtrousStep), 2.5f * 2.5f));
    float matchedArea = coarse ? gScreenGiIrradIn[id.xy].a : 0.f;

    static const float kw[3] = { 0.25f, 0.5f, 0.25f };
    float4 fluxArea=0.f;
    TravelSum moment={};
    float4 nearFlux = 0.f;
    TravelSum nearMoment={};

    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 tap = int2(id.xy) + int2(dx, dy) * int(gAtrousStep);
            int2 q = tap;
            // Mirror the primary kernel across the boundary.
            if (q.x < 0) q.x = -q.x;
            else if (q.x >= int(gGiDim.x)) q.x = 2 * int(gGiDim.x) - 2 - q.x;
            if (q.y < 0) q.y = -q.y;
            else if (q.y >= int(gGiDim.y)) q.y = 2 * int(gGiDim.y) - 2 - q.y;
            q = clamp(q, int2(0), int2(gGiDim) - 1);
            float4 qa = gScreenGiPosArea[q];
            if (!(qa.w > 1e-16f)) continue;
            float4 qIrrad = gScreenGiIrradIn[q];
            if (!(qIrrad.a > 1e-16f)) continue;

            float4 niQ = gScreenGiNormInst[q];
            float wSpatial = kw[dx + 1] * kw[dy + 1];
            float wEdge = (dx == 0 && dy == 0) ? 1.f : pureGiPairWeight(posP, nP, instP, cellSideP, gAtrousStep, qa.xyz, niQ.xyz, asuint(niQ.w));
            float4 qDir = gScreenGiDirIrradIn[q];
            giGather(wSpatial * wEdge, qIrrad, qDir, fluxArea, moment);
            if (coarse && (dx != 0 || dy != 0))
                pureGiNearby(0.5f * wSpatial * pureGiBorderWeight(tap), posP, nP, instP, invRadiusSq, matchedArea,
                    qa.xyz, niQ, qIrrad, qDir, nearFlux, nearMoment);
        }
    }

    if (!(fluxArea.w > 1e-16f))
    {
        gScreenGiIrradOut[id.xy] = 0.f;
        gScreenGiDirIrradOut[id.xy] = 0.f;
        return;
    }

    // The tent center carries 1/4 of a full footprint. Below that level,
    // complete the outer ring with eight half-step taps to limit aliasing.
    const float centerWeight = 0.25f;
    float support = fluxArea.w / pa.w;
    if (coarse && support < centerWeight)
    {
        int h = int(gAtrousStep / 2u);
        [unroll] for (int i = 0; i < 8; ++i)
        {
            int2 offset = int2((i & 1) ? 1 : -1, (i & 2) ? 2 : -2);
            int2 q = int2(id.xy) + (i < 4 ? offset : offset.yx) * h;
            float w = pureGiBorderWeight(q);
            if (w <= 0.f) continue;
            float4 qa = gScreenGiPosArea[q];
            if (!(qa.w > 1e-16f)) continue;
            pureGiNearby(0.0625f * w, posP, nP, instP, invRadiusSq, matchedArea, qa.xyz,
                gScreenGiNormInst[q], gScreenGiIrradIn[q], gScreenGiDirIrradIn[q], nearFlux, nearMoment);
        }

        // Normalize to the matched area before mixing. Do not propagate
        // borrowed area, or an edge can acquire false confidence. Limit
        // light leaking from a bright ring into a darker contact shadow.
        // Fade out a nearly empty ring relative to the matched kernel.
        float coverage = nearFlux.w / (nearFlux.w + 0.025f * fluxArea.w);
        float correction = fluxArea.w / max(nearFlux.w, 1e-16f);
        float own = pureGiLum(fluxArea.rgb);
        float nearby = pureGiLum(nearFlux.rgb) * correction;
        float trust = (own + 0.125f * nearby) / max(own + 0.5f * nearby, 1e-16f);
        float a = (1.f - smoothstep(0.f, centerWeight, support)) * coverage * trust;
        fluxArea.rgb = lerp(fluxArea.rgb, nearFlux.rgb * correction, a);

        moment.light=lerp(moment.light,nearMoment.light*correction,a);
        moment.support=lerp(moment.support,nearMoment.support*correction,a);
    }


    float denom=max(pureGiLum(fluxArea.rgb),1e-25f);
    gScreenGiIrradOut[id.xy]=float4(fluxArea.rgb/fluxArea.w,fluxArea.w);
    gScreenGiDirIrradOut[id.xy]=float4(moment.light/denom,sqrt(max(moment.support/denom,0.f)));
}

[numthreads(8, 8, 1)]
void csResolveSheetGi(uint3 id : SV_DispatchThreadID)
{
    uint s = id.z;
    if (s >= gSheetControl[0] || any(id.xy >= kGiSheetDim)) return;

    PureGiSheetInfo sh = gSheets[s];
    uint b = kSslpmSheetBoundsBase + s * 4u;
    float uMinRaw = pureGiUnorderedFloat(gSheetControl[b + 0u]);
    float uMaxRaw = pureGiUnorderedFloat(gSheetControl[b + 1u]);
    float vMinRaw = pureGiUnorderedFloat(gSheetControl[b + 2u]);
    float vMaxRaw = pureGiUnorderedFloat(gSheetControl[b + 3u]);
    float cellWorld64 = 8.f / max(sh.invCellSize, 1e-6f);
    float margin = 0.25f * cellWorld64;

    static const float kw[7] = { 1.f, 6.f, 15.f, 20.f, 15.f, 6.f, 1.f };
    uint sheetBase = s * kGiSheetCells;
    float3 sumFlux = 0.f;
    float wSum = 0.f;

    [unroll] for (int dy = -3; dy <= 3; ++dy)
    {
        [unroll] for (int dx = -3; dx <= 3; ++dx)
        {
            int2 q = int2(id.xy) + int2(dx, dy);
            if (any(q < 0) || any(q >= int(kGiSheetDim))) continue;
            float2 uvWorld = float2(sh.originU, sh.originV) + (float2(q) + 0.5f) * cellWorld64;
            bool insideBounds = uvWorld.x >= (uMinRaw - margin) && uvWorld.x <= (uMaxRaw + margin) &&
                                uvWorld.y >= (vMinRaw - margin) && uvWorld.y <= (vMaxRaw + margin);
            if (!insideBounds && (dx != 0 || dy != 0)) continue;

            float w = kw[dx + 3] * kw[dy + 3];
            sumFlux += w * pureGiReadFlux3(gSheetGiFluxIn, sheetBase + uint(q.y) * kGiSheetDim + uint(q.x));
            wSum += w;
        }
    }

    float cellArea64 = max(sh.cellArea * 64.f, 1e-12f);
    float denom = wSum * cellArea64;
    gSheetGiIrradOut[sheetBase + id.y * kGiSheetDim + id.x] = float4(denom > 1e-12f ? (sumFlux / denom) : 0.f, denom > 1e-12f ? 1.f : 0.f);
}

bool pureGiSampleSheet(float3 posW, float3 normT, uint ownerT, out float3 sheetE)
{
    sheetE = 0.f;
    uint numSheets = gSheetControl[0];
    if (numSheets == 0u) return false;
    if ((gSheetControl[1] & (1u << (ownerT & 31u))) == 0u) return false;

    float3 rel = posW - gSceneCenter;
    [loop] for (uint s = 0u; s < numSheets; ++s)
    {
        PureGiSheetInfo sh = gSheets[s];
        if (sh.owner != ownerT) continue;
        if (dot(sh.normal, normT) < 0.965f) continue;
        if (abs(dot(rel, sh.normal) - sh.planeD) > sh.planeTol) continue;

        float2 chart64 = ((float2(dot(rel, sh.tu), dot(rel, sh.tv)) - float2(sh.originU, sh.originV)) * sh.invCellSize) * 0.125f;
        if (any(chart64 < 0.25f) || any(chart64 >= float(kGiSheetDim) - 0.25f)) continue;

        float2 g = chart64 - 0.5f;
        int2 b = int2(floor(g));
        float2 f = clamp(g - float2(b), 0.f, 1.f);
        uint baseIdx = s * kGiSheetCells;
        float3 sumE = 0.f;
        float wSum = 0.f;
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            int2 q = clamp(b + int2(int(k & 1u), int(k >> 1u)), int2(0), int(kGiSheetDim) - 1);
            float4 ir = gSheetGiIrradIn[baseIdx + uint(q.y) * kGiSheetDim + uint(q.x)];
            if (ir.a > 0.f)
            {
                float w = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
                sumE += w * ir.rgb;
                wSum += w;
            }
        }
        if (wSum > 1e-5f)
        {
            sheetE = max(0.f, sumE / wSum);
            return true;
        }
    }
    return false;
}

float3 pureGiSampleScreen(float3 posW, float3 normT, uint instFlagT, bool isPrimary, out float4 avgWiOut, out float trustOut)
{
    avgWiOut = 0.f;
    trustOut = 0.f;
    float4 proj = mul(gViewProj, float4(posW, 1.f));
    if (!all(isfinite(proj)) || proj.w <= 1e-5f) return 0.f;
    float3 ndc = proj.xyz / proj.w;
    if (ndc.z < 0.f || ndc.z > 1.f) return 0.f;
    float2 uv = ndc.xy * float2(0.5f, -0.5f) + 0.5f;
    if (any(uv < 0.f) || any(uv >= 1.f)) return 0.f;

    float dist = length(posW - gCameraPos);
    float cosPin = max(0.12f, abs(dot(normalize(gCameraPos - posW), normT)));
    float refRadius = max(2.2f * dist * gPixelWorldScale * 2.f / cosPin, 0.008f);

    float2 g = uv * float2(gGiDim) - 0.5f;
    int2 b = int2(floor(g));
    float2 f = clamp(g - float2(b), 0.f, 1.f);

    SurfaceLookup sum={};
    float matchWeight = 0.f;
    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 q = clamp(b + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gGiDim) - 1);
        float wBilin = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
        float4 qa = gScreenGiPosArea[q];
        float4 qIr = gScreenGiIrradIn[q];
        if (qa.w > 1e-16f && qIr.a > 0.f)
        {
            float4 niQ = gScreenGiNormInst[q];
            float wEdge = pureGiPairWeight(posW, normT, instFlagT, refRadius, 1u, qa.xyz, niQ.xyz, asuint(niQ.w));
            if (wEdge > 0.05f)
            {
                giRead(wBilin * wEdge, qIr, gScreenGiDirIrradIn[q], sum);
                matchWeight += wBilin * saturate(wEdge * 1.5f);
            }
        }
    }

    if (sum.light.w <= 1e-16f)
    {
        int2 c = clamp(int2(uv * float2(gGiDim)), int2(0), int2(gGiDim) - 1);
        [unroll] for (int dy = -1; dy <= 1; ++dy)
        {
            [unroll] for (int dx = -1; dx <= 1; ++dx)
            {
                int2 q = clamp(c + int2(dx, dy), int2(0), int2(gGiDim) - 1);
                float4 qa = gScreenGiPosArea[q];
                float4 qIr = gScreenGiIrradIn[q];
                if (qa.w > 1e-16f && qIr.a > 0.f)
                {
                    float4 niQ = gScreenGiNormInst[q];
                    float wEdge = pureGiPairWeight(posW, normT, instFlagT, refRadius * 1.6f, 2u, qa.xyz, niQ.xyz, asuint(niQ.w));
                    if (wEdge > 0.05f)
                    {
                        giRead(wEdge, qIr, gScreenGiDirIrradIn[q], sum);
                        matchWeight = max(matchWeight, 0.5f * wEdge);
                    }
                }
            }
        }
    }


    if (sum.light.w<=1e-16f) return 0.f;
    trustOut=saturate(matchWeight);

    avgWiOut=float4(sum.direction/max(pureGiLum(sum.light.rgb),1e-25f),1.f);
    return max(0.f,sum.light.rgb/sum.light.w);
}

// Smooth local room ambient fallback ONLY for curved/non-sheet disoccluded objects behind glass or 1/2-res silhouette cracks (prevents 0.0 black holes)
float3 pureGiSampleAmbientFallback(float3 posW, float3 normT)
{
    float4 proj = mul(gViewProj, float4(posW, 1.f));
    float2 uv = (all(isfinite(proj)) && proj.w > 1e-5f)
        ? clamp((proj.xy / proj.w) * float2(0.5f, -0.5f) + 0.5f, 0.01f, 0.99f)
        : float2(0.5f, 0.5f);
    int2 c = clamp(int2(uv * float2(gGiDim)), int2(0), int2(gGiDim) - 1);
    float3 sumE = 0.f;
    float wSum = 0.f;
    [unroll] for (int dy = -2; dy <= 2; ++dy)
    {
        [unroll] for (int dx = -2; dx <= 2; ++dx)
        {
            int2 q = clamp(c + int2(dx, dy) * 6, int2(0), int2(gGiDim) - 1);
            float4 qa = gScreenGiPosArea[q];
            float4 qIr = gScreenGiIrradIn[q];
            if (qa.w > 1e-16f && qIr.a > 0.f)
            {
                float3 nQ = gScreenGiNormInst[q].xyz;
                float d = distance(qa.xyz, posW);
                float w = (0.35f + 0.65f * saturate(dot(normT, nQ))) * exp(-(d * d) / (2.f * 2.5f * 2.5f));
                sumE += w * qIr.rgb;
                wSum += w;
            }
        }
    }
    return (wSum > 1e-6f) ? max(0.f, sumE / wSum) : 0.f;
}

// Fit nonnegative incident radiance L(w)=a*(1+b.w) over the
// geometric hemisphere. Under cosine sampling E[w_t] = b_t/4.
// Integrate max(0,Ns.w) over the intersection of the two hemispheres.
float normalResponse(float3 ng, float3 ns, float3 b)
{
    float c=clamp(dot(ns,ng),-1.f,1.f);
    return max(0.f,0.5f*(1.f+c)+(2.f/3.f)*(1.f-acos(c)*M_1_PI)*dot(b,ns));
}

// Falcor Frostbite diffuse integrated over an incident lobe 1+b.w.
// u=Ns.w, d=fd90-1=a+c*u+r*dot(V_t,w_t). The cosine-weighted
// moments E[u^i*(1-u)^5] are 2*Beta(i+2,6), i=0,1,2,3.
// Geometric horizon clipping is handled separately by normalResponse.
float integratedFrostbite(float r, float nv, float z)
{
    float a=1.5f*r-1.f, c=r*nv;
    float p=1.f-nv, x=p*p*p*p*p;
    const float m0=1.f/21.f, m1=1.f/84.f, m2=1.f/252.f, m3=1.f/630.f;
    float d=a+(2.f/3.f)*c+.25f*r*z;
    float d5=a*m0+c*m1+.5f*r*z*(m0-m2);
    float dd5=a*a*m0+2.f*a*c*m1+c*c*m2+.5f*r*r*(1.f-nv*nv)*(m0-m2)
              +r*z*(a*(m0-m2)+c*(m1-m3));
    return lerp(1.f,1.f/1.51f,r)*(1.f+x*d+d5+x*dd5);
}

// The shared V-buffer precombines diffuse and a split-sum specular term.
// Undo that combination only for diffuse GI at a primary receiver.
// This leaves the caustic buffer, direct light and separate reflection intact.
float3 primaryResponse(uint2 pixel, float3 ng, float3 ns, float3 v, float3 meanWi, float rough)
{
    float nv=saturate(dot(ns,v));
    if (nv<=0.f) return 0.f;
    float3 b=4.f*(meanWi-dot(meanWi,ng)*ng);
    b*=rsqrt(max(1.f,dot(b,b)));
    float h=normalResponse(ng,ns,b);
    float4 mat=gCompactMat[pixel];
    float3 kd=mat.xyz;
    if (!any(kd>0.f) || !all(isfinite(kd))) return h;
    float3 f0=float3(asuint(mat.w)&255u,(asuint(mat.w)>>8u)&255u,(asuint(mat.w)>>16u)&255u)/255.f;
    // Reproduce evalSplitSumEnvBrdf in VBufferPM.rt.slang.
    float4 t=float4(-1.f,-.0275f,-.572f,.022f)*rough+float4(1.f,.0425f,1.04f,-.04f);
    float a004=min(t.x*t.x,exp2(-9.28f*nv))*t.x+t.y;
    float2 ab=saturate(float2(-1.04f,1.04f)*a004+t.zw);
    float edge=saturate(50.f*max(f0.x,max(f0.y,f0.z)));
    float3 ks=saturate(f0*ab.x+edge*ab.y);
    float3 encoded=kd*(1.f-ks)+ks;
    float diff=integratedFrostbite(rough,nv,dot(b,v-ns*nv));
    return h*(kd*diff+ks)/max(encoded,1e-10f);
}

float3 pureGiResolvePoint(float3 posW, float3 normT, uint2 surfT, bool isPrimary, out float4 avgWiOut)
{
    avgWiOut = 0.f;
    uint ownerT = surfT.x;
    bool isFol = (surfT.y & 0x80000000u) != 0u;
    uint instFlagT = (ownerT + 1u) | (isFol ? 0x80000000u : 0u);

    float matchTrust = 0.f;
    float3 screenE = pureGiSampleScreen(posW, normT, instFlagT, isPrimary, avgWiOut, matchTrust);
    // Primary camera-visible surfaces already reside in the mirror-padded 1/2-res screen GI grid;
    // never mix coarse whole-instance 64x64 sheets onto lit primary geometry (prevents sunlit/shaded mesh averaging),
    // and only fall back when a 1-pixel silhouette sliver had zero matching 1/2-res cells.
    if (isPrimary && matchTrust > 1e-4f)
        return screenE;

    float edgeTrust = 0.f;
    float4 proj = mul(gViewProj, float4(posW, 1.f));
    if (all(isfinite(proj)) && proj.w > 1e-5f)
    {
        float2 uv = (proj.xy / proj.w) * float2(0.5f, -0.5f) + 0.5f;
        if (all(uv >= 0.f) && all(uv < 1.f))
        {
            float edgePx = min(min(uv.x, 1.f - uv.x) * float(gScreenDim.x), min(uv.y, 1.f - uv.y) * float(gScreenDim.y));
            edgeTrust = saturate(edgePx / 12.f);
        }
    }
    float sheetTrust = isPrimary ? 0.f : (matchTrust * edgeTrust);
    if (sheetTrust >= 0.999f)
        return screenE;

    float3 finalE = screenE;
    bool hasSheet = false;
    if (!isFol)
    {
        float3 sheetE;
        if (pureGiSampleSheet(posW, normT, ownerT, sheetE))
        {
            hasSheet = true;
            finalE = (sheetTrust > 0.f) ? lerp(sheetE, screenE, sheetTrust) : sheetE;
        }
    }
    if (!hasSheet && matchTrust <= 1e-4f)
        finalE = pureGiSampleAmbientFallback(posW, normT);
    return max(0.f, finalE);
}

[numthreads(8, 8, 1)]
void csUpsamplePureGi(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;

#if HRENDER_FRESNEL_REFLECTION
    if (gHasRefl != 0u)
    {
        float4 rPos = gReflPos[id.xy];
        float4 rNorm = gReflNorm[id.xy];
        float4 dummyWi;
        if (rPos.w > 0.5f && rNorm.w > 0.f && all(isfinite(rPos.xyz)) && all(isfinite(rNorm.xyz)))
            gReflIndirectOut[id.xy] = float4(pureGiResolvePoint(rPos.xyz, normalize(rNorm.xyz), gReflSurf[id.xy], false, dummyWi), 1.f);
        else
            gReflIndirectOut[id.xy] = 0.f;
    }
#endif

    float4 pos4 = gTerminalPos[id.xy];
    float4 norm4 = gTerminalNorm[id.xy];
    if (pos4.w <= 0.5f || norm4.w <= 0.f || !all(isfinite(pos4.xyz)) || !all(isfinite(norm4.xyz)))
    {
        // If a ray entered curved indoor glass (pathLength >= 3) and escaped through an unmodeled window gap or hit max internal bounces,
        // supply smooth local room ambient irradiance in alpha=0.5 mode when surrounded by indoor geometry so PostProcess avoids 0.0 void pinholes.
        if (gCameraPath[id.xy].x >= 2.5f)
        {
            float2 uvPx = (float2(id.xy) + 0.5f) / float2(gScreenDim);
            int2 c = clamp(int2(uvPx * float2(gGiDim)), int2(0), int2(gGiDim) - 1);
            float3 amb = 0.f; float wA = 0.f;
            [unroll] for (int dy = -2; dy <= 2; ++dy)
            {
                [unroll] for (int dx = -2; dx <= 2; ++dx)
                {
                    int2 q = clamp(c + int2(dx, dy) * 8, int2(0), int2(gGiDim) - 1);
                    float4 qIr = gScreenGiIrradIn[q];
                    if (qIr.a > 0.f) { amb += qIr.rgb; wA += 1.f; }
                }
            }
            gPureIndirectOut[id.xy] = (wA >= 18.f) ? float4(max(0.f, amb / wA) * 0.28f, 0.5f) : float4(0.f);
        }
        else
        {
            gPureIndirectOut[id.xy] = 0.f;
        }
        return;
    }

    uint2 surf2 = gTerminalSurf[id.xy];
    bool isFoliage = (surf2.y & 0x80000000u) != 0u;
    bool isPrimary = gCameraPath[id.xy].x < 1.5f;
    float3 geoN = normalize(norm4.xyz);
    float4 angles=0.f;
    float3 irrad = pureGiResolvePoint(pos4.xyz, geoN, surf2, isPrimary, angles);

    if (isPrimary && angles.w>0.f && !isFoliage)
    {
        float4 surface=gShadingNorm[id.xy];
        float3 v=gViewWorld[id.xy].xyz;
        if (dot(surface.xyz,surface.xyz)>0.5f && all(isfinite(surface)) && dot(v,v)>1e-10f)
            irrad*=primaryResponse(id.xy, geoN, normalize(surface.xyz), normalize(v), angles.xyz, saturate(surface.w));
    }
    gPureIndirectOut[id.xy]=float4(irrad,1.f);
}
