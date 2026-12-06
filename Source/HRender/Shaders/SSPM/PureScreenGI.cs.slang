// Pure View-Driven Screen + Disoccluded Tangent-Sheet Multi-Bounce Indirect GI Reconstruction.
// Replaces PlanarGlobalAtlas (89 MB+) and DXR BoundaryBuild (3.8 ms+) with:
// 1. Exact 1/2-res Screen Receiver Grid + 4-iteration Curvature-Compensated Bilateral A-Trous Wavelet Filter.
// 2. Shared SS-LPM 24-sheet 64x64 Disoccluded Tangent-Sheet GI with bounds-aware edge-preserving tent smoothing.
// 3. Seamless trust-feathered terminal & Fresnel-reflection full-resolution upsample.

#include "Utils/Math/MathConstants.slangh"

#ifndef HRENDER_FRESNEL_REFLECTION
#define HRENDER_FRESNEL_REFLECTION 0
#endif

static const uint kGiSheetDim = 64u;
static const uint kGiSheetCells = 4096u;
static const uint kSslpmSheetBoundsBase = 32u;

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
Texture2D<float4>   gScreenGiIrradIn;
RWTexture2D<float4> gScreenGiIrradOut;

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

float pureGiPairWeight(float3 posP, float3 nP, float radiusP, float3 posQ, float3 nQ)
{
    float ndot = dot(nP, nQ);
    if (ndot <= 0.25f) return 0.f;
    float wNorm = pow(saturate(ndot), 16.f);

    float3 d = posQ - posP;
    float dLen = length(d);
    float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, ndot))));
    float planeErr = max(0.f, max(abs(dot(d, nP)), abs(dot(d, nQ))) - 1.15f * dLen * sinHalf);
    float sigmaP = max(2.0f * radiusP, 0.010f);
    float wPlane = exp(-(planeErr * planeErr) / (2.f * sigmaP * sigmaP));
    return wNorm * wPlane;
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
                repPos = gReceiverPos[px].xyz;
                repNorm = normalize(n4.xyz);
                repFoot = n4.w;
                repInst = gReceiverSurf[px].x;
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
            float3 n = normalize(n4.xyz);
            float3 p = gReceiverPos[px].xyz;
            float ndot = dot(n, repNorm);
            if (ndot < 0.70f) continue;
            float3 d = p - repPos;
            float dLen = length(d);
            float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, ndot))));
            if (abs(dot(d, repNorm)) <= 1.25f * dLen * sinHalf + max(2.5f * repFoot, 0.01f))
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
        gScreenGiPosAreaOut[id.xy] = float4(posSum / wCnt, areaSum);
        gScreenGiNormInstOut[id.xy] = float4(normalize(normSum), asfloat(repInst + 1u));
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
        return;
    }

    uint selfIdx = id.y * gGiDim.x + id.x;
    float3 selfE = pureGiReadFlux3(gScreenGiFluxIn, selfIdx) / pa.w;
    float3 nP = gScreenGiNormInst[id.xy].xyz;
    float tileR = sqrt(pa.w);

    // Firefly outlier suppression relative to compatible 3x3 local support
    float lumSum = 0.f;
    uint validCnt = 0u;
    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0) continue;
            int2 q = int2(id.xy) + int2(dx, dy);
            if (any(q < 0) || any(q >= int2(gGiDim))) continue;
            float4 qa = gScreenGiPosArea[q];
            if (!(qa.w > 1e-16f)) continue;
            float3 nQ = gScreenGiNormInst[q].xyz;
            if (pureGiPairWeight(pa.xyz, nP, tileR * 1.5f, qa.xyz, nQ) > 0.25f)
            {
                float3 qE = pureGiReadFlux3(gScreenGiFluxIn, uint(q.y) * gGiDim.x + uint(q.x)) / qa.w;
                lumSum += pureGiLum(qE);
                ++validCnt;
            }
        }
    }
    if (validCnt >= 3u)
    {
        float selfLum = pureGiLum(selfE);
        float capLum = max((lumSum / float(validCnt)) * 8.f, 1.5f);
        if (selfLum > capLum && selfLum > 1e-6f)
            selfE *= (capLum / selfLum);
    }

    gScreenGiIrradOut[id.xy] = float4(selfE, 1.f);
}

[numthreads(8, 8, 1)]
void csAtrousScreenGi(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gGiDim)) return;
    float4 pa = gScreenGiPosArea[id.xy];
    if (!(pa.w > 1e-16f))
    {
        gScreenGiIrradOut[id.xy] = 0.f;
        return;
    }

    float3 posP = pa.xyz;
    float3 nP = gScreenGiNormInst[id.xy].xyz;
    float radiusP = sqrt(pa.w) * float(gAtrousStep);

    static const float kw[3] = { 0.25f, 0.5f, 0.25f };
    float3 sumE = 0.f;
    float wSum = 0.f;

    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = int2(id.xy) + int2(dx, dy) * int(gAtrousStep);
            if (any(q < 0) || any(q >= int2(gGiDim))) continue;
            float4 qa = gScreenGiPosArea[q];
            if (!(qa.w > 1e-16f)) continue;
            float4 qIrrad = gScreenGiIrradIn[q];
            if (!(qIrrad.a > 0.f)) continue;

            float wSpatial = kw[dx + 1] * kw[dy + 1];
            float wEdge = (dx == 0 && dy == 0) ? 1.f : pureGiPairWeight(posP, nP, radiusP, qa.xyz, gScreenGiNormInst[q].xyz);
            float w = wSpatial * wEdge;
            sumE += w * qIrrad.rgb;
            wSum += w;
        }
    }

    gScreenGiIrradOut[id.xy] = float4(wSum > 1e-6f ? (sumE / wSum) : 0.f, 1.f);
}

[numthreads(8, 8, 1)]
void csResolveSheetGi(uint3 id : SV_DispatchThreadID)
{
    uint s = id.z;
    if (s >= gSheetControl[0] || any(id.xy >= kGiSheetDim)) return;

    PureGiSheetInfo sh = gSheets[s];
    uint b = kSslpmSheetBoundsBase + s * 4u;
    // Unpadded physical surface bounds prevent halo darkening outside box/wall edges!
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

float3 pureGiSampleScreen(float3 posW, float3 normT, bool isPrimary, out float trustOut)
{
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

    float3 sumE = 0.f;
    float wSum = 0.f;
    float matchWeight = 0.f;
    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 q = clamp(b + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gGiDim) - 1);
        float wBilin = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
        float4 qa = gScreenGiPosArea[q];
        float4 qIr = gScreenGiIrradIn[q];
        if (qa.w > 1e-16f && qIr.a > 0.f)
        {
            float wEdge = pureGiPairWeight(posW, normT, refRadius, qa.xyz, gScreenGiNormInst[q].xyz);
            if (wEdge > 0.05f)
            {
                float w = wBilin * wEdge;
                sumE += w * qIr.rgb;
                wSum += w;
                matchWeight += wBilin * saturate(wEdge * 1.5f);
            }
        }
    }

    // 3x3 fallback for thin 1px primary silhouettes ONLY
    if (isPrimary && wSum <= 1e-5f)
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
                    float wEdge = pureGiPairWeight(posW, normT, refRadius * 1.5f, qa.xyz, gScreenGiNormInst[q].xyz);
                    if (wEdge > 0.05f)
                    {
                        sumE += wEdge * qIr.rgb;
                        wSum += wEdge;
                        matchWeight = max(matchWeight, 0.5f * wEdge);
                    }
                }
            }
        }
    }

    if (wSum <= 1e-5f) return 0.f;
    float edgeFade = min(min(uv.x, 1.f - uv.x) * float(gScreenDim.x), min(uv.y, 1.f - uv.y) * float(gScreenDim.y));
    trustOut = saturate(matchWeight) * saturate((edgeFade - 1.f) / 8.f);
    return max(0.f, sumE / wSum);
}

float3 pureGiResolvePoint(float3 posW, float3 normT, uint ownerT, bool isPrimary)
{
    if (!isPrimary)
    {
        float3 sheetE;
        if (pureGiSampleSheet(posW, normT, ownerT, sheetE))
            return sheetE;
    }
    float trust = 0.f;
    return pureGiSampleScreen(posW, normT, isPrimary, trust);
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
        if (rPos.w > 0.5f && rNorm.w > 0.f && all(isfinite(rPos.xyz)) && all(isfinite(rNorm.xyz)))
            gReflIndirectOut[id.xy] = float4(pureGiResolvePoint(rPos.xyz, normalize(rNorm.xyz), gReflSurf[id.xy].x, false), 1.f);
        else
            gReflIndirectOut[id.xy] = 0.f;
    }
#endif

    float4 pos4 = gTerminalPos[id.xy];
    float4 norm4 = gTerminalNorm[id.xy];
    if (pos4.w <= 0.5f || norm4.w <= 0.f || !all(isfinite(pos4.xyz)) || !all(isfinite(norm4.xyz)))
    {
        gPureIndirectOut[id.xy] = 0.f;
        return;
    }

    bool isPrimary = gCameraPath[id.xy].x < 1.5f;
    float3 irrad = pureGiResolvePoint(pos4.xyz, normalize(norm4.xyz), gTerminalSurf[id.xy].x, isPrimary);
    gPureIndirectOut[id.xy] = float4(irrad, 1.f);
}
