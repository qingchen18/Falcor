// Pure Screen-Space Game GI:
// Dual-Speed Reactive Spatiotemporal Filter + Edge-Stopping Disocclusion Spatial Cleanup + Final Radiometric Compose
// - Demodulated Direct RIS: 3x3 perceptual variance-clipped temporal blend (zero shadow lag, smooth many-light soft shadows)
// - Demodulated Indirect GI: Bilateral plane+normal reprojection + luminance-derivative reactive gate + disocclusion spatial filter
// - Demodulated Caustics: Fast 1..3.5 frame variance-gated reactive filter (instant single-frame snap on dynamic water/light)

#include "Utils/Math/MathConstants.slangh"
import Utils.Color.ColorHelpers;

#include "GameGICommon.slangh"

cbuffer PerFrameCB
{
    GameGIFrameCB gFrame;
};

// Current-frame G-Buffers & Demodulated Signals
Texture2D<float4> gTermPosW;
Texture2D<float4> gTermNormRough;
Texture2D<float4> gTermGeoNormArea;
Texture2D<float4> gTermDiffAlbedo;
Texture2D<float4> gTermSpecAlbedo;
Texture2D<float4> gTermThp;
Texture2D<float4> gTermEmissive;
Texture2D<float2> gMVec;

Texture2D<float4> gDirectOut;             // .rgb = direct radiance (pre-thp), .a = GTAO
Texture2D<float4> gIndirectDiffOut;       // .rgb = demodulated diffuse indirect irradiance
Texture2D<float4> gIndirectSpecOut;       // .rgb = indirect glossy radiance
Texture2D<float4> gCausticIrradOut;       // .rgb = demodulated caustic irradiance

Texture2D<float4> gReflPosW;
Texture2D<float4> gReflThp;
Texture2D<float4> gReflAlbedo;
Texture2D<float4> gReflDirectOut;
Texture2D<float4> gReflIndirectCausticOut;

// Previous-frame History Buffers
Texture2D<float4> gPrevPosW;              // .xyz = posW, .w = pathLength
Texture2D<float4> gPrevGeoNorm;           // .xyz = geoNorm, .w = historyLength
Texture2D<float4> gPrevDirect;            // .rgb = demodulated direct
Texture2D<float4> gPrevIndirectDiff;      // .rgb = demodulated indirect diff irrad
Texture2D<float4> gPrevIndirectSpec;      // .rgb = indirect spec rad
Texture2D<float4> gPrevCaustic;           // .rgb = caustic irrad

// Current-frame History Write Targets (copied to Prev on host or ping-ponged)
RWTexture2D<float4> gCurrHistPosW;
RWTexture2D<float4> gCurrHistGeoNorm;
RWTexture2D<float4> gCurrHistDirect;
RWTexture2D<float4> gCurrHistIndirectDiff;
RWTexture2D<float4> gCurrHistIndirectSpec;
RWTexture2D<float4> gCurrHistCaustic;

// Final linear physical HDR output
RWTexture2D<float4> gFinalOutput;

float3 toPerceptualLog(float3 c)
{
    return log(1.f + max(c, 0.f));
}

float3 fromPerceptualLog(float3 lc)
{
    return max(exp(lc) - 1.f, 0.f);
}

bool sampleBilateralHistory(
    float2 prevUv,
    float3 currPosW,
    float3 currGeoN,
    float  fpW,
    out float3 hDirect,
    out float3 hIndDiff,
    out float3 hIndSpec,
    out float3 hCaustic,
    out float  hLen)
{
    hDirect = 0.f; hIndDiff = 0.f; hIndSpec = 0.f; hCaustic = 0.f; hLen = 0.f;
    if (any(prevUv < 0.f) || any(prevUv >= 1.f)) return false;

    float2 prevPx = prevUv * float2(gFrame.screenDim) - 0.5f;
    int2 base = int2(floor(prevPx));
    float2 f = prevPx - float2(base);

    float planeTol = max(0.015f, 3.2f * fpW);
    float wSum = 0.f;

    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 q = base + int2(int(k & 1u), int(k >> 1u));
        if (any(q < 0) || any(q >= int2(gFrame.screenDim))) continue;

        float4 pPos = gPrevPosW[q];
        if (pPos.w <= 0.5f) continue;
        float4 pGeo = gPrevGeoNorm[q];
        float3 pNorm = normalize(pGeo.xyz);

        if (dot(currGeoN, pNorm) < 0.82f) continue;
        float3 d = currPosW - pPos.xyz;
        if (max(abs(dot(d, currGeoN)), abs(dot(d, pNorm))) > planeTol) continue;
        if (length(d) > 6.f * planeTol) continue;

        float w = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
        if (w <= 1e-4f) continue;

        hDirect  += w * gPrevDirect[q].rgb;
        hIndDiff += w * gPrevIndirectDiff[q].rgb;
        hIndSpec += w * gPrevIndirectSpec[q].rgb;
        hCaustic += w * gPrevCaustic[q].rgb;
        hLen     += w * pGeo.w;
        wSum     += w;
    }

    if (wSum <= 0.05f) return false;
    float invW = 1.f / wSum;
    hDirect  *= invW;
    hIndDiff *= invW;
    hIndSpec *= invW;
    hCaustic *= invW;
    hLen     *= invW;
    return true;
}

// Stage 1: Dual-Speed Temporal Reprojection + Groupshared Bilateral Moment Gating
groupshared float4 gsPosValid[10][10];
groupshared float3 gsGeoN[10][10];
groupshared float3 gsLogDir[10][10];
groupshared float3 gsLogGi[10][10];
groupshared float3 gsLogCau[10][10];

void loadSharedTilePixel(int2 tileCoord, int2 globalPx)
{
    int2 q = clamp(globalPx, int2(0), int2(gFrame.screenDim) - 1);
    float4 qPos = gTermPosW[q];
    gsPosValid[tileCoord.y][tileCoord.x] = qPos;
    if (qPos.w > 0.5f)
    {
        float3 qGeo = normalize(gTermGeoNormArea[q].xyz);
        float3 qScale = max(gTermDiffAlbedo[q].rgb + gTermSpecAlbedo[q].rgb, float3(0.04f));
        gsGeoN[tileCoord.y][tileCoord.x]   = qGeo;
        gsLogDir[tileCoord.y][tileCoord.x] = toPerceptualLog(gDirectOut[q].rgb / qScale);
        gsLogGi[tileCoord.y][tileCoord.x]  = toPerceptualLog(gIndirectDiffOut[q].rgb);
        gsLogCau[tileCoord.y][tileCoord.x] = toPerceptualLog(gCausticIrradOut[q].rgb);
    }
    else
    {
        gsGeoN[tileCoord.y][tileCoord.x]   = float3(0.f, 0.f, 1.f);
        gsLogDir[tileCoord.y][tileCoord.x] = 0.f;
        gsLogGi[tileCoord.y][tileCoord.x]  = 0.f;
        gsLogCau[tileCoord.y][tileCoord.x] = 0.f;
    }
}

[numthreads(8, 8, 1)]
void csTemporalAccumulate(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    int2 groupBase = int2(gid.xy) * 8 - 1;
    uint flatIdx = gtid.y * 8u + gtid.x;
    if (flatIdx < 100u)
    {
        int2 tc = int2(int(flatIdx % 10u), int(flatIdx / 10u));
        loadSharedTilePixel(tc, groupBase + tc);
    }
    if (flatIdx + 64u < 100u)
    {
        uint idx2 = flatIdx + 64u;
        int2 tc2 = int2(int(idx2 % 10u), int(idx2 / 10u));
        loadSharedTilePixel(tc2, groupBase + tc2);
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 px = dtid.xy;
    if (any(px >= gFrame.screenDim)) return;

    int2 lc = int2(gtid.xy) + 1;
    float4 tPos = gsPosValid[lc.y][lc.x];
    if (tPos.w <= 0.5f)
    {
        gCurrHistPosW[px] = 0.f;
        gCurrHistGeoNorm[px] = 0.f;
        gCurrHistDirect[px] = 0.f;
        gCurrHistIndirectDiff[px] = 0.f;
        gCurrHistIndirectSpec[px] = 0.f;
        gCurrHistCaustic[px] = 0.f;
        return;
    }

    float4 geoArea = gTermGeoNormArea[px];
    float3 geoN    = gsGeoN[lc.y][lc.x];
    float  fpW     = geoArea.w;
    float3 diffAlb = gTermDiffAlbedo[px].rgb;
    float3 specAlb = gTermSpecAlbedo[px].rgb;
    float3 demodScale = max(diffAlb + specAlb, float3(0.04f));

    float3 rawDirect  = gDirectOut[px].rgb / demodScale;
    float3 rawIndDiff = gIndirectDiffOut[px].rgb;
    float3 rawIndSpec = gIndirectSpecOut[px].rgb;
    float3 rawCaustic = gCausticIrradOut[px].rgb;

    // Bilateral 3x3 perceptual neighborhood moments from shared memory (never blurs across silhouettes!)
    float3 m1Dir = 0.f, m2Dir = 0.f;
    float3 m1Gi  = 0.f, m2Gi  = 0.f;
    float3 m1Cau = 0.f, m2Cau = 0.f;
    float  nCnt  = 0.f;
    float  planeTolM = max(0.02f, 4.5f * fpW);

    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 tc = lc + int2(dx, dy);
            float4 qPos = gsPosValid[tc.y][tc.x];
            if (qPos.w <= 0.5f) continue;
            if (dx != 0 || dy != 0)
            {
                if (dot(geoN, gsGeoN[tc.y][tc.x]) < 0.75f) continue;
                if (abs(dot(qPos.xyz - tPos.xyz, geoN)) > planeTolM) continue;
            }
            float3 ld = gsLogDir[tc.y][tc.x];
            float3 lg = gsLogGi[tc.y][tc.x];
            float3 lcVal = gsLogCau[tc.y][tc.x];
            m1Dir += ld;    m2Dir += ld * ld;
            m1Gi  += lg;    m2Gi  += lg * lg;
            m1Cau += lcVal; m2Cau += lcVal * lcVal;
            nCnt  += 1.f;
        }
    }
    float invN = 1.f / max(nCnt, 1.f);
    m1Dir *= invN; float3 sigDir = sqrt(max(0.f, m2Dir * invN - m1Dir * m1Dir));
    m1Gi  *= invN; float3 sigGi  = sqrt(max(0.f, m2Gi  * invN - m1Gi  * m1Gi));
    m1Cau *= invN; float3 sigCau = sqrt(max(0.f, m2Cau * invN - m1Cau * m1Cau));
    float  dirVarScalar = max(sigDir.x, max(sigDir.y, sigDir.z));

    if (gFrame.singleFrameMode != 0u || gFrame.frameIndex == 0u)
    {
        gCurrHistPosW[px]         = tPos;
        gCurrHistGeoNorm[px]      = float4(geoN, 1.f);
        gCurrHistDirect[px]       = float4(rawDirect, dirVarScalar);
        gCurrHistIndirectDiff[px] = float4(rawIndDiff, 1.f);
        gCurrHistIndirectSpec[px] = float4(rawIndSpec, 1.f);
        gCurrHistCaustic[px]      = float4(rawCaustic, 1.f);
        return;
    }

    // Try screen motion vector first; for refracted/reflected terminals (tPos.w >= 1.5), also try direct world reprojection!
    float2 currUv = (float2(px) + 0.5f) * gFrame.invScreenDim;
    float2 mvecUv = currUv + gMVec[px];

    float3 hDirect, hIndDiff, hIndSpec, hCaustic;
    float  hLen = 0.f;
    bool validHist = sampleBilateralHistory(mvecUv, tPos.xyz, geoN, fpW, hDirect, hIndDiff, hIndSpec, hCaustic, hLen);

    if (!validHist && tPos.w >= 1.5f)
    {
        float4 prevClip = mul(gFrame.prevViewProj, float4(tPos.xyz, 1.f));
        if (prevClip.w > 1e-4f)
        {
            float2 worldPrevUv = (prevClip.xy / prevClip.w) * float2(0.5f, -0.5f) + 0.5f;
            validHist = sampleBilateralHistory(worldPrevUv, tPos.xyz, geoN, fpW * 1.4f, hDirect, hIndDiff, hIndSpec, hCaustic, hLen);
        }
    }

    if (!validHist)
    {
        gCurrHistPosW[px]         = tPos;
        gCurrHistGeoNorm[px]      = float4(geoN, 1.f);
        gCurrHistDirect[px]       = float4(rawDirect, dirVarScalar);
        gCurrHistIndirectDiff[px] = float4(rawIndDiff, 1.f);
        gCurrHistIndirectSpec[px] = float4(rawIndSpec, 1.f);
        gCurrHistCaustic[px]      = float4(rawCaustic, 1.f);
        return;
    }

    float newLen = min(hLen + 1.f, 28.f);
    float minAlpha = 1.f / newLen;

    // 1. Demodulated Direct: variance-clipped temporal blend (~16 spp steady-state, instant snap on shadow edges!)
    float3 hDirClamped = fromPerceptualLog(clamp(toPerceptualLog(hDirect), m1Dir - 2.5f * sigDir - 0.06f, m1Dir + 2.5f * sigDir + 0.06f));
    float alphaDir = max(minAlpha, 0.06f);
    float3 outDirect = lerp(hDirClamped, rawDirect, alphaDir);
    float postDirVar = dirVarScalar * lerp(1.f, 0.35f, saturate((newLen - 1.f) / 10.f));

    // 2. Demodulated Indirect GI: smooth bilateral EMA + reactive boost on macroscopic lighting changes
    float3 hGiLog = toPerceptualLog(hIndDiff);
    float giDrift = length(abs(hGiLog - m1Gi) / max(sigGi + 0.08f, 1e-3f));
    float reactiveGi = saturate((giDrift - 3.0f) * 0.35f);
    float alphaGi = max(minAlpha, lerp(gFrame.temporalGiAlpha, 0.75f, reactiveGi));
    float3 hGiClamped = fromPerceptualLog(clamp(hGiLog, m1Gi - 3.5f * sigGi - 0.12f, m1Gi + 3.5f * sigGi + 0.12f));
    float3 outIndDiff = lerp(hGiClamped, rawIndDiff, alphaGi);
    float3 outIndSpec = lerp(hIndSpec, rawIndSpec, max(alphaGi, 0.14f));

    // 3. Caustics: fast reactive blend (1..3.5 frames) with tight variance clamp so moving water snaps in 1 frame!
    float3 hCauLog = toPerceptualLog(hCaustic);
    float cauDrift = length(abs(hCauLog - m1Cau) / max(sigCau + 0.04f, 1e-3f));
    float reactiveCau = saturate((cauDrift - 1.8f) * 0.6f);
    float alphaCau = max(1.f / min(newLen, 4.f), lerp(gFrame.temporalCausticAlpha, 1.f, reactiveCau));
    float3 hCauClamped = fromPerceptualLog(clamp(hCauLog, m1Cau - 1.8f * sigCau - 0.03f, m1Cau + 1.8f * sigCau + 0.03f));
    float3 outCaustic = lerp(hCauClamped, rawCaustic, alphaCau);

    gCurrHistPosW[px]         = tPos;
    gCurrHistGeoNorm[px]      = float4(geoN, newLen);
    gCurrHistDirect[px]       = float4(outDirect, postDirVar);
    gCurrHistIndirectDiff[px] = float4(outIndDiff, 1.f);
    gCurrHistIndirectSpec[px] = float4(outIndSpec, 1.f);
    gCurrHistCaustic[px]      = float4(outCaustic, 1.f);
}

// Stage 2: Edge-Stopping Spatial Cleanup (Many-Light Direct Variance + Disoccluded GI) + Final HDR Compose
[numthreads(8, 8, 1)]
void csSpatialCleanAndCompose(uint3 dtid : SV_DispatchThreadID)
{
    uint2 px = dtid.xy;
    if (any(px >= gFrame.screenDim)) return;

    float4 tPos = gTermPosW[px];
    float3 finalRad = gTermEmissive[px].rgb;

    if (tPos.w > 0.5f)
    {
        float4 geoInfo = gCurrHistGeoNorm[px];
        float3 geoN    = normalize(geoInfo.xyz);
        float  hLen    = max(1.f, geoInfo.w);
        float  fpW     = gTermGeoNormArea[px].w;

        float3 diffAlb = gTermDiffAlbedo[px].rgb;
        float3 specAlb = gTermSpecAlbedo[px].rgb;
        float3 demodScale = max(diffAlb + specAlb, float3(0.04f));

        float4 dirHist     = gCurrHistDirect[px];
        float3 directDemod = dirHist.rgb;
        float  dirVar      = dirHist.a;
        float3 indDiff     = gCurrHistIndirectDiff[px].rgb;
        float3 indSpec     = gCurrHistIndirectSpec[px].rgb;
        float3 causticIrr  = gCurrHistCaustic[px].rgb;

        float giSpatial  = (gFrame.singleFrameMode != 0u) ? 0.65f : saturate((7.f - hLen) / 6.f);
        float dirSpatial = saturate((dirVar - 0.14f) * 1.15f) * ((gFrame.singleFrameMode != 0u) ? 0.80f : 0.60f);

        if (giSpatial > 0.02f || dirSpatial > 0.02f)
        {
            float3 shadingN = normalize(gTermNormRough[px].xyz);
            int stepPx = (giSpatial > 0.35f && dirSpatial < 0.25f) ? 2 : 1;
            float planeTol = max(0.015f, 3.5f * fpW * float(stepPx));
            static const float kw[3] = { 0.25f, 0.50f, 0.25f };
            float3 dirSum = 0.f;
            float3 giSum  = 0.f;
            float3 spSum  = 0.f;
            float  wSum   = 0.f;
            float  wDirSum = 0.f;
            float3 centerLogDir = toPerceptualLog(directDemod);

            [unroll] for (int dy = -1; dy <= 1; ++dy)
            {
                [unroll] for (int dx = -1; dx <= 1; ++dx)
                {
                    int2 q = int2(px) + int2(dx, dy) * stepPx;
                    if (any(q < 0) || any(q >= int2(gFrame.screenDim))) continue;
                    float4 qPos = gTermPosW[q];
                    if (qPos.w <= 0.5f) continue;
                    float3 qShadeN = normalize(gTermNormRough[q].xyz);
                    float nWeight = pow(saturate(dot(shadingN, qShadeN)), 16.f);
                    if (nWeight <= 0.05f) continue;
                    float pDist = abs(dot(qPos.xyz - tPos.xyz, geoN));
                    if (pDist > planeTol) continue;

                    float w = kw[dx + 1] * kw[dy + 1] * nWeight * saturate(1.f - pDist / planeTol);
                    giSum += w * gCurrHistIndirectDiff[q].rgb;
                    spSum += w * gCurrHistIndirectSpec[q].rgb;
                    wSum  += w;

                    if (dirSpatial > 0.02f)
                    {
                        float3 qDir = gCurrHistDirect[q].rgb;
                        float lDiff = length(toPerceptualLog(qDir) - centerLogDir);
                        float wDir = w * exp(-lDiff / max(0.35f + dirVar * 1.6f, 0.2f));
                        dirSum  += wDir * qDir;
                        wDirSum += wDir;
                    }
                }
            }
            if (wSum > 1e-4f && giSpatial > 0.02f)
            {
                indDiff = lerp(indDiff, giSum / wSum, giSpatial);
                indSpec = lerp(indSpec, spSum / wSum, giSpatial * 0.75f);
            }
            if (wDirSum > 1e-4f && dirSpatial > 0.02f)
            {
                directDemod = lerp(directDemod, dirSum / wDirSum, dirSpatial);
            }
        }

        float3 directRad   = directDemod * demodScale;
        float3 indirectRad = diffAlb * kGiInvPi * indDiff + indSpec;
        float3 causticRad  = diffAlb * kGiInvPi * causticIrr;

        float3 surfRad = directRad + indirectRad + causticRad;
        finalRad += surfRad * gTermThp[px].rgb;
    }

    // Add Secondary First-Interface Fresnel Reflection Branch
    if (gReflPosW[px].w > 0.5f)
    {
        float3 rDirect = gReflDirectOut[px].rgb;
        float3 rIndCau = gReflAlbedo[px].rgb * kGiInvPi * gReflIndirectCausticOut[px].rgb;
        finalRad += (rDirect + rIndCau) * gReflThp[px].rgb;
    }

    gFinalOutput[px] = float4(all(isfinite(finalRad)) ? max(0.f, finalRad) : float3(0.f), 1.f);
}
