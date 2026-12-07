// Scene-Update-Gated Zero-Flicker Temporal Reuse (FP32 Surface-Validated Progressive + Differential Refracted Reprojection).
// Strictly zero post-process spatial blur / NRD denoisers:
// - Regime 1 (Static Camera & Static Scene): Unclamped progressive 1/N convergence up to gMaxStaticFrames (256), then bit-exact steady lock.
// - Regime 2 (Moving Camera & Static Scene): 3D world-surface-validated gMVec reprojection for primary surfaces + differential optical-flow
//   5x5 3D world-point matching for refracted/transmissive surfaces (zero underwater boiling, zero disocclusion ghosting).
// - Regime 3 (Dynamic Geometry / Lights): Instant 1-frame snap on Caustic/Direct/Reflection + YCoCg-clamped 3-frame Indirect.

#ifndef HRENDER_FRESNEL_REFLECTION
#define HRENDER_FRESNEL_REFLECTION 0
#endif

cbuffer TemporalCB
{
    uint2 gScreenDim;
    uint gHistoryValid;
    uint gCameraMoved;
    uint gSceneDynamic;
    uint gDeterministicDirect;
    float gMaxStaticFrames;
    uint gPad0;
    float4x4 gCurrViewProj;
    float4x4 gPrevViewProj;
};

Texture2D<float4> gTerminalPos;
Texture2D<float4> gTerminalNorm;
Texture2D<uint2>  gTerminalSurf;
Texture2D<float4> gCameraPath;
Texture2D<float2> gMVec;

Texture2D<float4> gCurrIndirect;
Texture2D<float4> gCurrCaustic;
Texture2D<float4> gCurrDirect;

Texture2D<float4> gHistPosIn;
Texture2D<float4> gHistNormInstIn;
Texture2D<float4> gHistIndirectIn;
Texture2D<float4> gHistCausticIn;
Texture2D<float4> gHistDirectIn;

RWTexture2D<float4> gHistPosOut;
RWTexture2D<float4> gHistNormInstOut;
RWTexture2D<float4> gHistIndirectOut;
RWTexture2D<float4> gHistCausticOut;
RWTexture2D<float4> gHistDirectOut;

#if HRENDER_FRESNEL_REFLECTION
Texture2D<float4> gReflPos;
Texture2D<float4> gCurrReflIndirect;
Texture2D<float4> gCurrReflCaustic;
Texture2D<float4> gCurrReflDirect;
Texture2D<float4> gHistReflPosIn;
Texture2D<float4> gHistReflIn;
RWTexture2D<float4> gHistReflPosOut;
RWTexture2D<float4> gHistReflOut;
#endif

bool projectWorldToUv(float4x4 vp, float3 posW, out float2 uv)
{
    uv = 0.f;
    float4 clip = mul(vp, float4(posW, 1.f));
    if (!all(isfinite(clip)) || clip.w <= 1e-5f) return false;
    float2 ndc = clip.xy / clip.w;
    uv = ndc * float2(0.5f, -0.5f) + 0.5f;
    return all(isfinite(uv));
}

float3 rgbToYCoCg(float3 c)
{
    return float3(
        0.25f * c.r + 0.5f * c.g + 0.25f * c.b,
        0.5f * c.r - 0.5f * c.b,
        -0.25f * c.r + 0.5f * c.g - 0.25f * c.b);
}

float3 yCoCgToRgb(float3 ycc)
{
    float tmp = ycc.x - ycc.z;
    return max(0.f, float3(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y));
}

float3 clampNeighborhoodYCoCg(Texture2D<float4> currTex, int2 px, uint2 dim, float3 histRgb, float gamma)
{
    float3 m1 = 0.f;
    float3 m2 = 0.f;
    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = clamp(px + int2(dx, dy), int2(0), int2(dim) - 1);
            float3 ycc = rgbToYCoCg(max(0.f, currTex[q].rgb));
            m1 += ycc;
            m2 += ycc * ycc;
        }
    }
    float3 mu = m1 * (1.f / 9.f);
    float3 sigma = sqrt(max(0.f, m2 * (1.f / 9.f) - mu * mu));
    float3 hYcc = clamp(rgbToYCoCg(max(0.f, histRgb)), mu - gamma * sigma, mu + gamma * sigma);
    return yCoCgToRgb(hYcc);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;

    float4 pos4 = gTerminalPos[id.xy];
    float4 norm4 = gTerminalNorm[id.xy];
    uint currInst = gTerminalSurf[id.xy].x;
    bool validCurr = pos4.w > 0.5f && norm4.w > 0.f && all(isfinite(pos4.xyz)) && all(isfinite(norm4.xyz));
    float3 currN = validCurr ? normalize(norm4.xyz) : float3(0.f, 1.f, 0.f);
    float footprint = validCurr ? norm4.w : 0.01f;

    float3 cInd = max(0.f, gCurrIndirect[id.xy].rgb);
    float3 cCau = max(0.f, gCurrCaustic[id.xy].rgb);
    float3 cDir = max(0.f, gCurrDirect[id.xy].rgb);
    if (!all(isfinite(cInd))) cInd = 0.f;
    if (!all(isfinite(cCau))) cCau = 0.f;
    if (!all(isfinite(cDir))) cDir = 0.f;

#if HRENDER_FRESNEL_REFLECTION
    float4 rPos4 = gReflPos[id.xy];
    bool validRefl = rPos4.w > 0.5f && all(isfinite(rPos4.xyz));
    float3 cRefl = 0.f;
    if (validRefl)
    {
        cRefl = max(0.f, gCurrReflIndirect[id.xy].rgb) + max(0.f, gCurrReflDirect[id.xy].rgb);
        float4 rc = gCurrReflCaustic[id.xy];
        if (rc.w > 0.f) cRefl += max(0.f, rc.rgb);
        if (!all(isfinite(cRefl))) cRefl = 0.f;
    }
    gHistReflPosOut[id.xy] = validRefl ? float4(rPos4.xyz, 1.f) : float4(0.f);

    if (!validRefl || gHistoryValid == 0u || gSceneDynamic != 0u)
    {
        gHistReflOut[id.xy] = float4(cRefl, validRefl ? 1.f : 0.f);
    }
    else if (gCameraMoved == 0u)
    {
        float4 prevRPos = gHistReflPosIn[id.xy];
        float4 prevRefl = gHistReflIn[id.xy];
        if (prevRPos.w > 0.5f && prevRefl.a > 0.f && all(isfinite(prevRefl.rgb)) &&
            distance(prevRPos.xyz, rPos4.xyz) <= max(5e-3f, 1.5f * footprint))
        {
            if (prevRefl.a >= gMaxStaticFrames)
            {
                gHistReflOut[id.xy] = prevRefl;
            }
            else
            {
                float nR = min(prevRefl.a + 1.f, gMaxStaticFrames);
                gHistReflOut[id.xy] = float4(lerp(prevRefl.rgb, cRefl, 1.f / nR), nR);
            }
        }
        else
        {
            gHistReflOut[id.xy] = float4(cRefl, 1.f);
        }
    }
    else
    {
        // Moving camera on static scene: differential world-point lookup for Fresnel reflection
        float2 currPinUv, prevPinUv;
        float2 currUv = (float2(id.xy) + 0.5f) / float2(gScreenDim);
        bool matchedRefl = false;
        if (projectWorldToUv(gCurrViewProj, rPos4.xyz, currPinUv) && projectWorldToUv(gPrevViewProj, rPos4.xyz, prevPinUv))
        {
            float2 estUv = currUv + (prevPinUv - currPinUv);
            if (all(estUv >= 0.f) && all(estUv < 1.f))
            {
                int2 centerQ = int2(estUv * float2(gScreenDim));
                float rTol = max(0.025f, 3.0f * footprint);
                float3 sumR = 0.f;
                float sumLenR = 0.f;
                float wSumR = 0.f;
                [unroll] for (int dy = -1; dy <= 1; ++dy)
                {
                    [unroll] for (int dx = -1; dx <= 1; ++dx)
                    {
                        int2 q = centerQ + int2(dx, dy);
                        if (any(q < 0) || any(q >= int2(gScreenDim))) continue;
                        float4 pRPos = gHistReflPosIn[q];
                        float4 pRefl = gHistReflIn[q];
                        if (pRPos.w <= 0.5f || pRefl.a <= 0.f || !all(isfinite(pRefl.rgb))) continue;
                        float d = distance(pRPos.xyz, rPos4.xyz);
                        if (d <= rTol)
                        {
                            float w = exp(-3.f * (d * d) / (rTol * rTol));
                            sumR += w * pRefl.rgb;
                            sumLenR += w * pRefl.a;
                            wSumR += w;
                        }
                    }
                }
                if (wSumR > 1e-4f)
                {
                    float nR = min(sumLenR / wSumR + 1.f, 8.f);
                    gHistReflOut[id.xy] = float4(lerp(sumR / wSumR, cRefl, 1.f / nR), nR);
                    matchedRefl = true;
                }
            }
        }
        if (!matchedRefl)
            gHistReflOut[id.xy] = float4(cRefl, 1.f);
    }
#endif

    // Store exact integer instance ID + 1 as FP32 float (exact up to 2^24 = 16,777,216 instances; never subnormal!)
    float encodedInst = float(currInst + 1u);
    gHistPosOut[id.xy] = validCurr ? float4(pos4.xyz, 1.f) : float4(0.f);
    gHistNormInstOut[id.xy] = validCurr ? float4(currN, encodedInst) : float4(0.f);

    if (!validCurr || gHistoryValid == 0u)
    {
        gHistIndirectOut[id.xy] = float4(cInd, validCurr ? 1.f : 0.f);
        gHistCausticOut[id.xy]  = float4(cCau, validCurr ? 1.f : 0.f);
        gHistDirectOut[id.xy]   = float4(cDir, validCurr ? 1.f : 0.f);
        return;
    }

    // Regime 1: Static Camera & Static Scene -> Progressive 1/N convergence up to gMaxStaticFrames, then steady lock (0.000000 flicker)
    if (gCameraMoved == 0u && gSceneDynamic == 0u)
    {
        float4 pPos = gHistPosIn[id.xy];
        float4 pNI  = gHistNormInstIn[id.xy];
        uint pInst = pNI.w > 0.5f ? uint(pNI.w + 0.5f) : 0u;
        bool sameSurf = pPos.w > 0.5f && pInst == (currInst + 1u) && dot(pNI.xyz, currN) >= 0.985f &&
                        distance(pPos.xyz, pos4.xyz) <= max(2e-3f, 0.75f * footprint);
        if (sameSurf)
        {
            float4 hInd = gHistIndirectIn[id.xy];
            float4 hCau = gHistCausticIn[id.xy];
            float4 hDir = gHistDirectIn[id.xy];
            if (hInd.a >= gMaxStaticFrames && hCau.a >= gMaxStaticFrames && hDir.a >= gMaxStaticFrames &&
                all(isfinite(hInd.rgb)) && all(isfinite(hCau.rgb)) && all(isfinite(hDir.rgb)))
            {
                gHistIndirectOut[id.xy] = hInd;
                gHistCausticOut[id.xy]  = hCau;
                gHistDirectOut[id.xy]   = hDir;
                return;
            }
            float nI = min(max(hInd.a, 0.f) + 1.f, gMaxStaticFrames);
            float nC = min(max(hCau.a, 0.f) + 1.f, gMaxStaticFrames);
            float nD = min(max(hDir.a, 0.f) + 1.f, gMaxStaticFrames);
            gHistIndirectOut[id.xy] = float4(lerp(hInd.rgb, cInd, 1.f / nI), nI);
            gHistCausticOut[id.xy]  = float4(lerp(hCau.rgb, cCau, 1.f / nC), nC);
            gHistDirectOut[id.xy]   = float4(lerp(hDir.rgb, cDir, 1.f / nD), nD);
            return;
        }
    }

    bool isPrimary = gCameraPath[id.xy].x < 1.5f;

    // Refracted / transmissive terminal surfaces (!isPrimary)
    if (!isPrimary)
    {
        // When geometry/water or lights are dynamic, snap 1-frame immediately (zero ghosting on moving waves!)
        if (gSceneDynamic != 0u)
        {
            gHistIndirectOut[id.xy] = float4(cInd, 1.f);
            gHistCausticOut[id.xy]  = float4(cCau, 1.f);
            gHistDirectOut[id.xy]   = float4(cDir, 1.f);
            return;
        }

        // Static scene + moving camera: first-order differential optical flow + 5x5 3D world-point neighborhood match
        float2 currPinUv, prevPinUv;
        float2 currUv = (float2(id.xy) + 0.5f) / float2(gScreenDim);
        if (projectWorldToUv(gCurrViewProj, pos4.xyz, currPinUv) && projectWorldToUv(gPrevViewProj, pos4.xyz, prevPinUv))
        {
            float2 estUv = currUv + (prevPinUv - currPinUv);
            if (all(estUv >= 0.f) && all(estUv < 1.f))
            {
                int2 centerQ = int2(estUv * float2(gScreenDim));
                float worldTol = max(2.8f * footprint, 0.015f);
                float3 sumInd = 0.f, sumCau = 0.f, sumDir = 0.f;
                float sumLenI = 0.f, sumLenC = 0.f, sumLenD = 0.f;
                float wSumR = 0.f;

                [unroll] for (int dy = -2; dy <= 2; ++dy)
                {
                    [unroll] for (int dx = -2; dx <= 2; ++dx)
                    {
                        int2 q = centerQ + int2(dx, dy);
                        if (any(q < 0) || any(q >= int2(gScreenDim))) continue;
                        float4 pPos = gHistPosIn[q];
                        float4 pNI  = gHistNormInstIn[q];
                        uint pInst = pNI.w > 0.5f ? uint(pNI.w + 0.5f) : 0u;
                        if (pPos.w <= 0.5f || pInst != (currInst + 1u) || dot(pNI.xyz, currN) < 0.95f) continue;
                        float d3 = distance(pPos.xyz, pos4.xyz);
                        if (d3 <= worldTol)
                        {
                            float w = exp(-3.f * (d3 * d3) / (worldTol * worldTol));
                            float4 hI = gHistIndirectIn[q];
                            float4 hC = gHistCausticIn[q];
                            float4 hD = gHistDirectIn[q];
                            sumInd += w * hI.rgb; sumLenI += w * hI.a;
                            sumCau += w * hC.rgb; sumLenC += w * hC.a;
                            sumDir += w * hD.rgb; sumLenD += w * hD.a;
                            wSumR += w;
                        }
                    }
                }

                if (wSumR > 1e-4f)
                {
                    sumInd /= wSumR; sumLenI /= wSumR;
                    sumDir /= wSumR; sumLenD /= wSumR;
                    float nI = min(sumLenI + 1.f, 12.f);
                    gHistIndirectOut[id.xy] = float4(lerp(sumInd, cInd, 1.f / nI), nI);
                    // Keep SS-LPM caustics 100% unblurred (1-frame analytic line-pyramid + world-locked emission during motion)
                    gHistCausticOut[id.xy]  = float4(cCau, 1.f);
                    if (gDeterministicDirect != 0u)
                    {
                        gHistDirectOut[id.xy] = float4(cDir, 1.f);
                    }
                    else
                    {
                        float nD = min(sumLenD + 1.f, 8.f);
                        gHistDirectOut[id.xy] = float4(lerp(sumDir, cDir, 1.f / nD), nD);
                    }
                    return;
                }
            }
        }

        gHistIndirectOut[id.xy] = float4(cInd, 1.f);
        gHistCausticOut[id.xy]  = float4(cCau, 1.f);
        gHistDirectOut[id.xy]   = float4(cDir, 1.f);
        return;
    }

    // Regime 2 & 3: Surface-validated gMVec bilinear reprojection for primary surfaces
    float2 mvec = gMVec[id.xy];
    if (!all(isfinite(mvec))) mvec = 0.f;
    float2 prevUv = (float2(id.xy) + 0.5f) / float2(gScreenDim) + mvec;
    if (any(prevUv < 0.f) || any(prevUv >= 1.f))
    {
        gHistIndirectOut[id.xy] = float4(cInd, 1.f);
        gHistCausticOut[id.xy]  = float4(cCau, 1.f);
        gHistDirectOut[id.xy]   = float4(cDir, 1.f);
        return;
    }

    float2 g = prevUv * float2(gScreenDim) - 0.5f;
    int2 b = int2(floor(g));
    float2 f = clamp(g - float2(b), 0.f, 1.f);

    float3 accInd = 0.f, accCau = 0.f, accDir = 0.f;
    float lenInd = 0.f, lenCau = 0.f, lenDir = 0.f;
    float wSum = 0.f;
    float planeLimit = max(2.5f * footprint, 0.015f);
    float worldLimit = max(4.0f * footprint, 0.035f);

    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 q = clamp(b + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gScreenDim) - 1);
        float4 pPos = gHistPosIn[q];
        float4 pNI  = gHistNormInstIn[q];
        uint pInst = pNI.w > 0.5f ? uint(pNI.w + 0.5f) : 0u;
        bool geomMatch = pPos.w > 0.5f && pInst == (currInst + 1u) && dot(pNI.xyz, currN) >= 0.90f &&
                         abs(dot(pos4.xyz - pPos.xyz, currN)) <= planeLimit &&
                         (gSceneDynamic != 0u || distance(pos4.xyz, pPos.xyz) <= worldLimit);
        if (geomMatch)
        {
            float w = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
            float4 hI = gHistIndirectIn[q];
            float4 hC = gHistCausticIn[q];
            float4 hD = gHistDirectIn[q];
            accInd += w * hI.rgb; lenInd += w * hI.a;
            accCau += w * hC.rgb; lenCau += w * hC.a;
            accDir += w * hD.rgb; lenDir += w * hD.a;
            wSum += w;
        }
    }

    if (wSum <= 1e-4f)
    {
        gHistIndirectOut[id.xy] = float4(cInd, 1.f);
        gHistCausticOut[id.xy]  = float4(cCau, 1.f);
        gHistDirectOut[id.xy]   = float4(cDir, 1.f);
        return;
    }

    accInd /= wSum; lenInd /= wSum;
    accCau /= wSum; lenCau /= wSum;
    accDir /= wSum; lenDir /= wSum;

    if (gSceneDynamic != 0u)
    {
        // Dynamic scene / light changes: fast YCoCg-clamped adaptation on indirect, instant 1-frame snap on caustics & direct
        float3 clampedInd = clampNeighborhoodYCoCg(gCurrIndirect, int2(id.xy), gScreenDim, accInd, 1.5f);
        float nI = min(lenInd + 1.f, 3.f);
        gHistIndirectOut[id.xy] = float4(lerp(clampedInd, cInd, 1.f / nI), nI);
        gHistCausticOut[id.xy]  = float4(cCau, 1.f);
        if (gDeterministicDirect != 0u)
        {
            gHistDirectOut[id.xy] = float4(cDir, 1.f);
        }
        else
        {
            float3 clampedDir = clampNeighborhoodYCoCg(gCurrDirect, int2(id.xy), gScreenDim, accDir, 2.0f);
            float nD = min(lenDir + 1.f, 3.f);
            gHistDirectOut[id.xy] = float4(lerp(clampedDir, cDir, 1.f / nD), nD);
        }
    }
    else
    {
        // Static scene + moving camera: 3D world-validated Indirect & Direct reprojection; crisp 1-frame SS-LPM Caustics (zero motion blur)
        float nI = min(lenInd + 1.f, 20.f);
        gHistIndirectOut[id.xy] = float4(lerp(accInd, cInd, 1.f / nI), nI);
        gHistCausticOut[id.xy]  = float4(cCau, 1.f);

        if (gDeterministicDirect != 0u)
        {
            gHistDirectOut[id.xy] = float4(cDir, 1.f);
        }
        else
        {
            float nD = min(lenDir + 1.f, 12.f);
            gHistDirectOut[id.xy] = float4(lerp(accDir, cDir, 1.f / nD), nD);
        }
    }
}
