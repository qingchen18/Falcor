// Minimal Scene-Update-Gated FP32 Temporal Accumulation (Zero Curved-Lens Optical-Flow Patches, Zero Spatial Blur).
// - Static Camera & Static Scene: In-place pixel-exact 1/N progressive convergence up to gMaxStaticFrames (256), then steady lock.
// - Moving Camera / Dynamic Scene:
//   * Caustics (SS-LPM), Refracted (!isPrimary), and Reflected (Refl) output current-frame results directly (N = 1, zero motion blur, zero ghosting).
//   * Only primary-view surfaces (isPrimary, exact pinhole gMVec) perform 4-tap surface-validated bilinear temporal accumulation.

#ifndef HRENDER_FRESNEL_REFLECTION
#define HRENDER_FRESNEL_REFLECTION 0
#endif

cbuffer TemporalCB
{
    uint2 gScreenDim;
    uint  gHistoryValid;
    uint  gCameraMoved;
    uint  gSceneDynamic;
    uint  gDeterministicDirect;
    uint  gDeferStaticToFinalTaa;
    float gMaxStaticFrames;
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
Texture2D<float4>   gReflPos;
Texture2D<float4>   gCurrReflIndirect;
Texture2D<float4>   gCurrReflCaustic;
Texture2D<float4>   gCurrReflDirect;
Texture2D<float4>   gHistReflIn;
RWTexture2D<float4> gHistReflOut;
#endif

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
    float3 m1 = 0.f, m2 = 0.f;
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
    return yCoCgToRgb(clamp(rgbToYCoCg(max(0.f, histRgb)), mu - gamma * sigma, mu + gamma * sigma));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;

    float4 pos4 = gTerminalPos[id.xy];
    float4 norm4 = gTerminalNorm[id.xy];
    uint2 surf2 = gTerminalSurf[id.xy];
    uint currInst = surf2.x;
    bool isFoliage = (surf2.y & 0x80000000u) != 0u;
    bool isDynSurf = (gSceneDynamic != 0u) || ((surf2.y & 0x40000000u) != 0u);
    bool validCurr = pos4.w > 0.5f && norm4.w > 0.f && all(isfinite(pos4.xyz)) && all(isfinite(norm4.xyz));
    float3 currN = validCurr ? normalize(norm4.xyz) : float3(0.f, 1.f, 0.f);
    float footprint = validCurr ? norm4.w : 0.01f;

    float4 cau4 = gCurrCaustic[id.xy];
    float4 rawInd4 = gCurrIndirect[id.xy];
    float3 cInd = max(0.f, rawInd4.rgb);
    float3 cCau = max(0.f, cau4.rgb);
    float  cCauNeff = isfinite(cau4.a) ? max(0.f, cau4.a - 1.f) : 255.f;
    float3 cDir = max(0.f, gCurrDirect[id.xy].rgb);
    if (!all(isfinite(cInd))) cInd = 0.f;
    if (!all(isfinite(cCau))) cCau = 0.f;
    if (!all(isfinite(cDir))) cDir = 0.f;

    bool isPrimary = gCameraPath[id.xy].x < 1.5f;
    float2 mvec = gMVec[id.xy];
    if (!all(isfinite(mvec))) mvec = 0.f;
    float2 prevUv = (float2(id.xy) + 0.5f) / float2(gScreenDim) + mvec;
    bool prevUvValid = all(prevUv >= 0.f) && all(prevUv < 1.f);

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
    if (!validRefl || gHistoryValid == 0u)
    {
        gHistReflOut[id.xy] = float4(cRefl, validRefl ? 1.f : 0.f);
    }
    else if (gCameraMoved == 0u && !isDynSurf)
    {
        if (gDeferStaticToFinalTaa != 0u)
        {
            gHistReflOut[id.xy] = float4(cRefl, 1.f);
        }
        else
        {
            float4 prevRefl = gHistReflIn[id.xy];
            if (prevRefl.a >= gMaxStaticFrames && all(isfinite(prevRefl.rgb)))
                gHistReflOut[id.xy] = prevRefl;
            else if (prevRefl.a > 0.f && all(isfinite(prevRefl.rgb)))
            {
                float nR = min(prevRefl.a + 1.f, gMaxStaticFrames);
                gHistReflOut[id.xy] = float4(lerp(prevRefl.rgb, cRefl, 1.f / nR), nR);
            }
            else
                gHistReflOut[id.xy] = float4(cRefl, 1.f);
        }
    }
    else if (gDeterministicDirect == 0u && !isDynSurf && prevUvValid)
    {
        int2 qR = clamp(int2(prevUv * float2(gScreenDim)), int2(0), int2(gScreenDim) - 1);
        float4 prevRefl = gHistReflIn[qR];
        if (prevRefl.a > 0.5f && all(isfinite(prevRefl.rgb)))
        {
            float3 m1R = 0.f, m2R = 0.f;
            [unroll] for (int dy = -1; dy <= 1; ++dy)
            {
                [unroll] for (int dx = -1; dx <= 1; ++dx)
                {
                    int2 qN = clamp(int2(id.xy) + int2(dx, dy), int2(0), int2(gScreenDim) - 1);
                    float3 nR = max(0.f, gCurrReflIndirect[qN].rgb) + max(0.f, gCurrReflDirect[qN].rgb);
                    float4 rcN = gCurrReflCaustic[qN];
                    if (rcN.w > 0.f) nR += max(0.f, rcN.rgb);
                    float3 yccR = rgbToYCoCg(nR);
                    m1R += yccR;
                    m2R += yccR * yccR;
                }
            }
            float3 muR = m1R * (1.f / 9.f);
            float3 sigR = sqrt(max(0.f, m2R * (1.f / 9.f) - muR * muR));
            float3 clampedR = yCoCgToRgb(clamp(rgbToYCoCg(max(0.f, prevRefl.rgb)), muR - 1.5f * sigR, muR + 1.5f * sigR));
            float nR = min(prevRefl.a + 1.f, 6.f);
            gHistReflOut[id.xy] = float4(lerp(clampedR, cRefl, 1.f / nR), nR);
        }
        else
        {
            gHistReflOut[id.xy] = float4(cRefl, 1.f);
        }
    }
    else
    {
        gHistReflOut[id.xy] = float4(cRefl, 1.f);
    }
#endif

    float encodedInst = float(currInst + 1u) * (isPrimary ? 1.f : -1.f);
    gHistPosOut[id.xy] = validCurr ? float4(pos4.xyz, 1.f) : float4(0.f);
    gHistNormInstOut[id.xy] = validCurr ? float4(currN, encodedInst) : float4(0.f);

    if (!validCurr || gHistoryValid == 0u)
    {
        float missIndAlpha = (!validCurr && isfinite(rawInd4.a) && rawInd4.a > 0.f) ? rawInd4.a : 0.f;
        gHistIndirectOut[id.xy] = float4(cInd, validCurr ? 1.f : missIndAlpha);
        gHistCausticOut[id.xy]  = float4(cCau, validCurr ? 1.f : 0.f);
        gHistDirectOut[id.xy]   = float4(cDir, validCurr ? 1.f : 0.f);
        return;
    }

    // Regime 1: Static Camera & Static Scene -> When FinalTAA handles 256x Halton SSAA on finalOutput, avoid cascaded 1/N double-averaging;
    // otherwise perform pixel-exact in-place 1/N convergence up to gMaxStaticFrames, then lock.
    if (gCameraMoved == 0u && !isDynSurf)
    {
        if (gDeferStaticToFinalTaa != 0u)
        {
            gHistIndirectOut[id.xy] = float4(cInd, 1.f);
            gHistCausticOut[id.xy]  = float4(cCau, 1.f);
            gHistDirectOut[id.xy]   = float4(cDir, 1.f);
            return;
        }
        float4 pPos = gHistPosIn[id.xy];
        float4 pNI  = gHistNormInstIn[id.xy];
        uint pInst = abs(pNI.w) > 0.5f ? uint(abs(pNI.w) + 0.5f) : 0u;
        bool sameSurf = pPos.w > 0.5f && ((pNI.w > 0.f) == isPrimary) && pInst == (currInst + 1u) && dot(pNI.xyz, currN) >= 0.985f &&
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

    // Regime 2: Moving Camera or Dynamic Scene
    // Deterministic caustic scenes (WaterBox, Courtyard Pool, Glass Lens) keep N = 1 on !isPrimary;
    // Stochastic many-light / envmap scenes reproject !isPrimary along the exact front-interface gMVec with YCoCg variance clamping.
    if (!isPrimary)
    {
        gHistCausticOut[id.xy] = float4(cCau, 1.f);
        if (gDeterministicDirect != 0u || isDynSurf || !prevUvValid)
        {
            gHistIndirectOut[id.xy] = float4(cInd, 1.f);
            gHistDirectOut[id.xy]   = float4(cDir, 1.f);
            return;
        }

        float2 gG = prevUv * float2(gScreenDim) - 0.5f;
        int2 bG = int2(floor(gG));
        float2 fG = clamp(gG - float2(bG), 0.f, 1.f);
        float3 accIndG = 0.f, accDirG = 0.f;
        float lenIndG = 0.f, lenDirG = 0.f, wSumG = 0.f;
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            int2 q = clamp(bG + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gScreenDim) - 1);
            float4 pPos = gHistPosIn[q];
            float4 pNI  = gHistNormInstIn[q];
            if (pPos.w > 0.5f && pNI.w < -0.5f)
            {
                float w = ((k & 1u) ? fG.x : (1.f - fG.x)) * ((k & 2u) ? fG.y : (1.f - fG.y));
                float4 hI = gHistIndirectIn[q];
                float4 hD = gHistDirectIn[q];
                accIndG += w * hI.rgb; lenIndG += w * hI.a;
                accDirG += w * hD.rgb; lenDirG += w * hD.a;
                wSumG += w;
            }
        }
        if (wSumG <= 1e-4f)
        {
            gHistIndirectOut[id.xy] = float4(cInd, 1.f);
            gHistDirectOut[id.xy]   = float4(cDir, 1.f);
            return;
        }
        accIndG /= wSumG; lenIndG /= wSumG;
        accDirG /= wSumG; lenDirG /= wSumG;
        float3 clampedIndG = clampNeighborhoodYCoCg(gCurrIndirect, int2(id.xy), gScreenDim, accIndG, 1.6f);
        float3 clampedDirG = clampNeighborhoodYCoCg(gCurrDirect, int2(id.xy), gScreenDim, accDirG, 1.45f);
        float nIG = min(lenIndG + 1.f, 10.f);
        float nDG = min(lenDirG + 1.f, 6.f);
        gHistIndirectOut[id.xy] = float4(lerp(clampedIndG, cInd, 1.f / nIG), nIG);
        gHistDirectOut[id.xy]   = float4(lerp(clampedDirG, cDir, 1.f / nDG), nDG);
        return;
    }

    // Primary-view surfaces: standard 4-tap gMVec surface-validated bilinear reprojection
    if (!prevUvValid)
    {
        gHistIndirectOut[id.xy] = float4(cInd, 1.f);
        gHistCausticOut[id.xy]  = float4(cCau, 1.f);
        gHistDirectOut[id.xy]   = float4(cDir, 1.f);
        return;
    }

    float2 g = prevUv * float2(gScreenDim) - 0.5f;
    int2 b = int2(floor(g));
    float2 f = clamp(g - float2(b), 0.f, 1.f);

    float3 accInd = 0.f, accDir = 0.f, accCau = 0.f;
    float lenInd = 0.f, lenDir = 0.f, lenCau = 0.f;
    float wSum = 0.f;
    float planeLimit = max(2.5f * footprint, 0.015f);
    float worldLimit = max(4.0f * footprint, 0.04f);

    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 q = clamp(b + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gScreenDim) - 1);
        float4 pPos = gHistPosIn[q];
        float4 pNI  = gHistNormInstIn[q];
        uint pInst = pNI.w > 0.5f ? uint(pNI.w + 0.5f) : 0u;
        float distW = distance(pos4.xyz, pPos.xyz);
        bool normalAndPlaneOk = isFoliage
            ? (dot(pNI.xyz, currN) >= 0.65f && distW <= max(2.2f * footprint, 0.035f))
            : (dot(pNI.xyz, currN) >= 0.88f && abs(dot(pos4.xyz - pPos.xyz, currN)) <= planeLimit &&
               (isDynSurf || distW <= worldLimit));
        bool geomMatch = pPos.w > 0.5f && pInst == (currInst + 1u) && normalAndPlaneOk;
        if (geomMatch)
        {
            float w = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
            float4 hI = gHistIndirectIn[q];
            float4 hD = gHistDirectIn[q];
            float4 hC = gHistCausticIn[q];
            accInd += w * hI.rgb; lenInd += w * hI.a;
            accDir += w * hD.rgb; lenDir += w * hD.a;
            accCau += w * hC.rgb; lenCau += w * hC.a;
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
    accDir /= wSum; lenDir /= wSum;
    accCau /= wSum; lenCau /= wSum;

    // Dense caustics (Waterbox / Courtyard Pool, neff >= 32) stay 1-frame razor-sharp;
    // ultra-sparse many-light caustics on primary surfaces (Bistro plates/shelves, neff < 32) use bounded gMVec stabilization.
    if (isDynSurf || isFoliage || cCauNeff >= 32.f)
    {
        gHistCausticOut[id.xy] = float4(cCau, 1.f);
    }
    else
    {
        float maxNCau = lerp(12.f, 1.f, saturate(cCauNeff / 32.f));
        float3 clampedCau = clampNeighborhoodYCoCg(gCurrCaustic, int2(id.xy), gScreenDim, accCau, 2.6f);
        float nC = min(lenCau + 1.f, maxNCau);
        gHistCausticOut[id.xy] = float4(lerp(clampedCau, cCau, 1.f / nC), nC);
    }

    if (isDynSurf)
    {
        float3 clampedInd = clampNeighborhoodYCoCg(gCurrIndirect, int2(id.xy), gScreenDim, accInd, 1.5f);
        float nI = min(lenInd + 1.f, 3.f);
        gHistIndirectOut[id.xy] = float4(lerp(clampedInd, cInd, 1.f / nI), nI);
        if (gDeterministicDirect != 0u)
        {
            gHistDirectOut[id.xy] = float4(cDir, 1.f);
        }
        else
        {
            float3 clampedDir = clampNeighborhoodYCoCg(gCurrDirect, int2(id.xy), gScreenDim, accDir, 2.0f);
            float nD = min(lenDir + 1.f, 2.f);
            gHistDirectOut[id.xy] = float4(lerp(clampedDir, cDir, 1.f / nD), nD);
        }
    }
    else
    {
        float nI = min(lenInd + 1.f, 24.f);
        gHistIndirectOut[id.xy] = float4(lerp(accInd, cInd, 1.f / nI), nI);
        if (gDeterministicDirect != 0u)
        {
            gHistDirectOut[id.xy] = float4(cDir, 1.f);
        }
        else
        {
            float3 clampedDir = clampNeighborhoodYCoCg(gCurrDirect, int2(id.xy), gScreenDim, accDir, isFoliage ? 2.2f : 3.5f);
            float nD = min(lenDir + 1.f, 10.f);
            gHistDirectOut[id.xy] = float4(lerp(clampedDir, cDir, 1.f / nD), nD);
        }
    }
}
