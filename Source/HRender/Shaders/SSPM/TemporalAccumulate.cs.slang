// Scene-Update-Gated Zero-Boiling Spatiotemporal Reuse + Stochastic Direct Demodulated Edge-Stopping Filter.
// - Deterministic scenes (<=4 Point/Directional lights): 100% crisp unclamped direct, progressive N_max=32 static convergence.
// - Many-light / Emissive / Sky scenes: demodulated perceptual log(1+x) outlier-gated temporal + 3-pass bilateral A-Trous cleanup.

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
    uint gFilterStep;
    uint gDemodInput;
    uint gRemodOutput;
};

Texture2D<float4> gTerminalPos;
Texture2D<float4> gTerminalNorm;
Texture2D<uint2>  gTerminalSurf;
Texture2D<float4> gCameraPath;
Texture2D<float2> gMVec;
Texture2D<float4> gAlbedo;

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

Texture2D<float4>   gDirectFilterIn;
RWTexture2D<float4> gDirectFilterOut;

#if HRENDER_FRESNEL_REFLECTION
Texture2D<float4> gReflPos;
Texture2D<float4> gCurrReflIndirect;
Texture2D<float4> gCurrReflCaustic;
Texture2D<float4> gCurrReflDirect;
Texture2D<float4> gHistReflIn;
RWTexture2D<float4> gHistReflOut;
#endif

float3 toLog1p(float3 c)
{
    return log(1.f + max(c, 0.f));
}

float3 fromLog1p(float3 lc)
{
    return max(exp(lc) - 1.f, 0.f);
}

float3 getDemodScale(int2 px)
{
    float3 a = gAlbedo[px].rgb;
    if (!all(isfinite(a))) a = 0.f;
    return max(a, float3(0.04f));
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

void computeCompatibleDirectLogMoments(int2 px, float3 posP, float3 normP, float fpW, out float3 muLog, out float3 sigLog)
{
    float3 m1 = 0.f, m2 = 0.f;
    float cnt = 0.f;
    float planeTol = max(0.02f, 4.5f * fpW);
    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = clamp(px + int2(dx, dy), int2(0), int2(gScreenDim) - 1);
            float4 qPos = gTerminalPos[q];
            float4 qNorm = gTerminalNorm[q];
            if (qPos.w <= 0.5f || qNorm.w <= 0.f) continue;
            if (dx != 0 || dy != 0)
            {
                float3 nQ = normalize(qNorm.xyz);
                if (dot(normP, nQ) < 0.75f) continue;
                if (abs(dot(qPos.xyz - posP, normP)) > planeTol) continue;
            }
            float3 rawQ = gCurrDirect[q].rgb;
            if (!all(isfinite(rawQ))) rawQ = 0.f;
            float3 ld = toLog1p(max(0.f, rawQ) / getDemodScale(q));
            m1 += ld;
            m2 += ld * ld;
            cnt += 1.f;
        }
    }
    float invN = 1.f / max(cnt, 1.f);
    muLog = m1 * invN;
    sigLog = sqrt(max(0.f, m2 * invN - muLog * muLog));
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

    float3 m1Dir = 0.f, sigDir = 0.f;
    if (validCurr && gDeterministicDirect == 0u)
    {
        cDir /= getDemodScale(int2(id.xy));
        computeCompatibleDirectLogMoments(int2(id.xy), pos4.xyz, currN, footprint, m1Dir, sigDir);
        // Cap only extreme >15x single-pixel bulb singularities without zero-clamping valid sky canyon samples!
        cDir = fromLog1p(min(toLog1p(cDir), max(m1Dir + 3.5f * sigDir + 1.4f, 2.8f)));
    }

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
    if (!validRefl || gHistoryValid == 0u || gCameraMoved != 0u || gSceneDynamic != 0u)
    {
        gHistReflOut[id.xy] = float4(cRefl, validRefl ? 1.f : 0.f);
    }
    else
    {
        float4 prevRefl = gHistReflIn[id.xy];
        if (prevRefl.a > 0.f && all(isfinite(prevRefl.rgb)))
        {
            float nR = min(prevRefl.a + 1.f, gMaxStaticFrames);
            gHistReflOut[id.xy] = float4(lerp(prevRefl.rgb, cRefl, 1.f / nR), nR);
        }
        else
        {
            gHistReflOut[id.xy] = float4(cRefl, 1.f);
        }
    }
#endif

    gHistPosOut[id.xy] = validCurr ? float4(pos4.xyz, 1.f) : float4(0.f);
    gHistNormInstOut[id.xy] = validCurr ? float4(currN, asfloat(currInst + 1u)) : float4(0.f);

    if (!validCurr || gHistoryValid == 0u)
    {
        gHistIndirectOut[id.xy] = float4(cInd, validCurr ? 1.f : 0.f);
        gHistCausticOut[id.xy]  = float4(cCau, validCurr ? 1.f : 0.f);
        gHistDirectOut[id.xy]   = float4(cDir, validCurr ? 1.f : 0.f);
        return;
    }

    // Regime 1: Static Camera & Static Scene -> Progressive convergence up to N_max (0 boiling!)
    if (gCameraMoved == 0u && gSceneDynamic == 0u)
    {
        float4 pPos = gHistPosIn[id.xy];
        float4 pNI  = gHistNormInstIn[id.xy];
        uint pInst = asuint(pNI.w);
        bool sameSurf = pPos.w > 0.5f && pInst == (currInst + 1u) && dot(pNI.xyz, currN) >= 0.985f &&
                        distance(pPos.xyz, pos4.xyz) <= max(2e-3f, 0.75f * footprint);
        if (sameSurf)
        {
            float4 hInd = gHistIndirectIn[id.xy];
            float4 hCau = gHistCausticIn[id.xy];
            float4 hDir = gHistDirectIn[id.xy];
            float nI = min(max(hInd.a, 0.f) + 1.f, gMaxStaticFrames);
            float nC = min(max(hCau.a, 0.f) + 1.f, gMaxStaticFrames);
            float nD = min(max(hDir.a, 0.f) + 1.f, gMaxStaticFrames);
            gHistIndirectOut[id.xy] = float4(lerp(hInd.rgb, cInd, 1.f / nI), nI);
            gHistCausticOut[id.xy]  = float4(lerp(hCau.rgb, cCau, 1.f / nC), nC);
            // Unclamped unbiased progressive integration on static camera & static scene preserves 100% sky-canyon energy!
            gHistDirectOut[id.xy]   = float4(lerp(hDir.rgb, cDir, 1.f / nD), nD);
            return;
        }
    }

    // Refracted/reflected paths under camera motion or dynamic scene: instant 1-frame response (0 ghosting!)
    bool isPrimary = gCameraPath[id.xy].x < 1.5f;
    if (!isPrimary)
    {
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

    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 q = clamp(b + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gScreenDim) - 1);
        float4 pPos = gHistPosIn[q];
        float4 pNI  = gHistNormInstIn[q];
        if (pPos.w > 0.5f && asuint(pNI.w) == (currInst + 1u) && dot(pNI.xyz, currN) >= 0.90f &&
            abs(dot(pos4.xyz - pPos.xyz, currN)) <= planeLimit)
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
            float3 hDirClamped = fromLog1p(clamp(toLog1p(accDir), m1Dir - 2.0f * sigDir - 0.06f, m1Dir + 2.0f * sigDir + 0.06f));
            float nD = min(lenDir + 1.f, 4.f);
            gHistDirectOut[id.xy] = float4(lerp(hDirClamped, cDir, 1.f / nD), nD);
        }
    }
    else
    {
        float3 clampedInd = clampNeighborhoodYCoCg(gCurrIndirect, int2(id.xy), gScreenDim, accInd, 2.5f);
        float nI = min(lenInd + 1.f, 16.f);
        float nC = min(lenCau + 1.f, 6.f);
        gHistIndirectOut[id.xy] = float4(lerp(clampedInd, cInd, 1.f / nI), nI);
        gHistCausticOut[id.xy]  = float4(lerp(accCau, cCau, 1.f / nC), nC);

        if (gDeterministicDirect != 0u)
        {
            gHistDirectOut[id.xy] = float4(cDir, 1.f);
        }
        else
        {
            float3 hDirClamped = fromLog1p(clamp(toLog1p(accDir), m1Dir - 2.5f * sigDir - 0.08f, m1Dir + 2.5f * sigDir + 0.08f));
            float nD = min(lenDir + 1.f, 12.f);
            gHistDirectOut[id.xy] = float4(lerp(hDirClamped, cDir, 1.f / nD), nD);
        }
    }
}

// Edge-stopping bilateral A-Trous spatial cleanup on demodulated stochastic Direct (0.00 ms on deterministic scenes!).
[numthreads(8, 8, 1)]
void csFilterStochasticDirect(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;
    float4 pos4 = gTerminalPos[id.xy];
    float4 norm4 = gTerminalNorm[id.xy];
    if (pos4.w <= 0.5f || norm4.w <= 0.f || !all(isfinite(pos4.xyz)) || !all(isfinite(norm4.xyz)))
    {
        gDirectFilterOut[id.xy] = 0.f;
        return;
    }

    float3 normP = normalize(norm4.xyz);
    float fpW = norm4.w;
    float4 center4 = gDirectFilterIn[id.xy];
    float3 centerDemod = max(0.f, center4.rgb);
    float histLen = max(1.f, center4.a);
    if (gDemodInput != 0u)
    {
        centerDemod /= getDemodScale(int2(id.xy));
        histLen = 1.f;
        float3 m1, sig;
        computeCompatibleDirectLogMoments(int2(id.xy), pos4.xyz, normP, fpW, m1, sig);
        centerDemod = fromLog1p(min(toLog1p(centerDemod), m1 + 2.2f * sig + 0.25f));
    }

    // Measure local 3x3 compatible log-variance so clean sunlit shadows stay razor-sharp while noisy many-light shadows smooth cleanly!
    float3 m1 = 0.f, m2 = 0.f;
    float vCnt = 0.f;
    float baseTol = max(0.015f, 3.5f * fpW * float(gFilterStep));
    [unroll] for (int vy = -1; vy <= 1; ++vy)
    {
        [unroll] for (int vx = -1; vx <= 1; ++vx)
        {
            int2 vq = clamp(int2(id.xy) + int2(vx, vy) * int(gFilterStep), int2(0), int2(gScreenDim) - 1);
            float4 qP = gTerminalPos[vq];
            float4 qN = gTerminalNorm[vq];
            if (qP.w <= 0.5f || qN.w <= 0.f) continue;
            if (dot(normP, normalize(qN.xyz)) < 0.80f) continue;
            if (abs(dot(qP.xyz - pos4.xyz, normP)) > baseTol) continue;
            float3 qVal = max(0.f, gDirectFilterIn[vq].rgb);
            if (gDemodInput != 0u) qVal /= getDemodScale(vq);
            float3 lq = toLog1p(qVal);
            m1 += lq; m2 += lq * lq; vCnt += 1.f;
        }
    }
    float invVCnt = 1.f / max(vCnt, 1.f);
    m1 *= invVCnt;
    float3 sigV = sqrt(max(0.f, m2 * invVCnt - m1 * m1));
    float localVar = max(sigV.x, max(sigV.y, sigV.z));

    static const float kw[3] = { 0.25f, 0.50f, 0.25f };
    float3 centerLog = toLog1p(centerDemod);
    float lumPhi = max(0.22f, localVar * 2.2f + (histLen < 4.f ? 0.45f : 0.12f));

    float3 sumD = 0.f;
    float wSum = 0.f;
    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = int2(id.xy) + int2(dx, dy) * int(gFilterStep);
            if (any(q < 0) || any(q >= int2(gScreenDim))) continue;
            float4 qPos = gTerminalPos[q];
            float4 qNorm = gTerminalNorm[q];
            if (qPos.w <= 0.5f || qNorm.w <= 0.f) continue;

            float3 nQ = normalize(qNorm.xyz);
            float wNorm = pow(saturate(dot(normP, nQ)), 24.f);
            if (wNorm <= 0.02f) continue;

            float pDist = abs(dot(qPos.xyz - pos4.xyz, normP));
            if (pDist > baseTol) continue;
            float wPlane = saturate(1.f - pDist / baseTol);

            float3 qVal = max(0.f, gDirectFilterIn[q].rgb);
            if (gDemodInput != 0u)
            {
                qVal /= getDemodScale(q);
                qVal = fromLog1p(min(toLog1p(qVal), m1 + 2.5f * sigV + 0.30f));
            }
            float lDiff = length(toLog1p(qVal) - centerLog);
            float wLum = (dx == 0 && dy == 0) ? 1.f : exp(-lDiff / lumPhi);

            float w = kw[dx + 1] * kw[dy + 1] * wNorm * wPlane * wLum;
            sumD += w * qVal;
            wSum += w;
        }
    }

    float3 filtered = wSum > 1e-5f ? (sumD / wSum) : centerDemod;
    float blendAmt = saturate((localVar - 0.05f) * 3.5f + (histLen < 4.f ? 0.65f : 0.f));
    float3 outVal = lerp(centerDemod, filtered, blendAmt);
    if (gRemodOutput != 0u)
        outVal *= getDemodScale(int2(id.xy));

    gDirectFilterOut[id.xy] = float4(max(0.f, outVal), histLen);
}
