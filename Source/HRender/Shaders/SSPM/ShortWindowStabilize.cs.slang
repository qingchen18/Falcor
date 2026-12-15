// Short-memory temporal reconstruction. The sample count caps the blend
// weight. Camera motion and stationary updates share the same estimator.

cbuffer ShortStabilizeCB
{
    uint2    gScreenDim;
    uint     gHistoryValid;
    uint     gActive;
    uint     gStaticLock;
    float    gMaxWindow;
    float2   gCameraJitter;
    uint     gMotionJitter;
    uint     gHasMeshDeform;
    float4x4 gViewProj;
    float4x4 gPrevViewProj;
};

Texture2D<float4>   gCurrIn;
Texture2D<float2>   gMVec;
Texture2D<float4>   gPosW;
Texture2D<float4>   gThp;
Texture2D<float4>   gTerminalNorm;
Texture2D<uint2>    gTerminalSurf;
Texture2D<float4>   gCameraPath;
Texture2D<float4>   gHistIn;
RWTexture2D<float4> gHistOut;
RWTexture2D<float4> gFinalOut;

float stabLum(float3 c)
{
    return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
}

// ACES-matched Karis perceptual HDR compression w = 1 / (1 + Y): linear on diffuse midtones while preventing
// 1-pixel Y > 10 sunlit grazing bevels, scissor gates, and foliage glints from overpowering shaded neighbors; used identically moving and stationary.
float3 hdrToSoftYCoCg(float3 c)
{
    c = max(0.f, c);
    float w = 1.f / (1.f + stabLum(c));
    c *= w;
    return float3(
        0.25f * c.r + 0.5f * c.g + 0.25f * c.b,
        0.5f * c.r - 0.5f * c.b,
        -0.25f * c.r + 0.5f * c.g - 0.25f * c.b);
}

float3 softYCoCgToHdr(float3 ycc)
{
    float tmp = ycc.x - ycc.z;
    float3 c = max(0.f, float3(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y));
    float y = stabLum(c);
    return c / max(1.f - min(y, 0.9995f), 5e-4f);
}

// Linear-HDR shift-invariant 5-tap Catmull-Rom / bilinear history resampling (conserving 100% energy across half-pixel shifts
// of thin specular highlights and caustic ridges without concave Karis Jensen darkening), mapped to Soft-YCoCg for variance clamping.
float4 sampleHistoryPerceptualCatmullRom(float2 uv, out float3 histYccOut)
{
    float2 texPos = uv * float2(gScreenDim) - 0.5f;
    float2 basePos = floor(texPos);
    float2 f = clamp(texPos - basePos, 0.f, 1.f);
    int2 b = int2(basePos);
    int2 maxPx = int2(gScreenDim) - 1;

    if (all(f < 1e-4f))
    {
        float4 c0 = gHistIn[clamp(b, int2(0), maxPx)];
        float3 rgb0 = all(isfinite(c0.rgb)) ? max(0.f, c0.rgb) : 0.f;
        histYccOut = hdrToSoftYCoCg(rgb0);
        return float4(rgb0, max(1.f, isfinite(c0.a) ? c0.a : 1.f));
    }

    float4 c00 = gHistIn[clamp(b + int2(0, 0), int2(0), maxPx)];
    float4 c10 = gHistIn[clamp(b + int2(1, 0), int2(0), maxPx)];
    float4 c01 = gHistIn[clamp(b + int2(0, 1), int2(0), maxPx)];
    float4 c11 = gHistIn[clamp(b + int2(1, 1), int2(0), maxPx)];

    float3 r00 = all(isfinite(c00.rgb)) ? max(0.f, c00.rgb) : 0.f;
    float3 r10 = all(isfinite(c10.rgb)) ? max(0.f, c10.rgb) : 0.f;
    float3 r01 = all(isfinite(c01.rgb)) ? max(0.f, c01.rgb) : 0.f;
    float3 r11 = all(isfinite(c11.rgb)) ? max(0.f, c11.rgb) : 0.f;

    float3 min4Lin = min(min(r00, r10), min(r01, r11));
    float3 max4Lin = max(max(r00, r10), max(r01, r11));
    float3 rBilin  = lerp(lerp(r00, r10, f.x), lerp(r01, r11, f.x), f.y);

    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3 = f * f * (-0.5f + 0.5f * f);

    float2 w12 = max(w1 + w2, 1e-4f);
    int2 p12 = b + int2(round(w2 / w12));

    float4 cm1 = gHistIn[clamp(int2(b.x - 1, p12.y), int2(0), maxPx)];
    float4 cp2 = gHistIn[clamp(int2(b.x + 2, p12.y), int2(0), maxPx)];
    float4 rm1 = gHistIn[clamp(int2(p12.x, b.y - 1), int2(0), maxPx)];
    float4 rp2 = gHistIn[clamp(int2(p12.x, b.y + 2), int2(0), maxPx)];

    float3 rm1Rgb  = all(isfinite(cm1.rgb)) ? max(0.f, cm1.rgb) : 0.f;
    float3 rp2Rgb  = all(isfinite(cp2.rgb)) ? max(0.f, cp2.rgb) : 0.f;
    float3 rrm1Rgb = all(isfinite(rm1.rgb)) ? max(0.f, rm1.rgb) : 0.f;
    float3 rrp2Rgb = all(isfinite(rp2.rgb)) ? max(0.f, rp2.rgb) : 0.f;

    float3 rCenter = lerp(lerp(r00, r10, w2.x / w12.x), lerp(r01, r11, w2.x / w12.x), w2.y / w12.y);
    float wc = w12.x * w12.y;
    float wx0 = w0.x * w12.y, wx3 = w3.x * w12.y;
    float wy0 = w12.x * w0.y, wy3 = w12.x * w3.y;
    float wTot = wc + wx0 + wx3 + wy0 + wy3;
    float3 bicubicLin = clamp((wc * rCenter + wx0 * rm1Rgb + wx3 * rp2Rgb + wy0 * rrm1Rgb + wy3 * rrp2Rgb) / max(wTot, 1e-4f), min4Lin, max4Lin);

    float minLum4 = stabLum(min4Lin);
    float maxLum4 = stabLum(max4Lin);
    float relContrast = (maxLum4 - minLum4) / (1.f + maxLum4);
    float edgeContrast = saturate((relContrast - 0.12f) * 4.0f);
    float3 outLin = max(0.f, lerp(bicubicLin, rBilin, edgeContrast));
    histYccOut = hdrToSoftYCoCg(outLin);
    float a = lerp(lerp(c00.a, c10.a, f.x), lerp(c01.a, c11.a, f.x), f.y);
    return float4(outLin, max(1.f, isfinite(a) ? a : 1.f));
}

groupshared float4 gsStabObs[10][10];
groupshared float2 gsStabMv[10][10];

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 groupId : SV_GroupID, uint3 gtId : SV_GroupThreadID, uint groupIdx : SV_GroupIndex)
{
    bool inScreen = all(id.xy < gScreenDim);
    if (gActive == 0u || gHistoryValid == 0u)
    {
        if (inScreen)
        {
            float4 c4 = gCurrIn[id.xy];
            float3 cRgb = all(isfinite(c4.rgb)) ? max(0.f, c4.rgb) : 0.f;
            gHistOut[id.xy] = float4(cRgb, 1.f);
            gFinalOut[id.xy] = float4(cRgb, 1.f);
        }
        return;
    }

    if (gStaticLock != 0u)
    {
        if (!inScreen) return;
        uint2 surfStatic = gTerminalSurf[id.xy];
        if ((surfStatic.y & 0x40000000u) == 0u)
        {
            bool nbrMoving = false;
            [unroll] for (int dy = -1; dy <= 1; ++dy)
            {
                [unroll] for (int dx = -1; dx <= 1; ++dx)
                {
                    int2 q = clamp(int2(id.xy) + int2(dx, dy), int2(0), int2(gScreenDim) - 1);
                    if ((gTerminalSurf[q].y & 0x40000000u) != 0u) nbrMoving = true;
                }
            }
            if (!nbrMoving)
            {
                float4 prev4 = gHistIn[id.xy];
                if (prev4.a > 0.f && all(isfinite(prev4.rgb)))
                {
                    gHistOut[id.xy] = prev4;
                    gFinalOut[id.xy] = float4(prev4.rgb, 1.f);
                    return;
                }
            }
        }
    }

    // Cooperative 10x10 tile preload: reduces gCurrIn/gMVec reads & hdrToSoftYCoCg evaluations from 9x/pixel to 1.56x/pixel
    int2 tileOrigin = int2(groupId.xy * 8u) - 1;
    int2 maxScreenPx = int2(gScreenDim) - 1;
    [unroll] for (uint ld = 0u; ld < 2u; ++ld)
    {
        uint idx100 = groupIdx + ld * 64u;
        if (idx100 < 100u)
        {
            uint ly = idx100 / 10u;
            uint lx = idx100 - ly * 10u;
            int2 q = clamp(tileOrigin + int2(int(lx), int(ly)), int2(0), maxScreenPx);
            float4 qIn = gCurrIn[q];
            float3 ycc = hdrToSoftYCoCg(all(isfinite(qIn.rgb)) ? qIn.rgb : 0.f);
            gsStabObs[ly][lx] = float4(ycc, qIn.a);
            float2 qMv = gMVec[q];
            gsStabMv[ly][lx] = all(isfinite(qMv)) ? qMv : 0.f;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!inScreen) return;

    float4 curr4 = gCurrIn[id.xy];
    float3 currRgb = all(isfinite(curr4.rgb)) ? max(0.f, curr4.rgb) : 0.f;
    uint2 surf2 = gTerminalSurf[id.xy];
    bool isFoliage = (surf2.y & 0x80000000u) != 0u;
    bool isDynSurf = (surf2.y & 0x40000000u) != 0u;

    bool isPrimary = gCameraPath[id.xy].x < 1.5f;
    float4 norm4 = gTerminalNorm[id.xy];
    bool hasNorm = norm4.w > 0.f && all(isfinite(norm4.xyz));
    float3 currN = hasNorm ? normalize(norm4.xyz) : float3(0.f, 1.f, 0.f);

    float2 currUv = (float2(id.xy) + 0.5f) / float2(gScreenDim);
    float2 mvec = gsStabMv[gtId.y + 1u][gtId.x + 1u];
    float2 prevUv = currUv + mvec;
    if (!isPrimary && !isDynSurf)
    {
        float4 pos4 = gPosW[id.xy];
        float3 thp = gThp[id.xy].rgb;
        if (pos4.w > 0.5f && all(isfinite(pos4.xyz)) && max(thp.r, max(thp.g, thp.b)) >= 0.35f)
        {
            float4 prevH = mul(gPrevViewProj, float4(pos4.xyz, 1.f));
            float4 currH = mul(gViewProj, float4(pos4.xyz, 1.f));
            if (all(isfinite(prevH)) && prevH.w > 1e-5f && all(isfinite(currH)) && currH.w > 1e-5f)
            {
                float3 prevNdc = prevH.xyz / prevH.w;
                float2 prevUvPin = prevNdc.xy * float2(0.5f, -0.5f) + 0.5f;
                float2 currUvPin = (currH.xy / currH.w) * float2(0.5f, -0.5f) + 0.5f;
                float refrShiftPx = length((currUvPin - currUv) * float2(gScreenDim));
                if (prevNdc.z >= 0.f && prevNdc.z <= 1.f && refrShiftPx <= 3.0f)
                {
                    // Flat glass window (refrShiftPx <= 3 px, lens magnification M ~ 1): track true 3D background parallax.
                    // Strongly curved glass jars/lenses (refrShiftPx > 3 px, M << 1) keep prevUv = currUv + mvec (glass-pinned virtual image).
                    if (length((prevUvPin - prevUv) * float2(gScreenDim)) <= 28.0f)
                        prevUv = prevUvPin;
                }
            }
        }
    }
    bool prevUvValid = all(prevUv >= 0.f) && all(prevUv < 1.f);
    bool needCompat = !prevUvValid || (isPrimary && !isFoliage);

    float4 m1All = 0.f, m2All = 0.f;
    float3 crossAll = 0.f;
    float surfWSum = 0.f;
    float mvecSpreadPx = 0.f;
    float3 coplanarYccSum = 0.f;
    float coplanarWSum = 0.f;
    float3 unjitterYccSum = 0.f;
    float unjitterWSum = 0.f;

    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            uint ly = uint(int(gtId.y) + 1 + dy);
            uint lx = uint(int(gtId.x) + 1 + dx);
            float4 obs = gsStabObs[ly][lx];
            float3 ycc = obs.xyz;
            m1All += obs;
            m2All += obs * obs;
            crossAll += ycc * obs.w;

            if (gMotionJitter != 0u)
            {
                float2 subOff = float2(dx, dy) + gCameraJitter;
                float wSub = exp(-3.3f * dot(subOff, subOff));
                unjitterYccSum += wSub * ycc;
                unjitterWSum += wSub;
            }

            if (needCompat)
            {
                bool isCenter = (dx == 0 && dy == 0);
                bool compatSurf = isCenter;
                if (!isCenter && hasNorm)
                {
                    int2 q = clamp(int2(id.xy) + int2(dx, dy), int2(0), maxScreenPx);
                    bool qIsPrimary = gCameraPath[q].x < 1.5f;
                    if (qIsPrimary == isPrimary)
                    {
                        float4 qN4 = gTerminalNorm[q];
                        if (qN4.w > 0.f && all(isfinite(qN4.xyz)))
                        {
                            float nd = dot(normalize(qN4.xyz), currN);
                            if (isFoliage)
                                compatSurf = (gTerminalSurf[q].x == surf2.x && nd >= -0.25f);
                            else
                                compatSurf = (nd >= 0.72f);
                        }
                    }
                }
                if (compatSurf)
                {
                    surfWSum += 1.f;
                    if (!prevUvValid)
                    {
                        float kw = isCenter ? 2.f : 1.f;
                        coplanarYccSum += kw * ycc;
                        coplanarWSum += kw;
                    }
                }
            }

            float2 qMv = gsStabMv[ly][lx];
            mvecSpreadPx = max(mvecSpreadPx, length((qMv - mvec) * float2(gScreenDim)));
        }
    }

    // Newly visible border pixels do not have a reprojected sample.
    if (!prevUvValid)
    {
        float3 borderRgb = (coplanarWSum > 2.5f) ? softYCoCgToHdr(coplanarYccSum / coplanarWSum) : currRgb;
        if (!all(isfinite(borderRgb))) borderRgb = currRgb;
        gHistOut[id.xy] = float4(borderRgb, 2.f);
        gFinalOut[id.xy] = float4(borderRgb, 1.f);
        return;
    }

    float3 histYcc = 0.f;
    float4 histSample = sampleHistoryPerceptualCatmullRom(prevUv, histYcc);
    if (!all(isfinite(histSample.rgb)) || !all(isfinite(histYcc)))
    {
        gHistOut[id.xy] = float4(currRgb, 1.f);
        gFinalOut[id.xy] = float4(currRgb, 1.f);
        return;
    }

    // Full 3x3 moments preserve sub-pixel anti-aliasing on thin mullions, scissor gates, and cutouts,
    // while sub-pixel jitter centering cancels frame-to-frame camera jitter offset during active motion.
    float4 mean = m1All * (1.f / 9.f);
    float4 variance = max(0.f, m2All * (1.f / 9.f) - mean * mean);
    float3 crossMean = crossAll * (1.f / 9.f);

    bool shearOrCutout = isDynSurf || (mvecSpreadPx >= 0.65f);
    float3 mu = mean.xyz;
    float3 sigma = sqrt(variance.xyz);
    float gamma = shearOrCutout ? 1.25f : (isPrimary ? 1.65f : 1.55f);
    // Prevent sigma -> 0 on spatially uniform surfaces (wider than 3x3 px) from collapsing the temporal AABB to a single point
    // and discarding smooth multi-frame history across coarse caustic/photon updates, while keeping shear/dynamic edges tight (0).
    float3 lowFreqFloor = (!shearOrCutout && gHasMeshDeform == 0u)
        ? (float3(abs(mu.x) * (isPrimary ? 0.06f : 0.24f), abs(mu.x) * (isPrimary ? 0.03f : 0.12f), abs(mu.x) * (isPrimary ? 0.03f : 0.12f))
           + (isPrimary ? float3(0.004f, 0.002f, 0.002f) : float3(0.016f, 0.008f, 0.008f)))
        : float3(0.f);
    float3 boxHalf = gamma * sigma + lowFreqFloor;

    float3 clampedHistYcc = clamp(histYcc, mu - boxHalf, mu + boxHalf);
    float3 currYcc = (gMotionJitter != 0u && unjitterWSum > 1e-5f) ? (unjitterYccSum / unjitterWSum) : hdrToSoftYCoCg(currRgb);

    if (isPrimary && !isFoliage && surfWSum >= 6.99f)
    {
        float3 cov = crossMean - mu * mean.w;
        const float guideEps = 1.f / (255.f * 255.f);
        float offset = (curr4.a - mean.w) / (variance.w + guideEps);
        float3 fit = clamp(mu + cov * offset, min(mu, currYcc), max(mu, currYcc));
        float3 delta = currYcc - clampedHistYcc;
        float residual = dot(delta, delta);
        float spatial = residual / (residual + 0.25f * dot(variance.xyz, float3(1.f)) + 1e-6f);
        currYcc = lerp(currYcc, fit, spatial);
    }

    float effMaxWin = (gHasMeshDeform != 0u)
        ? (isPrimary ? min(gMaxWindow, 3.5f) : 2.0f)
        : ((!isPrimary && !shearOrCutout) ? max(gMaxWindow, 7.5f) : max(1.f, gMaxWindow));
    float nNext = min(max(histSample.a, 1.f) + 1.f, effMaxWin);
    float minAlpha = (gHasMeshDeform != 0u && !isPrimary)
        ? 0.50f
        : (shearOrCutout ? 0.24f : (1.f / effMaxWin));
    float alpha = max(1.f / nNext, minAlpha);

    float3 outRgb = softYCoCgToHdr(lerp(clampedHistYcc, currYcc, alpha));
    if (!all(isfinite(outRgb))) outRgb = currRgb;

    gHistOut[id.xy] = float4(outRgb, nNext);
    gFinalOut[id.xy] = float4(outRgb, 1.f);
}
