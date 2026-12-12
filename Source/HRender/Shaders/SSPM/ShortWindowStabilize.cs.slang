// Short-memory temporal reconstruction. The sample count caps the blend
// weight. Camera motion and stationary updates share the same estimator.

cbuffer ShortStabilizeCB
{
    uint2 gScreenDim;
    uint  gHistoryValid;
    uint  gActive;
    uint  gStaticLock;
    float gMaxWindow;
};

Texture2D<float4>   gCurrIn;
Texture2D<float2>   gMVec;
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

// Gentle perceptual HDR compression w = 1 / (1 + Y / 3): nearly linear on diffuse midtones (Y <= 1.2)
// while bounding extreme sub-pixel specular/cutout glints (Y > 8); used identically moving and stationary.
float3 hdrToSoftYCoCg(float3 c)
{
    c = max(0.f, c);
    float w = 1.f / (1.f + stabLum(c) * (1.f / 3.f));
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
    return c / max(1.f - min(y * (1.f / 3.f), 0.9995f), 5e-4f);
}

// Strictly non-negative 4-tap bilinear fetch (zero negative lobes -> zero black undershoot dots near high-contrast edges)
float4 sampleHistoryBilinear(float2 uv)
{
    float2 p = uv * float2(gScreenDim) - 0.5f;
    int2 b = int2(floor(p));
    float2 fr = clamp(p - float2(b), 0.f, 1.f);
    int2 maxPx = int2(gScreenDim) - 1;
    float4 c00 = gHistIn[clamp(b + int2(0, 0), int2(0), maxPx)];
    float4 c10 = gHistIn[clamp(b + int2(1, 0), int2(0), maxPx)];
    float4 c01 = gHistIn[clamp(b + int2(0, 1), int2(0), maxPx)];
    float4 c11 = gHistIn[clamp(b + int2(1, 1), int2(0), maxPx)];
    float4 res = lerp(lerp(c00, c10, fr.x), lerp(c01, c11, fr.x), fr.y);
    return float4(max(0.f, res.rgb), max(1.f, res.a));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;

    float4 curr4 = gCurrIn[id.xy];
    float3 currRgb = all(isfinite(curr4.rgb)) ? max(0.f, curr4.rgb) : 0.f;

    if (gActive == 0u || gHistoryValid == 0u)
    {
        gHistOut[id.xy] = float4(currRgb, 1.f);
        gFinalOut[id.xy] = float4(currRgb, 1.f);
        return;
    }

    uint2 surf2 = gTerminalSurf[id.xy];
    bool isFoliage = (surf2.y & 0x80000000u) != 0u;
    bool isDynSurf = (surf2.y & 0x40000000u) != 0u;

    // Reuse the settled result while the camera and local geometry are static.
    if (gStaticLock != 0u && !isDynSurf)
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

    bool isPrimary = gCameraPath[id.xy].x < 1.5f;
    float4 norm4 = gTerminalNorm[id.xy];
    bool hasNorm = norm4.w > 0.f && all(isfinite(norm4.xyz));
    float3 currN = hasNorm ? normalize(norm4.xyz) : float3(0.f, 1.f, 0.f);

    float2 mvec = gMVec[id.xy];
    if (!all(isfinite(mvec))) mvec = 0.f;
    float2 prevUv = (float2(id.xy) + 0.5f) / float2(gScreenDim) + mvec;
    bool prevUvValid = all(prevUv >= 0.f) && all(prevUv < 1.f);

    float4 m1 = 0.f, m2 = 0.f;
    float3 crossMoment = 0.f;
    float mvecSpreadPx = 0.f;
    float3 coplanarYccSum = 0.f;
    float coplanarWSum = 0.f;

    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = clamp(int2(id.xy) + int2(dx, dy), int2(0), int2(gScreenDim) - 1);
            float4 qIn = gCurrIn[q];
            float3 ycc = hdrToSoftYCoCg(all(isfinite(qIn.rgb)) ? qIn.rgb : 0.f);
            float4 obs = float4(ycc, qIn.a);
            m1 += obs;
            m2 += obs * obs;
            crossMoment += ycc * qIn.a;

            float2 qMv = gMVec[q];
            if (all(isfinite(qMv)))
                mvecSpreadPx = max(mvecSpreadPx, length((qMv - mvec) * float2(gScreenDim)));

            if (!prevUvValid)
            {
                bool sameSurf = (dx == 0 && dy == 0);
                if (!sameSurf && hasNorm)
                {
                    uint2 qSurf = gTerminalSurf[q];
                    float4 qN4 = gTerminalNorm[q];
                    if (qSurf.x == surf2.x && qN4.w > 0.f && dot(normalize(qN4.xyz), currN) >= (isFoliage ? 0.45f : 0.88f))
                        sameSurf = true;
                }
                if (sameSurf)
                {
                    float kw = (dx == 0 && dy == 0) ? 2.f : 1.f;
                    coplanarYccSum += kw * ycc;
                    coplanarWSum += kw;
                }
            }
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

    float4 histSample = sampleHistoryBilinear(prevUv);
    if (!all(isfinite(histSample.rgb)))
    {
        gHistOut[id.xy] = float4(currRgb, 1.f);
        gFinalOut[id.xy] = float4(currRgb, 1.f);
        return;
    }

    bool shearOrCutout = isFoliage || isDynSurf || (mvecSpreadPx >= 0.65f);
    float4 mean = m1 * (1.f / 9.f);
    float4 variance = max(0.f, m2 * (1.f / 9.f) - mean * mean);
    float3 mu = mean.xyz;
    float3 sigma = sqrt(variance.xyz);
    float gamma = shearOrCutout ? 1.15f : (isPrimary ? 1.65f : 1.35f);

    float3 clampedHistYcc = clamp(hdrToSoftYCoCg(histSample.rgb), mu - gamma * sigma, mu + gamma * sigma);
    float3 currYcc = hdrToSoftYCoCg(currRgb);

    // Predict the local color from the diffuse texture. Bound the fit
    // between the center and mean so it cannot create a new extremum.
    float3 cov = crossMoment * (1.f / 9.f) - mu * mean.w;
    const float guideEps = 1.f / (255.f * 255.f);
    float offset = isPrimary ? (curr4.a - mean.w) / (variance.w + guideEps) : 0.f;
    float3 fit = clamp(mu + cov * offset, min(mu, currYcc), max(mu, currYcc));
    float3 delta = currYcc - clampedHistYcc;
    float residual = dot(delta, delta);
    float spatial = residual / (residual + 0.25f * dot(variance.xyz, float3(1.f)) + 1e-6f);
    currYcc = lerp(currYcc, fit, spatial);

    float nNext = min(max(histSample.a, 1.f) + 1.f, max(1.f, gMaxWindow));
    float minAlpha = shearOrCutout ? 0.24f : (isPrimary ? (1.f / max(1.f, gMaxWindow)) : 0.22f);
    float alpha = max(1.f / nNext, minAlpha);

    float3 outRgb = softYCoCgToHdr(lerp(clampedHistYcc, currYcc, alpha));
    if (!all(isfinite(outRgb))) outRgb = currRgb;

    gHistOut[id.xy] = float4(outRgb, nNext);
    gFinalOut[id.xy] = float4(outRgb, 1.f);
}
