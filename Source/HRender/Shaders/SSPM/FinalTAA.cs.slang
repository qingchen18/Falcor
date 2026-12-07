// Final Post-Composition Temporal Anti-Aliasing & Stationary 256-Sample Progressive Supersampling (Zero Spatial Blur, Zero NRD).
// - Stationary Camera & Static Scene: Exact linear 1/N progressive integration of Halton(2,3)-jittered finalOutput up to
//   gMaxStaticFrames (256), then steady lock (bit-identical RMS = 0.000000 at steady state, true 256x SSAA on geometry & foliage).
// - Moving Camera:
//   * Refracted/water interior pixels (!isPrimary) or deterministic cutaway scenes pass through unblurred at N = 1
//     (preserving razor-sharp moving underwater caustics).
//   * Primary pixels (and 1-pixel glass silhouette borders) use sharp 5-tap Bicubic Catmull-Rom gMVec reprojection with
//     Karis perceptual 1/(1+Y) YCoCg neighborhood variance clipping to eliminate distant building jaggies & foliage strobing.

cbuffer FinalTaaCB
{
    uint2 gScreenDim;
    uint  gHistoryValid;
    uint  gCameraMoved;
    uint  gSceneDynamic;
    uint  gJitterMotionActive;
    float gMaxStaticFrames;
};

Texture2D<float4>   gCurrFinalIn;
Texture2D<float2>   gMVec;
Texture2D<float4>   gCameraPath;
Texture2D<uint2>    gTerminalSurf;
Texture2D<float4>   gTaaHistIn;
RWTexture2D<float4> gTaaHistOut;
RWTexture2D<float4> gFinalOut;

float taaLum(float3 c)
{
    return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
}

// Karis perceptual HDR tone compression prevents bright background walls behind alpha-tested leaves from dominating sub-pixel averages
float3 hdrToPerceptualYCoCg(float3 c)
{
    c = max(0.f, c);
    float w = 1.f / (1.f + taaLum(c));
    c *= w;
    return float3(
        0.25f * c.r + 0.5f * c.g + 0.25f * c.b,
        0.5f * c.r - 0.5f * c.b,
        -0.25f * c.r + 0.5f * c.g - 0.25f * c.b);
}

float3 perceptualYCoCgToHdr(float3 ycc)
{
    float tmp = ycc.x - ycc.z;
    float3 c = max(0.f, float3(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y));
    float y = taaLum(c);
    return c / max(1.f - min(y, 0.9999f), 1e-4f);
}

float4 fetchTaaBilin(float2 p, int2 maxPx)
{
    float2 g = p - 0.5f;
    int2 b = int2(floor(g));
    float2 fr = clamp(g - float2(b), 0.f, 1.f);
    float4 c00 = gTaaHistIn[clamp(b + int2(0, 0), int2(0), maxPx)];
    float4 c10 = gTaaHistIn[clamp(b + int2(1, 0), int2(0), maxPx)];
    float4 c01 = gTaaHistIn[clamp(b + int2(0, 1), int2(0), maxPx)];
    float4 c11 = gTaaHistIn[clamp(b + int2(1, 1), int2(0), maxPx)];
    return lerp(lerp(c00, c10, fr.x), lerp(c01, c11, fr.x), fr.y);
}

// 5-tap Bicubic Catmull-Rom reprojection (Filmic SMAA / UE5 sharp history kernel, zero bilinear blur)
float4 sampleHistoryCatmullRom(float2 uv)
{
    float2 texSize = float2(gScreenDim);
    float2 samplePos = uv * texSize;
    float2 tc1 = floor(samplePos - 0.5f) + 0.5f;
    float2 f = samplePos - tc1;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1.f - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 tc0 = tc1 - 1.f;
    float2 tc3 = tc1 + 2.f;
    float2 tc12 = tc1 + w2 / max(w12, 1e-6f);

    int2 maxPx = int2(gScreenDim) - 1;
    float sw0 = w12.x * w0.y;
    float sw1 = w0.x  * w12.y;
    float sw2 = w12.x * w12.y;
    float sw3 = w3.x  * w12.y;
    float sw4 = w12.x * w3.y;
    float wTot = sw0 + sw1 + sw2 + sw3 + sw4;

    float4 res =
        fetchTaaBilin(float2(tc12.x, tc0.y),  maxPx) * sw0 +
        fetchTaaBilin(float2(tc0.x,  tc12.y), maxPx) * sw1 +
        fetchTaaBilin(float2(tc12.x, tc12.y), maxPx) * sw2 +
        fetchTaaBilin(float2(tc3.x,  tc12.y), maxPx) * sw3 +
        fetchTaaBilin(float2(tc12.x, tc3.y),  maxPx) * sw4;

    res = (abs(wTot) > 1e-5f) ? (res / wTot) : fetchTaaBilin(samplePos, maxPx);
    return float4(max(0.f, res.rgb), max(1.f, res.a));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;

    float4 curr4 = gCurrFinalIn[id.xy];
    float3 currRgb = all(isfinite(curr4.rgb)) ? max(0.f, curr4.rgb) : 0.f;

    if (gHistoryValid == 0u)
    {
        float4 initVal = float4(currRgb, 1.f);
        gTaaHistOut[id.xy] = initVal;
        gFinalOut[id.xy] = float4(currRgb, curr4.a);
        return;
    }

    // Regime 1: Stationary Camera & Static Scene -> True 256-sample Halton supersampled 1/N convergence, then steady lock
    if (gCameraMoved == 0u && gSceneDynamic == 0u)
    {
        float4 prev4 = gTaaHistIn[id.xy];
        if (prev4.a >= gMaxStaticFrames && all(isfinite(prev4.rgb)))
        {
            gTaaHistOut[id.xy] = prev4;
            gFinalOut[id.xy] = float4(prev4.rgb, curr4.a);
            return;
        }
        float nS = min(max(prev4.a, 0.f) + 1.f, gMaxStaticFrames);
        float3 accumRgb = (prev4.a > 0.f && all(isfinite(prev4.rgb))) ? lerp(prev4.rgb, currRgb, 1.f / nS) : currRgb;
        gTaaHistOut[id.xy] = float4(accumRgb, nS);
        gFinalOut[id.xy] = float4(accumRgb, curr4.a);
        return;
    }

    // Regime 2: Moving Camera or Dynamic Scene
    if (gJitterMotionActive == 0u)
    {
        gTaaHistOut[id.xy] = float4(currRgb, 1.f);
        gFinalOut[id.xy] = float4(currRgb, curr4.a);
        return;
    }

    bool isPrimary = gCameraPath[id.xy].x < 1.5f;
    bool isFoliage = (gTerminalSurf[id.xy].y & 0x80000000u) != 0u;
    if (!isPrimary)
    {
        // Check if pixel lies on a 1-pixel outer glass silhouette border (adjacent to primary room surface);
        // interior refracted pixels pass straight through at N = 1 to preserve crisp internal optics.
        bool onGlassBorder = false;
        static const int2 kNbr[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            int2 q = clamp(int2(id.xy) + kNbr[k], int2(0), int2(gScreenDim) - 1);
            if (gCameraPath[q].x < 1.5f) onGlassBorder = true;
        }
        if (!onGlassBorder)
        {
            gTaaHistOut[id.xy] = float4(currRgb, 1.f);
            gFinalOut[id.xy] = float4(currRgb, curr4.a);
            return;
        }
    }

    float2 mvec = gMVec[id.xy];
    if (!all(isfinite(mvec))) mvec = 0.f;
    float2 prevUv = (float2(id.xy) + 0.5f) / float2(gScreenDim) + mvec;
    if (any(prevUv < 0.f) || any(prevUv >= 1.f))
    {
        gTaaHistOut[id.xy] = float4(currRgb, 1.f);
        gFinalOut[id.xy] = float4(currRgb, curr4.a);
        return;
    }

    // 3x3 Perceptual YCoCg variance AABB + local velocity divergence check (detects wind-animated foliage cards & depth edges)
    float3 m1 = 0.f, m2 = 0.f;
    float maxNbrMotionPx = 0.f;
    float mvecSpreadPx = 0.f;
    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = clamp(int2(id.xy) + int2(dx, dy), int2(0), int2(gScreenDim) - 1);
            float3 ycc = hdrToPerceptualYCoCg(gCurrFinalIn[q].rgb);
            m1 += ycc;
            m2 += ycc * ycc;
            float2 qMv = gMVec[q];
            if (all(isfinite(qMv)))
            {
                maxNbrMotionPx = max(maxNbrMotionPx, length(qMv * float2(gScreenDim)));
                mvecSpreadPx = max(mvecSpreadPx, length((qMv - mvec) * float2(gScreenDim)));
            }
        }
    }

    // Stationary camera in a scene with localized animation (e.g. Bistro Exterior wind-animated cypress tree):
    // purely static pixels (buildings, cobblestones, hedge) converge progressively with 1/N SSAA.
    if (gCameraMoved == 0u && isPrimary && !isFoliage && maxNbrMotionPx < 0.015f)
    {
        float4 prev4 = gTaaHistIn[id.xy];
        float nS = min(max(prev4.a, 0.f) + 1.f, gMaxStaticFrames);
        float3 accumRgb = (prev4.a > 0.f && all(isfinite(prev4.rgb))) ? lerp(prev4.rgb, currRgb, 1.f / nS) : currRgb;
        gTaaHistOut[id.xy] = float4(accumRgb, nS);
        gFinalOut[id.xy] = float4(accumRgb, curr4.a);
        return;
    }

    bool shearOrCutout = isFoliage || (mvecSpreadPx >= 0.55f);
    float4 histSample = sampleHistoryCatmullRom(prevUv);
    if (!all(isfinite(histSample.rgb)))
    {
        gTaaHistOut[id.xy] = float4(currRgb, 1.f);
        gFinalOut[id.xy] = float4(currRgb, curr4.a);
        return;
    }

    float3 mu = m1 * (1.f / 9.f);
    float3 sigma = sqrt(max(0.f, m2 * (1.f / 9.f) - mu * mu));
    float gamma = shearOrCutout
        ? 0.72f
        : ((gSceneDynamic != 0u) ? 1.15f : (isPrimary ? 1.35f : 0.90f));

    float3 histYcc = clamp(hdrToPerceptualYCoCg(histSample.rgb), mu - gamma * sigma, mu + gamma * sigma);
    float3 currYcc = hdrToPerceptualYCoCg(currRgb);

    float motionPx = length(mvec * float2(gScreenDim));
    float alpha = shearOrCutout
        ? 0.32f
        : ((gSceneDynamic != 0u) ? 0.20f : lerp(0.11f, 0.20f, saturate(motionPx / 12.f)));
    if (!isPrimary) alpha = max(alpha, 0.28f);

    float3 blendedYcc = lerp(histYcc, currYcc, alpha);
    float3 outRgb = perceptualYCoCgToHdr(blendedYcc);
    if (!all(isfinite(outRgb))) outRgb = currRgb;

    float effN = clamp(1.f / max(alpha, 0.05f), 1.f, 8.f);
    gTaaHistOut[id.xy] = float4(outRgb, effN);
    gFinalOut[id.xy] = float4(outRgb, curr4.a);
}
