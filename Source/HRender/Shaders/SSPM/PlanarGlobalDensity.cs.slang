#include "PlanarGlobalAtlas.slangh"
#include "PhotonKernel.slangh"

StructuredBuffer<GlobalAtlasFace> faces;
ByteAddressBuffer incidentFlux;
RWStructuredBuffer<float3> horizontalDensity;
RWTexture2DArray<float4> surfaceDensity;

static const uint kAtlasKernel = 3u;
static const int kAtlasRadius = int(kAtlasKernel) + (HRENDER_SMOOTH_GLOBAL ? 1 : 0);

int reflectedCell(int cell, int size)
{
    // Reflect taps at the edge of the same face. The symmetric kernel preserves
    // both the constant field and the surface integral, even for one-cell faces.
    int mirror = cell < 0 ? -cell - 1 : cell;
    if (mirror < size) return mirror;
    int period = 2 * size;
    if (mirror >= period) mirror %= period;
    return min(mirror, period - 1 - mirror);
}

[numthreads(8, 8, 1)]
void horizontal(uint3 id : SV_DispatchThreadID)
{
    GlobalAtlasFace face = faces[id.z / 2u];
    if (id.x >= face.width || id.y >= face.height) return;
    float3 sum = 0.f;
    float support = 0.f;
    [unroll] for (int x = -kAtlasRadius; x <= kAtlasRadius; ++x)
    {
        int cell = reflectedCell(int(id.x) + x, int(face.width));
        float weight = globalKernelWeight(x, kAtlasKernel);
        sum += weight * asfloat(incidentFlux.Load3(globalAtlasCell(id.z, uint2(uint(cell), id.y)) * 12u));
        support += weight;
    }
    horizontalDensity[globalAtlasCell(id.z, id.xy)] = sum / support;
}

[numthreads(8, 8, 1)]
void vertical(uint3 id : SV_DispatchThreadID)
{
    GlobalAtlasFace face = faces[id.z / 2u];
    if (id.x >= face.width || id.y >= face.height) return;
    float3 sum = 0.f;
    float support = 0.f;
    [unroll] for (int y = -kAtlasRadius; y <= kAtlasRadius; ++y)
    {
        int cell = reflectedCell(int(id.y) + y, int(face.height));
        float weight = globalKernelWeight(y, kAtlasKernel);
        sum += weight * horizontalDensity[globalAtlasCell(id.z, uint2(id.x, uint(cell)))];
        support += weight;
    }
    surfaceDensity[id] = float4(sum / (support * face.cellArea), 1.f);
}
