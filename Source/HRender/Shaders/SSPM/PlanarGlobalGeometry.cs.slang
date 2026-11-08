import Scene.Scene;
#include "PlanarGlobalAtlas.slangh"

cbuffer BuildAtlasFrame
{
    uint instanceCount;
    float worldSide;
};
StructuredBuffer<uint2> inputRanges;
RWStructuredBuffer<uint> outputReady;
RWStructuredBuffer<uint> outputState;
RWStructuredBuffer<GlobalAtlasFace> outputFaces;

bool rectangle(GeometryInstanceID instance, uint first, out GlobalAtlasFace face)
{
    face = {};
    uint3 indices0 = gScene.getIndices(instance, first);
    uint3 indices1 = gScene.getIndices(instance, first + 1u);
    float4x4 world = gScene.getWorldMatrix(instance);
    float3 p[3], q[3];
    [unroll] for (uint i = 0u; i < 3u; ++i)
    {
        p[i] = mul(world, float4(gScene.getVertex(indices0[i]).position, 1.f)).xyz;
        q[i] = mul(world, float4(gScene.getVertex(indices1[i]).position, 1.f)).xyz;
    }
    float scale = max(length(p[1] - p[0]), max(length(p[2] - p[0]), length(p[2] - p[1])));
    float epsilon = max(1e-6f, scale * 2e-5f);
    uint sharedP = 0u, sharedQ = 0u;
    [unroll] for (uint i = 0u; i < 3u; ++i)
        [unroll] for (uint j = 0u; j < 3u; ++j)
            if (distance(p[i], q[j]) <= epsilon)
            {
                sharedP |= 1u << i;
                sharedQ |= 1u << j;
            }
    if (countbits(sharedP) != 2u || countbits(sharedQ) != 2u) return false;
    uint a = uint(firstbitlow(sharedP)), b = uint(firstbithigh(sharedP));
    float3 corner = p[firstbitlow(~sharedP & 7u)];
    float3 opposite = q[firstbitlow(~sharedQ & 7u)];
    float3 edgeU = p[a] - corner, edgeV = p[b] - corner;
    float lengthU = length(edgeU), lengthV = length(edgeV);
    if (min(lengthU, lengthV) <= epsilon || distance(corner + edgeU + edgeV, opposite) > epsilon * 2.f) return false;
    if (any(abs(corner) > min(lengthU, lengthV) * 128.f)) return false;
    if (abs(dot(edgeU, edgeV)) > 5e-5f * lengthU * lengthV) return false;
    float3 normalP = cross(p[1] - p[0], p[2] - p[0]);
    float3 normalQ = cross(q[1] - q[0], q[2] - q[0]);
    if (dot(normalP, normalQ) <= 0.f) return false;
    uint2 size = uint2(clamp(ceil(float2(lengthU, lengthV) * float(kGlobalAtlasSide) / worldSide), 1.f, float(kGlobalAtlasSide)));
    face.corner = corner;
    face.cellArea = lengthU * lengthV / float(size.x * size.y);
    face.u = edgeU / (lengthU * lengthU);
    face.width = size.x;
    face.v = edgeV / (lengthV * lengthV);
    face.height = size.y;
    face.normal = normalize(normalP);
    face.planeTolerance = max(2e-5f, scale * 1e-4f);
    return true;
}

[numthreads(32, 1, 1)]
void prepare(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= instanceCount) return;
    outputReady[id.x] = 0u;
    uint2 range = inputRanges[id.x];
    if (range.y == 0u) return;
    for (uint i = 0u; i < range.y; ++i) outputFaces[range.x + i] = {};
    // Both triangles of every face must be an opaque rectangular receiver.
    // A failed face keeps the entire instance on the existing estimator.
    [loop] for (uint i = 0u; i < range.y; ++i)
    {
        GlobalAtlasFace face;
        if (!rectangle(GeometryInstanceID(id.x), i * 2u, face))
        {
            InterlockedAdd(outputState[0], 1u);
            return;
        }
        for (uint j = 0u; j < i; ++j)
        {
            GlobalAtlasFace other = outputFaces[range.x + j];
            if (abs(dot(face.normal, other.normal)) > .999f &&
                abs(dot(face.corner - other.corner, face.normal)) <= face.planeTolerance + other.planeTolerance)
            {
                InterlockedAdd(outputState[0], 1u);
                return;
            }
        }
        outputFaces[range.x + i] = face;
    }
    outputReady[id.x] = 1u;
    InterlockedAdd(outputState[1], 1u);
    InterlockedAdd(outputState[2], range.y);
}
