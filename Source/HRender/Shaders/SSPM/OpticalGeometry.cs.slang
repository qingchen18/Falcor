import Scene.Scene;
#include "CausticBeam.slangh"

StructuredBuffer<uint2> gBuildRanges;
StructuredBuffer<uint2> gBuildBlocks;
RWStructuredBuffer<BeamTriangle> gBuildTriangles;

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint2 block = gBuildBlocks[group.x];
    uint2 range = gBuildRanges[block.x];
    uint primitive = block.y + lane;
    if (primitive < range.y)
        gBuildTriangles[range.x + primitive] = prepareBeamTriangle(GeometryInstanceID(block.x), primitive);
}
