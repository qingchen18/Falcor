#include "AuxiliaryTypes.slangh"
cbuffer AuxGroupCB { uint2 screenDim; uint maxBins; };
Texture2D<uint> gAuxHeads;
StructuredBuffer<uint2> gAuxNodes;
StructuredBuffer<AuxiliaryReceiverPatch> gAuxPatches;
RWTexture2D<uint> gAuxGroupHeads;
RWStructuredBuffer<AuxiliaryReceiverBin> gAuxBins;
RWStructuredBuffer<uint> gAuxMemberNext;
RWStructuredBuffer<uint> gAuxCounters;

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint2 pixel = tid.xy;
    if (any(pixel >= screenDim)) return;
    uint node = gAuxHeads[pixel];
    uint head = kAuxEnd;
    uint published = 0u;
    [loop]
    while (node != kAuxEnd)
    {
        // Original links stay immutable. If bin capacity runs out, this entire
        // cell can still execute the complete original patch-deposit path.
        uint2 link = gAuxNodes[node];
        AuxiliaryReceiverPatch patch = gAuxPatches[link.x];
        uint match = head;
        AuxiliaryReceiverBin bin = {};
        [loop]
        while (match != kAuxEnd)
        {
            bin = gAuxBins[match];
            if (sameAuxiliaryGroup(patch, bin)) break;
            match = bin.normalAndNext.w;
        }
        if (match == kAuxEnd)
        {
            uint reserved;
            InterlockedAdd(gAuxCounters[12], 1u, reserved);
            if (reserved >= maxBins)
            {
                InterlockedAdd(gAuxCounters[13], 1u);
                InterlockedAdd(gAuxCounters[10], 1u);
                gAuxGroupHeads[pixel] = kAuxFallbackCell;
                return;
            }
            bin.identityAndHead = uint4(patch.identity.xyz, node);
            bin.normalAndNext = uint4(asuint(patch.normalArea.xyz), head);
            bin.counts = uint4(1u, 0u, 0u, 0u);
            gAuxBins[reserved] = bin;
            gAuxMemberNext[node] = kAuxEnd;
            head = reserved;
            ++published;
        }
        else
        {
            gAuxMemberNext[node] = bin.identityAndHead.w;
            bin.identityAndHead.w = node;
            ++bin.counts.x;
            gAuxBins[match] = bin;
        }
        node = link.y;
    }
    gAuxGroupHeads[pixel] = head;
    if (published > 0u) InterlockedAdd(gAuxCounters[9], published);
}
