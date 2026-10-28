#include "AuxiliaryTypes.slangh"
#include "AuxiliaryPower.slangh"
cbuffer AuxResolveCB { uint2 screenDim; bool aggregationEnabled; };
Texture2D<float4> gAuxInfo;
ByteAddressBuffer gAuxCausticBits;
ByteAddressBuffer gAuxGlobalBits;
Texture2D<uint> gAuxGroupHeads;
StructuredBuffer<AuxiliaryReceiverPatch> gAuxPatches;
StructuredBuffer<AuxiliaryReceiverBin> gAuxBins;
ByteAddressBuffer gAuxBinCausticBits;
ByteAddressBuffer gAuxBinGlobalBits;
RWTexture2D<float4> gAuxCausticFlux;
RWTexture2D<float4> gAuxGlobalFlux;

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint2 pixel = tid.xy;
    if (any(pixel >= screenDim)) return;
    float4 info = gAuxInfo[pixel];
    if (info.w <= .5f) { gAuxCausticFlux[pixel] = {}; gAuxGlobalFlux[pixel] = {}; return; }
    uint patchIndex = uint(info.y) - 1u;
    uint address = patchIndex * kAuxPrivatePowerShards * 16u;
    uint4 caustic = auxiliaryReducePower8(gAuxCausticBits, address);
    uint4 global = auxiliaryReducePower8(gAuxGlobalBits, address);
    float3 causticPower = asfloat(caustic.xyz);
    float3 globalPower = asfloat(global.xyz);
    uint causticCount = caustic.w, globalCount = global.w;
    if (aggregationEnabled)
    {
        AuxiliaryReceiverPatch patch = gAuxPatches[patchIndex];
        for (uint y = patch.pixelBounds.y; y < patch.pixelBounds.w; ++y)
            for (uint x = patch.pixelBounds.x; x < patch.pixelBounds.z; ++x)
            {
                uint group = gAuxGroupHeads[uint2(x, y)];
                // Overflow cells already contributed every accepted event to
                // this patch's private buffer, exactly as the reference path.
                if (group == kAuxFallbackCell) continue;
                [loop]
                while (group != kAuxEnd)
                {
                    AuxiliaryReceiverBin bin = gAuxBins[group];
                    if (sameAuxiliaryGroup(patch, bin))
                    {
                        uint4 c = gAuxBinCausticBits.Load4(group * 16u);
                        uint4 g = gAuxBinGlobalBits.Load4(group * 16u);
                        causticPower += asfloat(c.xyz);
                        globalPower += asfloat(g.xyz);
                        causticCount += c.w;
                        globalCount += g.w;
                        break;
                    }
                    group = bin.normalAndNext.w;
                }
            }
    }
    // Keep integer counts exact throughout the sum, with one conversion at
    // output. RGB changes only the legal order of floating-point additions.
    gAuxCausticFlux[pixel] = float4(causticPower, float(causticCount));
    gAuxGlobalFlux[pixel] = float4(globalPower, float(globalCount));
}
