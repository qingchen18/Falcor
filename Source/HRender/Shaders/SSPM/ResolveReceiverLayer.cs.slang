#include "Surface.slangh"
cbuffer PerFrame
{
    uint2 screenDim;
    float3 cameraPosition, cameraU, cameraV, cameraW;
};
Texture2D<uint> gOwners;
Texture2D<float4> gTerminalPosition;
Texture2D<float4> gTerminalNormal;
RWTexture2D<float4> gSecondaryPosition;
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy>=screenDim)) return;
    float4 result={};
    uint owner=gOwners[id.xy];
    if (owner!=0xffffffffu)
    {
        owner &= 0x7fffffffu;
        uint2 source=uint2(owner%screenDim.x,owner/screenDim.x);
        float3 p;
        if (gamePlaneSample(id.xy,screenDim,cameraPosition,cameraU,cameraV,cameraW,
            gTerminalPosition[source].xyz,gTerminalNormal[source].xyz,p)) result=float4(p,1.f);
    }
    gSecondaryPosition[id.xy]=result;
}
