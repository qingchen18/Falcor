#include "Surface.slangh"
cbuffer PerFrame
{
    uint2 screenDim;
    float4x4 viewProjMat;
    float3 cameraPosition, cameraU, cameraV, cameraW;
};
Texture2D<float4> gTerminalPosition, gTerminalNormal;
Texture2D<uint2> gTerminalSurface;
Texture2D<float4> gReceiverPosition, gReceiverNormal, gSecondaryPosition;
Texture2D<uint2> gReceiverSurface;
Texture2D<uint> gOwners;
RWTexture2D<uint> gRareOwners;

bool represented(uint2 q,float3 p,float3 n,uint instanceID,float footprint)
{
    float4 primary=gReceiverNormal[q];
    if (primary.w>0.f && gameSameSurface(p,n,instanceID,gReceiverPosition[q].xyz,primary.xyz,
        gReceiverSurface[q].x,footprint,1.5f)) return true;
    GameReceiver r=gameSecondaryReceiver(q,screenDim,gOwners,gSecondaryPosition,gTerminalNormal,gTerminalSurface);
    return r.valid && gameSameSurface(p,n,instanceID,r.position,r.normal,r.instanceID,footprint,1.5f);
}

[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy>=screenDim)) return;
    float4 p=gTerminalPosition[id.xy],n=gTerminalNormal[id.xy];
    if(p.w<=.5f || n.w<=0.f) return;
    float4 h=mul(viewProjMat,float4(p.xyz,1.f));
    if(h.w<=0.f || !all(isfinite(h))) return;
    float3 ndc=h.xyz/h.w;
    float2 uv=ndc.xy*float2(.5f,-.5f)+.5f;
    if(any(uv<0.f)||any(uv>=1.f)||ndc.z<0.f||ndc.z>1.f) return;
    uint2 q=uint2(uv*float2(screenDim));
    uint instanceID=gTerminalSurface[id.xy].x;
    // A represented center is insufficient: another surface can occupy its
    // neighboring bins. Preserve the whole support of hidden receivers.
    float4 primary=gReceiverNormal[q];
    if(primary.w>0.f && gameSameSurface(p.xyz,n.xyz,instanceID,gReceiverPosition[q].xyz,
        primary.xyz,gReceiverSurface[q].x,n.w,1.5f)) return;
    [loop] for(int y=-3;y<=3;++y)
    [loop] for(int x=-3;x<=3;++x)
    {
        int2 cell=int2(q)+int2(x,y);
        if(any(cell<0)||any(cell>=int2(screenDim))) continue;
        float3 plane;
        if(!gamePlaneSample(uint2(cell),screenDim,cameraPosition,cameraU,cameraV,cameraW,p.xyz,n.xyz,plane)) continue;
        if(represented(uint2(cell),plane,n.xyz,instanceID,n.w)) continue;
        uint priority=(x==0&&y==0)?0u:0x80000000u;
        InterlockedMin(gRareOwners[cell],priority|(id.y*screenDim.x+id.x));
    }
}
