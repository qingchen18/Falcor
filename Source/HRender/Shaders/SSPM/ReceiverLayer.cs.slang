#include "Surface.slangh"
cbuffer PerFrame
{
    uint2 screenDim;
    float4x4 viewProjMat;
    float3 cameraPosition, cameraU, cameraV, cameraW;
};
Texture2D<float4> gTerminalPosition;
Texture2D<float4> gTerminalNormal;
Texture2D<uint2> gTerminalSurface;
Texture2D<float4> gReceiverPosition;
Texture2D<float4> gReceiverNormal;
Texture2D<uint2> gReceiverSurface;
RWTexture2D<uint> gOwners;

// Current-frame terminal geometry, not previous radiance or synthesized colors.
// A deterministic owner prevents races between incompatible candidate surfaces.
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim)) return;
    float4 p = gTerminalPosition[id.xy];
    float4 normal = gTerminalNormal[id.xy];
    if (p.w <= .5f || normal.w <= 0.f) return;
    float4 h = mul(viewProjMat, float4(p.xyz,1.f));
    if (h.w <= 0.f || !all(isfinite(h))) return;
    float3 ndc = h.xyz/h.w;
    float2 uv = ndc.xy*float2(.5f,-.5f)+.5f;
    if (any(uv<0.f) || any(uv>=1.f) || ndc.z<0.f || ndc.z>1.f) return;
    uint2 q = uint2(uv*float2(screenDim));
    float4 n = gReceiverNormal[q];
    if (n.w>0.f && gameSameSurface(p.xyz,normal.xyz,gTerminalSurface[id.xy].x,
        gReceiverPosition[q].xyz,n.xyz,gReceiverSurface[q].x,normal.w,1.5f)) return;
    // Include the reconstruction halo. These are plane associations only:
    // every stored photon and every final shaded point must still be a real
    // ray hit with matching instance, orientation and plane distance.
    [loop] for (int y=-3;y<=3;++y)
    [loop] for (int x=-3;x<=3;++x)
    {
        int2 cell=int2(q)+int2(x,y);
        if (any(cell<0)||any(cell>=int2(screenDim))) continue;
        float3 planePosition;
        if (!gamePlaneSample(uint2(cell),screenDim,cameraPosition,cameraU,cameraV,cameraW,p.xyz,normal.xyz,planePosition)) continue;
        float4 primaryNormal=gReceiverNormal[cell];
        if (primaryNormal.w>0.f && gameSameSurface(planePosition,normal.xyz,gTerminalSurface[id.xy].x,
            gReceiverPosition[cell].xyz,primaryNormal.xyz,gReceiverSurface[cell].x,normal.w,1.5f)) continue;
        uint priority=(x==0 && y==0) ? 0u : 0x80000000u;
        InterlockedMin(gOwners[cell],priority | (id.y*screenDim.x+id.x));
    }
}
