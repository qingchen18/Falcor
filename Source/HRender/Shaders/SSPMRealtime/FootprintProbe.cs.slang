#include "Types.slangh"
#include "Footprint.slangh"
RWStructuredBuffer<float4> gProbeResults;
[numthreads(1,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=4u) return;
    float3 u=float3(1,0,0),v=float3(0,1,0);
    if (id.x==1u) { u=float3(.014,.008,0);v=float3(-.003,.007,0); }
    if (id.x==2u) { u=float3(.0005,0,0);v=float3(.003,.02,0); }
    if (id.x==3u) v=u;
    PhotonFootprint fp={};fp.u=float4(u,length(cross(u,v)));fp.v=float4(v,0);
    float2 extent=abs(u.xy)+abs(v.xy);
    float integral=0.f;
    for (uint y=0u;y<256u;++y)
    for (uint x=0u;x<256u;++x)
    {
        float2 point=((float2(x,y)+.5f)/256.f*2.f-1.f)*extent;
        integral+=footprintKernel(float3(point,0),fp);
    }
    integral*=4.f*extent.x*extent.y/(256.f*256.f);
    gProbeResults[id.x]=float4(integral,footprintKernel(float3(0),fp)*fp.u.w,
        footprintKernel(.5f*u+.5f*v,fp)*fp.u.w,footprintKernel(1.1f*u,fp));
}
