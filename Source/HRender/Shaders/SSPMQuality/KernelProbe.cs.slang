#include "Common.slangh"
#include "SurfaceKernel.slangh"
RWStructuredBuffer<float4> gProbeResults;
[numthreads(8,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    if (id.x>=8u) return;
    float2 a,b,c;
    float hx=1.f,hy=1.f;
    switch(id.x)
    {
    case 0u:a=float2(-8,-8);b=float2(8,-8);c=float2(0,8);break;
    case 1u:a=float2(0,-8);b=float2(8,0);c=float2(0,8);break;
    case 2u:a=float2(0,0);b=float2(1,0);c=float2(0,1);break;
    case 3u:a=float2(-1,-1);b=float2(1,-1);c=float2(-1,1);break;
    case 4u:a=float2(0,0);b=float2(.25f,0);c=float2(0,.5f);hx=2.f;hy=3.f;break;
    case 5u:a=float2(3,3);b=float2(4,3);c=float2(3,4);break;
    case 6u:a=float2(-.001f,-.5f);b=float2(.001f,-.5f);c=float2(0,.5f);break;
    default:a=float2(-.7f,-.3f);b=float2(.9f,-.1f);c=float2(-.1f,.8f);break;
    }
    gProbeResults[id.x]=float4(tentArea(a,b,c,hx,hy),hx,hy,float(stage));
}
