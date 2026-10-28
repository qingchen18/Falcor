#include "Common.slangh"
StructuredBuffer<Photon> gPhotons;
StructuredBuffer<uint2> gFirstReceivers;
StructuredBuffer<PhotonProbe> gProbeHits;
RWStructuredBuffer<PhotonFootprint> gFootprints;
RWStructuredBuffer<uint> gFootprintHeads;
RWStructuredBuffer<uint> gCounters;
bool matches(PhotonProbe hit,Photon photon,uint signature)
{
    return hit.position.w!=0.f && hit.key.z==signature && all(hit.key.xy==photon.surface) &&
        uint(hit.normal.w)==(photon.kind&4u) && dot(hit.normal.xyz,photon.normal)>.999f &&
        abs(dot(hit.position.xyz-photon.position,photon.normal))<max(1e-5f,footprintMaxRadius*.001f);
}
[numthreads(64,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    if (id.x>=emissionCount) return;
    uint2 first=gFirstReceivers[id.x];
    if (first.x==kInvalid || first.x>=capacity) return;
    Photon photon=gPhotons[first.x];
    PhotonProbe a=gProbeHits[id.x*2u],b=gProbeHits[id.x*2u+1u];
    if (!matches(a,photon,first.y)||!matches(b,photon,first.y)) { InterlockedAdd(gCounters[41u],1u);return; }
    float3 u=(a.position.xyz-photon.position)*a.position.w*footprintScale;
    float3 v=(b.position.xyz-photon.position)*b.position.w*footprintScale;
    u-=photon.normal*dot(u,photon.normal);v-=photon.normal*dot(v,photon.normal);
    float reach=length(u)+length(v);
    if (reach>footprintMaxRadius) { u*=footprintMaxRadius/reach;v*=footprintMaxRadius/reach;InterlockedAdd(gCounters[44u],1u); }
    float area=length(cross(u,v));
    if (!all(isfinite(u))||!all(isfinite(v))||area<1e-10f||area<1e-4f*length(u)*length(v)) { InterlockedAdd(gCounters[41u],1u);return; }
    PhotonFootprint fp={};fp.u=float4(u,area);fp.v=float4(v,0);fp.meta=uint4(kInvalid,0,0,0);
    uint address=hashCell(int3(floor(photon.position/footprintMaxRadius)),photon.surface.x,0u);
    uint previous=kInvalid;
    InterlockedExchange(gFootprintHeads[address],first.x,previous);
    fp.meta.x=previous;
    gFootprints[first.x]=fp;
    InterlockedAdd(gCounters[40u],1u);
}
