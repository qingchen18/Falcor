#include "FastBins.slangh"
StructuredBuffer<uint64_t> gPilotKeys;
StructuredBuffer<uint> gPilotHeads;
StructuredBuffer<Photon> gPhotons;
RWStructuredBuffer<BinStat> gFastStats;
RWStructuredBuffer<uint> gCounters;
[numthreads(128,1,1)]
void main(uint index:SV_DispatchThreadID)
{
    if (index>kPilotMask || gPilotKeys[index]==uint64_t(0)) return;
    BinStat stats[8]={};
    float3 center=(float3(fastCellFromKey(gPilotKeys[index]))+.5f)*pilotCellSize;
    uint photonIndex=gPilotHeads[index],chain=0u;
    while (photonIndex!=kInvalid)
    {
        if (photonIndex>=capacity || ++chain>65536u) { InterlockedOr(gCounters[30],1u); break; }
        Photon p=gPhotons[photonIndex];
        float3 r=p.position-center;
        uint group=((p.kind&2u)!=0u?0u:2u)+(p.kind&1u)+((p.kind&4u)!=0u?4u:0u);
        stats[group].sum+=float4(r,1);
        stats[group].moment0+=float4(r.x*r.x,r.x*r.y,r.x*r.z,r.y*r.y);
        stats[group].moment1+=float4(r.y*r.z,r.z*r.z,0,0);
        photonIndex=p.padding.x;
    }
    for (uint group=0u;group<8u;++group) gFastStats[index*8u+group]=stats[group];
}
