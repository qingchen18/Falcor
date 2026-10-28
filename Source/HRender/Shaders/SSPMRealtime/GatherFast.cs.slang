#define QUALITY_INCLUDE_REFERENCE_ONLY
#include "Gather.cs.slang"
#include "FastBins.slangh"
StructuredBuffer<uint64_t> gFastKeys;
StructuredBuffer<uint> gFastHeads;
StructuredBuffer<uint64_t> gPilotKeys;
StructuredBuffer<uint> gPilotHeads;
StructuredBuffer<BinStat> gFastStats;
StructuredBuffer<PhotonFootprint> gFootprints;
StructuredBuffer<uint> gFootprintHeads;
#include "Footprint.slangh"
uint findBin(int3 cell,Terminal terminal)
{
    uint64_t key;
    if (!fastKey(cell,terminal.key.x,terminal.key.z,key)) return kInvalid;
    uint address=fastHash(key);
    for (uint probe=0u;probe<64u;++probe)
    {
        uint64_t found=gFastKeys[address];
        if (found==key) return address;
        if (found==uint64_t(0)) break;
        address=(address+1u)&kFastMask;
    }
    return kInvalid;
}
uint findPilotBin(int3 cell,Terminal terminal)
{
    uint64_t key;
    if (!fastKey(cell,terminal.key.x,terminal.key.z,key)) return kInvalid;
    uint address=fastHash(key)&kPilotMask;
    for (uint probe=0u;probe<64u;++probe)
    {
        uint64_t found=gPilotKeys[address];
        if (found==key) return address;
        if (found==uint64_t(0)) break;
        address=(address+1u)&kPilotMask;
    }
    return kInvalid;
}
void projectStats(BinStat stat,float3 centerDelta,float3 t,float3 b,
                  inout float count,inout float2 sum,inout float3 moment)
{
    float3 s=stat.sum.xyz;
    float n=stat.sum.w;
    float2 d=float2(dot(centerDelta,t),dot(centerDelta,b));
    float2 p=float2(dot(s,t),dot(s,b));
    float3x3 m=float3x3(stat.moment0.x,stat.moment0.y,stat.moment0.z,
                      stat.moment0.y,stat.moment0.w,stat.moment1.x,
                      stat.moment0.z,stat.moment1.x,stat.moment1.y);
    count+=n;sum+=p+n*d;
    moment+=float3(dot(t,mul(m,t))+2.f*d.x*p.x+n*d.x*d.x,
                   dot(t,mul(m,b))+d.x*p.y+d.y*p.x+n*d.x*d.y,
                   dot(b,mul(m,b))+2.f*d.y*p.y+n*d.y*d.y);
}
bool intersectsPlane(float3 delta,float3 n,float size)
{
    return abs(dot(delta,n))<=dot(abs(n),float3(.5f*size))+max(1e-5f,radiusG*.001f);
}
[numthreads(8,8,1)]
void main(uint3 dispatchID:SV_DispatchThreadID,uint3 groupID:SV_GroupID,uint groupIndex:SV_GroupIndex)
{
    uint3 id;
    if (!mapQueryID(dispatchID,groupID,groupIndex,id)) return;
    if (gCounters[30]!=0u || !worldFallback) { gatherReference(id);return; }
    uint queryIndex=terminalIndex(id.xy,id.z);
    Terminal terminal;
    if (!beginQuery(id,terminal)) return;
    float3 n=terminal.normal.xyz,t=tangentFor(n),b=cross(n,t),position=terminal.position.xyz;
    bool transmit=nativeReceivers&&(uint(terminal.albedo.w)&2u)!=0u;
    uint side=(uint(terminal.albedo.w)&1u)!=0u?4u:0u;
    float counts[4]={};float2 sums[4]={};float3 moments[4]={};
    float reach=max(radiusC,radiusG);
    float3 extent=(abs(t)+abs(b))*reach;
    int3 first=int3(floor((position-extent-1e-6f)/pilotCellSize));
    int3 last=int3(floor((position+extent+1e-6f)/pilotCellSize));
    uint visits=0u,aggregate=0u,boundary=0u;
    bool overflow=false;
    // Complete cells contribute exact count/first/second moments. Boundary
    // cells still test every original photon against the same pilot square.
    for (int z=first.z;z<=last.z&&!overflow;++z)
    for (int y=first.y;y<=last.y&&!overflow;++y)
    for (int x=first.x;x<=last.x&&!overflow;++x)
    {
        int3 cell=int3(x,y,z);
        float3 delta=(float3(cell)+.5f)*pilotCellSize-position;
        if (!intersectsPlane(delta,n,pilotCellSize)) continue;
        uint address=findPilotBin(cell,terminal);
        if (address==kInvalid) continue;
        float2 center=float2(dot(delta,t),dot(delta,b));
        float2 halfExtent=.5f*pilotCellSize*float2(dot(abs(t),float3(1)),dot(abs(b),float3(1)));
        bool insideC=all(abs(center)+halfExtent<=radiusC),insideG=all(abs(center)+halfExtent<=radiusG);
        bool outsideC=any(abs(center)-halfExtent>radiusC),outsideG=any(abs(center)-halfExtent>radiusG);
        for (uint s=0u;s<4u;++s)
        {
            if (!(s<2u?insideC:insideG)) continue;
            projectStats(gFastStats[address*8u+s+side],delta,t,b,counts[s],sums[s],moments[s]);
            if (transmit) projectStats(gFastStats[address*8u+s+4u-side],delta,t,b,counts[s],sums[s],moments[s]);
            ++aggregate;
        }
        if ((insideC||outsideC)&&(insideG||outsideG)) continue;
        uint index=gPilotHeads[address],chain=0u;
        while (index!=kInvalid)
        {
            if (index>=capacity || ++chain>65536u || ++visits>131072u) { overflow=true;break; }
            Photon photon=gPhotons[index];index=photon.padding.x;++boundary;
            uint bin=((photon.kind&2u)!=0u?0u:2u)+(photon.kind&1u);
            if (bin<2u?(insideC||outsideC):(insideG||outsideG)) continue;
            if (!sameReceiver(photon,terminal)) continue;
            float3 d=photon.position-position;
            float2 local=float2(dot(d,t),dot(d,b));
            if (any(abs(local)>(bin<2u?radiusC:radiusG))) continue;
            counts[bin]+=1.f;sums[bin]+=local;
            moments[bin]+=float3(local.x*local.x,local.x*local.y,local.y*local.y);
        }
    }
    float2 tri[3];receiverTriangle(terminal,t,b,tri);
    Shape shapes[4];extent={};
    for (uint s=0u;s<4u;++s)
    {
        shapes[s]=shapeFor(s,counts[s],sums[s],moments[s],tri[0],tri[1],tri[2]);
        float3 axis=t*shapes[s].axis.x+b*shapes[s].axis.y;
        float3 perpendicular=-t*shapes[s].axis.y+b*shapes[s].axis.x;
        extent=max(extent,abs(axis)*shapes[s].extent.x+abs(perpendicular)*shapes[s].extent.y);
    }
    first=int3(floor((position-extent-1e-6f)/fastCellSize));
    last=int3(floor((position+extent+1e-6f)/fastCellSize));
    float3 resultC={},resultG={};float varianceC=0.f,varianceG=0.f;
    uint acceptedC=0u,acceptedG=0u;
#if QUALITY_NATIVE_RECEIVERS
    TriangleHit hit=HitInfo(terminal.hit).getTriangleHit();
    ShadingData sd=gScene.materials.prepareShadingData(gScene.getVertexData(hit),terminal.key.y,terminal.view.xyz);
    let material=gScene.materials.getMaterialInstance(sd,ExplicitLodTextureSampler(0.f),(uint)MaterialInstanceHints::AdjustShadingNormal);
    float3 shadingNormal=material.getProperties(sd).guideNormal;
    UniformSampleGenerator sg=UniformSampleGenerator(id.xy,seed^epoch);
#endif
    // The numerator is never approximated by bin means: visit the original
    // records in the tight union of the four independently chosen supports.
    for (int z=first.z;z<=last.z&&!overflow;++z)
    for (int y=first.y;y<=last.y&&!overflow;++y)
    for (int x=first.x;x<=last.x&&!overflow;++x)
    {
        int3 cell=int3(x,y,z);
        if (!intersectsPlane((float3(cell)+.5f)*fastCellSize-position,n,fastCellSize)) continue;
        uint address=findBin(cell,terminal);
        if (address==kInvalid) continue;
        uint index=gFastHeads[address],chain=0u;
        while (index!=kInvalid)
        {
            if (index>=capacity || ++chain>65536u || ++visits>131072u) { overflow=true;break; }
            uint photonIndex=index;
            Photon photon=gPhotons[index];index=photon.padding.y;
#if REALTIME_MODE >= 2
            if (gFootprints[photonIndex].u.w>0.f) continue; // Replaced, never counted twice.
#endif
            if (!sameReceiver(photon,terminal)) continue;
            float3 delta=photon.position-position;
            float2 local=float2(dot(delta,t),dot(delta,b));
            uint bin=((photon.kind&2u)!=0u?0u:2u)+(photon.kind&1u);
            Shape shape=shapes[bin^1u];
            float2 uv=normalizedOffset(local,shape);
            if (any(abs(uv)>=1.f) || shape.area<=1e-16f) continue;
            float kernel=(1.f-abs(uv.x))*(1.f-abs(uv.y));
            float3 power=photon.power*(.5f*kernel/shape.area);
#if QUALITY_NATIVE_RECEIVERS
            float cosine=abs(dot(shadingNormal,photon.incoming));
            if (cosine<=1e-7f) continue;
            power*=material.eval(sd,photon.incoming,sg)/cosine;
#endif
            float value=dot(power,float3(.2126f,.7152f,.0722f));
            if (bin<2u) { resultC+=power;varianceC+=value*value;++acceptedC; }
            else { resultG+=power;varianceG+=value*value;++acceptedG; }
        }
    }
#if REALTIME_MODE >= 2
    uint footprintVisits=0u,footprintAccepted=0u;
    int3 ffirst=int3(floor((position-footprintMaxRadius)/footprintMaxRadius));
    int3 flast=int3(floor((position+footprintMaxRadius)/footprintMaxRadius));
    for (int z=ffirst.z;z<=flast.z&&!overflow;++z)
    for (int y=ffirst.y;y<=flast.y&&!overflow;++y)
    for (int x=ffirst.x;x<=flast.x&&!overflow;++x)
    {
        int3 cell=int3(x,y,z);
        if (!intersectsPlane((float3(cell)+.5f)*footprintMaxRadius-position,n,footprintMaxRadius)) continue;
        uint index=gFootprintHeads[hashCell(cell,terminal.key.x,0u)],chain=0u;
        while (index!=kInvalid)
        {
            if (index>=capacity||++chain>65536u||++visits>131072u) { overflow=true;break; }
            Photon photon=gPhotons[index];PhotonFootprint fp=gFootprints[index];index=fp.meta.x;++footprintVisits;
            if (any(int3(floor(photon.position/footprintMaxRadius))!=cell) || any(photon.surface!=terminal.key.xy)) continue;
            if ((photon.kind&4u)!=side && !transmit) continue;
            if (abs(dot(photon.normal,n))<.999f || abs(dot(photon.position-position,n))>max(1e-5f,footprintMaxRadius*.001f)) continue;
            float kernel=footprintKernel(position-photon.position,fp);
            if (kernel<=0.f) continue;
            float3 power=photon.power*(.5f*kernel);
#if QUALITY_NATIVE_RECEIVERS
            float cosine=abs(dot(shadingNormal,photon.incoming));
            if (cosine<=1e-7f) continue;
            power*=material.eval(sd,photon.incoming,sg)/cosine;
#endif
            float value=dot(power,float3(.2126f,.7152f,.0722f));
            if ((photon.kind&2u)!=0u) { resultC+=power;varianceC+=value*value;++acceptedC; }
            else { resultG+=power;varianceG+=value*value;++acceptedG; }
            ++footprintAccepted;
        }
    }
    addCounter(45u,footprintAccepted);addCounter(46u,footprintVisits);
#endif
    addCounter(25u,1u);addCounter(26u,aggregate);addCounter(27u,boundary);addCounter(6u,visits);
    saveSupport(id,shapes);
    if (overflow) { addCounter(16u,1u);gQueryStatus[queryIndex]|=128u;resultC={};resultG={}; }
    if (!all(isfinite(resultC)) || !all(isfinite(resultG))) { addCounter(20u,1u);gQueryStatus[queryIndex]|=64u;resultC={};resultG={}; }
    if (acceptedC+acceptedG==0u) { addCounter(8u,1u);gQueryStatus[queryIndex]|=16u; }
    addCounter(22u,acceptedC);addCounter(23u,acceptedG);
    gCaustic[id]=float4(resultC,varianceC);gGlobal[id]=float4(resultG,varianceG);
    if (id.z==0u) gDiagnostic[id.xy]=float4(2.f,float(acceptedC),float(acceptedG),float(overflow));
}
