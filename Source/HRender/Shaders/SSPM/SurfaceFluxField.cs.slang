#define HRENDER_WORLD_FOOTPRINT 2
#include "CausticBeamRecord.slangh"
StructuredBuffer<CausticBeamRecord> beams;
RWByteAddressBuffer drawArgs;
RWStructuredBuffer<uint> owners,planeIDs,counters,accepted,difference;
RWStructuredBuffer<float> scratch;
RWStructuredBuffer<float4> verification;
RWStructuredBuffer<float> expectedFlux;
RWByteAddressBuffer fieldArgs;
struct InstanceBounds {float4 center;float4 extent;};
StructuredBuffer<InstanceBounds> instanceBounds;
cbuffer FieldFrame {float3 worldCenter;float worldSide;uint capacity;uint2 screenDim;};
Texture2D<float4> receiverPosition,receiverNormal;
Texture2D<uint2> receiverSurface;
RWTexture2D<float4> outputFlux;

uint hashPlane(uint instance,float3 n)
{
    int3 q=int3(round(n*4096.f));
    uint h=instance*747796405u+uint(q.x)*2891336453u+uint(q.y)*277803737u+uint(q.z)*1597334677u;
    h^=h>>16;return h&127u;
}
bool samePlane(CausticBeamRecord b,uint instance,float3 n,float3 p)
{return b.instanceID==instance && dot(b.normal,n)>.999999f && abs(dot(b.center-p,n))<worldSide*1e-6f;}
uint findPlane(uint instance,float3 n,float3 p)
{
    uint start=hashPlane(instance,n);
    for(uint i=0;i<16u;++i)
    {
        uint slot=(start+i)&127u,owner=owners[slot];
        if(owner==~0u)return ~0u;
        if(samePlane(beams[owner],instance,n,p))return slot;
    }
    return ~0u;
}
void basis(float3 n,out float3 u,out float3 v)
{u=normalize(cross(n,abs(n.z)<.9f?float3(0,0,1):float3(0,1,0)));v=cross(n,u);}
float2 rotate(float2 p,uint angle)
{float s,c;sincos(float(angle)*3.14159265359f/8.f,s,c);return float2(c*p.x+s*p.y,-s*p.x+c*p.y);}
void domain(uint instance,float3 normal,uint angle,float3 p,out float2 coordinate,out float2 side)
{
    float3 u,v;basis(normal,u,v);float s,c;sincos(float(angle)*3.14159265359f/8.f,s,c);
    float3 x=c*u+s*v,y=-s*u+c*v;InstanceBounds b=instanceBounds[instance];
    side=max(float2(dot(abs(x),b.extent.xyz),dot(abs(y),b.extent.xyz)),worldSide*1e-5f);
    side*=float(FIELD_SIDE)/float(FIELD_SIDE-4); // two guard texels for bilinear readout
    coordinate=(float2(dot(p-b.center.xyz,x),dot(p-b.center.xyz,y))/side+.5f)*FIELD_SIDE;
}

[numthreads(256,1,1)]
void discover(uint3 id:SV_DispatchThreadID)
{
    if(id.x>=min(drawArgs.Load(16),capacity))return;
    CausticBeamRecord b=beams[id.x];
    if(b.flux.x!=b.flux.y || b.flux.x!=b.flux.z)return;
    if(instanceBounds[b.instanceID].center.w==0.f)return;
    uint start=hashPlane(b.instanceID,b.normal);
    for(uint i=0;i<16u;++i)
    {
        uint slot=(start+i)&127u,old=owners[slot];
        if(old==~0u)InterlockedCompareExchange(owners[slot],~0u,id.x,old);
        if(old==~0u || samePlane(beams[old],b.instanceID,b.normal,b.center))return;
    }
}
[numthreads(128,1,1)]
void allocate(uint3 id:SV_DispatchThreadID)
{
    // Stable hash-slot order, independent of thread scheduling.
    if(id.x!=0u)return;
    uint count=0;
    for(uint i=0;i<128u;++i)if(owners[i]!=~0u)
    {planeIDs[i]=count;if(count<32u)counters[8u+count]=owners[i];++count;}
    counters[0]=count;
    uint maps=min(count,32u)*8u;
    fieldArgs.Store3(0u,uint3(FIELD_SIDE*FIELD_SIDE/256u,1u,maps));
    fieldArgs.Store3(12u,uint3(1u,FIELD_SIDE,maps));
    fieldArgs.Store3(24u,uint3(FIELD_SIDE/16u,FIELD_SIDE/16u,maps));
}
[numthreads(256,1,1)]
void clearField(uint3 id:SV_DispatchThreadID)
{difference[id.z*FIELD_SIDE*FIELD_SIDE+id.x]=0u;}
void add(uint address,float value)
{
    uint old=difference[address],expected;
    do {expected=old;InterlockedCompareExchange(difference[address],expected,asuint(asfloat(expected)+value),old);}while(old!=expected);
}
void corner(uint base,int2 p,float value)
{
    // The last row/column is outside the sampled field; its cancellation is unnecessary.
    if(all(p>=0) && all(p<FIELD_SIDE))add(base+p.y*FIELD_SIDE+p.x,value);
}
static const float2 widths[5]={float2(1,.4),float2(.4,1),float2(.8,.6),float2(.6,.8),float2(.35,.35)};
static const float weights[5]={.1518538435f,.1518538435f,.3355584155f,.3355584155f,.0251754819f};
[numthreads(256,1,1)]
void scatter(uint3 id:SV_DispatchThreadID)
{
    if(id.x>=min(drawArgs.Load(16),capacity))return;
    CausticBeamRecord b=beams[id.x];
    if(b.flux.x!=b.flux.y || b.flux.x!=b.flux.z){InterlockedAdd(counters[2],1u);return;}
    if(instanceBounds[b.instanceID].center.w==0.f){InterlockedAdd(counters[3],1u);return;}
    uint slot=findPlane(b.instanceID,b.normal,b.center);
    if(slot==~0u || planeIDs[slot]>=32u){InterlockedAdd(counters[3],1u);return;}
    float3 u,v;basis(beams[owners[slot]].normal,u,v);
    float2 major=float2(dot(b.major,u),dot(b.major,v));
    float theta=atan2(major.y,major.x);uint angle=uint(int(round(theta*8.f/3.14159265359f))&7);
    float2 center,side;domain(b.instanceID,beams[owners[slot]].normal,angle,b.center,center,side);
    float2 radius=float2(length(b.major),length(b.minor))*FIELD_SIDE/side;
    // Every accepted beam deposits its entire flux. A subcell support uses a whole cell;
    // the consequent bias is explicitly measured, never hidden by deleting photons.
    if(!all(isfinite(radius)) || !all(isfinite(center)) || any(radius>1e8f))
    {InterlockedAdd(counters[4],1u);return;}
    uint base=(planeIDs[slot]*8u+angle)*FIELD_SIDE*FIELD_SIDE;
    float total=0.f;
    [unroll]for(uint i=0;i<5u;++i)
    {
        float2 rawLo=floor(center-radius*widths[i]);
        float2 rawHi=max(rawLo+1.f,ceil(center+radius*widths[i]));
        float area=(rawHi.x-rawLo.x)*(rawHi.y-rawLo.y)*side.x*side.y/(FIELD_SIDE*FIELD_SIDE);
        int2 lo=int2(clamp(rawLo,0.f,float(FIELD_SIDE))),hi=int2(clamp(rawHi,0.f,float(FIELD_SIDE)));
        if(any(lo>=hi))continue;
        float value=b.flux.x*weights[i]/area;
        total+=value*float((hi.x-lo.x)*(hi.y-lo.y))*side.x*side.y/(FIELD_SIDE*FIELD_SIDE);
        corner(base,lo,value);corner(base,int2(hi.x,lo.y),-value);
        corner(base,int2(lo.x,hi.y),-value);corner(base,hi,value);
    }
    expectedFlux[id.x]=total;accepted[id.x]=1u;
    uint count=WaveActiveCountBits(true);if(WaveIsFirstLane())InterlockedAdd(counters[1],count);
}
groupshared float waveTotals[FIELD_SIDE];
float prefix(float value,uint lane)
{
    float result=WavePrefixSum(value)+value;
    if(WaveGetLaneIndex()==WaveGetLaneCount()-1u)waveTotals[lane/WaveGetLaneCount()]=result;
    GroupMemoryBarrierWithGroupSync();
    uint waves=FIELD_SIDE/WaveGetLaneCount();
    if(waves<=WaveGetLaneCount())
    {
        if(lane<WaveGetLaneCount())
        {
            float sum=lane<waves?waveTotals[lane]:0.f;
            float inclusive=WavePrefixSum(sum)+sum;
            if(lane<waves)waveTotals[lane]=inclusive;
        }
        GroupMemoryBarrierWithGroupSync();
        return result+(lane/WaveGetLaneCount()>0u?waveTotals[lane/WaveGetLaneCount()-1u]:0.f);
    }
    // Unusual sub-32-lane devices retain a correct bounded fallback.
    float offset=0.f;for(uint i=0;i<lane/WaveGetLaneCount();++i)offset+=waveTotals[i];
    return result+offset;
}
[numthreads(FIELD_SIDE,1,1)]
void scanRows(uint3 g:SV_GroupID,uint lane:SV_GroupIndex)
{
    if(g.z>=min(counters[0],32u)*8u)return;
    uint address=(g.z*FIELD_SIDE+g.y)*FIELD_SIDE+lane;
    scratch[address]=prefix(asfloat(difference[address]),lane);
}
groupshared float transposeTile[16][17];
[numthreads(16,16,1)]
void transposeField(uint3 g:SV_GroupID,uint3 lane:SV_GroupThreadID)
{
    uint2 p=g.xy*16u+lane.xy;
    transposeTile[lane.y][lane.x]=scratch[(g.z*FIELD_SIDE+p.y)*FIELD_SIDE+p.x];
    GroupMemoryBarrierWithGroupSync();
    uint2 q=g.yx*16u+lane.xy;
    difference[(g.z*FIELD_SIDE+q.y)*FIELD_SIDE+q.x]=asuint(transposeTile[lane.x][lane.y]);
}
float sampleField(uint base,int2 p)
{
    if(any(p<0)||any(p>=FIELD_SIDE))return 0.f;
    return scratch[base+p.x*FIELD_SIDE+p.y];
}
[numthreads(8,8,1)]
void resolve(uint3 id:SV_DispatchThreadID)
{
    if(any(id.xy>=screenDim))return;
    float4 n=receiverNormal[id.xy];if(n.w<=0.f)return;
    float3 p=receiverPosition[id.xy].xyz;
    uint slot=findPlane(receiverSurface[id.xy].x,n.xyz,p);
    if(slot==~0u || planeIDs[slot]>=32u)return;
    float value=0.f;
    [unroll]for(uint a=0;a<8u;++a)
    {
        float2 xy,side;domain(receiverSurface[id.xy].x,beams[owners[slot]].normal,a,p,xy,side);xy-=.5f;
        int2 b=int2(floor(xy));float2 t=frac(xy);uint base=(planeIDs[slot]*8u+a)*FIELD_SIDE*FIELD_SIDE;
        value+=lerp(lerp(sampleField(base,b),sampleField(base,b+int2(1,0)),t.x),
                    lerp(sampleField(base,b+int2(0,1)),sampleField(base,b+1),t.x),t.y);
    }
    outputFlux[id.xy]+=float4(max(0.f,value).xxx,0.f);
}

groupshared float4 verifyShared[256];
[numthreads(256,1,1)]
void validate(uint3 id:SV_DispatchThreadID,uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    float source=0.f,integral=0.f,fullSource=0.f;
    if(id.x<min(drawArgs.Load(16),capacity) && accepted[id.x]!=0u)
    {source=expectedFlux[id.x];fullSource=beams[id.x].flux.x;}
    if(id.x<min(counters[0],32u)*8u*FIELD_SIDE*FIELD_SIDE)
    {
        uint map=id.x/(FIELD_SIDE*FIELD_SIDE);CausticBeamRecord b=beams[counters[8u+map/8u]];
        float2 coordinate,side;domain(b.instanceID,b.normal,map%8u,b.center,coordinate,side);
        integral=scratch[id.x]*side.x*side.y/(FIELD_SIDE*FIELD_SIDE);
    }
    verifyShared[lane]=float4(source,integral,max(0.f,-integral),fullSource);GroupMemoryBarrierWithGroupSync();
    for(uint n=128u;n>0u;n>>=1u)
    {if(lane<n)verifyShared[lane]+=verifyShared[lane+n];GroupMemoryBarrierWithGroupSync();}
    if(lane==0u)verification[group.x]=verifyShared[0];
}

// Diagnostic replay: widen the same input records before either G or J reconstruction.
// This is not a quality control and is excluded from ordinary launchers.
RWStructuredBuffer<CausticBeamRecord> replayBeams;
cbuffer ReplayFrame {uint replayCapacity;float replayScale;};
[numthreads(256,1,1)]
void scaleReplay(uint3 id:SV_DispatchThreadID)
{
    if(id.x>=min(drawArgs.Load(16),replayCapacity))return;
    CausticBeamRecord b=replayBeams[id.x];b.major*=replayScale;b.minor*=replayScale;replayBeams[id.x]=b;
}
