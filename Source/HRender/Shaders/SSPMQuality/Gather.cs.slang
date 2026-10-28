import Scene.Raytracing;
import Scene.Material.MaterialFactory;
import Utils.Sampling.UniformSampleGenerator;
import Utils.Math.MathHelpers;
#include "Common.slangh"
#if QUALITY_ENABLE_REUSE
RWStructuredBuffer<Terminal> gTerminals;
StructuredBuffer<uint> gFineList;
StructuredBuffer<uint> gFineCount;
#else
StructuredBuffer<Terminal> gTerminals;
#endif
StructuredBuffer<Photon> gPhotons;
StructuredBuffer<uint> gScreenHeads;
StructuredBuffer<uint> gWorldHeads;
RWStructuredBuffer<uint> gCounters;
RWStructuredBuffer<uint> gQueryStatus;
#include "Counters.slangh"
RWTexture2DArray<float4> gCaustic;
RWTexture2DArray<float4> gGlobal;
RWTexture2D<float4> gDiagnostic;

#include "SurfaceKernel.slangh"
struct Shape { float2 axis; float2 extent; float area; };
bool mapQueryID(uint3 dispatchID,uint3 groupID,uint groupIndex,out uint3 id)
{
    id=dispatchID;
#if QUALITY_ENABLE_REUSE
    if (queryMode==1u) id.xy*=2u;
    if (queryMode==2u)
    {
        uint work=(groupID.y*65535u+groupID.x)*64u+groupIndex;
        if (work>=gFineCount[0]) return false;
        uint index=gFineList[work],pixels=screenDim.x*screenDim.y;
        id=uint3((index%pixels)%screenDim.x,(index%pixels)/screenDim.x,index/pixels);
    }
#endif
    return all(id.xy<screenDim)&&id.z<2u;
}
bool beginQuery(uint3 id,out Terminal terminal)
{
    uint index=terminalIndex(id.xy,id.z);
    terminal=gTerminals[index];
#if QUALITY_ENABLE_REUSE
    if (queryMode==2u && (gQueryStatus[index]&kNeedDetail)==0u) return false;
#endif
    gCaustic[id]={};gGlobal[id]={};gQueryStatus[index]=0u;
    if (terminal.position.w==0.f) return false;
#if QUALITY_ENABLE_REUSE
    if (queryMode==1u && any((id.xy&1u)!=0u)) { gQueryStatus[index]=kNeedDetail;return false; }
#endif
    addCounter(35u,1u);
    return true;
}
void saveSupport(uint3 id,Shape shapes[4])
{
#if QUALITY_ENABLE_REUSE
    if (queryMode!=0u)
    {
        float width=1e30f;
        for (uint s=0u;s<4u;++s) width=min(width,min(shapes[s].extent.x,shapes[s].extent.y));
        gTerminals[terminalIndex(id.xy,id.z)].view.w=max(width,1e-7f);
    }
#endif
}
float2 normalizedOffset(float2 p, Shape s)
{
    return float2(dot(p,s.axis),dot(p,float2(-s.axis.y,s.axis.x)))/s.extent;
}
bool sameReceiver(Photon p, Terminal t)
{
    bool transmission=nativeReceivers&&(uint(t.albedo.w)&2u)!=0u;
    return all(p.surface==t.key.xy) && p.primitive==t.key.z && (transmission?abs(dot(p.normal,t.normal.xyz)):dot(p.normal,t.normal.xyz))>.95f &&
        abs(dot(p.position-t.position.xyz,t.normal.xyz))<max(1e-5f,radiusG*.001f);
}
Shape shapeFor(uint s,float count,float2 sum,float3 moment,float2 a,float2 b,float2 c)
{
    float base=s<2u?radiusC:radiusG;
    Shape shape;
    shape.axis=float2(1,0);shape.extent=float2(base);shape.area=4.f*base*base;
    if (stage>=3u)
    {
        float radius=base*clamp(sqrt(12.f/max(count,1.f)),.35f,1.f);
        float ratio=1.f;
        if (anisotropic && count>=8.f)
        {
            float2 mean=sum/count;
            float3 covariance=moment/count-float3(mean.x*mean.x,mean.x*mean.y,mean.y*mean.y);
            float difference=sqrt(max(0.f,sqr(covariance.x-covariance.z)+4.f*sqr(covariance.y)));
            float trace=max(covariance.x+covariance.z,1e-12f);
            ratio=clamp(sqrt((trace+difference)/max(trace-difference,1e-10f)),1.f,2.f);
            // An isotropic separable tent has a fixed orientation. Avoid
            // unstable eigenvectors where the pilot covariance is isotropic.
            if (ratio>1.05f)
            {
                float angle=.5f*atan2(2.f*covariance.y,covariance.x-covariance.z);
                shape.axis=float2(cos(angle),sin(angle));
            }
            else ratio=1.f;
        }
        shape.extent=radius*float2(sqrt(ratio),rsqrt(ratio));
        shape.area=tentArea(normalizedOffset(a,shape),normalizedOffset(b,shape),normalizedOffset(c,shape),shape.extent.x,shape.extent.y);
    }
    return shape;
}
void receiverTriangle(Terminal terminal,float3 t,float3 b,out float2 tri[3])
{
    TriangleHit hit=HitInfo(terminal.hit).getTriangleHit();
    StaticVertexData vertices[3];gScene.getVertexData(hit,vertices);
    float4x4 transform=gScene.getWorldMatrix(hit.instanceID);
    for (uint v=0u;v<3u;++v)
    {
        float3 delta=mul(transform,float4(vertices[v].position,1)).xyz-terminal.position.xyz;
        tri[v]=float2(dot(delta,t),dot(delta,b));
    }
}
void gatherReference(uint3 id)
{
    if (any(id.xy>=screenDim) || id.z>=2u) return;
    uint queryIndex=terminalIndex(id.xy,id.z);
    Terminal terminal;
    if (!beginQuery(id,terminal)) return;
    float3 n=terminal.normal.xyz, t=tangentFor(n), b=cross(n,t);
    float reach=2.f*max(radiusC,radiusG);
    float2 minimum=float2(1e30f), maximum=float2(-1e30f);
    bool projectionValid=true;
    for (uint corner=0u;corner<4u;++corner)
    {
        float2 pixel;
        float3 p=terminal.position.xyz+((corner&1u)!=0u?reach:-reach)*t+((corner&2u)!=0u?reach:-reach)*b;
        bool valid=projectPoint(p,pixel);
        projectionValid=projectionValid&&valid;
        minimum=min(minimum,pixel); maximum=max(maximum,pixel);
    }
    bool needWorld=!projectionValid || any(minimum<0.f) || any(maximum>=float2(screenDim));
    bool world=needWorld&&worldFallback;
    if (needWorld && !worldFallback) { addCounter(19u,1u);gQueryStatus[queryIndex]=8u; }
    if (!projectionValid && !world) return;
    addCounter(world?7u:17u,1u);
    int2 screenMin=int2(floor(max(minimum,0.f)/4.f));
    int2 screenMax=int2(floor(min(maximum,float2(screenDim)-1.f)/4.f));
    int3 worldMin=int3(floor((terminal.position.xyz-reach)/cellSize));
    int3 worldMax=int3(floor((terminal.position.xyz+reach)/cellSize));
    int3 begin=world?worldMin:int3(screenMin,0), end=world?worldMax:int3(screenMax,0);

    float counts[4]={};
    float2 sums[4]={};
    float3 moments[4]={};
    Shape shapes[4];
    float3 resultC={},resultG={};
    float varianceC=0.f,varianceG=0.f;
    uint visits=0u,acceptedC=0u,acceptedG=0u;
    bool overflow=false;
    float2 tri[3];
    receiverTriangle(terminal,t,b,tri);
#if QUALITY_NATIVE_RECEIVERS
    TriangleHit hit=HitInfo(terminal.hit).getTriangleHit();
    VertexData vertex=gScene.getVertexData(hit);
    ShadingData sd=gScene.materials.prepareShadingData(vertex,terminal.key.y,terminal.view.xyz);
    let material=gScene.materials.getMaterialInstance(sd,ExplicitLodTextureSampler(0.f),(uint)MaterialInstanceHints::AdjustShadingNormal);
    float3 shadingNormal=material.getProperties(sd).guideNormal;
    UniformSampleGenerator sg=UniformSampleGenerator(id.xy,seed^epoch);
#endif

    // A first pass estimates geometry/shape only. The opposite fold supplies
    // each numerator in the second pass; there is no photon-count denominator.
    for (uint pass=0u;pass<2u;++pass)
    {
        for (int z=begin.z;z<=end.z && !overflow;++z)
        for (int y=begin.y;y<=end.y && !overflow;++y)
        for (int x=begin.x;x<=end.x && !overflow;++x)
        {
            int3 cell=int3(x,y,z);
            uint address=world||stage>=6u?hashCell(cell,terminal.key.x,terminal.key.z):uint(y)*((screenDim.x+3u)/4u)+uint(x);
            uint index=world?gWorldHeads[address]:gScreenHeads[address];
            uint chain=0u;
            while(index!=kInvalid)
            {
                if (index>=capacity || ++chain>65536u || ++visits>131072u) { overflow=true; break; }
                Photon photon=gPhotons[index];
                index=world?photon.nextWorld:photon.nextScreen;
                if (world && any(int3(floor(photon.position/cellSize))!=cell)) continue;
                if (!world && stage>=6u)
                {
                    float2 projected;
                    if (!projectPoint(photon.position,projected) || any(int2(floor(projected/4.f))!=cell.xy)) continue;
                }
                if (!sameReceiver(photon,terminal)) continue;
                float3 delta=photon.position-terminal.position.xyz;
                float2 local=float2(dot(delta,t),dot(delta,b));
                uint bin=(photon.kind&2u)!=0u ? (photon.kind&1u) : 2u+(photon.kind&1u);
                float radius=bin<2u?radiusC:radiusG;
                if (pass==0u)
                {
                    if (any(abs(local)>radius)) continue;
                    counts[bin]+=1.f; sums[bin]+=local;
                    moments[bin]+=float3(local.x*local.x,local.x*local.y,local.y*local.y);
                }
                else
                {
                    Shape shape=shapes[bin^1u];
                    float2 uv=normalizedOffset(local,shape);
                    if (any(abs(uv)>=1.f) || shape.area<=1e-16f) continue;
                    float kernel=stage>=3u?(1.f-abs(uv.x))*(1.f-abs(uv.y)):1.f;
                    float3 power=photon.power*(.5f*kernel/shape.area);
#if QUALITY_NATIVE_RECEIVERS
                    {
                        float cosine=abs(dot(shadingNormal,photon.incoming));
                        if (cosine<=1e-7f) continue;
                        power*=material.eval(sd,photon.incoming,sg)/cosine;
                    }
#endif
                    float value=dot(power,float3(.2126f,.7152f,.0722f));
                    if (bin<2u) { resultC+=power; varianceC+=value*value; ++acceptedC; }
                    else { resultG+=power; varianceG+=value*value; ++acceptedG; }
                }
            }
        }
        if (pass==0u)
            for (uint s=0u;s<4u;++s)
            {
                shapes[s]=shapeFor(s,counts[s],sums[s],moments[s],tri[0],tri[1],tri[2]);
            }
    }
    addCounter(6u,visits);
    saveSupport(id,shapes);
    if (overflow) { addCounter(16u,1u);gQueryStatus[queryIndex]|=128u;resultC={};resultG={}; }
    if (!all(isfinite(resultC)) || !all(isfinite(resultG))) { addCounter(20u,1u);gQueryStatus[queryIndex]|=64u;resultC={};resultG={}; }
    if (acceptedC+acceptedG==0u) { addCounter(8u,1u);gQueryStatus[queryIndex]|=16u; }
    addCounter(22u,acceptedC); addCounter(23u,acceptedG);
    // A shot-noise proxy, not a confidence interval for correlated paths.
    gCaustic[id]=float4(resultC,varianceC);
    gGlobal[id]=float4(resultG,varianceG);
    if (id.z==0u) gDiagnostic[id.xy]=float4(float(world),float(acceptedC),float(acceptedG),float(overflow));
}
#ifndef QUALITY_INCLUDE_REFERENCE_ONLY
[numthreads(8,8,1)]
void main(uint3 dispatchID:SV_DispatchThreadID,uint3 groupID:SV_GroupID,uint groupIndex:SV_GroupIndex)
{
    uint3 id;
    if (mapQueryID(dispatchID,groupID,groupIndex,id)) gatherReference(id);
}
#endif
