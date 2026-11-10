import Scene.Raytracing;
import Scene.Material.MaterialFactory;
import Utils.Sampling.SampleGenerator;
import Utils.Math.MathHelpers;
import Rendering.Lights.LightHelpers;
#include "Common.slangh"
#include "FastBins.slangh"
Texture2D<int> gLightSample;
Texture2D<uint> gEmissionOrdinals;
RWStructuredBuffer<PhotonFootprint> gFootprints;
RWStructuredBuffer<uint2> gFirstReceivers;
RWStructuredBuffer<PhotonProbe> gProbeHits;
StructuredBuffer<uint2> gAnalyticQuotas;
StructuredBuffer<uint2> gEmissiveQuotas;
#if REALTIME_COMPACT_RECORDS
RWStructuredBuffer<CompactPhoton> gPhotons;
#else
RWStructuredBuffer<Photon> gPhotons;
#endif
RWStructuredBuffer<uint> gScreenHeads;
RWStructuredBuffer<uint> gWorldHeads;
RWStructuredBuffer<uint> gCounters;
#include "Counters.slangh"
#if QUALITY_FAST_BINS
RWStructuredBuffer<uint64_t> gFastKeys;
RWStructuredBuffer<uint> gFastHeads;
RWStructuredBuffer<uint64_t> gPilotKeys;
RWStructuredBuffer<uint> gPilotHeads;
#endif
struct PhotonPath
{
    float3 power;
    float3 origin;
    float3 direction;
    SampleGenerator sg;
    uint terminated;
    uint priorSpecular;
    uint sawSpecular;
    uint bounce;
    uint fold;
    uint firstIndex;
    uint signature;
    uint firstSignature;
    uint probe;
    float3 receiverPosition;
    float3 receiverNormal;
    uint2 receiverSurface;
    uint receiverSide;
    uint receiverValid;
};
void event(uint i) { addCounter(i,1u); }
float3 localToWorld(float3 normal, float3 v)
{
    float3 t=tangentFor(normal);
    return t*v.x + cross(normal,t)*v.y + normal*v.z;
}
void storePhoton(inout PhotonPath path, VertexData vertex, ShadingData sd, uint2 surface, uint primitive)
{
    bool caustic = path.priorSpecular != 0u && path.sawSpecular != 0u;
    if ((caustic && !enableCaustic) || (!caustic && !enableGlobal)) return;
    event(caustic ? 3u : 4u);
    uint index;
#if REALTIME_DENSITY_RECORDS
    uint first = 0u;
    uint waveCount = WaveActiveCountBits(true);
    if (WaveIsFirstLane()) InterlockedAdd(gCounters[1], waveCount, first);
    index = WaveReadLaneFirst(first) + WavePrefixCountBits(true);
#else
    InterlockedAdd(gCounters[1],1u,index);
#endif
    if (index>=capacity) { event(2); return; }
#if REALTIME_COMPACT_RECORDS
    CompactPhoton p;
    p.position = vertex.posW;
    p.normal = sd.getOrientedFaceNormal();
    p.power = path.power;
    p.instance = surface.x;
    p.material = surface.y;
    p.kind = path.fold | (caustic ? 2u : 0u) | (sd.frontFacing ? 4u : 0u);
#else
    Photon p = {};
    p.position=vertex.posW; p.normal=sd.getOrientedFaceNormal(); p.power=path.power;
    p.incoming=-WorldRayDirection(); p.primitive=primitive; p.surface=surface;
    p.kind=path.fold | (caustic ? 2u : 0u) | (sd.frontFacing ? 4u : 0u);
    p.nextWorld=kInvalid; p.nextScreen=kInvalid;
#if !REALTIME_DENSITY_RECORDS
    float2 pixel;
    if (projectPoint(p.position,pixel) && all(pixel>=0.f) && all(pixel<float2(screenDim)))
    {
        uint2 cell=uint2(pixel)/4u;
        uint address=stage>=6u?hashCell(int3(cell,0),surface.x,primitive):cell.y*((screenDim.x+3u)/4u)+cell.x;
        InterlockedExchange(gScreenHeads[address],index,p.nextScreen);
        event(5);
    }
    if (worldFallback)
    {
        int3 cell=int3(floor(p.position/cellSize));
        uint hash=hashCell(cell,surface.x,primitive);
        InterlockedExchange(gWorldHeads[hash],index,p.nextWorld);
    }
#if QUALITY_FAST_BINS
    p.padding=uint2(kInvalid);
    uint64_t key;
    bool inserted=false;
    if (fastKey(int3(floor(p.position/fastCellSize)),surface.x,primitive,key))
    {
        uint address=fastHash(key);
        for (uint probe=0u;probe<64u;++probe)
        {
            uint64_t previous;
            InterlockedCompareExchange(gFastKeys[address],uint64_t(0),key,previous);
            if (previous==uint64_t(0) || previous==key)
            {
                InterlockedExchange(gFastHeads[address],index,p.padding.y);
                inserted=true;
                break;
            }
            address=(address+1u)&kFastMask;
        }
    }
    if (!inserted) { event(24u);event(29u);InterlockedOr(gCounters[30],1u); }
    inserted=false;
    if (fastKey(int3(floor(p.position/pilotCellSize)),surface.x,primitive,key))
    {
        uint address=fastHash(key)&kPilotMask;
        for (uint probe=0u;probe<64u;++probe)
        {
            uint64_t previous;
            InterlockedCompareExchange(gPilotKeys[address],uint64_t(0),key,previous);
            if (previous==uint64_t(0) || previous==key)
            {
                InterlockedExchange(gPilotHeads[address],index,p.padding.x);
                inserted=true;
                break;
            }
            address=(address+1u)&kPilotMask;
        }
    }
    if (!inserted) { event(24u);event(28u);InterlockedOr(gCounters[30],1u); }
#endif
    gFootprints[index]=(PhotonFootprint)0;
    if (path.firstIndex==kInvalid) { path.firstIndex=index;path.firstSignature=path.signature; }
#endif
#endif
    gPhotons[index]=p;
}
[shader("miss")]
void miss(inout PhotonPath path) { path.terminated=1u; }
[shader("anyhit")]
void anyHit(inout PhotonPath path, BuiltInTriangleIntersectionAttributes a)
{
    let instance=getGeometryInstanceID();
    VertexData v=getVertexData(instance,PrimitiveIndex(),a);
    if (gScene.materials.alphaTest(v,gScene.getMaterialID(instance),0.f)) IgnoreHit();
}
[shader("closesthit")]
void closestHit(inout PhotonPath path, BuiltInTriangleIntersectionAttributes a)
{
    let instance=getGeometryInstanceID();
    VertexData vertex=getVertexData(instance,PrimitiveIndex(),a);
    uint materialID=gScene.getMaterialID(instance);
    ShadingData sd=gScene.materials.prepareShadingData(vertex,materialID,-WorldRayDirection());
    let material=gScene.materials.getMaterialInstance(sd,ExplicitLodTextureSampler(0.f),(uint)MaterialInstanceHints::AdjustShadingNormal);
    let properties=material.getProperties(sd);
    bool diffuse=any(properties.diffuseReflectionAlbedo>1e-6f);
    bool receiver=diffuse || (nativeReceivers && properties.roughness>0.f);
    if (receiver && REALTIME_PROBE_PASS!=0)
    {
        path.receiverPosition=vertex.posW;path.receiverNormal=sd.getOrientedFaceNormal();
        path.receiverSurface=uint2(instance.index,materialID);path.receiverSide=sd.frontFacing?4u:0u;
        path.receiverValid=1u;path.terminated=1u;return;
    }
    if (receiver) storePhoton(path,vertex,sd,uint2(instance.index,materialID),PrimitiveIndex());
    if (path.bounce+1u>=maxBounces) { path.terminated=1u; return; }
    BSDFSample sample = {};
    bool valid;
    if (diffuse && !nativeReceivers)
    {
        // Explicit Lambert receiver contract, shared with independent PBRT.
        float pdf;
        sample.wo=localToWorld(sd.getOrientedFaceNormal(),sample_cosine_hemisphere_polar(sampleNext2D(path.sg),pdf));
        sample.weight=properties.diffuseReflectionAlbedo;
        sample.lobeType=(uint)LobeType::DiffuseReflection;
        valid=true;
    }
    else valid=material.sample(sd,path.sg,sample,true);
    if (!valid) { if (path.probe==0u) event(11);path.terminated=1u;return; }
    if (!all(isfinite(sample.wo)) || !all(isfinite(sample.weight)))
    { if (path.probe==0u) event(20);path.terminated=1u;return; }
    if (any(sample.weight<0.f))
    { if (path.probe==0u) event(11); path.terminated=1u; return; }
    float3 weight=sample.weight;
    if (sd.mtl.getMaterialType()==MaterialType::Standard && sample.isLobe(LobeType::Transmission) && !sample.isLobe(LobeType::Diffuse))
    {
        float ior=float(sd.mtl.getIoR());
        float eta=sd.frontFacing ? sd.IoR/ior : ior/sd.IoR;
        weight/=max(eta*eta,1e-12f);
    }
    path.power*=weight;
    if (!all(isfinite(path.power)) || any(path.power<0.f)) { path.terminated=1u; if (path.probe==0u) event(20); return; }
    if (!any(path.power>0.f)) { path.terminated=1u; return; }
    bool earlyDiffuse = REALTIME_DENSITY_EARLY_ROULETTE != 0 && diffuse && path.bounce < 2u;
    if (path.bounce>=2u || earlyDiffuse)
    {
        float survival=clamp(max(weight.x,max(weight.y,weight.z)),.05f,.95f);
        if (earlyDiffuse) survival=max(.65f,survival);
        if (sampleNext1D(path.sg)>=survival) { path.terminated=1u; if (path.probe==0u) event(12); return; }
        path.power/=survival;
    }
    bool specular=!sample.isLobe(LobeType::Diffuse);
    path.priorSpecular=path.priorSpecular!=0u && specular ? 1u : 0u;
    path.sawSpecular=path.sawSpecular!=0u || specular ? 1u : 0u;
    path.signature=qualitySeedHash(path.signature ^ qualitySeedHash(instance.index+17u*materialID) ^
        qualitySeedHash(sample.lobeType+uint(sd.frontFacing)*65537u));
    path.origin=sd.computeRayOrigin(sample.isLobe(LobeType::Reflection));
    path.direction=sample.wo;
}
// Equal-area strata for arbitrary N; no rounded or hidden photon budget.
float2 emissionStratum(uint ordinal,uint count,float2 jitter,out float2 spacing)
{
    uint rows=max(1u,uint(sqrt(float(count))));
    uint base=count/rows,extra=count%rows,split=extra*(base+1u);
    uint row=ordinal<split?ordinal/(base+1u):extra+(ordinal-split)/base;
    uint columns=base+(row<extra?1u:0u);
    uint start=row*base+min(row,extra),column=ordinal-start;
    spacing=float2(1.f/float(columns),float(columns)/float(count));
    return float2((float(column)+jitter.x)*spacing.x,(float(start)+jitter.y*float(columns))/float(count));
}
void analyticEmission(LightData light,float2 u,uint count,out float3 direction,out float3 power)
{
    float pdf;
    if (light.openingAngle>=M_PI) { direction=sample_sphere(u);pdf=M_1_4PI; }
    else
    {
        float cosine=cos(light.openingAngle);
        direction=localToWorld(normalize(light.dirW),sample_cone(u,cosine));
        pdf=1.f/max(1e-20f,M_2PI*(1.f-cosine));
    }
    float cosine=clamp(dot(direction,light.dirW),-1.f,1.f);
    float falloff=cosine<light.cosOpeningAngle?0.f:1.f;
    if (light.penumbraAngle>0.f) falloff*=smoothstep(0.f,light.penumbraAngle,light.openingAngle-acos(cosine));
    power=light.intensity*(falloff/(float(count)*pdf));
}
void tracePath(inout PhotonPath path,float3 position,float3 direction)
{
    RayDesc ray;ray.Origin=position+direction*1e-5f;ray.Direction=direction;ray.TMin=0.f;ray.TMax=10000.f;
    for (uint bounce=0u;bounce<maxBounces&&path.terminated==0u;++bounce)
    {
        path.bounce=bounce;
        event(path.probe!=0u?42u:43u);
        TraceRay(gScene.rtAccel,RAY_FLAG_NONE,0xff,0,1,0,ray,path);
        ray.Origin=path.origin;ray.Direction=path.direction;
    }
}
[shader("raygeneration")]
void rayGen()
{
    uint2 index=DispatchRaysIndex().xy;
    int encoded=gLightSample[index];
    uint flat=index.y*DispatchRaysDimensions().x+index.x;
#if REALTIME_PROBE_PASS
    uint probeAxis=DispatchRaysIndex().z;
    gProbeHits[flat*2u+probeAxis]=(PhotonProbe)0;
    if (encoded>=0 || gFirstReceivers[flat].x==kInvalid) return;
#else
#if !REALTIME_DENSITY_RECORDS
    gFirstReceivers[flat]=uint2(kInvalid,0u);
#endif
    if (encoded==0) return;
#endif
    uint packed=uint(abs(encoded)),fold=packed&1u;
    int source=encoded<0?-int(packed>>1u):int(packed>>1u);
    PhotonPath path={};
    path.sg=SampleGenerator(index,qualitySeedHash(flat+seed)^qualitySeedHash(epoch+0x937ab5u));
    path.fold=fold;path.priorSpecular=1u;path.firstIndex=kInvalid;path.probe=REALTIME_PROBE_PASS;
    float3 position,direction,power;
    float2 u={},spacing={};
    if (source<0)
    {
        uint lightID=uint(-source-1),count=gAnalyticQuotas[lightID][fold];
        LightData light=gScene.getLight(lightID);
        u=sampleNext2D(path.sg); // Preserve the baseline BSDF RNG dimension.
#if REALTIME_MODE >= 1
        SampleGenerator cellSG=SampleGenerator(uint2(lightID,fold),qualitySeedHash(epoch+0x53a9u)^qualitySeedHash(seed));
        u=emissionStratum(gEmissionOrdinals[index],count,sampleNext2D(cellSG),spacing);
#endif
        analyticEmission(light,u,count,direction,power);
        position=light.posW;
    }
    else
    {
        // 4D emissive sources retain the exact original estimator in RT2.
        uint id=uint(source-1);
        EmissiveTriangle triangle=gScene.lightCollection.getTriangle(id);
        float3 bary=sample_triangle(sampleNext2D(path.sg));
        position=triangle.getPosition(bary);
        float pdf;
        direction=localToWorld(triangle.normal,sample_cosine_hemisphere_polar(sampleNext2D(path.sg),pdf));
        power=gScene.materials.evalEmissive(triangle.materialID,triangle.getTexCoord(bary))*(triangle.area*M_PI/float(gEmissiveQuotas[id][fold]));
    }
#if !REALTIME_PROBE_PASS
    event(0);
#endif
    if (!all(isfinite(power))||!all(isfinite(direction))) { event(20);return; }
    if (!any(power>0.f)) return;
    path.power=power;
#if REALTIME_PROBE_PASS
    float step=spacing[probeAxis]*.25f;
    if (u[probeAxis]+step>=1.f) step=-step;
    u[probeAxis]+=step;
    LightData light=gScene.getLight(uint(-source-1));
    float3 ignoredPower;
    analyticEmission(light,u,gAnalyticQuotas[uint(-source-1)][fold],direction,ignoredPower);
    tracePath(path,position,direction);
    if (path.receiverValid!=0u)
    {
        PhotonProbe hit;
        hit.position=float4(path.receiverPosition,spacing[probeAxis]/step);
        hit.normal=float4(path.receiverNormal,float(path.receiverSide));
        hit.key=uint4(path.receiverSurface,path.signature,0u);
        gProbeHits[flat*2u+probeAxis]=hit;
    }
#else
    tracePath(path,position,direction);
#if !REALTIME_DENSITY_RECORDS
    if (source<0) gFirstReceivers[flat]=uint2(path.firstIndex,path.firstSignature);
#endif
#endif
}
