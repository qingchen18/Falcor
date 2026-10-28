import Scene.Raytracing;
import Scene.Material.MaterialFactory;
import Utils.Sampling.SampleGenerator;
import Utils.Math.MathHelpers;
import Rendering.Lights.LightHelpers;
#include "Common.slangh"
#include "FastBins.slangh"
Texture2D<int> gLightSample;
StructuredBuffer<uint2> gAnalyticQuotas;
StructuredBuffer<uint2> gEmissiveQuotas;
RWStructuredBuffer<Photon> gPhotons;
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
};
void event(uint i) { addCounter(i,1u); }
float3 localToWorld(float3 normal, float3 v)
{
    float3 t=tangentFor(normal);
    return t*v.x + cross(normal,t)*v.y + normal*v.z;
}
void storePhoton(PhotonPath path, VertexData vertex, ShadingData sd, uint2 surface, uint primitive)
{
    bool caustic = path.priorSpecular != 0u && path.sawSpecular != 0u;
    if ((caustic && !enableCaustic) || (!caustic && !enableGlobal)) return;
    event(caustic ? 3u : 4u);
    uint index;
    InterlockedAdd(gCounters[1],1u,index);
    if (index>=capacity) { event(2); return; }
    Photon p = {};
    p.position=vertex.posW; p.normal=sd.getOrientedFaceNormal(); p.power=path.power;
    p.incoming=-WorldRayDirection(); p.primitive=primitive; p.surface=surface;
    p.kind=path.fold | (caustic ? 2u : 0u) | (sd.frontFacing ? 4u : 0u);
    p.nextWorld=kInvalid; p.nextScreen=kInvalid;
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
    if (!valid) { event(11);path.terminated=1u;return; }
    if (!all(isfinite(sample.wo)) || !all(isfinite(sample.weight)))
    { event(20);path.terminated=1u;return; }
    if (any(sample.weight<0.f))
    { event(11); path.terminated=1u; return; }
    float3 weight=sample.weight;
    if (sd.mtl.getMaterialType()==MaterialType::Standard && sample.isLobe(LobeType::Transmission) && !sample.isLobe(LobeType::Diffuse))
    {
        float ior=float(sd.mtl.getIoR());
        float eta=sd.frontFacing ? sd.IoR/ior : ior/sd.IoR;
        weight/=max(eta*eta,1e-12f);
    }
    path.power*=weight;
    if (!all(isfinite(path.power)) || any(path.power<0.f)) { path.terminated=1u; event(20); return; }
    if (!any(path.power>0.f)) { path.terminated=1u; return; }
    if (path.bounce>=2u)
    {
        float survival=clamp(max(weight.x,max(weight.y,weight.z)),.05f,.95f);
        if (sampleNext1D(path.sg)>=survival) { path.terminated=1u; event(12); return; }
        path.power/=survival;
    }
    bool specular=!sample.isLobe(LobeType::Diffuse);
    path.priorSpecular=path.priorSpecular!=0u && specular ? 1u : 0u;
    path.sawSpecular=path.sawSpecular!=0u || specular ? 1u : 0u;
    path.origin=sd.computeRayOrigin(sample.isLobe(LobeType::Reflection));
    path.direction=sample.wo;
}
[shader("raygeneration")]
void rayGen()
{
    uint2 index=DispatchRaysIndex().xy;
    int encoded=gLightSample[index];
    if (encoded==0) return;
    uint packed=uint(abs(encoded));
    uint fold=packed&1u;
    int source=encoded<0 ? -int(packed>>1u) : int(packed>>1u);
    uint flat=index.y*DispatchRaysDimensions().x+index.x;
    PhotonPath path={};
    path.sg=SampleGenerator(index,qualitySeedHash(flat+seed) ^ qualitySeedHash(epoch+0x937ab5u));
    path.fold=fold; path.priorSpecular=1u;
    float3 position,direction,power;
    if (source<0)
    {
        uint lightID=uint(-source-1);
        LightData light=gScene.getLight(lightID);
        float2 u=sampleNext2D(path.sg);
        float pdf;
        if (light.openingAngle>=M_PI) { direction=sample_sphere(u); pdf=M_1_4PI; }
        else
        {
            float cosine=cos(light.openingAngle);
            direction=localToWorld(normalize(light.dirW),sample_cone(u,cosine));
            pdf=1.f/max(1e-20f,M_2PI*(1.f-cosine));
        }
        float cosine=clamp(dot(direction,light.dirW),-1.f,1.f);
        float falloff=cosine<light.cosOpeningAngle ? 0.f : 1.f;
        if (light.penumbraAngle>0.f) falloff*=smoothstep(0.f,light.penumbraAngle,light.openingAngle-acos(cosine));
        power=light.intensity * (falloff/(float(gAnalyticQuotas[lightID][fold])*pdf));
        position=light.posW;
    }
    else
    {
        uint id=uint(source-1);
        EmissiveTriangle triangle=gScene.lightCollection.getTriangle(id);
        float3 bary=sample_triangle(sampleNext2D(path.sg));
        position=triangle.getPosition(bary);
        float pdf;
        direction=localToWorld(triangle.normal,sample_cosine_hemisphere_polar(sampleNext2D(path.sg),pdf));
        power=gScene.materials.evalEmissive(triangle.materialID,triangle.getTexCoord(bary)) *
              (triangle.area*M_PI/float(gEmissiveQuotas[id][fold]));
    }
    event(0);
    if (!all(isfinite(power)) || !all(isfinite(direction))) { event(20); return; }
    if (!any(power>0.f)) return;
    path.power=power;
    RayDesc ray; ray.Origin=position+direction*1e-5f; ray.Direction=direction; ray.TMin=0.f; ray.TMax=10000.f;
    for (uint bounce=0u; bounce<maxBounces && path.terminated==0u; ++bounce)
    {
        path.bounce=bounce;
        TraceRay(gScene.rtAccel,RAY_FLAG_NONE,0xff,0,1,0,ray,path);
        ray.Origin=path.origin; ray.Direction=path.direction;
    }
}
