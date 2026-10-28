import Scene.Raytracing;
import Scene.Material.MaterialFactory;
import Utils.Sampling.SampleGenerator;
import Utils.Math.MathHelpers;
import Rendering.Lights.LightHelpers;
#include "Common.slangh"
Texture2D<int> gLightSample;
Texture2D<uint> gEmissionOrdinals;
StructuredBuffer<uint2> gAnalyticQuotas;
StructuredBuffer<uint2> gFirstReceivers;
RWStructuredBuffer<PhotonProbe> gProbeHits;
RWStructuredBuffer<uint> gCounters;
struct ProbePath
{
    float3 origin;
    float3 direction;
    float3 power;
    SampleGenerator sg;
    uint done;
    uint valid;
    uint bounce;
    uint signature;
    float3 position;
    float3 normal;
    uint2 surface;
    uint side;
};
float3 probeLocalToWorld(float3 n,float3 v)
{
    float3 t=tangentFor(n);
    return t*v.x+cross(n,t)*v.y+n*v.z;
}
[shader("miss")]
void miss(inout ProbePath path) { path.done=1u; }
[shader("anyhit")]
void anyHit(inout ProbePath path,BuiltInTriangleIntersectionAttributes a)
{
    let instance=getGeometryInstanceID();
    VertexData v=getVertexData(instance,PrimitiveIndex(),a);
    if (gScene.materials.alphaTest(v,gScene.getMaterialID(instance),0.f)) IgnoreHit();
}
[shader("closesthit")]
void closestHit(inout ProbePath path,BuiltInTriangleIntersectionAttributes a)
{
    let instance=getGeometryInstanceID();
    uint materialID=gScene.getMaterialID(instance);
    VertexData vertex=getVertexData(instance,PrimitiveIndex(),a);
    ShadingData sd=gScene.materials.prepareShadingData(vertex,materialID,-WorldRayDirection());
    let material=gScene.materials.getMaterialInstance(sd,ExplicitLodTextureSampler(0.f),(uint)MaterialInstanceHints::AdjustShadingNormal);
    let properties=material.getProperties(sd);
    if (any(properties.diffuseReflectionAlbedo>1e-6f)||(nativeReceivers&&properties.roughness>0.f))
    {
        path.position=vertex.posW;path.normal=sd.getOrientedFaceNormal();
        path.surface=uint2(instance.index,materialID);path.side=sd.frontFacing?4u:0u;
        path.valid=1u;path.done=1u;return;
    }
    if (path.bounce+1u>=maxBounces) { path.done=1u;return; }
    BSDFSample sample={};
    if (!material.sample(sd,path.sg,sample,true)||!all(isfinite(sample.wo))||!all(isfinite(sample.weight))||any(sample.weight<0.f))
    { path.done=1u;return; }
    float3 weight=sample.weight;
    if (sd.mtl.getMaterialType()==MaterialType::Standard&&sample.isLobe(LobeType::Transmission)&&!sample.isLobe(LobeType::Diffuse))
    {
        float ior=float(sd.mtl.getIoR());
        float eta=sd.frontFacing?sd.IoR/ior:ior/sd.IoR;
        weight/=max(eta*eta,1e-12f);
    }
    path.power*=weight;
    if (!all(isfinite(path.power))||!any(path.power>0.f)) { path.done=1u;return; }
    if (path.bounce>=2u)
    {
        float survival=clamp(max(weight.x,max(weight.y,weight.z)),.05f,.95f);
        if (sampleNext1D(path.sg)>=survival) { path.done=1u;return; }
        path.power/=survival;
    }
    path.signature=qualitySeedHash(path.signature^qualitySeedHash(instance.index+17u*materialID)^
        qualitySeedHash(sample.lobeType+uint(sd.frontFacing)*65537u));
    path.origin=sd.computeRayOrigin(sample.isLobe(LobeType::Reflection));path.direction=sample.wo;
}
[shader("raygeneration")]
void rayGen()
{
    uint2 index=DispatchRaysIndex().xy;
    uint flat=index.y*DispatchRaysDimensions().x+index.x,axis=DispatchRaysIndex().z;
    gProbeHits[flat*2u+axis]=(PhotonProbe)0;
    int encoded=gLightSample[index];
    if (encoded>=0||gFirstReceivers[flat].x==kInvalid) return;
    uint packed=uint(-encoded),fold=packed&1u,lightID=(packed>>1u)-1u,count=gAnalyticQuotas[lightID][fold];
    ProbePath path={};
    path.sg=SampleGenerator(index,qualitySeedHash(flat+seed)^qualitySeedHash(epoch+0x937ab5u));
    sampleNext2D(path.sg); // Same dimensions as the primary emitter sample.
    SampleGenerator cellSG=SampleGenerator(uint2(lightID,fold),qualitySeedHash(epoch+0x53a9u)^qualitySeedHash(seed));
    float2 jitter=sampleNext2D(cellSG);
    uint ordinal=gEmissionOrdinals[index],rows=max(1u,uint(sqrt(float(count))));
    uint base=count/rows,extra=count%rows,split=extra*(base+1u);
    uint row=ordinal<split?ordinal/(base+1u):extra+(ordinal-split)/base;
    uint columns=base+(row<extra?1u:0u),start=row*base+min(row,extra),column=ordinal-start;
    float2 spacing=float2(1.f/float(columns),float(columns)/float(count));
    float2 u=float2((float(column)+jitter.x)*spacing.x,(float(start)+jitter.y*float(columns))/float(count));
    float step=spacing[axis]*.25f;
    if (u[axis]+step>=1.f) step=-step;
    u[axis]+=step;
    LightData light=gScene.getLight(lightID);
    float3 direction;
    if (light.openingAngle>=M_PI) direction=sample_sphere(u);
    else direction=probeLocalToWorld(normalize(light.dirW),sample_cone(u,cos(light.openingAngle)));
    path.power=light.intensity; // Preserve zero color channels; source scale cancels in probe geometry.
    RayDesc ray;ray.Origin=light.posW+direction*1e-5f;ray.Direction=direction;ray.TMin=0.f;ray.TMax=10000.f;
    for (uint bounce=0u;bounce<maxBounces&&path.done==0u;++bounce)
    {
        path.bounce=bounce;
        InterlockedAdd(gCounters[42u],1u);
        TraceRay(gScene.rtAccel,RAY_FLAG_NONE,0xff,0,1,0,ray,path);
        ray.Origin=path.origin;ray.Direction=path.direction;
    }
    if (path.valid!=0u)
    {
        PhotonProbe hit;
        hit.position=float4(path.position,spacing[axis]/step);
        hit.normal=float4(path.normal,float(path.side));hit.key=uint4(path.surface,path.signature,0u);
        gProbeHits[flat*2u+axis]=hit;
    }
}
