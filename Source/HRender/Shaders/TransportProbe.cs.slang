// 验收直接调用生产采样器；GPU 上合并样本，避免保存逐光子的过程数据。
import Scene.Scene;
import Scene.Material.MaterialFactory;
import Utils.Sampling.UniformSampleGenerator;
import HRender.Shaders.TransportSampling;

struct TransportResult { float4 weightValid; float4 events; float4 reflected; float4 transmitted; };
RWStructuredBuffer<TransportResult> gResults;
cbuffer PerFrameCB { uint materialID; uint caseIndex; uint mode; uint backface; float cosTheta; };

[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= 1024u) return;
    VertexData v = {};
    v.normalW = v.faceNormalW = float3(0,0,1);
    v.tangentW = float4(1,0,0,1);
    v.texC = float2(.5f);
    float3 wi = float3(sqrt(max(0.f,1.f-cosTheta*cosTheta)),0,backface!=0u?-cosTheta:cosTheta);
    ShadingData sd = gScene.materials.prepareShadingData(v,materialID,wi);
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
    let material = gScene.materials.getMaterialInstance(sd,ExplicitLodTextureSampler(0.f),hints);
    let properties = material.getProperties(sd);
    TransportResult r = {};
    for (uint i=0u;i<64u;++i)
    {
        UniformSampleGenerator sg = UniformSampleGenerator(uint2(tid.x,i),1337u);
        BSDFSample s = {};
        bool valid=false,handled=false;
        if (mode==2u) handled=sampleWeightedTransmission(gScene.materials,sd,properties,hints,s,valid);
        if (!handled) valid=sampleTransportMaterial(sd,material,sg,s,mode!=0u);
        r.events.w += handled ? 1.f : 0.f;
        if (!valid) continue;
        bool reflection=s.isLobe(LobeType::Reflection);
        r.weightValid += float4(s.weight,1.f);
        r.events.xyz += float3(reflection?1.f:0.f,reflection?0.f:1.f,isTransportReceiver(sd)?1.f:0.f);
        if (reflection) r.reflected += float4(s.weight,1.f);
        else r.transmitted += float4(s.weight,1.f);
    }
    gResults[caseIndex*1024u+tid.x]=r;
}

[numthreads(64,1,1)]
void adjoint(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x>=64u) return;
    VertexData v = {};
    v.normalW=float3(.6f,0,.8f);v.faceNormalW=float3(0,0,1);
    v.tangentW=float4(.8f,0,-.6f,1);v.texC=float2(.5f);
    ShadingData sd=gScene.materials.prepareShadingData(v,materialID,normalize(float3(.3f,0,1)));
    let material=gScene.materials.getMaterialInstance(sd,ExplicitLodTextureSampler(0.f),(uint)MaterialInstanceHints::AdjustShadingNormal);
    UniformSampleGenerator a=UniformSampleGenerator(uint2(tid.x,0),7331u),b=a;
    BSDFSample flux={},radiance={};
    bool va=sampleTransportMaterial(sd,material,a,flux,false);
    bool vb=sampleTransportMaterial(sd,material,b,radiance,true);
    TransportResult r={};
    r.weightValid=float4(flux.weight,va?1.f:0.f);
    r.events=float4(radiance.weight,vb?1.f:0.f);
    r.reflected=float4(radiance.wo,radiance.isLobe(LobeType::Transmission)?1.f:0.f);
    r.transmitted=float4(material.getProperties(sd).guideNormal,transportEta(sd));
    gResults[caseIndex*64u+tid.x]=r;
}
