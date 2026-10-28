// P2 GPU contract probe; synthetic vertices, real scene material instances.
import Scene.Scene;
import Scene.Material.MaterialFactory;
import Utils.Sampling.TinyUniformSampleGenerator;
import LegacySampling;

struct ProbeResult
{
    float4 guideNormalRoughness;
    float4 sampleDirectionPdf;
    float4 sampleWeightValid;
    float4 evalSamplePdf;
    float4 evalDirectionCos;
    float4 materialInfo;
};

RWStructuredBuffer<ProbeResult> gResults;

cbuffer PerFrameCB
{
    uint4 materialIDs;
    uint materialCount;
    uint sampleIndex;
    uint compatibilityMode; // 0: native importance sampling; 1: legacy reference diagnostic.
    uint reserved;
};

[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= min(materialCount, 4u) * 2u) return;
    uint materialID = materialIDs[i / 2u];
    VertexData v = {};
    v.posW = float3(0.f);
    v.normalW = float3(0.f, 0.f, 1.f);
    v.faceNormalW = v.normalW;
    v.tangentW = float4(1.f, 0.f, 0.f, 1.f);
    v.texC = float2(0.5f);
    ShadingData sd = gScene.materials.prepareShadingData(v, materialID, normalize(float3(0.2f, 0.1f, 1.f)));
    let mi = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f));
    BSDFProperties properties = mi.getProperties(sd);
    TinyUniformSampleGenerator sg = TinyUniformSampleGenerator(uint2(i, 0), sampleIndex);
    BSDFSample bs = {};
    bool valid = compatibilityMode == 1u ? sampleLegacyReference(sd, mi, sg, bs) : mi.sample(sd, sg, bs);

    // A rejected sample has no public result contract; never read its fields.
    if (!valid) bs = {};
    float3 evalSample = valid ? mi.eval(sd, bs.wo, sg) : float3(0.f);
    float samplePdf = valid ? mi.evalPdf(sd, bs.wo) : 0.f;
    float3 evalDirection = (i & 1u) == 0u ? float3(0.f, 0.f, 1.f) : float3(0.8f, 0.f, 0.6f);
    float3 evalValue = mi.eval(sd, evalDirection, sg);

    ProbeResult result;
    result.guideNormalRoughness = float4(properties.guideNormal, properties.roughness);
    result.sampleDirectionPdf = float4(bs.wo, bs.pdf);
    result.sampleWeightValid = float4(bs.weight, valid ? 1.f : 0.f);
    result.evalSamplePdf = float4(evalSample, samplePdf);
    result.evalDirectionCos = float4(evalValue, dot(evalDirection, properties.guideNormal));
    // Flags: bit0=legacy diagnostic; bit1=unported fixed selectors/forced-valid.
    uint policyFlags = compatibilityMode == 1u ? 3u : 0u;
    result.materialInfo = float4(float(materialID), float(bs.lobeType), properties.isTransmissive ? 1.f : 0.f, float(policyFlags));
    gResults[i] = result;
}
