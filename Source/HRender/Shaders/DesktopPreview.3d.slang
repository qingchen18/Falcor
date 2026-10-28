// P2 diagnostic preview. This is not the migrated SSPM/RTPM algorithm.
import Scene.Raster;
import Utils.Sampling.TinyUniformSampleGenerator;
import Rendering.Lights.LightHelpers;

VSOut vsMain(VSIn input)
{
    return defaultVS(input);
}

float4 psMain(VSOut input, uint triangleIndex : SV_PrimitiveID) : SV_TARGET
{
    let lod = ImplicitLodTextureSampler();
    if (alphaTest(input, triangleIndex, lod)) discard;
    float3 viewDir = normalize(gScene.camera.getPosition() - input.posW);
    ShadingData sd = prepareShadingData(input, triangleIndex, viewDir);
    let material = gScene.materials.getMaterialInstance(sd, lod);
    let properties = material.getProperties(sd);
    float3 color = properties.emission + 0.03 * properties.diffuseReflectionAlbedo;
    TinyUniformSampleGenerator sg = TinyUniformSampleGenerator(uint2(input.posH.xy), 0);
    for (uint i = 0; i < gScene.getLightCount(); ++i)
    {
        AnalyticLightSample light;
        evalLightApproximate(sd.posW, gScene.getLight(i), light);
        color += material.eval(sd, light.dir, sg) * light.Li;
    }
    return float4(color, 1.0);
}
