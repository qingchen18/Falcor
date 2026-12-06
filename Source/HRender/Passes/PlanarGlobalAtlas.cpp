#include "PlanarGlobalAtlas.h"
#include "Scene/Material/Material.h"
#include "Scene/Material/StandardMaterial.h"
#include <algorithm>

using namespace Falcor;

namespace hrender
{
namespace
{
constexpr uint32_t kAtlasSide = 256u;
constexpr uint32_t kMaxFaces = 32u;
constexpr uint32_t kMaxInstances = 4096u;
constexpr uint32_t kMaxTrianglesPerInstance = 12u;
}

PlanarGlobalAtlas::PlanarGlobalAtlas(ResourceManager::SharedPtr resources, bool smoothKernel, bool profile, bool generalPbr)
    : mpResources(std::move(resources)), mProfile(profile), mGeneralPbr(generalPbr)
{
    auto device = mpResources->getDevice();
    auto scene = mpResources->getScene();
    ProgramDesc geometry;
    geometry.addShaderModules(scene->getShaderModules());
    geometry.addShaderLibrary("HRender/Shaders/SSPM/PlanarGlobalGeometry.cs.slang").csEntry("prepare");
    geometry.addTypeConformances(scene->getTypeConformances());
    mpPrepare = ComputePass::create(device, geometry, scene->getSceneDefines());

    DefineList defines;
    defines.add("HRENDER_SMOOTH_GLOBAL", smoothKernel ? "1" : "0");
    const char* density = "HRender/Shaders/SSPM/PlanarGlobalDensity.cs.slang";
    mpHorizontal = ComputePass::create(device, density, "horizontal", defines);
    mpVertical = ComputePass::create(device, density, "vertical", defines);
    mpState = mpResources->createStructuredBuffer(4u, 3u);
    mpCounts = mpResources->createStructuredBuffer(4u, 3u);
    Sampler::Desc sampler;
    sampler.setFilterMode(TextureFilteringMode::Linear, TextureFilteringMode::Linear, TextureFilteringMode::Point);
    sampler.setAddressingMode(TextureAddressingMode::Clamp, TextureAddressingMode::Clamp, TextureAddressingMode::Clamp);
    mpSampler = device->createSampler(sampler);
}

void PlanarGlobalAtlas::prepare(RenderContext* context)
{
    if (!mDirty) return;
    const auto scene = mpResources->getScene();
    const uint32_t instances = scene->getGeometryInstanceCount();
    mInstances = std::min(instances, kMaxInstances);
    std::vector<uint2> ranges(std::max(1u, mInstances), uint2(0u));
    uint32_t unmapped = 0u;
    uint32_t faces = 0u;
    for (uint32_t i = 0u; i < instances; ++i)
    {
        const auto& instance = scene->getGeometryInstance(i);
        if (instance.materialID >= scene->getMaterialCount())
        {
            ++unmapped;
            continue;
        }
        const auto& material = scene->getMaterial(MaterialID{instance.materialID});
        if (!mGeneralPbr)
        {
            if (material->getType() != MaterialType::PBRTDiffuse) continue;
        }
        else
        {
            if (material->getType() == MaterialType::PBRTDielectric || material->getType() == MaterialType::PBRTConductor)
                continue;
            if (auto stdMat = dynamic_ref_cast<StandardMaterial>(material))
            {
                if (stdMat->getSpecularTransmission() > 0.f && stdMat->getRoughness() <= 0.12f) continue;
                if (stdMat->getMetallic() >= 0.99f && stdMat->getRoughness() <= 0.06f) continue;
                if (stdMat->isEmissive() && all(stdMat->getBaseColor().xyz() <= float3(1e-5f))) continue;
            }
        }
        const uint32_t triangles = instance.getType() == Scene::GeometryType::TriangleMesh
            ? scene->getMesh(MeshID{instance.geometryID}).getTriangleCount() : 0u;
        if (i >= mInstances || instance.isDynamic() || !material->isOpaque() || triangles < 2u || triangles > kMaxTrianglesPerInstance ||
            (triangles % 2u) != 0u || faces + triangles / 2u > kMaxFaces)
        {
            ++unmapped;
            continue;
        }
        ranges[i] = uint2(faces, triangles / 2u);
        faces += triangles / 2u;
    }

    const uint32_t rangeCount = uint32_t(ranges.size());
    if (!mpRanges || mpRanges->getElementCount() != rangeCount)
    {
        mpRanges = mpResources->createStructuredBuffer(8u, rangeCount);
        mpReady = mpResources->createStructuredBuffer(4u, rangeCount);
    }
    if (!mpFaces || mFaces != faces)
    {
        const uint32_t capacity = std::max(1u, faces);
        const uint32_t cells = capacity * 2u * kAtlasSide * kAtlasSide;
        mpFaces = mpResources->createStructuredBuffer(64u, capacity);
        mpFlux = mpResources->createBuffer(size_t(cells) * 12u);
        mpDensityHorizontal = mpResources->createStructuredBuffer(12u, cells);
        mpDensity = mpResources->getDevice()->createTexture2D(kAtlasSide, kAtlasSide, ResourceFormat::RGBA32Float,
            capacity * 2u, 1u, nullptr, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    mFaces = faces;
    const uint32_t state[] = {unmapped, 0u, 0u};
    context->updateBuffer(mpState.get(), state);
    context->updateBuffer(mpRanges.get(), ranges.data());
    if (mInstances)
    {
        auto root = mpPrepare->getRootVar();
        scene->bindShaderData(root["gScene"]);
        const auto extent = scene->getSceneBounds().extent();
        root["BuildAtlasFrame"]["worldSide"] = std::max({.01f, extent.x, extent.y, extent.z}) * 1.01f;
        root["BuildAtlasFrame"]["instanceCount"] = mInstances;
        root["inputRanges"] = mpRanges;
        root["outputReady"] = mpReady;
        root["outputState"] = mpState;
        root["outputFaces"] = mpFaces;
        mpPrepare->execute(context, uint3(mInstances, 1u, 1u));
        for (const auto& buffer : {mpReady, mpState, mpFaces}) context->uavBarrier(buffer.get());
        const auto finalState = context->readBuffer<uint32_t>(mpState.get());
        mAllMapped = !finalState.empty() && finalState[0] == 0u;
    }
    else mAllMapped = (unmapped == 0u);
    mDirty = false;
}

void PlanarGlobalAtlas::clear(RenderContext* context)
{
    context->clearUAV(mpFlux->getUAV().get(), uint4(0u));
    context->uavBarrier(mpFlux.get());
    if (mProfile)
    {
        context->clearUAV(mpCounts->getUAV().get(), uint4(0u));
        context->uavBarrier(mpCounts.get());
    }
}

void PlanarGlobalAtlas::resolve(RenderContext* context)
{
    if (!mFaces) return;
    const uint3 dispatch(kAtlasSide, kAtlasSide, mFaces * 2u);
    auto h = mpHorizontal->getRootVar();
    h["faces"] = mpFaces;
    h["incidentFlux"] = mpFlux;
    h["horizontalDensity"] = mpDensityHorizontal;
    mpHorizontal->execute(context, dispatch);
    context->uavBarrier(mpDensityHorizontal.get());
    auto v = mpVertical->getRootVar();
    v["faces"] = mpFaces;
    v["horizontalDensity"] = mpDensityHorizontal;
    v["surfaceDensity"] = mpDensity;
    mpVertical->execute(context, dispatch);
    context->uavBarrier(mpDensity.get());
}

void PlanarGlobalAtlas::synchronize(RenderContext* context)
{
    context->uavBarrier(mpFlux.get());
    if (mProfile) context->uavBarrier(mpCounts.get());
}

void PlanarGlobalAtlas::bind(const ShaderVar& vars) const
{
    const auto bindMember = [&](const char* name, const auto& value)
    {
        auto member = vars.findMember(name);
        if (member.isValid()) member = value;
    };
    bindMember("gGlobalAtlasRanges", mpRanges);
    bindMember("gGlobalAtlasReady", mpReady);
    bindMember("gGlobalAtlasState", mpState);
    bindMember("gGlobalAtlasFaces", mpFaces);
    bindMember("gGlobalAtlasFlux", mpFlux);
    bindMember("gGlobalAtlasCounts", mpCounts);
    bindMember("gGlobalAtlasDensity", mpDensity);
    bindMember("gGlobalAtlasSampler", mpSampler);
    auto cb = vars.findMember("GlobalAtlasFrame");
    if (cb.isValid())
    {
        cb["gGlobalAtlasInstanceCount"] = mInstances;
        cb["gProfileGlobalAtlas"] = mProfile;
    }
}

nlohmann::ordered_json PlanarGlobalAtlas::statistics(RenderContext* context) const
{
    const auto state = context->readBuffer<uint32_t>(mpState.get());
    nlohmann::ordered_json result = {{"fallbackInstances", state.at(0)}, {"mappedInstances", state.at(1)},
        {"rectangularFaces", state.at(2)}, {"side", kAtlasSide}, {"storageBytes", storageBytes()}};
    if (mProfile)
    {
        const auto counts = context->readBuffer<uint32_t>(mpCounts.get());
        result["deposits"] = counts.at(0);
        result["terminalPixels"] = counts.at(1);
        result["unmappedTerminalPixels"] = counts.at(2);
    }
    return result;
}

uint64_t PlanarGlobalAtlas::storageBytes() const
{
    if (!mpFlux) return 0u;
    return mpFlux->getSize() + mpDensityHorizontal->getSize() + mpFaces->getSize() + mpRanges->getSize() + mpReady->getSize() +
        mpState->getSize() + mpCounts->getSize() + uint64_t(std::max(1u, mFaces)) * 2u * kAtlasSide * kAtlasSide * 16u;
}
}
