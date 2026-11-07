#pragma once
#include "Pipeline/ResourceManager.h"
#include "Core/Pass/RasterPass.h"
#include "Core/API/GpuTimer.h"
#include <nlohmann/json.hpp>
#include <array>

namespace hrender
{
// I 实验只替代已验证连续的 L-T-D 主接收面焦散；其余路径仍由 SSPM G 完整处理。
class StructuredCaustics
{
public:
    StructuredCaustics(ResourceManager::SharedPtr resources, Falcor::ref<Falcor::Scene> scene, uint32_t resolution);
    void generate(Falcor::RenderContext* context, bool enabled, bool profile);
    void bindGenerator(const Falcor::ShaderVar& root) const;
    void rasterize(Falcor::RenderContext* context, const Falcor::ref<Falcor::Texture>& flux);
    void resolveTimers();
    nlohmann::ordered_json timings() const;
    nlohmann::ordered_json statistics(Falcor::RenderContext* context) const;
    uint64_t storageBytes() const;

private:
    ResourceManager::SharedPtr mpResources;
    Falcor::ref<Falcor::Scene> mpScene;
    Falcor::ref<Falcor::Program> mpTrace;
    Falcor::ref<Falcor::RtProgramVars> mpTraceVars;
    Falcor::ref<Falcor::ComputePass> mpClassify, mpNodes, mpEnergy;
    Falcor::ref<Falcor::RasterPass> mpRaster;
    Falcor::ref<Falcor::Fbo> mpFbo;
    Falcor::ref<Falcor::Buffer> mpVertices, mpCells, mpAccepted, mpArgs, mpTriangleFluxArea, mpNodeDensity, mpEnergySums;
    std::array<Falcor::ref<Falcor::GpuTimer>, 3> mTimers;
    uint32_t mResolution;
    uint32_t mLightID = 0xffffffffu;
    float mWorldEpsilon = 1e-5f;
    Falcor::float3 mCellFlux = Falcor::float3(0.f);
    bool mProfile = false;
};
}
