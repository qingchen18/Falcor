#pragma once
#include "Pipeline/RenderPass.h"
#include "PhotonAccelerationStructure.h"
#include "Core/Pass/ComputePass.h"
#include "Core/Program/ProgramVars.h"
#include "Utils/Sampling/SampleGenerator.h"
#include <array>

namespace hrender
{
/** Desktop port of the legacy photon generator + procedural-AS sphere gather.
 * Two photon classes and the active 2x2 gather/postprocess formula are retained.
 * Bounded writes, exact post-generation counts, and dynamic framebuffer sizes
 * replace legacy last-slot overwrites and hard-coded 2160x1080 dispatch sizes.
 */
class RTPM : public RenderPass
{
public:
    struct Config
    {
        uint32_t photonCount = 3000000;
        uint32_t maxBounces = 10;
        uint32_t seed = 0x48524e39;
        uint32_t samplingMode = 1; // 0: Falcor9 native, 1: legacy importance, 2: legacy reference diagnostic.
        uint32_t causticCapacity = 0; // 0: grow automatically from the legacy initial capacity.
        uint32_t globalCapacity = 0;
        uint32_t maxStoredPhotons = 12000000;
        float causticRadius = 0.01f;
        float globalRadius = 0.09f;
        float globalRejection = 0.3f;
        float roughnessCutoff = 0.5f;
        float emissiveScale = 1.f;
        bool collectCaustic = true;
        bool collectGlobal = true;
        bool multiDiffuseCaustic = false;
        bool regenerateEveryFrame = false;
        bool freezeAfterHistory = true;
        uint32_t historyFrames = 8; // The active legacy postprocess averaged frames0..8, then froze.
    };
    struct Statistics
    {
        std::array<uint32_t, 2> counts = {};
        std::array<uint32_t, 2> capacities = {};
        std::array<uint32_t, 2> dropped = {};
        uint32_t emittedPhotons = 0;
        uint64_t generationCount = 0;
        uint64_t asBuildCount = 0;
        uint64_t frameIndex = 0;
        uint32_t generationAttempts = 0;
        bool valid = false;
        bool overflow = false;
        bool noLights = false;
    };
    RTPM();
    explicit RTPM(Config config);
    bool initialize(Falcor::RenderContext* context, const ResourceManager::SharedPtr& resources) override;
    void execute(Falcor::RenderContext* context) override;
    void setScene(const Falcor::ref<Falcor::Scene>& scene) override;
    void resize(uint32_t width, uint32_t height) override;
    void setConfig(Config config);
    const Config& getConfig() const { return mConfig; }
    const Statistics& getStatistics() const { return mStatistics; }
    PhotonAccelerationStructure::ProbeResult runAsProbe(Falcor::RenderContext* context) const;

private:
    struct PhotonMap
    {
        Falcor::ref<Falcor::Buffer> aabbs;
        Falcor::ref<Falcor::Texture> flux;
        Falcor::ref<Falcor::Texture> direction;
        uint32_t capacity = 0;
    };
    void validateConfig(const Config& config) const;
    void createPrograms();
    void allocateMap(Falcor::RenderContext* context, uint32_t slot, uint32_t capacity);
    void allocateScreenResources();
    bool prepareLights(Falcor::RenderContext* context);
    bool generate(Falcor::RenderContext* context);
    void collect(Falcor::RenderContext* context);
    void postProcess(Falcor::RenderContext* context);
    void clearOutputs(Falcor::RenderContext* context);
    static uint32_t alignCapacity(uint64_t count);

    Config mConfig;
    Statistics mStatistics;
    std::array<PhotonMap, 2> mMaps;
    std::unique_ptr<PhotonAccelerationStructure> mpPhotonAS;
    Falcor::ref<Falcor::SampleGenerator> mpSamples;
    Falcor::ref<Falcor::Program> mpGenerateProgram;
    Falcor::ref<Falcor::RtProgramVars> mpGenerateVars;
    Falcor::ref<Falcor::Program> mpCollectProgram;
    Falcor::ref<Falcor::RtProgramVars> mpCollectVars;
    Falcor::ref<Falcor::ComputePass> mpPostProcess;
    Falcor::ref<Falcor::Buffer> mpCounters;
    Falcor::ref<Falcor::Buffer> mpPhotonsPerTriangle;
    Falcor::ref<Falcor::Buffer> mpPhotonsPerLight;
    Falcor::ref<Falcor::Texture> mpLightSample;
    Falcor::ref<Falcor::Texture> mpRadianceHalf;
    Falcor::uint2 mDispatch = {0, 0};
    float mAnalyticInvPdf = 0.f;
    uint32_t mFrameCount = 0;
    bool mNeedGeneration = true;
    bool mHaveScreenResources = false;
};
} // namespace hrender
