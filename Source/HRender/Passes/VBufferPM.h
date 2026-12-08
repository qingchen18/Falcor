#pragma once

#include "../Pipeline/RenderPass.h"
#include <array>

namespace hrender
{
/** Records the first rough photon-collection surface after specular transport.
 * This is application-owned and intentionally distinct from Falcor VBufferRT.
 */
class VBufferPM final : public RenderPass
{
public:
    struct Statistics
    {
        uint32_t terminalHits = 0;
        uint32_t misses = 0;
        uint32_t transmissionEvents = 0;
        uint32_t reflectionEvents = 0;
        uint32_t rejectedSamples = 0;
        uint32_t maxDepth = 0;
        uint32_t depthHits = 0;
        uint32_t nonfinite = 0;
    };

    explicit VBufferPM(Falcor::ref<Falcor::Device> device);
    bool initialize(Falcor::RenderContext* context, const ResourceManager::SharedPtr& resources) override;
    void execute(Falcor::RenderContext* context) override;
    void setScene(const Falcor::ref<Falcor::Scene>& scene) override;
    void setSamplingMode(uint32_t mode);
    void setTransmissionPolicy(uint32_t policy);
    void setConsistentTransport(bool enabled);
    void setCutawayCamera(bool enabled);
    void setAdaptiveSSPM(bool enabled);
    void setEnhancedReceiverCoverage(bool enabled);
    void setGameReceiverMetadata(bool enabled);
    void setMinimalVBuffer(bool enabled);
    void setFresnelReflection(bool enabled);
    void setWriteHitInfo(bool enabled);
    void setGeneralPbr(bool enabled);
    void setTemporalJitter(bool enabled);
    void resetTemporalState()
    {
        mJitterFrameIndex = 0;
        mStaticJitterCount = 0;
        mPrevCamValid = false;
        mReceiverAtlasDirty = true;
        refresh();
    }
    uint32_t getSamplingMode() const { return mSamplingMode; }
    uint32_t getCutawayEnclosureCount() const { return mCutawayEnclosureCount; }
    void setMaxPathLength(uint32_t value);
    Statistics readStats(Falcor::RenderContext* context) const;
    const Falcor::ref<Falcor::Buffer>& getStatisticsBuffer() const { return mpStatistics; }

private:
    void createProgram();
    Falcor::ref<Falcor::Device> mpDevice;
    Falcor::ref<Falcor::Program> mpProgram;
    Falcor::ref<Falcor::RtProgramVars> mpVars;
    Falcor::ref<Falcor::Buffer> mpStatistics;
    Falcor::ref<Falcor::Buffer> mpCutawayEnclosures;
    Falcor::float3 mCutawayInterior = {};
    uint32_t mCutawayEnclosureCount = 0;
    uint32_t mSamplingMode = 1;
    uint32_t mMaxPathLength = 10;
    bool mAdaptiveSSPM = false;
    uint32_t mTransmissionPolicy = 0;
    bool mConsistentTransport = false;
    bool mCutawayCamera = false;
    bool mEnhancedReceiverCoverage = false;
    bool mGameReceiverMetadata = false;
    bool mMinimalVBuffer = false;
    bool mFresnelReflection = false;
    bool mWriteHitInfo = false;
    bool mGeneralPbr = false;
    bool mTemporalJitter = false;
    uint32_t mJitterFrameIndex = 0;
    uint32_t mStaticJitterCount = 0;
    bool mPrevCamValid = false;
    Falcor::float4x4 mPrevCamVpNoJitter = Falcor::float4x4::identity();
    bool mUnusedChannelsCleared = false;
    bool mReceiverAtlasDirty = true;
    Falcor::uint2 mReceiverAtlasSize = {};
    Falcor::float4x4 mReceiverAtlasViewProjection = Falcor::float4x4::identity();
};
} // namespace hrender
