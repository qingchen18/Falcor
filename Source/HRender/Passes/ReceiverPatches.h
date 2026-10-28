#pragma once
#include "Pipeline/ResourceManager.h"

namespace hrender
{
/** Sparse terminal-owned triangle patches. Support and area are geometry-only. */
class ReceiverPatches
{
public:
    struct Statistics
    {
        uint32_t activePatches = 0;
        uint32_t nodes = 0;
        uint32_t patchOverflow = 0;
        uint32_t nodeOverflow = 0;
        uint32_t auxDeposits = 0;
        uint32_t invalidPatches = 0;
        uint32_t physicalDeposits = 0;
        uint32_t allPassEvents = 0;
        uint32_t mixedEvents = 0;
        uint32_t uniqueBins = 0;
        uint32_t fallbackCells = 0;
        uint32_t fallbackPhotonEvents = 0;
        uint32_t binReservations = 0;
        uint32_t binOverflow = 0;
        uint32_t allFailEvents = 0;
    };
    static constexpr uint32_t kMaxPatches = 65536;
    // R <= 7 gives at most 15 * 15 cells per admitted patch. Provision every
    // patch's full support so node capacity cannot fail before patch capacity.
    static constexpr uint32_t kMaxNodes = kMaxPatches * 225u;
    static constexpr uint32_t kMaxBins = 1u << 20;
    static constexpr uint32_t kCounterCount = 15;
    static constexpr uint32_t kPrivatePowerShards = 8;
    static constexpr uint32_t kNumericalReductionVersion = 2;
    bool initialize(Falcor::RenderContext* context, const ResourceManager::SharedPtr& resources);
    void prepare(Falcor::RenderContext* context, uint32_t maxRadius, float normalThreshold, float planeTolerance,
                 bool enabled, bool aggregateCells, uint32_t activeBinCapacity);
    void bindGenerate(Falcor::ShaderVar root) const;
    void resolve(Falcor::RenderContext* context);
    Statistics readbackStats(Falcor::RenderContext* context) const;
private:
    ResourceManager::SharedPtr mpResources;
    Falcor::ref<Falcor::ComputePass> mpBuild;
    Falcor::ref<Falcor::ComputePass> mpResolve;
    Falcor::ref<Falcor::ComputePass> mpGroup;
    Falcor::ref<Falcor::Buffer> mpPatches;
    Falcor::ref<Falcor::Buffer> mpNodes;
    Falcor::ref<Falcor::Buffer> mpCounters;
    Falcor::ref<Falcor::Buffer> mpCausticBits;
    Falcor::ref<Falcor::Buffer> mpGlobalBits;
    Falcor::ref<Falcor::Buffer> mpBins;
    Falcor::ref<Falcor::Buffer> mpMemberNext;
    Falcor::ref<Falcor::Buffer> mpBinCausticBits;
    Falcor::ref<Falcor::Buffer> mpBinGlobalBits;
    bool mAggregationEnabled = false;
};
}
