#pragma once
#include "Pipeline/RenderPass.h"
#include "Core/Pass/ComputePass.h"
#include "RenderGraph/RenderGraph.h"

namespace hrender
{
/** Retains the research pipeline's albedo/flux convention and NRD 3.1 ReLAX filter. */
class DenoiseAndShade final : public RenderPass
{
public:
    explicit DenoiseAndShade(bool fluxIsRadiance = false) : RenderPass("NRD and final shading"), mFluxIsRadiance(fluxIsRadiance) {}
    bool initialize(Falcor::RenderContext* context, const ResourceManager::SharedPtr& resources) override;
    void execute(Falcor::RenderContext* context) override;
    void setEnabled(bool value) { if (mEnabled != value) { mEnabled = value; refresh(); } }
    bool isEnabled() const { return mEnabled; }
    bool isRadianceInput() const { return mFluxIsRadiance; }
    const char* getFinalFluxName() const { return mFluxIsRadiance && !mEnabled ? "gPhotonImage" : "filteredSpecularRadianceHitDist"; }
    uint32_t getHistoryResets() const { return mHistoryResets; }
    Falcor::Properties getDenoiserProperties() const
    {
        return mpGraph ? mpGraph->getPass("Denoise")->getProperties() : Falcor::Properties();
    }
private:
    void rebuild();
    Falcor::ref<Falcor::RenderGraph> mpGraph;
    Falcor::ref<Falcor::ComputePass> mpShade;
    Falcor::ref<Falcor::ComputePass> mpPrepare;
    Falcor::ref<Falcor::Texture> mpAlbedo, mpFlux;
    Falcor::ref<Falcor::Texture> mpViewZ;
    bool mEnabled = true;
    bool mFluxIsRadiance = false;
    uint32_t mHistoryResets = 0;
};
}
