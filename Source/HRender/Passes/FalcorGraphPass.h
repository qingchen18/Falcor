#pragma once
#include "Pipeline/RenderPass.h"
#include "RenderGraph/RenderGraph.h"
#include "Utils/UI/Gui.h"

namespace hrender
{
class FalcorGraphPass final : public RenderPass
{
public:
    enum class Mode
    {
        ReSTIRPT,
        ReSTIRPT_NRD,
        PathTracerGT,
    };

    FalcorGraphPass(Mode mode, uint32_t maxBounces);

    bool initialize(Falcor::RenderContext* context, const ResourceManager::SharedPtr& resources) override;
    void execute(Falcor::RenderContext* context) override;
    void resize(uint32_t width, uint32_t height) override;
    void setScene(const Falcor::ref<Falcor::Scene>& scene) override;

    void notifySceneUpdates(Falcor::RenderContext* context, Falcor::IScene::UpdateFlags updates);
    void renderUI(Falcor::RenderContext* context, Falcor::Gui::Widgets& widget);
    Mode getMode() const { return mMode; }
    uint32_t getAccumulatedFrames() const { return mAccumulatedFrames; }

private:
    void rebuildGraph();

    Mode mMode;
    uint32_t mMaxBounces = 10u;
    uint32_t mAccumulatedFrames = 0u;
    std::string mLinearOutputName;
    Falcor::ref<Falcor::RenderGraph> mpGraph;
    Falcor::ref<Falcor::Fbo> mpTargetFbo;
};
} // namespace hrender
