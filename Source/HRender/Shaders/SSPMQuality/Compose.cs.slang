#include "Common.slangh"
StructuredBuffer<Terminal> gTerminals;
StructuredBuffer<uint> gQueryStatus;
RWTexture2D<float4> gDiagnostic;
RWStructuredBuffer<HistoryGuide> gPreviousGuides;
Texture2DArray<float4> gCaustic;
Texture2DArray<float4> gGlobal;
RWTexture2D<float4> gBatchCaustic;
RWTexture2D<float4> gBatchGlobal;
RWTexture2D<float4> gFilmCaustic;
RWTexture2D<float4> gFilmGlobal;
RWTexture2D<float4> gRaw;
RWTexture2D<float4> gOutput;
RWTexture2D<float4> gOutputCaustic;
RWTexture2D<float4> gOutputGlobal;
cbuffer ComposeCB { bool sampleOnly; bool rawAndFinal; };
[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    if (any(id.xy>=screenDim)) return;
    float3 c={},g={};
    uint reasons=0u,validQueries=0u,emptyQueries=0u,maxHistoryAge=0u;
    for (uint branch=0u;branch<2u;++branch)
    {
        Terminal terminal=gTerminals[terminalIndex(id.xy,branch)];
        uint status=gQueryStatus[terminalIndex(id.xy,branch)];
        if ((status&kInterpolated)!=0u) reasons|=256u;
        uint historyAge=(status>>8u)&255u;
        maxHistoryAge=max(maxHistoryAge,historyAge);
        if (!sampleOnly)
        {
            HistoryGuide guide;
            guide.position=terminal.position;guide.normal=terminal.normal;guide.key=terminal.key;
            guide.normal.w=float(historyAge);
            gPreviousGuides[terminalIndex(id.xy,branch)]=guide;
        }
        g+=terminal.emission.rgb;
        if (terminal.position.w==0.f)
        {
            uint cause=uint(terminal.view.w);
            reasons|=cause==1u?1u:(cause==2u?2u:(cause==3u?4u:(cause==4u?32u:(cause==5u?64u:0u))));
            continue;
        }
        reasons|=status&255u;++validQueries;emptyQueries+=(status&16u)!=0u?1u:0u;
        float3 factor=terminal.throughput.rgb*(nativeReceivers?float3(1):terminal.albedo.rgb*M_1_PI);
        c+=factor*gCaustic[uint3(id.xy,branch)].rgb;
        g+=factor*gGlobal[uint3(id.xy,branch)].rgb;
    }
    if (!sampleOnly) gDiagnostic[id.xy]=float4(float(reasons),float(validQueries),float(emptyQueries),float(maxHistoryAge));
    if (sampleOnly || rawAndFinal)
    {
        gBatchCaustic[id.xy]=float4(c,1);gBatchGlobal[id.xy]=float4(g,1);
        gRaw[id.xy]=float4(c+g,1);
        if (sampleOnly) return;
    }
    float3 rawC=rawAndFinal?c:gBatchCaustic[id.xy].rgb,rawG=rawAndFinal?g:gBatchGlobal[id.xy].rgb;
    float weight=rcp(float(historySamples+1u));
    float3 filmC=historySamples==0u?rawC:lerp(gFilmCaustic[id.xy].rgb,rawC,weight);
    float3 filmG=historySamples==0u?rawG:lerp(gFilmGlobal[id.xy].rgb,rawG,weight);
    gFilmCaustic[id.xy]=float4(filmC,1);gFilmGlobal[id.xy]=float4(filmG,1);
    // The static convergence track averages unfiltered independent estimates.
    // Dynamic display uses the separate own-reconstruction track.
    if (accumulate && !cameraMoved) { c=filmC;g=filmG; }
    gOutputCaustic[id.xy]=float4(c,1);gOutputGlobal[id.xy]=float4(g,1);
    gOutput[id.xy]=float4(c+g,1);
}
