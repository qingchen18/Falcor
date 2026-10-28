#include "Common.slangh"
StructuredBuffer<Terminal> gTerminals;
StructuredBuffer<uint> gQueryStatus;
RWTexture2D<float4> gDiagnostic;
Texture2DArray<float4> gCaustic;
Texture2DArray<float4> gGlobal;
RWTexture2D<float4> gBatchCaustic;
RWTexture2D<float4> gBatchGlobal;
RWTexture2D<float4> gRaw;
RWTexture2D<float4> gOutput;
RWTexture2D<float4> gOutputCaustic;
RWTexture2D<float4> gOutputGlobal;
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
    gDiagnostic[id.xy]=float4(float(reasons),float(validQueries),float(emptyQueries),0.f);
    gBatchCaustic[id.xy]=gOutputCaustic[id.xy]=float4(c,1);
    gBatchGlobal[id.xy]=gOutputGlobal[id.xy]=float4(g,1);
    gRaw[id.xy]=gOutput[id.xy]=float4(c+g,1);
}
