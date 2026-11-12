cbuffer PerFrame
{
    uint2 screenDim;
};

Texture2D<float4> primaryNormal, terminalNormal;
Texture2D<uint2> primarySurface, terminalSurface;
RWStructuredBuffer<uint> receiverDemand;

void countReceiver(uint instance)
{
    uint4 lanes = WaveMatch(instance);
    uint leader = lanes.x ? firstbitlow(lanes.x) : lanes.y ? 32u + firstbitlow(lanes.y) :
        lanes.z ? 64u + firstbitlow(lanes.z) : 96u + firstbitlow(lanes.w);
    uint4 counts = countbits(lanes);
    if (WaveGetLaneIndex() == leader) InterlockedAdd(receiverDemand[instance], counts.x + counts.y + counts.z + counts.w);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy * 8u >= screenDim)) return;
    uint2 pixel = min(id.xy * 8u + 4u, screenDim - 1u);
    uint count, stride;
    receiverDemand.GetDimensions(count, stride);
    uint primary = primaryNormal[pixel].w > 0.f ? primarySurface[pixel].x : ~0u;
    uint terminal = terminalNormal[pixel].w > 0.f ? terminalSurface[pixel].x : ~0u;
    if (primary < count) countReceiver(primary);
    if (terminal < count && terminal != primary) countReceiver(terminal);
}
