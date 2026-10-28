// Exercise device-local UAV writes followed by a synchronized CPU readback.
RWStructuredBuffer<uint> gValues;
cbuffer ProbeCB
{
    uint elementCount;
    uint salt;
};
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < elementCount) gValues[tid.x] = tid.x * 17u + salt;
}
