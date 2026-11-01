cbuffer PerFrame { uint lightCount; };
StructuredBuffer<uint> gHistogram;
RWStructuredBuffer<float> gCdf;
groupshared uint prefix[4096];
groupshared uint total;

void guideScan(uint thread)
{
    GroupMemoryBarrierWithGroupSync();
    // 整数Blelloch扫描：统计不依赖原子累加顺序，模型每帧由独立先导批重建。
    for(uint offset=1u;offset<4096u;offset*=2u)
    {
        for(uint i=(thread+1u)*2u*offset-1u;i<4096u;i+=512u*offset) prefix[i]+=prefix[i-offset];
        GroupMemoryBarrierWithGroupSync();
    }
    if(thread==0u) {total=prefix[4095];prefix[4095]=0u;}
    GroupMemoryBarrierWithGroupSync();
    for(uint offset=2048u;offset>0u;offset/=2u)
    {
        for(uint i=(thread+1u)*2u*offset-1u;i<4096u;i+=512u*offset)
        {uint old=prefix[i-offset];prefix[i-offset]=prefix[i];prefix[i]+=old;}
        GroupMemoryBarrierWithGroupSync();
    }
}

[numthreads(256,1,1)]
void main(uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID)
{
    uint light=gid.x;if(light>=lightCount) return;
    for(uint i=tid.x;i<4096u;i+=256u) prefix[i]=gHistogram[light*8192u+i];
    guideScan(tid.x);
    if(total==0u)
    {
        // 没有镜面前缀的场景仍要覆盖直接照明；两个提议都来自独立先导。
        for(uint i=tid.x;i<4096u;i+=256u) prefix[i]=gHistogram[light*8192u+4096u+i];
        guideScan(tid.x);
    }
    // 快速浮点除法在prefix==total时可能略大于1；与精确的末端1保持单调。
    for(uint i=tid.x;i<4096u;i+=256u) gCdf[light*4097u+i]=total>0u?saturate(float(prefix[i])/float(total)):0.f;
    if(tid.x==0u) gCdf[light*4097u+4096u]=total>0u?1.f:0.f;
}
