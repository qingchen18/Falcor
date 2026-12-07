cbuffer PerFrame { uint lightCount; };
StructuredBuffer<uint> gHistogram;
RWStructuredBuffer<uint> gHistogramRW;
#if HRENDER_ADAPTIVE_GUIDE
#if !HRENDER_CAUSTIC_FOOTPRINT
StructuredBuffer<uint> gBoundaryAllocator;
#endif
groupshared uint occupiedBins;
#endif
RWStructuredBuffer<float> gCdf;
groupshared uint prefix[4096];
groupshared uint total;

[numthreads(256,1,1)]
void decayHistogram(uint3 id:SV_DispatchThreadID)
{
    if(id.x>=lightCount*8192u) return;
    // 静态场景与光照下对先导计数执行 7/8 整数指数平滑，等效 8 倍先导样本以抑制方向箱密度跳变。
    gHistogramRW[id.x]=(gHistogramRW[id.x]*7u)>>3u;
}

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
#if HRENDER_ADAPTIVE_GUIDE
    if(tid.x==0u) occupiedBins=0u;
#endif
    for(uint i=tid.x;i<4096u;i+=256u) prefix[i]=gHistogram[light*8192u+i];
    guideScan(tid.x);
    if(total==0u)
    {
        // 没有镜面前缀的场景仍要覆盖直接照明；两个提议都来自独立先导。
        for(uint i=tid.x;i<4096u;i+=256u) prefix[i]=gHistogram[light*8192u+4096u+i];
        guideScan(tid.x);
    }
    // 快速浮点除法在prefix==total时可能略大于1；与精确的末端1保持单调。
    uint base=light*4098u;
    for(uint i=tid.x;i<4096u;i+=256u) gCdf[base+i]=total>0u?saturate(float(prefix[i])/float(total)):0.f;
#if HRENDER_ADAPTIVE_GUIDE
    uint occupied=0u;
    for(uint i=tid.x;i<4096u;i+=256u)
        occupied+=uint((i==4095u ? total : prefix[i+1u])>prefix[i]);
    if(occupied!=0u) InterlockedAdd(occupiedBins,occupied);
    GroupMemoryBarrierWithGroupSync();
#endif
    if(tid.x==0u)
    {
        gCdf[base+4096u]=total>0u?1.f:0.f;
        float mixture=total>0u?.75f:0.f;
#if HRENDER_ADAPTIVE_GUIDE
#if HRENDER_CAUSTIC_FOOTPRINT
        // 采样分布只随本帧灯光和场景变化，屏幕覆盖率不能改变固定种子的发射方向。
        float demand=1.f;
#else
        float demand=saturate(float(gBoundaryAllocator[6])/(255.f*max(1u,gBoundaryAllocator[5])));
#endif
        // 既考虑先导的命中数，也考虑覆盖的方向数。高置信的窄焦束仍可使用全部引导预算。
        float confidence=smoothstep(0.f,32.f,sqrt(float(total)*float(occupiedBins)));
        mixture*=demand*confidence;
#endif
        gCdf[base+4097u]=mixture;
    }
}
