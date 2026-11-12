#include "Boundary.slangh"
#include "CausticBeamRecord.slangh"
StructuredBuffer<CausticBeamRecord> beams;
RWByteAddressBuffer drawArgs;
cbuffer PerFrame
{
    uint2 screenDim;
    uint beamCapacity;
#if HRENDER_WORLD_FOOTPRINT
    float4x4 viewProjMat;
    uint drawMode; // 0 窄核，1 宽核粗网格，2 宽核边缘精确求值。
#if HRENDER_BEAM_AGGREGATION
    float4x4 inverseViewProjMat;
    float3 cameraPosition;
    uint aggregateCapacity;
#endif
#endif
};
Texture2D<float4> receiverPosition, receiverNormal;
Texture2D<uint2> receiverSurface;
StructuredBuffer<BoundaryPrimaryTile> primaryTiles;
#if HRENDER_WORLD_FOOTPRINT == 2
RWByteAddressBuffer splitDrawArgs;
RWStructuredBuffer<uint> beamDrawIndices;
RWStructuredBuffer<float3> beamProjection;
#if HRENDER_PARTIAL_TERMINAL_FIELD
StructuredBuffer<uint> rejectedBeamIndices;
StructuredBuffer<uint> fieldCounters;
#elif HRENDER_FLUX_FIELD
StructuredBuffer<uint> fieldAccepted;
#endif

[numthreads(256,1,1)]
void classifyFlux(uint3 id:SV_DispatchThreadID)
{
    uint beamIndex = id.x;
#if HRENDER_PARTIAL_TERMINAL_FIELD
    if (id.x >= fieldCounters[7]) return;
    beamIndex = rejectedBeamIndices[id.x];
#else
    if(beamIndex>=min(drawArgs.Load(16),beamCapacity)) return;
    #if HRENDER_FLUX_FIELD
    if(fieldAccepted[beamIndex]!=0u)return;
    #endif
#endif
    CausticBeamRecord beam=beams[beamIndex];
    float3 flux=beam.flux;
    // 必须完全相等，不用色差阈值、不丢弃有色能量；每帧重新验证。
    bool anyColor=WaveActiveAnyTrue(flux.x!=flux.y || flux.x!=flux.z);
    if(WaveIsFirstLane() && anyColor) splitDrawArgs.InterlockedOr(64u,1u);
    // 每帧每束只计算一次投影，沿用 F 的几何公式；零权重的绘制不再提交顶点。
    float4 center=mul(viewProjMat,float4(beam.center,1.f));
    float4 hu=mul(viewProjMat,float4(beam.major,0.f)),hv=mul(viewProjMat,float4(beam.minor,0.f));
    float w=abs(center.w)>1e-6f?center.w:1e-6f;
    float2 u=(hu.xy-center.xy*(hu.w/w))*(float2(.5f,-.5f)*float2(screenDim)/w);
    float2 v=(hv.xy-center.xy*(hv.w/w))*(float2(.5f,-.5f)*float2(screenDim)/w);
    float det=u.x*v.y-u.y*v.x,trace=dot(u,u)+dot(v,v);
    float largest=sqrt(.5f*(trace+sqrt(max(0.f,trace*trace-4.f*det*det))));
    float share=smoothstep(4.f,8.f,abs(det)/max(largest,1e-12f));
    float2 extra=.5f*float2(abs(v.x)+abs(v.y),abs(u.x)+abs(u.y))/max(abs(det),1e-8f);
    beamProjection[beamIndex]=float3(share,extra);
    if(share<1.f)
    {
        uint baseSlot=0u,count=WaveActiveCountBits(true);
        if(WaveIsFirstLane()) splitDrawArgs.InterlockedAdd(68u,count,baseSlot);
        beamDrawIndices[WaveReadLaneFirst(baseSlot)+WavePrefixCountBits(true)]=beamIndex;
    }
    if(share>0.f)
    {
        uint baseSlot=0u,count=WaveActiveCountBits(true);
        if(WaveIsFirstLane()) splitDrawArgs.InterlockedAdd(72u,count,baseSlot);
        beamDrawIndices[beamCapacity+WaveReadLaneFirst(baseSlot)+WavePrefixCountBits(true)]=beamIndex;
    }
}

[numthreads(1,1,1)]
void prepareClasses()
{
    uint fineCount=splitDrawArgs.Load(68u),wideCount=splitDrawArgs.Load(72u);
    bool mono=splitDrawArgs.Load(64u)==0u;
    splitDrawArgs.Store4(0u,uint4(4u,mono?fineCount:0u,0u,0u));
    splitDrawArgs.Store4(16u,uint4(4u,mono?0u:fineCount,0u,0u));
    splitDrawArgs.Store4(32u,uint4(4u,mono?wideCount:0u,0u,0u));
    splitDrawArgs.Store4(48u,uint4(4u,mono?0u:wideCount,0u,0u));
}
#endif

[numthreads(1,1,1)]
void prepareDraw()
{
    drawArgs.Store4(0,uint4(4u,min(drawArgs.Load(16),beamCapacity),0u,0u));
}

struct BeamVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint beamID : TEXCOORD1;
    nointerpolation float3 density : TEXCOORD2;
};

#if HRENDER_BEAM_AGGREGATION
#include "BeamAggregation.slangh"
#endif

BeamVertex vsMain(uint vertex : SV_VertexID,uint id : SV_InstanceID)
{
#if HRENDER_WORLD_FOOTPRINT == 2
    id=beamDrawIndices[(drawMode==0u?0u:beamCapacity)+id];
#endif
    CausticBeamRecord beam=beams[id];
    float2 uv=float2((vertex&1u)?1.f:-1.f,(vertex&2u)?1.f:-1.f);
#if HRENDER_BEAM_AGGREGATION
    if(drawMode==0u && aggregateArgs.Load(28u)==0u && aggregateCandidate(beam,beamProjection[id].x))
    {
        BeamVertex skipped=(BeamVertex)0;skipped.position=float4(2,2,0,1);return skipped;
    }
#endif
#if HRENDER_WORLD_FOOTPRINT
    // 只扩张光栅包围盒以涵盖边界像素，不扩张照度核。
#if HRENDER_WORLD_FOOTPRINT == 2
    float3 projected=beamProjection[id];
    float coarseShare=projected.x;
    float2 extra=projected.yz*(drawMode==1u?4.f:1.f);
#else
    float4 center=mul(viewProjMat,float4(beam.center,1.f));
    float4 hu=mul(viewProjMat,float4(beam.major,0.f));
    float4 hv=mul(viewProjMat,float4(beam.minor,0.f));
    float w=abs(center.w)>1e-6f?center.w:1e-6f;
    float2 u=(hu.xy-center.xy*(hu.w/w))*(float2(.5f,-.5f)*float2(screenDim)/w);
    float2 v=(hv.xy-center.xy*(hv.w/w))*(float2(.5f,-.5f)*float2(screenDim)/w);
    float det=u.x*v.y-u.y*v.x;
    float trace=dot(u,u)+dot(v,v);
    float largest=sqrt(.5f*(trace+sqrt(max(0.f,trace*trace-4.f*det*det))));
    float minorPixels=abs(det)/max(largest,1e-12f);
    float coarseShare=smoothstep(4.f,8.f,minorPixels);
    float scale=drawMode==1u?4.f:1.f;
    float2 extra=.5f*scale*float2(abs(v.x)+abs(v.y),abs(u.x)+abs(u.y))/max(abs(det),1e-8f);
#endif
    float share=drawMode==0u?1.f-coarseShare:coarseShare;
    uv*=1.f+extra;
    BeamVertex result;
    result.position=mul(viewProjMat,float4(beam.center+uv.x*beam.major+uv.y*beam.minor,1.f));
    if(drawMode==1u)
    {
        // 粗网格中心对应原图 (4q+2) 像素中心，处理半像素偏移和非整除窗口。
        result.position.xy+=float2(-1.f,1.f)/float2(screenDim)*result.position.w;
        float2 ratio=float2(screenDim)/float2(((screenDim+3u)/4u)*4u);
        result.position.xy=(result.position.xy+float2(1.f,-1.f)*result.position.w)*ratio-float2(1.f,-1.f)*result.position.w;
    }
    if(share==0.f) result.position=float4(2.f,2.f,0.f,1.f);
    result.uv=uv;result.beamID=id;
    result.density=beam.flux*(share*0.6366197724f/length(cross(beam.major,beam.minor)));
    return result;
#else
#if HRENDER_REFERENCE_ALIGNMENT & 2
    // 光栅包围盒包含像素与椭圆相交、但像素中心在椭圆外的情况。
    float2 inverseMajor=beam.major/dot(beam.major,beam.major);
    float2 inverseMinor=beam.minor/dot(beam.minor,beam.minor);
    uv*=1.f+.5f*float2(dot(abs(inverseMajor),float2(1.f)),dot(abs(inverseMinor),float2(1.f)));
#endif
    float2 point=beam.center+uv.x*beam.major+uv.y*beam.minor;
    BeamVertex result;
    result.position=float4(point/float2(screenDim)*float2(2.f,-2.f)+float2(-1.f,1.f),0.f,1.f);
    result.uv=uv;result.beamID=id;
    // 椭圆抛物核的积分为 πab/2；通量在像素面积下只归一化一次。
    result.density=beam.flux*(0.6366197724f/abs(beam.major.x*beam.minor.y-beam.major.y*beam.minor.x));
    return result;
#endif
}

#if HRENDER_WORLD_FOOTPRINT
float cross2(float2 a,float2 b) { return a.x*b.y-a.y*b.x; }

// Green 公式：抛物核在单位圆与像素四边形交集上的面积积分。
// 圆内线段使用多项式原函数，圆外线段使用对应的圆弧；没有颜色邻域滤波。
float kernelSegment(float2 a,float2 b)
{
    if(dot(a-b,a-b)<1e-20f) return 0.f;
    float2 mid=.5f*(a+b);
    if(dot(mid,mid)<=1.f)
        return .5f*cross2(a,b)*(1.f-(dot(a,a)+dot(a,b)+dot(b,b))/6.f);
    return .25f*atan2(cross2(a,b),dot(a,b));
}

float kernelEdge(float2 a,float2 b)
{
    float2 d=b-a;
    float aa=dot(d,d),ab=dot(a,d),disc=ab*ab-aa*(dot(a,a)-1.f);
    if(disc<=0.f || aa<1e-20f) return kernelSegment(a,b);
    float root=sqrt(disc);
    float2 enter=a+saturate((-ab-root)/aa)*d,leave=a+saturate((-ab+root)/aa)*d;
    return kernelSegment(a,enter)+kernelSegment(enter,leave)+kernelSegment(leave,b);
}

float integratedWorldKernel(float2 uv,float2 dx,float2 dy)
{
    float2 extent=.5f*(abs(dx)+abs(dy));
    if(any(abs(uv)>1.f+extent)) return 0.f;
    // 宽光斑内部的四点积分精确，圆周处为近似；窄光斑仍使用圆弧求交。
    // 显式分支避免每个光栅片元都执行昂贵的 atan2 路径。
    [branch] if(max(dot(dx,dx),dot(dy,dy))<.25f)
    {
        float2 a=.2886751346f*(dx+dy),b=.2886751346f*(dx-dy);
        return .25f*(max(0.f,1.f-dot(uv+a,uv+a))+max(0.f,1.f-dot(uv-a,uv-a))+
            max(0.f,1.f-dot(uv+b,uv+b))+max(0.f,1.f-dot(uv-b,uv-b)));
    }
    float2 a=uv-.5f*(dx+dy),b=a+dx,c=b+dy,d=a+dy;
    if(max(max(dot(a,a),dot(b,b)),max(dot(c,c),dot(d,d)))<=1.f)
        return max(0.f,1.f-dot(uv,uv)-(dot(dx,dx)+dot(dy,dy))/12.f);
    float area=cross2(dx,dy);
    if(abs(area)<1e-12f) return max(0.f,1.f-dot(uv,uv));
    return saturate((kernelEdge(a,b)+kernelEdge(b,c)+kernelEdge(c,d)+kernelEdge(d,a))/area);
}
#endif

#if HRENDER_WORLD_FOOTPRINT
[earlydepthstencil]
#endif
#if HRENDER_WORLD_FOOTPRINT == 2 && HRENDER_MONO_FLUX
float psMain(BeamVertex input) : SV_Target0
#else
float4 psMain(BeamVertex input) : SV_Target0
#endif
{
#if HRENDER_WORLD_FOOTPRINT
    float2 pixelDx=ddx(input.uv),pixelDy=ddy(input.uv);
#else
    float weight=1.f-dot(input.uv,input.uv);
#if HRENDER_REFERENCE_ALIGNMENT & 2
    // 四点 Gauss 积分在抛物核内部精确；边界保留非负覆盖。
    // 积分当前光子的核，不读取邻像素颜色，也不使用光照历史。
    float2 a=.2886751346f*(ddx(input.uv)+ddy(input.uv));
    float2 b=.2886751346f*(ddx(input.uv)-ddy(input.uv));
    weight=.25f*(max(0.f,1.f-dot(input.uv+a,input.uv+a))+max(0.f,1.f-dot(input.uv-a,input.uv-a))+
        max(0.f,1.f-dot(input.uv+b,input.uv+b))+max(0.f,1.f-dot(input.uv-b,input.uv-b)));
#endif
    if(weight<=0.f) discard;
#endif
    uint2 pixel=uint2(input.position.xy);
#if HRENDER_WORLD_FOOTPRINT
    if(drawMode==1u) pixel=min(pixel*4u+2u,screenDim-1u);
#endif
    CausticBeamRecord beam=beams[input.beamID];
#if HRENDER_WORLD_FOOTPRINT
    float planeDistance=dot(beam.normal,beam.center);
#else
    float planeDistance=beam.planeDistance;
#endif
    BoundaryPrimaryTile tile=primaryTiles[boundaryAddress(pixel,screenDim)/kBoundaryLanes];
    if(tile.valid!=0u)
    {
        // 非平行的平面不可比较沿不同法线定义的平面常数。
        if(tile.instanceID!=beam.instanceID || dot(tile.normal,beam.normal)<.99999f) discard;
        if(abs(dot(receiverPosition[pixel].xyz,beam.normal)-planeDistance)>max(2e-5f,tile.footprint*.15f)) discard;
    }
    else
    {
        float4 normal=receiverNormal[pixel];
        if(normal.w<=0.f || receiverSurface[pixel].x!=beam.instanceID || dot(normal.xyz,beam.normal)<.99999f ||
           abs(dot(receiverPosition[pixel].xyz,beam.normal)-planeDistance)>max(2e-5f,normal.w*.15f)) discard;
    }
#if HRENDER_WORLD_FOOTPRINT
    float weight=integratedWorldKernel(input.uv,pixelDx,pixelDy);
    if(weight<=0.f) discard;
#endif
#if HRENDER_WORLD_FOOTPRINT == 2 && HRENDER_MONO_FLUX
    return input.density.x*weight;
#else
    return float4(input.density*weight,0.f);
#endif
}
