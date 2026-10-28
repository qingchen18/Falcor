#include "Common.slangh"
RWStructuredBuffer<uint> gCounters;
RWStructuredBuffer<uint> gQueryStatus;
RWTexture2DArray<float4> gReuseCaustic;
RWTexture2DArray<float4> gReuseGlobal;
RWStructuredBuffer<uint> gFineList;
RWStructuredBuffer<uint> gFineCount;
RWStructuredBuffer<uint> gFineArgs;
#include "Counters.slangh"
StructuredBuffer<Terminal> gTerminals;
StructuredBuffer<HistoryGuide> gPreviousGuides;
Texture2DArray<float4> gCausticIn;
Texture2DArray<float4> gGlobalIn;
RWTexture2DArray<float4> gCausticOut;
RWTexture2DArray<float4> gGlobalOut;
Texture2DArray<float4> gHistoryCaustic;
Texture2DArray<float4> gHistoryGlobal;
RWTexture2DArray<float4> gHistoryCausticOut;
RWTexture2DArray<float4> gHistoryGlobalOut;
cbuffer FilterCB { uint stepWidth; bool lastPass; };
[numthreads(8,8,1)]
void initializeQueries(uint3 id:SV_DispatchThreadID)
{
    if (any(id.xy>=screenDim)||id.z>=2u) return;
    uint index=terminalIndex(id.xy,id.z);
    bool pending=any((id.xy&1u)!=0u)&&gTerminals[index].position.w>0.f;
    gQueryStatus[index]=pending?kNeedDetail:0u;
    gReuseCaustic[id]={};gReuseGlobal[id]={};
}
[numthreads(1,1,1)]
void createQueryArgs(uint3 id:SV_DispatchThreadID)
{
    uint groups=(gFineCount[0]+63u)/64u;
    gFineArgs[0]=min(groups,65535u);gFineArgs[1]=max(1u,(groups+65534u)/65535u);gFineArgs[2]=1u;
}
void queueDetail(uint index)
{
    uint base=0u,count=WaveActiveCountBits(true);
    if (WaveIsFirstLane()) InterlockedAdd(gFineCount[0],count,base);
    base=WaveReadLaneFirst(base);
    gFineList[base+WavePrefixCountBits(true)]=index;
}
// Preview only. Complete-query accumulation is a separate reference mode.
// Only immutable even-pixel anchors are read during this dispatch; rejected
// sites keep kNeedDetail and receive an individual query in the next dispatch.
[numthreads(8,8,1)]
void reuse(uint3 id:SV_DispatchThreadID)
{
    if (any(id.xy>=screenDim) || id.z>=2u) return;
    uint index=terminalIndex(id.xy,id.z);
    if ((gQueryStatus[index]&kNeedDetail)==0u) return;
    Terminal center=gTerminals[index];
    uint2 base=id.xy&~1u;
    bool valid=all(base+2u<screenDim);
    float4 c[4]={},g[4]={};float3 positions[4]={};
    float width=1e30f,minLight=1e30f,maxLight=0.f;
    for (uint s=0u;s<4u&&valid;++s)
    {
        uint2 p=base+uint2((s&1u)*2u,(s>>1u)*2u);
        uint anchorIndex=terminalIndex(p,id.z);
        Terminal a=gTerminals[anchorIndex];positions[s]=a.position.xyz;
        valid=a.position.w>0.f&&all(a.key==center.key)&&dot(a.normal.xyz,center.normal.xyz)>.995f&&
            (gQueryStatus[anchorIndex]&(kNeedDetail|8u|64u|128u))==0u;
        width=min(width,a.view.w);
        c[s]=gReuseCaustic[uint3(p,id.z)];g[s]=gReuseGlobal[uint3(p,id.z)];
        float light=dot(c[s].rgb+g[s].rgb,float3(.2126f,.7152f,.0722f));
        minLight=min(minLight,light);maxLight=max(maxLight,light);
    }
    float2 uv=float2(id.xy-base)*.5f;
    float3 t=tangentFor(center.normal.xyz),b=cross(center.normal.xyz,t);
    // Fit in the receiving plane rather than copying screen-grid values.
    for (uint iteration=0u;iteration<2u&&valid;++iteration)
    {
        float3 predicted=lerp(lerp(positions[0],positions[1],uv.x),lerp(positions[2],positions[3],uv.x),uv.y);
        float3 du=lerp(positions[1]-positions[0],positions[3]-positions[2],uv.y);
        float3 dv=lerp(positions[2]-positions[0],positions[3]-positions[1],uv.x);
        float2 a=float2(dot(du,t),dot(du,b)),d=float2(dot(dv,t),dot(dv,b));
        float3 difference=center.position.xyz-predicted;
        float2 r=float2(dot(difference,t),dot(difference,b));
        float determinant=a.x*d.y-a.y*d.x;
        valid=abs(determinant)>1e-12f;
        if (valid) uv+=float2(r.x*d.y-r.y*d.x,a.x*r.y-a.y*r.x)/determinant;
    }
    valid=valid&&all(uv>=-.25f)&&all(uv<=1.25f)&&maxLight>0.f&&minLight>=.25f*maxLight;
    uv=saturate(uv);
    float3 predicted=lerp(lerp(positions[0],positions[1],uv.x),lerp(positions[2],positions[3],uv.x),uv.y);
    valid=valid&&length(predicted-center.position.xyz)<=.3f*width;
    for (uint s=0u;s<4u&&valid;++s) valid=length(positions[s]-center.position.xyz)<=1.5f*width;
    if (!valid) { queueDetail(index);addCounter(34u,1u);return; }
    float4 weights=float4((1-uv.x)*(1-uv.y),uv.x*(1-uv.y),(1-uv.x)*uv.y,uv.x*uv.y);
    float4 sumC={},sumG={};
    for (uint s=0u;s<4u;++s) { sumC+=weights[s]*c[s];sumG+=weights[s]*g[s]; }
    // Weighted noise proxies stay conservative for correlated photon supports;
    // this is not a claim of four independent samples.
    gReuseCaustic[id]=sumC;gReuseGlobal[id]=sumG;
    gQueryStatus[index]=kInterpolated|((all(sumC.rgb==0.f)&&all(sumG.rgb==0.f))?16u:0u);
    addCounter(33u,1u);
}
float luminanceOf(float3 v) { return dot(v,float3(.2126f,.7152f,.0722f)); }
bool matches(Terminal a,Terminal b,float distance)
{
    return a.position.w>0.f && b.position.w>0.f && all(a.key.xyz==b.key.xyz) && a.key.w==b.key.w &&
           dot(a.normal.xyz,b.normal.xyz)>.95f && length(a.position.xyz-b.position.xyz)<distance;
}
[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    if (any(id.xy>=screenDim) || id.z>=2u) return;
    Terminal center=gTerminals[terminalIndex(id.xy,id.z)];
    float4 c=gCausticIn[id],g=gGlobalIn[id];
    if (spatial && center.position.w>0.f)
    {
        float3 sumC=c.rgb,sumG=g.rgb;
        float weightsC=1.f,weightsG=1.f,varianceC=c.a,varianceG=g.a;
        for (int y=-1;y<=1;++y)
        for (int x=-1;x<=1;++x)
        {
            if (x==0 && y==0) continue;
            int2 p=int2(id.xy)+int2(x,y)*int(stepWidth);
            if (any(p<0) || any(p>=int2(screenDim))) continue;
            Terminal other=gTerminals[terminalIndex(uint2(p),id.z)];
            if (!matches(center,other,2.f*radiusG)) continue;
            float3 delta=other.position.xyz-center.position.xyz;
            float distance2=dot(delta,delta);
            float4 nc=gCausticIn[uint3(p,id.z)],ng=gGlobalIn[uint3(p,id.z)];
            float edgeC=abs(luminanceOf(nc.rgb)-luminanceOf(c.rgb));
            float edgeG=abs(luminanceOf(ng.rgb)-luminanceOf(g.rgb));
            float wc=exp(-distance2/max(radiusC*radiusC,1e-10f));
            float wg=exp(-distance2/max(radiusG*radiusG,1e-10f));
            // Wider smoothing is permitted only where the input noise proxy
            // explains the contrast. Real high-frequency peaks retain support.
            wc*=exp(-edgeC/max(2.f*sqrt(max(0.f,c.a+nc.a))+.02f*luminanceOf(c.rgb),1e-5f));
            wg*=exp(-edgeG/max(3.f*sqrt(max(0.f,g.a+ng.a))+.05f*luminanceOf(g.rgb),1e-5f));
            if (stepWidth>1u) wc*=.25f;
            sumC+=wc*nc.rgb;sumG+=wg*ng.rgb;
            weightsC+=wc;weightsG+=wg;
            varianceC+=wc*wc*nc.a;varianceG+=wg*wg*ng.a;
        }
        c=float4(sumC/weightsC,varianceC/(weightsC*weightsC));
        g=float4(sumG/weightsG,varianceG/(weightsG*weightsG));
    }
    if (lastPass)
    {
        int2 oldPixel=int2(id.xy);
        uint age=1u;
        bool valid=temporal&&historyAvailable&&!sceneChanged&&epoch>0u&&center.position.w>0.f;
        if (cameraMoved)
        {
            // Only direct receivers have ordinary surface motion. Optical
            // histories are conservatively rejected without a path mapping.
            valid=valid&&center.key.w==2166136261u&&!nativeReceivers;
            float4 previous=mul(prevViewProj,float4(center.position.xyz,1));
            valid=valid&&previous.w>0.f;
            oldPixel=int2((previous.xy/max(previous.w,1e-8f)*float2(.5f,-.5f)+.5f)*screenDim);
        }
        valid=valid&&all(oldPixel>=0)&&all(oldPixel<int2(screenDim));
        if (valid)
        {
            HistoryGuide old=gPreviousGuides[terminalIndex(uint2(oldPixel),id.z)];
            valid=old.position.w>0.f&&all(center.key==old.key)&&dot(center.normal.xyz,old.normal.xyz)>.95f&&
                length(center.position.xyz-old.position.xyz)<max(.001f,.3f*radiusC);
            if (valid) age=min(uint(old.normal.w)+1u,16u);
        }
        if (valid)
        {
            float4 hc=gHistoryCaustic[uint3(oldPixel,id.z)],hg=gHistoryGlobal[uint3(oldPixel,id.z)];
            float lc=luminanceOf(hc.rgb),lg=luminanceOf(hg.rgb);
            float vc=max(0.f,hc.a-lc*lc),vg=max(0.f,hg.a-lg*lg);
            float ac=rcp(float(min(age,4u)));
            float ag=rcp(float(min(age,16u)));
            // Raise responsiveness when the observed change exceeds variance;
            // no intensity clamp removes a legitimate bright caustic sample.
            ac=max(ac,saturate(abs(luminanceOf(c.rgb)-lc)/(4.f*sqrt(vc+c.a)+.1f*abs(lc)+1e-4f)));
            ag=max(ag,saturate(abs(luminanceOf(g.rgb)-lg)/(4.f*sqrt(vg+g.a)+.1f*abs(lg)+1e-4f)));
            float cc=luminanceOf(c.rgb),cg=luminanceOf(g.rgb);
            c=float4(lerp(hc.rgb,c.rgb,ac),lerp(hc.a,cc*cc,ac));
            g=float4(lerp(hg.rgb,g.rgb,ag),lerp(hg.a,cg*cg,ag));
        }
        else
        {
            float lc=luminanceOf(c.rgb),lg=luminanceOf(g.rgb);
            c.a=lc*lc;g.a=lg*lg;
        }
        if (center.position.w>0.f) addCounter(valid?31u:32u,1u);
        // The film sample count resets on camera movement. Reprojected
        // receiver histories have their own per-terminal age.
        gQueryStatus[terminalIndex(id.xy,id.z)]|=(center.position.w>0.f?age:0u)<<8u;
        gHistoryCausticOut[id]=c;gHistoryGlobalOut[id]=g;
    }
    gCausticOut[id]=c;gGlobalOut[id]=g;
}
