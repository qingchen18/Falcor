// D3D12 replay of the candidate on a traced source grid. gWorld.xyz contains
// receiver X, receiver Z, and source power (-1 for an invalid optical branch).
StructuredBuffer<float4> gWorld;
RWStructuredBuffer<float4> gNodes;
RWByteAddressBuffer gFilm;
StructuredBuffer<float4> gTable;
cbuffer Params {
    float3 gU, gV, gW, gWorldX, gWorldZ;
    uint gWidth, gHeight, gCount, gLightOffset, gOrder;
    float gFluxScale;
};
static const uint parentsPerLight = 2*62*162;

[numthreads(128,1,1)]
void clearFilm(uint3 id:SV_DispatchThreadID) {
    if(id.x>=gWidth*gHeight) return;
#if FIXED64
    gFilm.Store2(8*id.x,uint2(0));
#else
    gFilm.Store(4*id.x,0);
#endif
}
[numthreads(128,1,1)]
void projectNodes(uint3 id:SV_DispatchThreadID) {
    if(id.x>=gCount) return;
    float4 p=gWorld[id.x];
    float3 v=float3(p.xy,1);
    gNodes[id.x]=float4(dot(gU,v),dot(gV,v),dot(gW,v),p.z);
}
void addFlux(int2 pixel,float value) {
    if(value<=0) return;
    uint i=uint(pixel.y)*gWidth+uint(pixel.x);
#if FIXED64
    uint64_t previous;
    gFilm.InterlockedAdd64(8*i,uint64_t(value*gFluxScale+.5),previous);
#else
    uint before=gFilm.Load(4*i), observed;
    [allow_uav_condition]
    while(true) {
        gFilm.InterlockedCompareExchange(4*i,before,asuint(asfloat(before)+value),observed);
        if(observed==before) break;
        before=observed;
    }
#endif
}
struct Patch {
    float4 a,b,c,e0,e1,e2;
    bool full;
};
float4 surplus(float4 m,float4 a,float4 b) { return float4(.25*(m.xyz-.5*(a.xyz+b.xyz)),0); }
Patch loadPatch(uint light,uint tid,uint child) {
    uint cols=((light/8+light%8)%2==0)?162:62;
    int stride=int(2*cols+1), side=int(tid%2), cell=int(tid/2), direction=1-2*side;
    int start=int(light)*40625+2*((cell/int(cols)+side)*stride+cell%int(cols)+side);
    float4 a=gNodes[start],b=gNodes[start+direction*2*stride],c=gNodes[start+direction*2];
    float4 ab=gNodes[start+direction*stride],bc=gNodes[start+direction*(stride+1)],ca=gNodes[start+direction];
    float4 e0=surplus(ab,a,b),e1=surplus(bc,b,c),e2=surplus(ca,c,a);
    Patch p;
    p.full=min(min(a.w,b.w),min(c.w,min(ab.w,min(bc.w,ca.w))))>=0;
    if(child==0) { p.a=a; p.b=ab; p.c=ca; p.e0=e0; p.e1=e1; p.e2=e2; }
    else if(child==1) { p.a=b; p.b=bc; p.c=ab; p.e0=e1; p.e1=e2; p.e2=e0; }
    else if(child==2) { p.a=c; p.b=ca; p.c=bc; p.e0=e2; p.e1=e0; p.e2=e1; }
    else { p.a=ab; p.b=bc; p.c=ca; p.e0=e2; p.e1=e0; p.e2=e1; }
    return p;
}
float4 weighted(float4 h,float peak) {
    return h.w<0?float4(0):float4(h.xyz*(h.w/peak),h.w);
}
void handleMissing(inout Patch p,float peak) {
    if(min(p.a.w,min(p.b.w,p.c.w))<0) {
        p.a=weighted(p.a,peak); p.b=weighted(p.b,peak); p.c=weighted(p.c,peak);
    }
}
float4 evaluate(Patch p,float2 uv) {
    float4 h=p.a+(p.b-p.a)*uv.x+(p.c-p.a)*uv.y;
    if(p.full) {
        float a=1-uv.x-uv.y;
        h+=4*(p.e0*(a*uv.x)+p.e1*(uv.x*uv.y)+p.e2*(uv.y*a));
    }
    return h;
}
[numthreads(128,1,1)]
void samplePhotons(uint3 id:SV_DispatchThreadID) {
    uint tid=id.x/gOrder;
    if(tid>=parentsPerLight) return;
    float4 s=gTable[id.x%gOrder];
    Patch p=loadPatch(id.y+gLightOffset,tid,uint(s.x));
    float peak=max(p.a.w,max(p.b.w,p.c.w));
    if(peak<=0) return;
    handleMissing(p,peak);
    float4 h=evaluate(p,s.yz);
    if(h.z<=0 || any(h.xy<0) || any(h.xy>=float2(gWidth,gHeight)*h.z)) return;
    int2 pixel=int2(h.xy/h.z);
    if(all(pixel<int2(gWidth,gHeight))) addFlux(pixel,h.w/(float(64*parentsPerLight)*gOrder));
}
bool interval(float a,float b,bool inclusive,inout float lo,inout float hi) {
    bool va=inclusive?a>=0:a>0, vb=inclusive?b>=0:b>0;
    if(va && vb) return true;
    if(!va && !vb) return false;
    float t=a/(a-b);
    if(va) hi=min(hi,t); else lo=max(lo,t);
    return hi>lo;
}
float crossing(float a,float d,float w,float dw,int pixel,int step) {
    float k=float(pixel+(step>0?1:0)), den=d-k*dw;
    return step==0 || den*step<=0 ? 2 : (k*w-a)/den;
}
void segment(float4 a,float4 b,float mass) {
    float lo=0,hi=1;
    if(!interval(a.z,b.z,false,lo,hi)) return;
    if(!interval(a.x,b.x,true,lo,hi)) return;
    if(!interval(gWidth*a.z-a.x,gWidth*b.z-b.x,false,lo,hi)) return;
    if(!interval(a.y,b.y,true,lo,hi)) return;
    if(!interval(gHeight*a.z-a.y,gHeight*b.z-b.y,false,lo,hi)) return;
    float4 d=b-a, start=a+lo*d;
    if(start.z<=0) start=a+(.5*(lo+hi))*d;
    if(start.z<=0) return;
    int2 dims=int2(gWidth,gHeight), pixel=clamp(int2(floor(start.xy/start.z)),int2(0),dims-1);
    int2 step=int2(sign(b.xy*a.z-a.xy*b.z));
    float tx=crossing(a.x,d.x,a.z,d.z,pixel.x,step.x), ty=crossing(a.y,d.y,a.z,d.z,pixel.y,step.y);
    [loop] while(true) {
        float next=min(hi,min(tx,ty));
        if(next>lo) {
            addFlux(pixel,mass*(next-lo)*(a.w+.5*(next+lo)*d.w));
            lo=next;
        }
        if(next>=hi) break;
        bool x=tx<=ty, y=ty<=tx;
        if(x) {
            pixel.x+=step.x;
            if(pixel.x<0 || pixel.x>=dims.x) return;
            tx=crossing(a.x,d.x,a.z,d.z,pixel.x,step.x);
        }
        if(y) {
            pixel.y+=step.y;
            if(pixel.y<0 || pixel.y>=dims.y) return;
            ty=crossing(a.y,d.y,a.z,d.z,pixel.y,step.y);
        }
    }
}
float receiverEdge2(float4 a,float4 b) {
    if(a.w<0 || b.w<0) return -1;
    float3 d=a.xyz-b.xyz;
    float2 delta=float2(dot(gWorldX,d),dot(gWorldZ,d));
    return dot(delta,delta);
}
[numthreads(128,1,1)]
void slicePhotons(uint3 id:SV_DispatchThreadID) {
    uint child=id.x/gOrder;
    if(child>=4*parentsPerLight) return;
    Patch p=loadPatch(id.y+gLightOffset,child/4,child%4);
    float peak=max(p.a.w,max(p.b.w,p.c.w));
    if(peak<=0) return;
    float ab=receiverEdge2(p.a,p.b),bc=receiverEdge2(p.b,p.c),ca=receiverEdge2(p.c,p.a);
    float2 bin=gTable[id.x%gOrder].xy;
    float s=bin.x, mass=bin.y/(64*4*parentsPerLight);
    float2 left,right;
    if(bc>=ab && bc>=ca) { left=float2(s,0); right=float2(0,s); }
    else if(ca>=ab) { left=float2(1-s,s); right=float2(1-s,0); }
    else { left=float2(0,1-s); right=float2(s,1-s); }
    handleMissing(p,peak);
    float4 a=evaluate(p,left), b=evaluate(p,right);
    if(!p.full) { segment(a,b,mass); return; }
    float4 delta=evaluate(p,(left+right)*.5)-(a+b)*.5;
    delta.w=0;
    float4 control=(a+b)*.5+2*delta;
    float depth=min(control.z,min(a.z,b.z));
    int n=8;
    if(depth>0) {
        float2 ea=abs(delta.xy-a.xy/a.z*delta.z), eb=abs(delta.xy-b.xy/b.z*delta.z);
        float2 bound=max(max(ea,eb),abs(delta.xy-control.xy/control.z*delta.z));
        n=1;
        while(n<8 && max(bound.x,bound.y)>depth*.25*n*n) n*=2;
    }
    float4 prev=a;
    for(int j=1;j<=n;j++) {
        float u=float(j)/n;
        float4 next=j==n?b:a+u*(b-a)+(4*u*(1-u))*delta;
        segment(prev,next,mass/n);
        prev=next;
    }
}
