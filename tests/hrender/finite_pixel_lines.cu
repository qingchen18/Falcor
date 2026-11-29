// Integrate source power along a projectively mapped line. Camera projection is
// homogeneous in its source parameter, so each pixel boundary has one linear root.
__device__ inline bool clipInterval(R a, R b, bool inclusive, R& lo, R& hi) {
    bool insideA = inclusive ? a >= 0 : a > 0;
    bool insideB = inclusive ? b >= 0 : b > 0;
    if(insideA && insideB) return true;
    if(!insideA && !insideB) return false;
    R root = a / (a - b);
    if(insideA) hi = min(hi, root);
    else lo = max(lo, root);
    return hi > lo;
}

__device__ inline R crossingTime(R a, R d, R w, R dw, int cell, int step) {
    if(step == 0) return 2;
    R boundary = R(cell + (step > 0));
    R denominator = d - boundary * dw;
    // A projective line can approach an asymptote without ever crossing it.
    if(denominator * step <= 0) return 2;
    return (boundary * w - a) / denominator;
}

template<bool Stats>
__device__ void segmentFlux(H a, H b, R mass, int width, int height, double* image,
                            unsigned int& segments, unsigned int& visited) {
    R lo = 0, hi = 1;
    if(!clipInterval(a.w, b.w, false, lo, hi) ||
       !clipInterval(a.x, b.x, true, lo, hi) ||
       !clipInterval(R(width)*a.w-a.x, R(width)*b.w-b.x, false, lo, hi) ||
       !clipInterval(a.y, b.y, true, lo, hi) ||
       !clipInterval(R(height)*a.w-a.y, R(height)*b.w-b.y, false, lo, hi)) return;
    H d = diff(b, a);
    H start = add(a, mul(d, lo));
    if(start.w <= 0) start = add(a, mul(d, (lo+hi)*R(.5)));
    if(start.w <= 0) return;
    int x = min(width-1, max(0, int(floor(start.x/start.w))));
    int y = min(height-1, max(0, int(floor(start.y/start.w))));
    R vx = b.x*a.w-a.x*b.w, vy = b.y*a.w-a.y*b.w;
    int sx = (vx > 0) - (vx < 0), sy = (vy > 0) - (vy < 0);
    R tx = crossingTime(a.x, d.x, a.w, d.w, x, sx);
    R ty = crossingTime(a.y, d.y, a.w, d.w, y, sy);
    if(Stats) segments++;
    while(true) {
        R next = min(hi, min(tx, ty));
        if(next > lo) {
            R energy = mass * (next-lo) * (a.p + (next+lo)*R(.5)*d.p);
            if(energy > 0) atomicAdd(image+y*width+x, double(energy));
            if(Stats) visited++;
            lo = next;
        }
        if(next >= hi) return;
        bool crossX = tx <= ty, crossY = ty <= tx;
        if(crossX) {
            x += sx;
            if(x < 0 || x >= width) return;
            tx = crossingTime(a.x, d.x, a.w, d.w, x, sx);
        }
        if(crossY) {
            y += sy;
            if(y < 0 || y >= height) return;
            ty = crossingTime(a.y, d.y, a.w, d.w, y, sy);
        }
    }
}

template<bool Stats>
__device__ void lines(const H* nodes, const R* table, int perChild, int first, int parents,
                      int width, int height, double* image, unsigned long long* counters) {
    int id = blockDim.x*blockIdx.x+threadIdx.x;
    if(id >= parents*4*perChild) return;
    int childId = id/perChild;
    const R* uv = table+4*(id%perChild);
    H p[6]; six(nodes, first+childId/4, p);
    int child = childId%4;
    Tri t = childOf(p, child);
    R maximum = max(t.a.p, max(t.b.p, t.c.p));
    if(maximum <= 0) return;
    bool full = true;
    for(int k=0; k<6; k++) full &= p[k].p>=0;
    R mass = R(1) / (R(64*2*62*162*4) * perChild);
    unsigned int segments=0, visited=0;
    V v0={uv[0],uv[1]}, v1={uv[2],uv[3]};
    if(full) {
        Tri pe={surplus(p[3],p[0],p[1]),surplus(p[4],p[1],p[2]),surplus(p[5],p[2],p[0])};
        Tri e=child==0?pe:(child==1?Tri{pe.b,pe.c,pe.a}:Tri{pe.c,pe.a,pe.b});
        H a=curve(t,e,v0.x,v0.y), b=curve(t,e,v1.x,v1.y);
        H m=curve(t,e,(v0.x+v1.x)*R(.5),(v0.y+v1.y)*R(.5));
        segmentFlux<Stats>(a,m,mass*R(.5),width,height,image,segments,visited);
        segmentFlux<Stats>(m,b,mass*R(.5),width,height,image,segments,visited);
    } else {
        if(min(t.a.p,min(t.b.p,t.c.p))<0)
            t={weighted(t.a,maximum),weighted(t.b,maximum),weighted(t.c,maximum)};
        segmentFlux<Stats>(at(t,v0),at(t,v1),mass,width,height,image,segments,visited);
    }
    if(Stats && segments) {
        atomicAdd(counters,(unsigned long long)segments);
        atomicAdd(counters+1,(unsigned long long)visited);
    }
}
#define LINES(NAME,STATS) extern "C" __global__ void NAME(const H* nodes,const R* table, \
    int perChild,int first,int parents,int width,int height,double* image,unsigned long long* counters) { \
    lines<STATS>(nodes,table,perChild,first,parents,width,height,image,counters); }
LINES(lineFlux,false)
LINES(lineStats,true)

extern "C" __global__ void segmentFixture(const H* endpoints, int width, int height, double* image) {
    unsigned int segments=0, visited=0;
    segmentFlux<false>(endpoints[0],endpoints[1],R(1),width,height,image,segments,visited);
}

__device__ inline R receiverEdge2(H a,H b,const R* inv) {
    if(a.p<0 || b.p<0) return -1;
    H d=diff(a,b);
    // Prior to weighting, H = M(X,Z,1). The differences have world homogeneous w=0.
    R x=inv[0]*d.x+inv[1]*d.y+inv[2]*d.w, z=inv[3]*d.x+inv[4]*d.y+inv[5]*d.w;
    return x*x+z*z;
}

__device__ inline int chordPieces(H a,H b,H delta,R tolerance,int cap) {
    H control=add(mul(add(a,b),R(.5)),mul(delta,R(2)));
    R depth=min(control.w,min(a.w,b.w));
    if(depth<=0) return cap;
    H p[3]={a,b,control};
    R worst=0;
    for(int k=0;k<3;k++)
        worst=max(worst,max(fabs(delta.x-(p[k].x/p[k].w)*delta.w),
                            fabs(delta.y-(p[k].y/p[k].w)*delta.w)));
    int n=1;
    while(n<cap && worst>depth*tolerance*n*n) n*=2;
    return n;
}

// Marginalize one source dimension continuously. In Duffy coordinates the
// normalized triangle measure is 2*s ds dt. Each transverse bin uses its
// exact mass and centroid; the longest receiver-space edge fixes the direction.
template<bool Stats>
__device__ void slices(const H* nodes,const R* inv,const R* table,int order,int first,int parents,
                       R tolerance,int cap,int width,int height,double* image,unsigned long long* counters) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if(id>=parents*4*order) return;
    int childId=id/order, child=childId%4;
    H p[6]; six(nodes,first+childId/4,p);
    Tri t=childOf(p,child);
    R maximum=max(t.a.p,max(t.b.p,t.c.p));
    if(maximum<=0) return;
    R ab=receiverEdge2(t.a,t.b,inv), bc=receiverEdge2(t.b,t.c,inv), ca=receiverEdge2(t.c,t.a,inv);
    const R* row=table+2*(id%order);
    R s=row[0], mass=row[1]/R(64*2*62*162*4);
    V left,right;
    if(bc>=ab && bc>=ca) { left={s,0}; right={0,s}; }
    else if(ca>=ab) { left={1-s,s}; right={1-s,0}; }
    else { left={0,1-s}; right={s,1-s}; }
    bool full=true;
    for(int k=0;k<6;k++) full &= p[k].p>=0;
    unsigned int segments=0,visited=0;
    if(full) {
        Tri pe={surplus(p[3],p[0],p[1]),surplus(p[4],p[1],p[2]),surplus(p[5],p[2],p[0])};
        Tri e=child==0?pe:(child==1?Tri{pe.b,pe.c,pe.a}:Tri{pe.c,pe.a,pe.b});
        H a=curve(t,e,left.x,left.y),b=curve(t,e,right.x,right.y);
        H middle=curve(t,e,(left.x+right.x)*R(.5),(left.y+right.y)*R(.5));
        H delta=diff(middle,mul(add(a,b),R(.5))); delta.p=0;
        int n=chordPieces(a,b,delta,tolerance,cap);
        H previous=a;
        for(int j=1;j<=n;j++) {
            R u=R(j)/R(n);
            H next=j==n?b:add(add(a,mul(diff(b,a),u)),mul(delta,R(4)*u*(1-u)));
            segmentFlux<Stats>(previous,next,mass/R(n),width,height,image,segments,visited);
            previous=next;
        }
    } else {
        if(min(t.a.p,min(t.b.p,t.c.p))<0)
            t={weighted(t.a,maximum),weighted(t.b,maximum),weighted(t.c,maximum)};
        segmentFlux<Stats>(at(t,left),at(t,right),mass,width,height,image,segments,visited);
    }
    if(Stats && segments) {
        atomicAdd(counters,(unsigned long long)segments);
        atomicAdd(counters+1,(unsigned long long)visited);
    }
}
#define SLICES(NAME,STATS) extern "C" __global__ void NAME(const H* nodes,const R* inv,const R* table, \
    int order,int first,int parents,R tol,int cap,int width,int height,double* image,unsigned long long* counters) { \
    slices<STATS>(nodes,inv,table,order,first,parents,tol,cap,width,height,image,counters); }
SLICES(sliceFlux,false)
SLICES(sliceStats,true)
