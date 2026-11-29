// Single-frame optical flux. Each affine patch carries source barycentrics, three
// homogeneous film positions, and a linear, nonnegative source power density.
#ifdef USE_DOUBLE
using R = double;
#else
using R = float;
#endif
struct V { R x,y; };
struct H { R x,y,w,p; };
struct Tri { H a,b,c; };
struct Plane { R a,b,c; };
struct Poly { V v[10]; int n; };
struct Counts { unsigned int patches,rows,explicitPixels,rangePixels,ranges,limited; };
__device__ inline H add(H a,H b) { return {a.x+b.x,a.y+b.y,a.w+b.w,a.p+b.p}; }
__device__ inline H mul(H a,R b) { return {a.x*b,a.y*b,a.w*b,a.p*b}; }
__device__ inline H diff(H a,H b) { return add(a,mul(b,-1)); }
__device__ inline R val(Plane h,V p) { return h.a+p.x*h.b+p.y*h.c; }
__device__ inline Plane plane(R a,R b,R c) { return {a,b-a,c-a}; }
__device__ inline Plane edge(Tri t,int axis,R k) {
    if(axis==0) return plane(t.a.x-k*t.a.w,t.b.x-k*t.b.w,t.c.x-k*t.c.w);
    return plane(t.a.y-k*t.a.w,t.b.y-k*t.b.w,t.c.y-k*t.c.w);
}
__device__ inline Poly unitTriangle() {
    Poly p; p.n=3; p.v[0]={0,0}; p.v[1]={1,0}; p.v[2]={0,1}; return p;
}
__device__ inline void clip(const Poly& in,Poly& out,Plane eq,bool lower) {
    out.n=0;
    if(!in.n) return;
    V a=in.v[in.n-1]; R da=val(eq,a);
    for(int i=0;i<in.n;i++) {
        V b=in.v[i]; R db=val(eq,b);
        // Lower inclusive, upper exclusive: a point beam on an integer edge
        // belongs to just one pixel. Boundary vertices have zero area otherwise.
        bool ai=lower ? da>=0 : da<0, bi=lower ? db>=0 : db<0;
        if(ai!=bi && da!=0 && db!=0) {
            R f=da/(da-db);
            out.v[out.n++]={a.x+(b.x-a.x)*f,a.y+(b.y-a.y)*f};
        } else if(ai!=bi && !lower) {
            out.v[out.n++]=da==0?a:b;
        }
        if(bi) out.v[out.n++]=b;
        a=b; da=db;
    }
}
__device__ inline R integral(const Poly& poly,Plane power) {
    if(poly.n<3) return 0;
    V a=poly.v[0],b=poly.v[1]; R total=0,pa=val(power,a),pb=val(power,b);
    for(int i=2;i<poly.n;i++) {
        V c=poly.v[i]; R pc=val(power,c);
        R twice=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
        total+=twice*(pa+pb+pc);
        b=c; pb=pc;
    }
    return max(R(0),total/R(3));
}
__device__ inline H at(Tri t,V uv) {
    return add(t.a,add(mul(diff(t.b,t.a),uv.x),mul(diff(t.c,t.a),uv.y)));
}
__device__ inline bool bounds(Tri t,int width,int height,int& xmin,int& xmax,int& ymin,int& ymax) {
    R loX=width,hiX=-1,loY=height,hiY=-1;
    H h[3]={t.a,t.b,t.c};
    bool front=false,crossing=false;
    for(int i=0;i<3;i++) {
        if(h[i].w<=0) {
            if(h[i].w<0 || h[i].x!=0 || h[i].y!=0) crossing=true;
            continue;
        }
        front=true;
        R x=h[i].x/h[i].w,y=h[i].y/h[i].w;
        loX=min(loX,x); hiX=max(hiX,x); loY=min(loY,y); hiY=max(hiY,y);
    }
    if(!front) return false;
    if(crossing) {
        // Bound the visible part in source space before taking a perspective divide.
        Poly a=unitTriangle(),b;
        clip(a,b,edge(t,0,0),true); clip(b,a,edge(t,0,width),false);
        clip(a,b,edge(t,1,0),true); clip(b,a,edge(t,1,height),false);
        if(a.n<3) return false;
        loX=width; hiX=-1; loY=height; hiY=-1;
        for(int k=0;k<a.n;k++) {
            H p=at(t,a.v[k]);
            if(p.w<=0) continue;
            loX=min(loX,p.x/p.w); hiX=max(hiX,p.x/p.w);
            loY=min(loY,p.y/p.w); hiY=max(hiY,p.y/p.w);
        }
    }
    xmin=int(floor(max(R(0),min(loX,R(width))))); xmax=int(floor(min(R(width-1),max(R(-1),hiX))));
    ymin=int(floor(max(R(0),min(loY,R(height))))); ymax=int(floor(min(R(height-1),max(R(-1),hiY))));
    return xmin<=xmax && ymin<=ymax;
}
__device__ inline bool xAtRow(Tri t,R y,R& lo,R& hi) {
    H h[3]={t.a,t.b,t.c};
    lo=R(1e25); hi=-lo;
    for(int i=0;i<3;i++) {
        H a=h[i],b=h[(i+1)%3];
        R da=a.y-y*a.w,db=b.y-y*b.w;
        if(da==0 && a.w>0) { lo=min(lo,a.x/a.w); hi=max(hi,a.x/a.w); }
        if((da<0 && db>0)||(da>0 && db<0)) {
            R f=da/(da-db),w=a.w+f*(b.w-a.w);
            if(w>0) { R x=(a.x+f*(b.x-a.x))/w; lo=min(lo,x); hi=max(hi,x); }
        }
    }
    return hi>=lo;
}
__device__ inline void world(const R* inv,H h,double& x,double& z) {
    double u=h.x,v=h.y,w=h.w;
    double den=inv[6]*u+inv[7]*v+inv[8]*w;
    x=(inv[0]*u+inv[1]*v+inv[2]*w)/den;
    z=(inv[3]*u+inv[4]*v+inv[5]*w)/den;
}
__device__ inline double3 density(Tri t,const R* inv,R mass) {
    double ax,az,bx,bz,cx,cz;
    world(inv,t.a,ax,az); world(inv,t.b,bx,bz); world(inv,t.c,cx,cz);
    bx-=ax; bz-=az; cx-=ax; cz-=az;
    double det=bx*cz-bz*cx;
    if(det==0) return make_double3(0,0,0);
    double gb=double(t.b.p)-t.a.p,gc=double(t.c.p)-t.a.p;
    double dx=(gb*cz-gc*bz)/det, dz=(bx*gc-cx*gb)/det;
    double s=2*double(mass)/fabs(det);
    return make_double3(s*(t.a.p-dx*ax-dz*az),s*dx,s*dz);
}
__device__ inline void rangeAdd(double* d,int n,int i,double3 c,double sign) {
    atomicAdd(d+i,c.x*sign); atomicAdd(d+n+i,c.y*sign); atomicAdd(d+2*n+i,c.z*sign);
}
template<bool Ranges,bool Stats>
__device__ void paint(Tri t,R mass,bool planar,const R* inv,int width,int height,int lane,int lanes,
                      double* image,double* delta,Counts& cost) {
    int x0,x1,y0,y1;
    if(!bounds(t,width,height,x0,x1,y0,y1)) return;
    if(Stats && lane==0) cost.patches++;
    Plane flux=plane(t.a.p,t.b.p,t.c.p);
    for(int y=y0+lane;y<=y1;y+=lanes) {
        Poly unit=unitTriangle(),tmp,row;
        clip(unit,tmp,edge(t,1,R(y)),true); clip(tmp,row,edge(t,1,R(y+1)),false);
        if(row.n<3) continue;
        if(Stats) cost.rows++;
        R lo=width,hi=-1;
        bool crossing=false;
        for(int k=0;k<row.n;k++) {
            H h=at(t,row.v[k]);
            if(h.w<=0) { if(h.w<0 || h.x!=0 || h.y!=0) crossing=true; continue; }
            R x=h.x/h.w;
            lo=min(lo,x); hi=max(hi,x);
        }
        int start=crossing?x0:max(x0,int(floor(max(R(x0),min(lo,R(width))))));
        int stop=crossing?x1:min(x1,int(floor(min(R(x1),max(R(-1),hi)))));
        int left=stop+1,right=stop+1;
        if(Ranges && planar && stop-start>=2 && t.a.w>0 && t.b.w>0 && t.c.w>0) {
            R l0,r0,l1,r1;
            if(xAtRow(t,R(y),l0,r0) && xAtRow(t,R(y+1),l1,r1)) {
                // Moving the cut inward at roundoff boundaries sends those pixels to exact clipping.
                R l=max(l0,l1),r=min(r0,r1);
                R eps=R(4)*R(sizeof(R)==4?1.1920928955078125e-7:2.220446049250313e-16);
                left=int(ceil(min(R(stop+1),max(R(start),l+eps*(1+fabs(l))))));
                right=int(floor(max(R(start),min(R(stop+1),r-eps*(1+fabs(r))))));
                if(right>left) {
                    double3 c=density(t,inv,mass);
                    rangeAdd(delta,width*height,y*width+left,c,1.);
                    if(right<width) rangeAdd(delta,width*height,y*width+right,c,-1.);
                    if(Stats) { cost.rangePixels+=right-left; cost.ranges++; }
                } else { left=stop+1; right=left; }
            }
        }
        for(int x=start;x<=stop;) {
            if(x==left && right>left) { x=right; continue; }
            Poly cut,cell;
            clip(row,cut,edge(t,0,R(x)),true); clip(cut,cell,edge(t,0,R(x+1)),false);
            R f=integral(cell,flux)*mass;
            if(f>0) atomicAdd(image+y*width+x,double(f));
            if(Stats) cost.explicitPixels++;
            x++;
        }
    }
}
__device__ inline H surplus(H mid,H a,H b) {
    H s=mul(diff(mid,mul(add(a,b),R(.5))),R(.25)); s.p=0; return s;
}
__device__ inline H curve(Tri t,Tri e,R b,R c) {
    R a=1-b-c;
    return add(at(t,{b,c}),mul(add(add(mul(e.a,a*b),mul(e.b,b*c)),mul(e.c,c*a)),R(4)));
}
__device__ inline R errorBound(Tri t,Tri e) {
    H edges[3]={e.a,e.b,e.c}, corners[3]={t.a,t.b,t.c};
    R lowx=R(1e25),highx=-lowx,lowy=lowx,highy=-lowx,minDepth=lowx;
    for(int i=0;i<3;i++) {
        H controls[2]={corners[i],add(mul(add(corners[i],corners[(i+1)%3]),R(.5)),mul(edges[i],R(2)))};
        for(int j=0;j<2;j++) {
            H h=controls[j];
            if(h.w<=0) return R(1e25);
            minDepth=min(minDepth,h.w);
            lowx=min(lowx,h.x/h.w); highx=max(highx,h.x/h.w);
            lowy=min(lowy,h.y/h.w); highy=max(highy,h.y/h.w);
        }
    }
    R worst=0;
    for(int k=0;k<3;k++) {
        H d=edges[k];
        worst=max(worst,max(max(fabs(d.x-lowx*d.w),fabs(d.x-highx*d.w)),
                            max(fabs(d.y-lowy*d.w),fabs(d.y-highy*d.w))));
    }
    return (R(4)/R(3))*worst/minDepth;
}
extern "C" __global__ void projectNodes(const float* x,const float* z,const float* power,const R* M,
                                         H* nodes,int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    R a=x[i],b=z[i];
    nodes[i]={M[0]*a+M[1]*b+M[2],M[3]*a+M[4]*b+M[5],M[6]*a+M[7]*b+M[8],R(power[i])};
}
__device__ inline void six(const H* nodes,int tri,H* p) {
    const int perLight=2*62*162;
    int light=tri/perLight,tid=tri%perLight,side=tid%2,cell=tid/2;
    int cols=((light/8+light%8)%2==0)?162:62;
    int stride=2*cols+1;
    int start=light*40625+2*((cell/cols+side)*stride+cell%cols+side);
    int d=1-2*side;
    int offsets[6]={0,2*stride,2,stride,stride+1,1};
    for(int k=0;k<6;k++) p[k]=nodes[start+d*offsets[k]];
}
__device__ inline Tri childOf(const H* p,int child) {
    if(child==0) return {p[0],p[3],p[5]};
    if(child==1) return {p[1],p[4],p[3]};
    if(child==2) return {p[2],p[5],p[4]};
    return {p[3],p[4],p[5]};
}
__device__ inline H weighted(H v,R maximum) {
    if(v.p<0) return {0,0,0,0};
    H h=mul(v,v.p/maximum); h.p=v.p; return h;
}
template<bool Ranges,bool Stats>
__device__ void childWork(int childId,int lane,int lanes,R tol,int maxN,const H* nodes,const R* inv,
                          int width,int height,double* image,double* delta,Counts& cost) {
    H p[6]; six(nodes,childId/4,p);
    int child=childId%4;
    Tri t=childOf(p,child);
    R maximum=max(t.a.p,max(t.b.p,t.c.p));
    if(maximum<=0) return;
    bool planar=min(t.a.p,min(t.b.p,t.c.p))>=0;
    bool full=planar;
    for(int k=0;k<6;k++) full &= p[k].p>=0;
    if(!planar) t={weighted(t.a,maximum),weighted(t.b,maximum),weighted(t.c,maximum)};
    R mass=R(1)/R(64*2*62*162*4);
    if(!full || maxN==1) { paint<Ranges,Stats>(t,mass,planar,inv,width,height,lane,lanes,image,delta,cost); return; }
    Tri parentE={surplus(p[3],p[0],p[1]),surplus(p[4],p[1],p[2]),surplus(p[5],p[2],p[0])};
    Tri e=child==0 ? parentE : (child==1 ? Tri{parentE.b,parentE.c,parentE.a} : Tri{parentE.c,parentE.a,parentE.b});
    // A positive-weight Bernstein hull is conservative even if the beam folds.
    // Cull a patch only when every homogeneous control is outside the same half-space.
    H controls[6]={t.a,t.b,t.c,add(mul(add(t.a,t.b),R(.5)),mul(e.a,R(2))),
                 add(mul(add(t.b,t.c),R(.5)),mul(e.b,R(2))),add(mul(add(t.c,t.a),R(.5)),mul(e.c,R(2)))};
    int outside=31;
    for(int k=0;k<6;k++) {
        H h=controls[k];
        outside &= (h.w<=0) | ((h.x<0)<<1) | ((h.x>=width*h.w)<<2) |
                   ((h.y<0)<<3) | ((h.y>=height*h.w)<<4);
    }
    if(outside) return;
    int n=1; R bound=errorBound(t,e);
    while(n<maxN && bound>tol*n*n) n*=2;
    if(Stats && lane==0 && bound>tol*n*n) cost.limited++;
    if(n==1) { paint<Ranges,Stats>(t,mass,true,inv,width,height,lane,lanes,image,delta,cost); return; }
    R step=R(1)/R(n); mass*=step*step;
    for(int i=0;i<n;i++) for(int j=0;j<n-i;j++) {
        H a=curve(t,e,i*step,j*step),b=curve(t,e,(i+1)*step,j*step),c=curve(t,e,i*step,(j+1)*step);
        paint<Ranges,Stats>({a,b,c},mass,true,inv,width,height,lane,lanes,image,delta,cost);
        if(i+j+1<n) paint<Ranges,Stats>({curve(t,e,(i+1)*step,(j+1)*step),c,b},mass,true,inv,width,height,lane,lanes,image,delta,cost);
    }
}
template<bool Ranges,bool Stats>
__device__ void render(const H* nodes,const R* inv,int width,int height,int first,int count,int lanes,
                       R tol,int maxN,double* image,double* delta,unsigned long long* counters) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if(id/lanes>=count) return;
    Counts c={};
    childWork<Ranges,Stats>(first+id/lanes,id%lanes,lanes,tol,maxN,nodes,inv,width,height,image,delta,c);
    if(Stats) {
        unsigned int data[6]={c.patches,c.rows,c.explicitPixels,c.rangePixels,c.ranges,c.limited};
        for(int i=0;i<6;i++) if(data[i]) atomicAdd(counters+i,(unsigned long long)data[i]);
    }
}
#define RENDER(NAME,RANGE,STATS) extern "C" __global__ void NAME( \
    const H* nodes,const R* inv,int width,int height,int first,int count,int lanes,R tol,int maxN, \
    double* image,double* delta,unsigned long long* counters) { \
    render<RANGE,STATS>(nodes,inv,width,height,first,count,lanes,tol,maxN,image,delta,counters); }
RENDER(clipPixels,false,false)
RENDER(clipStats,false,true)
RENDER(rowRanges,true,false)
RENDER(rowStats,true,true)
extern "C" __global__ void resolve(const double* scan,double* image,const R* inv,int width,int height) {
    int id=blockDim.x*blockIdx.x+threadIdx.x, size=width*height;
    if(id>=size) return;
    double c=scan[id],cx=scan[size+id],cz=scan[2*size+id];
    if(c==0 && cx==0 && cz==0) return;
    int x=id%width,y=id/width;
    double px[4],pz[4];
    for(int k=0;k<4;k++) {
        H h={R(x+(k==1 || k==2)),R(y+(k>=2)),1,0};
        // A whole pixel assigned by a front-facing triangle cannot cross the
        // plane horizon. Subtraction roundoff in a prefix can reach empty pixels.
        if(double(inv[6])*h.x+double(inv[7])*h.y+inv[8]<=0) return;
        world(inv,h,px[k],pz[k]);
    }
    // Two world triangles form the inverse image of this pixel on the receiver.
    for(int k=1;k<3;k++) {
        double area=.5*fabs((px[k]-px[0])*(pz[k+1]-pz[0])-(pz[k]-pz[0])*(px[k+1]-px[0]));
        image[id]+=area*(c+cx*(px[0]+px[k]+px[k+1])/3+cz*(pz[0]+pz[k]+pz[k+1])/3);
    }
}
// Analytic fixtures use a single source triangle with prescribed homogeneous film vertices.
extern "C" __global__ void fixture(const H* v,const R* inv,int width,int height,int ranges,
                                   double* image,double* delta) {
    Counts c={}; Tri t={v[0],v[1],v[2]};
    if(ranges) paint<true,false>(t,1,true,inv,width,height,threadIdx.x,blockDim.x,image,delta,c);
    else paint<false,false>(t,1,false,inv,width,height,threadIdx.x,blockDim.x,image,delta,c);
}

// Replay the same source-centroid quadrature used by the independent Dr.Jit baseline.
// One sample index belongs to one parent triangle. No additional optical rays are traced.
template<bool Tent>
__device__ void centroidFlux(const H* nodes,const R* table,int samples,int first,int parents,
                             int width,int height,double* image) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=parents*samples) return;
    int k=i%samples; const R* s=table+3*k;
    int child=int(s[0]); H p[6]; six(nodes,first+i/samples,p);
    Tri t=childOf(p,child);
    R maximum=max(t.a.p,max(t.b.p,t.c.p));
    if(maximum<=0) return;
    bool full=true;
    for(int j=0;j<6;j++) full &= p[j].p>=0;
    H h;
    if(full) {
        Tri pe={surplus(p[3],p[0],p[1]),surplus(p[4],p[1],p[2]),surplus(p[5],p[2],p[0])};
        Tri e=child==0?pe:(child==1?Tri{pe.b,pe.c,pe.a}:Tri{pe.c,pe.a,pe.b});
        h=curve(t,e,s[1],s[2]);
    } else {
        if(min(t.a.p,min(t.b.p,t.c.p))<0)
            t={weighted(t.a,maximum),weighted(t.b,maximum),weighted(t.c,maximum)};
        h=at(t,{s[1],s[2]});
    }
    if(h.w<=0 || h.p<=0) return;
    double energy=double(h.p)/(double(64*2*62*162)*samples);
    if(Tent) {
        R x=h.x/h.w-R(.5), y=h.y/h.w-R(.5);
        if(x<=-1 || y<=-1 || x>=width || y>=height) return;
        int i=int(floor(x)), j=int(floor(y));
        R dx=x-i, dy=y-j;
        for(int k=0;k<4;k++) {
            int xx=i+(k&1), yy=j+(k>>1);
            if(xx>=0 && yy>=0 && xx<width && yy<height)
                atomicAdd(image+yy*width+xx,energy*((k&1)?dx:1-dx)*((k>>1)?dy:1-dy));
        }
        return;
    }
    if(h.x<0 || h.y<0 || h.x>=width*h.w || h.y>=height*h.w) return;
    int x=int(h.x/h.w),y=int(h.y/h.w);
    if(x<width && y<height) atomicAdd(image+y*width+x,energy);
}
#define CENTROIDS(NAME,TENT) extern "C" __global__ void NAME(const H* nodes,const R* table, \
    int samples,int first,int parents,int width,int height,double* image) { \
    centroidFlux<TENT>(nodes,table,samples,first,parents,width,height,image); }
CENTROIDS(sampled,false)
CENTROIDS(tentSampled,true)
