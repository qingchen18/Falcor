// Receiver-chart location (x,z) and incident path weight. Negative weight is a miss.
struct Point { float x, z, w; };
struct Pair { float x, z; };
struct Patch { Point corner[3]; Pair bend[3]; Point correction; int moments; };
static_assert(sizeof(Patch) == 19 * sizeof(float), "Python/CUDA patch stride differs");

__device__ inline Point add(Point a, Point b) { return {a.x+b.x, a.z+b.z, a.w+b.w}; }
__device__ inline Point scale(Point a, float s) { return {a.x*s, a.z*s, a.w*s}; }
__device__ inline float cross(Pair a, Pair b) { return a.x*b.z-a.z*b.x; }
__device__ inline float length2(Pair d) { return d.x*d.x+d.z*d.z; }
__device__ inline Pair delta(Point a, Point b) { return {a.x-b.x, a.z-b.z}; }

__device__ inline void gather(const Point* grid, int stride, int row, int col, int step, int side, Point* p) {
    int origin = 2*((row+side*step)*stride+col+side*step);
    int d = (1-2*side)*step;
    int offsets[6] = {0, 2*stride, 2, stride, stride+1, 1};
    for (int k=0; k<6; ++k) p[k] = grid[origin+d*offsets[k]];
}

__device__ inline int vertex(int child, int k) {
    const int ids[12] = {0,3,5, 1,4,3, 2,5,4, 3,4,5};
    return ids[3*child+k];
}

__device__ inline Point powerMoment(Point p) {
    float w = fmaxf(p.w,0);
    return {p.x*w,p.z*w,w};
}

__device__ inline Point evaluate(const Patch& patch, float b, float c) {
    float a = 1-b-c, h = 3*fminf(a,fminf(b,c));
    Point v = add(add(scale(patch.corner[0],a),scale(patch.corner[1],b)),scale(patch.corner[2],c));
    v = add(v,scale(patch.correction,h));
    v.w = fmaxf(v.w,0);
    if (patch.moments) {
        if (v.w>0) { v.x/=v.w; v.z/=v.w; }
    } else {
        v.x += 4*(a*b*patch.bend[0].x + b*c*patch.bend[1].x + c*a*patch.bend[2].x);
        v.z += 4*(a*b*patch.bend[0].z + b*c*patch.bend[1].z + c*a*patch.bend[2].z);
    }
    return v;
}

__device__ inline Patch model(const Point* p, int child, Point center) {
    // A center with weight -2 means no extra ray. A traced miss (-1) is data.
    bool extra = center.w != -2;
    bool all = true, complete = !extra || center.w>=0;
    for (int i=0;i<6;++i) all &= p[i].w>=0;
    for (int k=0;k<3;++k) complete &= p[vertex(child,k)].w>=0;
    Patch patch = {};
    patch.moments = !complete;
    for (int k=0;k<3;++k) {
        Point v = p[vertex(child,k)];
        patch.corner[k] = complete?v:powerMoment(v);
        if (all && complete) {
            int edge = ((child<3?child:2)+k)%3;
            Point mid = scale(add(p[edge],p[(edge+1)%3]),.5f);
            Pair d = delta(p[3+edge],mid);
            patch.bend[k] = {.25f*d.x,.25f*d.z};
        }
    }
    if (extra) {
        Point old = evaluate(patch,1.f/3,1.f/3);
        if (!complete) {
            // In moment coordinates the weighted centroid is linear.
            old = scale(add(add(patch.corner[0],patch.corner[1]),patch.corner[2]),1.f/3);
            center = powerMoment(center);
        }
        patch.correction = add(center,scale(old,-1));
    }
    return patch;
}

__device__ inline Point atParent(const Point* p, float b, float c) {
    float a=1-b-c;
    if (a>=.5f) return evaluate(model(p,0,{0,0,-2}),2*b,2*c);
    if (b>=.5f) return evaluate(model(p,1,{0,0,-2}),2*c,2*a);
    if (c>=.5f) return evaluate(model(p,2,{0,0,-2}),2*a,2*b);
    return evaluate(model(p,3,{0,0,-2}),1-2*a,1-2*b);
}

struct Cell { int light, row, col, side, child, rows, cols, offset, stride; };
__device__ inline Cell locate(int id, int rows, int cols) {
    int tri = id/4, perLight=2*rows*cols, light=tri/perLight, tid=tri%perLight;
    if ((light/8+light%8)%2) { int r=rows; rows=cols; cols=r; }
    return {light,tid/2/cols,tid/2%cols,tid%2,id%4,rows,cols,
            light*(2*rows+1)*(2*cols+1),2*cols+1};
}

__device__ inline float discrepancy(Point fine, Point other, const Point* p, int child) {
    // Barycentric displacement estimates the fraction of a unit source footprint moved.
    Point a=p[vertex(child,0)], b=p[vertex(child,1)], c=p[vertex(child,2)];
    Pair d=delta(fine,other), u=delta(b,a), v=delta(c,a);
    float span=0;
    Point vertices[3]={a,b,c};
    for (int k=0;k<3;++k) {
        Point first=vertices[k], next=vertices[(k+1)%3];
        if (first.w>=0 && next.w>=0) span=fmaxf(span,length2(delta(next,first)));
    }
    float det=fabsf(cross(u,v)), fraction;
    if (a.w>=0 && b.w>=0 && c.w>=0 && det>1e-7f*span) {
        float db=cross(d,v)/det, dc=cross(u,d)/det;
        fraction=fminf(1,.5f*(fabsf(db)+fabsf(dc)+fabsf(db+dc)));
    } else {
        // A line/point footprint can move transverse to its support by its entire mass.
        Pair edge={0,0};
        for (int k=0;k<3;++k) {
            Point first=vertices[k], next=vertices[(k+1)%3];
            Pair candidate=delta(next,first);
            if (first.w>=0 && next.w>=0 && length2(candidate)>=length2(edge)) edge=candidate;
        }
        fraction=(span<=0 || fabsf(cross(d,edge))>1e-6f*span)
                 ? float(length2(d)>0) : fminf(1,sqrtf(length2(d)/span));
    }
    float w=fmaxf(fine.w,0), q=fmaxf(other.w,0);
    return fabsf(w-q)+fminf(w,q)*fraction;
}

__device__ inline unsigned int mix(unsigned int i) {
    i^=i>>16; i*=0x7feb352du; i^=i>>15; i*=0x846ca68bu; return i^(i>>16);
}

extern "C" __global__ void pilotKeys(const Point* nodes, const Point* truth, const unsigned int* ids,
                                     int count, int rows, int cols, unsigned int seed, unsigned long long* keys) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    Cell cell=locate(ids[i],rows,cols);
    Point p[6];
    gather(nodes+cell.offset,cell.stride,cell.row,cell.col,1,cell.side,p);
    Point predicted=evaluate(model(p,cell.child,{0,0,-2}),1.f/3,1.f/3);
    float loss=discrepancy(predicted,truth[i],p,cell.child);
    keys[i]=(static_cast<unsigned long long>(__float_as_uint(loss))<<32) | mix(i^seed);
}

extern "C" __global__ void priorities(const Point* grid, const Point* audit, int rows, int cols,
                                      int mode, unsigned int seed, unsigned long long* keys) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=64*8*rows*cols) return;
    Cell cell=locate(id,rows,cols);
    float score=0;
    if (mode) {
        const Point* g=grid+cell.offset;
        Point p[6];
        gather(g,cell.stride,cell.row,cell.col,1,cell.side,p);
        if (mode==1) {
            int n=0,m=0;
            for (int i=0;i<6;++i) n+=p[i].w>=0;
            for (int k=0;k<3;++k) m+=p[vertex(cell.child,k)].w>=0;
            score=2*int(m>0 && m<3)+int(n>0 && n<6);
        } else {
            Point fine=evaluate(model(p,cell.child,{0,0,-2}),1.f/3,1.f/3), other;
            if (mode==3) other=audit[id];  // Deliberately separate offline diagnostic.
            else {
                int row=min((cell.row/2)*2,cell.rows-2), col=min((cell.col/2)*2,cell.cols-2);
                float b=(cell.child==1?4.f:cell.child==3?2.f:1.f)/6;
                float c=(cell.child==2?4.f:cell.child==3?2.f:1.f)/6;
                b=.5f*(cell.row-row+(cell.side?1-b:b));
                c=.5f*(cell.col-col+(cell.side?1-c:c));
                int upper=b+c>1;
                Point coarse[6];
                gather(g,cell.stride,row,col,2,upper,coarse);
                other=atParent(coarse,upper?1-b:b,upper?1-c:c);
            }
            score=discrepancy(fine,other,p,cell.child);
        }
    }
    keys[id]=(static_cast<unsigned long long>(__float_as_uint(score))<<32) | mix(id^seed);
}

extern "C" __global__ void boundaryLabels(const Point* nodes, int rows, int cols, unsigned char* labels) {
    int tri=blockIdx.x*blockDim.x+threadIdx.x;
    if (tri>=64*2*rows*cols) return;
    Cell cell=locate(4*tri,rows,cols);
    Point p[6];
    gather(nodes+cell.offset,cell.stride,cell.row,cell.col,1,cell.side,p);
    int hits=0;
    for (int i=0;i<6;i++) hits+=p[i].w>=0;
    for (int child=0;child<4;child++) {
        int count=0;
        for (int i=0;i<3;i++) count+=p[vertex(child,i)].w>=0;
        labels[4*tri+child]=2*(count>0 && count<3)+(hits>0 && hits<6);
    }
}

// The boundary control has only three priority classes. Walk its precomputed tie order,
// scan counts of each class per 256-item tile, then emit precisely the same global top-k per light.
template<bool Emit>
__device__ void boundaryTile(const unsigned char* labels, const unsigned int* tieOrder, int items,
                             int quota, int2* counts, const int2* prefix, unsigned int* selected) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int local=blockIdx.x*256+threadIdx.x, light=blockIdx.y;
    unsigned int id=local<items?tieOrder[light*items+local]:0;
    int c=local<items?labels[id]:-1;
    unsigned int one=__ballot_sync(0xffffffff,c==1), three=__ballot_sync(0xffffffff,c==3);
    __shared__ int2 hist[8];
    if (lane==0) hist[warp]=make_int2(__popc(one),__popc(three));
    __syncthreads();
    int tile=light*gridDim.x+blockIdx.x;
    if (!Emit) {
        if (threadIdx.x==0) {
            int2 total={0,0};
            for (int w=0;w<8;w++) { total.x+=hist[w].x; total.y+=hist[w].y; }
            counts[tile]=total;
        }
        return;
    }
    if (c<0) return;
    int2 before=blockIdx.x?prefix[tile-1]:make_int2(0,0);
    int2 all=prefix[(light+1)*gridDim.x-1];
    for (int w=0;w<warp;w++) { before.x+=hist[w].x; before.y+=hist[w].y; }
    unsigned int lower=(1u<<lane)-1u;
    before.x+=__popc(one&lower);
    before.y+=__popc(three&lower);
    int rank=c==3?before.y:(c==1?all.y+before.x:all.y+all.x+local-before.x-before.y);
    if (rank<quota) selected[light*quota+rank]=id;
}

extern "C" __global__ void boundaryCounts(const unsigned char* labels, const unsigned int* order,
                                          int items, int2* counts) {
    boundaryTile<false>(labels,order,items,0,counts,nullptr,nullptr);
}

extern "C" __global__ void boundaryScatter(const unsigned char* labels, const unsigned int* order, int items,
                                           int quota, const int2* prefix, unsigned int* selected) {
    boundaryTile<true>(labels,order,items,quota,nullptr,prefix,selected);
}

extern "C" __global__ void prepare(const Point* nodes, const Point* centers, int refined,
                                   int rows, int cols, Patch* patches) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=64*8*rows*cols) return;
    Cell cell=locate(id,rows,cols);
    Point p[6];
    gather(nodes+cell.offset,cell.stride,cell.row,cell.col,1,cell.side,p);
    patches[id]=model(p,cell.child,refined?centers[id]:Point{0,0,-2});
}

__device__ inline Pair project(Point p, const float* matrices) {
    const float* m=matrices+(p.x<0?0:9);
    float w=m[6]*p.x+m[7]*p.z+m[8];
    if (w<=0) return {-1,-1};
    return {(m[0]*p.x+m[1]*p.z+m[2])/w,(m[3]*p.x+m[4]*p.z+m[5])/w};
}

extern "C" __global__ void film(const Patch* patches, int first, const Pair* uv, int samples,
                                int total, const float* matrices, int width, int height, double* image) {
    const Patch& patch=patches[first+blockIdx.x];
    if (patch.corner[0].w<=0 && patch.corner[1].w<=0 && patch.corner[2].w<=0 && patch.correction.w<=0) return;
    double mass=1./(double(total)*samples);
    for (int j=threadIdx.x;j<samples;j+=blockDim.x) {
        Point p=evaluate(patch,uv[j].x,uv[j].z);
        Pair hit=project(p,matrices);
        if (p.w>0 && hit.x>=0 && hit.x<width && hit.z>=0 && hit.z<height)
            atomicAdd(image+int(hit.z)*width+int(hit.x),p.w*mass);
    }
}

extern "C" __global__ void probe(const Point* nodes, const Patch* patches, const Point* truth,
                                 const Pair* uv, const float* matrices, const unsigned char* visible, int rows, int cols,
                                 int count, int every, float* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    // One independently jittered location per audited child, always the same across policies.
    int id=i*every;
    Cell cell=locate(id,rows,cols);
    Point p[6];
    gather(nodes+cell.offset,cell.stride,cell.row,cell.col,1,cell.side,p);
    Point predicted=evaluate(patches[id],uv[i].x,uv[i].z), exact=truth[i];
    Pair a=project(predicted,matrices), b=project(exact,matrices);
    bool live=exact.w>0 && b.x>=0 && b.x<1920 && b.z>=0 && b.z<1080;
    if (live && visible) live=visible[int(b.z)*1920+int(b.x)]!=0;
    bool both=live && predicted.w>0 && !(a.x==-1 && a.z==-1);
    float* row=output+4*i;
    row[0]=discrepancy(predicted,exact,p,cell.child);
    row[1]=both?hypotf(a.x-b.x,a.z-b.z):-1;
    row[2]=live?exact.w:0;
    row[3]=float((predicted.w>0)!=(exact.w>0));
}
