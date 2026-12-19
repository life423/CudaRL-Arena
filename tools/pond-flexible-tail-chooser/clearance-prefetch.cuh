#pragma once

// Training collector only. Draft a request on a private copy to discover the
// positions which need the expensive local proof. No draft state, reward,
// decision or termination can enter the rollout. The real integration below
// consumes certified gaps in order and stops at the first failed substep.
namespace prefetch {
constexpr int capacity=macro_controls*tail::turn_substeps_per_control;
static_assert(capacity%32==0);
struct Query {
    cudarl::physics::V head, spine[tail::stations+1];
    double gap;
};
struct Record {
    Query* queries;
    int* count;
    CUDARL_HD double operator()(const geometry::Parameters& p, const cudarl::physics::BodyState& b,
                               const tail::Snapshot& s) const {
        const double broad=tail::submerged_gap_m(p,b,s);
        if(broad>0) return broad;
        if(*count>=capacity) return broad;
        Query& q=queries[(*count)++];
        q.head=b.position;
        for(int i=0;i<=tail::stations;++i)q.spine[i]=s.spine_m[i];
        // The scratch state has no clearance minimum to report. Do not stop
        // collecting future probes on an inconclusive broad bound.
        return INFINITY;
    }
};
struct Certified {
    const Query* queries;
    int count;
    int* next;
    CUDARL_HD static bool same(cudarl::physics::V a,cudarl::physics::V b) {
#ifdef __CUDA_ARCH__
        return __float_as_uint(a.x)==__float_as_uint(b.x) && __float_as_uint(a.y)==__float_as_uint(b.y) &&
               __float_as_uint(a.z)==__float_as_uint(b.z);
#else
        return a.x==b.x && a.y==b.y && a.z==b.z;
#endif
    }
    CUDARL_HD double operator()(const geometry::Parameters& p, const cudarl::physics::BodyState& b,
                               const tail::Snapshot& s) const {
        if(*next<count) {
            const Query& q=queries[*next];
            bool match=same(b.position,q.head);
            if(match){
                for(int i=0;i<=tail::stations;++i)match &= same(s.spine_m[i],q.spine[i]);
                if(match){ ++*next; return q.gap; }
            }
        }
        return tail::motion_wet_gap_m(p,b,s);
    }
};
__global__ void prepare(const Lane* lanes,const int* choices,const float* gait,const float* offset,
                        geometry::Parameters pond,Query* queries,int* counts,int* drafts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=worlds)return;
    counts[i]=0;
    const auto& source=lanes[i].state;
    // A missed prefetch always falls back to the original exact query.
    if(tail::submerged_gap_m(pond,source.motor.navigation.motion.body,source.pose)>.02)return;
    auto copy=source;
    if(!chooser::accept(copy,choices[i]))return;
    int n=0;
    const auto draft=chooser::advance(copy,gait,offset,pond,macro_controls,false,Record{queries+i*capacity,&n});
    if(drafts)drafts[i]+=draft.attempted_substeps;
    counts[i]=n;
}
__global__ void certify(Query* queries,const int* counts,geometry::Parameters pond) {
    const int world=blockIdx.y;
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=counts[world])return;
    auto& q=queries[world*capacity+j];
    cudarl::physics::BodyState body{};
    tail::Snapshot pose{};
    body.position=q.head;
    for(int i=0;i<=tail::stations;++i)pose.spine_m[i]=q.spine[i];
    q.gap=tail::motion_wet_gap_m(pond,body,pose);
}
} // namespace prefetch
