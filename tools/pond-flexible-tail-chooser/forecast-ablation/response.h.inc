// Diagnostic state lives in the private host-only build.
struct TrialPoint {physics::V com; float course,body;};
struct Trial {bool active=false; int model=0,action=0,pulse=0; TrialPoint points[30]{};};
inline thread_local Trial trial{};
struct TrialResponse {
    float course=0, omega=0, setpoint=0, body=0, body0=0, beat=1, low=0, high=0;
    void start(const fast::World& w,physics::V dir,float measured_rate,float heading_error,int a){
        auto forward=w.navigation.motion.body.orientation.rotate({1,0,0});forward.y=0;
        body=body0=yaw_offset_error(dir,forward);
        beat=fast::whole_beat_sample(w).period_s;
        if(!(beat>0))beat=1.f;
        omega=measured_rate;setpoint=heading_error;
        low=maneuver_room::response(a/5*5).rate_deg_s*pi/180.f;
        high=maneuver_room::response(a/5*5+4).rate_deg_s*pi/180.f;
    }
    // 16 integrations within one forecast interval. Setpoint and signed rate
    // start from the decision. Future changes only come from the assumed command.
    template<class Angle> void step(int i,bool release,const maneuver_room::Response& r,
           const maneuver_room::Release& rel,Angle nominal,float& mid,float& endpoint,float& body_angle) {
        constexpr float h=.05f;
        for(int k=0;k<16;++k){
            const float t=i*.8f+(k+1)*h;
            if(trial.model&2){
                const float follow=release?0.f:r.rate_deg_s*pi/180.f;
                const float mid_setpoint=setpoint+.5f*h*follow;
                const float error=remainderf(mid_setpoint-course-.5f*h*omega,2.f*pi);
                const float desired=physics::clamp(follow+error/rel.course_tau_s,low,high);
                const float next=desired+(omega-desired)*expf(-h/r.rate_tau_s);
                course+=.5f*h*(omega+next);
                omega=next;setpoint+=h*follow;
            }else course=nominal(t);
            if(k==7 && (trial.model&2))mid=course;
            if(trial.model&1)body+=(-expm1f(-h/beat))*remainderf(course-body,2.f*pi);
        }
        if(trial.model&2)endpoint=course;
        body_angle=(trial.model&1)?body-body0:endpoint;
    }
};
