#include "rl/flexible_tail_rate_chooser.h"
#include "rl/flexible_tail_maneuver_room.h"
#include "habitat_config.h"
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
namespace tail = cudarl::flexible_tail;
namespace room = tail::maneuver_room;
namespace chooser = tail::rate_chooser;
namespace ck = cudarl::checkpoint;

void require(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
void check(cudaError_t result) { if (result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result)); }
__global__ void sensor(const tail::fast::World* world,room::Forecast* result,cudarl::pond_geometry_v1::Parameters pond) {
    *result=room::forecast(*world,pond);
}

struct Truth {float minimum=FLT_MAX; bool failure=false;};
Truth observed(const fs::path& file) {
    std::ifstream stream(file);
    std::string line;
    require(bool(std::getline(stream,line)),"Missing reference movement");
    Truth out;
    float last=-1.f;
    while (std::getline(stream,line)) {
        std::istringstream fields(line);
        std::vector<std::string> values;
        std::string field;
        while(std::getline(fields,field,','))values.push_back(field);
        require(values.size()==16,"Invalid trace schema");
        const float t=std::stof(values[1]);
        if(t>24.0001f)break;
        last=t;
        out.minimum=fminf(out.minimum,std::stof(values[12]));
        if(std::stoi(values[15])==2)out.failure=true;
        else require(std::stoi(values[15])==0,"Unexpected native fault");
    }
    require(out.failure||last>=23.999f,"Incomplete trajectory");
    return out;
}
int run(int argc,char**argv) {
    require(argc==3,"Usage: maneuver_sensor_check ARCHIVED_DATA NEW_OUTPUT");
    require(fs::create_directories(argv[2]),"Output must be fresh");
    const fs::path root=argv[1],out=argv[2];
    std::ofstream table(out/"approaches.csv");
    table<<"start,speed,heading,horizon,rate,predicted_gap_mm,reference_gap_mm,censored_native_stop,predicted_safe\n";
    tail::fast::World* device_world;room::Forecast* device_result;
    check(cudaMalloc(&device_world,sizeof(*device_world)));check(cudaMalloc(&device_result,sizeof(*device_result)));
    float worst_parity=0;
    int pairs=0,true_clear=0,true_fault=0,pred_clear=0,pred_fault=0;
    double absolute_mm=0.;
    for(int speed=0;speed<3;++speed)for(int heading:{0,45})for(int horizon:{12,20,24}) {
        const std::string name="start9-speed"+std::to_string(speed)+"-heading"+std::to_string(heading)+"-h"+std::to_string(horizon);
        const auto bytes=ck::read((root/"captures"/(name+".bin")).string());
        ck::Reader reader{bytes};
        require(reader.value<uint32_t>()==1,"Invalid capture version");
        const auto w=reader.value<chooser::World>();reader.finish();
        const auto host=room::forecast(w.motor,larger_pond);
        require(host.valid,"Captured beat feedback invalid");
        check(cudaMemcpy(device_world,&w.motor,sizeof(*device_world),cudaMemcpyHostToDevice));
        sensor<<<1,1>>>(device_world,device_result,larger_pond);
        room::Forecast gpu{};
        check(cudaMemcpy(&gpu,device_result,sizeof(gpu),cudaMemcpyDeviceToHost));
        require(gpu.valid,"CUDA observation invalid");
        for(int a=0;a<15;++a) {
            require(std::isfinite(gpu.minimum_gap_m[a])&&std::isfinite(host.minimum_gap_m[a]),"Nonfinite observation");
            worst_parity=fmaxf(worst_parity,fabsf(host.minimum_gap_m[a]-gpu.minimum_gap_m[a]));
            require(std::isfinite(gpu.optimistic_gap_m[a])&&gpu.optimistic_gap_m[a]>=gpu.minimum_gap_m[a],"Invalid forecast uncertainty");
            worst_parity=fmaxf(worst_parity,fabsf(host.optimistic_gap_m[a]-gpu.optimistic_gap_m[a]));
        }
        for(int rate:{-8,-4,0,4,8}) {
            const auto t=observed(root/"traces"/(name+"-rate"+std::to_string(rate)+".csv"));
            const float prediction=host.minimum_gap_m[speed*5+(rate+8)/4], actual=t.minimum;
            if(t.failure){++true_fault;pred_fault+=prediction<=0.f;}
            else{++true_clear;pred_clear+=prediction>0.f;absolute_mm+=1000.*fabsf(prediction-actual);}
            ++pairs;
            table<<std::setprecision(9)<<9<<','<<speed<<','<<heading<<','<<horizon<<','<<rate<<','<<1000*prediction<<',';
            if(!t.failure)table<<1000*actual;
            table<<','<<t.failure<<','<<(prediction>0.f)<<'\n';
        }
    }
    check(cudaFree(device_world)); check(cudaFree(device_result));
    tail::fast::World no_history{};
    require(!room::forecast(no_history,larger_pond).valid,"Missing motion must remain unknown");
    room::Forecast before{},after{};before.valid=after.valid=true;
    for(int i=0;i<15;i++)before.optimistic_gap_m[i]=after.optimistic_gap_m[i]=before.minimum_gap_m[i]=after.minimum_gap_m[i]=.001f;
    after.minimum_gap_m[0]=after.optimistic_gap_m[0]=-.001f;
    require(room::recovery_cost(before,after,7)==0.f&&room::recovery_cost(before,after,0)>0.f&&
            room::recovery_cost(after,after,0)==0.f,"Unsafe loss, safe tangent or static proximity reward differs");
    after.optimistic_gap_m[0]=.0001f;
    require(room::recovery_cost(before,after,0)==0.f,"Uncertain marginal forecast must not charge");
    const double mean=absolute_mm/true_clear;
    const bool pass=pairs==90&&true_clear&&true_fault&&pred_clear>=.75*true_clear&&pred_fault>=.75*true_fault&&mean<=12.&&worst_parity<=1.e-5f;
    std::ofstream summary(out/"summary.json");
    summary<<std::boolalpha<<"{\"pass\":"<<pass<<",\"pairs\":"<<pairs<<",\"actual_safe\":"<<true_clear<<",\"recognized_safe\":"<<pred_clear
      <<",\"actual_stop\":"<<true_fault<<",\"recognized_stop\":"<<pred_fault<<",\"safe_gap_mae_mm\":"<<mean
      <<",\"cpu_cuda_max_error_m\":"<<worst_parity<<",\"tested_forecasts_cpu_cuda\":270,\"physics_substeps\":0,\"optimizer_updates\":0}\n";
    std::cout<<pairs<<" pairs, "<<pred_clear<<'/'<<true_clear<<" clear, "<<pred_fault<<'/'<<true_fault<<" stop, MAE "<<mean<<" mm, parity "<<worst_parity<<" m\n";
    return pass?0:2;
}
int main(int argc,char**argv) {try{return run(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

