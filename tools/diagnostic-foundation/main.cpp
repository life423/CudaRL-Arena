#include "physics/flexible_tail.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

namespace {
namespace tail = cudarl::flexible_tail;
namespace physics = cudarl::physics;
constexpr uint32_t schema_version = 1;
// Bump this receipt whenever the body geometry or step equations are intentionally revised.
constexpr uint64_t physics_fingerprint = 0x46544D38384E5631ull;
constexpr float step_seconds = .005f;
constexpr char magic[] = "CDFNDV1\0";

struct State {
    physics::BodyState body{};
    uint64_t steps = 0;
    double last_time = 0;
};

template<class T> void append(std::vector<uint8_t>& out, T value) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}
template<class T> bool take(const std::vector<uint8_t>& in, size_t& offset, T& value) {
    if (offset + sizeof(T) > in.size()) return false;
    std::memcpy(&value, in.data() + offset, sizeof(T)); offset += sizeof(T); return true;
}
uint64_t checksum(const uint8_t* data, size_t size) {
    uint64_t hash = 14695981039346656037ull;
    for (size_t i=0; i<size; ++i) { hash ^= data[i]; hash *= 1099511628211ull; }
    return hash;
}
std::filesystem::path save_path(const std::filesystem::path& override_root) {
    if (!override_root.empty()) return override_root / "state-v1.bin";
#ifdef _WIN32
    char* local_buffer = nullptr; size_t local_size = 0;
    char* home_buffer = nullptr; size_t home_size = 0;
    _dupenv_s(&local_buffer,&local_size,"LOCALAPPDATA");
    _dupenv_s(&home_buffer,&home_size,"USERPROFILE");
    const std::filesystem::path root = local_buffer && *local_buffer ? local_buffer :
        (home_buffer && *home_buffer ? home_buffer : ".");
    std::free(local_buffer); std::free(home_buffer);
#else
    const char* local = std::getenv("LOCALAPPDATA");
    const char* home = std::getenv("HOME");
    const std::filesystem::path root = local && *local ? local : (home && *home ? home : ".");
#endif
    return root / "CudaRL-Arena" / "diagnostic-foundation" / "state-v1.bin";
}
std::vector<uint8_t> encode(const State& s) {
    std::vector<uint8_t> out;
    out.insert(out.end(), magic, magic + sizeof(magic));
    append(out, schema_version); append(out, physics_fingerprint); append(out, s.steps); append(out, s.last_time);
    append(out, s.body.position.x); append(out, s.body.position.y); append(out, s.body.position.z);
    append(out, s.body.orientation.x); append(out, s.body.orientation.y); append(out, s.body.orientation.z); append(out, s.body.orientation.w);
    for (float v : s.body.angle) append(out, v);
    for (float v : s.body.velocity) append(out, v);
    append(out, s.body.work); append(out, s.body.travel);
    append(out, checksum(out.data(), out.size()));
    return out;
}
bool decode(const std::vector<uint8_t>& in, State& candidate, std::string& error) {
    constexpr size_t payload_size = sizeof(magic) + sizeof(uint32_t) + sizeof(uint64_t)*3 + sizeof(float)*(3+4+4+physics::dofs+2) + sizeof(uint64_t);
    if (in.size() != payload_size) { error = "State file has the wrong length."; return false; }
    const uint64_t stored_hash = checksum(in.data(), in.size()-sizeof(uint64_t));
    size_t offset = 0;
    if (!std::equal(magic, magic+sizeof(magic), in.begin())) { error = "State file magic is invalid."; return false; }
    offset += sizeof(magic);
    uint32_t version = 0; uint64_t fingerprint = 0;
    if (!take(in,offset,version) || !take(in,offset,fingerprint) || !take(in,offset,candidate.steps) || !take(in,offset,candidate.last_time)) { error = "State header is truncated."; return false; }
    if (version != schema_version) { error = "Unsupported state version."; return false; }
    if (fingerprint != physics_fingerprint) { error = "State physics fingerprint does not match."; return false; }
    auto& b = candidate.body;
    if (!take(in,offset,b.position.x)||!take(in,offset,b.position.y)||!take(in,offset,b.position.z)||
        !take(in,offset,b.orientation.x)||!take(in,offset,b.orientation.y)||!take(in,offset,b.orientation.z)||!take(in,offset,b.orientation.w)) { error = "State pose is truncated."; return false; }
    for (float& v : b.angle) if (!take(in,offset,v)) { error = "State joints are truncated."; return false; }
    for (float& v : b.velocity) if (!take(in,offset,v)) { error = "State velocities are truncated."; return false; }
    if (!take(in,offset,b.work)||!take(in,offset,b.travel)) { error = "State totals are truncated."; return false; }
    uint64_t ignored = 0;
    if (!take(in,offset,ignored) || ignored != stored_hash) { error = "State checksum is invalid."; return false; }
    if (!physics::finite_body(b) || !std::isfinite(candidate.last_time) || candidate.last_time < 0 ||
        std::fabs(candidate.last_time-double(candidate.steps)*step_seconds) > 1e-9) { error = "State contains invalid physical values."; return false; }
    for (float angle : b.angle) if (std::fabs(angle) > physics::limit) { error = "State exceeds a joint limit."; return false; }
    return true;
}
void print(const State& s, const tail::StepInfo* info=nullptr) {
    const auto pose = tail::snapshot(s.body);
    std::cout << std::fixed << std::setprecision(9)
      << "step=" << s.steps << " time_s=" << s.last_time
      << " position_model=" << s.body.position.x << ',' << s.body.position.y << ',' << s.body.position.z
      << " com_m=" << pose.com_m.x << ',' << pose.com_m.y << ',' << pose.com_m.z
      << " com_velocity_m_s=" << pose.com_velocity_m_s.x << ',' << pose.com_velocity_m_s.y << ',' << pose.com_velocity_m_s.z
      << " tilt_deg=" << pose.tilt_deg << " joints_rad=";
    for (float v : s.body.angle) std::cout << v << ',';
    std::cout << " rates_rad_s=";
    for (int i=6;i<10;++i) std::cout << s.body.velocity[i] << ',';
    std::cout << " work_J=" << s.body.work << " travel_model=" << s.body.travel;
    if (info) std::cout << " root_torque_Nm=" << info->torque_Nm[0] << ',' << info->torque_Nm[1] << " step_status=ok";
    std::cout << '\n';
    std::cout << "spine_m=";
    for (int i=0;i<=tail::stations;++i) std::cout << pose.spine_m[i].x << ',' << pose.spine_m[i].y << ',' << pose.spine_m[i].z << (i==tail::stations?'\n':';');
}
bool save(const State& state, const std::filesystem::path& directory, std::string& error) {
    try {
        const auto path=save_path(directory); std::filesystem::create_directories(path.parent_path());
        const auto temp=path.string()+".tmp"; const auto bytes=encode(state);
        { std::ofstream out(temp,std::ios::binary|std::ios::trunc); out.write(reinterpret_cast<const char*>(bytes.data()),static_cast<std::streamsize>(bytes.size())); out.flush(); if(!out){error="Could not write temporary state file.";return false;} }
#ifdef _WIN32
        if(!MoveFileExW(std::filesystem::path(temp).c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)) {
            std::filesystem::remove(temp);error="Could not atomically replace diagnostic state.";return false;
        }
#else
        std::error_code ec; std::filesystem::rename(temp,path,ec);
        if(ec){std::filesystem::remove(temp);error="Could not atomically replace diagnostic state: "+ec.message();return false;}
#endif
        return true;
    } catch(const std::exception& e){error=e.what();return false;}
}
bool load(State& state, const std::filesystem::path& directory, std::string& error) {
    try {
        std::ifstream in(save_path(directory),std::ios::binary); if(!in){error="No diagnostic state file exists.";return false;}
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),{}); State candidate;
        if(!decode(bytes,candidate,error))return false; state=candidate; return true;
    } catch(const std::exception& e){error=e.what();return false;}
}
}

int main(int argc, char** argv) {
    std::filesystem::path state_directory;
    for(int i=1;i<argc;++i) {
        if(std::string(argv[i])=="--state-dir"&&i+1<argc) state_directory=argv[++i];
        else {std::cerr<<"Usage: diagnostic_foundation [--state-dir DIRECTORY]\n";return 2;}
    }
    State state; print(state);
    std::cout << "Commands: hold | yaw <radians> | pitch <radians> | reset | save | load | quit\n";
    std::string line;
    while(std::cout << "> " && std::getline(std::cin,line)) {
        if(line=="quit") break;
        if(line=="reset") { state=State{}; print(state); continue; }
        if(line=="save") {std::string error;if(save(state,state_directory,error))std::cout<<"Saved "<<save_path(state_directory).string()<<'\n';else std::cout<<"Save rejected: "<<error<<'\n';continue;}
        if(line=="load") {std::string error;if(load(state,state_directory,error))print(state);else std::cout<<"Load rejected: "<<error<<'\n';continue;}
        std::array<float,2> target{}; bool powered=false,valid=(line=="hold");
        if(line.rfind("yaw ",0)==0||line.rfind("pitch ",0)==0) {
            const bool yaw=line.rfind("yaw ",0)==0; const std::string value=line.substr(yaw?4:6);
            try { size_t used=0; const float angle=std::stof(value,&used); valid=used==value.size()&&std::isfinite(angle)&&std::fabs(angle)<=physics::limit; if(valid){target[yaw?0:1]=angle;powered=true;} } catch(...) {valid=false;}
        }
        if(!valid){std::cout<<"Rejected: use hold, yaw/pitch with a finite target in [-1,1], reset, save, load, or quit. No step taken.\n";continue;}
        tail::StepInfo info{}; const bool ok=tail::step(state.body,powered?target.data():nullptr,step_seconds,info);
        if(!ok){std::cout<<"Native physical step rejected; state was not committed.\n";continue;}
        ++state.steps; state.last_time=double(state.steps)*step_seconds; print(state,&info);
    }
}
