#pragma once
// Frozen diagnostic only. No optimizer or training entry point.
#include "habitat_config.h"
#include "rl/flexible_tail_rate_chooser.h"
#include "region_credit.h"
#include "split-chooser.h"
#include "core/rng.h"
#include "rl/ppo_math.h"
#include <filesystem>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace ft=cudarl::flexible_tail;
namespace rc=ft::rate_chooser;
namespace ph=cudarl::physics;
namespace cp=cudarl::checkpoint;
namespace rl=cudarl::rl;
namespace fs=std::filesystem;
namespace sp=cudarl::split;
using World=rc::World;
constexpr int W=1024,T=24,M=15,D=65;
constexpr float gamma_=.994f,lambda_=.98f;
constexpr unsigned seed=20261124;
struct Source {int b,lane,t;};
struct Request {int action,lane;};
struct Result {
    int fault,cells,hits,ticks,slow;
    float reward,transport,visit,stall,stop,regional,tangent,travel,turn;
};
struct Observation {float x[D];int cell80,cell240;};
static_assert(sizeof(World)==4088 && rc::inputs==D && rc::actions==M);
void init(const std::vector<float>& gait,const std::vector<float>& motor,int capacity);
void reset_states(const std::vector<World>& w);
void read_states(std::vector<World>& w);
void observe(std::vector<Observation>& obs);
void advance(const std::vector<Request>& commands,std::vector<Result>& outcomes);
