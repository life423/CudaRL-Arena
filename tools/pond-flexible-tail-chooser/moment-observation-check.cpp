// Frozen inference over archived observations. No collection, updates or physics.
// Compile with the v9 chooser's feature definitions and include paths.
#include "habitat_config.h"
#include "nn/mlp_cpu.h"
#include "rl/flexible_tail_rate_chooser.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {
namespace cp = cudarl::checkpoint;
namespace policy = cudarl::flexible_tail::rate_chooser;
constexpr int rows = 24 * 1024, actions = policy::actions;
static_assert(policy::inputs == 65 && actions == 15 && policy::default_observation_mode == 6);
constexpr double temperature = .5;
using Scores = std::array<double,actions>;

std::vector<float> infer(const char* file, const std::vector<float>& obs) {
    cudarl::nn::CpuMlp<float> actor(policy::actor_spec());
    int mode = -1;
    actor.params() = policy::read_weights(file,&mode);
    if (mode != 6) throw std::runtime_error("Expected version 9 chooser");
    actor.forward(obs.data(),rows);
    return {actor.output(),actor.output()+rows*actions};
}

struct Choice {
    int best;
    double margin;
    Scores logp;
    explicit Choice(const float* raw) {
        best = static_cast<int>(std::max_element(raw,raw+actions)-raw);
        margin = std::numeric_limits<double>::infinity();
        double sum = 0.;
        for (int j=0;j<actions;++j) {
            if (!std::isfinite(raw[j])) throw std::runtime_error("Invalid logit");
            logp[j] = (double(raw[j])-raw[best])/temperature;
            if (j!=best) margin = std::min(margin,-logp[j]);
            sum += std::exp(logp[j]);
        }
        const auto offset = std::log(sum);
        for (auto& p:logp) p -= offset;
    }
};

struct Change {
    int flips=0, speed=0, turn=0, reproduced=0, prevented=0, redirected=0, introduced=0;
    double kl=0.;
    void add(const Choice& parent, const Choice& actual, const Choice& probe) {
        flips += parent.best!=probe.best;
        speed += parent.best/5!=probe.best/5;
        turn += parent.best%5!=probe.best%5;
        if (parent.best!=actual.best) {
            if (probe.best==actual.best) ++reproduced;
            else if (probe.best==parent.best) ++prevented;
            else ++redirected;
        } else if (probe.best!=parent.best) ++introduced;
        for (int j=0;j<actions;++j)
            kl += std::exp(parent.logp[j])*(parent.logp[j]-probe.logp[j]);
    }
    void report(std::ostream& out) const {
        out << "{\"flips\":"<<flips<<",\"speed_flips\":"<<speed<<",\"turn_flips\":"<<turn
            <<",\"reproduced\":"<<reproduced<<",\"prevented\":"<<prevented
            <<",\"redirected\":"<<redirected<<",\"introduced\":"<<introduced
            <<",\"mean_kl_parent_to_probe\":"<<kl/rows<<'}';
    }
};
}

int main(int argc,char** argv) try {
    if (argc!=7) throw std::runtime_error("Expected trace parent actual without only new-results.json");
    if (std::filesystem::exists(argv[6])) throw std::runtime_error("Output already exists");
    const auto bytes = cp::read(argv[1]);
    cp::Reader r{bytes};
    const auto obs = r.array<float>(rows*policy::inputs), gpu = r.array<float>(rows*actions);
    if (obs.size()!=rows*policy::inputs || gpu.size()!=rows*actions)
        throw std::runtime_error("Unexpected trace dimensions");
    const auto parent = infer(argv[2],obs);
    double error=0.;
    int disagree=0;
    for (int i=0;i<rows*actions;++i) {
        if (!std::isfinite(gpu[i]) || !std::isfinite(parent[i])) throw std::runtime_error("Invalid baseline");
        error=std::max(error,std::abs(parent[i]/temperature-gpu[i]));
    }
    if (error>.0001) throw std::runtime_error("CPU parent does not reproduce GPU logits");
    const auto actual = infer(argv[3],obs), without = infer(argv[4],obs), only = infer(argv[5],obs);
    Change total, fresh, carried;
    int sensitive=0;
    for (int i=0;i<rows*actions;i+=actions) {
        const Choice p(parent.data()+i), a(actual.data()+i), f(without.data()+i), m(only.data()+i);
        disagree += p.best != std::max_element(gpu.data()+i,gpu.data()+i+actions)-(gpu.data()+i);
        // A conservative near-tie diagnostic using the measured parent discrepancy.
        sensitive += std::min({p.margin,a.margin,f.margin,m.margin}) <= 2*error;
        total.add(p,a,a);
        fresh.add(p,a,f);
        carried.add(p,a,m);
    }
    std::ofstream out(argv[6]);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(15)<<"{\n  \"rows\":"<<rows<<", \"temperature\":"<<temperature
       <<",\n  \"max_parent_logit_error\":"<<error<<", \"parent_cpu_gpu_greedy_disagreements\":"<<disagree
       <<",\n  \"any_margin_within_twice_parent_error\":"<<sensitive<<",\n  \"actual\":";
    total.report(out);
    out<<",\n  \"without\":"; fresh.report(out);
    out<<",\n  \"only\":"; carried.report(out);
    out<<"\n}\n";
    out.close();
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
