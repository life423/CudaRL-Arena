#include "split-chooser.h"
#include "rl/ppo_math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
namespace rl = cudarl::rl;
using cudarl::split::compose;
using cudarl::split::pullback;
using Scores = std::array<double, 15>;
constexpr double temperature = .5;
constexpr rl::PpoCoefficients coefficients{.20f, .01f, .50f};
constexpr Scores prior{
    -.8, -.6, -.2, -.7, -.5,
    -.3, -.4, -.5,  .0, -.9,
    -.7, -.1, -.6, -.4, -.8};
constexpr Scores corrections{
    .11, -.09, .03, -.08, .07, .04, -.02, .05,
    .06, -.10, .13, -.15, .12, -.01, .14};

void check_close(double actual, double expected, const std::string& check, double tolerance = 1e-12) {
    if (!(std::abs(actual - expected) <= tolerance))
        throw std::runtime_error(check + " expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual));
}

void test_greedy_and_mapping() {
    for (int a = 0; a < 15; ++a) {
        float parent[15]{}, zero[15]{}, joint[15]{};
        parent[a] = 1.f;
        for (bool split : {false, true}) {
            compose(split, parent, zero, joint);
            check_close(rl::sample_action(joint, 15, .5f, true), a, "zero-correction greedy");
        }
        // Each speed and turn pair must select the native speed-major action.
        float flat[15]{}, factors[8]{};
        factors[a / 5] = 1.f;
        factors[3 + a % 5] = 1.f;
        compose(true, flat, factors, joint);
        check_close(rl::sample_action(joint, 15, .5f, true), a, "speed/turn index");
    }
    // Without centering, adding two near-equal maxima can round the winner into a tie.
    float parent[15]{}, zero[8]{}, joint[15]{};
    parent[14] = 1.f;
    parent[0] = std::nextafter(1.f, 0.f);
    compose(true, parent, zero, joint);
    check_close(joint[14], 0., "centered maximum");
    check_close(rl::sample_action(joint, 15, .5f, true), 14, "one-ULP greedy margin");
}

Scores logits(bool split, const Scores& delta) {
    Scores joint{};
    compose(split, prior.data(), delta.data(), joint.data());
    for (double& x : joint) x /= temperature;
    return joint;
}

void test_distributions() {
    const auto joint = logits(false, corrections);
    for (int a = 0; a < 15; ++a)
        check_close(joint[a], (prior[a] + corrections[a]) / temperature, "joint correction");

    // Independently calculated row and column maxima of the non-additive prior.
    double speed[3]{-.2, 0., -.1}, turn[5]{-.3, -.1, -.2, 0., -.5};
    for (int i = 0; i < 3; ++i) speed[i] = (speed[i] + corrections[i]) / temperature;
    for (int j = 0; j < 5; ++j) turn[j] = (turn[j] + corrections[3 + j]) / temperature;
    double log_speed[3], log_turn[5];
    rl::log_softmax(speed, 3, log_speed);
    rl::log_softmax(turn, 5, log_turn);
    const auto split = logits(true, corrections);
    Scores log_joint{};
    rl::log_softmax(split.data(), 15, log_joint.data());
    for (int a = 0; a < 15; ++a) {
        check_close(split[a], speed[a / 5] + turn[a % 5], "factor scores");
        check_close(log_joint[a], log_speed[a / 5] + log_turn[a % 5], "product probabilities");
    }
}

void test_ppo(bool split, double ratio, double advantage) {
    constexpr int action = 11;
    constexpr double scale = .25, h = 1e-5;
    Scores logp{};
    rl::log_softmax(logits(split, corrections).data(), 15, logp.data());
    // Hold the behavior likelihood fixed across both sides of each finite difference.
    const double old_logp = logp[action] - std::log(ratio);
    const auto loss = [&](const Scores& delta, Scores* gradient) {
        const auto x = logits(split, delta);
        Scores d_joint{};
        double d_value = 0.;
        const auto terms = rl::ppo_row(x.data(), 15, action, old_logp, advantage, .2, .6,
                                       coefficients, scale, d_joint.data(), &d_value);
        if (gradient) {
            check_close(terms.clipped, std::abs(ratio - 1.) > coefficients.clip ? 1. : 0., "clip status");
            for (double& x_grad : d_joint) x_grad /= temperature;
            pullback(split, d_joint.data(), gradient->data());
        }
        return scale * (terms.pg_loss - coefficients.ent_coef * terms.entropy +
                        coefficients.vf_coef * terms.v_loss);
    };
    Scores gradient{};
    loss(corrections, &gradient);
    for (int i = 0; i < (split ? 8 : 15); ++i) {
        auto plus = corrections, minus = corrections;
        plus[i] += h;
        minus[i] -= h;
        const double numeric = (loss(plus, nullptr) - loss(minus, nullptr)) / (2 * h);
        check_close(gradient[i], numeric, std::string(split ? "split" : "joint") +
                    " PPO gradient " + std::to_string(i) + " ratio " + std::to_string(ratio), 2e-9);
    }
}
} // namespace

int main() {
    try {
        test_greedy_and_mapping();
        test_distributions();
        for (bool split : {false, true}) {
            test_ppo(split, 1.05, .7);
            test_ppo(split, 1.35, .7);  // Upper clip, only entropy contributes.
            test_ppo(split, .65, -.7);  // Lower clip, only entropy contributes.
            test_ppo(split, 1.35, -.7); // Outside the range, surrogate still active.
        }
        std::cout << "Joint and split action mapping, probabilities and PPO gradients passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
