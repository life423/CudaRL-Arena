#pragma once

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/string.hpp>
#ifdef CUDARL_FOOD
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#endif

#include <memory>

namespace godot {
class FlexibleTailLive final : public RefCounted {
    GDCLASS(FlexibleTailLive, RefCounted)
    struct Impl;
    std::unique_ptr<Impl> impl_;

protected:
    static void _bind_methods();

public:
    FlexibleTailLive();
    ~FlexibleTailLive() override;
    bool load_motor(const String& gait_path, const String& offset_path, const String& starts_path);
    bool load_autonomous(const String& gait_path, const String& motor_path, const String& chooser_path, const String& starts_path);
    Dictionary snapshot() const;
    bool step_control();
    bool request_turn(int direction);
    bool reset();
    String get_error() const;
#ifdef CUDARL_FOOD
    bool load_food(const String& gait_path, const String& motor_path, const String& chooser_path, const String& starts_path);
    int reload_chooser(const String& chooser_path);
    void set_pellets(const PackedVector3Array& positions, const PackedInt32Array& ids, const PackedFloat32Array& rest_depths);
    double pellet_rest_depth(double x_m, double z_m, double u) const;
    PackedInt32Array take_eaten();
    bool can_place_pellet(double x_m, double z_m) const;
#endif
};
} // namespace godot

