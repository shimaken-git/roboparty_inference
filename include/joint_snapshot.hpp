#pragma once

#include <array>
#include <cstdint>
#include <limits>

namespace joint_snapshot {
constexpr std::size_t joint_count = 23;
constexpr uint64_t max_age_ns = 50'000'000;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

inline bool fresh(uint64_t now, uint64_t stamp) {
    return stamp != 0 && stamp <= now && now - stamp <= max_age_ns;
}

struct Motor {
    long id = 0;
    uint64_t stamp = 0;
    double raw_position = missing;
    double position = missing;
    double velocity = missing;
    double torque = missing;
    const char* status = "no_feedback";
};

struct Feedback {
    std::array<Motor, joint_count> motors; // Indexed by URDF slot, including coupled ankles.
    std::array<int, joint_count> partner; // Other actuator's URDF slot, or -1.
    bool initialized = false;
};

struct Policy {
    uint64_t stamp = 0;
    uint64_t completed_ns = 0;
    uint64_t epoch = 0;
    int model = -1;
    std::array<uint64_t, joint_count> feedback_stamps{};
    std::array<int, joint_count> input_indices{};
    std::array<float, joint_count> values{};
};

struct Target {
    uint64_t stamp = 0;
    std::array<float, joint_count> joint{};
    std::array<float, joint_count> motor{};
    const char* source = "unavailable";
};

struct Capture {
    uint64_t trigger_ns = 0;
    uint64_t wall_ns = 0;
    uint64_t feedback_read_ns = 0;
    bool running = false;
    Feedback feedback;
    Policy policy;
    Target target;
};

inline bool right_chord_edge(int r1, float horizontal_dpad, bool& was_down) {
    const bool down = r1 == 1 && horizontal_dpad < -0.5f;
    const bool rising = down && !was_down;
    was_down = down;
    return rising;
}
}
