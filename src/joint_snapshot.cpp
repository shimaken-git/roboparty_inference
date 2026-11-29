#include "inference_node.hpp"

#include <filesystem>
#include <iomanip>
#include <locale>
#include <unistd.h>

namespace {
constexpr const char* joint_names[] = {
    "left_thigh_pitch_joint", "left_thigh_roll_joint", "left_thigh_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_thigh_pitch_joint", "right_thigh_roll_joint", "right_thigh_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "torso_joint",
    "left_arm_pitch_joint", "left_arm_roll_joint", "left_arm_yaw_joint",
    "left_elbow_pitch_joint", "left_elbow_yaw_joint",
    "right_arm_pitch_joint", "right_arm_roll_joint", "right_arm_yaw_joint",
    "right_elbow_pitch_joint", "right_elbow_yaw_joint"
};
static_assert(std::size(joint_names) == joint_snapshot::joint_count);

struct JointFeedback {
    double position = joint_snapshot::missing;
    double velocity = joint_snapshot::missing;
    double torque = joint_snapshot::missing;
    const char* status = "unavailable";
};

const char* motor_status(const joint_snapshot::Capture& capture, size_t joint) {
    const auto& motor = capture.feedback.motors[joint];
    if (motor.stamp == 0) {
        return motor.status;
    }
    if (!joint_snapshot::fresh(capture.feedback_read_ns, motor.stamp)) {
        return "stale";
    }
    if (!std::isfinite(motor.raw_position) || !std::isfinite(motor.position)) {
        return "nonfinite_position";
    }
    return "ok";
}

auto convert_feedback(const joint_snapshot::Capture& capture) {
    std::array<JointFeedback, joint_snapshot::joint_count> joints;
    Decouple fk; // Independent of the control thread's solver state.
    for (size_t i = 0; i < joints.size(); ++i) {
        const auto& motor = capture.feedback.motors[i];
        const auto status = motor_status(capture, i);
        const int partner = capture.feedback.partner[i];
        if (partner < 0) {
            joints[i].status = status;
            if (std::string_view(status) == "ok") {
                joints[i] = {motor.position, motor.velocity, motor.torque, status};
            }
            continue;
        }
        if (i > static_cast<size_t>(partner)) {
            continue;
        }
        if (std::string_view(status) != "ok" ||
            std::string_view(motor_status(capture, partner)) != "ok") {
            joints[i].status = joints[partner].status = "coupled_feedback_unavailable";
            continue;
        }
        const auto& other = capture.feedback.motors[partner];
        const bool left = i == 4;
        const Eigen::Vector2d motor_angles(motor.position, other.position);
        const auto result = fk.forward_kinematics(motor_angles, left, true);
        if (result.count < 0 || result.Jac.size() != 2 ||
            !result.ankle_joint_ori.allFinite() ||
            !result.Jac[0].allFinite() || !result.Jac[1].allFinite()) {
            joints[i].status = joints[partner].status = "fk_failed";
            continue;
        }
        const auto inverse = fk.inverse_kinematics(
            result.ankle_joint_ori[1], result.ankle_joint_ori[0], left);
        if (inverse.r_rod.size() != 2 || !((inverse.THETA - motor_angles).norm() <= 1e-3)) {
            joints[i].status = joints[partner].status = "fk_failed";
            continue;
        }
        const Eigen::Vector2d velocity = result.Jac[0] * Eigen::Vector2d(motor.velocity, other.velocity);
        const Eigen::Vector2d torque = result.Jac[1].transpose() * Eigen::Vector2d(motor.torque, other.torque);
        joints[i] = {result.ankle_joint_ori[0], velocity[0], torque[0], "ok"};
        joints[partner] = {result.ankle_joint_ori[1], velocity[1], torque[1], "ok"};
    }
    for (auto& joint : joints) {
        if (std::string_view(joint.status) == "ok" &&
            (!std::isfinite(joint.velocity) || !std::isfinite(joint.torque))) {
            joint.status = "partial_nonfinite";
        }
    }
    return joints;
}

void field(std::ostream& out, double value) {
    out << ',';
    if (std::isfinite(value)) {
        out << value;
    }
}

const char* policy_status(const joint_snapshot::Capture& capture, size_t joint) {
    const auto& policy = capture.policy;
    if (!capture.running) return "inference_disabled";
    if (!capture.feedback.initialized) return "not_initialized";
    if (!policy.stamp) return "no_completed_inference";
    if (!joint_snapshot::fresh(capture.trigger_ns, policy.stamp)) return "stale_inference";
    if (policy.input_indices[joint] < 0) return "no_dof_pos";
    if (!std::isfinite(policy.values[joint])) return "nonfinite";
    if (!joint_snapshot::fresh(capture.trigger_ns, policy.feedback_stamps[joint])) {
        return "feedback_stale_or_missing";
    }
    return "ok";
}
}

void InferenceNode::publish_snapshot_policy(const PolicyRuntime& policy, uint64_t stamp,
                                            uint64_t completed_ns, uint64_t epoch) {
    if (joint_num_ != joint_snapshot::joint_count) {
        return;
    }
    std::unique_lock lock(snapshot_policy_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
        return;
    }
    auto& sample = snapshot_policy_;
    sample.input_indices.fill(-1);
    sample.stamp = stamp;
    sample.completed_ns = completed_ns;
    sample.epoch = epoch;
    sample.model = active_policy_idx_;

    auto record = [&](int offset, const auto& stamps) {
        for (int i = 0; i < joint_num_; ++i) {
            const auto joint = usd2urdf_[i];
            sample.input_indices[joint] = offset + i;
            sample.values[joint] = policy.ctx->input_buffer[offset + i];
        }
        sample.feedback_stamps = stamps;
    };
    // Prefer the latest frame of the main input over an extra input field.
    int frame_offset = 0;
    for (const auto& spec : policy.obs_layout) {
        if (spec.name == "dof_pos") {
            const int offset = policy.stack_order == ObsStackOrder::FrameMajor
                ? (policy.frame_stack - 1) * policy.obs_num + frame_offset
                : frame_offset * policy.frame_stack + (policy.frame_stack - 1) * spec.size;
            record(offset, snapshot_main_dof_stamps_);
            return;
        }
        frame_offset += spec.size;
    }
    int extra_offset = policy.frame_stack * policy.obs_num;
    for (const auto& spec : policy.extra_obs_layout) {
        if (spec.name == "dof_pos") {
            record(extra_offset, snapshot_dof_stamps_);
            return;
        }
        extra_offset += spec.size;
    }
}

void InferenceNode::capture_joint_snapshot() {
    joint_snapshot::Capture capture;
    capture.trigger_ns = monotonic_ns();
    capture.wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    capture.running = is_running_.load();
    capture.feedback = robot_->read_snapshot_feedback();
    capture.feedback_read_ns = monotonic_ns();
    {
        std::unique_lock lock(snapshot_policy_mutex_, std::try_to_lock);
        if (lock.owns_lock() && snapshot_policy_.epoch == snapshot_policy_epoch_.load() &&
            snapshot_policy_.completed_ns <= capture.trigger_ns) {
            capture.policy = snapshot_policy_;
        }
    }
    capture.target = robot_->read_snapshot_target();
    if (capture.target.stamp > capture.trigger_ns) {
        capture.target = {};
    }

    std::scoped_lock lock(snapshot_queue_mutex_);
    if (snapshot_queue_.size() >= 32) {
        RCLCPP_ERROR(get_logger(), "Joint snapshot queue full, capture %lu dropped",
                     static_cast<unsigned long>(capture.trigger_ns));
        return;
    }
    snapshot_queue_.push(std::move(capture));
    snapshot_queue_cv_.notify_one();
}

void InferenceNode::write_joint_snapshots() {
    const sched_param params{};
    const int scheduling_error = pthread_setschedparam(pthread_self(), SCHED_OTHER, &params);
    if (scheduling_error) {
        RCLCPP_ERROR(get_logger(), "Joint snapshot writer could not enter SCHED_OTHER (%d)", scheduling_error);
        return;
    }

    while (true) {
        joint_snapshot::Capture capture;
        {
            std::unique_lock lock(snapshot_queue_mutex_);
            snapshot_queue_cv_.wait(lock, [this] { return snapshot_writer_stop_ || !snapshot_queue_.empty(); });
            if (snapshot_queue_.empty()) {
                return;
            }
            capture = std::move(snapshot_queue_.front());
            snapshot_queue_.pop();
        }

        try {
            const auto dir = std::filesystem::current_path() / "joint_snapshots";
            std::filesystem::create_directories(dir);
            const auto path = dir / ("joint_snapshot_" + std::to_string(capture.wall_ns) + "_" +
                                     std::to_string(capture.trigger_ns) + "_" + std::to_string(getpid()) + ".csv");
            const auto temporary = path.string() + ".tmp";
            const auto joints = convert_feedback(capture);
            std::ostringstream csv;
            csv.imbue(std::locale::classic());
            csv << std::setprecision(10)
                << "trigger_unix_ns,trigger_monotonic_ns,feedback_read_monotonic_ns,snapshot_sample_count,inference_enabled,motors_initialized,"
                   "joint_index_urdf,joint_name,motor_id,coupled_motor_id,motor_feedback_monotonic_ns,motor_status,"
                   "motor_raw_rad,joint_status,joint_position_rad,default_pose_rad,relative_position_rad,"
                   "joint_velocity_rad_s,joint_torque_estimate_nm,policy_model_index,policy_run_start_monotonic_ns,"
                   "policy_feedback_monotonic_ns,policy_tensor_index,policy_status,policy_dof_pos,"
                   "target_monotonic_ns,target_status,target_source,pd_joint_target_rad,motor_target_driver_rad\n";
            for (size_t i = 0; i < joints.size(); ++i) {
                const auto& motor = capture.feedback.motors[i];
                const auto& joint = joints[i];
                const auto& policy = capture.policy;
                const auto& target = capture.target;
                const auto motor_state = motor_status(capture, i);
                const auto obs_state = policy_status(capture, i);
                const bool has_target = capture.feedback.initialized && target.stamp != 0;
                const char* target_status = !has_target ? "unavailable" :
                    joint_snapshot::fresh(capture.trigger_ns, target.stamp) ? "recent_request" : "old_request";
                const double default_pose = joint_default_angle_[i];
                csv << capture.wall_ns << ',' << capture.trigger_ns << ',' << capture.feedback_read_ns << ','
                    << 1 << ',' << capture.running << ',' << capture.feedback.initialized << ',' << i << ',' << joint_names[i]
                    << ',' << motor.id << ',';
                const int partner = capture.feedback.partner[i];
                if (partner >= 0) csv << capture.feedback.motors[partner].id;
                csv << ',';
                if (motor.stamp) csv << motor.stamp;
                csv << ',' << motor_state;
                const bool motor_valid = std::string_view(motor_state) == "ok";
                field(csv, motor_valid ? motor.raw_position : joint_snapshot::missing);
                csv << ',' << joint.status;
                field(csv, joint.position);
                field(csv, default_pose);
                field(csv, joint.position - default_pose);
                field(csv, joint.velocity);
                field(csv, joint.torque);
                csv << ',';
                if (policy.stamp && capture.running) {
                    csv << policy.model << ',' << policy.stamp << ',';
                    if (policy.feedback_stamps[i]) csv << policy.feedback_stamps[i];
                    csv << ',';
                    if (policy.input_indices[i] >= 0) csv << policy.input_indices[i];
                } else {
                    csv << ",,,";
                }
                csv << ',' << obs_state;
                field(csv, std::string_view(obs_state) == "ok" ? policy.values[i] : joint_snapshot::missing);
                csv << ',';
                if (has_target) csv << target.stamp;
                csv << ',' << target_status << ',' << target.source;
                field(csv, has_target ? target.joint[i] : joint_snapshot::missing);
                field(csv, has_target ? target.motor[i] : joint_snapshot::missing);
                csv << '\n';

                RCLCPP_INFO(get_logger(),
                    "%s motor=%ld raw=%g rad (%s), q=%g default=%g relative=%g rad, dq=%g rad/s, "
                    "tau_est=%g Nm (%s), policy=%g (%s), PD target=%g rad (%s)",
                    joint_names[i], motor.id, motor_valid ? motor.raw_position : joint_snapshot::missing,
                    motor_state, joint.position, default_pose, joint.position - default_pose,
                    joint.velocity, joint.torque, joint.status,
                    std::string_view(obs_state) == "ok" ? policy.values[i] : joint_snapshot::missing, obs_state,
                    has_target ? target.joint[i] : joint_snapshot::missing, target_status);
            }
            try {
                std::ofstream file;
                file.exceptions(std::ios::failbit | std::ios::badbit);
                file.open(temporary);
                file << csv.str();
                file.close();
                std::filesystem::rename(temporary, path);
            } catch (...) {
                std::error_code ignored;
                std::filesystem::remove(temporary, ignored);
                throw;
            }
            RCLCPP_INFO(get_logger(), "Saved joint snapshot: %s", path.c_str());
        } catch (const std::exception& error) {
            RCLCPP_ERROR(get_logger(), "Joint snapshot %lu failed: %s",
                         static_cast<unsigned long>(capture.trigger_ns), error.what());
        }
    }
}
