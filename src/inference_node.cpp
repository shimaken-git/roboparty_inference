#include "inference_node.hpp"
#include "robot_joint_names.hpp"
#include <unordered_map>
// BEGIN ankle frequency response test
#include "utils/close_chain_mapping.hpp"
#include <iomanip>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <limits>

namespace {
constexpr double two_pi = 6.283185307179586;
constexpr uint64_t ankle_settle_ns = 3'000'000'000ULL;
constexpr uint64_t ankle_freshness_ns = 50'000'000ULL;

bool fresh_ankle_sample(uint64_t now, uint64_t stamp) {
    return stamp != 0 && now >= stamp && now - stamp <= ankle_freshness_ns;
}

// Reserve a new filename before opening the stream so an earlier run cannot be truncated.
int reserve_log_path(const std::string& path) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (fd < 0) {
        return errno;
    }
    ::close(fd);
    return 0;
}

void write_csv_field(std::ostream& file, const std::string& value) {
    file << '"';
    for (const char c : value) {
        if (c == '"') {
            file << '"';
        }
        file << c;
    }
    file << '"';
}
}
// END ankle frequency response test

ObsStackOrder InferenceNode::parse_obs_stack_order(const std::string& stack_order_name) {
    if (stack_order_name == "frame_major") {
        return ObsStackOrder::FrameMajor;
    }
    if (stack_order_name == "obs_major") {
        return ObsStackOrder::ObsMajor;
    }
    throw std::runtime_error("Unsupported obs stack order: " + stack_order_name);
}

void InferenceNode::update_stacked_obs(std::vector<float>& input_buffer, const std::vector<float>& obs,
                                       int obs_num, int frame_stack, ObsStackOrder stack_order,
                                       const std::vector<int>& field_sizes, bool is_first_frame) {
    if (stack_order == ObsStackOrder::FrameMajor) {
        if (is_first_frame) {
            for (int frame = 0; frame < frame_stack; frame++) {
                std::copy(obs.begin(), obs.end(), input_buffer.begin() + frame * obs_num);
            }
        } else {
            std::move(input_buffer.begin() + obs_num,
                      input_buffer.begin() + frame_stack * obs_num,
                      input_buffer.begin());
            std::copy(obs.begin(), obs.end(), input_buffer.begin() + (frame_stack - 1) * obs_num);
        }
        return;
    }

    int input_offset = 0;
    int obs_offset = 0;

    for (const int field_size : field_sizes) {
        if (is_first_frame) {
            for (int frame = 0; frame < frame_stack; frame++) {
                std::copy(obs.begin() + obs_offset, obs.begin() + obs_offset + field_size,
                          input_buffer.begin() + input_offset + frame * field_size);
            }
        } else {
            std::move(input_buffer.begin() + input_offset + field_size,
                      input_buffer.begin() + input_offset + frame_stack * field_size,
                      input_buffer.begin() + input_offset);
            std::copy(obs.begin() + obs_offset, obs.begin() + obs_offset + field_size,
                      input_buffer.begin() + input_offset + (frame_stack - 1) * field_size);
        }
        input_offset += field_size * frame_stack;
        obs_offset += field_size;
    }
}

void InferenceNode::setup_model(std::unique_ptr<ModelContext>& ctx, std::string model_path, int input_size){
    if (!ctx) {
        ctx = std::make_unique<ModelContext>();
    }

    Ort::SessionOptions session_options;
    session_options.DisablePerSessionThreads();
    session_options.EnableCpuMemArena();
    session_options.EnableMemPattern();
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    
    ctx->session = std::make_unique<Ort::Session>(*env_, model_path.c_str(), session_options);
    
    ctx->num_inputs = ctx->session->GetInputCount();
    if (ctx->num_inputs != 1) {
        throw std::runtime_error("Only single-input ONNX models are supported: " + model_path);
    }
    ctx->input_names.resize(ctx->num_inputs);

    for (size_t i = 0; i < ctx->num_inputs; i++) {
        Ort::AllocatedStringPtr input_name = ctx->session->GetInputNameAllocated(i, allocator_);
        ctx->input_names[i] = input_name.get();
        auto type_info = ctx->session->GetInputTypeInfo(i);
        ctx->input_shape = type_info.GetTensorTypeAndShapeInfo().GetShape();
        if (ctx->input_shape[0] == -1) ctx->input_shape[0] = 1;
    }

    size_t model_input_size = 1;
    for (size_t i = 0; i < ctx->input_shape.size(); i++) {
        model_input_size *= static_cast<size_t>(ctx->input_shape[i]);
    }
    if (model_input_size != static_cast<size_t>(input_size)) {
        throw std::runtime_error(
            "ONNX input size mismatch for " + model_path + ": model expects " +
            std::to_string(model_input_size) + " values, but config provides " + std::to_string(input_size));
    }
    ctx->input_buffer.resize(input_size);

    ctx->num_outputs = ctx->session->GetOutputCount();
    ctx->output_names.resize(ctx->num_outputs);
    ctx->output_buffer.resize(joint_num_);

    for (size_t i = 0; i < ctx->num_outputs; i++) {
        Ort::AllocatedStringPtr output_name = ctx->session->GetOutputNameAllocated(i, allocator_);
        ctx->output_names[i] = output_name.get();
        auto type_info = ctx->session->GetOutputTypeInfo(i);
        ctx->output_shape = type_info.GetTensorTypeAndShapeInfo().GetShape();
    }

    ctx->input_names_raw = std::vector<const char *>(ctx->num_inputs, nullptr);
    ctx->output_names_raw = std::vector<const char *>(ctx->num_outputs, nullptr);
    for (size_t i = 0; i < ctx->num_inputs; i++) {
        ctx->input_names_raw[i] = ctx->input_names[i].c_str();
    }
    for (size_t i = 0; i < ctx->num_outputs; i++) {
        ctx->output_names_raw[i] = ctx->output_names[i].c_str();
    }

    ctx->memory_info = std::make_unique<Ort::MemoryInfo>(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU));
    
    ctx->input_tensor = std::make_unique<Ort::Value>(Ort::Value::CreateTensor<float>(
        *ctx->memory_info, ctx->input_buffer.data(), ctx->input_buffer.size(), ctx->input_shape.data(), ctx->input_shape.size()));
        
    ctx->output_tensor = std::make_unique<Ort::Value>(Ort::Value::CreateTensor<float>(
        *ctx->memory_info, ctx->output_buffer.data(), ctx->output_buffer.size(), ctx->output_shape.data(), ctx->output_shape.size()));
}

void InferenceNode::reset_runtime_state() {
    is_running_.store(false);
    // BEGIN ankle frequency response test
    stop_ankle_test("runtime reset");
    ankle_toggle_.store(false);
    // END ankle frequency response test
    is_interrupt_.store(false);
    is_motion_policy_.store(false);
    is_test_.store(false);
    is_teleop_.store(false);
    active_policy_idx_ = 0;
    mixing_ratio = 0.0f;
    mixing_switch_period = 0.01f;
    {
        std::unique_lock<std::mutex> lock(cmd_mutex_);
        std::fill(cmd_vel_.begin(), cmd_vel_.end(), 0.0f);
        std::fill(filtered_cmd_vel_.begin(), filtered_cmd_vel_.end(), 0.0f);
    }
    {
        std::unique_lock<std::mutex> lock(perception_mutex_);
        std::fill(perception_obs_buffer_.begin(), perception_obs_buffer_.end(), 0.0f);
    }
    {
        std::unique_lock<std::mutex> lock(act_mutex_);
        for (int i = 0; i < joint_num_; i++) {
            act_[i] = static_cast<float>(joint_default_angle_[i]);
            last_act_[i] = static_cast<float>(joint_default_angle_[i]);
        }
    }
    if (supports_interrupt()) {
        if (joint_default_angle_.size() < interrupt_action_.size()) {
            throw std::runtime_error("joint_default_angle is smaller than interrupt_action");
        }
        std::unique_lock<std::mutex> lock(interrupt_mutex_);
        const size_t offset = joint_default_angle_.size() - interrupt_action_.size();
        for (size_t i = 0; i < interrupt_action_.size(); i++) {
            interrupt_action_[i] = static_cast<float>(joint_default_angle_[offset + i]);
        }
    }
    for (PolicyRuntime& policy : policies_) {
        reset_policy_runtime(policy);
    }
}

InferenceNode::PolicyRuntime& InferenceNode::active_policy() {
    return policies_[active_policy_idx_];
}

const InferenceNode::PolicyRuntime& InferenceNode::active_policy() const {
    return policies_[active_policy_idx_];
}

void InferenceNode::write_inference_log_headers() {
    const auto joint_name = [this](size_t urdf_index) -> std::string {
        if (joint_num_ == std::size(robrobo_joint_names) && urdf_index < std::size(robrobo_joint_names)) {
            return robrobo_joint_names[urdf_index];
        }
        return "joint_urdf_" + std::to_string(urdf_index);
    };
    if (act_file.is_open()) {
        for (int i = 0; i < joint_num_; ++i) {
            if (i != 0) {
                act_file << ',';
            }
            act_file << "action_" << joint_name(i) << "_rad";
        }
        act_file << std::endl;
    }
    if (obs_file.is_open()) {
        obs_file << "imu_time_ns";
        for (int i = 0; i < joint_num_; ++i) {
            obs_file << ',' << joint_name(i) << "_time_ns";
        }

        // Name columns by source so a policy switch cannot change their meaning.
        std::unordered_map<std::string, size_t> columns;
        for (auto& policy : policies_) {
            int obs_index = 0;
            std::unordered_map<std::string, size_t> occurrences;
            for (const auto& source : policy.obs_layout) {
                const bool joint_source = source.name == "dof_pos" ||
                    source.name == "dof_vel" || source.name == "last_action";
                for (int i = 0; i < source.size; ++i, ++obs_index) {
                    const auto suffix = joint_source && static_cast<size_t>(i) < usd2urdf_.size()
                        ? joint_name(usd2urdf_[i]) : std::to_string(i);
                    const auto name = source.name + "_" + suffix;
                    const auto occurrence = ++occurrences[name];
                    const auto label = occurrence == 1 ? name : name + "_repeat_" + std::to_string(occurrence);
                    const auto [column, inserted] = columns.try_emplace(label, columns.size());
                    if (inserted) {
                        obs_file << ',' << label;
                    }
                    auto& indices = policy.log_obs_indices;
                    if (indices.size() <= column->second) {
                        indices.resize(column->second + 1, -1);
                    }
                    indices[column->second] = obs_index;
                }
            }
        }
        for (auto& policy : policies_) {
            policy.log_obs_indices.resize(columns.size(), -1);
        }
        obs_file << ",age_ms,error_ms,correction_ms,inference_interval_ns,inference_start_ns,inference_end_ns"
                 << std::endl;
    }
}

void InferenceNode::initialize_runtime_state() {
    active_policy_idx_ = 0;

    joint_state_msg_.name.resize(joint_num_);
    joint_state_msg_.position.assign(joint_num_, 0.0f);
    joint_state_msg_.velocity.assign(joint_num_, 0.0f);
    joint_state_msg_.effort.assign(joint_num_, 0.0f);
    action_msg_.name.resize(joint_num_);
    action_msg_.position.assign(joint_num_, 0.0f);
    for (int i = 0; i < joint_num_; i++) {
        joint_state_msg_.name[i] = "joint_" + std::to_string(i + 1);
        action_msg_.name[i] = "action_" + std::to_string(i + 1);
    }

    cmd_vel_.assign(3, 0.0f);
    filtered_cmd_vel_.assign(3, 0.0f);
    act_.assign(joint_num_, 0.0f);
    last_act_.assign(joint_num_, 0.0f);
    joint_pos_buffer_.assign(joint_num_, 0.0f);
    joint_vel_buffer_.assign(joint_num_, 0.0f);
    joint_torques_buffer_.assign(joint_num_, 0.0f);
    quat_buffer_.assign(4, 0.0f);
    ang_vel_buffer_.assign(3, 0.0f);
    teleop_action_.assign(10, 0.0f);
    if (has_obs_source("perception")) {
        perception_obs_buffer_.assign(perception_obs_num_, 0.0f);
    } else {
        perception_obs_buffer_.clear();
    }
    if (has_obs_source("interrupt")) {
        interrupt_action_.assign(10, 0.0f);
    } else {
        interrupt_action_.clear();
    }
}

bool InferenceNode::has_motion_policy() const {
    return !motion_policy_indices_.empty();
}

bool InferenceNode::supports_interrupt() const {
    return !interrupt_action_.empty();
}

void InferenceNode::reset_policy_runtime(PolicyRuntime& policy) {
    std::fill(policy.obs.begin(), policy.obs.end(), 0.0f);
    for (auto& segment : policy.obs_segments) {
        std::fill(segment.begin(), segment.end(), 0.0f);
    }
    for (auto& segment : policy.extra_obs_segments) {
        std::fill(segment.begin(), segment.end(), 0.0f);
    }
    if (policy.ctx) {
        std::fill(policy.ctx->input_buffer.begin(), policy.ctx->input_buffer.end(), 0.0f);
        std::fill(policy.ctx->output_buffer.begin(), policy.ctx->output_buffer.end(), 0.0f);
    }
    policy.motion_frame = 0;
    policy.is_first_frame = true;
}

void InferenceNode::apply_action() {
    if((!is_running_.load() && !is_test_.load()) || !robot_->is_init_.load()){
        return;
    }
    if(is_running_.load()){
        {
            std::unique_lock<std::mutex> lock(act_mutex_);
            for (size_t i = 0; i < act_.size(); i++) {
                last_act_[i] = act_alpha_ * act_[i] + (1 - act_alpha_) * last_act_[i];
            }
            // BEGIN ankle frequency response test
            if (ankle_test_active_.load()) {
                const auto imu = robot_->read_imu_sample();
                const auto now = monotonic_ns();
                const auto begin = ankle_phase_start_ + ankle_settle_ns;
                const Eigen::Quaternionf q = imu_correct_quat_ * imu.orientation;
                const auto up = q * Eigen::Vector3f::UnitZ();
                const double gyro_y = imu.angular_velocity.y();
                if (!fresh_ankle_sample(now, ankle_policy_stamp_) ||
                    !fresh_ankle_sample(now, imu.timestamp_ns) || !(up.z() > std::cos(0.30)) ||
                    !(std::abs(gyro_y) < 1.5) || is_test_.load() ||
                    is_motion_policy_.load() || is_interrupt_.load() || is_teleop_.load()) {
                    stop_ankle_test_locked("posture, gyro, stale data, or mode changed");
                } else if (now >= begin && (now - begin) * 1e-9 < ankle_test_duration_s_) {
                    auto& command = ankle_command_;
                    std::copy(last_act_.begin(), last_act_.end(), command.begin());
                    AnkleSample sample{};
                    sample.stamp = now;
                    sample.imu_stamp = imu.timestamp_ns;
                    sample.run = ankle_run_;
                    sample.phase_start = begin;
                    const double t = (now - begin) * 1e-9;
                    double envelope = 1.0;
                    if (ankle_chirp_) {
                        const double fraction = t / ankle_test_duration_s_;
                        sample.frequency = ankle_chirp_start_hz_ +
                            (ankle_chirp_end_hz_ - ankle_chirp_start_hz_) * fraction;
                        sample.phase = two_pi * t * (ankle_chirp_start_hz_ + sample.frequency) * 0.5;
                        const double ramp_s = std::min(1.0, ankle_test_duration_s_ * 0.5);
                        const double edge_s = std::min(t, ankle_test_duration_s_ - t);
                        if (edge_s < ramp_s) {
                            envelope = 0.5 * (1.0 - std::cos(0.5 * two_pi * edge_s / ramp_s));
                        }
                    } else {
                        sample.frequency = ankle_frequencies_[ankle_frequency_index_];
                        sample.phase = two_pi * sample.frequency * t;
                    }
                    sample.input = ankle_test_amplitude_ * envelope * std::sin(sample.phase);
                    const auto forward = q * Eigen::Vector3f::UnitX();
                    sample.pitch = std::atan2(-forward.z(), std::hypot(forward.x(), forward.y()));
                    sample.gyro_y = gyro_y;
                    sample.body_quat_wxyz = {q.w(), q.x(), q.y(), q.z()};
                    sample.gyro = {imu.angular_velocity.x(), imu.angular_velocity.y(), imu.angular_velocity.z()};
                    sample.acceleration = {imu.acceleration.x(), imu.acceleration.y(), imu.acceleration.z()};
                    sample.imu_orientation_ns = imu.orientation_ns;
                    sample.imu_gyro_ns = imu.gyro_ns;
                    sample.imu_acceleration_ns = imu.acceleration_ns;
                    sample.policy_stamp = ankle_policy_stamp_;
                    sample.policy_index = ankle_policy_index_;
                    std::array<MotorDriver::Feedback, ankle_test_joints_.size()> motors;
                    std::array<bool, ankle_test_joints_.size()> coherent;
                    robot_->read_test_motor_feedback(ankle_test_joints_, motors, coherent);
                    bool feedback_ok = true;
                    // Preserve the legacy left A/B, right A/B order and safety inputs.
                    constexpr std::array<size_t, ankle_axis_count_> motor_order{0, 2, 1, 3};
                    for (size_t i = 0; i < motor_order.size(); ++i) {
                        const auto& motor = motors[motor_order[i]];
                        sample.motor_position[i] = motor.position;
                        sample.motor_velocity[i] = motor.velocity;
                        sample.motor_torque[i] = motor.torque;
                        sample.motor_stamps[i] = motor.timestamp_ns;
                        sample.coherent_ankle_motors |= static_cast<uint8_t>(coherent[motor_order[i]]) << i;
                        feedback_ok = feedback_ok && fresh_ankle_sample(now, motor.timestamp_ns) &&
                            std::isfinite(motor.position) && std::abs(motor.velocity) < 3.0f &&
                            std::isfinite(motor.torque);
                    }
                    command[ankle_test_joints_[0]] += sample.input;
                    command[ankle_test_joints_[1]] += sample.input;
                    for (size_t i = 0; i < ankle_test_joints_.size(); ++i) {
                        const size_t joint = ankle_test_joints_[i];
                        sample.policy[i] = act_[joint];
                        sample.command[i] = command[joint];
                        sample.position[i] = motors[i].position;
                        const bool valid = coherent[i] && motors[i].frame.position_frame &&
                            fresh_ankle_sample(now, motors[i].timestamp_ns) && std::isfinite(motors[i].position);
                        sample.valid_motor_angles |= uint32_t{valid} << i;
                        if (joint == 1 || joint == 7) {
                            const size_t side = joint == 1 ? 0 : 1;
                            sample.hip_roll_frames[side] = coherent[i] ? motors[i].frame : MotorDriver::FrameDiagnostics{};
                            sample.hip_roll_temperature_c[side] = valid ? motors[i].temperature_c :
                                std::numeric_limits<float>::quiet_NaN();
                        }
                        if (i < ankle_legacy_joint_count_) {
                            feedback_ok = feedback_ok && std::isfinite(command[joint]);
                        }
                    }
                    for (size_t i = 0; i < direct_test_joint_count_; ++i) {
                        const auto& motor = motors[i + ankle_axis_count_];
                        sample.velocity[i] = motor.velocity;
                        sample.torque[i] = motor.torque;
                        sample.joint_stamps[i] = coherent[i + ankle_axis_count_] ? motor.timestamp_ns : 0;
                    }
                    sample.feedback_ok = feedback_ok;
                    if (feedback_ok && ankle_samples_.size() < ankle_samples_.capacity() &&
                        ankle_test_active_.load() && is_running_.load()) {
                        if (!ankle_chirp_ && !ankle_measurement_started_) {
                            ankle_measurement_started_ = true;
                            RCLCPP_INFO(get_logger(), "Ankle sweep [%zu/%zu] %.3g Hz started (%.3g s)",
                                ankle_frequency_index_ + 1, ankle_frequencies_.size(),
                                sample.frequency, ankle_test_duration_s_);
                        }
                        ankle_samples_.push_back(sample);
                        lock.unlock();
                        robot_->apply_action_in_place(command);
                        return;
                    }
                    if (!feedback_ok && ankle_test_amplitude_ == 0.0 &&
                        ankle_samples_.size() < ankle_samples_.capacity()) {
                        ankle_samples_.push_back(sample);
                    }
                    stop_ankle_test_locked("feedback invalid, motor speed limit, or log buffer full");
                }
            }
            // END ankle frequency response test
        }
        robot_->apply_action(last_act_);
    } else if(is_test_.load()){
        robot_->test_action();
        publish_joint_states();
        publish_imu();
    }
}

void InferenceNode::control() {
    pthread_setname_np(pthread_self(), "control");
    struct sched_param sp{}; sp.sched_priority = 70;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0) {
        RCLCPP_FATAL(this->get_logger(), "Failed to set realtime priority for control thread");
        rclcpp::shutdown();
        return;
    }
    auto period = std::chrono::microseconds(static_cast<long long>(dt_ * 1000000));
    auto next_deadline = std::chrono::steady_clock::now();
    while(rclcpp::ok()){
        auto loop_start = std::chrono::steady_clock::now();
        try {
            apply_action();
        } catch (const std::exception& e) {
            RCLCPP_FATAL(this->get_logger(), "Exception in control thread: %s", e.what());
            rclcpp::shutdown();
            return;
        }
        next_deadline += period;
        auto loop_end = std::chrono::steady_clock::now();
        auto elapsed_time = std::chrono::duration_cast<std::chrono::microseconds>(loop_end - loop_start);
        if (loop_end < next_deadline) {
            std::this_thread::sleep_until(next_deadline);
        }
    }
}

void InferenceNode::inference() {
    pthread_setname_np(pthread_self(), "inference");
    struct sched_param sp{}; sp.sched_priority = 70;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0) {
        RCLCPP_FATAL(this->get_logger(), "Failed to set realtime priority for inference thread");
        rclcpp::shutdown();
        return;
    }
    auto period = std::chrono::microseconds(static_cast<long long>(dt_ * 1000 * 1000 * decimation_));
    auto next_deadline = std::chrono::steady_clock::now();
    // PLL parameters
    constexpr double target_age_ms = 2.0;
    constexpr double kp = 0.1;
    constexpr double max_correction_ms = 0.2;
    double correction_ms = 0.0;
    uint64_t previous_start_time = 0;

    while(rclcpp::ok()){
        auto loop_start = std::chrono::steady_clock::now();
        // BEGIN ankle frequency response test
        if(!is_running_.load() || !robot_->is_init_.load()){
            stop_ankle_test("inference paused or motors deinitialized");
            ankle_toggle_.store(false);
            next_deadline = loop_start + period;
            std::this_thread::sleep_until(next_deadline);
            continue;
        }
        // END ankle frequency response test

        try {
            std::unique_lock<std::mutex> mode_lock(mode_mutex_);
            auto& policy = active_policy();
            // BEGIN ankle frequency response test
            const bool toggle_ankles = ankle_toggle_.exchange(false);
            bool starting_ankle_test = false;
            if (toggle_ankles || ankle_test_active_.load()) {
                bool neutral;
                {
                    std::scoped_lock lock(cmd_mutex_);
                    neutral = std::all_of(cmd_vel_.begin(), cmd_vel_.end(),
                        [](float v) { return std::abs(v) <= 0.03f; });
                }
                const bool ready = neutral && is_running_.load() && !is_test_.load() &&
                    !is_teleop_.load() && !is_motion_policy_.load() && !is_interrupt_.load() &&
                    mixing_ratio == 0.0f && joint_num_ == 23 && decimation_ == 5 &&
                    std::abs(dt_ - 0.003f) < 1e-6f && !ankle_log_failed_.load();
                std::scoped_lock lock(act_mutex_);
                const auto now = monotonic_ns();
                if (ankle_test_active_.load()) {
                    if (toggle_ankles || !ready) {
                        stop_ankle_test_locked(toggle_ankles ? "R1 + D-pad left" : "standing conditions changed");
                    } else if (now - ankle_phase_start_ >= ankle_settle_ns &&
                        (now - ankle_phase_start_ - ankle_settle_ns) * 1e-9 >= ankle_test_duration_s_) {
                        finish_ankle_frequency_locked("completed");
                        if (ankle_chirp_ || ++ankle_frequency_index_ == ankle_frequencies_.size()) {
                            stop_ankle_test_locked(nullptr);
                        } else {
                            ankle_phase_start_ = now;
                            RCLCPP_INFO(get_logger(), "Ankle sweep: settling before %.3g Hz",
                                ankle_frequencies_[ankle_frequency_index_]);
                        }
                    }
                } else if (toggle_ankles && ready) {
                    ankle_frequency_index_ = 0;
                    ankle_phase_start_ = now;
                    ankle_run_ = now;
                    starting_ankle_test = true;
                    // Activate after this tick has captured fresh posture and policy output.
                } else if (toggle_ankles) {
                    RCLCPP_WARN(get_logger(), "Ankle sweep start rejected: check standing mode, neutral stick, timing, and log");
                }
            }
            // END ankle frequency response test
            {
                std::scoped_lock lock(cmd_mutex_);
                for (size_t i = 0; i < filtered_cmd_vel_.size(); ++i) {
                    filtered_cmd_vel_[i] = (1.0f - cmd_alpha_) * filtered_cmd_vel_[i]
                        + cmd_alpha_ * cmd_vel_[i];
                }
            }
            update_obs_segments(policy.obs_segments, policy.obs_layout);
            auto joint_times_ = robot_->get_joint_time();
            publish_imu();
            publish_joint_states();
            flatten_obs_segments(policy.obs_segments, policy.obs.begin());

            std::transform(policy.obs.begin(), policy.obs.end(), policy.obs.begin(), [this](float val) {
                return std::clamp(val, -clip_observations_, clip_observations_);
            });

            if(obs_file.is_open()){
                obs_file << robot_->imu_timestamp_.load() << ",";
                for(auto tm : joint_times_){
                    obs_file << tm << ",";
                }
                for (const int index : policy.log_obs_indices) {
                    if (index < 0) {
                        obs_file << "nan,";
                    } else {
                        obs_file << policy.obs[index] << ',';
                    }
                }
            }

            update_stacked_obs(policy.ctx->input_buffer, policy.obs, policy.obs_num, policy.frame_stack,
                               policy.stack_order, policy.obs_layout_sizes, policy.is_first_frame);
            if(policy.extra_obs_num > 0){
                update_obs_segments(policy.extra_obs_segments, policy.extra_obs_layout);
                flatten_obs_segments(policy.extra_obs_segments, policy.ctx->input_buffer.begin() + policy.frame_stack * policy.obs_num);
            }
            if (policy.motion_loader) {
                step_motion_frame();
            }
            policy.is_first_frame = false;

            auto start_time = monotonic_ns();

            policy.ctx->session->Run(Ort::RunOptions{nullptr},
                policy.ctx->input_names_raw.data(), policy.ctx->input_tensor.get(), policy.ctx->num_inputs,
                policy.ctx->output_names_raw.data(), policy.ctx->output_tensor.get(), policy.ctx->num_outputs);

            auto end_time = monotonic_ns();

            // auto age = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::nanoseconds(start_time - joint_times_[0]));
            // double age_ms = static_cast<double>(age.count()) / 1000.0;
            auto age_ns = static_cast<int64_t>(start_time) - static_cast<int64_t>(joint_times_[5]);
            double age_ms = age_ns * 1e-6;
            double error_ms = age_ms - target_age_ms;
            correction_ms = std::clamp(kp * error_ms, -max_correction_ms, max_correction_ms);
            uint64_t inference_interval_ns = 0;
            if(previous_start_time != 0){
                inference_interval_ns = start_time - previous_start_time;
            }
            previous_start_time = start_time;

            if(obs_file.is_open()){
                obs_file << age_ms << "," << error_ms << "," << correction_ms << "," << inference_interval_ns << ",";
                obs_file << start_time << "," << end_time << std::endl;
            } 
            {
                std::unique_lock<std::mutex> lock(act_mutex_);
                for (int i = 0; i < policy.ctx->output_buffer.size(); i++) {
                    policy.ctx->output_buffer[i] = std::clamp(policy.ctx->output_buffer[i], -clip_actions_, clip_actions_);
                    act_[usd2urdf_[i]] = policy.ctx->output_buffer[i];
                    act_[usd2urdf_[i]] = act_[usd2urdf_[i]] * action_scale_ + joint_default_angle_[usd2urdf_[i]];
                }
                if(act_file.is_open()){
                    for(int i = 0; i < act_.size(); i++){
                        if(i < act_.size() - 1){
                            act_file << act_[i] << ",";
                        }else{
                            act_file << act_[i] << std::endl;
                        }
                    }
                }
                // if(supports_interrupt() && is_interrupt_.load()){
                //     std::unique_lock<std::mutex> lock(interrupt_mutex_);
                //     for (size_t i = 0; i < interrupt_action_.size(); i++) {
                //         act_[act_.size() - interrupt_action_.size() + i] = interrupt_action_[i];
                //     }
                // }
                if(supports_interrupt()){
                    std::unique_lock<std::mutex> lock(interrupt_mutex_);
                    if(is_interrupt_.load()){
                        if(mixing_ratio < 1.0){
                            mixing_ratio += mixing_switch_period;
                            std::cout << "mixing_ratio: " << mixing_ratio << std::endl;
                            if(mixing_ratio > 1.0){
                                mixing_ratio = 1.0;
                            }
                        }
                    }else{
                        if(mixing_ratio > 0.0){
                            mixing_ratio -= mixing_switch_period;
                            std::cout << "mixing_ratio: " << mixing_ratio << std::endl;
                            if(mixing_ratio < 0.0){
                                mixing_ratio = 0.0;
                            }
                        }
                    }
                    for (size_t i = 0; i < interrupt_action_.size(); i++) {
                        act_[act_.size() - interrupt_action_.size() + i] = act_[act_.size() - interrupt_action_.size() + i] * (1.0 - mixing_ratio) + interrupt_action_[i] * mixing_ratio;
                    }
                }
                //ノーマルポリシーで割り込みさせるケース
                // {
                //     std::unique_lock<std::mutex> lock(teleop_mutex_);
                //     if(is_teleop_.load()){
                //         if(mixing_ratio < 1.0){
                //             mixing_ratio += mixing_switch_period;
                //             if(mixing_ratio > 1.0){
                //                 mixing_ratio = 1.0;
                //             }
                //         }
                //     }else{
                //         if(mixing_ratio > 0.0){
                //             mixing_ratio -= mixing_switch_period;
                //             if(mixing_ratio < 0.0){
                //                 mixing_ratio = 0.0;
                //             }
                //         }
                //     }
                //     for (size_t i = 0; i < teleop_action_.size(); i++) {
                //         act_[act_.size() - teleop_action_.size() + i] = act_[act_.size() - teleop_action_.size() + i] * (1.0 - mixing_ratio) + teleop_action_[i] * mixing_ratio;
                //     }
                // }
                // BEGIN ankle frequency response test
                if (ankle_test_active_.load() || starting_ankle_test) {
                    const Eigen::Quaternionf q = imu_correct_quat_ *
                        Eigen::Quaternionf(quat_buffer_[0], quat_buffer_[1], quat_buffer_[2], quat_buffer_[3]);
                    const auto up = q * Eigen::Vector3f::UnitZ();
                    ankle_policy_stamp_ = monotonic_ns();
                    ankle_policy_index_ = active_policy_idx_;
                    const bool standing = up.z() > std::cos(0.30) && std::abs(ang_vel_buffer_[1]) < 1.5 &&
                        fresh_ankle_sample(ankle_policy_stamp_, robot_->imu_timestamp_.load()) &&
                        std::all_of(act_.begin(), act_.end(), [](float v) { return std::isfinite(v); });
                    if (!standing) {
                        if (starting_ankle_test) {
                            RCLCPP_WARN(get_logger(), "Ankle sweep start rejected: posture, gyro, IMU age, or policy output");
                        } else {
                            stop_ankle_test_locked("posture, gyro, IMU age, or policy output");
                        }
                    } else if (starting_ankle_test && is_running_.load()) {
                        ankle_test_active_.store(true);
                        if (ankle_chirp_) {
                            RCLCPP_INFO(get_logger(), "Ankle chirp: settling before %.3g to %.3g Hz, %.3g rad, %.3g s",
                                ankle_chirp_start_hz_, ankle_chirp_end_hz_, ankle_test_amplitude_, ankle_test_duration_s_);
                        } else {
                            RCLCPP_INFO(get_logger(), "Ankle sweep started: %zu frequencies, %.3g rad, %.3g s per frequency",
                                ankle_frequencies_.size(), ankle_test_amplitude_, ankle_test_duration_s_);
                            RCLCPP_INFO(get_logger(), "Ankle sweep: settling before %.3g Hz", ankle_frequencies_.front());
                        }
                    }
                }
                // END ankle frequency response test
                publish_action();
            }
        } catch (const std::exception& e) {
            RCLCPP_FATAL(this->get_logger(), "Exception in inference thread: %s", e.what());
            rclcpp::shutdown();
            return;
        }

        next_deadline += period - std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(correction_ms));

        auto loop_end = std::chrono::steady_clock::now();
        auto elapsed_time = std::chrono::duration_cast<std::chrono::microseconds>(loop_end - loop_start);

        if (loop_end < next_deadline) {
            std::this_thread::sleep_until(next_deadline);
        } else {
            RCLCPP_WARN(this->get_logger(), "Inference loop overran! Took %lld us, but period is %lld us.", static_cast<long long>(elapsed_time.count()), static_cast<long long>(period.count()));
        }
    }
}

// BEGIN ankle frequency response test
void InferenceNode::finish_ankle_frequency_locked(const char* status) {
    if (ankle_measurement_started_) {
        RCLCPP_INFO(get_logger(), "Ankle sweep [%zu/%zu] %.3g Hz ended (%s)",
            ankle_frequency_index_ + 1, ankle_frequencies_.size(),
            ankle_frequencies_[ankle_frequency_index_], status);
    }
    ankle_measurement_started_ = false;
}

void InferenceNode::stop_ankle_test_locked(const char* reason) {
    if (!ankle_test_active_.exchange(false)) {
        return;
    }
    if (reason) {
        finish_ankle_frequency_locked("interrupted");
        RCLCPP_WARN(get_logger(), "Ankle sweep ended (interrupted): %s", reason);
    } else {
        RCLCPP_INFO(get_logger(), "Ankle sweep ended (completed)");
    }
}

void InferenceNode::stop_ankle_test(const char* reason) {
    std::scoped_lock lock(act_mutex_);
    stop_ankle_test_locked(reason);
}

bool InferenceNode::open_ankle_log(const AnkleSample& first) {
    if (ankle_file_.is_open()) {
        ankle_file_.close();
        if (!ankle_file_) {
            return false;
        }
    }
    const std::string run = std::to_string(first.run);
    std::string path, metadata_path;
    for (size_t suffix = 0; ; ++suffix) {
        const std::string stem = suffix == 0 ? run : run + "_" + std::to_string(suffix);
        path = "ankle_frequency_response_" + stem + ".csv";
        metadata_path = "ankle_test_metadata_" + stem + ".csv";
        std::error_code error;
        if (std::filesystem::exists(metadata_path, error)) {
            continue;
        }
        if (error) {
            return false;
        }
        const int result = reserve_log_path(path);
        if (result == EEXIST) {
            continue;
        }
        if (result != 0 || reserve_log_path(metadata_path) != 0) {
            return false;
        }
        break;
    }
    ankle_file_.open(path, std::ios::app);
    if (!ankle_file_) {
        return false;
    }

    std::ofstream metadata(metadata_path, std::ios::app);
    metadata << std::setprecision(12) << "key,value\n"
        << "run," << first.run << '\n'
        << "mode," << (ankle_chirp_ ? "chirp" : "stepped") << '\n'
        << "amplitude_rad," << ankle_test_amplitude_ << '\n'
        << "duration_s," << ankle_test_duration_s_ << '\n'
        << "settle_s," << ankle_settle_ns * 1e-9 << '\n'
        << "motor_period_us," << static_cast<long long>(dt_ * 1000000) << '\n'
        << "inference_period_us," << static_cast<long long>(dt_ * 1000 * 1000 * decimation_) << '\n'
        << "policy_index," << first.policy_index << '\n'
        << "policy_model,";
    write_csv_field(metadata, std::filesystem::path(policies_.at(first.policy_index).model_path).filename().string());
    metadata << "\ngit_commit," << INFERENCE_GIT_COMMIT
        << "\ngit_tracked_worktree_dirty," << INFERENCE_GIT_DIRTY << "\nnote,";
    write_csv_field(metadata, ankle_test_note_);
    metadata << '\n';
    if (ankle_chirp_) {
        metadata << "chirp_start_hz," << ankle_chirp_start_hz_ << '\n'
            << "chirp_end_hz," << ankle_chirp_end_hz_ << '\n'
            << "chirp_direction," << (ankle_chirp_end_hz_ < ankle_chirp_start_hz_ ? "DOWN" :
                                       ankle_chirp_end_hz_ > ankle_chirp_start_hz_ ? "UP" : "CONSTANT") << '\n'
            << "chirp_ramp_s," << std::min(1.0, ankle_test_duration_s_ * 0.5) << '\n';
    } else {
        metadata << "stepped_frequencies_hz,";
        std::ostringstream frequencies;
        frequencies << std::setprecision(12);
        for (size_t i = 0; i < ankle_frequencies_.size(); ++i) {
            if (i != 0) {
                frequencies << ',';
            }
            frequencies << ankle_frequencies_[i];
        }
        write_csv_field(metadata, frequencies.str());
        metadata << '\n';
    }

    constexpr std::array<const char*, ankle_axis_count_> ankle_motor_names{
        "left_ankle_motor_a", "right_ankle_motor_a", "left_ankle_motor_b", "right_ankle_motor_b"
    };
    for (size_t i = 0; i < ankle_test_joints_.size(); ++i) {
        const auto [kp, kd] = robot_->configured_motor_gains(ankle_test_joints_[i]);
        const auto* name = i < ankle_axis_count_ ? ankle_motor_names[i] : ankle_test_joint_names_[i];
        metadata << name << "_kp," << kp << '\n' << name << "_kd," << kd << '\n';
    }
    metadata << "returned_motor_torque,protocol feedback in signed motor coordinates (Nm)\n"
             << "hip_roll_current_a,unavailable in cyclic feedback\n"
             << "hip_roll_angle_valid,fresh coherent finite position-format feedback\n"
             << "hip_roll_angle_range_reference,configured angle bounds (diagnostic only)\n"
             << "hip_roll_suspect_frame,last non-position frame or position frame with fault flags\n";
    metadata.close();
    if (!metadata) {
        return false;
    }

    ankle_file_ << std::setprecision(12)
        << "run,command_time_ns,time_s,frequency_hz,test_rad,imu_time_ns,imu_gyro_y_rad_s,body_pitch_rad";
    for (size_t i = 0; i < ankle_legacy_joint_count_; ++i) {
        const auto* joint = ankle_test_joint_names_[i];
        ankle_file_ << ',' << joint << "_policy_target_rad," << joint << "_command_rad," << joint << "_angle_rad";
    }
    ankle_file_ << ",left_ankle_pitch_velocity_rad_s,right_ankle_pitch_velocity_rad_s"
        ",left_ankle_roll_velocity_rad_s,right_ankle_roll_velocity_rad_s"
        ",left_ankle_pitch_estimated_torque_nm,right_ankle_pitch_estimated_torque_nm"
        ",left_ankle_roll_estimated_torque_nm,right_ankle_roll_estimated_torque_nm"
        ",left_motor_a_time_ns,left_motor_b_time_ns,right_motor_a_time_ns,right_motor_b_time_ns"
        ",instantaneous_frequency_hz,excitation_phase_rad"
        ",imu_gyro_x_rad_s,imu_gyro_z_rad_s,body_roll_rad,body_yaw_rad"
        ",body_quat_w,body_quat_x,body_quat_y,body_quat_z"
        ",imu_acc_x_m_s2,imu_acc_y_m_s2,imu_acc_z_m_s2"
        ",projected_gravity_x,projected_gravity_y,projected_gravity_z"
        ",imu_orientation_time_ns,imu_gyro_time_ns,imu_acc_time_ns,policy_output_time_ns";
    for (size_t i = 0; i < ankle_test_joints_.size(); ++i) {
        const auto* joint = ankle_test_joint_names_[i];
        if (i >= ankle_legacy_joint_count_) {
            ankle_file_ << ',' << joint << "_policy_target_rad," << joint << "_command_rad," << joint << "_angle_rad";
        }
        if (i >= ankle_axis_count_) {
            ankle_file_ << ',' << joint << "_velocity_rad_s," << joint << "_estimated_torque_nm";
        }
        ankle_file_ << ',' << joint << "_time_ns";
    }
    ankle_file_ << ",ankle_test_feedback_ok";
    for (size_t i = 0; i < ankle_test_joints_.size(); ++i) {
        const auto* name = i < ankle_axis_count_ ? ankle_motor_names[i] : ankle_test_joint_names_[i];
        ankle_file_ << ',' << name << "_returned_motor_torque_nm," << name << "_motor_angle_valid";
    }
    for (const char* side : {"left", "right"}) {
        const std::string prefix = std::string(",") + side + "_thigh_roll";
        ankle_file_ << prefix << "_temperature_c" << prefix << "_feedback_in_configured_angle_range"
                    << prefix << "_rx_can_id" << prefix << "_rx_dlc"
                    << prefix << "_status_fault_flags" << prefix << "_suspect_frame_count"
                    << prefix << "_suspect_frame_time_ns" << prefix << "_suspect_frame_can_id"
                    << prefix << "_suspect_frame_dlc" << prefix << "_suspect_frame_payload_hex"
                    << prefix << "_suspect_frame_type";
    }
    ankle_file_ << '\n';
    ankle_file_run_ = first.run;
    RCLCPP_INFO(get_logger(), "Ankle sweep CSV: %s", path.c_str());
    return ankle_file_.good();
}

void InferenceNode::record_ankle_angle_limit(size_t joint, float angle) {
    const auto time_ns = monotonic_ns();
    std::scoped_lock lock(act_mutex_);
    if (ankle_angle_events_.size() == ankle_angle_events_.capacity()) {
        return;
    }
    AnkleAngleLimitEvent event{ankle_run_, time_ns, joint, angle,
                               joint_limits_[2 * joint], joint_limits_[2 * joint + 1], {}, {}};
    constexpr std::array<size_t, 2> hip_roll_joints{1, 7};
    std::array<MotorDriver::Feedback, 2> feedback;
    std::array<bool, 2> coherent;
    robot_->read_test_motor_feedback(hip_roll_joints, feedback, coherent);
    for (size_t side = 0; side < hip_roll_joints.size(); ++side) {
        if (coherent[side]) {
            event.hip_frames[side] = feedback[side].frame;
            event.hip_feedback_times[side] = feedback[side].timestamp_ns;
        }
    }
    ankle_angle_events_.push_back(event);
}

void InferenceNode::write_ankle_samples() {
    {
        std::scoped_lock lock(act_mutex_);
        ankle_samples_.swap(ankle_samples_to_write_);
        ankle_angle_events_.swap(ankle_angle_events_to_write_);
    }
    for (const auto& event : ankle_angle_events_to_write_) {
        const auto path = "ankle_angle_limit_" + std::to_string(event.run) + "_" +
            std::to_string(event.time_ns) + ".csv";
        if (reserve_log_path(path) != 0) {
            RCLCPP_ERROR(get_logger(), "Could not reserve angle-limit event CSV: %s", path.c_str());
            continue;
        }
        std::ofstream out(path);
        out << "run,time_ns,joint,angle_rad,lower_rad,upper_rad,side,feedback_time_ns,last_rx_can_id,"
               "suspect_time_ns,suspect_can_id,suspect_dlc,suspect_payload_le_uint64\n";
        for (size_t side = 0; side < event.hip_frames.size(); ++side) {
            const auto& frame = event.hip_frames[side];
            out << std::setprecision(12) << event.run << ',' << event.time_ns << ','
                << robrobo_joint_names[event.joint] << ',' << event.angle_rad << ','
                << event.lower_rad << ',' << event.upper_rad << ',' << (side == 0 ? "left" : "right") << ','
                << event.hip_feedback_times[side] << ',' << frame.can_id << ',';
            if (frame.fault_time_ns) {
                out << frame.fault_time_ns << ',' << frame.fault_can_id << ','
                    << unsigned(frame.fault_dlc) << ',' << frame.fault_payload;
            } else {
                out << ",,,";
            }
            out << '\n';
        }
        out.close();
        if (!out) {
            RCLCPP_ERROR(get_logger(), "Could not write angle-limit event CSV: %s", path.c_str());
        }
    }
    ankle_angle_events_to_write_.clear();
    if (ankle_samples_to_write_.empty() || ankle_log_failed_.load()) {
        ankle_samples_to_write_.clear();
        return;
    }
    Decouple mapping;
    const bool descending = ankle_chirp_end_hz_ < ankle_chirp_start_hz_;
    bool write_ok = true;
    for (const auto& s : ankle_samples_to_write_) {
        if ((!ankle_file_.is_open() || s.run != ankle_file_run_) && !open_ankle_log(s)) {
            write_ok = false;
            break;
        }
        const double elapsed = (s.stamp - s.phase_start) * 1e-9;
        if (ankle_chirp_) {
            const int whole_hz = static_cast<int>(
                descending ? std::ceil(s.frequency) : std::floor(s.frequency));
            if (s.run != ankle_progress_run_ || whole_hz != ankle_progress_hz_) {
                ankle_progress_run_ = s.run;
                ankle_progress_hz_ = whole_hz;
                RCLCPP_INFO(get_logger(), "Ankle chirp: %.2f Hz (%.1f / %.1f s)",
                    s.frequency, elapsed, ankle_test_duration_s_);
            }
        }
        ankle_file_ << s.run << ',' << s.stamp << ',' << elapsed << ','
            << s.frequency << ',' << s.input << ',' << s.imu_stamp << ',' << s.gyro_y << ',' << s.pitch;
        auto position = s.position;
        std::array<double, 4> velocity{}, torque{};
        for (size_t side = 0; side < 2; ++side) {
            const size_t a = 2 * side, b = a + 1;
            const Eigen::Vector2d motor(s.motor_position[a], s.motor_position[b]);
            const auto result = mapping.forward_kinematics(motor, side == 0);
            Eigen::Vector2d angle, speed, effort;
            if (result.count < 0 || result.Jac.size() < 2 || !result.ankle_joint_ori.allFinite() ||
                !result.Jac[0].allFinite() || !result.Jac[1].allFinite()) {
                angle.setConstant(std::numeric_limits<double>::quiet_NaN());
                speed = effort = angle;
            } else {
                angle = result.ankle_joint_ori;
                speed = result.Jac[0] * Eigen::Vector2d(s.motor_velocity[a], s.motor_velocity[b]);
                effort = result.Jac[1].transpose() * Eigen::Vector2d(s.motor_torque[a], s.motor_torque[b]);
            }
            for (size_t axis = 0; axis < 2; ++axis) {
                const size_t joint = axis * 2 + side; // Pitch L/R, then roll L/R.
                position[joint] = angle[axis];
                velocity[joint] = speed[axis];
                torque[joint] = effort[axis];
            }
        }
        for (size_t i = 0; i < ankle_legacy_joint_count_; ++i) {
            ankle_file_ << ',' << s.policy[i] << ',' << s.command[i] << ',' << position[i];
        }
        for (double value : velocity) {
            ankle_file_ << ',' << value;
        }
        for (double value : torque) {
            ankle_file_ << ',' << value;
        }
        for (auto t : s.motor_stamps) {
            ankle_file_ << ',' << t;
        }
        ankle_file_ << ',' << s.frequency << ',' << s.phase;
        const double missing = std::numeric_limits<double>::quiet_NaN();
        const auto& quat = s.body_quat_wxyz;
        const Eigen::Quaternionf q(quat[0], quat[1], quat[2], quat[3]);
        const Eigen::Matrix3f rotation = q.toRotationMatrix();
        const auto gravity = q.inverse() * (-Eigen::Vector3f::UnitZ());
        ankle_file_ << ',' << (s.imu_gyro_ns ? s.gyro[0] : missing)
            << ',' << (s.imu_gyro_ns ? s.gyro[2] : missing)
            << ',' << (s.imu_orientation_ns ? std::atan2(rotation(2, 1), rotation(2, 2)) : missing)
            << ',' << (s.imu_orientation_ns ? std::atan2(rotation(1, 0), rotation(0, 0)) : missing);
        for (float component : quat) {
            ankle_file_ << ',' << (s.imu_orientation_ns ? component : missing);
        }
        for (float component : s.acceleration) {
            ankle_file_ << ',' << (s.imu_acceleration_ns ? component : missing);
        }
        for (int axis = 0; axis < gravity.size(); ++axis) {
            ankle_file_ << ',' << (s.imu_orientation_ns ? gravity[axis] : missing);
        }
        ankle_file_ << ',' << s.imu_orientation_ns << ',' << s.imu_gyro_ns
            << ',' << s.imu_acceleration_ns << ',' << s.policy_stamp;
        for (size_t i = 0; i < ankle_test_joints_.size(); ++i) {
            if (i < ankle_axis_count_) {
                // An FK joint sample uses both motors. Keep the two original stamps as well.
                const size_t a = 2 * (i % 2);
                const unsigned pair_mask = 3u << a;
                const bool pair_valid = (s.coherent_ankle_motors & pair_mask) == pair_mask &&
                    s.motor_stamps[a] && s.motor_stamps[a + 1];
                ankle_file_ << ',' << (pair_valid ? std::max(s.motor_stamps[a], s.motor_stamps[a + 1]) : 0);
                continue;
            }
            const size_t direct = i - ankle_axis_count_;
            const bool valid = s.joint_stamps[direct] != 0;
            if (i >= ankle_legacy_joint_count_) {
                ankle_file_ << ',' << s.policy[i] << ',' << s.command[i]
                    << ',' << (valid ? s.position[i] : missing);
            }
            ankle_file_ << ',' << (valid ? s.velocity[direct] : missing)
                << ',' << (valid ? s.torque[direct] : missing) << ',' << s.joint_stamps[direct];
        }
        ankle_file_ << ',' << s.feedback_ok;
        for (size_t i = 0; i < ankle_test_joints_.size(); ++i) {
            constexpr std::array<size_t, 4> slots{0, 2, 1, 3};
            const float effort = i < ankle_axis_count_ ? s.motor_torque[slots[i]] : s.torque[i - ankle_axis_count_];
            const bool valid = (s.valid_motor_angles >> i) & 1;
            ankle_file_ << ',' << (valid && std::isfinite(effort) ? effort : missing) << ',' << valid;
        }
        for (size_t i = 0; i < s.hip_roll_frames.size(); ++i) {
            const auto& frame = s.hip_roll_frames[i];
            const size_t slot = 8 + i;
            const size_t urdf = ankle_test_joints_[slot];
            ankle_file_ << ',' << s.hip_roll_temperature_c[i] << ',';
            if (((s.valid_motor_angles >> slot) & 1) && 2 * urdf + 1 < joint_limits_.size()) {
                ankle_file_ << (s.position[slot] >= joint_limits_[2 * urdf] &&
                                s.position[slot] <= joint_limits_[2 * urdf + 1]);
            }
            ankle_file_ << ',';
            if (frame.dlc != 0) {
                ankle_file_ << frame.can_id << ',' << unsigned(frame.dlc) << ',';
                if (frame.position_frame) {
                    ankle_file_ << unsigned(frame.fault_flags);
                }
            } else {
                ankle_file_ << ",,";
            }
            ankle_file_ << ',' << frame.fault_count << ',';
            if (frame.fault_time_ns != 0) {
                ankle_file_ << frame.fault_time_ns << ',' << frame.fault_can_id << ',' << unsigned(frame.fault_dlc) << ',';
                for (unsigned byte = 0; byte < std::min<unsigned>(frame.fault_dlc, 8); ++byte) {
                    ankle_file_ << std::hex << std::setfill('0') << std::setw(2)
                                << ((frame.fault_payload >> (8 * byte)) & 0xff);
                }
                ankle_file_ << std::dec << std::setfill(' ') << ',' << ((frame.fault_can_id >> 24) & 0x1f);
            } else {
                ankle_file_ << ",,,,";
            }
        }
        ankle_file_ << '\n';
    }
    ankle_file_.flush();
    if (!write_ok || !ankle_file_) {
        ankle_log_failed_.store(true);
        stop_ankle_test("CSV write failed");
        RCLCPP_ERROR(get_logger(), "Ankle sweep CSV write failed");
    }
    ankle_samples_to_write_.clear();
}

// END ankle frequency response test
void InferenceNode::imu_correction_initialize() {
    imu_correct_quat_ = Eigen::Quaternionf::Identity();
    Eigen::AngleAxisf roll_correction(imu_correction_[0], Eigen::Vector3f::UnitX());
    Eigen::AngleAxisf pitch_correction(imu_correction_[1], Eigen::Vector3f::UnitY());
    imu_correct_quat_ = roll_correction * pitch_correction;
}

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    if (mlockall(MCL_CURRENT | MCL_FUTURE) == -1) {
        RCLCPP_WARN(rclcpp::get_logger("main"), "mlockall failed.");
    }
    pthread_setname_np(pthread_self(), "main");
    struct sched_param sp{}; sp.sched_priority = 50;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0) {
        RCLCPP_FATAL(rclcpp::get_logger("main"), "Failed to set realtime priority for main thread");
        rclcpp::shutdown();
        return 1;
    }
    std::shared_ptr<InferenceNode> node;
    try {
        node = std::make_shared<InferenceNode>();
        rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 2);
        executor.add_node(node);
        RCLCPP_INFO(node->get_logger(), "Press 'OPTIONS' to initialize/deinitialize motors");
        RCLCPP_INFO(node->get_logger(), "Press 'PS' to reset motors");
        RCLCPP_INFO(node->get_logger(), "Press '○' to start/pause inference");
        RCLCPP_INFO(node->get_logger(), "Press 'SHARE' to switch between Gamepad Control / cmd_vel Control");
        if (node->supports_interrupt() || node->has_motion_policy()){
            RCLCPP_INFO(node->get_logger(), "Press '□' to switch policy mode (available in beyondmimic / interrupt modes)");
        }
        if (node->has_motion_policy()){
            RCLCPP_INFO(node->get_logger(), "Press 'X' to switch motion sequence (available in beyondmimic mode)");
        }
        RCLCPP_INFO(node->get_logger(), "Left Stick: Control forward, backward, left and right movement");
        RCLCPP_INFO(node->get_logger(), "Right Stick: Control turning (left / right rotation)");
        executor.spin();
    } catch (const std::exception &e) {
        RCLCPP_FATAL(rclcpp::get_logger("main"), "Exception caught: %s", e.what());
    }
    rclcpp::shutdown();
    node.reset();
    return 0;
}

uint64_t InferenceNode::monotonic_ns()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);

    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL
         + static_cast<uint64_t>(ts.tv_nsec);
}