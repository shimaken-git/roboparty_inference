#include "robot_interface.hpp"
#include "motor_time.hpp"

#include <fmt/format.h>
#include <unistd.h>

RobotInterface::RobotInterface(const std::string& config_file) {
    YAML::Node config = YAML::LoadFile(config_file);

    imu_cfg_ = std::make_shared<IMUCfg>();
    if (config["imu"]) {
        YAML::Node imu_node = config["imu"];
        if (imu_node["imu_id"]) imu_cfg_->imu_id_ = imu_node["imu_id"].as<int>();
        if (imu_node["baudrate"]) imu_cfg_->baudrate_ = imu_node["baudrate"].as<int>();
        if (imu_node["imu_type"]) imu_cfg_->imu_type_ = imu_node["imu_type"].as<std::string>();
        if (imu_node["imu_interface_type"]) imu_cfg_->imu_interface_type_ = imu_node["imu_interface_type"].as<std::string>();
        if (imu_node["imu_interface"]) imu_cfg_->imu_interface_ = imu_node["imu_interface"].as<std::string>();
        setup_imu();
    }

    motors_cfg_ = std::make_shared<MotorsCfg>();
    if (config["motors"]) {
        YAML::Node motors_node = config["motors"];
        if (motors_node["motor_zero_offset"]) motors_cfg_->motor_zero_offset_ = motors_node["motor_zero_offset"].as<std::vector<double>>();
        if (motors_node["master_id_offset"]) motors_cfg_->master_id_offset_ = motors_node["master_id_offset"].as<int>();
        if (motors_node["motor_type"]) motors_cfg_->motor_type_ = motors_node["motor_type"].as<std::vector<std::string>>();
        if (motors_node["motor_interface_type"]) motors_cfg_->motor_interface_type_ = motors_node["motor_interface_type"].as<std::string>();
        if (motors_node["motor_interface"]) motors_cfg_->motor_interface_ = motors_node["motor_interface"].as<std::vector<std::string>>();
        if (motors_node["motor_id"]) motors_cfg_->motor_id_ = motors_node["motor_id"].as<std::vector<long int>>();
        if (motors_node["motor_model"]) motors_cfg_->motor_model_ = motors_node["motor_model"].as<std::vector<long int>>();
        if (motors_node["motor_num"]) motors_cfg_->motor_num_ = motors_node["motor_num"].as<std::vector<long int>>();
        setup_motors();
    } else {
        throw std::runtime_error("Motors configuration not found in " + config_file);
    }

    std::unordered_map<std::string, std::vector<Eigen::Vector2d>> ankle_area;
    robot_cfg_ = std::make_shared<RobotCfg>();
    if (config["robot"]) {
        YAML::Node robot_node = config["robot"];
        if (robot_node["kp"]) robot_cfg_->kp_ = robot_node["kp"].as<std::vector<double>>();
        if (robot_node["kd"]) robot_cfg_->kd_ = robot_node["kd"].as<std::vector<double>>();
        if (robot_node["close_chain_motor_id"]) robot_cfg_->close_chain_motor_id_ = robot_node["close_chain_motor_id"].as<std::vector<long int>>();
        if (robot_node["motor_sign"]) robot_cfg_->motor_sign_ = robot_node["motor_sign"].as<std::vector<long int>>();
        if (robot_node["urdf2motor"]) robot_cfg_->urdf2motor_ = robot_node["urdf2motor"].as<std::vector<long int>>();
        if (robot_node["ankle_limit"]) robot_cfg_->ankle_limit_ = robot_node["ankle_limit"].as<std::vector<double>>();
        if (robot_node["quit_mode"]) robot_cfg_->quit_mode_ = robot_node["quit_mode"].as<bool>();
        motor2urdf_ = std::vector<int>(motors_cfg_->motor_id_.size(), -1);
        for (size_t i = 0; i < robot_cfg_->urdf2motor_.size(); ++i) {
            motor2urdf_[robot_cfg_->urdf2motor_[i]] = i;
        }
        if (robot_node["extrinsic_R"]) {
            robot_cfg_->extrinsic_R_ = robot_node["extrinsic_R"].as<std::vector<double>>();
            if (robot_cfg_->extrinsic_R_.size() == 9) {
                // Row-major: [r00, r01, r02, r10, r11, r12, r20, r21, r22]
                extrinsic_R_mat_ << robot_cfg_->extrinsic_R_[0], robot_cfg_->extrinsic_R_[1], robot_cfg_->extrinsic_R_[2],
                                    robot_cfg_->extrinsic_R_[3], robot_cfg_->extrinsic_R_[4], robot_cfg_->extrinsic_R_[5],
                                    robot_cfg_->extrinsic_R_[6], robot_cfg_->extrinsic_R_[7], robot_cfg_->extrinsic_R_[8];
                Eigen::Quaternionf q_R(extrinsic_R_mat_);  // quaternion of R (Body->IMU)
                extrinsic_q_inv_ = q_R.inverse();           // we need R_inv for quaternion transform
            }
        }
        for (auto id : robot_cfg_->close_chain_motor_id_) {
            auto it = std::find(motors_cfg_->motor_id_.begin(), motors_cfg_->motor_id_.end(), id);
            if (it != motors_cfg_->motor_id_.end()) {
                close_chain_motor_idx_.push_back(std::distance(motors_cfg_->motor_id_.begin(), it));
            }
        }
        for (auto idx : close_chain_motor_idx_) {
            auto it = std::find(robot_cfg_->urdf2motor_.begin(), robot_cfg_->urdf2motor_.end(), idx);
            if (it != robot_cfg_->urdf2motor_.end()) {
                close_chain_joint_idx_.push_back(std::distance(robot_cfg_->urdf2motor_.begin(), it));
            }
        }
        if(robot_node["ankle_area"]){
            for (const auto& side : robot_node["ankle_area"]){
                // "left" または "right"
                std::string name = side.first.as<std::string>();
                std::vector<Eigen::Vector2d> polygon;
                for (const auto& p : side.second){
                    polygon.emplace_back(
                        p[0].as<double>(),
                        p[1].as<double>());
                }

                ankle_area[name] = std::move(polygon);
            }
            for (const auto& p : ankle_area["left"]){
                printf("Left Ankle Area: (%f, %f)\n", p.x(), p.y());
            }
            for (const auto& p : ankle_area["right"]){
                printf("Right Ankle Area: (%f, %f)\n", p.x(), p.y());
            }
        }
    } else {
        throw std::runtime_error("Robot configuration not found in " + config_file);
    }

    thread_pool_ = std::make_unique<ThreadPool>(motors_cfg_->motor_interface_.size());

    ankle_decouple_ = std::make_shared<Decouple>();

    if(ankle_area.size() == 2){
        std::cout << "Setting ankle angle range..." << std::endl;
        ankle_decouple_->setAnkleAngleRange(ankle_area["left"], ankle_area["right"]);
    }

    joint_q_ = std::vector<float>(motors_cfg_->motor_id_.size(), 0.0);
    joint_vel_ = std::vector<float>(motors_cfg_->motor_id_.size(), 0.0);
    joint_tau_ = std::vector<float>(motors_cfg_->motor_id_.size(), 0.0);
    joint_time_ = std::vector<uint64_t>(motors_cfg_->motor_id_.size(), 0);
    motor_feedback_.resize(joint_q_.size());
    motor_target_ = std::vector<float>(motors_cfg_->motor_id_.size(), 0.0);

    if constexpr (log_motor_csv_) {
        motorpos_file_.open("motor_positions.csv");
        motorcur_file_.open("motor_currents.csv");
    }
}

void RobotInterface::setup_motors(){
    size_t count = 0;
    motors_.resize(motors_cfg_->motor_id_.size());
    for (size_t i = 0; i < motors_cfg_->motor_interface_.size(); ++i){
        for (size_t j = 0; j < motors_cfg_->motor_num_[i]; ++j){
            motors_[count] = MotorDriver::create_motor(motors_cfg_->motor_id_[count], motors_cfg_->motor_interface_type_, motors_cfg_->motor_interface_[i], motors_cfg_->motor_type_[count], motors_cfg_->motor_model_[count], motors_cfg_->master_id_offset_, motors_cfg_->motor_zero_offset_[count]);
            count += 1;
        }
    }
}

void RobotInterface::setup_imu(){
    imu_ = IMUDriver::create_imu(imu_cfg_->imu_id_, imu_cfg_->imu_interface_type_, imu_cfg_->imu_interface_, imu_cfg_->imu_type_, imu_cfg_->baudrate_);
}

void RobotInterface::load_joint_limits(std::vector<double> limits){
    joint_limits_ = limits;
}

joint_snapshot::Feedback RobotInterface::read_snapshot_feedback() const {
    joint_snapshot::Feedback result;
    result.partner.fill(-1);
    if (robot_cfg_->urdf2motor_.size() != result.motors.size()) {
        return result;
    }
    result.initialized = is_init_.load();
    for (size_t joint = 0; joint < result.motors.size(); ++joint) {
        const auto index = robot_cfg_->urdf2motor_[joint];
        auto& row = result.motors[joint];
        row.id = motors_cfg_->motor_id_[index];
        if (!result.initialized) {
            row.status = "not_initialized";
            continue;
        }
        MotorDriver::Feedback feedback{};
        if (!motors_[index]->try_read_feedback(feedback)) {
            row.status = "frame_in_progress";
        } else if (feedback.timestamp_ns != 0) {
            row.stamp = feedback.timestamp_ns;
            row.raw_position = feedback.position - motors_cfg_->motor_zero_offset_[index];
            row.position = feedback.position * robot_cfg_->motor_sign_[index];
            row.velocity = feedback.velocity * robot_cfg_->motor_sign_[index];
            row.torque = feedback.torque * robot_cfg_->motor_sign_[index];
            row.status = "ok";
        }
    }
    for (size_t i = 0; i + 1 < close_chain_joint_idx_.size(); i += 2) {
        const int a = close_chain_joint_idx_[i];
        const int b = close_chain_joint_idx_[i + 1];
        result.partner[a] = b;
        result.partner[b] = a;
    }
    return result;
}

joint_snapshot::Target RobotInterface::read_snapshot_target() {
    std::unique_lock lock(snapshot_target_mutex_, std::try_to_lock);
    return lock.owns_lock() ? snapshot_target_ : joint_snapshot::Target{};
}

void RobotInterface::record_snapshot_target(
    const std::array<float, joint_snapshot::joint_count>& joint,
    const std::array<float, joint_snapshot::joint_count>& motor, const char* source) {
    if (motor_target_.size() != joint.size()) {
        return;
    }
    std::unique_lock lock(snapshot_target_mutex_, std::try_to_lock);
    if (lock.owns_lock()) {
        snapshot_target_.joint = joint;
        snapshot_target_.motor = motor;
        snapshot_target_.source = source;
        snapshot_target_.stamp = monotonic_ns();
    }
}

void RobotInterface::invalidate_snapshot_target() {
    std::scoped_lock lock(snapshot_target_mutex_);
    snapshot_target_.stamp = 0;
}

void RobotInterface::read_can_rx_times(std::vector<uint64_t>& times) const {
    size_t motor = 0;
    for (size_t i = 0; i < times.size(); ++i) {
        uint64_t latest = 0;
        for (long j = 0; j < motors_cfg_->motor_num_[i]; ++j, ++motor) {
            latest = std::max(latest, motors_[motor]->get_motor_timestamp());
        }
        times[i] = latest;
    }
}

void RobotInterface::cache_motor_feedback() {
    for (size_t i = 0; i < motor_feedback_.size(); ++i) {
        const auto stamp = snapshot_joint_stamps_valid_ ? snapshot_joint_stamps_[i] : 0;
        motor_feedback_[i] = {joint_q_[i], joint_vel_[i], joint_tau_[i], stamp};
    }
}

void RobotInterface::apply_action(std::vector<float> action) {
    if(!is_init_.load()){
        return;
    }

    const auto checkpoint = [this](uint64_t stage) {
        control_checkpoint_.store((monotonic_ns() << 4) | stage, std::memory_order_relaxed);
    };

    std::array<float, joint_snapshot::joint_count> joint_target;
    joint_target.fill(joint_snapshot::missing);
    if (action.size() == joint_target.size()) {
        std::copy(action.begin(), action.end(), joint_target.begin());
    }

    {
        std::unique_lock<std::mutex> lock(joint_mutex_);
        snapshot_joint_stamps_valid_ = false;
        exec_motors_parallel([this](std::shared_ptr<MotorDriver>& motor, int idx) {
            const bool snapshot_supported = joint_q_.size() == snapshot_joint_stamps_.size();
            const auto sequence = snapshot_supported ? motor->feedback_sequence() : 0;
            joint_q_[motor2urdf_[idx]] = motor->get_motor_pos() * robot_cfg_->motor_sign_[idx];
            joint_vel_[motor2urdf_[idx]] = motor->get_motor_spd() * robot_cfg_->motor_sign_[idx];
            joint_tau_[motor2urdf_[idx]] = motor->get_motor_current() * robot_cfg_->motor_sign_[idx];
            joint_time_[motor2urdf_[idx]] = motor->get_motor_timestamp();
            if (snapshot_supported) {
                snapshot_joint_stamps_[motor2urdf_[idx]] =
                    sequence % 2 == 0 && sequence == motor->feedback_sequence()
                    ? joint_time_[motor2urdf_[idx]] : 0;
            }
            if (motor->get_response_count() > offline_threshold_) {
                throw std::runtime_error("Motor id " + std::to_string(motors_cfg_->motor_id_[idx]) + " offline");
            }
        });

        motor_feedback_copy_ns_ = monotonic_ns();
        checkpoint(1);
        snapshot_joint_stamps_valid_ = joint_q_.size() == snapshot_joint_stamps_.size();
        cache_motor_feedback();

        checkpoint(2); // Motor current CSV, including flush.
        if constexpr (log_motor_csv_) {
            if(motorcur_file_.is_open()){
                for (size_t i = 0; i < motors_.size(); ++i) {
                    motorcur_file_ << joint_tau_[i];
                    if(i < motors_.size() - 1){
                        motorcur_file_ << ",";
                    }else{
                        motorcur_file_ << std::endl;
                    }
                }
            }
        }
        checkpoint(3); // Motor position CSV, including flush.
        if constexpr (log_motor_csv_) {
            if(motorpos_file_.is_open()){
                for (size_t i = 0; i < motors_.size(); ++i) {
                    motorpos_file_ << joint_q_[i];
                    if(i < motors_.size() - 1){
                        motorpos_file_ << ",";
                    }else{
                        motorpos_file_ << std::endl;
                    }
                }
            }
        }

        checkpoint(4); // Feedback FK.
        // 足首のフィードバックを関節座標へ変換する。
        if (!close_chain_joint_idx_.empty()){
            Eigen::VectorXd q(2), vel(2), tau(2);
            int idx1 = close_chain_joint_idx_[0];
            int idx2 = close_chain_joint_idx_[1];
            q << joint_q_[idx1], joint_q_[idx2];
            vel << joint_vel_[idx1], joint_vel_[idx2];
            tau << joint_tau_[idx1], joint_tau_[idx2];
            ankle_decouple_->get_forwardQVT(q, vel, tau, true);
            joint_q_[idx1] = q[0];
            joint_q_[idx2] = q[1];
            joint_vel_[idx1] = vel[0];
            joint_vel_[idx2] = vel[1];
            joint_tau_[idx1] = tau[0];
            joint_tau_[idx2] = tau[1];
        //     tau << robot_cfg_->kp_[close_chain_motor_idx_[0]] * (action[idx1] - q[0]) + robot_cfg_->kd_[close_chain_motor_idx_[0]] * (0.0f - vel[0]),
        //     robot_cfg_->kp_[close_chain_motor_idx_[1]] * (action[idx2] - q[1]) + robot_cfg_->kd_[close_chain_motor_idx_[1]] * (0.0f - vel[1]);
        //     ankle_decouple_->get_decoupleQVT(q, vel, tau, true);
        //     action[idx1] = tau[0];
        //     action[idx2] = tau[1];

            idx1 = close_chain_joint_idx_[2];
            idx2 = close_chain_joint_idx_[3];
            q << joint_q_[idx1], joint_q_[idx2];
            vel << joint_vel_[idx1], joint_vel_[idx2];
            tau << joint_tau_[idx1], joint_tau_[idx2];
            ankle_decouple_->get_forwardQVT(q, vel, tau, false);
            joint_q_[idx1] = q[0];
            joint_q_[idx2] = q[1];
            joint_vel_[idx1] = vel[0];
            joint_vel_[idx2] = vel[1];
            joint_tau_[idx1] = tau[0];
            joint_tau_[idx2] = tau[1];
        //     tau << robot_cfg_->kp_[close_chain_motor_idx_[2]] * (action[idx1] - q[0]) + robot_cfg_->kd_[close_chain_motor_idx_[2]] * (0.0f - vel[0]),
        //     robot_cfg_->kp_[close_chain_motor_idx_[3]] * (action[idx2] - q[1]) + robot_cfg_->kd_[close_chain_motor_idx_[3]] * (0.0f - vel[1]);
        //     ankle_decouple_->get_decoupleQVT(q, vel, tau, false);
        //     action[idx1] = tau[0];
        //     action[idx2] = tau[1];

            if (snapshot_joint_stamps_valid_) {
                // A converted ankle observation depends on both actuator frames.
                for (size_t side = 0; side < 2; ++side) {
                    const int a = close_chain_joint_idx_[2 * side];
                    const int b = close_chain_joint_idx_[2 * side + 1];
                    const auto stamp = std::min(snapshot_joint_stamps_[a], snapshot_joint_stamps_[b]);
                    snapshot_joint_stamps_[a] = snapshot_joint_stamps_[b] = stamp;
                }
            }
        }
        checkpoint(5); // Position target bounds and IK.
        if (!close_chain_joint_idx_.empty()){
            Eigen::VectorXd q(2), vel(2), tau(2);
            int idx1 = close_chain_joint_idx_[0];
            int idx2 = close_chain_joint_idx_[1];
            // check_ankle_angle(action[idx1], action[idx2], true);
            Eigen::Vector2d left_ankle_posture(action[idx1], action[idx2]);
            if(!ankle_decouple_->isInsidePolygon(left_ankle_posture, true)){
                std::cout << "\033[31mLeft ankle posture is outside the allowed range.\033[0m" << std::endl;
                Eigen::Vector2d nearest = ankle_decouple_->closestPointOnPolygon(left_ankle_posture, true);
                std::cout << "Outside\n";
                std::cout << "Nearest = " << nearest.transpose() << std::endl;
                action[idx1] = nearest.x();
                action[idx2] = nearest.y();
            }
            if (action.size() == joint_target.size()) {
                joint_target[idx1] = action[idx1];
                joint_target[idx2] = action[idx2];
            }
            q << action[idx1], action[idx2];
            ankle_decouple_->get_decoupleQVT(q, vel, tau, true);
            action[idx1] = q[0];
            action[idx2] = q[1];
            
            idx1 = close_chain_joint_idx_[2];
            idx2 = close_chain_joint_idx_[3];
            // check_ankle_angle(action[idx1], action[idx2], false);
            Eigen::Vector2d right_ankle_posture(action[idx1], action[idx2]);
            if(!ankle_decouple_->isInsidePolygon(right_ankle_posture, false)){
                std::cout << "\033[34mRight ankle posture is outside the allowed range.\033[0m" << std::endl;
                Eigen::Vector2d nearest = ankle_decouple_->closestPointOnPolygon(right_ankle_posture, false);
                std::cout << "Outside\n";
                std::cout << "Nearest = " << nearest.transpose() << std::endl;
                action[idx1] = nearest.x();
                action[idx2] = nearest.y();
            }
            if (action.size() == joint_target.size()) {
                joint_target[idx1] = action[idx1];
                joint_target[idx2] = action[idx2];
            }
            q << action[idx1], action[idx2];
            ankle_decouple_->get_decoupleQVT(q, vel, tau, false);
            action[idx1] = q[0];
            action[idx2] = q[1];
        }
    }

    checkpoint(6); // Target storage under motors_mutex_.
    {
        std::unique_lock<std::mutex> lock(motors_mutex_);
        for (size_t i = 0; i < motor_target_.size(); i++){
            motor_target_[i] = action[motor2urdf_[i]];
        }
    }

    std::array<float, joint_snapshot::joint_count> sent_motor{};
    checkpoint(7); // Motor workers enqueue the commands.
    exec_motors_parallel([this, &sent_motor](std::shared_ptr<MotorDriver>& motor, int idx) {
        // 足首はトルク制御になっているが、テスト用にすべて位置制御にする。
        // if (std::find(close_chain_motor_idx_.begin(), close_chain_motor_idx_.end(), idx) == close_chain_motor_idx_.end()){
        //     motor->motor_mit_cmd(motor_target_[idx] * robot_cfg_->motor_sign_[idx], 0.0f, robot_cfg_->kp_[idx], robot_cfg_->kd_[idx], 0.0f);
        // } else {
        //     motor->motor_mit_cmd(0.0f, 0.0f, 0.0f, 0.0f, motor_target_[idx] * robot_cfg_->motor_sign_[idx]);
        // }
        const float target = motor_target_[idx] * robot_cfg_->motor_sign_[idx];
        if (motor_target_.size() == sent_motor.size()) {
            sent_motor[motor2urdf_[idx]] = target;
        }
        motor->motor_mit_cmd(target, 0.0f, robot_cfg_->kp_[idx], robot_cfg_->kd_[idx], 0.0f);
    });
    checkpoint(8); // Motor workers returned.
    record_snapshot_target(joint_target, sent_motor, "control");
    checkpoint(9); // apply_action is about to return.
}

void RobotInterface::test_action() {
    float left_ankle_pitch, left_ankle_roll, right_ankle_pitch, right_ankle_roll;
    bool ik_valid = true;  // ik成功ならtrue
    if(!is_init_.load()){
        return;
    }

    {
        std::unique_lock<std::mutex> lock(joint_mutex_);
        snapshot_joint_stamps_valid_ = false;
        exec_motors_parallel([this](std::shared_ptr<MotorDriver>& motor, int idx) {
            joint_q_[motor2urdf_[idx]] = motor->get_motor_pos() * robot_cfg_->motor_sign_[idx];
            joint_vel_[motor2urdf_[idx]] = motor->get_motor_spd() * robot_cfg_->motor_sign_[idx];
            joint_tau_[motor2urdf_[idx]] = motor->get_motor_current() * robot_cfg_->motor_sign_[idx];
            if (motor->get_response_count() > offline_threshold_) {
                throw std::runtime_error("Motor id " + std::to_string(motors_cfg_->motor_id_[idx]) + " offline");
            }
        });

        cache_motor_feedback();
        left_ankle_pitch = joint_q_[16]; // left arm elbow
        left_ankle_roll = -joint_q_[17];  // left arm yaw 
        right_ankle_pitch = joint_q_[21]; // right arm elbow
        right_ankle_roll = -joint_q_[22];  // right arm yaw 
    }

    {
        std::unique_lock<std::mutex> lock(motors_mutex_);
        {
        for (size_t i = 0; i < motor_target_.size(); i++){
            motor_target_[i] = joint_q_[motor2urdf_[i]];    // 受信した現在角度をターゲットにする
        }
        // 腕の転写テスト
        // float sign_[5] = {1, -1, -1, 1, -1};
        // for (size_t i = 13; i < 18; i++){
        //     motor_target_[i] = motor_target_[i + 5] * sign_[i - 13];
        // }

        // 足の転写テスト
        // float sign_[6] = {1, -1, -1, 1, 1, 1};
        // for (size_t i = 0; i < 6; i++){
        //     motor_target_[i] = motor_target_[i + 6] * sign_[i];
        // }

        Eigen::Vector2d left_target, right_target;
        bool left_outside = false, right_outside = false;
        // 足首テスト
        if (!close_chain_joint_idx_.empty()){
            Eigen::VectorXd q(2), vel(2), tau(2);
            Eigen::Vector2d left_ankle_posture(left_ankle_pitch, left_ankle_roll);
            if(!ankle_decouple_->isInsidePolygon(left_ankle_posture, true)){
                left_outside = true;
                Eigen::Vector2d nearest = ankle_decouple_->closestPointOnPolygon(left_ankle_posture, true);
                left_ankle_pitch = nearest.x();
                left_ankle_roll = nearest.y();
            }
            int idx1 = close_chain_joint_idx_[0];
            int idx2 = close_chain_joint_idx_[1];
            q << left_ankle_pitch, left_ankle_roll;
            ik_valid = ankle_decouple_->get_decoupleQVT(q, vel, tau, true);
            motor_target_[idx1] = q[0];
            motor_target_[idx2] = q[1];
            left_target = q;

            Eigen::Vector2d right_ankle_posture(right_ankle_pitch, right_ankle_roll);
            if(!ankle_decouple_->isInsidePolygon(right_ankle_posture, false)){
                right_outside = true;
                Eigen::Vector2d nearest = ankle_decouple_->closestPointOnPolygon(right_ankle_posture, false);
                right_ankle_pitch = nearest.x();
                right_ankle_roll = nearest.y();
            }
            idx1 = close_chain_joint_idx_[2];
            idx2 = close_chain_joint_idx_[3];
            q << right_ankle_pitch, right_ankle_roll;
            vel << 0, 0;
            tau << 0, 0;
            ik_valid = ik_valid && ankle_decouple_->get_decoupleQVT(q, vel, tau, false);
            motor_target_[idx1] = q[0];
            motor_target_[idx2] = q[1];
            right_target = q;
        }
        //足首roll/pitch モニター
        const bool motor_limited = check_motors_angle();
        if (!close_chain_joint_idx_.empty()){
            Eigen::VectorXd q(2), vel(2), tau(2);
            int idx1 = close_chain_joint_idx_[0];
            int idx2 = close_chain_joint_idx_[1];
            q[0] = motor_target_[idx1];
            q[1] = motor_target_[idx2];
            ankle_decouple_->get_forwardQVT(q, vel, tau, true);
            const Eigen::Vector2d left_fk = q;
            idx1 = close_chain_joint_idx_[2];
            idx2 = close_chain_joint_idx_[3];
            q[0] = motor_target_[idx1];
            q[1] = motor_target_[idx2];
            ankle_decouple_->get_forwardQVT(q, vel, tau, false);
            const auto now = std::chrono::steady_clock::now();
            static thread_local auto last_display = std::chrono::steady_clock::time_point{};
            static const bool terminal = isatty(STDOUT_FILENO);
            const auto elapsed = now - last_display;
            const auto interval = terminal ? std::chrono::milliseconds(100) : std::chrono::milliseconds(1000);
            if (elapsed >= interval) {
                const bool redraw = terminal && elapsed < std::chrono::seconds(1);
                const char* clear = terminal ? "\r\033[2K" : "";
                std::cout << fmt::format(
                    "{}{}L test P{:+.4f} R{:+.4f}  j5 {:+.4f} j6 {:+.4f}{}\n"
                    "{}R test P{:+.4f} R{:+.4f} j11 {:+.4f} j12 {:+.4f}{}\n"
                    "{}L cmd FK P{:+.4f} R{:+.4f}{}\n"
                    "{}R cmd FK P{:+.4f} R{:+.4f}\n",
                    redraw ? "\033[4F" : "",
                    clear, left_ankle_pitch, left_ankle_roll, left_target[0], left_target[1],
                    left_outside ? " [range]" : "",
                    clear, right_ankle_pitch, right_ankle_roll, right_target[0], right_target[1],
                    right_outside ? " [range]" : "",
                    clear, left_fk[0], left_fk[1], motor_limited ? " [motor limit]" : "",
                    clear, q[0], q[1]) << std::flush;
                last_display = now;
            }
        }
        }
    }
    if(ik_valid){
        std::array<float, joint_snapshot::joint_count> sent_motor{};
        exec_motors_parallel([this, &sent_motor](std::shared_ptr<MotorDriver>& motor, int idx) {
            const float target = motor_target_[idx] * robot_cfg_->motor_sign_[idx];
            if (motor_target_.size() == sent_motor.size()) {
                sent_motor[motor2urdf_[idx]] = target;
            }
            motor->motor_mit_cmd(target, 0.0f, robot_cfg_->kp_[idx], robot_cfg_->kd_[idx], 0.0f);
        });
        std::array<float, joint_snapshot::joint_count> joint_target;
        joint_target.fill(joint_snapshot::missing);
        record_snapshot_target(joint_target, sent_motor, "test_motor_only");
    }else{
        throw std::runtime_error("ankle IK error");
    }
}

void RobotInterface::reset_joints(std::vector<double> joint_default_angle) {
    invalidate_snapshot_target();
    std::array<float, joint_snapshot::joint_count> joint_target;
    joint_target.fill(joint_snapshot::missing);
    if (joint_default_angle.size() == joint_target.size()) {
        std::copy(joint_default_angle.begin(), joint_default_angle.end(), joint_target.begin());
    }
    if (!close_chain_joint_idx_.empty()){
        Eigen::VectorXd q(2), vel(2), tau(2);
        int idx1 = close_chain_joint_idx_[0];
        int idx2 = close_chain_joint_idx_[1];
        q << joint_default_angle[idx1], joint_default_angle[idx2];
        ankle_decouple_->get_decoupleQVT(q, vel, tau, true);
        joint_default_angle[idx1] = q[0];
        joint_default_angle[idx2] = q[1];

        idx1 = close_chain_joint_idx_[2];
        idx2 = close_chain_joint_idx_[3];
        q << joint_default_angle[idx1], joint_default_angle[idx2];
        ankle_decouple_->get_decoupleQVT(q, vel, tau, false);
        joint_default_angle[idx1] = q[0];
        joint_default_angle[idx2] = q[1];
    }

    {
        std::unique_lock<std::mutex> lock(motors_mutex_);
        for (size_t i = 0; i < motor_target_.size(); i++){
            motor_target_[i] = joint_default_angle[motor2urdf_[i]];
        }
    }

    constexpr float kUpdatePeriod = 0.1f;   // 100 ms
    constexpr float kRampTime     = 2.0f;   // 2 秒
    // 最大Kpを取得
    float max_kp = *std::max_element(robot_cfg_->kp_.begin(), robot_cfg_->kp_.end());
    float dev_ = std::max(1.0f, max_kp / 20.0f);    // 最大Kpの初期値が20になるような除数
    float dev_step = (dev_ - 1.0f) * kUpdatePeriod / kRampTime;
    while(dev_ >= 1.0){
        std::array<float, joint_snapshot::joint_count> sent_motor{};
        exec_motors_parallel([this, &dev_, &sent_motor](std::shared_ptr<MotorDriver>& motor, int idx) {
            const float target = motor_target_[idx] * robot_cfg_->motor_sign_[idx];
            if (motor_target_.size() == sent_motor.size()) {
                sent_motor[motor2urdf_[idx]] = target;
            }
            motor->motor_mit_cmd(target, 0.0f, robot_cfg_->kp_[idx]/dev_, robot_cfg_->kd_[idx], 0.0f);
        });
        record_snapshot_target(joint_target, sent_motor, "reset");
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        dev_ -= dev_step;
        std::cout << "dev_ = " << dev_ << std::endl;
    }
}

void RobotInterface::relax_joints() {
    invalidate_snapshot_target();
    refresh_joints();
    std::vector<double> joint_angle(joint_q_.size());
    std::copy(joint_q_.begin(), joint_q_.end(), joint_angle.begin());
    if (!close_chain_joint_idx_.empty()){
        Eigen::VectorXd q(2), vel(2), tau(2);
        int idx1 = close_chain_joint_idx_[0];
        int idx2 = close_chain_joint_idx_[1];
        q << joint_angle[idx1], joint_angle[idx2];
        ankle_decouple_->get_decoupleQVT(q, vel, tau, true);
        joint_angle[idx1] = q[0];
        joint_angle[idx2] = q[1];

        idx1 = close_chain_joint_idx_[2];
        idx2 = close_chain_joint_idx_[3];
        q << joint_angle[idx1], joint_angle[idx2];
        ankle_decouple_->get_decoupleQVT(q, vel, tau, false);
        joint_angle[idx1] = q[0];
        joint_angle[idx2] = q[1];
    }
    float max_kp = *std::max_element(robot_cfg_->kp_.begin(), robot_cfg_->kp_.end());
    float dev_ = std::max(1.0f, max_kp / 20.0f);    // 最大Kpの初期値が20になるような除数
    exec_motors_parallel([this, &joint_angle, &dev_](std::shared_ptr<MotorDriver>& motor, int idx) {
        motor->motor_mit_cmd(joint_angle[idx] * robot_cfg_->motor_sign_[idx], 0.0f, robot_cfg_->kp_[idx]/dev_, robot_cfg_->kd_[idx], 0.0f);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));
}

void RobotInterface::refresh_joints() {
    {
        std::unique_lock<std::mutex> lock(joint_mutex_);
        exec_motors_parallel([this](std::shared_ptr<MotorDriver>& motor, int idx) {
            motor->refresh_motor_status();
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        snapshot_joint_stamps_valid_ = false;
        exec_motors_parallel([this](std::shared_ptr<MotorDriver>& motor, int idx) {
            joint_q_[motor2urdf_[idx]] = motor->get_motor_pos() * robot_cfg_->motor_sign_[idx];
            joint_vel_[motor2urdf_[idx]] = motor->get_motor_spd() * robot_cfg_->motor_sign_[idx];
            joint_tau_[motor2urdf_[idx]] = motor->get_motor_current() * robot_cfg_->motor_sign_[idx];
        });

        cache_motor_feedback();
        if (!close_chain_joint_idx_.empty()) {
            Eigen::VectorXd q(2), vel(2), tau(2);
            int idx1 = close_chain_joint_idx_[0];
            int idx2 = close_chain_joint_idx_[1];
            q << joint_q_[idx1], joint_q_[idx2];
            vel << joint_vel_[idx1], joint_vel_[idx2];
            tau << joint_tau_[idx1], joint_tau_[idx2];
            ankle_decouple_->get_forwardQVT(q, vel, tau, true);
            joint_q_[idx1] = q[0];
            joint_q_[idx2] = q[1];
            joint_vel_[idx1] = vel[0];
            joint_vel_[idx2] = vel[1];
            joint_tau_[idx1] = tau[0];
            joint_tau_[idx2] = tau[1];

            idx1 = close_chain_joint_idx_[2];
            idx2 = close_chain_joint_idx_[3];
            q << joint_q_[idx1], joint_q_[idx2];
            vel << joint_vel_[idx1], joint_vel_[idx2];
            tau << joint_tau_[idx1], joint_tau_[idx2];
            ankle_decouple_->get_forwardQVT(q, vel, tau, false);
            joint_q_[idx1] = q[0];
            joint_q_[idx2] = q[1];
            joint_vel_[idx1] = vel[0];
            joint_vel_[idx2] = vel[1];
            joint_tau_[idx1] = tau[0];
            joint_tau_[idx2] = tau[1];
        }
    }
}

void RobotInterface::set_zeros() {
    invalidate_snapshot_target();
    exec_motors_parallel([](std::shared_ptr<MotorDriver>& motor, int idx) {
        motor->set_motor_zero();
    });
}

void RobotInterface::clear_errors() {
    exec_motors_parallel([](std::shared_ptr<MotorDriver>& motor, int idx) {
        motor->clear_motor_error();
    });
}

void RobotInterface::init_motors() {
    invalidate_snapshot_target();
    exec_motors_parallel([](std::shared_ptr<MotorDriver>& motor, int idx) {
        motor->init_motor();
    });
    is_init_.store(true);
}

void RobotInterface::deinit_motors() {
    invalidate_snapshot_target();
    relax_joints();
    exec_motors_parallel([](std::shared_ptr<MotorDriver>& motor, int idx) {
        motor->deinit_motor();
    });
    is_init_.store(false);
}

void RobotInterface::exec_motors_parallel(const std::function<void(std::shared_ptr<MotorDriver>&, int)>& cmd_func) {
    std::unique_lock<std::mutex> lock(motors_mutex_);
    std::vector<std::function<void()>> tasks;
    size_t count = 0;
    
    for (size_t i = 0; i < motors_cfg_->motor_interface_.size(); ++i) {
        size_t num_motors = motors_cfg_->motor_num_[i];
        size_t start_idx = count;
        tasks.push_back([this, start_idx, num_motors, cmd_func]() {
            for (size_t j = 0; j < num_motors; ++j) {
                size_t idx = start_idx + j;
                cmd_func(motors_[idx], idx); 
            }
        });
        count += num_motors;
    }
    thread_pool_->run_parallel(tasks);
}

bool RobotInterface::check_motors_angle(){
    bool limited = false;
    for(int i = 0; i < motor_target_.size(); i++){
        if(motor_target_[i] < joint_limits_[i * 2]) {
            limited = true;
            motor_target_[i] = joint_limits_[i * 2];
        }
        else if(motor_target_[i] > joint_limits_[i * 2 + 1]){
            limited = true;
            motor_target_[i] = joint_limits_[i * 2 + 1];
        }
    }
    return limited;
}

void RobotInterface::check_ankle_angle(float &pitch, float &roll, bool leftLegFlag){
    int side;
    string side_str;
    if(leftLegFlag){
        side = 0;
        side_str = "left";
     }else{
        side = 1;
        side_str = "right";
     }
    if(pitch < robot_cfg_->ankle_limit_[0 + side * 4]){
        std::cout << side_str << " pitch limit lower " << pitch << " -> " << robot_cfg_->ankle_limit_[0 + side *4] << std::endl;
        pitch = robot_cfg_->ankle_limit_[0 + side *4];
    }
    if(pitch > robot_cfg_->ankle_limit_[1 + side * 4]){
        std::cout << side_str << " pitch limit over " << pitch << " -> " << robot_cfg_->ankle_limit_[1 + side *4] << std::endl;
        pitch = robot_cfg_->ankle_limit_[1 + side *4];
    }
    if(roll < robot_cfg_->ankle_limit_[2 + side * 4]){
        std::cout << side_str << " roll limit lower " << roll << " -> " << robot_cfg_->ankle_limit_[2 + side *4] << std::endl;
        roll = robot_cfg_->ankle_limit_[2 + side *4];
    }
    if(roll > robot_cfg_->ankle_limit_[3 + side * 4]){
        std::cout << side_str << " roll limit over " << roll << " -> " << robot_cfg_->ankle_limit_[3 + side *4] << std::endl;
        roll = robot_cfg_->ankle_limit_[3 + side *4];
    }
}
