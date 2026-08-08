#include "ini.h"

#include "hotpp-calc.h"
#include "task-manager.h"

#include "CLI11.hpp"

// FRAG_BATCH_SIZE环境变量控制批次大小
// FRAG_MAX_WEIGHT控制并发权重大小
// FRAG_MAX_WORKER控制并发模型数量

int main(int argc, char *argv[]) {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    CLI::App app{"HotPP Multi-GPU Calculation Client with Load Balancing"};

    int client_idx = 0;
    std::string ini_path;
    std::string model_prefix;
    std::string fp_precision = "fp32";
    std::string device_string = "CUDA";

    app.add_option("--input", ini_path, "Input file for dynamics")
        ->required()
        ->check(CLI::ExistingFile);
    app.add_option("--model-prefix", model_prefix, "Models prefix path")
        ->required();
    app.add_option("--precision", fp_precision,
                   "Calculation float precision: fp32 or fp64");
    app.add_option("--device", device_string,
                   "Platform: CPU or CUDA (multi-GPU supported)");
    CLI11_PARSE(app, argc, argv);

    // 解析INI文件
    const toolkit::INI_V2 ini(ini_path);
    // 确定socket路径
    const std::string socket_path = ini.client_socket;
    // 解析氨基酸类型
    const std::vector<Amino> amino_types = PrepareAminoTypes(ini_path);
    // 设置数据类型
    torch::ScalarType dtype =
        fp_precision == "fp32" ? torch::kFloat32 : torch::kFloat64;

    // 创建任务管理器
    std::unique_ptr<TaskManager> task_manager;
    try {
        task_manager =
            std::make_unique<TaskManager>(model_prefix, dtype, amino_types);
    } catch (const std::exception &e) {
        std::cerr << "Failed to initialize TaskManager: " << e.what()
                  << std::endl;
        return 1;
    }

    // 连接到服务器
    const int connect_fd = uds::client::ConnectServer(socket_path);
    if (connect_fd < 0) {
        std::cerr << "Failed to connect to server at " << socket_path
                  << std::endl;
        return 1;
    }

    std::string client_name = "CLIENT-MULTI-" + std::to_string(client_idx);
    const bool send_success =
        uds::Sendui32(connect_fd, client_name, uds::STATUS_NORMAL);
    if (!send_success) {
        std::cerr << "Failed to send initialization signal to server"
                  << std::endl;
        close(connect_fd);
        return -1;
    }
    std::cout << "Connected to server, ready for computation..." << std::endl;

    bool run = true;
    while (run) {
        uds::ui32 command = -1;
        const bool ok_ = uds::Receiveui32(connect_fd, client_name, command);
        if (ok_ == false) {
            std::cerr << client_name << ": receive command signal failed."
                      << std::endl;
            break;
        }

        if (command == uds::STATUS_TERMINAL) {
            std::cout << client_name << ": received termination signal."
                      << std::endl;
            break;
        }

        uds::ui32 all_batch = 0;
        const bool ok__ = uds::Receiveui32(connect_fd, client_name, all_batch);
        if (!ok__) {
            std::cerr << client_name << ": failed to receive batch count."
                      << std::endl;
            break;
        }

        if (all_batch == 0) {
            std::cout << client_name << ": received empty batch, skipping."
                      << std::endl;
            continue;
        }

        // 接收输入数据
        std::vector<uds::InputMessage> inputs(all_batch);
        for (int i = 0; i < all_batch; ++i) {
            uds::client::ReceiveInput(connect_fd, client_name, inputs[i]);
        }

        std::vector<uds::OutputMessage> outputs;
        try {
            outputs =
                task_manager->ProcessBatch(std::move(inputs), amino_types);
        } catch (const std::exception &e) {
            std::cerr << "Error during batch prediction: " << e.what()
                      << std::endl;
            // 创建空结果以避免崩溃
            outputs.resize(inputs.size());
            for (size_t i = 0; i < outputs.size(); ++i) {
                outputs[i].n = 0; // inputs已被移动，无法访问
                outputs[i].energy = 0.0;
                outputs[i].force.clear();
            }
        }

        for (auto &output : outputs) {
            uds::client::SendOutput(connect_fd, client_name, std::move(output));
        }
    }

    close(connect_fd);
    std::cout << client_name << ": disconnected from server." << std::endl;

    return 0;
}
