#include "unit.h"
#define SERVER_CLIENT_CXX_IMPLEMENT
#include "ipc.h"

#include <deepmd/DeepPot.h>

constexpr const char *SERVER_IP = "127.0.0.1";
const ipc::ui8 LOCAL_ENDIAN = ipc::LocalEndianness();

ipc::ClientConfig config;
bool swap;
std::string client_name;
int model_threads;
std::string model_path;
std::vector<std::unique_ptr<deepmd::DeepPot>> models;

auto PrepareModel() -> void;
auto ModelCalc(deepmd::DeepPot *model, ipc::InputMessage &&input)
    -> ipc::OutputMessage;

int main(int argc, char *argv[]) {
    if (argc != 2) throw std::runtime_error("HELP: ./program port");
    const int PORT = std::stoi(argv[1]);

    // 连接到服务器
    const int connect_fd = ipc::client::ConnectServer(SERVER_IP, PORT);
    if (connect_fd < 0) return 1;
    ipc::SetTCPNoDelay(connect_fd, "CLIENT");

    // 获取config并初始化模型
    auto Init = [&]() -> void {
        const bool config_success =
            ipc::client::ReceiveInitConfig(connect_fd, config, LOCAL_ENDIAN);
        if (!config_success) return;
        bool swap = config.swap;

        client_name = "CLIENT " + std::to_string(config.idx);
        model_threads = config.model_threads;
        model_path = config.model_path;
        PrepareModel();

        const bool send_success =
            ipc::Sendui32(connect_fd, client_name, ipc::STATUS_NORMAL);
        if (!send_success) return;
    };
    Init();

    bool run = true;
    while (run) {
        ipc::ui32 command = -1;
        const bool ok_ = ipc::Receiveui32(connect_fd, client_name, command);
        if (ok_ == false) {
            std::cerr << client_name << ": receive command signal fail.\n";
            return 1;
        }
        if (command == ipc::STATUS_TERMINAL) {
            std::cout << client_name << ": receive command signal "
                      << ipc::STATUS_TERMINAL << " (TERMINAL).\n ";
            break;
        }

        ipc::ui32 batch_size = 0;
        const bool ok__ = ipc::Receiveui32(connect_fd, client_name, batch_size);

        std::vector<ipc::InputMessage> inputs(batch_size);
        for (int i = 0; i < batch_size; ++i) {
            ipc::client::ReceiveInput(connect_fd, client_name, inputs[i], swap);
        }

        for (int i = 0; i < batch_size; ++i) {
            ipc::OutputMessage output =
                ModelCalc(models[0].get(), std::move(inputs[i]));
            ipc::client::SendOutput(connect_fd, client_name, std::move(output),
                                    swap);
        }

        std::cout << std::flush;
    }
    close(connect_fd);
    return 0;
}

auto PrepareModel() -> void {
    models.clear();
    models.reserve(model_threads);

    for (int i = 0; i < model_threads; ++i) {
        try {
            models.emplace_back(std::make_unique<deepmd::DeepPot>(model_path));
            std::cout << "SUCCESS: Initialize Model: " << model_path
                      << std::endl;
        } catch (const std::exception &e) {
            std::cerr << "ERROR: Model path: " << model_path << std::endl;
            std::cerr << "OpenMMException: " << e.what() << std::endl;
        }
    }

    // 预热
    double energy_;
    std::vector<double> forces_, virial_;
    std::vector<double> coords_ = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    std::vector<int> types_ = {0, 1, 0};
    std::vector<double> cell_ = {30.0, 0.0, 0.0, 0.0, 30.0,
                                 0.0,  0.0, 0.0, 30.0};
    for (auto &model : models) {
        model->compute(energy_, forces_, virial_, coords_, types_, cell_);
    }

    std::cout << "SUCCESS: Initialize and heat Model!" << std::endl;
};

auto ModelCalc(deepmd::DeepPot *model, ipc::InputMessage &&input)
    -> ipc::OutputMessage {
    double energy;
    std::vector<double> forces, virial;

#pragma omp simd
    for (auto &c : input.coord) c *= toolkit::unit::NANOMETER2ANGSTROM;
#pragma omp simd
    for (auto &s : input.cell) s *= toolkit::unit::NANOMETER2ANGSTROM;

    model->compute(energy, forces, virial, input.coord, input.type, input.cell);

    energy *= toolkit::unit::EV2KJ;
#pragma omp simd
    for (auto &f : forces) f *= toolkit::unit::EV_ANGSTROM2KJ_NANOMETER;

    return {static_cast<ipc::ui32>(input.type.size()), energy, forces};
}
