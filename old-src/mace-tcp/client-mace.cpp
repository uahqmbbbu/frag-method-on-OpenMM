#include "calc-batch.h"
#include "unit.h"

#define SERVER_CLIENT_CXX_IMPLEMENT
#include "ipc.h"

#include "CLI11.hpp"

#include <c10/core/DeviceType.h>
#include <torch/types.h>

constexpr const char *SERVER_IP = "127.0.0.1";
const ipc::ui8 LOCAL_ENDIAN = ipc::LocalEndianness();

ipc::ClientConfig config;
bool swap;
std::string client_name;
int model_threads;
std::string model_path;

auto ModelCalc(torch::jit::Module model, GPUCalcBuffer &buffer, const int64_t n,
               const std::vector<std::vector<int>> &z,
               const std::vector<std::vector<double>> &pos,
               c10::Dict<std::string, torch::Tensor> &data)
    -> std::vector<ipc::OutputMessage>;

int main(int argc, char *argv[]) {
    CLI::App app{"MACE Batch Calculation Client using CUDA"};

    int PORT = 12345;
    std::string fp_precision = "fp32";
    int batch_size;

    app.add_option("--port", PORT, "Port for server-client commute")
        ->required();
    app.add_option("--precision", fp_precision,
                   "Calculation float precision: fp32 or fp64")
        ->required();
    app.add_option("--batch", batch_size, "Calculation batch size")->required();
    CLI11_PARSE(app, argc, argv);

    // 连接到服务器
    const int connect_fd = ipc::client::ConnectServer(SERVER_IP, PORT);
    if (connect_fd < 0) return 1;
    ipc::SetTCPNoDelay(connect_fd, "CLIENT");

    torch::Device device = torch::kCUDA;
    torch::jit::Module model;
    float r_max = 6.0;
    torch::Tensor z_table;
    auto z_map_cpu = torch::full({119}, -1, torch::kInt64);
    torch::ScalarType dtype =
        fp_precision == "fp32" ? torch::kFloat32 : torch::kFloat64;
    int64_t num_classes = 0;

    auto prepare_model = [&]() -> void {
        try {
            model = torch::jit::load(model_path);
            std::cout << "Load Model SUCCESS.\n";
        } catch (const c10::Error &e) {
            std::cerr << "Load Model FAIL.\n";
            return;
        }

        auto r_max_attr = model.attr("r_max");
        r_max = r_max_attr.toTensor().item<float>();
        z_table = model.attr("atomic_numbers").toTensor();
        auto z_table_acc = z_table.accessor<int64_t, 1>();
        for (int64_t i = 0; i < z_table.size(0); ++i) {
            z_map_cpu[z_table_acc[i]] = i;
        }
        num_classes = z_table.size(0);

        std::cout << "Model r_max: " << r_max << "\n";
        std::cout << "Model z_table: \n" << z_table << "\n";
        std::cout << "Calc fp precision: " << dtype << "\n";
        std::cout << "Calc batch size: " << batch_size << "\n";
        std::cout << std::flush;

        model.to(device, dtype);
        model.eval();
    };

    auto Init = [&]() -> void {
        const bool config_success =
            ipc::client::ReceiveInitConfig(connect_fd, config, LOCAL_ENDIAN);
        if (!config_success) return;
        bool swap = config.swap;

        client_name = "CLIENT " + std::to_string(config.idx);
        model_threads = config.model_threads;
        model_path = config.model_path;
        prepare_model();

        const bool send_success =
            ipc::Sendui32(connect_fd, client_name, ipc::STATUS_NORMAL);
        if (!send_success) return;
    };

    Init();

    GPUCalcBuffer buffer(device, dtype, num_classes, z_map_cpu, r_max,
                         batch_size);
    c10::Dict<std::string, torch::Tensor> data;

    int64_t batch_n = 0;
    std::vector<std::vector<int>> batch_z;
    std::vector<std::vector<double>> batch_pos;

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
                      << ipc::STATUS_TERMINAL << " (TERMINAL).\n "
                      << std::flush;
            break;
        }

        ipc::ui32 all_batch = 0;
        const bool ok__ = ipc::Receiveui32(connect_fd, client_name, all_batch);

        std::vector<ipc::InputMessage> inputs(all_batch);
        for (int i = 0; i < all_batch; ++i) {
            ipc::client::ReceiveInput(connect_fd, client_name, inputs[i], swap);
            _Pragma("omp simd") for (int _tmp = 0;
                                     _tmp < inputs[i].coord.size(); ++_tmp) {
                inputs[i].coord[_tmp] *= toolkit::unit::NANOMETER2ANGSTROM;
            }
        }

        for (int i = 0; i < all_batch; ++i) {
            batch_n += inputs[i].n;
            batch_z.push_back(std::move(inputs[i].type));
            batch_pos.push_back(std::move(inputs[i].coord));
            if (batch_z.size() != batch_size and i != all_batch - 1) continue;
            std::vector<ipc::OutputMessage> outputs =
                ModelCalc(model, buffer, batch_n, batch_z, batch_pos, data);
            for (auto &output : outputs) {
                ipc::client::SendOutput(connect_fd, client_name,
                                        std::move(output), swap);
            }
            batch_n = 0.0;
            batch_z.clear();
            batch_pos.clear();
        }
    }
    close(connect_fd);

    return 0;
}

auto ModelCalc(torch::jit::Module model, GPUCalcBuffer &buffer, const int64_t n,
               const std::vector<std::vector<int>> &z,
               const std::vector<std::vector<double>> &pos,
               c10::Dict<std::string, torch::Tensor> &data)
    -> std::vector<ipc::OutputMessage> {
    update_buffer_batch(buffer, z, pos, data);
    auto outputs = model.forward({data}).toGenericDict();
    auto energy = outputs.at("energy").toTensor().narrow(0, 0, z.size());
    auto forces = outputs.at("forces").toTensor().narrow(0, 0, n);

    energy = energy * toolkit::unit::EV2KJ;
    forces = forces * toolkit::unit::EV_ANGSTROM2KJ_NANOMETER;

    auto energy_out = energy.to(torch::kCPU, torch::kFloat64).contiguous();
    auto forces_out = forces.to(torch::kCPU, torch::kFloat64).contiguous();

    std::vector<ipc::OutputMessage> results;
    outputs.reserve(z.size());

    double *energy_ptr = energy_out.data_ptr<double>();
    double *forces_ptr = forces_out.data_ptr<double>();

    int atom_offset = 0;
    for (std::size_t i = 0; i < z.size(); ++i) {
        ipc::OutputMessage msg;
        msg.n = static_cast<uint32_t>(z[i].size()); // 当前结构的原子数

        msg.energy = energy_ptr[i];

        // 提取力 (需要从 atom_offset 开始提取 3 * msg.n 个数据)
        int num_elements = msg.n * 3;
        msg.force.assign(forces_ptr + (atom_offset * 3),
                         forces_ptr + (atom_offset * 3) + num_elements);

        results.push_back(std::move(msg));

        // 累加原子偏移量，供下一个体系使用
        atom_offset += msg.n;
    }

    return results;
}
