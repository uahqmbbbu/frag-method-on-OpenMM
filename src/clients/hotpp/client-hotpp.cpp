#include "calc.h"

#include "CLI11.hpp"
#include <iomanip>

int main(int argc, char *argv[]) {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    CLI::App app{"HotPP Batch Calculation Client using CUDA"};

    int client_idx;
    std::string socket_path;
    std::string ini_path;
    std::string model_prefix;
    std::string fp_precision = "fp32";
    std::string device_string = "CPU";

    app.add_option("--socket", socket_path,
                   "Socket file for server-client commute")
        ->required();
    app.add_option("--input", ini_path, "Input file for dynamics")
        ->required()
        ->check(CLI::ExistingFile);
    app.add_option("--model-prefix", model_prefix, "Models Prefix")->required();
    app.add_option("--precision", fp_precision,
                   "Calculation float precision: fp32 or fp64");
    app.add_option("--device", device_string, "Platform: CPU or CUDA");
    CLI11_PARSE(app, argc, argv);

    std::vector<Amino> amino_types = PrepareAminoTypes(ini_path);
    // DumpAminos(amino_types);

    torch::Device device = device_string == "CUDA" ? torch::kCUDA : torch::kCPU;
    torch::ScalarType dtype =
        fp_precision == "fp32" ? torch::kFloat32 : torch::kFloat64;
    auto [models, cutoffs] = PrepareModels(model_prefix, device, dtype);

    // 连接到服务器
    const int connect_fd = uds::client::ConnectServer(socket_path);
    if (connect_fd < 0) return 1;

    std::string client_name = "CLIENT " + std::to_string(client_idx);
    const bool send_success =
        uds::Sendui32(connect_fd, client_name, uds::STATUS_NORMAL);
    if (!send_success) return -1;

    bool run = true;
    while (run) {
        uds::ui32 command = -1;
        const bool ok_ = uds::Receiveui32(connect_fd, client_name, command);
        if (ok_ == false) {
            std::cerr << client_name << ": receive command signal fail.\n";
            return 1;
        }
        if (command == uds::STATUS_TERMINAL) {
            std::cout << client_name << ": receive command signal "
                      << uds::STATUS_TERMINAL << " (TERMINAL).\n "
                      << std::flush;
            break;
        }

        uds::ui32 all_batch = 0;
        const bool ok__ = uds::Receiveui32(connect_fd, client_name, all_batch);

        std::vector<uds::InputMessage> inputs(all_batch);
        for (int i = 0; i < all_batch; ++i) {
            uds::client::ReceiveInput(connect_fd, client_name, inputs[i]);
        }

        std::vector<uds::OutputMessage> outputs;
        outputs.reserve(all_batch);
        for (int i = 0; i < all_batch; ++i) {
            const int amino_type = static_cast<int>(amino_types[i]);
            // std::cout << "Amino Type: " << AMINONAMES[amino_type] <<
            // std::endl;
            auto output =
                ModelCalc(models[amino_type], device, dtype,
                          cutoffs[amino_type], inputs[i].n, inputs[i].type,
                          inputs[i].coord, ModelFactors[amino_type]);
            outputs.push_back(std::move(output));
        }

        std::cout << std::fixed << std::setprecision(4) << std::endl;
        for (auto &output : outputs) {

            std::cout << "Energy: " << output.energy << std::endl;
            for (std::size_t i = 0; i < output.n; ++i) {
                std::cout << std::setw(12) << output.force[3 * i + 0] << "  "
                          << std::setw(12) << output.force[3 * i + 1] << "  "
                          << std::setw(12) << output.force[3 * i + 2] << "\n";
            }
            std::cout << std::endl;

            uds::client::SendOutput(connect_fd, client_name, std::move(output));
        }
    }

    close(connect_fd);

    return 0;
}
