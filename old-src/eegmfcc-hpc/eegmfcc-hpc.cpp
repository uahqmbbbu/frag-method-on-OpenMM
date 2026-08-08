#include "eegmfcc-hpc.h"

auto EEGMFCCHPC::Execute(const std::vector<double> &box, const double *pos_ptr,
                         double *force_ptr, bool need_energy, bool need_force)
    -> double {
    const vec3 *pos = reinterpret_cast<const vec3 *>(pos_ptr);
    vec3 *force = reinterpret_cast<vec3 *>(force_ptr);

    double eegmfcc_energy = 0.0;

    for (int i = 0; i < client_particles.size(); ++i) {
        const auto &cur_particles = client_particles[i];
        const auto &cur_addh = client_addh[i];
        const auto &cur_reduce = client_reduce[i];
        auto &buffer = buffers[i];

        int fill_offset = 0;
        int batch_fill = 0;
        while (fill_offset < cur_particles.size()) {
            if (batch_fill == 0) {
                buffer.ptr_cpu.resize(1);
                buffer.ptr_cpu[0] = 0;
            }

            update_buffer(buffer, pos, cur_particles[fill_offset],
                          cur_addh[fill_offset], maptype[i],
                          ini.client_type_map[i].at(1), batch_fill);

            fill_offset++;
            batch_fill++;

            if (batch_fill == buffer.max_batch_size or
                fill_offset == cur_particles.size()) {
                buffer.batch_size = batch_fill;
                update_data(buffer);
                auto outputs =
                    buffer.model.forward({buffer.data}).toGenericDict();

                auto energy = outputs.at("energy").toTensor().narrow(
                    0, 0, buffer.batch_size);
                energy = energy * toolkit::unit::EV2KJ;
                auto e = energy.to(torch::kCPU, torch::kFloat64);
                auto e_view = e.accessor<double, 1>();

                torch::Tensor f;
                if (need_force) {
                    auto forces = outputs.at("forces").toTensor().narrow(
                        0, 0, buffer.total_atoms);
                    forces = forces * toolkit::unit::EV_ANGSTROM2KJ_NANOMETER;
                    f = forces.to(torch::kCPU, torch::kFloat64);
                }

                // 回填能量与力
                int row_idx = 0;
                int fill_begin = fill_offset - batch_fill;
                for (int idx_in_batch = 0; idx_in_batch < batch_fill;
                     ++idx_in_batch) {
                    const auto &particles =
                        cur_particles[idx_in_batch + fill_begin];
                    const auto &addh = cur_addh[idx_in_batch + fill_begin];
                    const auto n = particles.size();
                    const auto factor = cur_reduce[idx_in_batch + fill_begin];

                    eegmfcc_energy += factor * e_view[idx_in_batch];

                    if (need_force) {
                        auto f_view = f.accessor<double, 2>();
                        _Pragma("omp simd") for (int nn = 0; nn < n; ++nn) {
                            auto idx = particles[nn];
                            force[idx][0] += factor * f_view[row_idx][0];
                            force[idx][1] += factor * f_view[row_idx][1];
                            force[idx][2] += factor * f_view[row_idx][2];
                            row_idx++;
                        }
                        row_idx += addh.size();
                    }
                }

                batch_fill = 0;
                buffer.data.clear();
            }
        }
    }

    if (need_energy == false) eegmfcc_energy = 0.0;
    return eegmfcc_energy;
}
