#pragma once
#ifndef INI_H_
#define INI_H_

#include "info.h"
#include <string>
#include <vector>

namespace toolkit {
class INIsetup {
  public:
    // [io]
    std::string pdb;
    std::string info_text;
    std::string system_xml;
    std::string integrator_xml;
    std::string state_xml;
    std::string traj;
    std::string restart;

    // [force field]
    int num_forcefield;
    std::vector<std::string> forcefields;

    // [simulation setup]
    bool pbc;
    double boxsize;
    double cutoff;
    bool shakeH;
    bool minimize;
    double dt;
    int steps;
    int interval;
    double pressure;
    double temperature;
    double friction;

    // [OpenMM setup]
    std::string platform;
    std::string plugin_path;

    // [MLP setup]
    int port;
    int num_regions;
    std::vector<Region> regions;
    int num_clients;
    std::vector<std::string> client_models;
    std::vector<int> model_threads;
    std::vector<int> calc_threads;
    std::vector<std::map<int, int>> client_type_map;

    INIsetup(){};
    INIsetup(const std::string &ini_file);
    ~INIsetup() = default;

    auto PrintINI(std::ostream &os) const -> void;
};

inline INIsetup::INIsetup(const std::string &ini_file) {
    std::ifstream ini(ini_file);

    std::string line;
    std::vector<std::array<std::string, 2>> lines;

    // 获数据预处理
    auto remove_space = [](std::string &l) {
        std::size_t j = 0;
        for (std::size_t i = 0; i < l.size(); ++i) {
            if (l[i] != ' ') { l[j++] = l[i]; }
        }
        l.resize(j);
    };

    auto get_key_value =
        [&](const std::string &l) -> std::array<std::string, 2> {
        const auto eq_position = l.find('=');
        std::string key = l.substr(0, eq_position);
        std::string value = l.substr(eq_position + 1);
        remove_space(key);
        remove_space(value);
        return {key, value};
    };

    while (std::getline(ini, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') continue;
        const auto eq_position = line.find('=');
        const auto title_position = line.find('[');

        if (eq_position == std::string::npos and
            title_position == std::string::npos)
            continue;
        lines.push_back(get_key_value(line));
    }

    // 处理
    auto ieq = [](char a, char b) -> bool {
        return std::tolower(a) == std::tolower(b);
    };
    auto to_bool = [&](const std::string &s) -> bool {
        if (s == "1") return true;
        if (s == "0") return false;

        if (s.size() == 4 and ieq(s[0], 't') and ieq(s[1], 'r') and
            ieq(s[2], 'u') and ieq(s[3], 'e'))
            return true;

        if (s.size() == 5 and ieq(s[0], 'f') and ieq(s[1], 'a') and
            ieq(s[2], 'l') and ieq(s[3], 's') and ieq(s[4], 'e'))
            return false;

        return false;
    };

    auto split = [](const std::string &s,
                    char delimiter) -> std::vector<std::string> {
        std::vector<std::string> result;
        std::string current;

        for (char c : s) {
            if (c == delimiter) {
                result.push_back(current);
                current.clear();
            } else {
                current.push_back(c);
            }
        }
        if (!current.empty()) result.push_back(current); // 最后一个片段
        return result;
    };

    for (std::size_t i = 0; i < lines.size(); ++i) {
        std::string &key = lines[i][0];
        std::string &value = lines[i][1];

        // 判断字段填入
        // [io]
        if (key == "pdb") pdb = value;
        if (key == "info") info_text = value;
        if (key == "system") system_xml = value;
        if (key == "integrator") integrator_xml = value;
        if (key == "state") state_xml = value;
        if (key == "traj") traj = value;
        if (key == "restart") restart = value;

        // [force field]
        if (key == "numofff") num_forcefield = std::stoi(value);
        if (key == "forcefields") {
            auto ff_strings = split(value, ';');
            for (auto &ff_string : ff_strings) {
                forcefields.push_back(std::move(ff_string));
            }
        }

        // [simulation setup]
        if (key == "pbc") pbc = to_bool(value);
        if (key == "boxsize") boxsize = std::stod(value);
        if (key == "cutoff") cutoff = std::stod(value);
        if (key == "shakeH") shakeH = to_bool(value);
        if (key == "minimize") minimize = to_bool(value);
        if (key == "dt") dt = std::stod(value);
        if (key == "steps") steps = std::stoull(value);
        if (key == "interval") interval = std::stoull(value);
        if (key == "pressure") pressure = std::stod(value);
        if (key == "temperature") temperature = std::stod(value);
        if (key == "friction") friction = std::stod(value);

        // [OpenMM setup]
        if (key == "platform") platform = value;
        if (key == "pluginpath") plugin_path = value;

        // [MLP setup]
        if (key == "port") { port = std::stoi(value); }
        if (key == "numofregions") { num_regions = std::stoi(value); }
        if (key == "regions") {
            auto region_strings = split(value, ';');
            for (const auto &region_string : region_strings) {
                auto region_params = split(region_string, ',');
                int begin = std::stoi(region_params[0]);
                int end = std::stoi(region_params[1]);
                int m = std::stoi(region_params[2]);
                regions.emplace_back(begin, end, m);
            }
        }

        if (key == "numofclients") {
            num_clients = std::stoi(value);
            client_type_map.resize(num_clients);
        }
        if (key == "clientmodels") { client_models = split(value, ';'); }
        if (key == "modelthreads") {
            auto str_threads = split(value, ';');
            for (const auto &str : str_threads) {
                model_threads.emplace_back(std::stoi(str));
            }
        }
        if (key == "calcthreads") {
            auto str_threads = split(value, ';');
            for (const auto &str : str_threads) {
                calc_threads.emplace_back(std::stoi(str));
            }
        }

        if (key.find("[Client") != std::string::npos) {
            const std::size_t begin = key.find("Client") + 6;
            const std::size_t end = key.find(']', begin);
            const int client_idx = std::stoi(key.substr(begin, end - begin));
            i++;
            int nummap = 0;
            if (lines[i][0] == "nummap") nummap = std::stoi(lines[i][1]);
            i++;
            for (int ii = 0; ii < nummap; ++ii) {
                const int key_ = std::stoi(lines[i + ii][0]);
                const int value_ = std::stoi(lines[i + ii][1]);
                client_type_map[client_idx].insert({key_, value_});
            }
            i += nummap;
        }
    }
}

inline auto INIsetup::PrintINI(std::ostream &os) const -> void {
    os << "[io]\n";
    os << "pdb: " << pdb << "\n";
    os << "info: " << info_text << "\n";
    os << "system: " << system_xml << "\n";
    os << "integrator: " << integrator_xml << "\n";
    os << "state: " << state_xml << "\n";
    os << "traj: " << traj << "\n";
    os << "restart: " << restart << "\n";
    os << std::endl;

    os << "[force field]\n";
    os << "num of ff: " << num_forcefield << "\n";
    os << "force fields: \n";
    for (const auto &ff : forcefields) { os << "    " << ff << "\n"; }
    os << std::endl;

    os << "[simulation setup]\n";
    os << "pbc: " << pbc << "\n";
    os << "box size: " << boxsize << "\n";
    os << "cutoff: " << cutoff << "\n";
    os << "shakeH: " << shakeH << "\n";
    os << "minimize: " << minimize << "\n";
    os << "dt: " << dt << "\n";
    os << "steps: " << steps << "\n";
    os << "interval: " << interval << "\n";
    os << "pressure: " << pressure << "\n";
    os << "temperature: " << temperature << "\n";
    os << "friction: " << friction << "\n";
    os << std::endl;

    os << "[setup for OpenMM]\n";
    os << "platform: " << platform << "\n";
    os << "plugin path: " << plugin_path << "\n";
    os << std::endl;

    os << "[setup for MLP]\n";
    os << "port: " << port << "\n";
    os << "num regions: " << num_regions << "\n";
    for (const auto &region : regions) {
        os << "        ";
        region.PrintRegion(os);
    }
    os << "num_clients: " << num_clients << "\n";
    os << "client models: \n";
    for (const auto &model : client_models) { os << "    " << model << "\n"; }
    os << "model threads: \n";
    for (const auto threads : model_threads) {
        os << "    " << threads << "\n";
    }
    os << "calc threads: \n";
    for (const auto threads : calc_threads) { os << "    " << threads << "\n"; }
    for (int i = 0; i < num_clients; ++i) {
        os << "client " << i << ": \n";
        for (const auto m : client_type_map[i]) {
            os << "    " << m.first << " -> " << m.second << "\n";
        }
    }

    os << std::endl;
}
} // namespace toolkit
#endif
