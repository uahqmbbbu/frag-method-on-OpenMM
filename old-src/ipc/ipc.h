#pragma once
#ifndef SERVER_CLIENT_H_
#define SERVER_CLIENT_H_

#include <array>
#include <cstring>
#include <iostream>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

namespace ipc {
using ui8 = uint8_t;
using ui16 = uint16_t;
using ui32 = uint32_t;

constexpr ui8 ENDIAN_UNKNOWN = 0;
constexpr ui8 ENDIAN_LITTLE = 1;
constexpr ui8 ENDIAN_BIG = 2;

constexpr ui32 STATUS_NORMAL = 0;
constexpr ui32 STATUS_TERMINAL = 1;
constexpr ui32 STATUS_WAIT = 2;

struct ClientConfig {
    ui8 endian;
    bool swap;
    ui32 idx;
    ui32 model_threads;
    ui32 path_size;
    std::string model_path;
};

struct InputMessage {
    ui32 n; // number_particles
    std::vector<double> cell;
    std::vector<int> type;
    std::vector<double> coord;
};

struct OutputMessage {
    ui32 n; // number_particles
    double energy;
    std::vector<double> force;
};

constexpr auto LocalEndianness() -> ui8 {
    union {
        ui32 i = 0x01020304; // 完整的 32 位整数
        ui8 c[4];            // 4 个 8 位字节
    };

    // 检查内存中第一个字节 (c[0]) 存储的是高位 (0x01) 还是低位 (0x04)
    if (c[0] == 0x04) {
        // Little-Endian: 低位字节 (04) 在低地址 (c[0])
        return ENDIAN_LITTLE;
    }
    if (c[0] == 0x01) {
        // Big-Endian: 高位字节 (01) 在低地址 (c[0])
        return ENDIAN_BIG;
    }
    return ENDIAN_UNKNOWN;
}

template <typename T> T ManualBitSwap(T value) {
    constexpr size_t size = sizeof(T);
    char input_bytes[size];
    std::memcpy(input_bytes, &value, size);
    char output_bytes[size];

    for (size_t i = 0; i < size; ++i) {
        output_bytes[i] = input_bytes[size - 1 - i];
    }

    T result;
    std::memcpy(&result, output_bytes, size);
    return result;
}
// 1. 16 位 (ui16, short) 的特化版本
template <typename T>
typename std::enable_if<sizeof(T) == 2, T>::type SwapEndianness(T value) {
    using U = uint16_t;
    U u_value;
    std::memcpy(&u_value, &value, 2);

#if defined(__GNUC__) || defined(__clang__)
    u_value = __builtin_bswap16(u_value);
#elif defined(_MSC_VER)
    u_value = _byteswap_ushort(u_value);
#else
    u_value = (u_value >> 8) | (u_value << 8);
#endif

    T result;
    std::memcpy(&result, &u_value, 2);
    return result;
}

// 2. 32 位 (ui32, int, float) 的特化版本
template <typename T>
typename std::enable_if<sizeof(T) == 4, T>::type SwapEndianness(T value) {
    using U = uint32_t;
    U u_value;
    std::memcpy(&u_value, &value, 4);

#if defined(__GNUC__) || defined(__clang__)
    u_value = __builtin_bswap32(u_value);
#elif defined(_MSC_VER)
    u_value = _byteswap_ulong(u_value);
#else
    u_value = (U)((u_value >> 24) & 0x000000FF) |
              ((u_value >> 8) & 0x0000FF00) | ((u_value << 8) & 0x00FF0000) |
              ((u_value << 24) & 0xFF000000);
#endif

    T result;
    std::memcpy(&result, &u_value, 4);
    return result;
}

// 3. 64 位 (double, ui64, long long) 的特化版本
template <typename T>
typename std::enable_if<sizeof(T) == 8, T>::type SwapEndianness(T value) {
    // ! double 需要通过 uint64_t 进行字节操作
    using U = uint64_t;
    U u_value;
    std::memcpy(&u_value, &value, 8);

#if defined(__GNUC__) || defined(__clang__)
    u_value = __builtin_bswap64(u_value);
#elif defined(_MSC_VER)
    u_value = _byteswap_uint64(u_value);
#else
    // 64 位手动位操作复杂，这里直接使用通用的手动反转函数
    return manual_bswap(value);
#endif

    T result;
    std::memcpy(&result, &u_value, 8);
    return result;
}

// 4. 单字节/不支持的类型 (可选: 不做任何操作)
template <typename T>
typename std::enable_if<sizeof(T) == 1 || !std::is_arithmetic<T>::value,
                        T>::type
SwapEndianness(T value) {
    return value;
}

template <typename T>
auto SwapEndianness(std::vector<T> &vec) -> std::vector<T> {
    std::vector<T> new_vec;
    for (const auto &v : vec) { new_vec.emplace_back(SwapEndianness(v)); }
    return new_vec;
}

auto NeedSwap(const ui8 remote_endian, const ui8 local_endian) -> bool;

auto FillBuffer(std::vector<char> &buffer, const std::string &value) -> bool;

template <typename T>
auto FillBuffer(std::vector<char> &buffer, const T &value) -> bool {
    const size_t type_size = sizeof(T);
    const size_t current_buffer_size = buffer.size();
    buffer.resize(current_buffer_size + type_size);
    std::memcpy(buffer.data() + current_buffer_size, &value, type_size);
    return true;
}

template <typename T>
auto FillBuffer(std::vector<char> &buffer, const std::vector<T> &vec) -> bool {
    if (vec.empty()) return true;
    const size_t byte_size = sizeof(T) * vec.size();
    const size_t current_buffer_size = buffer.size();
    buffer.resize(current_buffer_size + byte_size);
    std::memcpy(buffer.data() + current_buffer_size, vec.data(), byte_size);
    return true;
}

auto ExtractBuffer(const char *buffer_ptr, std::string &str, const ui32 number)
    -> bool;

template <typename T>
auto ExtractBuffer(const char *buffer_ptr, T &value, const bool swap) -> bool {
    const size_t type_size = sizeof(T);
    T raw_value;
    std::memcpy(&raw_value, buffer_ptr, type_size);
    T final_value = raw_value;
    if (swap) { final_value = SwapEndianness(raw_value); }
    value = final_value;
    return true;
}

template <typename T>
auto ExtractBuffer(const char *buffer_ptr, std::vector<T> &vec,
                   const ui32 number, const bool swap) -> bool {
    const size_t type_size = sizeof(T);
    vec.reserve(vec.size() + number);

    for (size_t i = 0; i < number; ++i) {
        T raw_value;
        const char *current_ptr = buffer_ptr + i * type_size;
        std::memcpy(&raw_value, current_ptr, type_size);

        T final_value = raw_value;
        if (swap) { final_value = SwapEndianness(raw_value); }

        vec.emplace_back(final_value);
    }

    return true;
}

auto SendBuffer(const int fd, const std::vector<char> &buffer) -> ssize_t;
auto ReceiveBuffer(const int fd, std::vector<char> &buffer, const ui32 size)
    -> ssize_t;

auto Sendui32(const int fd, const std::string &name, const ui32 integer)
    -> bool;
auto Receiveui32(const int fd, const std::string &name, ui32 &integer) -> bool;

auto SetTCPNoDelay(const int fd, const std::string &name) -> void;

namespace server {
auto StartServer(const int server_port) -> int;
auto AcceptConnection(const int listen_fd) -> int;
auto SendInitConfig(const int fd, const ClientConfig &config) -> bool;
auto SendInput(const int fd, InputMessage &&data_in) -> void;
auto ReceiveOutput(const int fd, OutputMessage &data_out) -> void;
} // namespace server

namespace client {
auto ConnectServer(const char *server_ip, const int server_port) -> int;
auto ReceiveInitConfig(const int fd, ClientConfig &config_out,
                       const ui8 local_endian) -> bool;
auto ReceiveInput(const int fd, const std::string &name, InputMessage &data_out,
                  const bool swap) -> void;
auto SendOutput(const int fd, const std::string &name, OutputMessage &&data_in,
                const bool swap) -> void;
} // namespace client
} // namespace ipc

#ifdef SERVER_CLIENT_CXX_IMPLEMENT

namespace ipc {
auto NeedSwap(const ui8 remote_endian, const ui8 local_endian) -> bool {
    if (local_endian != remote_endian) return true;
    return false;
}

auto FillBuffer(std::vector<char> &buffer, const std::string &value) -> bool {
    const size_t size = value.size();
    if (size == 0) return true; // 空字符串直接返回
    const size_t current_buffer_size = buffer.size();
    buffer.resize(current_buffer_size + size);
    std::memcpy(buffer.data() + current_buffer_size, value.data(), size);
    return true;
}

auto ExtractBuffer(const char *buffer_ptr, std::string &str, const ui32 number)
    -> bool {
    const size_t size = number;
    str.clear();
    if (size == 0) return true;
    str.resize(size);
    std::memcpy(&str[0], buffer_ptr, size);
    return true;
}

auto SendBuffer(const int fd, const std::vector<char> &buffer) -> ssize_t {
    if (buffer.empty()) { return 0; }
    const char *ptr = buffer.data();
    const size_t size = buffer.size();

    ssize_t bytes_sent;
    size_t bytes_left = size; // 还需要发送的字节数
    while (bytes_left > 0) {
        bytes_sent = send(fd, ptr, bytes_left, 0);
        if (bytes_sent <= 0) return -1;

        ptr += bytes_sent;
        bytes_left -= bytes_sent;
    }

    return static_cast<ssize_t>(size);
}

auto ReceiveBuffer(const int fd, std::vector<char> &buffer, const ui32 size)
    -> ssize_t {
    if (size == 0) {
        buffer.clear();
        return 0;
    }

    buffer.resize(size);
    char *ptr = buffer.data();
    size_t received = 0;
    while (received < size) {
        const ssize_t n = recv(fd, ptr + received, size - received, 0);
        if (n < 0) return -1; // Error
        if (n == 0) return 0; // EOF (Server closed connection prematurely)
        received += n;
    }

    return static_cast<ssize_t>(received);
}

auto Sendui32(const int fd, const std::string &name, const ui32 integer)
    -> bool {
    std::vector<char> buffer;

    ui32 net_integer = htonl(integer);
    if (!FillBuffer(buffer, std::vector<ui32>{net_integer})) return false;
    if (SendBuffer(fd, buffer) != sizeof(ui32)) {
        const auto err = name + ": send signal fail.";
        perror(err.c_str());
        return false;
    }
    return true;
}

auto Receiveui32(const int fd, const std::string &name, ui32 &integer) -> bool {
    std::vector<char> buffer;

    if (ReceiveBuffer(fd, buffer, sizeof(ui32)) != sizeof(ui32)) {
        std::string err = name + ": receive signal fail.";
        perror(err.c_str());
        return false;
    }
    ui32 net_integer;
    std::memcpy(&net_integer, buffer.data(), sizeof(ui32));
    integer = ntohl(net_integer);
    return true;
}

auto SetTCPNoDelay(const int fd, const std::string &name) -> void {
    const int flag = 1;
    // 使用 setsockopt 设置 TCP_NODELAY 选项
    int result =
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (char *)&flag, sizeof(int));

    if (result < 0) {
        std::cerr << name << ": Failed to set TCP_NODELAY." << std::endl;
        // perror("setsockopt"); // 调试时可以打印详细错误
    } else {
        std::cout << name << ": TCP_NODELAY set successfully" << std::endl;
    }
}

namespace server {
auto StartServer(const int server_port) -> int {
    // socket 文件描述符
    // AF_INET 指定IPv4, SOCK_STREAM 指定流式Socket即TCP
    const int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        perror("SERVER: socket fd create fail");
        return -1;
    }

    int opt = 1;
    // SO_REUSEADDR | SO_REUSEPORT： 允许server重启后立即绑定到相同的端口
    if (setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR | SO_REUSEPORT, &opt,
                   sizeof(opt))) {
        perror("SERVER: setsockopt fail");
        close(server_fd);
        return -1;
    }

    struct sockaddr_in address; // 存储 IPv4 地址、端口和地址族
    address.sin_family = AF_INET;
    address.sin_addr.s_addr =
        INADDR_ANY; // 设监听接口
                    // 若为INADDR_ANY宏，值为
                    // 0.0.0.0，表示服务器将监听本机所有可用的网络接口
    address.sin_port = htons(server_port);

    // 将server_fd 与 address 关联起来。
    // 如果端口被另一个程序占用，bind() 就会失败。
    if (bind(server_fd, (struct sockaddr *)&address, sizeof(address)) < 0) {
        perror("SERVER: bind server fd and address fail");
        close(server_fd);
        return -1;
    }

    // 监听连接请求
    const int backlog = 3; // 允许排队等待的3个client的连接请求
    if (listen(server_fd, backlog) < 0) {
        perror("Listen fail");
        close(server_fd);
        return -1;
    }

    std::cout << "SERVER: socket build, listening to port: " << server_port
              << "...\n";
    return server_fd;
}

auto AcceptConnection(const int listen_fd) -> int {
    struct sockaddr_in client_address;
    const size_t address_length = sizeof(client_address);
    int connect_fd = accept(listen_fd, (struct sockaddr *)&client_address,
                            (socklen_t *)&address_length);
    if (connect_fd < 0) { perror("SERVER: connect client fail"); }
    std::cout << "SERVER: connect client success.\n";
    return connect_fd;
}

auto SendInitConfig(const int fd, const ClientConfig &config) -> bool {
    std::vector<char> buffer;
    if (!FillBuffer(buffer, config.endian)) return false;
    if (!FillBuffer(buffer, config.idx)) return false;
    if (!FillBuffer(buffer, config.model_threads)) return false;
    if (!FillBuffer(buffer, config.path_size)) return false;
    if (!FillBuffer(buffer, config.model_path)) return false;

    if (!Sendui32(fd, "SERVER", buffer.size())) {
        perror("SERVER: send config size fail");
        return false;
    }

    if (static_cast<size_t>(SendBuffer(fd, buffer)) != buffer.size()) {
        perror("SERVER: send config buffer fail");
        return false;
    }
    return true;
}

auto SendInput(const int fd, InputMessage &&data_in) -> void {
    std::vector<char> buffer;
    if (!FillBuffer(buffer, data_in.n)) return;
    if (!FillBuffer(buffer, data_in.cell)) return;
    if (!FillBuffer(buffer, data_in.type)) return;
    if (!FillBuffer(buffer, data_in.coord)) return;

    if (!Sendui32(fd, "SERVER", buffer.size())) {
        std::cerr << "SERVER: send input size fail." << std::endl;
        return;
    }

    if (static_cast<size_t>(SendBuffer(fd, buffer)) != buffer.size()) {
        std::cerr << "SERVER: send input buffer fail." << std::endl;
        return;
    }
}

auto ReceiveOutput(const int fd, OutputMessage &data_out) -> void {
    ui32 buffer_size;
    if (!Receiveui32(fd, "SERVER", buffer_size)) {
        std::cerr << "SERVER: receive output size fail." << std::endl;
        return;
    };

    std::vector<char> buffer(buffer_size);
    if (ReceiveBuffer(fd, buffer, buffer_size) != buffer_size) {
        std::cerr << "SERVER: receive output buffer fail." << std::endl;
        return;
    }
    const char *ptr = buffer.data();

    if (!ExtractBuffer(ptr, data_out.n, false)) return;
    ptr += sizeof(ui32);

    if (!ExtractBuffer(ptr, data_out.energy, false)) return;
    ptr += sizeof(double);

    if (!ExtractBuffer(ptr, data_out.force, 3 * data_out.n, false)) return;
    ptr += sizeof(double) * 3 * data_out.n;
}
} // namespace server

namespace client {
auto ConnectServer(const char *server_ip, const int server_port) -> int {
    const int client_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (client_fd < 0) {
        perror("CLIENT: socket fd create fail");
        return -1;
    }

    struct sockaddr_in server_address;
    server_address.sin_family = AF_INET;
    server_address.sin_port = htons(server_port);

    if (inet_pton(AF_INET, server_ip, &server_address.sin_addr) <= 0) {
        // 0= invalid ip, -1= system error
        perror("CLIENT: server ip invalid");
        close(client_fd);
        return -1;
    }

    std::cout << "CLIENT: try connect to " << server_ip << ":" << server_port
              << "...\n";
    if (connect(client_fd, (struct sockaddr *)&server_address,
                sizeof(server_address)) < 0) {
        perror("CLIENT: connect server fail");
        close(client_fd);
        return -1;
    }

    std::cout << "CLIENT: connect server success.\n";
    return client_fd;
}

auto ReceiveInitConfig(const int fd, ClientConfig &config_out,
                       const ui8 local_endian) -> bool {
    ui32 buffer_size;
    if (!Receiveui32(fd, "CLIENT", buffer_size)) {
        std::cerr << "CLIENT: receive config size fail." << std::endl;
        return false;
    }

    std::vector<char> buffer(buffer_size);
    if (ReceiveBuffer(fd, buffer, buffer_size) != buffer_size) {
        perror("CLIENT: receive config buffer fail");
        return false;
    }
    const char *ptr = buffer.data();

    if (!ExtractBuffer(ptr, config_out.endian, false)) return false;
    ptr += sizeof(ui8);

    auto remote_endian = config_out.endian;
    const bool swap = NeedSwap(remote_endian, local_endian);
    config_out.swap = swap;

    if (!ExtractBuffer(ptr, config_out.idx, swap)) return false;
    ptr += sizeof(ui32);

    if (!ExtractBuffer(ptr, config_out.model_threads, swap)) return false;
    ptr += sizeof(ui32);

    if (!ExtractBuffer(ptr, config_out.path_size, swap)) return false;
    ptr += sizeof(ui32);

    if (!ExtractBuffer(ptr, config_out.model_path, config_out.path_size))
        return false;
    ptr += sizeof(config_out.path_size);

    std::cout << "CLIENT " << config_out.idx << ": receive config success."
              << std::endl;
    return true;
}

auto ReceiveInput(const int fd, const std::string &name, InputMessage &data_out,
                  const bool swap) -> void {
    ui32 buffer_size;
    if (!Receiveui32(fd, name, buffer_size)) {
        std::cerr << name << ": receive input size fail." << std::endl;
        return;
    }

    std::vector<char> buffer(buffer_size);
    if (ReceiveBuffer(fd, buffer, buffer_size) != buffer_size) {
        std::cerr << name << ": receive input buffer fail" << std::endl;
        return;
    }
    const char *ptr = buffer.data();

    if (!ExtractBuffer(ptr, data_out.n, swap)) return;
    ptr += sizeof(ui32);
    auto n = data_out.n;

    if (!ExtractBuffer(ptr, data_out.cell, 9, swap)) return;
    ptr += sizeof(double) * 9;

    if (!ExtractBuffer(ptr, data_out.type, n, swap)) return;
    ptr += sizeof(int) * n;

    if (!ExtractBuffer(ptr, data_out.coord, n * 3, swap)) return;
    ptr += sizeof(double) * 3 * n;

    // std::cout << name << ": receive " << data_out.n << " atoms\n";
    // std::cout << name << ": receive " << buffer_size << " bytes.\n";
}

auto SendOutput(const int fd, const std::string &name, OutputMessage &&data_in,
                const bool swap) -> void {
    std::vector<char> buffer;
    if (swap) {
        data_in.n = SwapEndianness(data_in.n);
        data_in.energy = SwapEndianness(data_in.energy);
        data_in.force = SwapEndianness(data_in.force);
    }
    if (!FillBuffer(buffer, data_in.n)) return;
    if (!FillBuffer(buffer, data_in.energy)) return;
    if (!FillBuffer(buffer, data_in.force)) return;

    if (!Sendui32(fd, name, buffer.size())) {
        std::cerr << name << ": send output size fail." << std::endl;
        return;
    }

    if (static_cast<size_t>(SendBuffer(fd, buffer)) != buffer.size()) {
        std::cerr << name << ": send output buffer fail." << std::endl;
    }
}
} // namespace client
} // namespace ipc
#endif

#ifdef SERVER_CLIENT_PYTHON_BINDING
#include <pybind11/pybind11.h>
#include <pybind11/stl.h> // 极其重要：用于自动转换 std::vector 和 std::string

namespace py = pybind11;
PYBIND11_MODULE(ipc_python, m) {
    m.doc() = "IPC Library Python Bindings";

    py::class_<ipc::ClientConfig>(m, "ClientConfig")
        .def(py::init<>())
        .def_readwrite("endian", &ipc::ClientConfig::endian)
        .def_readwrite("swap", &ipc::ClientConfig::swap)
        .def_readwrite("idx", &ipc::ClientConfig::idx)
        .def_readwrite("model_threads", &ipc::ClientConfig::model_threads)
        .def_readwrite("path_size", &ipc::ClientConfig::path_size)
        .def_readwrite("model_path", &ipc::ClientConfig::model_path);

    py::class_<ipc::InputMessage>(m, "InputMessage")
        .def(py::init<>()) // 默认构造函数
        .def_readwrite("n", &ipc::InputMessage::n)
        .def_readwrite("cell", &ipc::InputMessage::cell)
        .def_readwrite("type", &ipc::InputMessage::type)
        .def_readwrite("coord", &ipc::InputMessage::coord);

    py::class_<ipc::OutputMessage>(m, "OutputMessage")
        .def(py::init<>())
        .def_readwrite("n", &ipc::OutputMessage::n)
        .def_readwrite("energy", &ipc::OutputMessage::energy)
        .def_readwrite("force", &ipc::OutputMessage::force);

    m.attr("STATUS_NORMAL") = ipc::STATUS_NORMAL;
    m.attr("STATUS_TERMINAL") = ipc::STATUS_TERMINAL;
    m.attr("STATUS_WAIT") = ipc::STATUS_WAIT;

    m.def("LocalEndianness", &ipc::LocalEndianness);

    m.def("Sendui32", &ipc::Sendui32);

    m.def("Receiveui32", [](const int fd, const std::string &name) {
        uint32_t val = 0;
        bool success = ipc::Receiveui32(fd, name, val);
        // 返回一个 tuple (bool, int)
        return std::make_pair(success, val);
    });

    m.def("ConnectServer", [](std::string ip, int port) {
        return ipc::client::ConnectServer(ip.c_str(), port);
    });

    m.def("SetTCPNoDelay", &ipc::SetTCPNoDelay);

    m.def("ReceiveInitConfig", [](const int fd, const uint8_t local_endian) {
        ipc::ClientConfig config;
        bool success = ipc::client::ReceiveInitConfig(fd, config, local_endian);
        return std::make_pair(success, config);
    });

    m.def(
        "ReceiveInput",
        [](const int fd, const std::string &name, const bool swap) {
            ipc::InputMessage data_out;
            ipc::client::ReceiveInput(fd, name, data_out, swap);
            return data_out;
        },
        py::arg("fd"), py::arg("name"), py::arg("swap"));

    m.def(
        "SendOutput",
        [](const int fd, const std::string &name, ipc::OutputMessage &data_in,
           const bool swap) {
            ipc::client::SendOutput(fd, name, std::move(data_in), swap);
        },
        py::arg("fd"), py::arg("name"), py::arg("data_in"), py::arg("swap"));

    m.def("CloseSocket", [](const int fd) { return close(fd); });
}
#endif

#endif
