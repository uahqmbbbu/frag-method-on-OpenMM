#pragma once
#ifndef SERVER_CLIENT_H
#define SERVER_CLIENT_H

#include <cstring>
#include <iostream>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

namespace uds {
using ui8 = uint8_t;
using ui16 = uint16_t;
using ui32 = uint32_t;

constexpr ui32 STATUS_NORMAL = 0;
constexpr ui32 STATUS_TERMINAL = 1;
constexpr ui32 STATUS_WAIT = 2;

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

template <typename T>
auto FillBuffer(std::vector<char> &buffer, const T &value) -> bool;

template <typename T>
auto FillBuffer(std::vector<char> &buffer, const std::vector<T> &vec) -> bool;

auto FillBuffer(std::vector<char> &buffer, const std::string &value) -> bool;

template <typename T>
auto ExtractBuffer(const char *buffer_ptr, T &value) -> bool;

template <typename T>
auto ExtractBuffer(const char *buffer_ptr, std::vector<T> &vec,
                   const ui32 number) -> bool;

auto ExtractBuffer(const char *buffer_ptr, std::string &str,
                   const ui32 number) -> bool;

auto SendBuffer(const int fd, const std::vector<char> &buffer) -> ssize_t;
auto ReceiveBuffer(const int fd, std::vector<char> &buffer,
                   const ui32 size) -> ssize_t;

auto Sendui32(const int fd, const std::string &name,
              const ui32 integer) -> bool;
auto Receiveui32(const int fd, const std::string &name, ui32 &integer) -> bool;

namespace server {
auto StartServer(const std::string &socket_path) -> int;
auto AcceptConnection(const int listen_fd) -> int;
auto SendInput(const int fd, InputMessage &&data_in) -> void;
auto ReceiveOutput(const int fd, OutputMessage &data_out) -> void;
} // namespace server

namespace client {
auto ConnectServer(const std::string &socket_path) -> int;
auto ReceiveInput(const int fd, const std::string &name,
                  InputMessage &data_out) -> void;
auto SendOutput(const int fd, const std::string &name,
                OutputMessage &&data_in) -> void;
} // namespace client

template <typename T>
auto FillBuffer(std::vector<char> &buffer, const T &value) -> bool {
    const std::size_t type_size = sizeof(T);
    const std::size_t current_buffer_size = buffer.size();
    buffer.resize(current_buffer_size + type_size);
    std::memcpy(buffer.data() + current_buffer_size, &value, type_size);
    return true;
}

template <typename T>
auto FillBuffer(std::vector<char> &buffer, const std::vector<T> &vec) -> bool {
    if (vec.empty()) return true;
    const std::size_t byte_size = sizeof(T) * vec.size();
    const std::size_t current_buffer_size = buffer.size();
    buffer.resize(current_buffer_size + byte_size);
    std::memcpy(buffer.data() + current_buffer_size, vec.data(), byte_size);
    return true;
}

inline auto FillBuffer(std::vector<char> &buffer,
                       const std::string &value) -> bool {
    const std::size_t size = value.size();
    if (size == 0) return true; // 空字符串直接返回
    const std::size_t current_buffer_size = buffer.size();
    buffer.resize(current_buffer_size + size);
    std::memcpy(buffer.data() + current_buffer_size, value.data(), size);
    return true;
}

template <typename T>
auto ExtractBuffer(const char *buffer_ptr, T &value) -> bool {
    const std::size_t type_size = sizeof(T);
    T raw_value;
    std::memcpy(&raw_value, buffer_ptr, type_size);
    T final_value = raw_value;
    value = final_value;
    return true;
}

template <typename T>
auto ExtractBuffer(const char *buffer_ptr, std::vector<T> &vec,
                   const ui32 number) -> bool {
    const std::size_t type_size = sizeof(T);
    vec.reserve(vec.size() + number);

    for (std::size_t i = 0; i < number; ++i) {
        T raw_value;
        const char *current_ptr = buffer_ptr + i * type_size;
        std::memcpy(&raw_value, current_ptr, type_size);

        T final_value = raw_value;
        vec.emplace_back(final_value);
    }

    return true;
}

inline auto ExtractBuffer(const char *buffer_ptr, std::string &str,
                          const ui32 number) -> bool {
    const std::size_t size = number;
    str.clear();
    if (size == 0) return true;
    str.resize(size);
    std::memcpy(&str[0], buffer_ptr, size);
    return true;
}

inline auto SendBuffer(const int fd,
                       const std::vector<char> &buffer) -> ssize_t {
    if (buffer.empty()) { return 0; }
    const char *ptr = buffer.data();
    const std::size_t size = buffer.size();

    ssize_t bytes_sent;
    std::size_t bytes_left = size; // 还需要发送的字节数
    while (bytes_left > 0) {
        bytes_sent = send(fd, ptr, bytes_left, 0);
        if (bytes_sent <= 0) return -1;

        ptr += bytes_sent;
        bytes_left -= bytes_sent;
    }

    return static_cast<ssize_t>(size);
}

inline auto ReceiveBuffer(const int fd, std::vector<char> &buffer,
                          const ui32 size) -> ssize_t {
    if (size == 0) {
        buffer.clear();
        return 0;
    }

    buffer.resize(size);
    char *ptr = buffer.data();
    std::size_t received = 0;
    while (received < size) {
        const ssize_t n = recv(fd, ptr + received, size - received, 0);
        if (n < 0) return -1; // Error
        if (n == 0) return 0; // EOF (Server closed connection prematurely)
        received += n;
    }

    return static_cast<ssize_t>(received);
}

inline auto Sendui32(const int fd, const std::string &name,
                     const ui32 integer) -> bool {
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

inline auto Receiveui32(const int fd, const std::string &name,
                        ui32 &integer) -> bool {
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

namespace server {
inline auto StartServer(const std::string &socket_path) -> int {
    // socket 文件描述符
    // AF_UNIX 指定Unix Domain Socket, SOCK_STREAM 指定流式Socket即TCP
    const int server_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (server_fd < 0) {
        perror("SERVER: socket fd create fail");
        return -1;
    }

    // 准备地址结构
    struct sockaddr_un address;
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;

    if (socket_path.length() >= sizeof(address.sun_path)) {
        std::cerr << "SERVER: socket path too long" << std::endl;
        close(server_fd);
        return -1;
    }
    strncpy(address.sun_path, socket_path.c_str(),
            sizeof(address.sun_path) - 1);

    // !! UDS 必须确保文件不存在，否则 bind 失败
    unlink(socket_path.c_str());

    // Bind
    if (bind(server_fd, (struct sockaddr *)&address, sizeof(address)) < 0) {
        perror("SERVER: bind server fd and address fail");
        close(server_fd);
        return -1;
    }

    // 监听连接请求
    const int backlog = 10; // 允许排队等待的3个client的连接请求
    if (listen(server_fd, backlog) < 0) {
        perror("Listen fail");
        close(server_fd);
        return -1;
    }

    std::cout << "SERVER: Unix socket build, listening on: " << socket_path
              << "...\n";
    return server_fd;
}

inline auto AcceptConnection(const int listen_fd) -> int {
    struct sockaddr_un client_address;
    const socklen_t address_length = sizeof(client_address);
    int connect_fd = accept(listen_fd, (struct sockaddr *)&client_address,
                            (socklen_t *)&address_length);
    if (connect_fd < 0) { perror("SERVER: connect client fail"); }
    std::cout << "SERVER: connect client success.\n";

    return connect_fd;
}

inline auto SendInput(const int fd, InputMessage &&data_in) -> void {
    std::vector<char> buffer;
    if (!FillBuffer(buffer, data_in.n)) return;
    if (!FillBuffer(buffer, data_in.cell)) return;
    if (!FillBuffer(buffer, data_in.type)) return;
    if (!FillBuffer(buffer, data_in.coord)) return;

    if (!Sendui32(fd, "SERVER", buffer.size())) {
        std::cerr << "SERVER: send input size fail." << std::endl;
        return;
    }

    if (static_cast<std::size_t>(SendBuffer(fd, buffer)) != buffer.size()) {
        std::cerr << "SERVER: send input buffer fail." << std::endl;
        return;
    }
}

inline auto ReceiveOutput(const int fd, OutputMessage &data_out) -> void {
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

    if (!ExtractBuffer(ptr, data_out.n)) return;
    ptr += sizeof(ui32);

    if (!ExtractBuffer(ptr, data_out.energy)) return;
    ptr += sizeof(double);

    if (!ExtractBuffer(ptr, data_out.force, 3 * data_out.n)) return;
    ptr += sizeof(double) * 3 * data_out.n;
}
} // namespace server

namespace client {
inline auto ConnectServer(const std::string &socket_path) -> int {
    const int client_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (client_fd < 0) {
        perror("CLIENT: socket fd create fail");
        return -1;
    }

    struct sockaddr_un server_address;
    memset(&server_address, 0, sizeof(server_address));
    server_address.sun_family = AF_UNIX;

    if (socket_path.length() >= sizeof(server_address.sun_path)) {
        std::cerr << "CLIENT: socket path too long" << std::endl;
        close(client_fd);
        return -1;
    }
    strncpy(server_address.sun_path, socket_path.c_str(),
            sizeof(server_address.sun_path) - 1);

    std::cout << "CLIENT: try connect to " << socket_path << "...\n";

    // 循环重试机制（可选，但在 HPC 启动初期很有用）
    int retries = 5;
    while (connect(client_fd, (struct sockaddr *)&server_address,
                   sizeof(server_address)) < 0) {
        if (--retries == 0) {
            perror("CLIENT: connect server fail");
            close(client_fd);
            return -1;
        }
        std::cout << "CLIENT: retry connecting...\n";
        sleep(1);
    }

    std::cout << "CLIENT: connect server success.\n";
    return client_fd;
}

inline auto ReceiveInput(const int fd, const std::string &name,
                         InputMessage &data_out) -> void {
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

    if (!ExtractBuffer(ptr, data_out.n)) return;
    ptr += sizeof(ui32);
    auto n = data_out.n;

    if (!ExtractBuffer(ptr, data_out.cell, 9)) return;
    ptr += sizeof(double) * 9;

    if (!ExtractBuffer(ptr, data_out.type, n)) return;
    ptr += sizeof(int) * n;

    if (!ExtractBuffer(ptr, data_out.coord, n * 3)) return;
    ptr += sizeof(double) * 3 * n;
}

inline auto SendOutput(const int fd, const std::string &name,
                       OutputMessage &&data_in) -> void {
    std::vector<char> buffer;

    if (!FillBuffer(buffer, data_in.n)) return;
    if (!FillBuffer(buffer, data_in.energy)) return;
    if (!FillBuffer(buffer, data_in.force)) return;

    if (!Sendui32(fd, name, buffer.size())) {
        std::cerr << name << ": send output size fail." << std::endl;
        return;
    }

    if (static_cast<std::size_t>(SendBuffer(fd, buffer)) != buffer.size()) {
        std::cerr << name << ": send output buffer fail." << std::endl;
    }
}
} // namespace client
} // namespace uds
#endif
