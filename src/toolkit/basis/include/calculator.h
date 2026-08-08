#pragma once
#ifndef CALCULATOR_H_
#define CALCULATOR_H_

#include <vector>

class vec3 {
  public:
    vec3() { data[0] = data[1] = data[2] = 0.0; }
    vec3(double x, double y, double z) {
        data[0] = x;
        data[1] = y;
        data[2] = z;
    }

    double operator[](std::size_t i) const { return data[i]; }
    double &operator[](std::size_t i) { return data[i]; }

    bool operator==(const vec3 &rhs) const {
        return (data[0] == rhs[0] and data[1] == rhs[1] and data[2] == rhs[2]);
    }
    bool operator!=(const vec3 &rhs) const {
        return (data[0] != rhs[0] or data[1] != rhs[1] or data[2] != rhs[2]);
    }

    vec3 operator+() const { return vec3(*this); }

    vec3 operator+(const vec3 &rhs) const {
        const vec3 &lhs = *this;
        return vec3(lhs[0] + rhs[0], lhs[1] + rhs[1], lhs[2] + rhs[2]);
    }

    vec3 &operator+=(const vec3 &rhs) {
        data[0] += rhs[0];
        data[1] += rhs[1];
        data[2] += rhs[2];
        return *this;
    }

    vec3 operator-() const {
        const vec3 &lhs = *this;
        return vec3(-lhs[0], -lhs[1], -lhs[2]);
    }

    vec3 operator-(const vec3 &rhs) const {
        const vec3 &lhs = *this;
        return vec3(lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]);
    }

    vec3 &operator-=(const vec3 &rhs) {
        data[0] -= rhs[0];
        data[1] -= rhs[1];
        data[2] -= rhs[2];
        return *this;
    }

    vec3 operator*(double rhs) const {
        const vec3 &lhs = *this;
        return vec3(lhs[0] * rhs, lhs[1] * rhs, lhs[2] * rhs);
    }

    vec3 &operator*=(double rhs) {
        data[0] *= rhs;
        data[1] *= rhs;
        data[2] *= rhs;
        return *this;
    }

    vec3 operator/(double rhs) const {
        const vec3 &lhs = *this;
        double scale = 1.0 / rhs;
        return vec3(lhs[0] * scale, lhs[1] * scale, lhs[2] * scale);
    }

    vec3 &operator/=(double rhs) {
        double scale = 1.0 / rhs;
        data[0] *= scale;
        data[1] *= scale;
        data[2] *= scale;
        return *this;
    }

  private:
    double data[3];
};

inline auto operator*(double lhs, vec3 rhs) -> vec3 {
    return vec3(rhs[0] * lhs, rhs[1] * lhs, rhs[2] * lhs);
}

class Calculator {
  public:
    virtual ~Calculator() = default;

    virtual auto Initialize() -> void = 0;
    virtual auto Execute(const std::vector<double> &box, const double *pos_ptr,
                         double *force_ptr, bool energy, bool force)
        -> double = 0;
};

#endif
