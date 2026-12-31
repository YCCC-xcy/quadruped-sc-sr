// Fast C++17 midpoint closed-loop rollout for torque-layer 4-parameter model:
//   J * ddq + b * dq + c * tanh(dq / vs) = tau_cmd(t - delay)
// Exact 500 Hz PD + 150 Hz 1st-order LPF velocity + 1 ms midpoint substeps.
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" int rollout_torque_ode(
    int n,
    const double* q_ref,
    const double* kp,
    const double* kd,
    double q0,
    double J,
    double b,
    double c,
    double vs,
    double delay_ms,
    double max_torque_nm,
    double* q_hat_out)
{
    constexpr double kTwoPi = 6.28318530717958647693;
    constexpr double kDt = 0.002;
    constexpr int kSub = 2; // 1 ms midpoint step (matches actuator_sysid dt_ns=1_000_000)
    constexpr double kH = kDt / kSub;
    const double omega = kTwoPi * 150.0 / 500.0;
    const double alpha = omega / (1.0 + omega);

    int delay_steps = static_cast<int>(std::llround(delay_ms / (kH * 1000.0)));
    if (delay_steps < 0) delay_steps = 0;
    const int ring_sz = delay_steps + 1;
    std::vector<double> ring(static_cast<std::size_t>(ring_sz), 0.0);
    int head = 0;

    double q = q0;
    double v = 0.0;
    double prev_q = q0;
    double dq_filt = 0.0;

    for (int i = 0; i < n; ++i) {
        q_hat_out[i] = q;
        const double dq_raw = (i > 0) ? ((q - prev_q) * 500.0) : 0.0;
        prev_q = q;
        dq_filt += alpha * (dq_raw - dq_filt);
        double tau_cmd = kp[i] * (q_ref[i] - q) - kd[i] * dq_filt;
        if (tau_cmd > max_torque_nm) tau_cmd = max_torque_nm;
        else if (tau_cmd < -max_torque_nm) tau_cmd = -max_torque_nm;

        for (int s = 0; s < kSub; ++s) {
            ring[static_cast<std::size_t>(head)] = tau_cmd;
            head = (head + 1) % ring_sz;
            const double tau_app = ring[static_cast<std::size_t>(head)];
            const double a1 = (tau_app - b * v - c * std::tanh(v / vs)) / J;
            const double vm = v + 0.5 * kH * a1;
            const double a2 = (tau_app - b * vm - c * std::tanh(vm / vs)) / J;
            v += kH * a2;
            q += kH * vm;
            if (!std::isfinite(q) || std::fabs(q) > 1e4 || !std::isfinite(v) || std::fabs(v) > 1e4) {
                return 1;
            }
        }
    }
    return 0;
}
