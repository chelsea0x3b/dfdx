#include "unary_op_macros.cuh"

struct HardswishKernelOp {};

template<typename T>
__device__ __forceinline__ T hardswish_fwd(T x) {
    if (x <= T(-3)) return T(0);
    if (x >= T(3)) return x;
    return x * (x + T(3)) / T(6);
}

template<typename T>
__device__ __forceinline__ T hardswish_bwd(T x) {
    if (x <= T(-3)) return T(0);
    if (x >= T(3)) return T(1);
    return x / T(3) + T(0.5);
}

UNARY_OP(__half, hardswish_fwd_f16, hardswish_bwd_f16, HardswishKernelOp,
        hardswish_fwd(__half2float(x)),
        hardswish_bwd(__half2float(x)))

UNARY_OP(float, hardswish_fwd_f32, hardswish_bwd_f32, HardswishKernelOp,
        hardswish_fwd(x),
        hardswish_bwd(x))

UNARY_OP(double, hardswish_fwd_f64, hardswish_bwd_f64, HardswishKernelOp,
        hardswish_fwd(x),
        hardswish_bwd(x))
