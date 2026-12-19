#include "unary_op_macros.cuh"

struct SoftPlusKernelOp {};

template<typename T>
__device__ __forceinline__ T softplus_fwd(T x) {
    return maxg(x, T(0)) + log1p(exp(-fabs(x)));
}

template<typename T>
__device__ __forceinline__ T softplus_bwd(T x) {
    T e = exp(-fabs(x));
    return (x < T(0) ? e : T(1)) / (T(1) + e);
}

UNARY_OP(__half, softplus_fwd_f16, softplus_bwd_f16, SoftPlusKernelOp,
        softplus_fwd(__half2float(x)),
        softplus_bwd(__half2float(x)))

UNARY_OP(float, softplus_fwd_f32, softplus_bwd_f32, SoftPlusKernelOp,
        softplus_fwd(x),
        softplus_bwd(x))

UNARY_OP(double, softplus_fwd_f64, softplus_bwd_f64, SoftPlusKernelOp,
        softplus_fwd(x),
        softplus_bwd(x))
