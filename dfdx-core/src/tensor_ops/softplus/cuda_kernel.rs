use super::SoftPlusKernelOp;
#[allow(unused_imports)]
use crate::dtypes::*;
use crate::tensor_ops::cuda_kernels::cuda_unary;

unsafe impl cudarc::driver::DeviceRepr for SoftPlusKernelOp {}

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/softplus.ptx"));

#[cfg(feature = "f16")]
cuda_unary!(
    SoftPlusKernelOp,
    f16,
    PTX,
    "softplus_fwd_f16",
    "softplus_bwd_f16"
);
#[cfg(feature = "f16")]
cuda_unary!(
    SoftPlusKernelOp,
    AMP<f16>,
    PTX,
    "softplus_fwd_f16",
    "softplus_bwd_f16"
);
cuda_unary!(
    SoftPlusKernelOp,
    f32,
    PTX,
    "softplus_fwd_f32",
    "softplus_bwd_f32"
);
cuda_unary!(
    SoftPlusKernelOp,
    f64,
    PTX,
    "softplus_fwd_f64",
    "softplus_bwd_f64"
);
