mod cpu_kernel;
#[cfg(feature = "cuda")]
mod cuda_kernel;

use super::ops::{try_unary_op, UnaryKernel};
use crate::{shapes::*, tensor::*};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SoftPlusKernelOp;

/// Computes ln(1 + exp(x)) using a stable form that avoids overflow for large x.
pub fn softplus<X: TrySoftPlus>(x: X) -> X {
    x.softplus()
}

/// Elementwise [softplus] activation.
pub trait TrySoftPlus: Sized {
    /// See [softplus].
    fn softplus(self) -> Self {
        self.try_softplus().unwrap()
    }

    /// Fallible version of [softplus].
    fn try_softplus(self) -> Result<Self, Error>;
}

impl<S: Shape, E: Dtype, D: UnaryKernel<SoftPlusKernelOp, E>, T: Tape<E, D>> TrySoftPlus
    for Tensor<S, E, D, T>
{
    fn try_softplus(self) -> Result<Self, Error> {
        try_unary_op(SoftPlusKernelOp, self)
    }
}

#[cfg(test)]
mod tests {
    use crate::{tensor::*, tensor_ops::*, tests::*};

    #[test]
    fn test_softplus_forward_and_backward() {
        let dev: TestDevice = Default::default();
        let x = dev
            .tensor([-1000.0, -2.0, 0.0, 2.0, 1000.0])
            .to_dtype::<TestDtype>();
        let y = softplus(x.leaky_trace());
        assert_close_to_literal!(y, [0.0, 0.12692801, 0.69314718, 2.12692801, 1000.0]);
        let grads = y.sum().backward();
        assert_close_to_literal!(grads.get(&x), [0.0, 0.11920292, 0.5, 0.88079708, 1.0]);
    }
}
