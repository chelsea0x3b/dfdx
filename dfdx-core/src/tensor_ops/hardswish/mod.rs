mod cpu_kernel;
#[cfg(feature = "cuda")]
mod cuda_kernel;

use super::ops::{try_unary_op, UnaryKernel};
use crate::{shapes::*, tensor::*};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HardswishKernelOp;

/// Computes x * clamp(x + 3, 0, 6) / 6. At -3 and 3 the derivative is 0 and 1 respectively.
pub fn hardswish<X: TryHardswish>(x: X) -> X {
    x.hardswish()
}

/// Elementwise [hardswish] activation.
pub trait TryHardswish: Sized {
    /// See [hardswish].
    fn hardswish(self) -> Self {
        self.try_hardswish().unwrap()
    }

    /// Fallible version of [hardswish].
    fn try_hardswish(self) -> Result<Self, Error>;
}

impl<S: Shape, E: Dtype, D: UnaryKernel<HardswishKernelOp, E>, T: Tape<E, D>> TryHardswish
    for Tensor<S, E, D, T>
{
    fn try_hardswish(self) -> Result<Self, Error> {
        try_unary_op(HardswishKernelOp, self)
    }
}

#[cfg(test)]
mod tests {
    use crate::{tensor::*, tensor_ops::*, tests::*};

    #[test]
    fn test_hardswish_forward_and_backward() {
        let dev: TestDevice = Default::default();
        let x = dev
            .tensor([-4.0, -3.0, -2.0, 0.0, 1.5, 3.0, 4.0])
            .to_dtype::<TestDtype>();
        let y = hardswish(x.leaky_trace());
        assert_close_to_literal!(y, [0.0, 0.0, -0.33333333, 0.0, 1.125, 3.0, 4.0]);
        let grads = y.sum().backward();
        assert_close_to_literal!(grads.get(&x), [0.0, 0.0, -0.16666667, 0.5, 1.0, 1.0, 1.0]);
    }
}
