use super::{
    cpu_kernels::UnaryDerivative,
    ops::{try_unary_op, UnaryKernel},
};
use crate::{shapes::*, tensor::*};
use std::borrow::Cow;

#[derive(Clone)]
struct Map<F, G>(F, G);

impl<E: Dtype, F: Fn(E) -> E, G: Fn(E) -> E> UnaryDerivative<E> for Map<F, G> {
    const DF_USES_FX: bool = false;
    const HAS_CONST_DF: bool = false;

    fn f(&self, &x: &E) -> E {
        (self.0)(x)
    }

    fn df(&self, &x: &E) -> E {
        (self.1)(x)
    }
}

impl<S: Shape, E: Dtype> Tensor<S, E, Cpu> {
    /// Applies a function elementwise on the CPU, preserving the tensor's strides.
    /// Broadcast elements that share storage are evaluated once.
    pub fn map(self, f: impl Fn(E) -> E) -> Self {
        let dev = self.device().clone();
        dev.forward(Map(f, |_: E| E::default()), Cow::Owned(self))
            .unwrap()
    }
}

impl<S: Shape, E: Dtype> Tensor<S, E, Cpu, OwnedTape<E, Cpu>> {
    /// Applies a function elementwise on the CPU. The second function evaluates
    /// its derivative at each original input when backpropagating.
    pub fn map(
        self,
        f: impl Fn(E) -> E + Clone + 'static,
        df: impl Fn(E) -> E + Clone + 'static,
    ) -> Self {
        try_unary_op(Map(f, df), self).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_ops::*;

    #[test]
    fn map_preserves_views_and_shared_input() {
        let x = Cpu::default().tensor([1.0f32, 2.0]);
        let offset = 3.0;
        let y = x
            .clone()
            .broadcast::<Rank2<2, 2>, Axis<0>>()
            .map(|v| v + offset);
        assert_eq!(y.array(), [[4., 5.], [4., 5.]]);
        assert_eq!(x.array(), [1., 2.]);
    }

    #[test]
    fn map_uses_derivative_at_input() {
        let x = Cpu::default().tensor([-2.0f32, 0., 3.]);
        let scale = 2.0;
        let y = x
            .leaky_trace()
            .map(move |v| scale * v * v, move |v| 2. * scale * v);
        assert_eq!(y.array(), [8., 0., 18.]);
        let grads = (y * 3.).sum().backward();
        assert_eq!(grads.get(&x).array(), [-24., 0., 36.]);
    }
}
