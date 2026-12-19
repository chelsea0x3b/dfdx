use crate::tensor_ops::cpu_kernels::UnaryDerivative;

impl<F: num_traits::Float> UnaryDerivative<F> for super::SoftPlusKernelOp {
    const DF_USES_FX: bool = false;
    const HAS_CONST_DF: bool = false;

    fn f(&self, &x: &F) -> F {
        x.max(F::zero()) + (-x.abs()).exp().ln_1p()
    }

    fn df(&self, &x: &F) -> F {
        let e = (-x.abs()).exp();
        if x < F::zero() {
            e / (F::one() + e)
        } else {
            F::one() / (F::one() + e)
        }
    }
}
