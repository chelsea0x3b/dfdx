use crate::tensor_ops::cpu_kernels::UnaryDerivative;

impl<F: num_traits::Float> UnaryDerivative<F> for super::HardswishKernelOp {
    const DF_USES_FX: bool = false;
    const HAS_CONST_DF: bool = false;

    fn f(&self, &x: &F) -> F {
        let three = F::from(3).unwrap();
        if x <= -three {
            F::zero()
        } else if x >= three {
            x
        } else {
            x * (x + three) / (three + three)
        }
    }

    fn df(&self, &x: &F) -> F {
        let three = F::from(3).unwrap();
        if x <= -three {
            F::zero()
        } else if x >= three {
            F::one()
        } else {
            x / three + F::from(0.5).unwrap()
        }
    }
}
