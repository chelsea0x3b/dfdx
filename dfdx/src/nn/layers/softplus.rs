use crate::prelude::*;

/// Calls [crate::tensor_ops::softplus()].
#[derive(Default, Debug, Clone, Copy, CustomModule)]
pub struct SoftPlus;

impl<X: TrySoftPlus> Module<X> for SoftPlus {
    type Output = X;

    fn try_forward(&self, x: X) -> Result<Self::Output, Error> {
        x.try_softplus()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softplus_layer() {
        let x = Cpu::default().tensor([-1.0f32, 0.0, 1.0]);
        assert_eq!(SoftPlus.forward(x.clone()).array(), x.softplus().array());
    }
}
