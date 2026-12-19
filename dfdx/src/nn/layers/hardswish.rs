use crate::prelude::*;

/// Calls [crate::tensor_ops::hardswish()].
#[derive(Default, Debug, Clone, Copy, CustomModule)]
pub struct Hardswish;

impl<X: TryHardswish> Module<X> for Hardswish {
    type Output = X;

    fn try_forward(&self, x: X) -> Result<Self::Output, Error> {
        x.try_hardswish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardswish_layer() {
        let x = Cpu::default().tensor([-1.0f32, 0.0, 1.0]);
        assert_eq!(Hardswish.forward(x.clone()).array(), x.hardswish().array());
    }
}
