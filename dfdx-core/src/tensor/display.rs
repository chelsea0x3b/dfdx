use super::{Storage, Tensor};
use crate::shapes::Shape;
use std::fmt::{self, Display, Formatter};

/// Formats values in logical row-major order, copying them to the host first.
/// Numeric formatting options apply to each element.
impl<S: Shape, E: Display, D: Storage<E>, T> Display for Tensor<S, E, D, T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        fn fmt_axis<E: Display>(
            f: &mut Formatter<'_>,
            dims: &[usize],
            values: &mut std::slice::Iter<'_, E>,
        ) -> fmt::Result {
            if let Some((&len, tail)) = dims.split_first() {
                f.write_str("[")?;
                for i in 0..len {
                    if i != 0 {
                        f.write_str(", ")?;
                    }
                    fmt_axis(f, tail, values)?;
                }
                f.write_str("]")
            } else {
                Display::fmt(values.next().unwrap(), f)
            }
        }

        fmt_axis(f, self.shape.concrete().as_ref(), &mut self.as_vec().iter())
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    #[test]
    fn display_scalar_and_matrix() {
        let dev = Cpu::default();
        assert_eq!(std::format!("{:.2}", dev.tensor(1.5f32)), "1.50");
        let x = dev.tensor([[1i32, 2, 3], [4, 5, 6]]);
        let y = x.permute::<Rank2<3, 2>, _>();
        assert_eq!(std::format!("{y}"), "[[1, 4], [2, 5], [3, 6]]");
    }

    #[test]
    fn display_empty_axis_and_broadcast() {
        let dev = Cpu::default();
        let x: Tensor<_, f32, _> = dev.zeros_like(&(2, 0));
        assert_eq!(std::format!("{x}"), "[[], []]");
        let y = dev
            .tensor([false, true])
            .broadcast::<Rank2<2, 2>, Axis<0>>();
        assert_eq!(std::format!("{y}"), "[[false, true], [false, true]]");
    }
}
