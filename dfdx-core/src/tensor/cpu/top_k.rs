use super::{Cpu, LendingIterator};
use crate::{
    shapes::*,
    tensor::{Tensor, TensorFromVec},
};
use std::vec::Vec;

impl<S: Shape, E: Unit + num_traits::Float, T> Tensor<S, E, Cpu, T> {
    fn top_k_indices<Out: Shape>(
        &self,
        width: usize,
        k: usize,
        shape: Out,
    ) -> Tensor<Out, usize, Cpu> {
        assert!(k <= width, "k exceeds the last dimension");
        let mut indices = Vec::with_capacity(shape.num_elements());
        if shape.num_elements() > 0 {
            let mut values = self.iter();
            let mut row = Vec::with_capacity(width);
            for _ in 0..self.shape.num_elements() / width {
                row.clear();
                for i in 0..width {
                    row.push((i, *values.next().unwrap()));
                }
                let by_score = |&(i, x): &(usize, E), &(j, y): &(usize, E)| {
                    y.partial_cmp(&x)
                        .unwrap_or_else(|| x.is_nan().cmp(&y.is_nan()))
                        .then_with(|| i.cmp(&j))
                };
                if k < width {
                    row.select_nth_unstable_by(k, by_score);
                }
                row[..k].sort_unstable_by(by_score);
                indices.extend(row[..k].iter().map(|&(i, _)| i));
            }
        }
        self.device.tensor_from_vec(indices, shape)
    }
}

macro_rules! impl_top_k {
    ($($dim:ident: $i:tt,)* @ $last:tt) => {
        impl<$($dim: Dim,)* N: Dim, E: Unit + num_traits::Float, T> Tensor<($($dim,)* N,), E, Cpu, T> {
            /// Returns the indices of the k largest scores along the last axis.
            /// Scores are sorted descending, with NaNs last and lower indices
            /// first for equal scores. The result has no gradient tape.
            ///
            /// # Panics
            /// Panics if k exceeds the last dimension.
            pub fn top_k<K: Dim>(&self, k: K) -> Tensor<($($dim,)* K,), usize, Cpu> {
                self.top_k_indices(self.shape.$last.size(), k.size(), ($(self.shape.$i,)* k,))
            }
        }
    };
}

impl_top_k!(@ 0);
impl_top_k!(A: 0, @ 1);
impl_top_k!(A: 0, B: 1, @ 2);
impl_top_k!(A: 0, B: 1, C: 2, @ 3);
impl_top_k!(A: 0, B: 1, C: 2, D: 3, @ 4);
impl_top_k!(A: 0, B: 1, C: 2, D: 3, F: 4, @ 5);

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    #[test]
    fn top_k_static_and_dynamic() {
        let x = Cpu::default().tensor([[1.0f32, 3., 3., 2.], [f32::NAN, -1., f32::NAN, 2.]]);
        let two: Tensor<Rank2<2, 2>, usize, _> = x.top_k(Const);
        assert_eq!(two.array(), [[1, 2], [3, 1]]);
        let all: Tensor<(Const<2>, usize), usize, _> = x.top_k(4);
        assert_eq!(all.as_vec(), [1, 2, 3, 0, 3, 1, 0, 2]);
        assert_eq!(x.top_k(0).shape().concrete(), [2, 0]);
    }

    #[test]
    fn top_k_strided_and_empty() {
        let dev = Cpu::default();
        let x = dev.tensor([[1.0f64, 4., 3.], [2., 0., 5.]]);
        let y = x.permute::<Rank2<3, 2>, _>();
        assert_eq!(y.top_k(Const::<1>).array(), [[1], [0], [1]]);
        let empty: Tensor<_, f32, _> = dev.zeros_like(&(2, 0));
        assert!(empty.top_k(0).as_vec().is_empty());
    }

    #[test]
    #[should_panic(expected = "k exceeds the last dimension")]
    fn top_k_out_of_bounds() {
        let _ = Cpu::default().tensor([1.0f32]).top_k(2);
    }
}
