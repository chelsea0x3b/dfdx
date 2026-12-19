#![cfg(feature = "safetensors")]

use dfdx_core::tensor::{AsArray, Cpu, TensorFrom};
use safetensors::tensor::{serialize, Dtype, SafeTensorError, SafeTensors, TensorView};

#[test]
fn load_safetensor_checks_shape_before_copying() {
    let view = TensorView::new(Dtype::U8, vec![1, 2], &[1, 2]).unwrap();
    let bytes = serialize([("weights", view)], &None).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let dev = Cpu::default();

    // The element count matches, but the dimensions do not.
    let mut column = dev.tensor([[3u8], [4]]);
    assert!(matches!(
        column.load_safetensor(&tensors, "weights"),
        Err(SafeTensorError::TensorInvalidInfo)
    ));
    assert_eq!(column.array(), [[3], [4]]);

    let mut row = dev.tensor([[0u8, 0]]);
    row.load_safetensor(&tensors, "weights").unwrap();
    assert_eq!(row.array(), [[1, 2]]);
}
