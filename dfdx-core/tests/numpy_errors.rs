#![cfg(feature = "numpy")]

use dfdx_core::prelude::*;

#[test]
fn downstream_code_can_propagate_numpy_errors() {
    fn load(path: &std::path::Path) -> Result<(), NpzError> {
        let mut tensor = Cpu::default().tensor([0.0f32]);
        tensor.load_from_npy(path)?;
        Ok(())
    }

    let file = tempfile::NamedTempFile::new().unwrap();
    assert!(
        matches!(load(file.path()), Err(NpzError::Npy(NpyError::IoError(e)))
        if e.kind() == std::io::ErrorKind::UnexpectedEof)
    );
}
