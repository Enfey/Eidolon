gpu.module @arguments {
  llvm.func @identity_i32(%arg0: i64) -> i32 {
    %0 = llvm.mlir.constant(0 : i32) : i32
    llvm.return %0 : i32
  }
}