gpu.module @shuffles {
  llvm.func @shuffle_xor(%arg0: f32) -> f32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    %1 = llvm.mlir.constant(32 : i32) : i32
    %2, %3 = gpu.shuffle xor %arg0, %0, %1 : f32
    llvm.return %2 : f32
  }
}