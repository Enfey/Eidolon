// RUN: not eidolon %s 2>&1 | FileCheck %s

// The findings label each result with its type in the source, thus each source
// result must be a scalar integer or float, not a struct of several scalars.
// CHECK: error: does not return one scalar per result (not yet supported)
gpu.module @structs {
  func.func @pair(%x: i32) -> !llvm.struct<(i32, i32)> {
    %poison = llvm.mlir.poison : !llvm.struct<(i32, i32)>
    %first = llvm.insertvalue %x, %poison[0] : !llvm.struct<(i32, i32)>
    %pair = llvm.insertvalue %x, %first[1] : !llvm.struct<(i32, i32)>
    return %pair : !llvm.struct<(i32, i32)>
  }
}