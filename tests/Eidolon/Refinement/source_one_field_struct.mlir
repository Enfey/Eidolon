// RUN: not eidolon %s 2>&1 | FileCheck %s

// CHECK: error: returns '!llvm.struct<(i32)>' (not yet supported)
gpu.module @structs {
  func.func @wrap(%x: i32) -> !llvm.struct<(i32)> {
    %poison = llvm.mlir.poison : !llvm.struct<(i32)>
    %wrapped = llvm.insertvalue %x, %poison[0] : !llvm.struct<(i32)>
    return %wrapped : !llvm.struct<(i32)>
  }
}