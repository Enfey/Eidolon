// RUN: not eidolon %s --target=%s 2>&1 | FileCheck %s

// The source given as its own target, as such the target is not deemed a lowered representation of the source.
// CHECK: remark: function @shuffles::@identity is not lowered in the target, so it is not checked
// CHECK: error: nothing to check: the target lowers no function of the source
gpu.module @shuffles {
  func.func @identity(%x: i32) -> i32 {
    return %x : i32
  }
}