//===----------------------------------------------------------------------===//
///
/// \file
/// This file declares the pairing, which identifes which function of the target
/// module belongs to which function of the source module.
///
//===----------------------------------------------------------------------===//

#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

namespace mlir::eidolon {
/// A source function and the corresponding function it was lowered to.
struct FunctionPair {
  FunctionOpInterface source;
  FunctionOpInterface target;
};

/// Pairs every defined function of `source` with the function of the same name
/// in module `target`. If `target` has no corresponding function, then this
/// yields an error and stops. If there are no functions to check(i.e., all
/// source functions are not represented by the target), this yields
/// an error and stops. If the corresponding function in `target` exists but has
/// not been lowered, they are not paired and this is remarked.
FailureOr<SmallVector<FunctionPair>> pairFunctions(ModuleOp source,
                                                   ModuleOp target);
} // namespace mlir::eidolon