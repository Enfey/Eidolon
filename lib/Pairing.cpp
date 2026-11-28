//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements the pairing.
///
//===----------------------------------------------------------------------===//

#include "eidolon/Pairing.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::eidolon;

/// Returns the qualified name of `function` together with the
/// `FlatSymbolRefAttr`'s of the `module` it is nested in, from outermost
/// nesting to innermost.
static SymbolRefAttr getQualifiedSymbolRef(FunctionOpInterface function,
                                           ModuleOp module) {
  SmallVector<FlatSymbolRefAttr> path;
  for (Operation *op = function; op != module; op = op->getParentOp())
    if (auto symbol = dyn_cast<SymbolOpInterface>(op))
      path.push_back(FlatSymbolRefAttr::get(symbol.getNameAttr()));
  std::reverse(path.begin(), path.end());
  return SymbolRefAttr::get(path.front().getAttr(),
                            ArrayRef(path).drop_front());
}

/// Returns whether `target` is a representation of `source that has not been
/// lowered. This is established via Operation Equivalence of source and target,
/// or `target` holding an `op` of the gpu dialect of that `source` also holds.
/// Checking such a pair would compare an op with itself and determine
/// refinement of the source where a lowering never affected the source and is
/// thus a vacuous conclusion.
static bool isNotLowered(FunctionOpInterface source,
                         FunctionOpInterface target) {
  if (OperationEquivalence::isEquivalentTo(
          source, target, OperationEquivalence::IgnoreLocations))
    return true;
  DenseSet<OperationName> gpuOps;
  source->walk([&](Operation *op) {
    if (op->getName().getDialectNamespace() ==
        gpu::GPUDialect::getDialectNamespace())
      gpuOps.insert(op->getName());
  });
  bool preservesGPUOp = false;
  target->walk(
      [&](Operation *op) { preservesGPUOp |= gpuOps.contains(op->getName()); });
  return preservesGPUOp;
}

FailureOr<SmallVector<FunctionPair>> eidolon::pairFunctions(ModuleOp source,
                                                            ModuleOp target) {
  SmallVector<FunctionPair> pairs;
  WalkResult walked = source->walk([&](FunctionOpInterface function) {
    if (function.isExternal())
      return WalkResult::advance();
    SymbolRefAttr name = getQualifiedSymbolRef(function, source);
    auto counterpart =
        dyn_cast_or_null<FunctionOpInterface>(target.lookupSymbol(name));
    if (!counterpart) {
      emitError(function.getLoc())
          << "no function named " << name << " in the target";
      return WalkResult::interrupt();
    }
    if (isNotLowered(function, counterpart))
      emitRemark(function.getLoc())
          << "function " << name
          << " is not lowered in the target, so it is not checked";
    else
      pairs.push_back({function, counterpart});
    return WalkResult::advance();
  });
  if (walked.wasInterrupted())
    return failure(); // The modules do not correspond to some degree (stops at
                      // first function in source that has no counterpart - see
                      // above)
  // An input with nothing to compare must not pass silently - pair.empty()
  // holds where no source function is lowered in the target, or where the
  // source has no functions whatsoever, or where the source bodies are all
  // empty
  if (pairs.empty())
    return emitError(
        source.getLoc(),
        "nothing to check: the target lowers no function of the source");
  return pairs;
}