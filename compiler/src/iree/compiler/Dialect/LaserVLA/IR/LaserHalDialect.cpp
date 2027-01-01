// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLADialect.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLATypes.h"
#include "iree/compiler/Dialect/LaserVLA/IR/laser_hal.imports.h"
#include "iree/compiler/Dialect/VM/Conversion/ConversionDialectInterface.h"
#include "iree/compiler/Dialect/VM/Conversion/ImportUtils.h"
#include "iree/compiler/Dialect/VM/IR/VMOps.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/InliningUtils.h"

#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalAttrs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalTypes.cpp.inc"

namespace mlir::iree_compiler::IREE::LaserVLA::HAL {

namespace {

static Value getOrLookupDefaultHalDevice(Location loc, Operation *op,
                                         IREE::VM::ImportOp devicesGetImport,
                                         ConversionPatternRewriter &rewriter) {
  if (Block *parentBlock = op->getBlock()) {
    for (BlockArgument arg : parentBlock->getArguments()) {
      if (auto refTy = dyn_cast<IREE::VM::RefType>(arg.getType())) {
        if (isa<IREE::HAL::DeviceType>(refTy.getObjectType())) {
          return arg;
        }
      }
    }
    for (Operation &sibling : *parentBlock) {
      if (&sibling == op) {
        break;
      }
      for (Value res : sibling.getResults()) {
        if (auto refTy = dyn_cast<IREE::VM::RefType>(res.getType())) {
          if (isa<IREE::HAL::DeviceType>(refTy.getObjectType())) {
            return res;
          }
        }
      }
    }
  }
  if (devicesGetImport) {
    Value devIdx = IREE::VM::ConstI32Op::create(rewriter, loc, 0);
    auto callOp = IREE::VM::CallOp::create(
        rewriter, loc, SymbolRefAttr::get(devicesGetImport),
        devicesGetImport.getFunctionType().getResults(), ValueRange{devIdx});
    copyImportAttrs(devicesGetImport, callOp);
    return callOp.getResult(0);
  }
  return IREE::VM::ConstRefZeroOp::create(
      rewriter, loc,
      IREE::VM::RefType::get(rewriter.getType<IREE::HAL::DeviceType>()));
}

struct LaserHalArenaBindToVM : public OpConversionPattern<ArenaBindOp> {
  LaserHalArenaBindToVM(MLIRContext *context, SymbolTable &importSymbols,
                        TypeConverter &typeConverter)
      : OpConversionPattern<ArenaBindOp>(typeConverter, context) {
    importOp = importSymbols.lookup<IREE::VM::ImportOp>("laser_hal.arena_bind");
    devicesGetImport =
        importSymbols.lookup<IREE::VM::ImportOp>("hal.devices.get");
  }

  LogicalResult
  matchAndRewrite(ArenaBindOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!importOp) {
      return failure();
    }
    Location loc = op.getLoc();
    Value deviceVal =
        getOrLookupDefaultHalDevice(loc, op, devicesGetImport, rewriter);
    Value kindVal = IREE::VM::ConstI32Op::create(
        rewriter, loc, static_cast<int32_t>(op.getArenaKind()));
    Value offsetVal =
        IREE::VM::ConstI64Op::create(rewriter, loc, op.getOffsetBytes());
    Value sizeVal =
        IREE::VM::ConstI64Op::create(rewriter, loc, op.getSizeBytes());
    auto callOp = rewriter.replaceOpWithNewOp<IREE::VM::CallOp>(
        op, SymbolRefAttr::get(importOp),
        importOp.getFunctionType().getResults(),
        ValueRange{deviceVal, kindVal, offsetVal, sizeVal});
    copyImportAttrs(importOp, callOp);
    return success();
  }

private:
  mutable IREE::VM::ImportOp importOp;
  mutable IREE::VM::ImportOp devicesGetImport;
};

struct LaserHalL2PrefetchToVM : public OpConversionPattern<L2PrefetchOp> {
  LaserHalL2PrefetchToVM(MLIRContext *context, SymbolTable &importSymbols,
                         TypeConverter &typeConverter)
      : OpConversionPattern<L2PrefetchOp>(typeConverter, context) {
    importOp =
        importSymbols.lookup<IREE::VM::ImportOp>("laser_hal.l2_prefetch");
    devicesGetImport =
        importSymbols.lookup<IREE::VM::ImportOp>("hal.devices.get");
  }

  LogicalResult
  matchAndRewrite(L2PrefetchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!importOp) {
      return failure();
    }
    Location loc = op.getLoc();
    Value deviceVal =
        getOrLookupDefaultHalDevice(loc, op, devicesGetImport, rewriter);
    Value bufVal = adaptor.getBufferOrTensor();
    if (!isa<IREE::VM::RefType>(bufVal.getType())) {
      bufVal = IREE::VM::ConstRefZeroOp::create(
          rewriter, loc,
          IREE::VM::RefType::get(rewriter.getType<IREE::HAL::BufferType>()));
    }
    Value bytesVal =
        IREE::VM::ConstI64Op::create(rewriter, loc, op.getBytes());
    Value chanVal = IREE::VM::ConstI32Op::create(
        rewriter, loc, static_cast<int32_t>(op.getLane()));
    auto callOp = rewriter.replaceOpWithNewOp<IREE::VM::CallOp>(
        op, SymbolRefAttr::get(importOp),
        importOp.getFunctionType().getResults(),
        ValueRange{deviceVal, bufVal, bytesVal, chanVal});
    copyImportAttrs(importOp, callOp);
    return success();
  }

private:
  mutable IREE::VM::ImportOp importOp;
  mutable IREE::VM::ImportOp devicesGetImport;
};

struct LaserHalCmdDispatchToVM : public OpConversionPattern<CmdDispatchOp> {
  LaserHalCmdDispatchToVM(MLIRContext *context, SymbolTable &importSymbols,
                          TypeConverter &typeConverter)
      : OpConversionPattern<CmdDispatchOp>(typeConverter, context) {
    importOp =
        importSymbols.lookup<IREE::VM::ImportOp>("laser_hal.cmd_dispatch");
  }

  LogicalResult
  matchAndRewrite(CmdDispatchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!importOp) {
      return failure();
    }
    Location loc = op.getLoc();
    Value cmdBuf = adaptor.getCommandBuffer();
    if (!isa<IREE::VM::RefType>(cmdBuf.getType())) {
      cmdBuf = IREE::VM::ConstRefZeroOp::create(
          rewriter, loc,
          IREE::VM::RefType::get(
              rewriter.getType<IREE::HAL::CommandBufferType>()));
    }
    Value channelVal =
        IREE::VM::ConstI32Op::create(rewriter, loc, op.getChannelId());
    Value kernelSpecBuf = IREE::VM::RodataInlineOp::create(
        rewriter, loc, rewriter.getStringAttr(op.getKernelSpec()));
    Value pdlVal =
        IREE::VM::ConstI32Op::create(rewriter, loc, op.getEnablePdl());
    Value ninVal =
        IREE::VM::ConstI32Op::create(rewriter, loc, op.getNumInputs());
    Value noutVal =
        IREE::VM::ConstI32Op::create(rewriter, loc, op.getNumOutputs());

    SmallVector<Value> callOperands = {
        cmdBuf, channelVal, kernelSpecBuf, pdlVal, ninVal, noutVal};
    auto buffers = adaptor.getBindingBuffers();
    auto offsets = adaptor.getBindingOffsets();
    auto lengths = adaptor.getBindingLengths();
    SmallVector<int16_t> segmentSizes = {
        /*cmd_buffer=*/-1,
        /*channel_id=*/-1,
        /*kernel_id=*/-1,
        /*enable_pdl=*/-1,
        /*num_inputs=*/-1,
        /*num_outputs=*/-1,
        /*bindings=*/static_cast<int16_t>(buffers.size()),
    };
    for (auto [buf, off, len] : llvm::zip_equal(buffers, offsets, lengths)) {
      callOperands.push_back(buf);
      callOperands.push_back(
          castToImportType(off, rewriter.getI64Type(), rewriter));
      callOperands.push_back(
          castToImportType(len, rewriter.getI64Type(), rewriter));
    }
    auto importType = importOp.getFunctionType();
    auto callOp = rewriter.replaceOpWithNewOp<IREE::VM::CallVariadicOp>(
        op, SymbolRefAttr::get(importOp), importType.getResults(), segmentSizes,
        importType.getInputs(), callOperands);
    copyImportAttrs(importOp, callOp);
    return success();
  }

private:
  mutable IREE::VM::ImportOp importOp;
};

class LaserHalToVMConversionInterface : public VMConversionDialectInterface {
public:
  using VMConversionDialectInterface::VMConversionDialectInterface;

  OwningOpRef<mlir::ModuleOp> parseVMImportModule() const override {
    const auto *file = iree_laser_hal_imports_create();
    return mlir::parseSourceString<mlir::ModuleOp>(
        StringRef(file->data, file->size), getDialect()->getContext());
  }

  void
  populateVMConversionPatterns(SymbolTable &importSymbols,
                               RewritePatternSet &patterns,
                               ConversionTarget &conversionTarget,
                               TypeConverter &typeConverter) const override {
    patterns.insert<LaserHalArenaBindToVM, LaserHalL2PrefetchToVM,
                    LaserHalCmdDispatchToVM>(getDialect()->getContext(),
                                             importSymbols, typeConverter);
    typeConverter.addConversion([](ArenaSliceType sliceType) -> Type {
      return IREE::VM::RefType::get(
          IREE::HAL::BufferType::get(sliceType.getContext()));
    });
  }
};

struct LaserHalInlinerInterface : public DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;
  bool isLegalToInline(Operation *, Operation *, bool) const final {
    return true;
  }
  bool isLegalToInline(Region *, Region *, bool, IRMapping &) const final {
    return true;
  }
  bool isLegalToInline(Operation *, Region *, bool, IRMapping &) const final {
    return true;
  }
};

} // namespace

void LaserHalDialect::initialize() {
  getContext()->loadDialect<IREE::HAL::HALDialect, VLA::VlaDialect,
                            Sched::LaserSchedDialect>();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalAttrs.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalOps.cpp.inc"
      >();
  addInterfaces<LaserHalToVMConversionInterface, LaserHalInlinerInterface>();
}

} // namespace mlir::iree_compiler::IREE::LaserVLA::HAL
