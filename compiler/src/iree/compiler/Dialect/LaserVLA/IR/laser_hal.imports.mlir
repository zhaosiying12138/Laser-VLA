vm.module @laser_hal {

vm.import private @cmd_dispatch(
  %cmd_buffer : !vm.ref<!hal.command_buffer>,
  %channel_id : i32,
  %kernel_id : !vm.buffer,
  %enable_pdl : i32,
  %num_inputs : i32,
  %num_outputs : i32,
  %bindings : tuple<!vm.ref<!hal.buffer>, i64, i64>...
)

vm.import private @arena_bind(
  %device : !vm.ref<!hal.device>,
  %arena_kind : i32,
  %offset_bytes : i64,
  %size_bytes : i64
) -> !vm.ref<!hal.buffer>

vm.import private @l2_prefetch(
  %device : !vm.ref<!hal.device>,
  %buffer : !vm.ref<!hal.buffer>,
  %bytes : i64,
  %channel_id : i32
)

}  // module
