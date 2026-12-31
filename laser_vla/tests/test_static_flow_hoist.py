"""Check constant command motion at the Flow to Stream boundary."""
from pathlib import Path
import subprocess

import pytest

OPT = Path(__file__).resolve().parents[1] / 'build/iree/tools/laser_vla_opt/laser-vla-opt'

IR = '''
module attributes {laser.peak_vram_bytes = 256 : i64, laser.vram_budget_bytes = 512 : i64} {
  util.global private @p = dense<1> : tensor<7xi32>
  flow.func private @__laser_hal_cmd_0(%x: tensor<7xi32>) -> tensor<7xi32>
    attributes {laser_hal.kernel_spec = "laser_elem_generic_sm120|op=cast,M=1,K=7,dtype_in=i32,dtype_out=i32", nosideeffects}
  util.initializer attributes {laser.hoisted_init} {
    util.return
  }
  util.func public @infer(%input: tensor<7xi32>) -> (tensor<7xi32>, tensor<7xi32>) {
    %w = util.global.load @p : tensor<7xi32>
    %x = flow.call @__laser_hal_cmd_0(%w) : (tensor<7xi32>) -> tensor<7xi32>
    %y = flow.call @__laser_hal_cmd_0(%x) : (tensor<7xi32>) -> tensor<7xi32>
    %z = flow.call @__laser_hal_cmd_0(%input) : (tensor<7xi32>) -> tensor<7xi32>
    util.return %y, %z : tensor<7xi32>, tensor<7xi32>
  }
}
'''


@pytest.mark.parametrize('case', ['immutable', 'mutable', 'budget', 'opaque', 'tied', 'missing_effects'])
def test_static_result_cut(case):
    ir = IR
    if case == 'mutable':
        ir = ir.replace('private @p', 'private mutable @p')
    elif case == 'budget':
        ir = ir.replace('512 : i64', '511 : i64')
    elif case == 'tied':
        for arg in ('%x: tensor<7xi32>', '%w', '%x', '%input'):
            ty = '' if ':' in arg else ' : (tensor<7xi32>)'
            prefix = f'__laser_hal_cmd_0({arg}){ty} -> '
            ir = ir.replace(prefix + 'tensor<7xi32>', prefix + arg.split(':')[0])
    elif case == 'opaque':
        ir = ir.replace('laser_elem_generic_sm120', 'external_stateful')
    elif case == 'missing_effects':
        ir = ir.replace(', nosideeffects', '')
    proc = subprocess.run([OPT, '--laser-vla-order-flow-inits'], input=ir, text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    init, main = proc.stdout.split('util.func public @infer')
    hoisted = case == 'immutable'
    assert init.count('flow.call') == (2 if hoisted else 0)
    assert main.count('flow.call') == (1 if hoisted else 3)
    assert init.count('util.global.store') == int(hoisted)
    assert f'laser.static_hoisted_bytes = {256 if hoisted else 0} ' in init
    assert f'laser.peak_vram_bytes = {512 if hoisted else 256} ' in init
