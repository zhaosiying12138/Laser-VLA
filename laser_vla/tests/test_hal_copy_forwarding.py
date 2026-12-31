"""Black-box MLIR checks for lifetime-safe forwarding and arena admission."""
from pathlib import Path
import subprocess

import pytest

OPT = Path(__file__).resolve().parents[1] / 'build/iree/tools/laser_vla_opt/laser-vla-opt'

HEADER = '''
module {
  util.func public @test(%dev: !hal.device, %wait: !hal.fence, %sig: !hal.fence,
                         %pool: i64, %cmd: !hal.command_buffer, %size: index) {
    %aff = arith.constant -1 : i64
    %zero = arith.constant 0 : index
    %half = arith.constant 512 : index
    %sz = arith.constant 1024 : index
    %mem = hal.memory_type<"DeviceVisible|DeviceLocal"> : i32
    %use = hal.buffer_usage<"TransferSource|TransferTarget|DispatchStorageRead|DispatchStorageWrite"> : i32
'''
ALLOC = ('    %BUF = hal.device.queue.alloca<%dev : !hal.device> affinity(%aff) wait(%wait) '
         'signal(%sig) pool(%pool) type(%mem) usage(%use) flags("None") : !hal.buffer{%sz}\n')
BARRIER = ('    hal.command_buffer.execution_barrier<%cmd : !hal.command_buffer> '
           'source("Dispatch|Transfer|CommandRetire") target("CommandIssue|Dispatch|Transfer") flags("None")\n')
COPY = ('    hal.command_buffer.copy_buffer<%cmd : !hal.command_buffer> source(%scratch : !hal.buffer)[%zero] '
        'target(%dst : !hal.buffer)[%zero] length(%sz) flags("None")\n')
DISPATCH = ('    laser_hal.cmd_dispatch "laser_elem_generic_sm120|op=cast,M=16,K=32,bcast=0,dtype_in=bf16,dtype_out=bf16" '
            'cmd(%cmd : !hal.command_buffer) ch = 2 pdl = 0 ins = 1 outs = 1 '
            'bufs(%src, %scratch : !hal.buffer, !hal.buffer) offs(%zero, %zero) lens(%sz, %sz)\n')
END = '    util.return\n  }\n}\n'


def run(ir, flag):
    return subprocess.run([str(OPT), flag], input=ir, text=True, capture_output=True)


@pytest.mark.parametrize('case', ['valid', 'read_again', 'partial', 'alias', 'offset'])
def test_private_result_forwarding(case):
    ir = HEADER + ''.join(ALLOC.replace('BUF', key) for key in ('src', 'scratch', 'dst'))
    transfer = COPY
    if case == 'partial':
        transfer = COPY.replace('length(%sz)', 'length(%half)')
    if case == 'alias':
        transfer = COPY.replace('%dst', '%src')
    if case == 'offset':
        transfer = COPY.replace('target(%dst : !hal.buffer)[%zero]', 'target(%dst : !hal.buffer)[%half]')
    ir += DISPATCH + BARRIER + transfer + BARRIER
    if case == 'read_again':
        ir += COPY + BARRIER
    proc = run(ir + END, '--laser-vla-rewrite-hal-cmds')
    assert proc.returncode == 0, proc.stderr
    assert ('hal.command_buffer.copy_buffer' not in proc.stdout) == (case == 'valid')
    assert proc.stdout.count('hal.command_buffer.execution_barrier') == (1 if case == 'valid' else 3 if case == 'read_again' else 2)


def test_arena_rejects_unbounded_allocations():
    ir = HEADER + ALLOC.replace('BUF', 'src').replace('{%sz}', '{%size}')
    ir += ALLOC.replace('BUF', 'scratch') + DISPATCH + END
    proc = run(ir, '--laser-vla-emplace-arenas')
    assert proc.returncode != 0 and 'bounded constant allocation size' in proc.stderr


def test_submitted_plan_uses_real_ranges_and_serial_order(tmp_path):
    import json
    ir = HEADER + ''.join(ALLOC.replace('BUF', key) for key in ('src', 'scratch', 'dst'))
    path = tmp_path / 'submitted.json'
    proc = run(ir + DISPATCH + BARRIER + COPY + BARRIER + END,
               f'--laser-vla-emplace-arenas=plan-out={path}')
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(path.read_text())
    des = plan['des_summary']
    assert des['basis'] == 'hal_commands'
    assert des['dynamic_dispatches'] == 1 and des['copy_count'] == 1
    assert des['copy_bytes'] == 1024
    command, transfer = plan['predicted_slices']
    assert command['bytes_in'] == command['bytes_out'] == 1024
    assert command['t_start_us'] == 0 < command['t_end_us']
    assert transfer['t_start_us'] == command['t_end_us']
    assert transfer['t_end_us'] == des['makespan_us']
