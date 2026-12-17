"""Native omitted constants follow Triton's binder without changing device ABI."""
import inspect
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/aot'))
from triton_kernels import bind_constexpr_defaults

try:
    import triton
    import triton.language as tl
except ImportError:
    print('QVAC_GRID_TEST_SKIPPED: Triton unavailable')
    sys.exit(77)


@triton.jit
def kernel(x, required: tl.constexpr, split: tl.constexpr = 0,
           dedup: tl.constexpr = False, columns: tl.constexpr = 1):
    pass


@triton.jit
def runtime_default(x, value=0):
    pass


full = [('*bf16', 'D'), ('constexpr', 256), ('constexpr', 0),
        ('constexpr', False), ('constexpr', 1)]
for count in range(2, len(full) + 1):
    assert bind_constexpr_defaults(kernel, full[:count]) == full
    # Triton's own signature binding supplies the same values.
    bound = inspect.signature(kernel.fn).bind('pointer', 256)
    bound.apply_defaults()
    assert [entry[1] for entry in full[1:]] == list(bound.arguments.values())[1:]
explicit = full[:2] + [('constexpr', 128), ('constexpr', True), ('constexpr', 8)]
assert bind_constexpr_defaults(kernel, explicit) == explicit
for fn, args in [(kernel, full[:1]), (kernel, full + [('constexpr', 0)]),
                 (runtime_default, full[:1])]:
    try:
        bind_constexpr_defaults(fn, args)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid native ABI accepted')
print('Triton default binding and required/runtime/extra argument rejects pass')
