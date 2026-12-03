"""Lower the two published ONNX audio encoders through torch."""

from functools import cache

import numpy as np
import torch


@cache
def register_onnx_ops():
    from onnx2torch.node_converters.comparisons import _
    from onnx2torch.node_converters.registry import add_converter

    # Opset 16 added bfloat16 to this schema. The shipped graph compares
    # integers, so the existing comparison implementation remains exact.
    add_converter(operation_type='GreaterOrEqual', version=16)(_)


def load_encoder(path):
    import onnx
    from onnx2torch import convert

    register_onnx_ops()
    return convert(onnx.load(path)).eval()


def register_mil_ops():
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch.ops import _get_inputs, register_torch_op

    @register_torch_op
    def prod(context, node):
        inputs = _get_inputs(context, node)
        options = {}
        if len(inputs) == 4:
            options = {'axes': [int(inputs[1].val)], 'keep_dims': bool(inputs[2].val)}
        elif len(inputs) != 2:
            raise ValueError('Unsupported speaker stats reduction')
        context.add(mb.reduce_prod(x=inputs[0], name=node.name, **options), node.name)

    @register_torch_op
    def greater_equal(context, node):
        left, right = _get_inputs(context, node, expected=2)
        context.add(mb.greater_equal(x=left, y=right, name=node.name), node.name)

    # NumPy exposes intc and int32 as distinct scalar classes on Windows.
    if np.intc is not np.int32:
        from coremltools.converters.mil.mil.ops.defs.iOS15.elementwise_binary import floor_div

        original = floor_div.get_operator

        def get_operator(op):
            divide = original(op)

            def apply(left, right):
                value = divide(left, right)
                if np.asarray(value).dtype.type is np.intc:
                    return np.asarray(value, dtype=np.int32)
                return value

            return apply

        floor_div.get_operator = get_operator


def verify_encoder(module, path, inputs):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    expected, = session.run(None, {value.name: tensor.numpy()
                                  for value, tensor in zip(session.get_inputs(), inputs.values(), strict=True)})
    with torch.no_grad():
        actual = module(*inputs.values()).numpy()
    print(f'{path.name} bridge parity: shape {actual.shape}', flush=True)
    if np.issubdtype(expected.dtype, np.integer):
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, atol=0.002, rtol=0.002)
