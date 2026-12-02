"""Stage8 graph transformations for the frozen Linger INT8 encoders.

Graph export alone is NOT a certificate for the vendor integer implementation.
Use edge.optimize_deployment --verify-vendor for that additional check.
"""
import copy
import math

import numpy as np
import onnx
from onnx import TensorProto, helper


def _producers(model):
    if model.graph.sparse_initializer:
        raise ValueError('Sparse initializers are unsupported')
    result = {}
    for node in model.graph.node:
        if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
               for a in node.attribute):
            raise ValueError('Control-flow/subgraphs require a separate dependency analysis')
        for output in node.output:
            if output:
                if output in result:
                    raise ValueError(f'Duplicate tensor producer: {output}')
                result[output] = node
    return result


def _reachable(model, output_names):
    producers = _producers(model)
    inputs = {x.name for x in model.graph.input}
    initializers = {x.name for x in model.graph.initializer}
    needed, visiting = set(), set()

    def visit(tensor):
        if not tensor or tensor in needed:
            return
        if tensor in visiting:
            raise ValueError('Graph contains a cycle')
        visiting.add(tensor)
        if tensor in producers:
            for source in producers[tensor].input:
                visit(source)
        elif tensor not in inputs | initializers:
            raise ValueError(f'Unresolved tensor: {tensor}')
        visiting.remove(tensor)
        needed.add(tensor)

    for name in output_names:
        visit(name)
    return needed


def slice_outputs(model, output_names):
    """Backward dependency slice, retaining output names, types and metadata."""
    declared = {x.name: x for x in model.graph.output}
    if not output_names or len(set(output_names)) != len(output_names):
        raise ValueError('Select at least one distinct output')
    if not set(output_names) <= declared.keys():
        raise ValueError('Requested output is not declared by the graph')
    needed = _reachable(model, output_names)
    result = copy.deepcopy(model)
    for field, values in (
        ('node', [n for n in model.graph.node if any(t in needed for t in n.output)]),
        ('input', [x for x in model.graph.input if x.name in needed]),
        ('output', [declared[name] for name in output_names]),
        ('initializer', [x for x in model.graph.initializer if x.name in needed]),
        ('value_info', [x for x in model.graph.value_info if x.name in needed]),
    ):
        target = getattr(result.graph, field)
        del target[:]
        target.extend(copy.deepcopy(values))
    return result


def select_inactive_add(model, node_name=None):
    """Accept only the archived signed INT8, aligned-scale Venus QAdd contract."""
    _producers(model)
    candidates = [(i, n) for i, n in enumerate(model.graph.node)
                  if n.op_type == 'QAdd' and (node_name is None or n.name == node_name)]
    if len(candidates) != 1:
        raise ValueError('Expected one QAdd; specify a unique --add-node when necessary')
    index, node = candidates[0]
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    expected = dict(scale_x=128., scale_y=134217728., scale_o=128.,
                    x_bits=8, y_bits=8, o_bits=8)
    if len(node.input) != 2 or len(node.output) != 1 or not all(node.input):
        raise ValueError('Expected a two-input, one-output QAdd')
    if any(attrs.get(k) != v for k, v in expected.items()):
        raise ValueError('QAdd does not match the frozen 2^-7 / 2^-27 signed INT8 contract')
    if node.domain != 'linger' or attrs.get('quant_mode') != b'floor_add':
        raise ValueError('Expected the archived linger QAdd floor_add implementation')
    if set(attrs) - (set(expected) | {'platform', 'quant_mode'}):
        raise ValueError('Unrecognized QAdd attributes require a new proof contract')
    platform = attrs.get('platform')
    if platform not in (None, b'venus', 'venus'):
        raise ValueError('Expected the Venus quantization platform')
    bound = 128 * attrs['scale_o'] / attrs['scale_y']
    if not math.isfinite(bound) or bound >= .5:
        raise ValueError('Local branch can affect integer rounding')
    # Mathematical reference, deliberately separate from actual C execution.
    x, y = int8_pairs()
    reference = np.clip(np.rint(x.astype(np.float64) +
                               y.astype(np.float64) * attrs['scale_o'] / attrs['scale_y']),
                        -128, 127).astype(np.int8)
    if not np.array_equal(reference, x):
        raise ValueError('Integer reference is not identity')
    certificate = {**expected, 'node': node.name, 'bound_in_output_lsb': bound,
                   'mathematical_pairs': 65536, 'mathematical_identity': True,
                   'vendor_verified': False, 'board_verified': False,
                   'conditional_on_fixed_quantization': True,
                   'original_float_model_pruned': False}
    return index, node, certificate


def int8_pairs():
    """Each signed pair occurs once; runner receives already quantized inputs."""
    values = np.arange(-128, 128, dtype=np.int8)
    x = np.broadcast_to(values[:, None], (256, 256)).copy().reshape(1, 1, 256, 256)
    y = np.broadcast_to(values[None, :], (256, 256)).copy().reshape(1, 1, 256, 256)
    return x, y


def make_add_proof(model, node_name=None):
    _, node, certificate = select_inactive_add(model, node_name)
    add = copy.deepcopy(node)
    add.input[:] = ['qx', 'qy']
    add.output[:] = ['sum']
    nodes = [helper.make_node('Quant', ['x'], ['qx'], name='qx', domain='linger',
                              scale_x=128., platform='venus', data_bits=8),
             helper.make_node('Quant', ['y'], ['qy'], name='qy', domain='linger',
                              scale_x=134217728., platform='venus', data_bits=8),
             add,
             helper.make_node('Dequant', ['sum'], ['out'], name='dequant',
                              domain='linger', scale_o=128.)]
    shape = [1, 1, 256, 256]
    proof = helper.make_model(helper.make_graph(nodes, 'all_int8_add_pairs',
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in ('x', 'y')],
        [helper.make_tensor_value_info('out', TensorProto.FLOAT, shape)]),
        opset_imports=copy.deepcopy(list(model.opset_import)))
    proof.ir_version = model.ir_version
    return proof, certificate


def prune_inactive_add(model, node_name=None):
    """Bypass QAdd input 1 then delete only nodes unreachable from ALL outputs."""
    index, node, certificate = select_inactive_add(model, node_name)
    result = copy.deepcopy(model)
    old, replacement = node.output[0], node.input[0]
    del result.graph.node[index]
    for consumer in result.graph.node:
        for i, name in enumerate(consumer.input):
            if name == old:
                consumer.input[i] = replacement
    # Preserve public output names even if the QAdd was itself a graph output.
    if any(x.name == old for x in result.graph.output):
        result.graph.node.append(helper.make_node('Identity', [replacement], [old],
                                                  name='preserve_pruned_add_output'))
    before = len(model.graph.node)
    result = slice_outputs(result, [x.name for x in result.graph.output])
    certificate['removed_nodes'] = before - len(result.graph.node)
    return result, certificate


def extract_audio(model):
    result = slice_outputs(model, ['audio_tokens'])
    if [x.name for x in result.graph.input] != ['audio']:
        raise ValueError('Audio output still depends on non-audio inputs')
    if any('face.' in name for n in result.graph.node for name in n.input):
        raise ValueError('Visual dependency remains in audio graph')
    return result
