"""Equivalent sparse dense weights avoid VENUS's at-most-eight-way Split ABI."""
import numpy as np


def dense_group_weight(weight: np.ndarray, groups: int) -> np.ndarray:
    if weight.ndim != 4 or groups < 1 or weight.shape[0] % groups:
        raise ValueError('Invalid grouped convolution')
    co, ci, kh, kw = weight.shape
    output = np.zeros((co, ci*groups, kh, kw), dtype=weight.dtype)
    per_group=co//groups
    for o in range(co):
        start=(o//per_group)*ci
        output[o,start:start+ci]=weight[o]
    return output


def expand_graph(graph) -> list:
    from onnx import numpy_helper
    initializers={x.name:x for x in graph.graph.initializer}
    changes=[]
    for node in graph.graph.node:
        if node.op_type not in ['QConv2d','Conv2dInt']: continue
        groups=next((x for x in node.attribute if x.name=='group'),None)
        if groups is None or groups.i<=1: continue
        tensor=initializers.get(node.input[1])
        if tensor is None: raise ValueError('Expected a frozen convolution weight')
        w=numpy_helper.to_array(tensor)
        if w.shape[0]==groups.i: continue  # Native depthwise convolution.
        old_groups=int(groups.i)
        expanded=dense_group_weight(w,old_groups)
        tensor.CopyFrom(numpy_helper.from_array(expanded,node.input[1])); groups.i=1
        changes.append(dict(node=node.name,old_groups=old_groups,shape=list(expanded.shape)))
    return changes
