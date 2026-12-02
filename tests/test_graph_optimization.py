"""Graph transformation tests; no test here impersonates the vendor runtime."""
import copy
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from edge.graph_optimization import (extract_audio, int8_pairs, make_add_proof,
                                     prune_inactive_add, select_inactive_add, slice_outputs)
from edge.optimize_deployment import quantize_q7, require_equal, require_outputs


def value(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2])


def fixture(shared_local_output=False, direct_add_output=False):
    nodes = [helper.make_node('Identity', ['audio'], ['audio_tokens']),
             helper.make_node('Mul', ['face', 'weight'], ['face.local.value']),
             helper.make_node('QAdd', ['face', 'face.local.value'], ['sum'],
                              name='local_add', domain='linger', scale_x=128.,
                              scale_y=134217728., scale_o=128., x_bits=8, y_bits=8,
                              o_bits=8, platform='venus', quant_mode='floor_add'),
             helper.make_node('Identity', ['sum'], ['face_token'])]
    outputs = ['audio_tokens', 'face_token']
    if shared_local_output:
        outputs.append('face.local.value')
    if direct_add_output:
        outputs.append('sum')
    model = helper.make_model(helper.make_graph(nodes, 'fixture', [value('audio'), value('face')],
                              [value(n) for n in outputs],
                              [numpy_helper.from_array(np.array([.1], np.float32), 'weight')]),
                              opset_imports=[helper.make_opsetid('', 12), helper.make_opsetid('linger', 1)])
    model.doc_string = 'metadata must survive graph slicing'
    return model


class GraphOptimizationTests(unittest.TestCase):
    def test_audio_slice_has_no_visual_input_or_weights_and_runs(self):
        model = fixture()
        original = model.SerializeToString()
        audio = extract_audio(model)
        onnx.checker.check_model(audio)
        self.assertEqual([x.name for x in audio.graph.input], ['audio'])
        self.assertFalse(audio.graph.initializer)
        self.assertEqual(audio.doc_string, model.doc_string)
        x = np.array([[.1, .2]], np.float32)
        np.testing.assert_array_equal(ReferenceEvaluator(audio).run(None, {'audio': x})[0], x)
        self.assertEqual(model.SerializeToString(), original)

    def test_prune_removes_unreachable_local_weights_preserves_interfaces(self):
        model = fixture()
        original = model.SerializeToString()
        pruned, certificate = prune_inactive_add(model)
        onnx.checker.check_model(pruned)
        self.assertFalse(pruned.graph.initializer)
        self.assertFalse(any(n.op_type == 'QAdd' for n in pruned.graph.node))
        self.assertEqual([x.name for x in model.graph.output], [x.name for x in pruned.graph.output])
        a, v = np.array([[1, 2]], np.float32), np.array([[3, 4]], np.float32)
        actual = ReferenceEvaluator(pruned).run(None, dict(audio=a, face=v))
        np.testing.assert_array_equal(actual[0], a)
        np.testing.assert_array_equal(actual[1], v)
        self.assertFalse(certificate['vendor_verified'])
        self.assertEqual(model.SerializeToString(), original)

    def test_shared_local_dependency_is_retained(self):
        pruned, _ = prune_inactive_add(fixture(shared_local_output=True))
        self.assertEqual([x.name for x in pruned.graph.initializer], ['weight'])
        self.assertTrue(any(n.op_type == 'Mul' for n in pruned.graph.node))
        onnx.checker.check_model(pruned)

    def test_add_as_graph_output_keeps_public_name(self):
        pruned, _ = prune_inactive_add(fixture(direct_add_output=True))
        onnx.checker.check_model(pruned)
        self.assertEqual(pruned.graph.output[-1].name, 'sum')
        a, v = np.zeros((1, 2), np.float32), np.ones((1, 2), np.float32)
        np.testing.assert_array_equal(ReferenceEvaluator(pruned).run(None, dict(audio=a, face=v))[-1], v)

    def test_recalibration_or_other_integer_contract_is_rejected(self):
        for name, value_ in [('scale_y', 128.), ('scale_x', 64.), ('y_bits', 16), ('scale_o', 256.)]:
            model = fixture()
            add = next(n for n in model.graph.node if n.op_type == 'QAdd')
            del add.attribute[[a.name for a in add.attribute].index(name)]
            add.attribute.append(helper.make_attribute(name, value_))
            with self.subTest(name=name), self.assertRaises(ValueError):
                prune_inactive_add(model)

    def test_ambiguous_add_requires_selection(self):
        model = fixture()
        other = copy.deepcopy(model.graph.node[2])
        other.name = 'other_add'
        other.output[:] = ['other_sum']
        model.graph.node.append(other)
        with self.assertRaises(ValueError):
            select_inactive_add(model)
        self.assertEqual(select_inactive_add(model, 'local_add')[1].name, 'local_add')

    def test_other_add_mode_or_unknown_zero_point_requires_new_proof(self):
        model = fixture()
        add = next(n for n in model.graph.node if n.op_type == 'QAdd')
        add.attribute.append(helper.make_attribute('zero_point', 1))
        with self.assertRaises(ValueError):
            prune_inactive_add(model)
        model = fixture()
        add = next(n for n in model.graph.node if n.op_type == 'QAdd')
        next(a for a in add.attribute if a.name == 'quant_mode').s = b'other_mode'
        with self.assertRaises(ValueError):
            prune_inactive_add(model)

    def test_missing_output_or_unresolved_input_is_rejected(self):
        with self.assertRaises(ValueError):
            slice_outputs(fixture(), ['missing'])
        model = fixture()
        model.graph.node[0].input[:] = ['missing']
        with self.assertRaises(ValueError):
            extract_audio(model)

    def test_visual_dependency_cannot_be_called_audio_only(self):
        model = fixture()
        model.graph.node[0].input[:] = ['face']
        with self.assertRaises(ValueError):
            extract_audio(model)

    def test_proof_copies_actual_add_and_all_pairs(self):
        model = fixture()
        proof, certificate = make_add_proof(model)
        onnx.checker.check_model(proof, check_custom_domain=False)
        self.assertEqual(proof.graph.node[2].attribute, model.graph.node[2].attribute)
        x, y = int8_pairs()
        pairs = np.stack((x.ravel(), y.ravel()), axis=1)
        self.assertEqual(len(np.unique(pairs, axis=0)), 65536)
        self.assertEqual(certificate['bound_in_output_lsb'], 0.0001220703125)
        self.assertFalse(certificate['vendor_verified'])

    def test_q7_tie_direction_and_saturation_match_archived_frontend(self):
        actual = quantize_q7(np.array([-2., -.5/128, .5/128, 2.], np.float32))
        np.testing.assert_array_equal(actual, np.array([-128, 0, 1, 127], np.int8))
        with self.assertRaises(ValueError):
            quantize_q7(np.array([np.nan]))

    def test_vendor_comparison_rejects_dtype_shape_and_bit_mismatches(self):
        expected = np.zeros((1, 2), np.int8)
        for wrong in (expected.astype(np.float32), expected.reshape(2), expected + 1):
            with self.subTest(dtype=wrong.dtype, shape=wrong.shape), self.assertRaises(RuntimeError):
                require_equal([expected], [wrong])
        with self.assertRaises(RuntimeError):
            require_outputs([expected.astype(np.float32)], [expected.shape])


if __name__ == '__main__':
    unittest.main()
