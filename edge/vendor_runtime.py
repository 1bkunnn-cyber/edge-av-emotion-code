"""Explicit, optional Thinker SDK adapter. No vendor package is redistributed."""
import contextlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


class VendorRuntime:
    def __init__(self, toolchain, library=None):
        self.toolchain = Path(toolchain).resolve()
        self.library = Path(library).resolve() if library else self.toolchain / 'bin/libthinker.so'
        if not (self.toolchain / 'tools/tvalidator/thinker_runner.py').is_file():
            raise FileNotFoundError('Expected SDK tools/tvalidator/thinker_runner.py')
        if not self.library.is_file():
            raise FileNotFoundError(f'Missing native runtime: {self.library}')
        sys.path.insert(0, str(self.toolchain / 'tools'))
        from tvalidator.thinker_runner import ThinkerRunner
        self.runner_class = ThinkerRunner

    def pack(self, folder):
        folder = Path(folder).resolve()
        command = [sys.executable, '-m', 'tpacker.tpacker', '-g', str(folder / 'graph.onnx'),
                   '-o', str(folder / 'model.bin'), '-p', 'venus', '-r', '393216',
                   '--psramsize', '6291456', '--threshold1', '29696',
                   '--threshold2', '65536', '--threshold3', '65536',
                   '--threshold4', '131072', '-m', 'params:flash', '-d', 'False']
        with (folder / 'pack.log').open('x', encoding='utf-8') as log:
            subprocess.run(command, cwd=folder,
                           env={**os.environ, 'PYTHONPATH': str(self.toolchain / 'tools'),
                                'OMP_NUM_THREADS': '2'},
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        return folder / 'model.bin'

    def run(self, binary, inputs, work, input_q=None, output_q=None):
        """Copy output before finalizing: SDK output arrays refer to native memory."""
        if any(x.dtype != np.int8 or not x.flags.c_contiguous for x in inputs):
            raise ValueError('Simulator input must be contiguous signed INT8')
        binary, work = Path(binary).resolve(), Path(work).resolve()
        work.mkdir(parents=True, exist_ok=True)
        previous = Path.cwd()
        try:
            os.chdir(work)  # SDK emits diagnostic files in its working directory.
            with (work / 'simulator.log').open('a', encoding='utf-8') as log, contextlib.redirect_stdout(log):
                runner = self.runner_class(str(self.library), 'venus')
                try:
                    if not runner.load_model(thinker_res_path=str(binary)):
                        raise RuntimeError(f'Cannot load {binary}')
                    # Thinker Tensor.scale_ stores the power-of-two exponent,
                    # whereas Linger ONNX attributes store the multiplier.
                    actual_input_q = [float(x.scale_) for x in runner._input_info_list]
                    actual_output_q = [float(x.scale_) for x in runner._output_info_list]
                    if input_q is not None and actual_input_q != list(input_q):
                        raise RuntimeError(f'Packed input exponents changed: {actual_input_q}')
                    if output_q is not None and actual_output_q != list(output_q):
                        raise RuntimeError(f'Packed output exponents changed: {actual_output_q}')
                    runner.run(inputs)
                    outputs = [np.array(x, copy=True) for x in runner.get_output()]
                    memory = dict(psram=int(runner.use_psram_size), share=int(runner.use_share_size))
                    memory.update(input_q_exponents=actual_input_q, output_q_exponents=actual_output_q)
                finally:
                    runner.finalize()
            return outputs, memory
        finally:
            os.chdir(previous)
