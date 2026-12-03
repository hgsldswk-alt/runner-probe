"""Export and compare Core ML graphs for the fixed VC weights."""

import argparse
from importlib import import_module
from io import StringIO
from pathlib import Path
import re
import sys

import coremltools as ct
import numpy as np
import torch
from torch import nn

from onnx_bridge import load_encoder, register_mil_ops, verify_encoder
from vocoder import Vocoder, fold_weight_norm


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'build/_similarity_work/round2_models'


class FlowCondition(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.token = flow.input_embedding
        self.lookahead = flow.pre_lookahead_layer
        self.speaker = flow.spk_embed_affine_layer
        self.ratio = flow.token_mel_ratio

    def forward(self, tokens, speaker):
        normalized = torch.nn.functional.normalize(speaker, dim=1)
        condition = self.lookahead(self.token(tokens.clamp_min(0)))
        return condition.repeat_interleave(self.ratio, dim=1).transpose(1, 2), self.speaker(normalized)


class FlowVelocity(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.estimator = flow.decoder.estimator
        self.guidance = flow.decoder.inference_cfg_rate

    def forward(self, x, mu, prompt, speaker, time):
        field = self.estimator(torch.cat((x, x)),
                               torch.ones_like(torch.cat((x[:, :1], x[:, :1]))),
                               torch.cat((mu, torch.zeros_like(mu))), time.repeat(2),
                               torch.cat((speaker, torch.zeros_like(speaker))),
                               torch.cat((prompt, torch.zeros_like(prompt))), streaming=False)
        return (1 + self.guidance) * field[:1] - self.guidance * field[1:2]


class SplitHeadAttention:
    """The same offline attention with static head axes."""

    def __call__(self, layer, x, mask=None, rope=None):
        from x_transformers.x_transformers import apply_rotary_pos_emb

        query, key, value = layer.to_q(x), layer.to_k(x), layer.to_v(x)
        if rope is not None:
            frequencies, scale = rope
            query = apply_rotary_pos_emb(query, frequencies, 1.0 if scale is None else scale)
            key = apply_rotary_pos_emb(key, frequencies, 1.0 if scale is None else scale ** -1.0)
        heads, width = layer.heads, layer.inner_dim // layer.heads
        query = query.reshape(x.shape[0], -1, heads, width).transpose(1, 2)
        key = key.reshape(x.shape[0], -1, heads, width).transpose(1, 2)
        value = value.reshape(x.shape[0], -1, heads, width).transpose(1, 2)
        output = torch.nn.functional.scaled_dot_product_attention(query, key, value,
                                                                   attn_mask=mask, dropout_p=0.0)
        output = output.transpose(1, 2).reshape(x.shape[0], -1, layer.inner_dim)
        return layer.to_out[1](layer.to_out[0](output)).masked_fill(~mask[:, 0, -1].unsqueeze(-1), 0.0)


def check_attention(velocity, inputs):
    estimator = velocity.estimator
    with torch.no_grad():
        expected = velocity(*inputs)
        for block in estimator.transformer_blocks:
            block.attn.processor = SplitHeadAttention()
        actual = velocity(*inputs)
    print(f'DiT attention parity, max_error={(actual - expected).abs().max():.7g}', flush=True)
    torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.001)


def load_graphs(weights, code, matcha, part=None):
    import logging
    import types
    from hyperpyyaml import load_hyperpyyaml

    sys.path[:0] = [str(code), str(matcha)]
    # The inference graph never uses Matcha's Lightning logger/initializer.
    package = types.ModuleType('matcha.utils')
    package.__path__ = [str(matcha / 'matcha/utils')]
    sys.modules['matcha.utils'] = package
    import_module('matcha').utils = package
    logger = types.ModuleType('matcha.utils.pylogger')
    logger.get_pylogger = logging.getLogger
    sys.modules['matcha.utils.pylogger'] = logger
    package.pylogger = logger
    yaml = (weights / 'cosyvoice3.yaml').read_text(encoding='utf-8')
    yaml = yaml.split('# gan related module', 1)[0]
    parameters, models = yaml.split('llm: !new:', 1)
    flow, hift = re.split(r'(?m)^hift: ', 'flow: !new:' + models.split('\nflow: !new:', 1)[1])
    sections = {'flow': flow, 'hift': 'hift: ' + hift}
    names = (part,) if part else ('flow', 'hift')
    config = load_hyperpyyaml(StringIO(parameters + ''.join(sections[name] for name in names)))
    for name in names:
        state = torch.load(weights / f'{name}.pt', map_location='cpu', mmap=True, weights_only=True)
        if name == 'hift':
            state = {key.removeprefix('generator.'): value for key, value in state.items()}
        config[name].load_state_dict(state)
        config[name].eval()
    return config[part] if part else (config['flow'], config['hift'])


def export(module, named_inputs, names, package, bits, portable=False):
    with torch.no_grad():
        traced = torch.jit.trace(module.eval(), tuple(named_inputs.values()), check_trace=False)
    inputs = [ct.TensorType(name=name, shape=value.shape,
                            dtype=np.int32 if value.dtype == torch.int32 else np.float32)
              for name, value in named_inputs.items()]
    outputs = [ct.TensorType(name=name, dtype=np.int32 if name == 'tokens' else np.float32)
               for name in names]
    pipeline = ct.PassPipeline.DEFAULT
    if bits is not None:
        from coremltools.optimize.coreml import OpPalettizerConfig, OptimizationConfig

        # Keep small weights and numerical constants in their native precision.
        # Linear/uniform LUT gives a bounded, reproducible initial comparison.
        pipeline = ct.PassPipeline.DEFAULT_PALETTIZATION
        config = OptimizationConfig(global_config=OpPalettizerConfig(mode='uniform', nbits=bits,
                                                                      weight_threshold=16_384))
        pipeline.set_options('compression::palettize_weights', {'config': config})
    # Preserve real synthesis normalization (1e-12) and token rounding in float32.
    precision = (ct.precision.FLOAT32 if package.stem in {'Waveform', 'SpeechCodes'}
                 else ct.precision.FLOAT16)
    options = dict(inputs=inputs, outputs=outputs, minimum_deployment_target=ct.target.iOS17,
                   pass_pipeline=pipeline, compute_precision=precision, skip_model_load=True)
    if sys.platform == 'win32' or portable:
        from mlpackage import save_portable

        program = ct.convert(traced, convert_to='milinternal', **options)
        save_portable(program, package)
    else:
        ct.convert(traced, convert_to='mlprogram', **options).save(str(package))


def check_vocoder(weights, code, matcha, frames):
    original = load_graphs(weights, code, matcha, 'hift')
    torch.manual_seed(42)
    mel = torch.randn(1, 80, frames)
    with torch.no_grad():
        expected, _ = original.inference(mel, finalize=True)
        noise = original.m_source.l_sin_gen.sine_waves[:, :expected.shape[1]]
        original.f0_predictor.float()
        fold_weight_norm(original)
        model = Vocoder(original)
        actual = model(mel, noise)
        error = (expected - actual).abs()
        print(f'HiFT real arithmetic parity, shape={list(actual.shape)}, '
              f'max_error={error.max():.7g}, mean_error={error.mean():.7g}', flush=True)
        torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.015)
    return model, {'mel': mel, 'noise': noise}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=('vocoder', 'flow', 'speaker', 'tokens'))
    parser.add_argument('--weights', type=Path, default=UPSTREAM / 'CosyVoice3')
    parser.add_argument('--source', type=Path, default=UPSTREAM / 'CosyVoice-main')
    parser.add_argument('--matcha', type=Path, default=UPSTREAM / 'Matcha-TTS')
    parser.add_argument('--frames', type=int, default=50, help='Fixture shape for the graph being exported')
    parser.add_argument('--out', type=Path, default=ROOT / 'build/StudioVoice-graphs')
    parser.add_argument('--palette-bits', type=int, choices=(2, 4, 6, 8))
    parser.add_argument('--parity-only', action='store_true')
    parser.add_argument('--graph', help='Export just the named graph from the selected component')
    args = parser.parse_args()
    if args.frames < 8:
        parser.error('frames must be at least 8')
    torch.set_num_threads(3)
    register_mil_ops()
    if args.part == 'vocoder':
        model, inputs = check_vocoder(args.weights, args.source, args.matcha, args.frames)
        if args.parity_only:
            return
        graphs = [('Waveform', model, inputs, ['samples'])]
    elif args.part == 'flow':
        flow = load_graphs(args.weights, args.source, args.matcha, 'flow')
        velocity = FlowVelocity(flow)
        torch.manual_seed(42)
        variables = {'x': torch.randn(1, 80, args.frames * 2),
                     'mu': torch.randn(1, 80, args.frames * 2),
                     'prompt': torch.randn(1, 80, args.frames * 2),
                     'speaker': torch.randn(1, 80), 'time': torch.full((1,), 0.5)}
        check_attention(velocity, tuple(variables.values()))
        if args.parity_only:
            return
        graphs = [('Condition', FlowCondition(flow),
                   {'tokens': torch.ones(1, args.frames, dtype=torch.int32), 'speaker': torch.zeros(1, 192)},
                   ['context', 'projection']),
                  ('Velocity', velocity, variables, ['velocity'])]
    else:
        speaker = args.part == 'speaker'
        path = args.weights / ('campplus.onnx' if speaker else 'speech_tokenizer_v3.onnx')
        module = load_encoder(path)
        torch.manual_seed(42)
        inputs = ({'features': torch.randn(1, args.frames, 80)} if speaker else
                  {'features': torch.randn(1, 128, args.frames),
                   'length': torch.tensor([args.frames], dtype=torch.int32)})
        verify_encoder(module, path, inputs)
        if args.parity_only:
            return
        graphs = [('Speaker' if speaker else 'SpeechCodes', module, inputs,
                   ['embedding' if speaker else 'tokens'])]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.graph and args.graph not in {name for name, *_ in graphs}:
        parser.error('graph does not belong to this component')
    for name, model, inputs, output_names in graphs:
        if args.graph and args.graph != name:
            continue
        print(f'Exporting {name}', flush=True)
        package = args.out / f'{name}.mlpackage'
        if package.exists():
            raise FileExistsError(package)
        export(model, inputs, output_names, package, args.palette_bits)


if __name__ == '__main__':
    main()
