"""Run the five Core ML graphs on the frozen 12-pair corpus, using macOS."""

import argparse
import atexit
from base64 import b64decode, b64encode
from functools import partial
from hashlib import sha256
import json
import logging
from pathlib import Path
import platform
from statistics import mean
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from export import FlowCondition, FlowVelocity, SplitHeadAttention, export, load_graphs
from onnx_bridge import load_encoder, register_mil_ops
from vocoder import Vocoder, fold_weight_norm


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'build/_similarity_work'
WEIGHTS = WORK / 'round2_models/CosyVoice3'


class Runner:
    def __init__(self, root, bits, modules):
        self.root = root
        self.bits = bits
        self.modules = modules
        self.sizes = {}
        root.mkdir(parents=True, exist_ok=True)
        executable = root / 'studiovoice-coreml'
        driver = Path(__file__).with_name('coreml_main.swift')
        subprocess.run(['swiftc', '-O', '-parse-as-library', str(driver), '-o', str(executable)], check=True)
        self.process = subprocess.Popen([str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        atexit.register(self.close)

    def close(self):
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.poll() is None:
            self.process.wait(timeout=10)

    def predict(self, graph, tensors):
        shape = '_'.join('x'.join(str(size) for size in value.shape) for value in tensors.values())
        path = self.root / shape / f'{graph}.mlpackage'
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f'Exporting {graph} {shape}', flush=True)
            module, outputs = self.modules[graph]
            export(module, tensors, outputs, path, self.bits, portable=True)
        compiled = path.with_suffix('.mlmodelc')
        if not compiled.exists():
            print(f'Compiling {graph} {shape}', flush=True)
            subprocess.run(['xcrun', 'coremlcompiler', 'compile', str(path), str(path.parent)], check=True)
        size = sum(file.stat().st_size for file in path.rglob('*') if file.is_file())
        self.sizes[graph] = max(size, self.sizes.get(graph, 0))
        payload = {'graph': graph, 'path': compiled.resolve().as_uri(), 'inputs': {}}
        for key, tensor in tensors.items():
            array = tensor.numpy()
            integer = np.issubdtype(array.dtype, np.integer)
            dtype = '<i4' if integer else '<f4'
            payload['inputs'][key] = {'shape': list(array.shape), 'integer': bool(integer),
                                      'bytes': b64encode(array.astype(dtype, copy=False).tobytes()).decode('ascii')}
        self.process.stdin.write(json.dumps(payload) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'Swift Core ML worker stopped for {graph} {shape}: {self.process.poll()}')
        response = json.loads(line)
        if response.get('failure'):
            raise RuntimeError(f'{graph} {shape}: {response["failure"]}')
        return {key: np.frombuffer(b64decode(tensor['bytes']), dtype='<i4' if tensor['integer'] else '<f4')
                .reshape(tensor['shape']).copy() for key, tensor in response['outputs'].items()}

class EncoderSession:
    """Keep the original resampling and feature extraction around Core ML encoders."""

    def __init__(self, original, runner, graph, inputs, output):
        self.original_names = original.get_inputs()
        self.runner = runner
        self.graph = graph
        self.inputs = inputs
        self.output = output

    def get_inputs(self):
        return self.original_names

    def run(self, _, feeds):
        tensors = {key: torch.from_numpy(feeds[value.name])
                   for key, value in zip(self.inputs, self.original_names, strict=True)}
        return [self.runner.predict(self.graph, tensors)[self.output]]


def build_chain(root, bits):
    vendor = WEIGHTS.parent
    flow, hift = load_graphs(WEIGHTS, vendor / 'CosyVoice-main', vendor / 'Matcha-TTS')
    from cosyvoice.cli.frontend import CosyVoiceFrontEnd
    from matcha.utils.audio import mel_spectrogram

    mel = partial(mel_spectrogram, n_fft=1920, num_mels=80, sampling_rate=24_000, hop_size=480,
                  win_size=1920, fmin=0, fmax=None, center=False)
    frontend = CosyVoiceFrontEnd(lambda: None, mel, str(WEIGHTS / 'campplus.onnx'),
                                 str(WEIGHTS / 'speech_tokenizer_v3.onnx'))
    logging.getLogger().setLevel(logging.WARNING)
    hift.f0_predictor.float()
    fold_weight_norm(hift)
    for block in flow.decoder.estimator.transformer_blocks:
        block.attn.processor = SplitHeadAttention()
    modules = {'Condition': (FlowCondition(flow), ['context', 'projection']),
               'Velocity': (FlowVelocity(flow), ['velocity']),
               'Waveform': (Vocoder(hift), ['samples']),
               'Speaker': (load_encoder(WEIGHTS / 'campplus.onnx'), ['embedding']),
               'SpeechCodes': (load_encoder(WEIGHTS / 'speech_tokenizer_v3.onnx'), ['tokens'])}
    runner = Runner(root, bits, modules)
    frontend.campplus_session = EncoderSession(frontend.campplus_session, runner, 'Speaker',
                                               ('features',), 'embedding')
    frontend.speech_tokenizer_session = EncoderSession(frontend.speech_tokenizer_session, runner, 'SpeechCodes',
                                                       ('features', 'length'), 'tokens')
    sources, targets = {}, {}
    timing = 1 - torch.cos(torch.linspace(0, 1, 11) * 0.5 * torch.pi)

    def convert(source, target):
        if source not in sources:
            sources[source] = frontend._extract_speech_token(str(source))[0]
        if target not in targets:
            targets[target] = (frontend._extract_speech_token(str(target))[0],
                               frontend._extract_speech_feat(str(target))[0],
                               frontend._extract_spk_embedding(str(target)))
        code, context, speaker = targets[target]
        features = runner.predict('Condition', {'tokens': torch.cat((code, sources[source]), dim=1), 'speaker': speaker})
        mu = torch.from_numpy(features['context'])
        projected = torch.from_numpy(features['projection'])
        prompt = torch.zeros_like(mu)
        length = context.shape[1]
        prompt[:, :, :length] = context.transpose(1, 2)
        x = flow.decoder.rand_noise[:, :, :mu.shape[2]]
        for start, end in zip(timing[:-1], timing[1:], strict=True):
            velocity = runner.predict('Velocity', {'x': x, 'mu': mu, 'prompt': prompt,
                                                   'speaker': projected, 'time': start.reshape(1)})
            x = x + (end - start) * torch.from_numpy(velocity['velocity'])
        mel = x[:, :, length:].contiguous()
        waveform = runner.predict('Waveform', {'mel': mel,
                                  'noise': hift.m_source.l_sin_gen.sine_waves[:, :mel.shape[2] * 480]})
        return waveform['samples'].ravel(), 24_000

    return convert, runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bits', type=int, choices=(2, 4, 6, 8))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fixture-digest', help='SHA-256 of the frozen fixture metadata for a clean cloud checkout')
    args = parser.parse_args()
    if platform.system() != 'Darwin':
        parser.error('Core ML inference requires macOS')
    legacy = ROOT / 'build/神经引擎接入'
    round2 = legacy / 'runner-probe/ci/voice_engine/round2'
    if not round2.is_dir():
        round2 = ROOT / 'ci/voice_engine/round2'
    sys.path[:0] = [str(round2), str(WORK / 'round2_models')]
    from round2 import (RATE, VoiceEncoder, WhisperModel, audio_metrics, edit_distance, embed, loudness,
                        resample, select_fixtures, words)
    from round2_opt import align_loudness
    import soundfile as sf

    torch.set_num_threads(3)
    register_mil_ops()
    cache = WORK / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    mode = f'q{args.bits}' if args.bits else 'unquantized'
    output = args.out / mode
    output.mkdir(parents=True, exist_ok=True)
    convert, runner = build_chain(output / 'graphs', args.bits)
    print('VC dependencies and weights loaded', flush=True)
    fixtures = select_fixtures(cache)
    inventory = [item.metadata() for item in fixtures]
    if args.fixture_digest:
        actual = sha256(json.dumps(inventory, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
        matches = actual == args.fixture_digest
    else:
        baseline = json.loads((legacy / '汇总.json').read_text(encoding='utf-8'))
        matches = inventory == baseline['fixtures']
    if not matches:
        raise ValueError('Frozen fixture inventory differs')
    voice = VoiceEncoder(device='cpu')
    whisper = WhisperModel(str(cache / 'whisper-tiny'), device='cpu', compute_type='int8', cpu_threads=3)
    embedding = {item.id: embed(voice, item.heldout.audio, item.heldout.rate) for item in fixtures}
    sources = [item for item in fixtures if item.role == 'source']
    targets = [item for item in fixtures if item.role == 'target']
    inputs = WORK / 'round2_models/inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    frames = int(RATE * 10)
    for item in fixtures:
        clip = item.heldout if item.role == 'source' else item.ref
        suffix = '' if item.role == 'source' else '_10'
        sf.write(inputs / f'{item.id}{suffix}.wav', resample(clip.audio, clip.rate, RATE), RATE, subtype='FLOAT')
    rows = []
    with torch.no_grad():
        for source in sources:
            original = loudness(resample(source.heldout.audio, source.heldout.rate, RATE), RATE)
            for target in targets:
                start = perf_counter()
                audio, rate = convert(inputs / f'{source.id}.wav', inputs / f'{target.id}_10.wav')
                elapsed = perf_counter() - start
                if not np.isfinite(audio).all():
                    raise ValueError(f'Non-finite output for {source.id} to {target.id}')
                audio = resample(audio, rate, RATE)
                audio = np.pad(audio[:frames], (0, max(0, frames - len(audio))))
                audio = align_loudness(audio, RATE, original)
                try:
                    metrics = audio_metrics(audio, RATE, source, embedding[target.id],
                                            embedding[source.id], voice, whisper, original)
                except RuntimeError as failure:
                    if 'VAD' not in str(failure):
                        raise
                    segments, _ = whisper.transcribe(resample(audio, RATE, 16_000), language='en', beam_size=5,
                                                     condition_on_previous_text=False, vad_filter=False)
                    transcript = ' '.join(segment.text.strip() for segment in segments).strip()
                    expected = words(source.transcript)
                    metrics = {'target_cosine': None, 'wer_errors': edit_distance(expected, words(transcript)),
                               'truth_words': len(expected), 'transcript': transcript,
                               'embedding_failure': str(failure)}
                row = {'pair': f'{source.id}_to_{target.id}', 'seconds_including_first_load': elapsed, **metrics}
                rows.append(row)
                print(json.dumps(row), flush=True)
                (output / 'pairs.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    valid = [row['target_cosine'] for row in rows if row['target_cosine'] is not None]
    summary = {'platform': platform.platform(), 'pairs': len(rows), 'scored_similarity_pairs': len(valid),
               'target_cosine': mean(valid) if len(valid) == len(rows) else None,
               'wer': sum(row['wer_errors'] for row in rows) / sum(row['truth_words'] for row in rows),
               'largest_fixed_shape_package_bytes_by_graph': runner.sizes}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
