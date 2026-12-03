"""Write iOS 17 ML Program packages with a portable weight serializer."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


class BlobWriter:
    # Core ML Tools 8.3 StorageFormat.hpp and BlobDataType.hpp (BSD-3-Clause).
    def __init__(self, path):
        self.path = Path(path)
        self.path.write_bytes(struct.pack('<II56x', 0, 2))
        self.count = 0

    def write(self, values, data_type, dtype):
        with self.path.open('r+b') as stream:
            stream.seek(0, 2)
            padding = (-stream.tell()) % 64
            stream.write(bytes(padding))
            offset = stream.tell()
            values = values.astype(dtype, copy=False)
            stream.write(struct.pack('<IIQQ40x', 0xDEADBEEF, data_type, values.nbytes, offset + 64))
            stream.write(memoryview(np.ascontiguousarray(values)).cast('B'))
            self.count += 1
            stream.seek(0)
            stream.write(struct.pack('<I', self.count))
        return offset

    def write_fp16_data(self, values):
        return self.write(values, 1, '<u2')

    def write_float_data(self, values):
        return self.write(values, 2, '<f4')

    def write_uint8_data(self, values):
        return self.write(values, 3, 'u1')

    def write_int8_data(self, values):
        return self.write(values, 4, 'i1')


def normalize_blobs(message):
    if message.DESCRIPTOR.full_name == 'CoreML.Specification.MILSpec.Value.BlobFileValue':
        message.fileName = message.fileName.replace('\\', '/')
    for field, value in message.ListFields():
        if field.message_type is None:
            continue
        if field.message_type.GetOptions().map_entry:
            if field.message_type.fields_by_name['value'].message_type is not None:
                for nested in value.values():
                    normalize_blobs(nested)
        else:
            repeated = field.is_repeated if hasattr(field, 'is_repeated') else field.label == field.LABEL_REPEATED
            for nested in value if repeated else (value,):
                normalize_blobs(nested)


def save_portable(program, package):
    with TemporaryDirectory(prefix='coreml-', dir=package.parent) as directory:
        stage = Path(directory) / package.name
        write_package(program, stage)
        stage.rename(package)


def write_package(program, stage):
    from coremltools.converters.mil.backend.mil import load
    from coremltools.converters.mil.mil.passes.pass_pipeline import PassPipeline, PassPipelineManager

    payload = stage / 'Data/com.apple.CoreML'
    weights = payload / 'weights'
    weights.mkdir(parents=True)
    original_writer = load.BlobWriter
    load.BlobWriter = BlobWriter
    try:
        PassPipelineManager.apply_pipeline(program, PassPipeline.get_pipeline('backend_mlprogram'))
        spec = load.load(program, weights_dir=str(weights), specification_version=8)
    finally:
        load.BlobWriter = original_writer
    normalize_blobs(spec)
    model = 'model.mlmodel'
    (payload / model).write_bytes(spec.SerializeToString())
    entries = {
        str(uuid4()).upper(): {'author': 'com.apple.CoreML', 'description': description,
                              'name': name, 'path': 'com.apple.CoreML/' + name}
        for name, description in ((model, 'CoreML Model Specification'), ('weights', 'CoreML Model Weights'))
    }
    manifest = {'fileFormatVersion': '1.0.0', 'itemInfoEntries': entries,
                'rootModelIdentifier': next(iter(entries))}
    (stage / 'Manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
