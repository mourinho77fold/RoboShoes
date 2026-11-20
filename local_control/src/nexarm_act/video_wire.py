"""JPEG transport for execution review only; policy observations stay lossless."""
import io
import json
import zipfile

import numpy as np
from PIL import Image

from .hardware import HardwareError

MAX_VIDEO_PACKET = 2_000_000


def encode_video_frame(images, metadata):
    if not images or set(images) - {'front', 'wrist'}:
        raise ValueError('invalid video camera names')
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED) as archive:
        for name, image in images.items():
            if image.dtype != np.uint8 or image.shape != (480, 640, 3):
                raise ValueError('video requires RGB uint8 [480,640,3]')
            jpeg = io.BytesIO()
            Image.fromarray(image).save(jpeg, format='JPEG', quality=85, subsampling=2)
            archive.writestr(name + '.jpg', jpeg.getvalue())
        archive.writestr('metadata.json', json.dumps({**metadata, 'video_transport': 'jpeg-q85'}, allow_nan=False))
    payload = output.getvalue()
    if len(payload) > MAX_VIDEO_PACKET:
        raise HardwareError('video packet too large')
    return payload


def decode_video_frame(payload, names):
    if len(payload) > MAX_VIDEO_PACKET:
        raise HardwareError('video packet too large')
    try:
        expected = {name + '.jpg' for name in names} | {'metadata.json'}
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            entries = archive.infolist()
            if (len(entries) != len(expected) or {e.filename for e in entries} != expected
                    or any(e.file_size > MAX_VIDEO_PACKET or e.compress_type != zipfile.ZIP_STORED
                           or e.flag_bits & 1 for e in entries)
                    or archive.getinfo('metadata.json').file_size > 65536):
                raise ValueError('invalid video archive')
            meta = json.loads(archive.read('metadata.json'))
            if not isinstance(meta, dict) or meta.get('video_transport') != 'jpeg-q85':
                raise ValueError('invalid video transport')
            images = {}
            for name in names:
                with Image.open(io.BytesIO(archive.read(name + '.jpg'))) as image:
                    if image.format != 'JPEG' or image.size != (640, 480):
                        raise ValueError('invalid video image')
                    images[name] = np.asarray(image.convert('RGB')).copy()
            return images, meta
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
        raise HardwareError('invalid execution video packet') from exc
