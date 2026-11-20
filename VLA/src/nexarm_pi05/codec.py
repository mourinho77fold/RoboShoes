"""OpenPI-compatible MessagePack/NumPy wire format, without pickle."""
import math
import msgpack
import numpy as np

def _pack(value):
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind not in 'biuf':
        raise ValueError(f'unsupported wire dtype: {value.dtype}')
    if isinstance(value, np.ndarray):
        return {b'__ndarray__': True, b'data': value.tobytes(), b'dtype': value.dtype.str, b'shape': value.shape}
    if isinstance(value, np.generic):
        return {b'__npgeneric__': True, b'data': value.item(), b'dtype': value.dtype.str}
    raise TypeError(f'unsupported wire type: {type(value).__name__}')

def _unpack(value):
    if b'__ndarray__' in value:
        dtype, shape, data = np.dtype(value[b'dtype']), value[b'shape'], value[b'data']
        if dtype.kind not in 'biuf' or not isinstance(shape, (tuple, list)) or len(shape) > 8 or any(type(x) is not int or not 0 <= x <= 1000000 for x in shape):
            raise ValueError('invalid ndarray wire descriptor')
        if not isinstance(data, bytes) or math.prod(shape) * dtype.itemsize != len(data):
            raise ValueError('ndarray shape does not match byte length')
        return np.frombuffer(data, dtype=dtype).reshape(shape)
    if b'__npgeneric__' in value:
        dtype = np.dtype(value[b'dtype'])
        if dtype.kind not in 'biuf':
            raise ValueError('unsupported scalar dtype')
        return dtype.type(value[b'data'])
    return value

def pack(value):
    return msgpack.packb(value, default=_pack)

def unpack(value):
    if not isinstance(value, bytes):
        raise ValueError('expected binary MessagePack frame')
    return msgpack.unpackb(value, object_hook=_unpack)
