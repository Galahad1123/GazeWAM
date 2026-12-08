"""Local-only, bounded MessagePack RPC; no pickle deserialization."""
import math
import msgpack
import numpy as np
import urllib.request

LIMIT = 64 * 1024 * 1024
VERSION = 'gazewam-libero/1'

def encode(value):
    if not isinstance(value, np.ndarray) or value.dtype.kind not in 'buif':
        raise TypeError(type(value).__name__)
    return msgpack.ExtType(42, msgpack.packb([value.dtype.str, value.shape, value.tobytes()]))

def decode(code, payload):
    if code != 42:
        raise ValueError('Unknown array encoding')
    dtype, shape, raw = msgpack.unpackb(payload, raw=False)
    dtype = np.dtype(dtype)
    if dtype.kind not in 'buif' or len(shape) > 8 or any(type(x) is not int or x < 0 for x in shape):
        raise ValueError('Invalid array')
    if math.prod(shape) * dtype.itemsize != len(raw):
        raise ValueError('Array byte count mismatch')
    return np.frombuffer(raw, dtype).reshape(shape).copy()

def pack(value):
    result = msgpack.packb(value, default=encode, use_bin_type=True)
    if len(result) > LIMIT:
        raise ValueError('Message too large')
    return result

def unpack(value):
    if len(value) > LIMIT:
        raise ValueError('Message too large')
    return msgpack.unpackb(value, ext_hook=decode, raw=False)

class Client:
    def __init__(self, port):
        self.url = f'http://127.0.0.1:{port}/'
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, op, **kwargs):
        request = urllib.request.Request(self.url, data=pack(dict(version=VERSION, op=op, **kwargs)))
        # No retries: a timeout may already have advanced policy state.
        with self.opener.open(request, timeout=600) as response:
            result = unpack(response.read(LIMIT + 1))
        if not result['ok']:
            raise RuntimeError(result['error'])
        return result['result']
