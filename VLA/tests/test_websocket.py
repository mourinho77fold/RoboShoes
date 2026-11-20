from contextlib import contextmanager
from pathlib import Path
import threading
import time
import msgpack
import numpy as np
import pytest
from websockets.sync.server import serve
from nexarm_pi05 import codec
from nexarm_pi05.config import load_config
from nexarm_pi05.pipeline import run
from nexarm_pi05.policy import WebsocketPolicy, endpoint

@contextmanager
def server(handler, **options):
    with serve(handler, '127.0.0.1', 0, compression=None, **options) as instance:
        thread = threading.Thread(target=instance.serve_forever, daemon=True)
        thread.start()
        try:
            yield instance.socket.getsockname()[1]
        finally:
            instance.shutdown()
            thread.join(timeout=5)

def test_codec_matches_official_wire_format():
    array = np.arange(24, dtype=np.float32).reshape(4, 6)
    wire = codec.pack({'actions': array, 'prompt': '抓鞋'})
    raw = msgpack.unpackb(wire)
    assert raw['actions'][b'__ndarray__'] is True
    assert raw['actions'][b'dtype'] == '<f4'
    assert raw['actions'][b'shape'] == [4, 6]
    assert raw['actions'][b'data'] == array.tobytes()
    np.testing.assert_equal(codec.unpack(wire)['actions'], array)

@pytest.mark.parametrize('array', [np.array([object()]), np.array([1j])])
def test_codec_refuses_unsafe_types(array):
    with pytest.raises(ValueError):
        codec.pack(array)

def test_codec_rejects_invalid_descriptor():
    wire = msgpack.packb({b'__ndarray__': True, b'dtype': '<f4', b'shape': [1000000000], b'data': b''})
    with pytest.raises(ValueError):
        codec.unpack(wire)

def test_real_websocket_pipeline(tmp_path):
    received = []
    def handler(ws):
        ws.send(codec.pack({'simulation_only': True}))
        try:
            for _ in range(3):
                observation = codec.unpack(ws.recv(timeout=2))
                received.append(observation)
                ws.send(codec.pack({'actions': np.tile(observation['observation/state'], (4, 1))}))
        except Exception:
            pass
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/mock.json')
    with server(handler) as port:
        cfg['model'].update(backend='websocket', host='127.0.0.1', port=port)
        result = run(cfg, '抓起鞋子', 3, tmp_path / 'network.jsonl', execute=True, sleep=lambda _: None)
    assert result['motion_commands_sent'] == 3
    assert len(received) == 3
    assert received[0]['prompt'] == '抓起鞋子'
    assert received[0]['observation/image'].shape == (224, 224, 3)

def test_websocket_timeout_closes_and_never_retries():
    received = []
    def handler(ws):
        ws.send(codec.pack({}))
        received.append(codec.unpack(ws.recv(timeout=2)))
        time.sleep(.15)
        try:
            ws.send(codec.pack({'actions': np.zeros((1, 6))}))
        except Exception:
            pass
    with server(handler) as port:
        client = WebsocketPolicy({'host': '127.0.0.1', 'port': port, 'timeout_s': .04})
        client.connect()
        with pytest.raises(TimeoutError):
            client.infer({'prompt': 'test'})
        assert client.ws is None
    assert len(received) == 1

def test_server_text_error():
    def handler(ws):
        ws.send(codec.pack({}))
        ws.recv()
        ws.send('checkpoint failed')
    with server(handler) as port:
        client = WebsocketPolicy({'host': '127.0.0.1', 'port': port, 'timeout_s': 1})
        client.connect()
        with pytest.raises(RuntimeError, match='checkpoint failed'):
            client.infer({})
        assert client.ws is None

@pytest.mark.parametrize(('host', 'port', 'expected'), [('localhost', 8000, 'ws://localhost:8000/'),
    ('ws://localhost:9000', 8000, 'ws://localhost:9000/'), ('wss://example.test/pi', 443, 'wss://example.test:443/pi'),
    ('::1', 8000, 'ws://[::1]:8000/')])
def test_endpoint(host, port, expected):
    assert endpoint(host, port) == expected
