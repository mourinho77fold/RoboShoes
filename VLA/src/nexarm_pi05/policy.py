"""Bounded persistent OpenPI WebSocket RPC; action requests are never retried."""
import os
from urllib.parse import urlsplit, urlunsplit
import numpy as np
from websockets.sync.client import connect
from . import codec
from .contract import get_path, set_path

def endpoint(host, port):
    if not isinstance(host, str) or not host.strip():
        raise ValueError('set model.host or pass --host for the pi0.5 server')
    if '://' not in host:
        host = 'ws://' + ('[' + host + ']' if host.count(':') > 1 and not host.startswith('[') else host)
    parsed = urlsplit(host)
    if parsed.scheme not in ('ws', 'wss') or not parsed.hostname or parsed.username or parsed.password or parsed.fragment or parsed.query:
        raise ValueError('model.host must be a ws/wss URL or hostname without credentials/query/fragment')
    selected = parsed.port if parsed.port is not None else port
    hostname = parsed.hostname
    netloc = f'[{hostname}]:{selected}' if ':' in hostname else f'{hostname}:{selected}'
    return urlunsplit((parsed.scheme, netloc, parsed.path or '/', '', ''))

class WebsocketPolicy:
    simulation_only = False
    def __init__(self, config):
        self.config, self.ws, self.metadata = config, None, {}
    def connect(self):
        cfg = self.config
        api_key = os.environ.get(cfg.get('api_key_env', 'PI05_API_KEY'), '')
        headers = {'Authorization': f'Api-Key {api_key}'} if api_key else None
        self.ws = connect(endpoint(cfg.get('host'), cfg.get('port', 8000)), additional_headers=headers, compression=None, proxy=None,
                          open_timeout=cfg['timeout_s'], close_timeout=1, max_size=cfg.get('max_message_bytes', 67108864))
        try:
            self.metadata = self._receive()
        except BaseException:
            self.close()
            raise
        return self
    def _receive(self):
        raw = self.ws.recv(timeout=self.config['timeout_s'])
        if isinstance(raw, str):
            raise RuntimeError('pi0.5 server error: ' + raw[:4000])
        result = codec.unpack(raw)
        if not isinstance(result, dict):
            raise ValueError('pi0.5 response must be a dictionary')
        return result
    def infer(self, observation):
        if self.ws is None:
            raise RuntimeError('policy not connected')
        try:
            self.ws.send(codec.pack(observation))
            return self._receive()
        except BaseException:
            self.close()
            raise
    def close(self):
        if self.ws is not None:
            ws, self.ws = self.ws, None
            ws.close()

class MockPolicy:
    """Deterministic identity proposal, restricted to mock robot execution."""
    simulation_only = True
    def __init__(self, config):
        self.cfg, self.metadata = config, {'simulation_only': True}
    def connect(self):
        return self
    def infer(self, observation):
        spec = self.cfg['contract']
        state = np.asarray(get_path(observation, spec['state_path']))
        selected = (state - spec['state_offset']) / spec['state_scale']
        robot = np.empty(6)
        robot[spec['state_indices']] = selected
        target = robot if spec['action_mode'] == 'absolute' else np.zeros(6)
        selected = (target - spec['action_offset']) / spec['action_scale']
        chunk = np.zeros((max(4, self.cfg['control']['execute_horizon']), spec['action_dim']), dtype=np.float32)
        chunk[:, spec['action_indices']] = selected
        result = {}
        set_path(result, spec['action_path'], chunk)
        return result
    def close(self):
        pass
