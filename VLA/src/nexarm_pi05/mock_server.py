"""Loopback protocol test server. Contains no model and opens no hardware."""
import argparse
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve
from . import codec
from .config import load_config
from .policy import MockPolicy

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    cfg = load_config(args.config)
    policy = MockPolicy(cfg)
    spec = cfg['contract']
    metadata = {'simulation_only': True, 'nexarm_contract': {
        'control_mode': cfg['control_mode'], 'action_dim': spec['action_dim'], 'action_mode': spec['action_mode']}}
    def handler(ws):
        ws.send(codec.pack(metadata))
        try:
            while True:
                obs = codec.unpack(ws.recv())
                ws.send(codec.pack(policy.infer(obs)))
        except ConnectionClosed:
            return
    with serve(handler, '127.0.0.1', args.port, compression=None, max_size=67108864) as server:
        print(f'SIMULATION ONLY: ws://127.0.0.1:{args.port}', flush=True)
        server.serve_forever()

if __name__ == '__main__':
    main()
