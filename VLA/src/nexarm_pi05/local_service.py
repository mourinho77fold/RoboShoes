"""Existing ACT local deployment service plus one bounded initialization route.

Runs on the computer physically attached to the arm. This module never changes
the local commissioning settings or claims that the leader is powered off.
"""
import argparse
import json
from pathlib import Path
import signal
import threading

from .hardware import act_modules
from .initialize import move_controller


def make_server(source, token, *, port=8767, stop_requested=lambda: False):
    act_modules({})
    from nexarm_act.local_deploy import make_server as original_server
    server = original_server(source, token, port=port)
    base_handler = server.RequestHandlerClass
    active = threading.Lock()
    seen = set()
    class Handler(base_handler):
        def do_GET(self):
            if self.path != '/v1/deploy/health':
                return super().do_GET()
            if self.auth():
                self.reply(200, {**source.health(), 'pi05_initialization_supported': True})
        def do_POST(self):
            if self.path != '/v1/pi05/initialize':
                return super().do_POST()
            if not self.auth():
                return
            if not active.acquire(blocking=False):
                self.reply(409, {'ok': False, 'error': 'initialization already running'})
                return
            try:
                size = int(self.headers.get('Content-Length', -1))
                if not 1 <= size <= 4096:
                    raise ValueError('invalid request length')
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or set(body) != {'request_id', 'service_epoch', 'target_counts'}:
                    raise ValueError('invalid initialization request fields')
                rid = body['request_id']
                if not isinstance(rid, str) or len(rid) != 32 or any(c not in '0123456789abcdef' for c in rid):
                    raise ValueError('invalid initialization request id')
                if rid in seen or len(seen) >= 256:
                    raise ValueError('initialization replay or request limit')
                if body['service_epoch'] != source.controller.epoch:
                    raise ValueError('local service restarted; request rejected')
                seen.add(rid)
                result = move_controller(source.controller, body['target_counts'],
                    stop_requested=lambda: stop_requested() or source.stop.is_set() or source.error is not None)
                self.reply(200, {**result, 'request_id': rid, 'service_epoch': source.controller.epoch})
            except Exception as exc:
                source.controller.log({'event': 'initialization_request_failed', 'error': f'{type(exc).__name__}: {exc}'})
                self.reply(409, {'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
            finally:
                active.release()
    server.RequestHandlerClass = Handler
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--token-file', required=True)
    parser.add_argument('--audit', required=True)
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--enable-motion', action='store_true')
    parser.add_argument('--leader-off', action='store_true')
    args = parser.parse_args(argv)
    act_modules({})
    from nexarm_act.factory_control import FactoryController, FactorySerial
    from nexarm_act.hardware import RealSenseCamera
    from nexarm_act.local_deploy import DeploySource
    from nexarm_act.remote_wire import token_file
    cfg = json.loads(args.config.read_text())
    transport = FactorySerial(cfg['robot'])
    controller = FactoryController(cfg, transport, allow_motion=args.enable_motion,
        leader_off=args.leader_off, audit_path=args.audit)
    source = DeploySource(controller, RealSenseCamera({'camera': cfg['camera']}))
    stopped = threading.Event()
    def terminate(*_):
        stopped.set()
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, terminate)
    signal.signal(signal.SIGTERM, terminate)
    server = None
    try:
        transport.connect()
        controller.read()
        source.start()
        server = make_server(source, token_file(args.token_file), port=args.port, stop_requested=stopped.is_set)
        print(f'pi05 local deployment/initialization service ready on 127.0.0.1:{args.port}; no motion until requested', flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        stopped.set()
        if server is not None:
            server.server_close()
        source.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
