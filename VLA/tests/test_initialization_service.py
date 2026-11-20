from types import SimpleNamespace
import threading
from uuid import uuid4
import pytest

from nexarm_pi05.hardware import act_modules
from nexarm_pi05.local_service import make_server
from nexarm_pi05 import local_service


def test_initialization_route_is_authenticated_and_never_replays(monkeypatch):
    act_modules({})
    from nexarm_act.remote_wire import request
    calls, events = [], []
    controller = SimpleNamespace(epoch='test-epoch', log=lambda value: events.append(value))
    source = SimpleNamespace(controller=controller, stop=threading.Event(), error=None,
                             health=lambda: {'ok': True, 'service_epoch': 'test-epoch'})
    def move(controller, target, **kwargs):
        calls.append(target)
        return {'ok': True, 'within_tolerance': True, 'measured_counts': target, 'motion_batches_sent': 0}
    monkeypatch.setattr(local_service, 'move_controller', move)
    server = make_server(source, 'test-token', port=0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f'http://127.0.0.1:{server.server_address[1]}'
    body = {'request_id': uuid4().hex, 'service_epoch': 'test-epoch', 'target_counts': [2048] * 6}
    try:
        health = request(url, 'test-token', '/v1/deploy/health', timeout=1)
        assert health['pi05_initialization_supported'] is True
        with pytest.raises(Exception):
            request(url, 'wrong-token', '/v1/pi05/initialize', body=body, timeout=1)
        assert calls == []
        result = request(url, 'test-token', '/v1/pi05/initialize', body=body, timeout=1)
        assert result['within_tolerance'] is True
        assert calls == [[2048] * 6]
        with pytest.raises(Exception):
            request(url, 'test-token', '/v1/pi05/initialize', body=body, timeout=1)
        assert len(calls) == 1
        with pytest.raises(Exception):
            request(url, 'test-token', '/v1/pi05/initialize', body=dict(body, request_id=uuid4().hex, service_epoch='old-epoch'), timeout=1)
        assert len(calls) == 1
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)
