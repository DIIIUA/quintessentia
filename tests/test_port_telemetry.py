"""Concurrent server isolation and remote counters without model/GPU loading."""
import json
from types import SimpleNamespace

from quintessentia_cli.live_hud_beacon import LiveTelemetryBeacon
from quintessentia_cli.lan_server import QuintessentiaLANServer


def test_concurrent_servers_do_not_overwrite_telemetry(tmp_path, monkeypatch):
    from quintessentia_cli import live_hud_beacon as module
    monkeypatch.delenv('QUINTESSENTIA_HUD_TELEMETRY',raising=False)
    monkeypatch.setattr(module.Path,'home',lambda:tmp_path)
    monkeypatch.setattr(module,'_detect_is_wsl',lambda:False)
    first=LiveTelemetryBeacon(enabled=False);second=LiveTelemetryBeacon(enabled=False)
    for beacon,port,tokens in [(first,8787,7),(second,9000,19)]:
        beacon.enabled=True;beacon.bind_server(port,ready=True)
        beacon.begin_turn(100);beacon.on_tokens(tokens,'private answer','private reasoning')
        beacon._flush_once()
    a=json.loads((tmp_path/'.quintessentia/live_telemetry_8787.json').read_text())
    b=json.loads((tmp_path/'.quintessentia/live_telemetry_9000.json').read_text())
    assert (a['tokens'],a['port'])==(7,8787)
    assert (b['tokens'],b['port'])==(19,9000)
    assert 'answer_preview' not in a and 'thinking_preview' not in b
    assert not (tmp_path/'.quintessentia/live_telemetry.json').exists()
    assert first.snapshot()['tokens']==7 and 'answer_preview' not in first.snapshot()


def test_server_remote_live_state_has_no_answer_preview(tmp_path):
    beacon=LiveTelemetryBeacon(enabled=False)
    engine=SimpleNamespace(_hud_beacon=beacon,status_snapshot=lambda:{'model_id':'fixture'})
    server=QuintessentiaLANServer(engine,enable_beacon=False,log_file=tmp_path/'server.log')
    ticket=server.coordinator.new_ticket('request-one');ticket.client='192.168.1.2';ticket.client_id='desktop-fixture'
    with server.coordinator.gpu(ticket):
        server.coordinator.update_live(ticket,{'type':'delta','tokens':8,'phase':'thinking'})
        live=server.telemetry_snapshot();generation=server.coordinator.snapshot()
        assert live['tokens']==generation['tokens']==8
        assert live['phase']=='THINKING' and live['client']=='192.168.1.2'
        assert live['started_at']>0 and live['warmup'] is False
        assert 'answer_preview' not in live and 'thinking_preview' not in live
        assert live['client_id']=='desktop-fixture'
    finished=server.telemetry_snapshot()
    assert finished['request_id']=='request-one' and finished['tokens']==8
    assert finished['active'] is False and finished['phase']=='DONE'
    server.stop()


def test_server_port_environment_is_restored():
    import os
    from quintessentia_cli.cli import _server_telemetry_port
    previous=os.environ.get('QUINTESSENTIA_SERVER_PORT')
    with _server_telemetry_port(9001):assert os.environ['QUINTESSENTIA_SERVER_PORT']=='9001'
    assert os.environ.get('QUINTESSENTIA_SERVER_PORT')==previous


def test_background_request_does_not_preempt_foreground():
    from quintessentia_cli.lan_server import ServerGenerationCoordinator
    coordinator=ServerGenerationCoordinator(preempt=True)
    foreground=coordinator.new_ticket('foreground')
    with coordinator.gpu(foreground):
        background=coordinator.new_ticket('title',allow_preempt=False)
        assert not foreground.cancel_event.is_set()
        assert coordinator.snapshot()['preemptions']==0
    with coordinator.gpu(background):assert coordinator.snapshot()['active_request']=='title'


def test_beacon_shutdown_during_packet_build_does_not_dereference_a_cleared_socket():
    from quintessentia_cli.lan_server import UDPLANBeacon
    class ClosingSocket:
        def sendto(self,*args):raise OSError('closed during stop')
        def recvfrom(self,*args):raise OSError('closed during stop')
    def payload():
        beacon._sock=None
        beacon._stop.set()
        return {'service':'fixture'}
    beacon=UDPLANBeacon(payload,['127.0.0.1'],interval_s=60)
    beacon._sock=ClosingSocket()
    beacon._loop()


def test_text_runtime_rejects_images_before_loading_or_generating(tmp_path):
    import http.client
    engine=SimpleNamespace(status_snapshot=lambda:{'model_id':'fixture'})
    server=QuintessentiaLANServer(engine,host='127.0.0.1',http_port=0,enable_beacon=False,log_file=tmp_path/'image.log')
    server.start_background()
    try:
        connection=http.client.HTTPConnection('127.0.0.1',server.http_port,timeout=5)
        connection.request('POST','/v1/chat/completions',body=json.dumps({'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,abc'}}]}]}),headers={'Content-Type':'application/json'})
        response=connection.getresponse();payload=json.loads(response.read())
        assert response.status==400 and payload['error']['type']=='unsupported_content'
        assert 'vision provider' in payload['error']['message']
        connection.close()
    finally:server.stop()
