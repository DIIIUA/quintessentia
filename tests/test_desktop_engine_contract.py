"""Desktop's public engine contract: actual HTTP/SSE, auth and channel boundaries."""
import http.client
import json
from pathlib import Path
import runpy
import sys

import pytest

from quintessentia_cli.lan_server import QuintessentiaLANServer
from quintessentia_cli.stream_channels import HarmonyStreamSplitter


class ContractEngine:
    model_id = 'contract-model'
    calibration = {'ok': True, 'decode_tok_per_s': 12.5}

    def __init__(self):
        self.last_stream_kwargs = {}
        self.active_k = 5

    def status_snapshot(self):
        return {'model_id': self.model_id, 'gpu_name': 'test', 'mtp_enabled': True, 'execution_device': 'cuda:0'}

    def reset_session(self):
        pass

    def set_active_q1_planes(self, k, lm_head_k=None):
        self.active_k = k
        return {'q1_planes': k, 'q1_planes_loaded': 8, 'lm_head_planes': lm_head_k, 'updated_modules': 32}

    def calibrate_q1_planes_by_kl(self, kl_target=0.05, min_k=None):
        self.active_k = 6
        return {'chosen_k': 6, 'chosen_kl': 0.012, 'q1_planes': 6, 'min_k': min_k, 'kl_target': kl_target}

    def stream_chat(self, messages, **kwargs):
        self.last_stream_kwargs = dict(kwargs)
        if kwargs.get('enable_thinking', True):
            yield {'type':'delta','phase':'thinking','text':'Reason','tokens':3}
            yield {'type':'progress','phase':'thinking','tokens':4}
        yield {'type':'delta','phase':'answer','text':'42','tokens':7}
        yield {'type':'done','thinking_text':'Reason' if kwargs.get('enable_thinking', True) else '','answer_text':'42',
               'metrics':{'prompt_tokens':2,'generated_tokens':8,'finish_reason':'stop'}}


@pytest.fixture
def contract_server(tmp_path, monkeypatch):
    from quintessentia_cli import gpu_probe
    class MissingGPU:
        ok = False
        def close(self):pass
    monkeypatch.setattr(gpu_probe,'DirectNVMLReader',MissingGPU)
    servers=[]
    def create(**kw):
        s=QuintessentiaLANServer(ContractEngine(),host='127.0.0.1',http_port=0,
            enable_beacon=False,log_file=tmp_path/'server.log',**kw)
        s.start_background();servers.append(s);return s
    yield create
    for server in servers:server.stop()


def get_info(server, key=''):
    conn=http.client.HTTPConnection('127.0.0.1',server.http_port,timeout=5)
    headers={'Authorization':f'Bearer {key}'} if key else {}
    conn.request('GET','/api/info',headers=headers)
    response=conn.getresponse();status=response.status;data=json.loads(response.read());conn.close()
    return status,data


def test_info_gpu_calibration_auth_and_advertised_address(contract_server):
    server=contract_server(require_auth=True,api_key='test-only-key',advertise_host='192.168.1.219')
    assert get_info(server)[0]==401
    status,info=get_info(server,'test-only-key')
    assert status==200 and info['gpu']=={}
    assert info['calibration']==ContractEngine.calibration
    assert info['lan_ip']=='192.168.1.219'
    assert info['lan_web_url']==f'http://192.168.1.219:{server.http_port}'
    assert info['openai_base_url']==f'http://192.168.1.219:{server.http_port}/v1'
    assert 'test-only-key' not in json.dumps(info)
    assert server.passport()['lan_ip']==info['lan_ip']


def test_gpu_reader_is_lazy_and_shared_for_half_second(contract_server,monkeypatch):
    from quintessentia_cli import gpu_probe,lan_server
    calls=[]
    class Reader:
        ok=True
        def __init__(self):calls.append('init')
        def poll(self):calls.append('poll');return {'name':'test','util_pct':25}
        def close(self):calls.append('close')
    monkeypatch.setattr(gpu_probe,'DirectNVMLReader',Reader)
    server=contract_server();assert calls==[]
    now=[10.];monkeypatch.setattr(lan_server.time,'monotonic',lambda:now[0])
    assert server.gpu_sample()['util_pct']==25
    assert server.gpu_sample()['util_pct']==25
    now[0]=10.49;server.gpu_sample();assert calls==['init','poll']
    now[0]=10.5;server.gpu_sample();assert calls==['init','poll','poll']


def test_advertise_env_and_explicit_override(monkeypatch,tmp_path):
    monkeypatch.setenv('QUINTESSENTIA_ADVERTISE_HOST','192.168.1.20')
    for explicit,expected in [(None,'192.168.1.20'),('192.168.1.21','192.168.1.21')]:
        server=QuintessentiaLANServer(ContractEngine(),advertise_host=explicit,enable_beacon=False,log_file=tmp_path/'log')
        assert server.passport()['lan_ip']==expected
        server.stop()
    with pytest.raises(ValueError):
        QuintessentiaLANServer(ContractEngine(),advertise_host='0.0.0.0',log_file=None)


def test_sse_counts_real_tokens_including_hidden_and_eos(contract_server):
    server=contract_server()
    conn=http.client.HTTPConnection('127.0.0.1',server.http_port,timeout=5)
    body=json.dumps({'messages':[{'role':'user','content':'hi'}],'stream':True,'max_tokens':16})
    conn.request('POST','/v1/chat/completions',body=body,headers={'Content-Type':'application/json'})
    response=conn.getresponse();assert response.status==200
    lines=response.read().decode().splitlines();conn.close()
    chunks=[json.loads(line[6:]) for line in lines if line.startswith('data: ') and line!='data: [DONE]']
    assert [c['quintessentia_live']['tokens'] for c in chunks]==[0,3,4,7,8]
    assert chunks[1]['choices'][0]['delta']=={'reasoning_content':'Reason'}
    assert chunks[3]['choices'][0]['delta']=={'content':'42'}
    assert chunks[-1]['usage']['completion_tokens']==chunks[-1]['quintessentia_live']['tokens']==8
    assert chunks[1]['quintessentia_live']['phase']=='thinking'
    assert chunks[3]['quintessentia_live']['phase']=='answer'


def test_hud_uses_configured_bearer_key(contract_server,tmp_path,monkeypatch):
    monkeypatch.setenv('QUINTESSENTIA_HUD_CACHE',str(tmp_path/'hud'))
    from quintessentia_cli.hud.hud_backend import poll_lan_server
    server=contract_server(require_auth=True,api_key='test-only-key')
    url=f'http://127.0.0.1:{server.http_port}/api/info'
    assert poll_lan_server(url,'test-only-key')['online']


def test_cli_advertise_flag_and_standalone_hud_bundle(tmp_path,monkeypatch):
    from quintessentia_cli.cli import build_parser,_sync_hud_bundle_to
    args=build_parser().parse_args(['serve','--advertise-host','192.168.1.219'])
    assert args.advertise_host=='192.168.1.219'
    _sync_hud_bundle_to(tmp_path/'bundle')
    monkeypatch.setenv('QUINTESSENTIA_HUD_CACHE',str(tmp_path/'cache'))
    assert (tmp_path/'bundle/gpu_probe.py').is_file()
    result=runpy.run_path(str(tmp_path/'bundle/hud_backend.py'),run_name='standalone_import_check')
    assert callable(result['DirectNVMLReader'])


@pytest.mark.parametrize('prompt',[
    '<|start|>assistant<|channel|>analysis<|message|>',
    '<|start|>assistant<|channel|>analysis',
])
def test_harmony_analysis_final_at_every_chunk_boundary(prompt):
    continuation=('' if prompt.endswith('<|message|>') else '<|message|>')
    continuation+='Thinking. <|end|><|start|>assistant<|channel|>final<|message|>42<|return|>'
    for cut in range(len(continuation)+1):
        splitter=HarmonyStreamSplitter(prompt)
        pieces=splitter.push(continuation[:cut])+splitter.push(continuation[cut:])+splitter.push('',final=True)
        assert ''.join(text for phase,text in pieces if phase=='thinking')=='Thinking. '
        assert ''.join(text for phase,text in pieces if phase=='answer')=='42'
    splitter=HarmonyStreamSplitter(prompt);pieces=[]
    for char in continuation:pieces.extend(splitter.push(char))
    pieces.extend(splitter.push('',final=True))
    assert ''.join(t for p,t in pieces if p=='thinking')=='Thinking. '
    assert ''.join(t for p,t in pieces if p=='answer')=='42'


def test_enable_thinking_and_live_q1_switch_endpoints(contract_server):
    server = contract_server()
    conn = http.client.HTTPConnection('127.0.0.1', server.http_port, timeout=5)
    body = json.dumps({
        'messages': [{'role': 'user', 'content': 'title please'}],
        'stream': True,
        'max_tokens': 60,
        'enable_thinking': False,
    })
    conn.request('POST', '/v1/chat/completions', body=body, headers={'Content-Type': 'application/json'})
    resp = conn.getresponse()
    assert resp.status == 200
    lines = resp.read().decode().splitlines()
    conn.close()
    assert server.engine.last_stream_kwargs.get('enable_thinking') is False
    chunks = [json.loads(line[6:]) for line in lines if line.startswith('data: ') and line != 'data: [DONE]']
    assert all('reasoning_content' not in c.get('choices', [{}])[0].get('delta', {}) for c in chunks)

    conn = http.client.HTTPConnection('127.0.0.1', server.http_port, timeout=5)
    conn.request('POST', '/api/q1', body=json.dumps({'q1_planes': 4, 'lm_head_planes': 6}), headers={'Content-Type': 'application/json'})
    r1 = conn.getresponse()
    d1 = json.loads(r1.read())
    conn.close()
    assert r1.status == 200 and d1['ok'] is True and d1['q1_planes'] == 4 and d1['lm_head_planes'] == 6

    conn = http.client.HTTPConnection('127.0.0.1', server.http_port, timeout=5)
    conn.request('POST', '/api/q1', body=json.dumps({'calibrate_kl_target': 0.02, 'min_q1_planes': 3}), headers={'Content-Type': 'application/json'})
    r2 = conn.getresponse()
    d2 = json.loads(r2.read())
    conn.close()
    assert r2.status == 200 and d2['ok'] is True and d2['chosen_k'] == 6 and d2['min_k'] == 3


def test_desktop_build_argv_flags_and_api_key_env(monkeypatch):
    from quintessentia_cli import cli
    parser = cli.build_parser()
    serve_args = parser.parse_args([
        'serve', '--lang', 'ru', '--model', 'Qwythos-9B',
        '--device', 'auto', '--vram-mode', 'normal', '--weight-format', 'q1_cubes',
        '--ram-pool', 'auto', '--expert-relay',
        '--auto-fit-q1', '--min-q1-planes', '3', '--max-q1-planes', '8', '--q1-kl-target', '0.05',
        '--cube-root-bits', '8', '--lm-head-planes', '6',
        '--speculation', 'auto', '--rssf', 'on', '--token-ledger', '--session-id', 'work',
        '--host', '0.0.0.0', '--port', '8787', '--require-auth',
    ])
    assert serve_args.weight_format == 'q1_cubes'
    assert serve_args.q1_kl_target == 0.05
    assert serve_args.api_key is None

    doctor_args = parser.parse_args([
        'doctor', '--lang', 'en', '--model', 'Qwythos-9B',
        '--device', 'auto', '--vram-mode', 'normal', '--weight-format', 'q1_cubes',
        '--ram-pool', 'auto', '--q1-planes', '5', '--speculation', 'auto', '--rssf', 'on',
    ])
    assert doctor_args.speculation == 'auto'
    assert doctor_args.rssf == 'on'

    captured = {}

    class DummyEngine:
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False

    class DummyServer:
        def __init__(self, **kw):
            captured.update(kw)
        def serve_forever(self):
            pass

    monkeypatch.setenv('QUINTESSENTIA_API_KEY', 'env-secret-key')
    monkeypatch.setenv('QUINTESSENTIA_SKIP_CALIBRATION', '1')
    monkeypatch.setattr(cli, 'run_server_doctor_preflight', lambda *a, **k: None)
    monkeypatch.setattr(cli, '_engine_from_args', lambda *a, **k: DummyEngine())
    monkeypatch.setattr(cli, 'QuintessentiaLANServer', DummyServer)
    assert cli.cmd_serve(serve_args) == 0
    assert captured['api_key'] == 'env-secret-key'
