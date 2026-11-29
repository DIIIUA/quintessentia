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

    def status_snapshot(self):
        return {'model_id': self.model_id, 'gpu_name': 'test', 'mtp_enabled': True}

    def reset_session(self):
        pass

    def stream_chat(self, messages, **kwargs):
        yield {'type':'delta','phase':'thinking','text':'Reason','tokens':3}
        yield {'type':'progress','phase':'thinking','tokens':4}
        yield {'type':'delta','phase':'answer','text':'42','tokens':7}
        yield {'type':'done','thinking_text':'Reason','answer_text':'42',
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
