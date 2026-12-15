"""Offline regression tests; no ComfyUI jobs or chat messages are sent."""
import ast
import asyncio
import base64
from io import BytesIO
import importlib.util
import logging
import json
import httpx
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
from PIL import Image as PILImage


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("studio_test_client", ROOT / "comfy_client.py")
client_module = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = client_module
spec.loader.exec_module(client_module)
input_spec = importlib.util.spec_from_file_location("studio_test_inputs", ROOT / "image_inputs.py")
input_module = importlib.util.module_from_spec(input_spec)
input_spec.loader.exec_module(input_module)


tpl_spec = importlib.util.spec_from_file_location("studio_templates", ROOT / "workflow_templates.py")
tpl = importlib.util.module_from_spec(tpl_spec)
tpl_spec.loader.exec_module(tpl)


class BasePlugin:
    def __init__(self, ctx, cfg):
        self.ctx, self.plugin_cfg = ctx, cfg


class Decorators:
    def __getattr__(self, name):
        return lambda *a, **kw: lambda fn: fn


class Element:
    def __init__(self, text=None, image=None):
        self.text, self.image = text, image


class ImageElement(Element):
    def __init__(self, image):
        super().__init__(image=image)
        self.file = image
        self.file_type = "url"


class TextElement(Element):
    pass


tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
tree.body = [n for n in tree.body if not (
    isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").startswith("core")))]
ns = dict(__file__=str(ROOT / "main.py"), BasePlugin=BasePlugin,
          PluginContext=object, PluginPage=object, PageMenu=lambda **kw: None,
          Priority=SimpleNamespace(HIGH=1), logger=logging.getLogger("test"),
          on=Decorators(), register=Decorators(), Image=ImageElement, Text=TextElement,
          MessageChain=list, KiraMessageEvent=object,
          compile_template=tpl.compile_template, build_template=tpl.build_template, TemplateError=tpl.TemplateError,
          ComfyClient=client_module.ComfyClient,
          ComfyClientError=client_module.ComfyClientError,
          ImageInputStore=input_module.ImageInputStore, ImageInputError=input_module.ImageInputError,
          download_file=AsyncMock(), get_data_path=lambda: Path(tempfile.gettempdir()))
exec(compile(tree, str(ROOT / "main.py"), "exec"), ns)
Plugin = ns["ComfyStudioPlugin"]


class Regressions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.ctx = SimpleNamespace(get_plugin_data_dir=lambda: self.temp.name,
                                   send_message_chain=AsyncMock(), plugin_mgr=None)
        self.plugin = Plugin(self.ctx, {"comfy_url": "http://test", "model_presets":[dict(name="art",unet="model",supports_img2img=True,clip="clip",vae="vae",clip_type="stable_diffusion")]})
        ns["_JOBS"].clear()
        ns["_TASKS"].clear()

    async def asyncTearDown(self):
        self.ctx.plugin_mgr = None
        await self.plugin.terminate()
        self.temp.cleanup()

    def graph(self, prompt):
        return self.plugin._build_graph("model", "clip", "stable_diffusion", "vae", "default",
            prompt, "negative", 1024, 768, 2, 123, 20, 4.0, "euler", "simple")

    def test_prompt_round_trip(self):
        for prompt in ['sign saying "hello"', 'line one\nline two', r'C:\models\new',
                       '__CFG__ __NEGATIVE__', '中文与 emoji 🎨']:
            graph = self.graph(prompt)
            self.assertEqual(graph['4']['inputs']['text'], prompt)
            self.assertEqual(graph['6']['inputs']['width'], 1024)
            self.assertEqual(graph['7']['inputs']['cfg'], 4.0)

    def test_lora_wiring(self):
        graph = self.graph('cat')
        self.plugin._apply_loras(graph, [dict(name='a', strength_model=0, strength_clip=0),
                                        dict(name='b', strength_model=1, strength_clip=1)])
        self.assertEqual(graph['11']['inputs']['model'], ['10', 0])
        self.assertEqual(graph['7']['inputs']['model'], ['11', 0])
        self.assertEqual(graph['4']['inputs']['clip'], ['11', 1])

    def test_size_keeps_aspect_and_limits(self):
        w, h, n = self.plugin._clamp_size(3000, 1000, 9)
        self.assertEqual((w, h, n), (1536, 512, 4))
        for size in [(64, 99999), (99999, 99999), (0, 0), (-1, -1)]:
            w, h, _ = self.plugin._clamp_size(*size, 1)
            self.assertLessEqual(w*h, 1048576)
            self.assertEqual(w % 8 + h % 8, 0)
        self.plugin.plugin_cfg['max_pixels'] = 4096
        self.assertEqual(self.plugin._clamp_size(99999, 64, 1), (64, 64, 1))

    async def test_missing_model_does_not_fall_back(self):
        client = client_module.ComfyClient('http://test')
        client.object_info = AsyncMock(return_value={})
        client.list_unets = AsyncMock(return_value=['first'])
        with self.assertRaises(client_module.ComfyClientError):
            await client.resolve_unet('missing')
        with self.assertRaises(client_module.ComfyClientError):
            await client.resolve_unet('')

    async def test_batch_sends_every_file(self):
        job = dict(status='done', delivered=False, session='test',
                   files=['one.png', 'two.png'], width=1024, height=768)
        await self.plugin._deliver_job(job)
        sent = self.ctx.send_message_chain.call_args_list
        self.assertEqual([c.args[1][0].image for c in sent], ['one.png', 'two.png'])
        self.assertTrue(job['delivered'])

    async def test_send_failure_is_not_reported_as_delivered(self):
        self.ctx.send_message_chain.side_effect = RuntimeError('network unavailable')
        job = dict(status='done', delivered=False, session='test', files=['one.png'])
        await self.plugin._deliver_job(job)
        self.assertFalse(job['delivered'])
        self.assertIn('network unavailable', job['delivery_error'])

    async def test_save_preserves_job_and_original_settings(self):
        entered, release = asyncio.Event(), asyncio.Event()
        observed = []
        async def execute(worker, job):
            entered.set(); await release.wait()
            observed.append(worker.plugin_cfg['comfy_url'])
        with patch.object(Plugin, '_execute_job', execute):
            self.plugin._start_job('test', 'sid', 'cat', 64, 64, 1, False)
            await entered.wait()
            new_cfg = {**self.plugin.plugin_cfg, 'comfy_url': 'http://new'}
            self.ctx.plugin_mgr = SimpleNamespace(plugin_configs={'comfyui_studio': new_cfg},
                                                 is_plugin_enabled=lambda key: True)
            await self.plugin.terminate()
            replacement = Plugin(self.ctx, new_cfg)
            self.assertEqual(len(replacement._tasks), 1)
            release.set()
            await asyncio.gather(*replacement._tasks)
        self.assertEqual(observed, ['http://test'])

    async def test_disable_cancels_job(self):
        task = asyncio.create_task(asyncio.sleep(100))
        self.plugin._tasks.add(task)
        self.ctx.plugin_mgr = SimpleNamespace(plugin_configs={'comfyui_studio': {'enabled': False}},
                                             is_plugin_enabled=lambda key: False)
        await self.plugin.terminate()
        self.assertTrue(task.cancelled())

    def setup_catalog(self):
        self.plugin.plugin_cfg['lora_library'] = [{
            'name': 'style.safetensors', 'description': 'rainy city', 'strength': 0.7, 'clip': 0.3,
            'segments': [{'description': 'base', 'text': 'baseTag', 'always': True},
                         {'description': 'daylight', 'text': 'morning'},
                         {'description': 'night', 'text': 'nightTag, neon'}]},
            {'name': 'disabled', 'enabled': False},
        ]

    def test_no_selection_disabled_or_missing_files_never_add_words(self):
        self.setup_catalog()
        files = ['style.safetensors', 'disabled', 'unknown']
        self.assertEqual(self.plugin._resolve_loras(None, files), [])
        self.assertEqual(self.plugin._resolve_loras([{'name': n} for n in files], files[1:]), [])

    def test_ai_picks_segments_plugin_uses_configured_weights(self):
        self.setup_catalog()
        choices = [{'name': 'style.safetensors', 'segments': [3, 3, 99, 0]},
                   {'name': 'style.safetensors', 'segments': [1]}]
        loras = self.plugin._resolve_loras(choices, ['style.safetensors'])
        self.assertEqual(len(loras), 1)
        self.assertEqual((loras[0]['strength_model'], loras[0]['strength_clip']), (0.7, 0.7))
        self.assertEqual(self.plugin._with_triggers('street', loras), 'baseTag, nightTag, neon, street')
        self.assertEqual(self.plugin._with_triggers('baseTag, street', loras), 'nightTag, neon, baseTag, street')

    def test_lora_ai_weight_ranges_reach_graph(self):
        self.setup_catalog()
        entry = self.plugin.plugin_cfg['lora_library'][0]
        entry.update(strength_min=0.45, strength_max=0.85)
        for weight, expected in [(0.6, 0.6), (9, 0.85), (-3, 0.45), (float('nan'), 0.7), ('bad', 0.7)]:
            selected = dict(name=entry['name'], weight=weight)
            graph = self.graph('cat')
            self.plugin._apply_loras(graph, self.plugin._resolve_loras([selected], [entry['name']]))
            inputs = graph['10']['inputs']
            self.assertEqual((inputs['strength_model'], inputs['strength_clip']), (expected, expected))
        self.assertIn('0.85', str(self.plugin._lora_catalog(self.plugin._select_model('art'))))

    def test_weights_are_per_lora_and_zero_clip_is_preserved(self):
        self.plugin.plugin_cfg['lora_library'] = [
            dict(name='a', strength=0.6, strength_min=0.6, strength_max=0.6, model_only=True),
            dict(name='b', strength=0.7, strength_min=0.2, strength_max=0.95)]
        selected = [dict(name=n, weight=0.9) for n in ('a','b')]
        result = self.plugin._resolve_loras(selected, ['a','b'])
        self.assertEqual([(x['strength_model'], x['strength_clip']) for x in result],
                         [(0.6, 0), (0.9, 0.9)])

    def test_lora_group_scope_follows_id_and_filters_triggers(self):
        entry = dict(name='ink', group_ids=['a', 'b'], segments=[dict(text='brush', always=True)])
        self.plugin.plugin_cfg.update(lora_library=[entry], model_presets=[
            dict(name=name, group_id=key, unet='ckpt:test')
            for name, key in [('renamed', 'b'), ('other', 'c'), ('art', 'a')]])
        def resolve(name):
            return self.plugin._resolve_loras([dict(name='ink')], ['ink'], self.plugin._select_model(name))
        self.assertTrue(self.plugin._lora_catalog(self.plugin._select_model('renamed')))
        self.assertFalse(self.plugin._lora_catalog(self.plugin._select_model('other')))
        for name in ('renamed', 'art'):
            self.assertEqual(resolve(name)[0]['triggers'], ['brush'])
        self.assertEqual(resolve('other'), [])
        for ids in ([], ['deleted']):
            entry['group_ids'] = ids
            self.assertFalse(self.plugin._lora_catalog(self.plugin._select_model('art')))
            self.assertEqual(resolve('art'), [])
        entry['group_ids'] = None
        self.assertTrue(resolve('other'))

    async def test_img2img_disabled_group_refuses_before_accessing_input(self):
        self.plugin.plugin_cfg['model_presets'].append(dict(name='text', unet='ckpt:demo'))
        event = self.event([ImageElement('https://test/source')])
        with patch.object(self.plugin, '_select_source', AsyncMock()) as read, \
             patch.object(self.plugin, '_start_job') as start:
            for source in (None, 'https://test/file', 'input:id'):
                result = await self.edit(event, 'edit', model='text', source_image=source)
                self.assertIn('仅支持文生图', result)
            read.assert_not_awaited()
            start.assert_not_called()
        with patch.object(self.plugin, '_start_job', return_value={}) as start, \
             patch.object(self.plugin, '_wait_for_job', AsyncMock(return_value='ok')):
            self.assertEqual(await self.draw(event, 'cat', model='text'), 'ok')
            self.assertNotIn('source_image', start.call_args.kwargs)

    async def test_img2img_toggle_is_per_group(self):
        self.plugin.plugin_cfg['model_presets'].append(dict(name='text', unet='ckpt:demo'))
        tool = SimpleNamespace(name='comfyui_draw')
        request = SimpleNamespace(tool_set=SimpleNamespace(tools=[tool]))
        await self.plugin.inject_group_hint(self.event(), request)
        self.assertIn('#2. text（仅文生图', tool.description)
        self.assertIn('#1. art（文生图、图生图', tool.description)
        self.plugin.plugin_cfg['model_presets'][0]['supports_img2img'] = False
        await self.plugin.inject_group_hint(self.event(), request)
        self.assertIn('#1. art（仅文生图', tool.description)
        self.assertIn('仅支持文生图', await self.edit(self.event(), 'edit', model='art'))

    async def test_enabled_group_with_image_selects_edit_graph(self):
        source = 'https://test/source.png'
        with patch.object(Plugin, '_execute_job', AsyncMock()) as run, \
             patch.object(self.plugin, '_wait_for_job', AsyncMock(return_value='submitted')):
            await self.edit(self.event(), 'edit', model='art', source_image=source)
            await asyncio.sleep(0)
            job = run.await_args.args[0]
            self.assertEqual(job['mode'], 'img2img')
            self.assertEqual(job['_source_image'], source)
            self.assertEqual(job['preset']['name'], 'art')

    async def test_groups_are_atomic_for_both_modes(self):
        self.plugin.plugin_cfg.update(clip_name='global', vae_name='global', model_presets=[
            dict(name='illustration', unet='a', clip='A', vae='X'),
            dict(name='photo', unet='b', clip_type='krea2')])
        with self.assertRaises(input_module.ImageInputError):
            self.plugin._select_model(None)
        self.assertEqual(self.plugin._select_model('#1')['clip'], 'A')
        self.assertEqual(self.plugin._select_model('#2')['clip'], '')
        self.assertEqual(self.plugin._select_model('photo')['vae'], '')
        with patch.object(self.plugin, '_start_job') as start:
            for tool in (self.draw, self.edit):
                for name in (['photo','illustration'], 'phot', 'photo,illustration', 'b', '#3'):
                    self.assertIn('一个有效模型组', await tool(self.event(), 'cat', model=name))
            start.assert_not_called()

    async def test_draft_address_does_not_change_config(self):
        req = SimpleNamespace(json=AsyncMock(return_value={'comfy_url':'http://localhost:8188/'}))
        with patch.object(self.plugin, '_model_catalog', AsyncMock(return_value={'ok':True})) as load:
            self.assertTrue((await self.plugin.api_preview_models(req))['ok'])
            load.assert_awaited_once_with('http://localhost:8188')
        self.assertEqual(self.plugin.plugin_cfg['comfy_url'], 'http://test')

    async def draw(self, event, prompt, model=None, **kwargs):
        result = await self.plugin.tool_draw(event, 'select', model=model)
        if not result.startswith('{'):
            return result
        return await self.plugin.tool_draw(event, 'generate', selection=json.loads(result)['selection'],
                                           prompt=prompt, **kwargs)

    async def edit(self, event, prompt, model=None, **kwargs):
        if not kwargs.get('source_image'):
            kwargs.setdefault('image_index', 1)
        return await self.draw(event, prompt, model, **kwargs)

    async def test_lazy_group_details_and_no_default_guide(self):
        self.setup_catalog()
        self.plugin.plugin_cfg['model_presets'][0].update(group_id='a', prompt_guide='my style')
        self.plugin.plugin_cfg['model_presets'].append(dict(name='other', group_id='b', unet='ckpt:b'))
        self.plugin.plugin_cfg['lora_library'][0]['group_ids'] = ['a']
        tool = SimpleNamespace(name='comfyui_draw')
        event = self.event()
        await self.plugin.inject_group_hint(event, SimpleNamespace(tool_set=SimpleNamespace(tools=[tool])))
        self.assertIn('other', tool.description)
        with patch.object(self.plugin, '_start_job') as start:
            selected = await self.plugin.tool_draw(event, 'select', model='#1')
            other = await self.plugin.tool_draw(event, 'select', model='other')
            start.assert_not_called()
        for value in ('rainy city','daylight','my style'):
            self.assertNotIn(value, tool.description)
            self.assertIn(value, selected)
            self.assertNotIn(value, other)
        for value in ('disabled','nightTag','other'):
            self.assertNotIn(value, selected)
        self.assertNotIn('提示词写法', other)
        self.assertNotIn('danbooru', tool.description.lower())

    async def test_selection_is_per_event_one_use_and_cannot_swap_groups(self):
        self.plugin.plugin_cfg['model_presets'].append(dict(name='other', unet='ckpt:b'))
        tool = self.plugin.tool_draw
        event = self.event()
        with patch.object(self.plugin, '_start_job', return_value={}) as start, \
             patch.object(self.plugin, '_wait_for_job', AsyncMock(return_value='ok')):
            self.assertIn('select', await tool(event, 'generate', prompt='x', model='art'))
            key = json.loads(await tool(event, 'select', model='art'))['selection']
            self.assertIn('select', await tool(self.event(), 'generate', selection=key, prompt='x'))
            self.assertIn('不一致', await tool(event, 'generate', selection=key, model='other', prompt='x'))
            self.assertIn('prompt', await tool(event, 'generate', selection=key))
            self.assertIn('原图', await tool(event, 'generate', selection=key, image_index=1, source_image='x', prompt='x'))
            start.assert_not_called()
            self.assertEqual('ok', await tool(event, 'generate', selection=key, prompt='x'))
            self.assertIn('select', await tool(event, 'generate', selection=key, prompt='x'))
            start.assert_called_once()

    def test_checkpoint_with_lora_and_inpainting_uses_embedded_components(self):
        graph = self.plugin._build_graph('ckpt:art.safetensors', '', '', '', 'default', 'cat', '',
            512, 512, 1, 123, 20, 4, 'euler', 'simple', input_image='x', mask_image='mask',
            loras=[dict(name='ink',strength_model=1,strength_clip=0.5)])
        self.assertEqual(graph['1']['inputs']['ckpt_name'], 'art.safetensors')
        self.assertNotIn('2', graph)
        self.assertEqual(graph['6']['inputs']['vae'], ['1', 2])
        self.assertEqual(graph['8']['inputs']['vae'], ['1', 2])
        self.assertEqual(graph['18']['inputs']['clip'], ['1', 1])
        self.assertEqual(graph['4']['inputs']['clip'], ['18', 1])

    async def test_components_must_be_explicit_even_for_single_candidate(self):
        client = client_module.ComfyClient('http://test')
        info = {'CLIPLoader': {'input': {'required': {'clip_name': [['encoder']], 'type': [['kind']]}}},
                'VAELoader': {'input': {'required': {'vae_name': [['vae']]}}}}
        client.object_info = AsyncMock(return_value=info)
        for args in [('', 'kind', 'vae'), ('encoder', 'auto', 'vae'), ('encoder', 'kind', ''),
                     ('wrong', 'kind', 'vae'), ('encoder', 'kind', 'wrong')]:
            with self.assertRaises(client_module.ComfyClientError):
                await client.resolve_components('anima', *args)
        self.assertEqual(await client.resolve_components('anima', 'encoder', 'kind', 'vae'),
                         ('encoder', 'kind', 'vae'))

    async def test_no_default_group_from_editor_or_from_first_group(self):
        self.plugin.plugin_cfg.update(unet_name='demo', model_presets=[])
        self.assertEqual(self.plugin._get_presets(), [])
        with patch.object(self.plugin, '_start_job') as start:
            for tool in [self.draw, self.edit]:
                self.assertIn('尚未配置模型组', await tool(self.event(), 'cat'))
            start.assert_not_called()

    @staticmethod
    def png(size=(160, 80), color='red'):
        buffer = BytesIO()
        PILImage.new('RGB', size, color).save(buffer, format='PNG')
        return buffer.getvalue()

    def event(self, chain=None, user='alice', sid='session'):
        return SimpleNamespace(sid=sid, session=SimpleNamespace(sid=sid),
            message=SimpleNamespace(chain=chain or [], sender=SimpleNamespace(user_id=user)),
            is_notice=False, stop=Mock())

    async def test_tool_waits_for_direct_delivery_and_sends_once(self):
        job=ns['_new_job']('llm','session','cat',512,512,1)
        job.update(status='done',files=['one.png'],deliver_directly=True)
        job['done'].set()
        entered,release=asyncio.Event(),asyncio.Event()
        async def send(*args):
            entered.set();await release.wait()
        self.ctx.send_message_chain.side_effect=send
        background=asyncio.create_task(self.plugin._deliver_job(job))
        await entered.wait()
        waiter=asyncio.create_task(self.plugin._wait_for_job(job))
        await asyncio.sleep(0)
        self.assertFalse(waiter.done())
        release.set()
        _,result=await asyncio.gather(background,waiter)
        self.ctx.send_message_chain.assert_awaited_once()
        self.assertIn('不要重复发图',result)

    async def test_ai_delivery_is_files_only(self):
        job=ns['_new_job']('llm','session','cat',512,512,2)
        job.update(status='done',files=['one.png','two.png'])
        await self.plugin._deliver_job(job)
        calls=self.ctx.send_message_chain.call_args_list
        self.assertEqual([c.args[1][0].image for c in calls],['one.png','two.png'])
        self.assertTrue(all(len(c.args[1])==1 and isinstance(c.args[1][0],ImageElement) for c in calls))
        self.assertTrue(job['delivered'])

    async def test_ai_file_retry_does_not_repeat_successful_files(self):
        job=ns['_new_job']('llm','session','cat',512,512,2)
        job.update(status='done',files=['one.png','two.png'])
        self.ctx.send_message_chain.side_effect=[None,RuntimeError('network unavailable'),None]
        await self.plugin._deliver_job(job)
        self.assertFalse(job['delivered'])
        self.assertIn('发送未完成',self.plugin._tool_result_for_done_job(job))
        await self.plugin._deliver_job(job)
        self.assertEqual([c.args[1][0].image for c in self.ctx.send_message_chain.call_args_list],['one.png','two.png','two.png'])
        self.assertTrue(job['delivered']);self.assertNotIn('delivery_error',job)

    async def test_ai_tool_always_requests_direct_file_delivery(self):
        with patch.object(self.plugin,'_start_job',return_value={}) as start, \
             patch.object(self.plugin,'_wait_for_job',AsyncMock(return_value='ok')):
            await self.draw(self.event(),'cat',model='art')
            self.assertIs(start.call_args.kwargs['deliver_directly'],True)
            await self.edit(self.event(),'edit',model='art',source_image='https://test/image')
            self.assertIs(start.call_args.args[6],True)

    async def test_ai_execution_delivers_only_images_for_both_modes(self):
        client=SimpleNamespace(resolve_components=AsyncMock(return_value=('clip','stable_diffusion','vae')),
            resolve_unet=AsyncMock(return_value='model'),list_loras=AsyncMock(return_value=[]),
            generate=AsyncMock(return_value=SimpleNamespace(ok=True,images=['image'])),
            download_image=AsyncMock(return_value=self.png()))
        for mode in ('txt2img','img2img'):
            job=ns['_new_job']('llm','session','cat',512,512,1)
            job.update(mode=mode,denoise=.5,deliver_directly=True,preset=self.plugin._select_model('art'))
            self.ctx.send_message_chain.reset_mock()
            with patch.dict(ns,ComfyClient=lambda *a,**kw:client), \
                 patch.object(self.plugin,'_prepare_img2img_job',AsyncMock(return_value=({},None))):
                await self.plugin._execute_job(job)
                self.ctx.send_message_chain.assert_awaited_once()
            self.assertEqual(job['status'],'done')
            self.assertTrue(job['delivered'])
            self.assertIsInstance(self.ctx.send_message_chain.call_args.args[1][0],ImageElement)

    def template_fixture(self, edit=False):
        graph = self.plugin._build_graph('ckpt:old', '', '', '', 'default', 'old scene', 'old negative',
            768, 512, 2, 99, 20, 4, 'euler', 'simple', input_image='old.png' if edit else None,
            loras=[dict(name='fixed', strength_model=.6, strength_clip=.35)])
        graph['90'] = dict(class_type='MyPostProcess', inputs=dict(image=['8',0], amount=.71))
        graph['9']['inputs']['images'] = ['90',0]
        graph['91'] = dict(class_type='PreviewImage', inputs=dict(images=['8',0]))
        outputs = {'CheckpointLoaderSimple':['MODEL','CLIP','VAE'], 'CLIPTextEncode':['CONDITIONING'],
                   'EmptyLatentImage':['LATENT'], 'KSampler':['LATENT'], 'VAEDecode':['IMAGE'],
                   'LoadImage':['IMAGE','MASK'], 'VAEEncode':['LATENT'], 'RepeatLatentBatch':['LATENT'],
                   'LoraLoader':['MODEL','CLIP'], 'MyPostProcess':['IMAGE'], 'SaveImage':[], 'PreviewImage':[]}
        info = {}
        for n in graph.values():
            fields = {}
            for k, v in n['inputs'].items():
                if tpl.link(v):
                    kind = outputs[graph[v[0]]['class_type']][v[1]]
                else:
                    kind = {'lora_name':['fixed']}.get(k, {str:'STRING',int:'INT',float:'FLOAT'}[type(v)])
                fields[k] = [kind]
            info[n['class_type']] = {'input':{'required':fields},'output':outputs[n['class_type']]}
        return graph, info

    def test_template_errors_identify_missing_node_link_and_fixed_file(self):
        for err, change in [('#90 MyPostProcess', lambda g, i:i.pop('MyPostProcess')),
                ('#7 KSampler.positive.*#222', lambda g,i:g['7']['inputs'].update(positive=['222',0])),
                ('#7 KSampler.positive.*插槽', lambda g,i:g['7']['inputs'].update(positive=['4',8])),
                ('#7 KSampler.*negative', lambda g,i:g['7']['inputs'].pop('negative')),
                ('固定 LoRA.*fixed', lambda g,i:i['LoraLoader']['input']['required'].update(lora_name=[[]])),
                ('循环', lambda g,i:g['90']['inputs'].update(image=['90',0])),
                ('共用', lambda g,i:g['7']['inputs'].update(negative=['4',0]))]:
            graph,info = self.template_fixture()
            change(graph, info)
            with self.assertRaisesRegex(tpl.TemplateError,err):
                tpl.compile_template(graph,'txt2img',info)
        graph,info = self.template_fixture(True)
        with self.assertRaisesRegex(tpl.TemplateError,'#10 LoadImage'):
            tpl.compile_template(graph,'txt2img',info)

    def test_ui_template_with_widget_control_and_both_wire_formats(self):
        graph, info = self.template_fixture()
        nodes, wires = [], []
        for key, n in graph.items():
            ports, widgets = [], []
            for name, value in n['inputs'].items():
                if tpl.link(value):
                    idx = len(wires)+1
                    wires.append([idx,int(value[0]),value[1],int(key),len(ports),'*'])
                    ports.append(dict(name=name,link=idx))
                else:
                    widgets.append(value)
                    if name == 'seed':
                        widgets.append('randomize')
            nodes.append(dict(id=int(key),type=n['class_type'],inputs=ports,widgets_values=widgets))
        expected = tpl.compile_template(graph,'txt2img',info)
        self.assertEqual(tpl.compile_template(dict(nodes=nodes,links=wires),'txt2img',info),expected)
        named = [dict(zip(('id','origin_id','origin_slot','target_id','target_slot','type'),w)) for w in wires]
        self.assertEqual(tpl.compile_template(dict(nodes=nodes,links=named),'txt2img',info),expected)
        with self.assertRaisesRegex(tpl.TemplateError,'连线 #1'):
            tpl.compile_template(dict(nodes=nodes,links=wires[1:]),'txt2img',info)

    async def test_custom_templates_bind_per_mode_and_do_not_double_load(self):
        group = self.plugin.plugin_cfg['model_presets'][0]
        group.update(unet='ckpt:current',templates={}, seed_mode='fixed',seed=123)
        for mode in ('txt2img','img2img'):
            g, schema = self.template_fixture(mode=='img2img')
            group['templates'][mode] = tpl.compile_template(g,mode,schema)
        self.plugin.plugin_cfg['lora_library'] = [dict(name=name) for name in ['fixed','optional']]
        client = SimpleNamespace(resolve_unet=AsyncMock(return_value='ckpt:current'),
            list_loras=AsyncMock(return_value=['fixed','optional']),
            generate=AsyncMock(return_value=SimpleNamespace(ok=True,images=['image'])),
            download_image=AsyncMock(return_value=self.png()))
        for mode in ('txt2img','img2img'):
            preset = self.plugin._select_model('art')
            job = ns['_new_job']('llm','session','new scene',512,640,1)
            job.update(mode=mode,preset=preset,denoise=.4,tool_loras=[dict(name='fixed'),dict(name='optional')])
            with patch.dict(ns,ComfyClient=lambda *a,**kw:client), \
                 patch.object(self.plugin,'_prepare_img2img_job',AsyncMock(return_value=({'input_image':'new.png','denoise':.4},None))):
                await self.plugin._execute_job(job)
            self.assertEqual(job['status'],'done',job.get('error'))
            graph = client.generate.await_args.args[0]
            self.assertNotIn('PreviewImage', [n['class_type'] for n in graph.values()])
            self.assertEqual(graph['90'],g['90'])
            self.assertEqual(graph['1']['inputs']['ckpt_name'],'current')
            self.assertEqual(graph['4']['inputs']['text'],'new scene')
            self.assertEqual(graph['7']['inputs']['seed'],123)
            self.assertNotIn('old scene',str(group['templates']))
            self.assertNotIn('new scene',str(group['templates']))
            self.assertNotIn('preset',ns['_job_public'](job))
            loaders = [n['inputs'] for n in graph.values() if n['class_type']=='LoraLoader']
            self.assertEqual([n['lora_name'] for n in loaders],['fixed','optional'])
            self.assertEqual(loaders[0]['strength_clip'],.35)
            if mode=='img2img':
                self.assertEqual(graph['10']['inputs']['image'],'new.png')
                self.assertEqual(graph['11']['inputs']['amount'],1)
                self.assertEqual(graph['7']['inputs']['denoise'],.4)
            else:
                self.assertEqual(graph['6']['inputs'],dict(width=512,height=640,batch_size=1))

    def test_img2img_graph_and_batch(self):
        graph = self.plugin._build_graph('model', 'clip', 'stable_diffusion', 'vae', 'default',
            'cat', 'bad', 512, 512, 3, 0, 20, 4, 'euler', 'simple',
            input_image='kira_studio/input.png', denoise=0.45)
        self.assertEqual(graph['6']['class_type'], 'VAEEncode')
        self.assertEqual(graph['11']['inputs']['amount'], 3)
        self.assertEqual(graph['7']['inputs']['latent_image'], ['11', 0])
        self.assertEqual(graph['7']['inputs']['denoise'], 0.45)
        self.assertEqual(graph['7']['inputs']['seed'], 0)

    def test_mask_graph_preserves_full_output_batch(self):
        graph = self.plugin._build_graph('model', 'clip', 'stable_diffusion', 'vae', 'default',
            'cat', 'bad', 512, 512, 3, 0, 20, 4, 'euler', 'simple',
            input_image='input.png', mask_image='mask.png', denoise=0.6)
        self.assertEqual(graph['6']['class_type'], 'VAEEncodeForInpaint')
        self.assertEqual(graph['17']['inputs']['amount'], 3)
        self.assertEqual(graph['14']['inputs']['destination'], ['17', 0])
        self.assertEqual(graph['9']['inputs']['images'], ['14', 0])

    def test_qwen21_conditioning_and_lora(self):
        graph = self.plugin._build_graph('model', 'clip', 'qwen_image', 'vae', 'default',
            'change sign', 'bad', 512, 512, 1, 1, 20, 4, 'euler', 'simple',
            input_image='input.png', denoise=0.6, img2img_backend='qwen_image_2_1',
            reference_images=['ref.png'], loras=[dict(name='style',strength_model=1,strength_clip=1)])
        self.assertEqual(graph['4']['class_type'], 'TextEncodeQwenImage21')
        self.assertEqual(graph['4']['inputs']['images.image_2'], ['15', 0])
        self.assertEqual(graph['7']['inputs']['negative'], ['4', 1])
        self.assertNotEqual(graph['4']['inputs']['clip'], ['2', 0])

    def test_qwen_edit_plus_reference_wiring(self):
        graph = self.plugin._build_graph('model', 'clip', 'qwen_image', 'vae', 'default',
            'change', 'bad', 512, 512, 1, 1, 20, 4, 'euler', 'simple',
            input_image='input.png', denoise=0.6, img2img_backend='qwen_edit_plus',
            reference_images=['ref1.png','ref2.png'])
        self.assertEqual(graph['4']['class_type'], 'TextEncodeQwenImageEditPlus')
        self.assertEqual(graph['4']['inputs']['image3'], ['16',0])

    async def test_current_image_and_one_based_selection(self):
        event = self.event([ImageElement('https://test/one'),ImageElement('https://test/two')])
        self.assertEqual(await self.plugin._select_source(event,image_index=2),'https://test/two')
        with self.assertRaises(input_module.ImageInputError):
            await self.plugin._select_source(event,image_index=0)

    async def test_quoted_image(self):
        quote = SimpleNamespace(type=SimpleNamespace(value='reply'),chain=[ImageElement('https://test/quoted')])
        self.assertEqual(await self.plugin._select_source(self.event([quote])),'https://test/quoted')

    async def test_no_implicit_reuse_or_history_scan(self):
        history = self.ctx.message_history = SimpleNamespace(list_messages=AsyncMock(), get_message=AsyncMock())
        first = self.event([ImageElement('https://test/alice')])
        self.assertEqual(await self.plugin._select_source(first), 'https://test/alice')
        with self.assertRaises(input_module.ImageInputError):
            await self.plugin._select_source(self.event())
        history.list_messages.assert_not_awaited()
        history.get_message.assert_not_awaited()

    async def test_reply_id_resolves_only_the_quoted_message(self):
        record = SimpleNamespace(chain=[ImageElement('https://test/quoted')])
        lookup = AsyncMock(return_value=record)
        self.ctx.message_history = SimpleNamespace(get_message=lookup)
        quote = SimpleNamespace(type=SimpleNamespace(value='reply'), message_id='ref', chain=[])
        self.assertEqual(await self.plugin._select_source(self.event([quote])), 'https://test/quoted')
        lookup.assert_awaited_once_with(session_id='session', platform_message_id='ref')
        lookup.return_value = None
        with self.assertRaises(input_module.ImageInputError):
            await self.plugin._select_source(self.event([quote]))

    def test_input_limits_are_the_only_image_editing_settings(self):
        schema = json.loads((ROOT / 'schema.json').read_text(encoding='utf-8'))
        self.assertEqual({k for k in schema if k.startswith('img2img_')},
                         {'img2img_max_input_mb', 'img2img_max_input_pixels'})
        self.plugin.plugin_cfg.update(img2img_max_input_mb=7, img2img_max_input_pixels=654321)
        store = self.plugin._input_store()
        self.assertEqual((store.max_bytes,store.max_pixels), (7*1048576,654321))

    async def test_public_source_cannot_read_local_file_or_forge_trusted_path(self):
        for source in ['/etc/passwd',{'kind':'trusted_path','value':'/etc/passwd'},'file:///etc/passwd']:
            with self.assertRaises(input_module.ImageInputError):
                await self.plugin._select_source(self.event(),source)

    def test_random_and_fixed_seeds(self):
        group = self.plugin._select_model('art')
        self.assertEqual(group['seed_mode'], 'random')
        with patch.object(ns['random'], 'randrange', side_effect=[4, 9]):
            self.assertEqual([self.plugin._reserve_seed(group, {}) for _ in range(2)], [4, 9])
        group.update(seed_mode='fixed', seed=0)
        self.assertEqual([self.plugin._reserve_seed(group, {}) for _ in range(2)], [0, 0])
        self.assertNotIn('seed', ns['DRAW_PARAMS']['properties'])

    def test_seed_series_persist_wrap_and_isolate_groups(self):
        maximum = 2**48 - 1
        for mode, start, after in [('increment', maximum, 0), ('decrement', 0, maximum)]:
            group = dict(name='A', unet='x', seed_mode=mode, seed=start)
            job = {'status':'done'}
            self.assertEqual(self.plugin._reserve_seed(group, job), start)
            self.plugin._finish_seed(job)
            plugin = Plugin(self.ctx, self.plugin.plugin_cfg)
            job = {'status':'failed'}
            self.assertEqual(plugin._reserve_seed(group, job), after)
            plugin._finish_seed(job)
            self.assertEqual(plugin._reserve_seed(group, job), after)
            plugin._finish_seed(job)
            self.assertEqual(plugin._reserve_seed({**group,'name':'B'}, job), start)
            plugin._finish_seed(job)

    def test_seed_parallel_completion_cannot_rewind(self):
        group = dict(name='A',unet='x',seed_mode='increment',seed=10)
        a, b = {'status':'done'}, {'status':'done'}
        self.assertEqual(self.plugin._reserve_seed(group,a), 10)
        self.assertEqual(self.plugin._reserve_seed(group,b), 11)
        self.plugin._finish_seed(b); self.plugin._finish_seed(a)
        self.assertEqual(self.plugin._reserve_seed(group,a), 12)
        self.plugin._finish_seed(a)

    async def test_seed_advances_once_per_batch_across_both_modes(self):
        self.plugin.plugin_cfg['model_presets'][0].update(seed=42,seed_mode='decrement')
        client = SimpleNamespace(resolve_unet=AsyncMock(return_value='model'),
            resolve_components=AsyncMock(return_value=('clip','stable_diffusion','vae')),
            generate=AsyncMock(return_value=SimpleNamespace(ok=True,images=['one','two'])),
            download_image=AsyncMock(return_value=self.png()))
        with patch.dict(ns,ComfyClient=lambda *a,**kw:client), patch.object(
                self.plugin, '_prepare_img2img_job',AsyncMock(return_value=({'input_image':'source.png'},None))):
            for mode, expected in [('txt2img',42),('img2img',41)]:
                job=ns['_new_job']('llm','session','cat',512,512,2)
                job.update(mode=mode,preset=self.plugin._select_model('art'))
                await self.plugin._execute_job(job)
                self.assertEqual(job['status'],'done')
                self.assertEqual(job['seed'], expected)
                self.assertEqual(client.generate.call_args.args[0]['7']['inputs']['seed'], expected)

    def test_denoise_validation_and_zero(self):
        self.assertEqual(self.plugin._img2img_options(0)['denoise'],0)
        for value in [-1,1.1,float('nan'),float('inf'),'nope']:
            with self.assertRaises(input_module.ImageInputError):
                self.plugin._img2img_options(value)

    async def test_attachment_indices_select_mask_and_references(self):
        event=self.event([ImageElement('https://test/source'),ImageElement('https://test/mask'),ImageElement('https://test/reference')])
        start=__import__('unittest.mock',fromlist=['Mock']).Mock(return_value={'id':'test'})
        with patch.object(self.plugin,'_start_job',start), patch.object(self.plugin,'_wait_for_job',AsyncMock(return_value='ok')):
            result=await self.edit(event,'edit',model='art',mask_index=2,reference_indices=[3])
        self.assertEqual(result,'ok')
        self.assertEqual(start.call_args.kwargs['mask_image'],'https://test/mask')
        self.assertEqual(start.call_args.kwargs['reference_images'],['https://test/reference'])
        self.assertIn('最多',await self.edit(event,'edit',model='art',reference_indices=[1,2,3]))
        self.assertIn('一种',await self.edit(event,'edit',model='art',mask_image='https://test/m',mask_index=2))

    async def test_input_decode_upload_and_no_path_traversal(self):
        store=self.plugin._input_store()
        data=self.png();encoded='data:image/png;base64,'+base64.b64encode(data).decode()
        info=await store.save(await store.read(encoded))
        self.assertEqual((info['width'],info['height']),(160,80))
        self.assertTrue(store.path(info['id']).is_file())
        self.assertEqual(await store.read('input:'+info['id']),store.path(info['id']).read_bytes())
        with self.assertRaises(input_module.ImageInputError):store.path('../outside')
        with self.assertRaises(input_module.ImageInputError):store.decode(b'not an image')

    def test_input_pixel_and_byte_limits(self):
        store=input_module.ImageInputStore(Path(self.temp.name),max_bytes=1024,max_pixels=100)
        with self.assertRaises(input_module.ImageInputError):store.decode(self.png())
        with self.assertRaises(input_module.ImageInputError):store.decode(b'a'*1025)

    def test_resize_and_mask_alignment(self):
        store=self.plugin._input_store()
        source=self.png();mask=self.png(color='white')
        for mode in ['contain','crop','stretch']:
            image,prepared_mask=store.prepare(source,128,128,mode,mask)
            self.assertEqual(PILImage.open(BytesIO(image)).size,(128,128))
            self.assertEqual(PILImage.open(BytesIO(prepared_mask)).size,(128,128))
        padded,_=store.prepare(source,128,128,'contain')
        self.assertEqual(PILImage.open(BytesIO(padded)).getpixel((0,0)),(255,255,255))
        with self.assertRaises(input_module.ImageInputError):store.prepare(source,128,128,'contain',self.png((64,64)))

    def test_job_public_does_not_expose_input_url_credentials(self):
        public=ns['_job_public']({'id':'one','_source_image':'https://test/image?token=secret','done':object()})
        self.assertEqual(public,{'id':'one'})

    async def test_zero_denoise_outputs_original_batch_without_comfy_submission(self):
        raw = self.png()
        source = Path(self.temp.name) / 'source.png'; source.write_bytes(raw)
        job=ns['_new_job']('test','session','keep',0,0,2)
        job.update(mode='img2img',denoise=0,preset=self.plugin._select_model('art'),resize_mode='contain',_source_image={'kind':'trusted_path','value':str(source)})
        client=SimpleNamespace(resolve_components=AsyncMock(return_value=('clip','stable_diffusion','vae')),
            resolve_unet=AsyncMock(return_value='model'),list_loras=AsyncMock(return_value=[]),submit=AsyncMock())
        with patch.dict(ns,ComfyClient=lambda *a,**kw:client):
            await self.plugin._execute_job(job)
        self.assertEqual(job['status'],'done')
        self.assertEqual(len(job['files']),2)
        self.assertFalse(client.submit.called)
        self.assertEqual((job['width'],job['height']),(160,80))
        self.assertEqual(PILImage.open(job['files'][0]).getpixel((0,0)),(255,0,0))

    async def test_client_upload_uses_returned_subfolder(self):
        import httpx
        def handler(request):
            self.assertEqual(request.url.path,'/upload/image')
            self.assertIn(b'name="image"',request.content)
            return httpx.Response(200,json={'name':'source.png','subfolder':'kira_studio','type':'input'})
        client=client_module.ComfyClient('http://test')
        client._client=lambda:httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.assertEqual(await client.upload_input_image(self.png(),'source.png'),'kira_studio/source.png')


    async def test_only_ai_tools_can_submit(self):
        functions = [node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef)]
        submitters = {node.name for node in functions if any(
            isinstance(child, ast.Attribute) and child.attr == '_start_job' for child in ast.walk(node))}
        self.assertEqual(submitters, {'tool_draw'})
        self.assertFalse(hasattr(Plugin, 'handle_command'))

    async def test_legacy_access_settings_do_not_block_ai(self):
        event = self.event(user='bob')
        for mode, users in [('allow', ''), ('deny', 'bob')]:
            self.plugin.plugin_cfg.update(enabled=False, drawing_access=mode, drawing_users=users)
            tools = [SimpleNamespace(name='comfyui_draw')]
            await self.plugin.inject_group_hint(event, SimpleNamespace(tool_set=SimpleNamespace(tools=tools)))
            self.assertTrue(all('#1. art' in tool.description for tool in tools))
            with patch.object(self.plugin, '_start_job', return_value={}) as start, \
                 patch.object(self.plugin, '_wait_for_job', AsyncMock(return_value='ok')):
                self.assertEqual(await self.draw(event, 'cat', model='art'), 'ok')
                self.assertEqual(await self.edit(
                    event, 'edit', model='art', source_image='https://test/source.png'), 'ok')
                self.assertEqual(start.call_count, 2)

    async def test_stream_closure_does_not_cancel_job(self):
        job = ns['_new_job']('llm', 'session', 'cat', 512, 512, 1)
        job.update(status='running', step=4, total=8)
        stream = (await self.plugin.api_progress()).body_iterator
        frame = json.loads((await anext(stream)).removeprefix('data: '))[0]
        self.assertEqual(frame['step'], 4)
        self.assertNotIn('prompt', frame)
        await stream.aclose()
        self.assertFalse(job['done'].is_set())
        self.assertEqual(job['status'], 'running')


class ProgressTests(unittest.IsolatedAsyncioTestCase):
    async def run_generation(self, frames):
        client = client_module.ComfyClient('http://test')
        updates = []
        socket = None
        if frames is not None:
            socket = AsyncMock()
            socket.__aiter__.return_value = frames
        client._connect_progress = AsyncMock(return_value=socket)
        client.submit = AsyncMock(return_value='ours')

        def history(request):
            self.assertEqual(request.url.path, '/history/ours')
            return httpx.Response(200, json={'ours': {'outputs': {'9': {
                'images': [{'filename': 'result.png'}]}}}})

        client._client = lambda: httpx.AsyncClient(transport=httpx.MockTransport(history))
        result = await client.generate({}, 2, lambda **fields: updates.append(fields))
        self.assertTrue(result.ok)
        client.submit.assert_awaited_once_with({}, client._connect_progress.await_args.args[0])
        if socket is not None:
            socket.close.assert_awaited_once()
        return updates

    async def test_progress_filters_unrelated_prompts_and_previews(self):
        def frame(prompt, step):
            return json.dumps({'type': 'progress', 'data': {
                'prompt_id': prompt, 'value': step, 'max': 20}})
        updates = await self.run_generation([
            b'preview', 'invalid', frame('another', 4), frame('ours', 30), frame('ours', 7),
            json.dumps({'type': 'executing', 'data': {'prompt_id': 'ours', 'node': None}})])
        self.assertEqual([u['step'] for u in updates if u.get('step')], [7])
        self.assertEqual(updates[-1]['status'], 'finishing')

    async def test_disconnect_and_unavailable_socket_use_history_once(self):
        for frames in (None, []):
            with self.subTest(frames=frames):
                updates = await self.run_generation(frames)
                self.assertEqual(updates[-1]['status'], 'waiting')

    async def test_failed_submission_closes_socket_without_retry(self):
        client = client_module.ComfyClient('http://test')
        socket = AsyncMock()
        client._connect_progress = AsyncMock(return_value=socket)
        client.submit = AsyncMock(side_effect=client_module.ComfyClientError('rejected'))
        with self.assertRaises(client_module.ComfyClientError):
            await client.generate({}, 2, {}.update)
        client.submit.assert_awaited_once()
        socket.close.assert_awaited_once()


if __name__ == '__main__':
    unittest.main()
