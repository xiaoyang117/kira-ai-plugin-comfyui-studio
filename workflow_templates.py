"""Compile a saved ComfyUI workflow into a reusable, group-bound API graph."""
from copy import deepcopy


class TemplateError(ValueError):
    pass


def link(value):
    return (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
            and type(value[1]) is int)


def _widgets(node, schema, where):
    values = node.get('widgets_values') or []
    if isinstance(values, dict):
        return dict(values)
    if not isinstance(values, list):
        raise TemplateError(f'{where}：控件格式无法识别，请导出 API JSON')
    result, index = {}, 0
    for section in ('required', 'optional'):
        fields = schema.get('input', {}).get(section, {})
        for key in schema.get('input_order', {}).get(section, fields):
            spec = fields[key]
            kind, options = spec[0], spec[1] if len(spec) > 1 else {}
            if options.get('forceInput') or not (isinstance(kind, list) or kind in (
                    'STRING', 'INT', 'BOOLEAN', 'FLOAT', 'COMBO')):
                continue
            if index >= len(values):
                if 'default' in options:
                    result[key] = options['default']
                continue
            result[key] = values[index]
            index += 1
            if (options.get('control_after_generate') or key in ('seed', 'noise_seed')) and index < len(values):
                if values[index] in ('fixed', 'randomize', 'increment', 'decrement', 'random'):
                    index += 1
    if index < len(values) and node['type'] not in ('LoadImage', 'LoadImageMask'):
        raise TemplateError(f'{where}：有 {len(values)-index} 个控件无法对应输入，请导出 API JSON')
    return result


def _graph(doc, info):
    if not isinstance(doc, dict) or not doc:
        raise TemplateError('文件中没有工作流节点')
    ui = isinstance(doc.get('nodes'), list)
    nodes, edges = {}, {}
    if ui:
        for edge in doc.get('links', []):
            if isinstance(edge, dict):
                edge = [edge[k] for k in ('id','origin_id','origin_slot','target_id','target_slot')]
            if len(edge) < 5:
                raise TemplateError(f'连线记录不完整：{edge}')
            edges[str(edge[0])] = (str(edge[1]), edge[2], str(edge[3]), edge[4])
    for key, node in (enumerate(doc['nodes']) if ui else doc.items()):
        if ui and isinstance(node, dict) and 'id' not in node:
            raise TemplateError(f'第 {key+1} 个节点缺少编号 id')
        if not isinstance(node, dict) or not node.get('type' if ui else 'class_type'):
            raise TemplateError(f'节点 {key} 缺少类型，请检查是否为 ComfyUI 工作流 JSON')
        key = str(node['id'] if ui else key)
        if key in nodes:
            raise TemplateError(f'节点编号 #{key} 重复')
        nodes[key] = node
    kind = lambda n: nodes[n]['type' if ui else 'class_type']
    active = [i for i in nodes if not ui or nodes[i].get('mode') not in (2, 4)]
    outputs = [i for i in active if kind(i) == 'SaveImage'] or [i for i in active if kind(i) == 'PreviewImage']
    if len(outputs) != 1:
        if not outputs:
            raise TemplateError('找不到启用的 SaveImage 或 PreviewImage 输出节点')
        raise TemplateError('有多个图片输出节点：#' + '、#'.join(outputs) + '，请只保留一个最终输出')
    graph, visiting = {}, set()

    def visit(key):
        if key in visiting:
            raise TemplateError(f'节点 #{key} 形成循环连接')
        if key in graph:
            return
        visiting.add(key)
        node, cls = nodes[key], kind(key)
        where = f'节点 #{key} {cls}'
        if cls not in info:
            raise TemplateError(f'{where}：当前 ComfyUI 未提供此节点，请安装对应节点或导出展开后的 API JSON')
        schema = info[cls]
        if ui:
            inputs = _widgets(node, schema, where)
            for slot, port in enumerate(node.get('inputs') or []):
                if port.get('link') is None:
                    continue
                name = port['name']
                wire = str(port['link'])
                target = (key, slot)
                seen = set()
                while True:
                    if wire in seen or wire not in edges:
                        raise TemplateError(f'{where}.{name}：连线 #{wire} 缺失或循环')
                    seen.add(wire)
                    src, out, dst, idx = edges[wire]
                    if (dst, idx) != target or src not in nodes or nodes[src].get('mode') == 2:
                        raise TemplateError(f'{where}.{name}：连线 #{wire} 的来源 #{src} 或目标插槽无效')
                    if nodes[src].get('mode') == 4:
                        raise TemplateError(f'{where}.{name}：上游 #{src} 已旁路，请导出 API JSON 确定实际连线')
                    if kind(src) != 'Reroute':
                        break
                    target = (src, 0)
                    wire = str(nodes[src]['inputs'][0]['link'])
                if kind(src) == 'PrimitiveNode':
                    inputs[name] = nodes[src]['widgets_values'][0]
                else:
                    inputs[name] = [src, out]
        else:
            inputs = deepcopy(node.get('inputs', {}))
        if not isinstance(inputs, dict):
            raise TemplateError(f'{where}：inputs 不是对象')
        required = schema.get('input', {}).get('required', {})
        fields = {**required, **schema.get('input', {}).get('optional', {})}
        for name in required:
            if name not in inputs or inputs[name] is None:
                raise TemplateError(f'{where}：缺少必填输入 {name}，请检查连线或控件')
        for name, value in inputs.items():
            port = f'{where}.{name}'
            expected = fields.get(name, [None])[0]
            if link(value):
                source, slot = value
                if source not in nodes:
                    raise TemplateError(f'{port}：找不到上游节点 #{source}')
                visit(source)
                types = info[kind(source)].get('output', [])
                if not 0 <= slot < len(types):
                    raise TemplateError(f'{port}：上游 #{source} 没有输出插槽 {slot}')
                actual = types[slot]
                if isinstance(expected, str) and expected not in ('*','COMBO') and actual != '*':
                    if not set(expected.split(',')).intersection(str(actual).split(',')):
                        raise TemplateError(f'{port} 需要 {expected}，实际来自 #{source}:{slot} 的 {actual}')
            elif isinstance(expected, str) and expected in ('MODEL','VAE','CLIP','CONDITIONING','LATENT','IMAGE','MASK'):
                raise TemplateError(f'{port}：需要连接 {expected} 节点')
            elif expected in ('INT', 'FLOAT') and (type(value) not in (int, float) or (expected == 'INT' and not isinstance(value, int))):
                raise TemplateError(f'{port}：应为 {expected} 数值，控件与节点定义不符，请导出 API JSON')
            elif isinstance(expected, list) and value not in expected and name not in (
                    'ckpt_name','unet_name','clip_name','vae_name','image','lora_name'):
                raise TemplateError(f'{port}：当前 ComfyUI 不支持选项 {value}，请检查节点或导出 API JSON')
        graph[key] = {'class_type': cls, 'inputs': inputs}
        visiting.remove(key)

    visit(outputs[0])
    return graph


LOADERS = {'CheckpointLoaderSimple': 'ckpt_name', 'UNETLoader': 'unet_name',
           'CLIPLoader': 'clip_name', 'VAELoader': 'vae_name'}
SAMPLERS = ('KSampler', 'KSamplerAdvanced', 'SamplerCustom', 'SamplerCustomAdvanced')


def compile_template(doc, mode, info):
    if mode not in ('txt2img', 'img2img'):
        raise TemplateError('请选择文生图或图生图模板')
    graph = _graph(doc, info)
    def find(*kinds):
        return [i for i, n in graph.items() if n['class_type'] in kinds]

    def one(label, ids):
        if len(ids) != 1:
            detail = '、'.join(f"#{i} {graph[i]['class_type']}" for i in ids)
            raise TemplateError(f'{label}有多个候选：{detail}，无法确定绑定位置' if ids else f'缺少{label}')
        return ids[0]

    sample = one('采样节点（KSampler / SamplerCustom）', find(*SAMPLERS))
    sampler = graph[sample]['inputs']
    base = one('底模加载节点（CheckpointLoaderSimple / UNETLoader）', find('CheckpointLoaderSimple','UNETLoader'))
    split = graph[base]['class_type'] == 'UNETLoader'
    for loader in ('CLIPLoader', 'VAELoader'):
        if split or find(loader):
            one(loader, find(loader))
        if not split and find(loader):
            raise TemplateError(f'完整模型额外连接了 #{find(loader)[0]} {loader}，无法绑定内置组件')
    if find('LoadImageMask'):
        raise TemplateError(f"节点 #{find('LoadImageMask')[0]} LoadImageMask：自定义模板暂不支持独立蒙版，请使用通用模板")
    images = find('LoadImage')
    if mode == 'txt2img' and images:
        raise TemplateError(f'文生图模板含原图节点 #{images[0]} LoadImage，请拖入图生图模板')
    source = one('图生图原图节点 LoadImage', images) if mode == 'img2img' else None
    fixed = []
    for i, node in graph.items():
        cls, args = node['class_type'], node['inputs']
        if cls not in LOADERS and any(key in args for key in ('ckpt_name', 'unet_name', 'clip_name', 'vae_name')):
            raise TemplateError(f'节点 #{i} {cls}：无法将此加载器绑定到模型组，请使用标准模型加载节点')
        if cls in LOADERS and link(args.get(LOADERS[cls])):
            raise TemplateError(f'节点 #{i} {cls}.{LOADERS[cls]} 由连线控制，无法绑定模型组')
        if cls in ('LoraLoader','LoraLoaderModelOnly'):
            name = args.get('lora_name')
            if not isinstance(name, str) or any(link(args.get(k)) for k in ('strength_model','strength_clip')):
                raise TemplateError(f'节点 #{i} {cls}：固定 LoRA 文件名和权重不能使用动态连线')
            choices = info[cls]['input']['required']['lora_name'][0]
            if isinstance(choices, list):
                actual = next((v for v in choices if v.replace('\\','/') == name.replace('\\','/')), None)
                if not actual:
                    raise TemplateError(f'节点 #{i} {cls}：ComfyUI 找不到固定 LoRA 文件 {name}')
                args['lora_name'] = name = actual
            fixed.append({'id': i, 'name': name, 'weight': args['strength_model']})
        elif 'lora' in cls.lower() and ('loader' in cls.lower() or 'stack' in cls.lower()):
            raise TemplateError(f'节点 #{i} {cls}：不能确定固定 LoRA，请改用 LoraLoader 或 LoraLoaderModelOnly')
    # Follow conditioning links, never infer polarity from the node order or title.
    guide = sample
    if 'guider' in sampler:
        guide = sampler['guider'][0]
    def texts(i, role, slot=0, seen=None):
        seen = set() if seen is None else seen
        if (i, slot) in seen:
            return set()
        seen.add((i, slot))
        n = graph[i]; args = n['inputs']; cls = n['class_type']
        if cls == 'ConditioningZeroOut':
            return set()
        if 'clip' in args and ('text' in args or 'prompt' in args):
            field = 'negative_prompt' if slot == 1 and 'negative_prompt' in args else ('text' if 'text' in args else 'prompt')
            if not isinstance(args[field], str):
                raise TemplateError(f'节点 #{i} {cls}.{field}：提示词由其他节点生成，无法直接写入')
            return {(i, field)}
        candidates = set()
        for key, value in args.items():
            if not link(value) or key == ('negative' if role == 'positive' else 'positive'):
                continue
            upstream = info[graph[value[0]]['class_type']]['output'][value[1]]
            if upstream == 'CONDITIONING':
                candidates.update(texts(value[0], role, value[1], seen))
        return candidates
    def targets(role):
        entry = graph[guide]['inputs'].get(role)
        if role == 'positive' and entry is None:
            entry = graph[guide]['inputs'].get('conditioning')
        found = texts(entry[0], role, entry[1]) if link(entry) else set()
        if not found and role == 'negative' and (not entry or (link(entry) and graph[entry[0]]['class_type'] == 'ConditioningZeroOut')):
            return None
        if len(found) != 1:
            detail = '、'.join(f'#{i}.{key}' for i,key in sorted(found)) or str(entry)
            raise TemplateError(f'节点 #{guide} 的 {role} 提示词入口不唯一或无法识别：{detail}')
        return list(found.pop())
    positive, negative = targets('positive'), targets('negative')
    if positive == negative:
        raise TemplateError(f'正负提示词共用节点 #{positive[0]} 的同一输入，无法分别写入')
    for target in (positive, negative):
        if target:
            graph[target[0]]['inputs'][target[1]] = ''
    empty = [i for i, n in graph.items() if n['class_type'].startswith('Empty')
             and {'width', 'height', 'batch_size'} <= n['inputs'].keys()]
    latent = one('空潜空间尺寸节点', empty) if empty or not source else None
    if latent and find('RepeatLatentBatch'):
        raise TemplateError(f"节点 #{latent} 与 #{find('RepeatLatentBatch')[0]} 都控制张数，请只保留一个批次入口")
    if source:
        if link(graph[source]['inputs']['image']):
            raise TemplateError(f'原图节点 #{source} 的文件名由连线控制，不能绑定上传图片')
        graph[source]['inputs']['image'] = ''
    if 'model' not in graph[guide]['inputs']:
        raise TemplateError(f'采样引导节点 #{guide} 没有可绑定的 model 输入')
    if negative and graph[positive[0]]['inputs']['clip'] != graph[negative[0]]['inputs']['clip']:
        raise TemplateError(f'正负编码器 #{positive[0]} 和 #{negative[0]} 的 clip 来源不同，无法一致追加 LoRA')
    seed_node = sample if 'seed' in sampler or 'noise_seed' in sampler else one('RandomNoise 种子节点', find('RandomNoise'))
    seed_key = 'seed' if 'seed' in graph[seed_node]['inputs'] else 'noise_seed'
    for i, keys in [(seed_node, [seed_key]), (latent, ['width','height','batch_size']), (sample, ['denoise'])]:
        if i and any(link(graph[i]['inputs'].get(k)) for k in keys):
            raise TemplateError(f'节点 #{i} 的 {"/".join(keys)} 由连线控制，无法直接替换')
    if 'latent_image' not in sampler or not link(sampler['latent_image']):
        raise TemplateError(f'采样节点 #{sample} 未连接 latent_image')
    return dict(graph=graph, mode=mode, split=split, sample=sample, guide=guide, positive=positive,
                negative=negative, seed=[seed_node,seed_key], source=source, latent=latent, fixed=fixed,
                links=sum(link(v) for n in graph.values() for v in n['inputs'].values()))


def build_template(template, **params):
    graph = deepcopy(template['graph'])
    args = lambda i: graph[i]['inputs']
    if template['split'] != (not params['unet'].startswith('ckpt:')):
        raise TemplateError('模板与当前模型组的完整/分体模型类型不一致，请更换模板')
    if bool(template['source']) != bool(params.get('input_image')):
        raise TemplateError('模板与文生图/图生图任务不匹配')
    if params.get('mask_image') or params.get('reference_images'):
        raise TemplateError('当前自定义模板只绑定一张原图，不支持附加蒙版或参考图')
    for i, node in graph.items():
        cls = node['class_type']
        if cls == 'CheckpointLoaderSimple':
            args(i).update(ckpt_name=params['unet'][5:])
        elif cls == 'UNETLoader':
            args(i).update(unet_name=params['unet'], weight_dtype=params['weight_dtype'])
        elif cls == 'CLIPLoader':
            args(i).update(clip_name=params['clip'], type=params['clip_type'])
        elif cls == 'VAELoader':
            args(i).update(vae_name=params['vae'])
    for key in ('positive','negative','seed'):
        if template[key]:
            i, field = template[key]
            args(i)[field] = params[key]
    sampler = args(template['sample'])
    next_id = max([int(k) for k in graph if k.isdecimal()] + [0])
    if template['source']:
        args(template['source'])['image'] = params['input_image']
        if 'denoise' in sampler:
            sampler['denoise'] = params['denoise']
        src = sampler['latent_image']
        if graph[src[0]]['class_type'] == 'RepeatLatentBatch':
            args(src[0])['amount'] = params['batch']
        elif not template['latent'] and params['batch'] > 1:
            next_id += 1
            graph[str(next_id)] = dict(class_type='RepeatLatentBatch', inputs=dict(samples=src,amount=params['batch']))
            sampler['latent_image'] = [str(next_id), 0]
    if template['latent']:
        args(template['latent']).update(width=params['width'],height=params['height'],batch_size=params['batch'])
    # Insert optional LoRAs after the fixed chain without touching the saved topology.
    for lora in params.get('loras') or []:
        model = args(template['guide'])
        encoders = [args(template[k][0]) for k in ('positive','negative') if template[k]]
        if 'model' not in model or any(n['clip'] != encoders[0]['clip'] for n in encoders):
            raise TemplateError('无法为多路模型或编码器追加所选 LoRA')
        next_id += 1
        graph[str(next_id)] = dict(class_type='LoraLoader', inputs=dict(
            model=model['model'], clip=encoders[0]['clip'], lora_name=lora['name'],
            strength_model=lora['strength_model'], strength_clip=lora['strength_clip']))
        model['model'] = [str(next_id), 0]
        for encoder in encoders:
            encoder['clip'] = [str(next_id), 1]
    return graph
