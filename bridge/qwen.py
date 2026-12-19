"""Explicit text-only partition of Transformers 5.24.1 Qwen4Exp. Never load vision/MTP."""
import json
from pathlib import Path
from recipient import QWEN4
from contextlib import contextmanager
import torch
from torch import nn
from safetensors import safe_open
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextConfig, Qwen4ExpForCausalLM, Qwen4ExpTextRotaryEmbedding,
    create_causal_mask, create_recurrent_attention_mask,
)

ROOT = 'model.language_model.'
PLE = 'ple.ple_embedding.ngram_embedding.weight'


class AllVisible(nn.Module):
    """When all blocks fit the index budget, the indexer cannot discard any visible token."""
    def __init__(self, budget):
        super().__init__()
        self.budget = budget

    def forward(self, hidden_states, position_embeddings, attention_mask, cache):
        if cache is not None or attention_mask.size(-1) > self.budget:
            raise ValueError("short-context shortcut exceeded its exact domain")
        return attention_mask if attention_mask.dtype == torch.bool else attention_mask.eq(0)


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root/'model.safetensors.index.json').read_text())['weight_map']
        raw = json.loads((self.root/'config.json').read_text())
        if 'quantization_config' in raw or 'quantization_config' in raw['text_config']:
            raise ValueError('Use BF16 checkpoint only')
        self.cfg = Qwen4ExpTextConfig(**raw['text_config'])

    def tensor(self, name):
        p = self.root/self.index[name]
        if Path(str(p)+'.aria2').exists():
            raise ValueError(f'incomplete shard {p.name}')
        with safe_open(str(p), framework='pt', device='cpu') as f:
            return f.get_tensor(name)

    def bind(self, module, prefix, device):
        state = {}
        for k, expected in module.state_dict().items():
            full = prefix+k
            if k == PLE:
                # Assemble once, in numeric order, without a 41 GB temporary concatenation.
                x = None
                offset = 0
                for i in range(self.cfg.split_ngram_parts):
                    part = self.tensor(full.removesuffix('.weight')+f'.shard_{i}.weight')
                    if x is None:
                        x = torch.empty(expected.shape,dtype=part.dtype,device='cpu')
                    if part.dtype != x.dtype or part.shape[1:] != x.shape[1:]:
                        raise ValueError(f'bad PLE part {i}')
                    x[offset:offset+len(part)].copy_(part)
                    offset += len(part)
                if offset != len(x):
                    raise ValueError('PLE row count mismatch')
            else:
                x = self.tensor(full).to(device)
            if x.shape != expected.shape:
                raise ValueError(f'{full} {x.shape} != {expected.shape}')
            state[k] = x
        module.load_state_dict(state,strict=True,assign=True)


class Partition:
    """Run the frozen prefix, suffix or both. No packed documents or KV cache."""
    def __init__(self, model, site, *, shortcut=True):
        self.model = model.eval().requires_grad_(False)
        self.site = site
        self.cfg = model.config
        self.text = model.model
        if not 0 < site < len(self.text.layers) or self.cfg.hc_count != 4:
            raise ValueError('expected a four-stream decoder with an interior hook')
        if any(p > site for p in self.cfg.ple_layer_ids):
            raise ValueError('cached suffix would omit required PLE IDs')
        if shortcut:
            for block in self.text.layers:
                if hasattr(block,'self_attn'):
                    block.self_attn.indexer = AllVisible(self.cfg.indexer_budget)

    @classmethod
    def load(cls, root, mode, devices, site=31, experts='grouped_mm', qa_cpu_layers=0):
        cp = Checkpoint(root)
        cfg = cp.cfg
        cfg._attn_implementation = 'eager'
        cfg._experts_implementation = experts
        if not getattr(cp,'fixture',False):
            QWEN4.check(cfg,site)
            if cfg.num_hidden_layers!=40:
                raise ValueError('expected Qwen4-35B-A3B')
        with torch.device('meta'):
            model = Qwen4ExpForCausalLM(cfg)
        text = model.model
        text.rotary_emb = Qwen4ExpTextRotaryEmbedding(cfg)
        if mode not in ('prefix','suffix','full'):
            raise ValueError(mode)
        if mode != 'suffix':
            cp.bind(text.embed_tokens,ROOT+'embed_tokens.',devices[0])
        for i, block in enumerate(text.layers):
            if (mode == 'prefix' and i >= site) or (mode == 'suffix' and i < site):
                continue
            dev = devices[0] if i < len(text.layers)//2 else devices[-1]
            if mode == 'full' and i < qa_cpu_layers:
                dev = 'cpu'
            cp.bind(block,ROOT+f'layers.{i}.',dev)
        if mode != 'prefix':
            cp.bind(text.hyper_connection_mixer,ROOT+'hyper_connection_mixer.',devices[-1])
            cp.bind(model.lm_head,'lm_head.',devices[-1])
        return cls(model,site)

    @property
    def device(self):
        return self.model.lm_head.weight.device

    @contextmanager
    def no_ple(self,disable=True):
        # Native PLE is additive in block 1. Remove just that term.
        removed=[]
        try:
            if disable:
                for block in self.text.layers:
                    if block.ple is not None:
                        removed.append((block,block.ple))
                        block.ple=None
                if not removed:
                    raise ValueError('expected a PLE block')
            yield
        finally:
            for block,module in removed:
                block.ple=module

    @contextmanager
    def capture(self,layers):
        states={}
        hooks=[]
        try:
            for i in layers:
                def record(block,args,result,index=i):
                    states[index]=result.detach()
                hooks.append(self.text.layers[i].register_forward_hook(record))
            yield states
        finally:
            for h in hooks:
                h.remove()

    def _run(self,h,start,stop,ids=None):
        previous = None
        for i in range(start,stop):
            block = self.text.layers[i]
            dev = next(block.parameters()).device
            if dev.type == 'meta':
                raise RuntimeError(f'block {i} is not resident in this partition')
            if dev != previous:
                previous = dev
                h = h.to(dev)
                pos = torch.arange(h.size(1),device=dev)[None,:].expand(h.size(0),-1)
                emb = h[...,:self.cfg.hidden_size]
                rope = self.text.rotary_emb(emb,pos[None].expand(3,-1,-1))
                args = dict(config=self.cfg,inputs_embeds=emb,attention_mask=None,cache=None,
                            position_ids=pos,allow_is_causal_skip=False)
                causal = create_causal_mask(**args)
                conv = create_recurrent_attention_mask(**args)
            h = block(h, position_embeddings=rope, attention_mask=causal, conv_mask=conv,
                      cache=None,ple_input_ids=ids.to(dev) if block.ple is not None else None)
        return h

    @torch.no_grad()
    def prefix(self,ids):
        h = self.text.embed_tokens(ids.to(self.text.embed_tokens.weight.device))
        return self._run(h.repeat(1,1,4),0,self.site,ids)

    def suffix(self,h,reader=None,features=None,valid=None):
        h = h.to(self.device)
        if reader is not None:
            h = reader(h,features,valid)
        h = self._run(h,self.site,len(self.text.layers))
        return self.text.hyper_connection_mixer(h)

    def logits(self,ids,reader=None,features=None,valid=None):
        return self.model.lm_head(self.suffix(self.prefix(ids),reader,features,valid))

    @contextmanager
    def hook(self,reader,features=None,valid=None,*,bypass=False):
        """Native HF full-forward parity hook. Split execution injects at the same boundary."""
        def inject(module,args):
            return (reader(args[0],features,valid,bypass=bypass),*args[1:])
        handle = self.text.layers[self.site].register_forward_pre_hook(inject)
        try:
            yield
        finally:
            handle.remove()


def tiny(seed=17):
    torch.manual_seed(seed)
    cfg = Qwen4ExpTextConfig(
        vocab_size=512,hidden_size=32,num_hidden_layers=8,num_attention_heads=2,
        num_key_value_heads=1,head_dim=16,linear_key_head_dim=8,linear_value_head_dim=8,
        linear_num_key_heads=1,linear_num_value_heads=2,moe_intermediate_size=24,
        shared_expert_intermediate_size=16,num_experts=4,num_experts_per_tok=2,
        hc_count=4,hc_lowrank=8,ple_layer_ids=[2],ple_embed_dim=32,heads_per_ngram=2,
        ngram_vocab_size_base=101,make_ngram_vocab_size_divisible_by=8,split_ngram_parts=1,
        indexer_n_heads=2,indexer_kv_heads=1,indexer_head_dim=16,indexer_budget=128,
        indexer_compress_ratio=4,output_gate_type='sigmoid',eos_token_id=511,
        use_cache=False,rope_parameters=dict(rope_type='default',rope_theta=1e7,
                                           partial_rotary_factor=0.5,mrope_section=[2,1,1]))
    cfg._attn_implementation='eager'
    cfg._experts_implementation='eager'
    m = Qwen4ExpForCausalLM(cfg).eval().requires_grad_(False)
    return m
