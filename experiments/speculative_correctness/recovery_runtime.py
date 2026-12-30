"""Same target and kernels; bounded existing-operation verification variants."""
import time
import types
import torch
from recovery_common import MODEL, SOURCE
from probe import Probe
from runtime_kernels import install_norms
from decode_attention import install_attention
from draft_head_probe import install_draft_head
from framework_followup_attention import install_attention_w8
from neuron_mask_explore import install_channels
from roadmap_long_common import CampaignRunner
from runtime_followup import accept_with_bonus


def install_rowwise_verification(h):
    """No new kernel or parameter changes. Only split target q>1 projections.

    Counterfactual: preserve q=1 GEMV shapes while keeping block attention.
    Measured overhead is part of any candidate cost; never modify prefill/q1.
    """
    h.verify_style = 'native'; h.verify_q = 0
    for name, module in h.model.named_modules():
        if not isinstance(module, torch.nn.Linear): continue
        original = module.forward
        head = name == 'lm_head'
        def forward(self, x, _original=original, _head=head):
            enabled = h.verify_style == 'row_linears' or (h.verify_style == 'row_head' and _head)
            if h.action == 'full' and h.verify_q > 1 and enabled:
                return torch.cat([_original(x[:, j:j+1]) for j in range(x.shape[1])], dim=1)
            return _original(x)
        module.forward = types.MethodType(forward, module)


class RecoveryRunner(CampaignRunner):
    def __init__(self, *args, **kwargs):
        self.logits = {}; self.last_logits = None
        super().__init__(*args, **kwargs)
        self.history = torch.empty((1, 2048), device='cuda', dtype=torch.long)
        self.verify_graphs = {('native', q): self.graphs['full', q] for q in (5, 9)}
        self.verify_outputs = {('native', q): self.outputs['full', q] for q in (5, 9)}
        self.verify_logits = {('native', q): self.logits['full', q] for q in (5, 9)}

    def forward(self, action, q):
        self.h.verify_q = q
        self.h.action, self.h.rate, self.h.capture = action, self.rate, False
        for layer in self.cache.layers: layer.cumulative_length.copy_(self.start)
        positions = (self.start + self.offsets[q]).view(1, -1)
        hidden = self.body_forward(self.inputs[q], positions)
        logits = self.h.model.lm_head(hidden)
        self.last_logits = logits
        tokens = logits.argmax(-1)
        if q == 1: self.token.copy_(tokens)
        self.start.add_(q)
        return tokens

    def capture(self, action, q):
        super().capture(action, q)
        self.logits[action, q] = self.last_logits

    def prefill(self, ids):
        self.h.verify_q = 0
        return super().prefill(ids)

    def capture_style(self, style):
        self.h.verify_style = style
        for q in (5, 9):
            self.capture('full', q)
            self.verify_graphs[style, q] = self.graphs['full', q]
            self.verify_outputs[style, q] = self.outputs['full', q]
            self.verify_logits[style, q] = self.logits['full', q]
        self.select_style('native')

    def select_style(self, style):
        self.h.verify_style = style
        for q in (5, 9):
            self.graphs['full', q] = self.verify_graphs[style, q]
            self.outputs['full', q] = self.verify_outputs[style, q]
            self.logits['full', q] = self.verify_logits[style, q]

    def verify(self, tokens, prefix, style='native', eager=False):
        q = tokens.shape[1]
        self.select_style(style)
        self.inputs[q].copy_(tokens); self.start.fill_(prefix)
        result = self.forward('full', q) if eager else self.replay('full', q)
        logits = self.last_logits if eager else self.logits['full', q]
        return result.clone(), logits.clone()


@torch.inference_mode()
def setup(max_cache=1024):
    torch.set_num_threads(4); torch.manual_seed(100201)
    h = Probe(MODEL)
    for handle in h.handles: handle.remove()
    h.handles = []
    install_norms(h); install_attention(h)
    install_draft_head(h); install_attention_w8(h)
    plans = torch.load(SOURCE / 'masks/plans.pt', map_location='cpu', weights_only=True)
    full = plans['100:fullw8']; install_channels(h, full)
    h.neuron_bank['base'] = h.neuron_bank[full['name']]
    h.neuron_bank[5] = h.neuron_bank[full['name']]
    install_rowwise_verification(h)
    runner = RecoveryRunner(h, 1., 5, [4, 8], max_cache=max_cache)
    runner.graphs[full['name'], 1] = runner.graphs['base', 1]
    runner.outputs[full['name'], 1] = runner.outputs['base', 1]
    runner.logits[full['name'], 1] = runner.logits['base', 1]
    return h, runner, plans


def commit_until_eos(draft, verified, eos, remaining):
    new, accepted = accept_with_bonus(draft, verified)
    new = new[:remaining]
    for i, token in enumerate(new):
        if token in eos:
            return new[:i+1], min(accepted, i+1), True
    return new, min(accepted, len(new)), False


@torch.inference_mode()
def natural_generate(runner, ids, action='full', k=0, n=2048):
    assert ids.shape[1] + n + 9 <= runner.max_cache
    eos = runner.h.model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    torch.cuda.synchronize(); tick = time.perf_counter(); runner.prefill(ids)
    torch.cuda.synchronize(); p_ms = (time.perf_counter() - tick) * 1000
    tick = time.perf_counter(); tokens = [int(runner.token.item())]; rounds = 0
    while len(tokens) < n and tokens[-1] not in eos:
        if action == 'full' or n-len(tokens) < k+1:
            runner.replay('full', 1); tokens.append(int(runner.token.item())); continue
        prefix = ids.shape[1] + len(tokens) - 1
        runner.inputs[k+1][:, :1].copy_(runner.token); runner.start.fill_(prefix)
        for j in range(k):
            runner.replay(action, 1); runner.drafts[:, j:j+1].copy_(runner.token)
        runner.inputs[k+1][:, 1:].copy_(runner.drafts[:, :k]); runner.start.fill_(prefix)
        verified = runner.replay('full', k+1)
        proposed, target = torch.stack([runner.inputs[k+1][0], verified[0]]).tolist()
        new, _, ended = commit_until_eos(proposed[1:], target, eos, n-len(tokens))
        tokens.extend(new); rounds += 1
        runner.token.fill_(new[-1]); runner.start.fill_(ids.shape[1]+len(tokens)-1)
        if ended: break
    torch.cuda.synchronize(); d_ms = (time.perf_counter()-tick)*1000
    return dict(tokens=tokens, prefill_ms=p_ms, decode_ms=d_ms, d_tokens=len(tokens)-1,
                rounds=rounds, eos=tokens[-1] in eos, truncated=tokens[-1] not in eos)
