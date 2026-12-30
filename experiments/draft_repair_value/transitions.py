"""Free-running draft, one teacher replacement, and target verification on real KV."""
import torch
from recovery_runtime import commit_until_eos
from verifier import kv, same_bits

ALL = '100:fullw8'


def short_bank(domain):
    return 'trained:' + domain + ':category'


def methods(domain):
    narrow = short_bank(domain)
    return {'ar': ('full', 0), 'full8': (ALL, 8), 'cat4': (narrow, 4), 'cat8': (narrow, 8)}


def propose(r, bank, pos, token, force=None, k=8):
    """If force=(j,t), overwrite just the j-th prediction before the next step.

    The r.cache prefix prior to pos is untouched. Logged margins are pre-intervention.
    """
    r.start.fill_(pos)
    r.token.fill_(token)
    margins = []
    for j in range(k):
        r.replay(bank, 1)
        margins.append(r.logits[bank, 1].topk(2).values.view(2))
        if force is not None and j == force[0]:
            r.token.fill_(force[1])
        r.drafts[:, j:j+1].copy_(r.token)
    top = torch.stack(margins).float()
    gap = (top[:, 0] - top[:, 1]).tolist()
    assert all(0 <= x < 1e6 for x in gap)
    return r.drafts[0, :k].tolist(), gap


def teacher(r, ids, tokens):
    r.prefill(ids)
    assert int(r.token) == tokens[0]
    logits = []
    generated = []
    for _ in tokens[1:]:
        r.replay('full', 1)
        logits.append(r.logits['full', 1].clone())
        generated.append(r.token.clone())
    assert torch.cat(generated, dim=1)[0].tolist() == tokens[1:]
    return torch.cat(logits, dim=1), kv(r, ids.shape[1], len(tokens)-1)


def evaluate(r, start, i, tokens, draft, k, eos, refs):
    """L new tokens use exactly L inputs, incl. previous token, excl. new last token."""
    q = k + 1
    r.start.fill_(start+i)
    r.inputs[q][:, :1].fill_(tokens[i])
    r.inputs[q][:, 1:].copy_(r.drafts[:, :k])
    check = r.replay('full', q)
    seq, verified = torch.stack((r.inputs[q][0], check[0])).tolist()
    assert seq == [tokens[i], *draft[:k]]
    new, accepted, ended = commit_until_eos(draft[:k], verified, eos, len(tokens)-1-i)
    n = len(new)
    assert new == tokens[i+1:i+1+n] and 1 <= n <= k+1, (i, k, new, tokens[i+1:i+1+n])
    assert ended == (i+n == len(tokens)-1)
    assert same_bits(r.logits['full', q][:, :n], refs[0][:, i:i+n]), ('logits', i, k, n)
    assert same_bits(kv(r, start+i, n), refs[1][:, :, :, i:i+n, :]), ('KV', i, k, n)
    wrong = accepted if accepted < k and accepted < n else None
    if wrong is not None:
        assert wrong+1 == n and draft[wrong] != verified[wrong]
    return dict(L=n, accepted=accepted, wrong=wrong, verified=verified)


def anchor(r, domain, p, i, tokens, eos, refs):
    item = {'i': i}
    for key, bank, ks in [('full', ALL, (8,)), ('cat', short_bank(domain), (8, 4))]:
        draft, gaps = propose(r, bank, p+i, tokens[i])
        raw = {str(k): evaluate(r, p, i, tokens, draft, k, eos, refs) for k in ks}
        row = dict(draft=draft, margins=gaps, raw=raw)
        if 4 in ks:
            assert raw['4']['L'] == min(5, raw['8']['L'])
            assert raw['4']['verified'] == raw['8']['verified'][:5]
        j = raw['8']['wrong']
        if j is not None:
            true_token = tokens[i+1+j]
            repair, new_gaps = propose(r, bank, p+i, tokens[i], force=(j, true_token))
            assert repair[:j] == draft[:j] and repair[j] == true_token != draft[j]
            assert new_gaps[:j+1] == gaps[:j+1]
            fixed = {}
            for k in ks:
                if j >= k:
                    continue
                v = evaluate(r, p, i, tokens, repair, k, eos, refs)
                assert v['L'] >= raw[str(k)]['L'] and v['accepted'] > j
                fixed[str(k)] = v
            if '4' in fixed:
                assert fixed['4']['L'] == min(5, fixed['8']['L'])
                assert fixed['4']['verified'] == fixed['8']['verified'][:5]
            row.update(repair=repair, fixed=fixed)
        item[key] = row
    # The last check above wrote a q1-identical slot at p+i. Later slots remain
    # speculative and get overwritten or masked on all paths from the next anchor.
    return item


def history_check(r, ids, tokens, domain, refs, style):
    """Rebuild a prefix using different verification block sizes, then intervene."""
    pos = ids.shape[1]
    stop = min(45, len(tokens)-2)
    assert stop >= 9
    seq = torch.tensor([tokens], device='cuda')
    records = []
    fixed, controls = None, None
    for q in (1, 5, 9):
        r.prefill(ids)
        i = 0
        while i < stop:
            n = q if i+q <= stop else 1
            r.inputs[n].copy_(seq[:, i:i+n])
            r.start.fill_(pos+i)
            out = r.replay('full', n)
            assert torch.equal(out, seq[:, i+1:i+n+1])
            i += n
        assert same_bits(kv(r, pos, stop), refs[1][:, :, :, :stop, :])
        fresh = {}
        for name, bank in [('full', ALL), ('cat', short_bank(domain))]:
            fresh[name] = propose(r, bank, pos+stop, tokens[stop])
        if fixed is None:
            fixed = [tokens[stop], *fresh['cat'][0]]
        checks = {}
        for size in [5, 9]:
            supplied = torch.tensor([fixed[:size]], device='cuda')
            verify, logits = r.verify(supplied, pos+stop, style)
            checks[size] = verify, logits, kv(r, pos+stop, size)
        if controls is None:
            controls = fresh, checks
        else:
            assert fresh == controls[0]
            for size, (answer, logits, state) in checks.items():
                ref = controls[1][size]
                assert torch.equal(answer, ref[0]) and same_bits(logits, ref[1]) and same_bits(state, ref[2])
        records.append(dict(prefix_D=stop, history_q=q, fresh=fresh, fixed=fixed,
                            verified={k: val[0][0].tolist() for k, val in checks.items()},
                            equal_prefix_kv=True, equal_fixed_logits_kv=True, equal_fresh=True))
    return records
