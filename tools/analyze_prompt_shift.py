"""Analyze prompt-level task shift eta on PIE-Bench with a local sentence encoder.

eta = 1 - cos(mean-pooled sentence embedding of source prompt, target prompt)
Also computes an instruction-based shift and lexical change, then reports
per-group distributions and separability (ANOVA eta^2, KW, AUC, logistic CV).
"""
import json, os, re, sys
from collections import defaultdict
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
def strip_edit_brackets(text):
    s = str(text or '').replace('[', '').replace(']', '')
    return re.sub(r'\s+', ' ', s).strip()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIE = os.path.join(ROOT, 'data', 'PIE_Bench')
MODEL = os.environ.get('SENT_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')

@torch.no_grad()
def encode(texts, tok, model, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = texts[i:i+bs]
        enc = tok(b, padding=True, truncation=True, max_length=128, return_tensors='pt')
        h = model(**enc).last_hidden_state
        mask = enc['attention_mask'].unsqueeze(-1).float()
        v = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
        v = torch.nn.functional.normalize(v, dim=-1)
        out.append(v.cpu())
    return torch.cat(out)

def main():
    mapping = json.load(open(os.path.join(PIE, 'mapping_file.json')))
    groups = json.load(open(os.path.join(PIE, 'groups.json')))['macro_groups']
    ids = list(mapping.keys())
    src = [strip_edit_brackets(mapping[k]['original_prompt']) for k in ids]
    tgt = [strip_edit_brackets(mapping[k]['editing_prompt']) for k in ids]
    inst = [mapping[k]['editing_instruction'] for k in ids]
    types = [str(mapping[k]['editing_type_id']) for k in ids]
    macro = {}
    for g, v in groups.items():
        for k in v['case_ids']:
            macro[k] = g

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    es, et, ei = encode(src, tok, model), encode(tgt, tok, model), encode(inst, tok, model)
    d_st = (1 - (es * et).sum(-1)).numpy()
    d_si = (1 - (es * ei).sum(-1)).numpy()
    d_ti = (1 - (et * ei).sum(-1)).numpy()

    def lexical(a, b):
        wa = set(re.findall(r"[a-z0-9]+", a.lower()))
        wb = set(re.findall(r"[a-z0-9]+", b.lower()))
        return 1 - len(wa & wb) / max(1, len(wa | wb))
    lex = np.array([lexical(a, b) for a, b in zip(src, tgt)])

    # per-type summary
    print('=== source->target prompt shift (eta = 1-cos) ===')
    print('group            n    mean     std    p10     med     p90')
    for g in ['random_mixed', 'change_object', 'add_object', 'delete_object',
              'pose_edit', 'attribute_edit', 'global_edit']:
        idx = [i for i, k in enumerate(ids) if macro.get(k) == g]
        x = d_st[idx]
        print(f'{g:14s} {len(idx):4d}  {x.mean():.5f} {x.std():.5f} '
              f'{np.percentile(x,10):.5f} {np.median(x):.5f} {np.percentile(x,90):.5f}')
    print('\n=== instruction shift source->instruction ===')
    for g in ['random_mixed', 'change_object', 'add_object', 'delete_object',
              'pose_edit', 'attribute_edit', 'global_edit']:
        idx = [i for i, k in enumerate(ids) if macro.get(k) == g]
        x = d_si[idx]
        print(f'{g:14s} {len(idx):4d}  {x.mean():.5f} {x.std():.5f} '
              f'{np.percentile(x,10):.5f} {np.median(x):.5f} {np.percentile(x,90):.5f}')

    from scipy.stats import kruskal, f_oneway
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    macro_names = list(groups.keys())
    y = np.array([macro_names.index(macro[k]) for k in ids])

    def stats(feat, name):
        H, p = kruskal(*[feat[y == c] for c in range(len(macro_names))])
        F, pf = f_oneway(*[feat[y == c] for c in range(len(macro_names))])
        ss_b = sum(len(feat[y == c]) * (feat[y == c].mean() - feat.mean()) ** 2 for c in range(len(macro_names)))
        ss_t = ((feat - feat.mean()) ** 2).sum()
        eta2 = ss_b / ss_t
        print(f'\n{name}: KW H={H:.2f} p={p:.2e} ANOVA F={F:.2f} p={pf:.2e} eta2={eta2:.4f}')
        # one-vs-rest AUC for each macro group
        for c, gn in enumerate(macro_names):
            auc = roc_auc_score((y == c).astype(int), feat)
            print(f'  {gn:14s} AUC={auc:.3f}')
        cv = cross_val_score(LogisticRegression(max_iter=1000), feat[:, None], y, cv=5).mean()
        print(f'  5-fold 1D logistic acc={cv:.3f} (chance=1/{len(macro_names)}={1/len(macro_names):.3f})')

    stats(d_st, 'source->target shift')
    stats(d_si, 'source->instruction shift')
    stats(lex, 'lexical Jaccard change')

    # structural vs attribute/global binary check
    structural = np.isin(y, [macro_names.index(g) for g in ['change_object','add_object','delete_object','pose_edit']]).astype(int)
    nonstructural = 1 - structural
    for feat, name in [(d_st,'source->target'),(d_si,'source->instruction'),(lex,'lexical')]:
        auc_s = roc_auc_score(structural, feat)
        print(f'\n{name}: structural vs rest AUC={auc_s:.3f} (flip={max(auc_s,1-auc_s):.3f})')
        # threshold at best accuracy quick scan
        best=(0,None,None)
        for t in np.unique(np.round(feat, 4)):
            pred = feat >= t
            acc = ((pred==1)&(structural==1)).sum()/structural.sum()*0.5 + ((pred==0)&(nonstructural==1)).sum()/nonstructural.sum()*0.5
            if acc>best[0]: best=(acc,t,'high')
        print(f'  best balanced acc (high=structural)={best[0]:.3f} at t={best[1]}')

    # save csv
    out_csv = os.path.join(PIE, 'prompt_shift.csv')
    import csv
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case_id','editing_type_id','macro_group','d_prompt','d_instruction','d_tgt_inst','lexical_change'])
        for i,k in enumerate(ids):
            w.writerow([k, types[i], macro.get(k,''), f'{d_st[i]:.6f}', f'{d_si[i]:.6f}', f'{d_ti[i]:.6f}', f'{lex[i]:.4f}'])
    print('\nWrote', out_csv)

if __name__ == '__main__':
    main()
