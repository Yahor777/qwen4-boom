import sys, os, json, re, hashlib
out = sys.argv[1]
DOM = {'doc001':'english','doc007':'json_tool','doc011':'math','doc017':'polish','doc023':'python_code','doc029':'russian'}
res = {}
for doc, dom in DOM.items():
    logf = os.path.join(out, f'{doc}_kld.log')
    txt = open(logf, errors='replace').read()
    m = re.findall(r'KL divergence[^0-9]*([0-9]+\.[0-9]+)', txt)
    if not m:
        res[dom] = {'doc': doc, 'status': 'PARSE_FAIL', 'tail': txt[-200:]}
        continue
    res[dom] = {'doc': doc, 'kld_mean': float(m[-1]), 'sha_log': hashlib.sha256(open(logf,'rb').read()).hexdigest()[:16]}
vals = [v['kld_mean'] for v in res.values() if 'kld_mean' in v]
summary = {'per_domain': res,
           'mean_kld': sum(vals)/len(vals) if vals else None,
           'worst_domain': max(((k, v.get('kld_mean', -1)) for k, v in res.items()), key=lambda x: x[1])[0] if vals else None,
           'worst_kld': max(vals) if vals else None,
           'n_domains': len(vals)}
p = os.path.join(out, 'REGRESSION_RESULT.json')
json.dump(summary, open(p, 'w'), indent=1)
print(json.dumps(summary, indent=1)[:800])
print('sha256', hashlib.sha256(open(p,'rb').read()).hexdigest())
