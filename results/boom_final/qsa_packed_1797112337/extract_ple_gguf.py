import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../runtime/boom_final/tools'))
from gguf_random_access import GGUFRandomAccess
g=GGUFRandomAccess(sys.argv[1])
out={k:v for k,v in g.metadata.items() if '.ple.' in k}
items=g.tensors.items() if hasattr(g.tensors,'items') else [(t.name,t) for t in g.tensors]
for nm,t in items:
    if 'per_layer' in nm:
        out[f'tensor:{nm}']={'dims':t.dims,'type':t.type_name,'nbytes':t.nbytes,'row_bytes':t.row_bytes}
print(json.dumps(out,indent=1))
