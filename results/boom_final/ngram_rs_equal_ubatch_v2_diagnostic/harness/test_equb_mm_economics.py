exec(open('/tmp/ngram_rs_matrix2.py').read().split("if __name__=='__main__':")[0])
prompts=[
 ('digits',('1 2 3 4 '*20).strip()),
 ('code','Write a complete Python function that parses a small arithmetic expression and evaluates it. Include concise comments.'),
]
base=['--spec-type','ngram-map-k','--spec-ngram-map-k-size-n','2','--spec-ngram-map-k-size-m','1','-b','8']
mm={'GGML_VK_BATCH_INVARIANT_MM':'1'}
env_rs=dict(mm);env_rs.update({'LLAMA_BOOM_SPEC_NGRAM_RS':'1','LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH':'1','LLAMA_BATCH_DEBUG':'1'})
run_cfg('equb2_mm_nospec',[],mm,9981,2,prompts,n=48,repeats=1)
run_cfg('equb2_mm_ckpt',base,dict(mm),9982,2,prompts,n=48,repeats=1)
run_cfg('equb2_mm_rs_equal',base,env_rs,9983,2,prompts,n=48,repeats=1)
