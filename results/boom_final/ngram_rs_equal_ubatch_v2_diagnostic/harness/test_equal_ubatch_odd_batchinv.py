exec(open('/tmp/ngram_rs_matrix2.py').read().split("if __name__=='__main__':")[0])
prompt='Write a complete Python function that parses a small arithmetic expression and evaluates it. Include concise comments.'
base=['--spec-type','ngram-map-k','--spec-ngram-map-k-size-n','2','--spec-ngram-map-k-size-m','1','--spec-synth-rates','0','-b','8']
bi={'GGML_VK_BATCH_INVARIANT_MM':'1','GGML_VK_FA_FIXED_SPLIT_K':'4'}
env_rs=dict(bi);env_rs.update({'LLAMA_BOOM_SPEC_NGRAM_RS':'1','LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH':'1','LLAMA_BATCH_DEBUG':'1'})
run_cfg('equb2_oddforced_bi_nospec',[],bi,9981,2,[('code_odd',prompt)],n=32,repeats=1)
run_cfg('equb2_oddforced_bi_rs_equal',base,env_rs,9983,2,[('code_odd',prompt)],n=32,repeats=1)
