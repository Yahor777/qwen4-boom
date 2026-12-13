exec(open('/tmp/ngram_rs_matrix2.py').read().split("if __name__=='__main__':")[0])
prompt=('1 2 3 4 '*6).strip()
base=['--spec-type','ngram-map-k','--spec-ngram-map-k-size-n','2','--spec-ngram-map-k-size-m','1','--spec-synth-rates','0','-b','8']
# canonical no-spec
run_cfg('equb2_nospec',[],{},9981,2,[('digits',prompt)],n=32,repeats=1)
# correctness-safe checkpoint speculative path
run_cfg('equb2_ckpt',base,{'LLAMA_BOOM_SPEC_NGRAM_RS':'0'},9982,2,[('digits',prompt)],n=32,repeats=1)
# relaxed equality diagnostic, with batch debug for degeneration witnesses
run_cfg('equb2_rs_equal',base,{'LLAMA_BOOM_SPEC_NGRAM_RS':'1','LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH':'1','LLAMA_BATCH_DEBUG':'1'},9983,2,[('digits',prompt)],n=32,repeats=1)
