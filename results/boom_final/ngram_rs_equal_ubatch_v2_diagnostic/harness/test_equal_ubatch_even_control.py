exec(open('/tmp/ngram_rs_matrix2.py').read().split("if __name__=='__main__':")[0])
# Use a prompt variant with even token count to avoid equality prefill tail degeneration.
# Determined dynamically by response prompt_n in a tiny probe inside each run is cumbersome;
# ' now' adds one token to the 19-token code prompt in this tokenizer configuration.
prompt='Write a complete Python function that parses a small arithmetic expression and evaluates it. Include concise comments. now'
base=['--spec-type','ngram-map-k','--spec-ngram-map-k-size-n','2','--spec-ngram-map-k-size-m','1','-b','8']
run_cfg('equb2_even_nospec',[],{},9981,2,[('code_even',prompt)],n=32,repeats=1)
run_cfg('equb2_even_rs_equal',base,{'LLAMA_BOOM_SPEC_NGRAM_RS':'1','LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH':'1','LLAMA_BATCH_DEBUG':'1'},9983,2,[('code_even',prompt)],n=32,repeats=1)
