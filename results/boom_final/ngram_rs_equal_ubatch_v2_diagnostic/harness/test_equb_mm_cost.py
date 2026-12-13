exec(open('/tmp/ngram_rs_matrix2.py').read().split("if __name__=='__main__':")[0])
prompt='Write a complete Python function that parses a small arithmetic expression and evaluates it. Include concise comments.'
run_cfg('equb_cost_default_nospec',[],{},9981,2,[('code_odd',prompt)],n=32,repeats=2)
run_cfg('equb_cost_mmonly_nospec',[],{'GGML_VK_BATCH_INVARIANT_MM':'1'},9982,2,[('code_odd',prompt)],n=32,repeats=2)
