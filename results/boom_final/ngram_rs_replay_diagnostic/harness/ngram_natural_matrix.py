exec(open('/tmp/ngram_rs_matrix2.py').read().split("if __name__=='__main__':")[0])
prompts=[
('code_python','Write a complete Python function that parses a small arithmetic expression and evaluates it. Include concise comments.'),
('math_explain','Solve and explain step by step: why does speculative decoding help only when draft acceptance is high?'),
('ru_explain','Объясни кратко, почему кэш экспертов важен для большой языковой модели.'),
]
cache=['--spec-type','ngram-cache']
run_cfg('natural_ckpt',cache,{},9986,16,prompts,n=64,repeats=1)
run_cfg('natural_rs',cache,{'LLAMA_BOOM_SPEC_NGRAM_RS':'1'},9985,16,prompts,n=64,repeats=1)
run_cfg('natural_none',[],{},9984,16,prompts,n=64,repeats=1)
