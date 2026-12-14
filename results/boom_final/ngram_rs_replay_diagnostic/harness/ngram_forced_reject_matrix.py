exec(open('/tmp/ngram_rs_matrix2.py').read().split("if __name__=='__main__':")[0])
repetitive=[('repeat_banana','banana banana banana banana banana banana banana banana banana banana')]
cache_reject=['--spec-type','ngram-cache','--spec-synth-rates','0,0,0,0,0,0,0,0']
run_cfg('cache_reject_ckpt',cache_reject,{},9998,16,repetitive,n=32,repeats=1)
run_cfg('cache_reject_rs',cache_reject,{'LLAMA_BOOM_SPEC_NGRAM_RS':'1'},9999,16,repetitive,n=32,repeats=1)
