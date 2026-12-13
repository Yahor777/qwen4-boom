exec(open('/tmp/ngram_rs_matrix2.py').read().split("if __name__=='__main__':")[0])
prompt=('banana '*10).strip()
args=['--spec-type','ngram-cache','--spec-synth-rates','0,0,0,0,0,0,0,0']
run_cfg('final_defaultoff_smoke',args,{'LLAMA_BOOM_SPEC_NGRAM_RS':'0'},9982,16,[('banana',prompt)],n=16,repeats=1)
