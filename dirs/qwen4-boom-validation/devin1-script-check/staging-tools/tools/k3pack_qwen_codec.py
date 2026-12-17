#!/usr/bin/env python3
"""K3Pack-inspired Qwen expert codec primitives.

Exact byte format per matrix:
  byte0: alpha code, byte1: signed threshold-bias code,
  then packed 3-bit codes (8 values in 3 bytes), then one scale-table index per group.
Layer/projection codebooks and scale tables are external shared tables.
"""
import struct
import numpy as np

def pack_q3(codes):
    a=np.asarray(codes,dtype=np.uint8).reshape(-1)
    n=int(a.size);pad=(-n)%8
    if pad:a=np.pad(a,(0,pad))
    z=a.reshape(-1,8).astype(np.uint32);v=np.zeros(len(z),dtype=np.uint32)
    for i in range(8):v|=z[:,i]<<np.uint32(3*i)
    out=np.empty((len(v),3),dtype=np.uint8)
    out[:,0]=(v&255).astype(np.uint8);out[:,1]=((v>>8)&255).astype(np.uint8);out[:,2]=((v>>16)&255).astype(np.uint8)
    return out.reshape(-1).tobytes(),n

def unpack_q3(blob,n):
    b=np.frombuffer(blob,dtype=np.uint8)
    if len(b)%3:raise ValueError('q3 blob length must be multiple of 3')
    z=b.reshape(-1,3).astype(np.uint32);v=z[:,0]|(z[:,1]<<8)|(z[:,2]<<16)
    out=np.empty((len(v),8),dtype=np.uint8)
    for i in range(8):out[:,i]=((v>>(3*i))&7).astype(np.uint8)
    return out.reshape(-1)[:int(n)]

def matrix_storage(rows,cols,group=128):
    return 2+3*((rows*cols+7)//8)+rows*((cols+group-1)//group)

def pack_matrix(codes,scale_codes,rows,cols,group,alpha_code=128,bias_code=0):
    codes=np.asarray(codes,dtype=np.uint8).reshape(rows,cols)
    scale_codes=np.asarray(scale_codes,dtype=np.uint8).reshape(rows,-1)
    expected_groups=(cols+group-1)//group
    if scale_codes.shape[1]!=expected_groups:raise ValueError('scale code shape mismatch')
    q,n=pack_q3(codes.reshape(-1))
    if n!=rows*cols:raise ValueError('code count mismatch')
    blob=struct.pack('<BB',int(alpha_code),int(bias_code)&255)+q+scale_codes.reshape(-1).tobytes()
    if len(blob)!=matrix_storage(rows,cols,group):raise ValueError('packed size mismatch')
    return blob

def decode_matrix(blob,rows,cols,group,codebook,scale_table):
    rows=int(rows);cols=int(cols);group=int(group)
    if len(blob)!=matrix_storage(rows,cols,group):raise ValueError('blob size mismatch')
    alpha_code=blob[0];bias_code=struct.unpack('<b',blob[1:2])[0]
    qn=rows*cols;qbytes=3*((qn+7)//8)
    q=unpack_q3(blob[2:2+qbytes],qn).reshape(rows,cols)
    sc=np.frombuffer(blob,dtype=np.uint8,count=rows*((cols+group-1)//group),offset=2+qbytes).copy().reshape(rows,-1)
    cb=np.asarray(codebook,dtype=np.float32);tab=np.asarray(scale_table,dtype=np.float32)
    pad=(-cols)%group
    dq=cb[q.astype(np.int64)]
    if pad:dq=np.pad(dq,((0,0),(0,pad)))
    ng=(cols+group-1)//group
    y=dq.reshape(rows,ng,group)*tab[sc.astype(np.int64)].reshape(rows,ng,1)
    return y.reshape(rows,-1)[:,:cols],{'alpha_code':alpha_code,'threshold_bias_code':bias_code}
