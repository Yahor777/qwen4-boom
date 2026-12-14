// exact ggml reference quant/dequant helper for split-head surgery
// usage: q4k_helper dequant_q5k <in.bin> <outf32.bin> <nelems>
//        q4k_helper quant_q4k   <inf32.bin> <out.bin> <nelems>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

// minimal type ids matching ggml type traits usage
#include "ggml.h"
#include "ggml-quants.h"

int main(int argc, char ** argv) {
    if (argc != 5) { fprintf(stderr, "usage\n"); return 1; }
    const char * mode = argv[1];
    FILE * fi = fopen(argv[2], "rb");
    FILE * fo = fopen(argv[3], "wb");
    long nelems = atol(argv[4]);
    if (!fi || !fo || nelems <= 0 || nelems % 256) { fprintf(stderr, "bad args/io\n"); return 1; }
    if (strcmp(mode, "dequant_q5k") == 0) {
        // q5_K block: 176 bytes per 256 elems
        size_t nb = nelems/256;
        size_t nbytes = nb*176;
        uint8_t * inbuf = malloc(nbytes);
        float * outbuf = malloc(nelems*sizeof(float));
        if (fread(inbuf, 1, nbytes, fi) != nbytes) { fprintf(stderr, "short read\n"); return 1; }
        dequantize_row_q5_K((const block_q5_K *)inbuf, outbuf, nelems);
        fwrite(outbuf, sizeof(float), nelems, fo);
    } else if (strcmp(mode, "quant_q4k") == 0) {
        float * inbuf = malloc(nelems*sizeof(float));
        size_t nb = nelems/256;
        size_t nbytes = nb*sizeof(block_q4_K);
        uint8_t * outbuf = malloc(nbytes);
        if (fread(inbuf, sizeof(float), nelems, fi) != (size_t)nelems) { fprintf(stderr, "short read\n"); return 1; }
        quantize_row_q4_K_ref(inbuf, (block_q4_K *)outbuf, nelems);
        fwrite(outbuf, 1, nbytes, fo);
    } else if (strcmp(mode, "quant_q5k") == 0) {
        float * inbuf = malloc(nelems*sizeof(float));
        size_t nb = nelems/256;
        size_t nbytes = nb*176;
        uint8_t * outbuf = malloc(nbytes);
        if (fread(inbuf, sizeof(float), nelems, fi) != (size_t)nelems) { fprintf(stderr, "short read\n"); return 1; }
        quantize_row_q5_K_ref(inbuf, (block_q5_K *)outbuf, nelems);
        fwrite(outbuf, 1, nbytes, fo);
    } else if (strcmp(mode, "quant_q2k") == 0) {
        float * inbuf = malloc(nelems*sizeof(float));
        size_t nb = nelems/256;
        size_t nbytes = nb*84;
        uint8_t * outbuf = malloc(nbytes);
        if (fread(inbuf, sizeof(float), nelems, fi) != (size_t)nelems) { fprintf(stderr, "short read\n"); return 1; }
        quantize_row_q2_K_ref(inbuf, (block_q2_K *)outbuf, nelems);
        fwrite(outbuf, 1, nbytes, fo);
    } else if (strcmp(mode, "dequant_q3k") == 0) {
        size_t nb = nelems/256;
        size_t nbytes = nb*110;
        uint8_t * inbuf = malloc(nbytes);
        float * outbuf = malloc(nelems*sizeof(float));
        if (fread(inbuf, 1, nbytes, fi) != nbytes) { fprintf(stderr, "short read\n"); return 1; }
        dequantize_row_q3_K((const block_q3_K *)inbuf, outbuf, nelems);
        fwrite(outbuf, sizeof(float), nelems, fo);
    } else if (strcmp(mode, "dequant_q4k") == 0) {
        size_t nb = nelems/256;
        size_t nbytes = nb*sizeof(block_q4_K);
        uint8_t * inbuf = malloc(nbytes);
        float * outbuf = malloc(nelems*sizeof(float));
        if (fread(inbuf, 1, nbytes, fi) != nbytes) { fprintf(stderr, "short read\n"); return 1; }
        dequantize_row_q4_K((const block_q4_K *)inbuf, outbuf, nelems);
        fwrite(outbuf, sizeof(float), nelems, fo);
    } else { fprintf(stderr, "unknown mode\n"); return 1; }
    fclose(fi); fclose(fo);
    return 0;
}
