/*
 * KataGo freestyle20x - Pure C implementation
 * 11 blocks, 96 channels, 3 heads, head_dim=32, board 20x20
 *
 * Inputs:  spatial [22][20][20], global [39]
 * Outputs: policy [4][401], value [3], miscvalue [10], moremiscvalue [8], ownership [1][20][20]
 */

#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ========== Constants ========== */
#define BS          20          /* board size */
#define N_POS       (BS*BS)    /* 400 */
#define PAD_SIZE    (BS+2)     /* 22 for padded input */
#define IN_CHAN     22
#define DIM         96
#define NUM_HEADS   3
#define HEAD_DIM    32         /* DIM / NUM_HEADS */
#define FFN_DIM     256
#define NUM_BLOCKS  11
#define POLICY_C    32
#define POLICY_OUT  4
#define VALUE_C     32
#define VALUE_HIDDEN 64

/* ========== Utility ========== */

float* alloc_float(int count) {
    float* p = (float*)malloc(sizeof(float) * count);
    if (!p) { fprintf(stderr, "malloc failed for %d floats\n", count); exit(1); }
    return p;
}

void load_bin_into(const char* path, float* dst, int count) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    int r = (int)fread(dst, sizeof(float), count, f);
    if (r != count) { fprintf(stderr, "Short read %s: expected %d got %d\n", path, count, r); exit(1); }
    fclose(f);
}

float sigmoid_f(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

/* ========== Conv 3x3 with SAME_UPPER padding ========== */
/* input[ic][BS][BS], kernel[oc][ic][3][3], output[oc][BS][BS] */

void conv3x3(const float* input, int ic, float* output, int oc, const float* kernel) {
    /* Pad input to [ic][BS+2][BS+2] */
    float* padded = alloc_float(ic * PAD_SIZE * PAD_SIZE);
    for (int c = 0; c < ic; c++) {
        for (int j = 0; j < PAD_SIZE; j++) {
            for (int k = 0; k < PAD_SIZE; k++) {
                if (j == 0 || k == 0 || j == BS + 1 || k == BS + 1)
                    padded[c * PAD_SIZE * PAD_SIZE + j * PAD_SIZE + k] = 0.0f;
                else
                    padded[c * PAD_SIZE * PAD_SIZE + j * PAD_SIZE + k] = input[c * BS * BS + (j-1) * BS + (k-1)];
            }
        }
    }

    for (int O = 0; O < oc; O++) {
        for (int y = 0; y < BS; y++) {
            for (int x = 0; x < BS; x++) {
                float s = 0.0f;
                for (int c = 0; c < ic; c++) {
                    for (int dy = 0; dy < 3; dy++) {
                        for (int dx = 0; dx < 3; dx++) {
                            s += padded[c * PAD_SIZE * PAD_SIZE + (y+dy) * PAD_SIZE + (x+dx)]
                               * kernel[((O * ic + c) * 3 + dy) * 3 + dx];
                        }
                    }
                }
                output[O * BS * BS + y * BS + x] = s;
            }
        }
    }
    free(padded);
}

/* ========== Conv 1x1 ========== */

void conv1x1(const float* input, int ic, float* output, int oc, const float* kernel) {
    /* input[ic][BS][BS], kernel[oc*ic], output[oc][BS][BS] */
    for (int O = 0; O < oc; O++) {
        for (int y = 0; y < BS; y++) {
            for (int x = 0; x < BS; x++) {
                float s = 0.0f;
                for (int c = 0; c < ic; c++) {
                    s += input[c * BS * BS + y * BS + x] * kernel[O * ic + c];
                }
                output[O * BS * BS + y * BS + x] = s;
            }
        }
    }
}

/* ========== Linear ========== */

void linear(const float* input, int in_dim, float* output, int out_dim, const float* weight, const float* bias) {
    for (int j = 0; j < out_dim; j++) {
        float s = bias ? bias[j] : 0.0f;
        for (int i = 0; i < in_dim; i++) {
            s += input[i] * weight[j * in_dim + i];
        }
        output[j] = s;
    }
}

/* ========== RMSNorm ========== */

void rmsnorm(const float* input, float* output, int N, int C, const float* weight) {
    for (int n = 0; n < N; n++) {
        float sum_sq = 0.0f;
        for (int c = 0; c < C; c++) {
            float v = input[n * C + c];
            sum_sq += v * v;
        }
        float rms = sqrtf(sum_sq / (float)C + 1e-6f);
        for (int c = 0; c < C; c++) {
            output[n * C + c] = input[n * C + c] / rms * weight[c];
        }
    }
}

/* ========== BatchNorm bias ========== */

void batchnorm_bias(const float* input, float* output, int C,
                    const float* sub, const float* div, const float* mul, const float* beta) {
    for (int c = 0; c < C; c++) {
        for (int y = 0; y < BS; y++) {
            for (int x = 0; x < BS; x++) {
                float v = input[c * BS * BS + y * BS + x];
                output[c * BS * BS + y * BS + x] = (v - sub[c]) / div[c] * mul[c] + beta[c];
            }
        }
    }
}

/* ========== Swish in-place ========== */

void swish_inplace(float* data, int count) {
    for (int i = 0; i < count; i++) data[i] = data[i] * sigmoid_f(data[i]);
}

/* ========== Add broadcast per-channel ========== */

void add_broadcast(const float* input, float* output, int C, const float* adder) {
    for (int c = 0; c < C; c++) {
        for (int y = 0; y < BS; y++) {
            for (int x = 0; x < BS; x++) {
                output[c * BS * BS + y * BS + x] = input[c * BS * BS + y * BS + x] + adder[c];
            }
        }
    }
}

/* ========== RoPE ========== */

void apply_rope(float* qk, int N, const float* cos_table, const float* sin_table) {
    /* qk: [N][NUM_HEADS][HEAD_DIM], tables: [N][HEAD_DIM] */
    for (int n = 0; n < N; n++) {
        for (int h = 0; h < NUM_HEADS; h++) {
            for (int d = 0; d < HEAD_DIM; d += 2) {
                int idx = (n * NUM_HEADS + h) * HEAD_DIM + d;
                float x_e = qk[idx], x_o = qk[idx + 1];
                float c_e = cos_table[n * HEAD_DIM + d], s_e = sin_table[n * HEAD_DIM + d];
                float c_o = cos_table[n * HEAD_DIM + d + 1], s_o = sin_table[n * HEAD_DIM + d + 1];
                qk[idx]     = x_e * c_e + (-x_o) * s_e;
                qk[idx + 1] = x_o * c_o + x_e * s_o;
            }
        }
    }
}

/* ========== Softmax ========== */

void softmax(float* x, int len) {
    float mx = x[0];
    for (int i = 1; i < len; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < len; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < len; i++) x[i] /= sum;
}

/* ========== Transformer Block ========== */

void transformer_block(float* x_spatial,
                       const float* q_w, const float* k_w, const float* v_w, const float* out_w,
                       const float* norm1_w, const float* norm2_w,
                       const float* ffn1_w, const float* gate_w, const float* ffn2_w,
                       const float* cos_t, const float* sin_t) {

    float* x_flat = alloc_float(N_POS * DIM);
    float* residual = alloc_float(N_POS * DIM);
    float* x_normed = alloc_float(N_POS * DIM);

    /* [C][BS][BS] -> [N][C] */
    for (int c = 0; c < DIM; c++)
        for (int y = 0; y < BS; y++)
            for (int x = 0; x < BS; x++)
                x_flat[(y * BS + x) * DIM + c] = x_spatial[c * BS * BS + y * BS + x];

    /* ---- Attention ---- */
    memcpy(residual, x_flat, sizeof(float) * N_POS * DIM);
    rmsnorm(x_flat, x_normed, N_POS, DIM, norm1_w);

    float* q = alloc_float(N_POS * DIM);
    float* k = alloc_float(N_POS * DIM);
    float* v = alloc_float(N_POS * DIM);

    for (int n = 0; n < N_POS; n++) {
        linear(x_normed + n * DIM, DIM, q + n * DIM, DIM, q_w, NULL);
        linear(x_normed + n * DIM, DIM, k + n * DIM, DIM, k_w, NULL);
        linear(x_normed + n * DIM, DIM, v + n * DIM, DIM, v_w, NULL);
    }

    apply_rope(q, N_POS, cos_t, sin_t);
    apply_rope(k, N_POS, cos_t, sin_t);

    float* attn = alloc_float(NUM_HEADS * N_POS * N_POS);
    float scale = 1.0f / sqrtf((float)HEAD_DIM);

    for (int h = 0; h < NUM_HEADS; h++) {
        for (int qi = 0; qi < N_POS; qi++) {
            for (int ki = 0; ki < N_POS; ki++) {
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; d++)
                    dot += q[(qi * NUM_HEADS + h) * HEAD_DIM + d] * k[(ki * NUM_HEADS + h) * HEAD_DIM + d];
                attn[(h * N_POS + qi) * N_POS + ki] = dot * scale;
            }
        }
        for (int qi = 0; qi < N_POS; qi++)
            softmax(attn + (h * N_POS + qi) * N_POS, N_POS);
    }

    float* attn_out = alloc_float(N_POS * DIM);
    for (int h = 0; h < NUM_HEADS; h++) {
        for (int qi = 0; qi < N_POS; qi++) {
            for (int d = 0; d < HEAD_DIM; d++) {
                float s = 0.0f;
                for (int ki = 0; ki < N_POS; ki++)
                    s += attn[(h * N_POS + qi) * N_POS + ki] * v[(ki * NUM_HEADS + h) * HEAD_DIM + d];
                attn_out[(qi * NUM_HEADS + h) * HEAD_DIM + d] = s;
            }
        }
    }

    float* proj_out = alloc_float(N_POS * DIM);
    for (int n = 0; n < N_POS; n++)
        linear(attn_out + n * DIM, DIM, proj_out + n * DIM, DIM, out_w, NULL);

    for (int i = 0; i < N_POS * DIM; i++) x_flat[i] = residual[i] + proj_out[i];

    free(q); free(k); free(v); free(attn); free(attn_out); free(proj_out);

    /* ---- FFN ---- */
    memcpy(residual, x_flat, sizeof(float) * N_POS * DIM);
    rmsnorm(x_flat, x_normed, N_POS, DIM, norm2_w);

    float* ffn1 = alloc_float(N_POS * FFN_DIM);
    float* gate = alloc_float(N_POS * FFN_DIM);
    float* ffn_mid = alloc_float(N_POS * FFN_DIM);
    float* ffn2 = alloc_float(N_POS * DIM);

    for (int n = 0; n < N_POS; n++) {
        linear(x_normed + n * DIM, DIM, ffn1 + n * FFN_DIM, FFN_DIM, ffn1_w, NULL);
        linear(x_normed + n * DIM, DIM, gate + n * FFN_DIM, FFN_DIM, gate_w, NULL);
        for (int j = 0; j < FFN_DIM; j++)
            ffn_mid[n * FFN_DIM + j] = (ffn1[n * FFN_DIM + j] * sigmoid_f(ffn1[n * FFN_DIM + j])) * gate[n * FFN_DIM + j];
        linear(ffn_mid + n * FFN_DIM, FFN_DIM, ffn2 + n * DIM, DIM, ffn2_w, NULL);
    }

    for (int i = 0; i < N_POS * DIM; i++) x_flat[i] = residual[i] + ffn2[i];

    free(ffn1); free(gate); free(ffn_mid); free(ffn2); free(residual); free(x_normed);

    /* [N][C] -> [C][BS][BS] */
    for (int c = 0; c < DIM; c++)
        for (int y = 0; y < BS; y++)
            for (int x = 0; x < BS; x++)
                x_spatial[c * BS * BS + y * BS + x] = x_flat[(y * BS + x) * DIM + c];
    free(x_flat);
}

/* ========== GPool ========== */

void policy_gpool(const float* input, int C, float* output) {
    /* [C][BS][BS] -> [3*C], policy uses mean, scaled_mean, max */
    float div = (float)(BS * BS);
    float sqrtN = sqrtf((float)(BS * BS));
    for (int c = 0; c < C; c++) {
        float s = 0.0f, mx = -1e30f;
        for (int y = 0; y < BS; y++) {
            for (int x = 0; x < BS; x++) {
                float v = input[c * BS * BS + y * BS + x];
                s += v;
                float mask = (y < BS && x < BS) ? 1.0f : 0.0f;
                float temp = v + (mask - 1.0f);
                if (temp > mx) mx = temp;
            }
        }
        float mean = s / div;
        output[c]         = mean;
        output[C + c]     = mean * (sqrtN - 14.0f) * 0.1f;
        output[2 * C + c] = mx;
    }
}

void value_gpool(const float* input, int C, float* output) {
    /* [C][BS][BS] -> [3*C], value uses mean, scaled_mean, quad */
    float div = (float)(BS * BS);
    float sqrtN = sqrtf((float)(BS * BS));
    for (int c = 0; c < C; c++) {
        float s = 0.0f;
        for (int y = 0; y < BS; y++)
            for (int x = 0; x < BS; x++)
                s += input[c * BS * BS + y * BS + x];
        float mean = s / div;
        float sc = sqrtN - 14.0f;
        output[c]         = mean;
        output[C + c]     = mean * sc * 0.1f;
        output[2 * C + c] = mean * (sc * sc / 100.0f - 0.1f);
    }
}

/* ========== Compare ========== */

float compare_tensors(const float* a, const float* b, int count, const char* name) {
    float max_diff = 0.0f;
    int max_idx = 0, err_count = 0;
    for (int i = 0; i < count; i++) {
        float diff = fabsf(a[i] - b[i]);
        if (diff > max_diff) { max_diff = diff; max_idx = i; }
        if (diff > 0.005f) {
            if (err_count < 3) fprintf(stderr, "ERR %s[%d]: got %f exp %f diff %f\n", name, i, a[i], b[i], diff);
            err_count++;
        }
    }
    if (err_count) fprintf(stderr, "  %s: %d errors\n", name, err_count);
    printf("  %s: max_diff=%.6e at idx %d\n", name, max_diff, max_idx);
    return max_diff;
}

/* ========== Weight storage ========== */

typedef struct {
    float conv_spatial_weight[22 * 96 * 3 * 3];
    float linear_global_weight[96 * 39];

    struct {
        float norm1_weight[DIM];
        float q_weight[DIM * DIM];
        float k_weight[DIM * DIM];
        float v_weight[DIM * DIM];
        float out_weight[DIM * DIM];
        float cos_table[N_POS * HEAD_DIM];
        float sin_table[N_POS * HEAD_DIM];
        float norm2_weight[DIM];
        float ffn1_weight[DIM * FFN_DIM];
        float gate_weight[DIM * FFN_DIM];
        float ffn2_weight[FFN_DIM * DIM];
    } blocks[NUM_BLOCKS];

    float trunk_sub[DIM];
    float trunk_div[DIM];
    float trunk_mul[DIM];
    float trunk_beta[DIM];

    float policy_conv1p_weight[96 * POLICY_C];
    float policy_conv1g_weight[96 * POLICY_C];
    float policy_biasg[POLICY_C];
    float policy_linear_pass_weight[3 * POLICY_C * POLICY_OUT];   /* 96 x 4 */
    float policy_linear_g_weight[3 * POLICY_C * POLICY_C];        /* 96 x 32 */
    float policy_bias2[POLICY_C];
    float policy_conv2p_weight[POLICY_C * POLICY_OUT];

    float value_conv1_weight[96 * VALUE_C];
    float value_bias1[VALUE_C];
    float value_linear2_weight[3 * VALUE_C * VALUE_HIDDEN];       /* 96 x 64 */
    float value_linear2_bias[VALUE_HIDDEN];
    float value_linear_valuehead_weight[VALUE_HIDDEN * 3];
    float value_linear_valuehead_bias[3];
    float value_linear_miscvaluehead_weight[VALUE_HIDDEN * 10];
    float value_linear_miscvaluehead_bias[10];
    float value_linear_moremiscvaluehead_weight[VALUE_HIDDEN * 8];
    float value_linear_moremiscvaluehead_bias[8];
    float value_conv_ownership_weight[VALUE_C];
} ModelWeights;


void load_weights(ModelWeights* W, const char* dir) {
    char path[512];
    #define LD(field, count) do { sprintf(path, "%s/" #field ".bin", dir); load_bin_into(path, W->field, count); } while(0)

    LD(conv_spatial_weight, 22 * 96 * 3 * 3);
    LD(linear_global_weight, 96 * 39);

    for (int i = 0; i < NUM_BLOCKS; i++) {
        #define LDB(field, count) do { sprintf(path, "%s/block%d/" #field ".bin", dir, i); load_bin_into(path, W->blocks[i].field, count); } while(0)
        LDB(norm1_weight, DIM);
        LDB(q_weight, DIM * DIM);
        LDB(k_weight, DIM * DIM);
        LDB(v_weight, DIM * DIM);
        LDB(out_weight, DIM * DIM);
        LDB(cos_table, N_POS * HEAD_DIM);
        LDB(sin_table, N_POS * HEAD_DIM);
        LDB(norm2_weight, DIM);
        LDB(ffn1_weight, DIM * FFN_DIM);
        LDB(gate_weight, DIM * FFN_DIM);
        LDB(ffn2_weight, FFN_DIM * DIM);
        #undef LDB
    }

    LD(trunk_sub, DIM);
    LD(trunk_div, DIM);
    LD(trunk_mul, DIM);
    LD(trunk_beta, DIM);

    LD(policy_conv1p_weight, 96 * POLICY_C);
    LD(policy_conv1g_weight, 96 * POLICY_C);
    LD(policy_biasg, POLICY_C);
    LD(policy_linear_pass_weight, 3 * POLICY_C * POLICY_OUT);
    LD(policy_linear_g_weight, 3 * POLICY_C * POLICY_C);
    LD(policy_bias2, POLICY_C);
    LD(policy_conv2p_weight, POLICY_C * POLICY_OUT);

    LD(value_conv1_weight, 96 * VALUE_C);
    LD(value_bias1, VALUE_C);
    LD(value_linear2_weight, 3 * VALUE_C * VALUE_HIDDEN);
    LD(value_linear2_bias, VALUE_HIDDEN);
    LD(value_linear_valuehead_weight, VALUE_HIDDEN * 3);
    LD(value_linear_valuehead_bias, 3);
    LD(value_linear_miscvaluehead_weight, VALUE_HIDDEN * 10);
    LD(value_linear_miscvaluehead_bias, 10);
    LD(value_linear_moremiscvaluehead_weight, VALUE_HIDDEN * 8);
    LD(value_linear_moremiscvaluehead_bias, 8);
    LD(value_conv_ownership_weight, VALUE_C);

    #undef LD
    printf("All weights loaded from %s\n", dir);
}

/* ========== Forward ========== */

void forward(const ModelWeights* W,
             const float* input_spatial,
             const float* input_global,
             float* out_policy,
             float* out_value,
             float* out_miscvalue,
             float* out_moremiscvalue,
             float* out_ownership)
{
    /* Initial embedding */
    float* x = alloc_float(DIM * BS * BS);
    conv3x3(input_spatial, IN_CHAN, x, DIM, W->conv_spatial_weight);

    float g_emb[DIM];
    linear(input_global, 39, g_emb, DIM, W->linear_global_weight, NULL);
    add_broadcast(x, x, DIM, g_emb);

    /* Transformer blocks */
    for (int i = 0; i < NUM_BLOCKS; i++) {
        printf("  Block %d...\n", i);
        transformer_block(x,
            W->blocks[i].q_weight, W->blocks[i].k_weight,
            W->blocks[i].v_weight, W->blocks[i].out_weight,
            W->blocks[i].norm1_weight, W->blocks[i].norm2_weight,
            W->blocks[i].ffn1_weight, W->blocks[i].gate_weight,
            W->blocks[i].ffn2_weight,
            W->blocks[i].cos_table, W->blocks[i].sin_table);
    }

    /* Trunk final norm + activation */
    float* trunk = alloc_float(DIM * BS * BS);
    batchnorm_bias(x, trunk, DIM, W->trunk_sub, W->trunk_div, W->trunk_mul, W->trunk_beta);
    swish_inplace(trunk, DIM * BS * BS);
    free(x);
    x = trunk;

    /* ---- Policy head ---- */
    float* pol_p = alloc_float(POLICY_C * BS * BS);
    conv1x1(x, 96, pol_p, POLICY_C, W->policy_conv1p_weight);

    float* pol_g = alloc_float(POLICY_C * BS * BS);
    conv1x1(x, 96, pol_g, POLICY_C, W->policy_conv1g_weight);
    add_broadcast(pol_g, pol_g, POLICY_C, W->policy_biasg);
    swish_inplace(pol_g, POLICY_C * BS * BS);

    float gpool_feat[3 * POLICY_C];  /* 96 */
    policy_gpool(pol_g, POLICY_C, gpool_feat);

    /* linear_pass: [96] -> [4] */
    float pass_logits[POLICY_OUT];
    linear(gpool_feat, 3 * POLICY_C, pass_logits, POLICY_OUT, W->policy_linear_pass_weight, NULL);

    /* linear_g: [96] -> [32] */
    float g_bias[POLICY_C];
    linear(gpool_feat, 3 * POLICY_C, g_bias, POLICY_C, W->policy_linear_g_weight, NULL);

    add_broadcast(pol_p, pol_p, POLICY_C, g_bias);
    add_broadcast(pol_p, pol_p, POLICY_C, W->policy_bias2);
    swish_inplace(pol_p, POLICY_C * BS * BS);

    float* pol_spatial = alloc_float(POLICY_OUT * BS * BS);
    conv1x1(pol_p, POLICY_C, pol_spatial, POLICY_OUT, W->policy_conv2p_weight);

    /* Concat spatial + pass: [4][400] + [4][1] -> [4][401] */
    for (int c = 0; c < POLICY_OUT; c++) {
        for (int y = 0; y < BS; y++)
            for (int xi = 0; xi < BS; xi++)
                out_policy[c * 401 + y * BS + xi] = pol_spatial[c * BS * BS + y * BS + xi];
        out_policy[c * 401 + 400] = pass_logits[c];
    }

    /* ---- Value head ---- */
    float* val_x = alloc_float(VALUE_C * BS * BS);
    conv1x1(x, 96, val_x, VALUE_C, W->value_conv1_weight);
    add_broadcast(val_x, val_x, VALUE_C, W->value_bias1);
    swish_inplace(val_x, VALUE_C * BS * BS);

    conv1x1(val_x, VALUE_C, out_ownership, 1, W->value_conv_ownership_weight);

    float vpool[3 * VALUE_C];  /* 96 */
    value_gpool(val_x, VALUE_C, vpool);

    float vh[VALUE_HIDDEN];
    linear(vpool, 3 * VALUE_C, vh, VALUE_HIDDEN, W->value_linear2_weight, W->value_linear2_bias);
    swish_inplace(vh, VALUE_HIDDEN);

    linear(vh, VALUE_HIDDEN, out_value, 3, W->value_linear_valuehead_weight, W->value_linear_valuehead_bias);
    linear(vh, VALUE_HIDDEN, out_miscvalue, 10, W->value_linear_miscvaluehead_weight, W->value_linear_miscvaluehead_bias);
    linear(vh, VALUE_HIDDEN, out_moremiscvalue, 8, W->value_linear_moremiscvaluehead_weight, W->value_linear_moremiscvaluehead_bias);

    free(trunk); free(pol_p); free(pol_g); free(pol_spatial); free(val_x);
}

/* ========== Main ========== */

int main(int argc, char** argv) {
    const char* weights_dir = "weights_20x";
    const char* test_dir = "test_data_20x";
    char path[512];

    if (argc >= 2) weights_dir = argv[1];
    if (argc >= 3) test_dir = argv[2];

    printf("=== KataGo freestyle20x C Implementation ===\n\n");

    printf("Loading weights...\n");
    ModelWeights* W = (ModelWeights*)malloc(sizeof(ModelWeights));
    if (!W) { fprintf(stderr, "malloc failed\n"); return 1; }
    load_weights(W, weights_dir);

    printf("Loading test data...\n");
    sprintf(path, "%s/input_spatial.bin", test_dir);
    float* input_spatial = alloc_float(22 * BS * BS);
    load_bin_into(path, input_spatial, 22 * BS * BS);

    sprintf(path, "%s/input_global.bin", test_dir);
    float* input_global = alloc_float(39);
    load_bin_into(path, input_global, 39);

    float out_policy[POLICY_OUT * 401];
    float out_value[3];
    float out_miscvalue[10];
    float out_moremiscvalue[8];
    float out_ownership[BS * BS];

    printf("Running forward pass...\n");
    forward(W, input_spatial, input_global,
            out_policy, out_value, out_miscvalue, out_moremiscvalue, out_ownership);

    printf("\nForward pass complete.\n");

    printf("\nComparing with reference:\n");
    float* ref;

    sprintf(path, "%s/output_policy.bin", test_dir);
    ref = alloc_float(POLICY_OUT * 401);
    load_bin_into(path, ref, POLICY_OUT * 401);
    compare_tensors(out_policy, ref, POLICY_OUT * 401, "policy");
    free(ref);

    sprintf(path, "%s/output_value.bin", test_dir);
    ref = alloc_float(3);
    load_bin_into(path, ref, 3);
    compare_tensors(out_value, ref, 3, "value");
    free(ref);

    sprintf(path, "%s/output_miscvalue.bin", test_dir);
    ref = alloc_float(10);
    load_bin_into(path, ref, 10);
    compare_tensors(out_miscvalue, ref, 10, "miscvalue");
    free(ref);

    sprintf(path, "%s/output_moremiscvalue.bin", test_dir);
    ref = alloc_float(8);
    load_bin_into(path, ref, 8);
    compare_tensors(out_moremiscvalue, ref, 8, "moremiscvalue");
    free(ref);

    sprintf(path, "%s/output_ownership.bin", test_dir);
    ref = alloc_float(BS * BS);
    load_bin_into(path, ref, BS * BS);
    compare_tensors(out_ownership, ref, BS * BS, "ownership");
    free(ref);

    free(input_spatial); free(input_global); free(W);
    printf("\nDone.\n");
    return 0;
}
