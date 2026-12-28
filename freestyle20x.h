/*
 * KataGo freestyle20x stripped network - shared definitions
 * 11 blocks, 96 channels, head_dim=32, board 20x20
 *
 * 精简后输入：spatial [5][20][20] (onBoard, own, opp, VCF/only point, last move)
 *             global  [7]        (hasHistory, 6 个 VCF 标志)
 * 精简后输出：policy [1][401], value [3], misc [1] (varTimeLeft),
 *             moremisc [1] (shorttermWinlossError)
 *             ownership 输出已删除
 */
#ifndef FREESTYLE20X_H
#define FREESTYLE20X_H

#define BS          20          /* neural board size */
#define N_POS       (BS*BS)    /* 400 */
#define PAD_SIZE    (BS+2)     /* 22 for padded input */
#define IN_CHAN     5
#define IN_GLOBAL   7
#define DIM         96
#define NUM_HEADS   3
#define HEAD_DIM    32         /* DIM / NUM_HEADS */
#define FFN_DIM     256
#define NUM_BLOCKS  11
#define POLICY_C    32
#define POLICY_OUT  1
#define VALUE_C     32
#define VALUE_HIDDEN 64

/* packed weights float count, must match export_weights_20x.py */
#define MODEL_WEIGHT_FLOATS 1268645

typedef struct {
    float conv_spatial_weight[IN_CHAN * DIM * 3 * 3];
    float linear_global_weight[DIM * IN_GLOBAL];

    struct {
        float norm1_weight[DIM];
        float q_weight[DIM * DIM];
        float k_weight[DIM * DIM];
        float v_weight[DIM * DIM];
        float out_weight[DIM * DIM];
        float norm2_weight[DIM];
        float ffn1_weight[DIM * FFN_DIM];
        float gate_weight[DIM * FFN_DIM];
        float ffn2_weight[FFN_DIM * DIM];
    } blocks[NUM_BLOCKS];

    /* RoPE 表在所有 block 中共享 */
    float rope_cos_table[N_POS * HEAD_DIM];
    float rope_sin_table[N_POS * HEAD_DIM];

    float trunk_sub[DIM];
    float trunk_div[DIM];
    float trunk_mul[DIM];
    float trunk_beta[DIM];

    float policy_conv1p_weight[96 * POLICY_C];
    float policy_conv1g_weight[96 * POLICY_C];
    float policy_biasg[POLICY_C];
    float policy_linear_pass_weight[96 * POLICY_OUT];
    float policy_linear_g_weight[96 * POLICY_C];
    float policy_bias2[POLICY_C];
    float policy_conv2p_weight[POLICY_C * POLICY_OUT];

    float value_conv1_weight[96 * VALUE_C];
    float value_bias1[VALUE_C];
    float value_linear2_weight[96 * VALUE_HIDDEN];
    float value_linear2_bias[VALUE_HIDDEN];
    float value_linear_valuehead_weight[VALUE_HIDDEN * 3];
    float value_linear_valuehead_bias[3];
    float value_linear_miscvaluehead_weight[VALUE_HIDDEN * 1];
    float value_linear_miscvaluehead_bias[1];
    float value_linear_moremiscvaluehead_weight[VALUE_HIDDEN * 1];
    float value_linear_moremiscvaluehead_bias[1];
} ModelWeights;

float* alloc_float(int count);
float sigmoid_f(float x);
void load_weights_dir(ModelWeights* W, const char* dir);
void load_weights_from_mem(ModelWeights* W, const float* data, int count);

void forward(const ModelWeights* W,
             const float* input_spatial,   /* [IN_CHAN][BS][BS] */
             const float* input_global,    /* [IN_GLOBAL] */
             float* out_policy,            /* [POLICY_OUT * 401] */
             float* out_value,             /* [3] */
             float* out_miscvalue,         /* [1] */
             float* out_moremiscvalue);    /* [1] */

#endif
