/*
 * pbrain-freestyle20x - Gomocup / Piskvork protocol engine
 * using the stripped KataGo freestyle20x network.
 *
 * 实现 Gomocup 协议：START / TURN / BEGIN / BOARD / INFO / END /
 * ABOUT / RESTART / TAKEBACK / RECTSTART / PLAY。
 * 神经网络剩余输入：
 *   空间 5 平面 (onBoard, own, opp, VCF/唯一胜点, 上一步)
 *   全局 7 特征 (hasHistory, 双方 VCF 6 标志)
 * 输出使用 policy ch0 选点；同时保留 value/misc/more 计算。
 *
 * 权重优先从自身可执行文件尾部（embed_weights_20x.py 追加）读取，
 * 其次读取 exe 同目录的 weights_20x_packed.bin。
 */

#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include "freestyle20x.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

/* ====================================================================== */
/* Board state (relative to our side: 1 = own, 2 = opponent)              */
/* ====================================================================== */

#define MAX_BOARD 20
#define MAX_MOVES 400

static int g_nx = 20, g_ny = 20;
static int g_off_x = 0, g_off_y = 0; /* 小棋盘居中到 20x20 神经网络网格的偏移 */
static int g_board[MAX_BOARD][MAX_BOARD]; /* [y][x]: 0 empty, 1 own, 2 opp */
static int g_hx[MAX_MOVES], g_hy[MAX_MOVES], g_hc[MAX_MOVES];
static int g_hn = 0;
static int g_last_opp_x = -1, g_last_opp_y = -1;

static ModelWeights* g_weights = NULL;

static void reset_position(void) {
    memset(g_board, 0, sizeof(g_board));
    g_hn = 0;
    g_last_opp_x = -1;
    g_last_opp_y = -1;
}

static void push_history(int x, int y, int c) {
    if (g_hn < MAX_MOVES) {
        g_hx[g_hn] = x;
        g_hy[g_hn] = y;
        g_hc[g_hn] = c;
        g_hn++;
    }
}

/* 重新计算最近一手对手落子（用于 history 特征） */
static void recompute_last_opp(void) {
    g_last_opp_x = -1;
    g_last_opp_y = -1;
    for (int i = g_hn - 1; i >= 0; i--) {
        if (g_hc[i] == 2) {
            g_last_opp_x = g_hx[i];
            g_last_opp_y = g_hy[i];
            return;
        }
    }
}

/* ====================================================================== */
/* Simple freestyle VCF solver (window based)                             */
/* ====================================================================== */

#define MAX_WINDOWS  1200
#define MAX_CELL_WINS 20
#define MAX_CELLS    (MAX_BOARD * MAX_BOARD)

static int vcf_nx = 20, vcf_ny = 20;
static int vcf_win_cells[MAX_WINDOWS][5];
static int vcf_win_count = 0;
static int vcf_cell_wins[MAX_CELLS][MAX_CELL_WINS];
static int vcf_cell_win_count[MAX_CELLS];
static int vcf_board[MAX_CELLS]; /* 1 = attacker, 2 = defender */
static int vcf_cnt1[MAX_WINDOWS], vcf_cnt2[MAX_WINDOWS];
static int vcf_nodes = 0;
static int vcf_node_limit = 10000;
static int vcf_aborted = 0;

static void build_vcf_windows(int nx, int ny) {
    vcf_nx = nx;
    vcf_ny = ny;
    vcf_win_count = 0;
    memset(vcf_cell_win_count, 0, sizeof(vcf_cell_win_count));

    static const int dirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
    for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++) {
            for (int d = 0; d < 4; d++) {
                int dx = dirs[d][0], dy = dirs[d][1];
                int ex = x + 4 * dx, ey = y + 4 * dy;
                if (ex < 0 || ex >= nx || ey < 0 || ey >= ny) continue;
                int w = vcf_win_count++;
                if (w >= MAX_WINDOWS) {
                    fprintf(stderr, "VCF window overflow\n");
                    exit(1);
                }
                for (int k = 0; k < 5; k++) {
                    int cx = x + k * dx, cy = y + k * dy;
                    int idx = cy * nx + cx;
                    vcf_win_cells[w][k] = idx;
                    int c = vcf_cell_win_count[idx];
                    if (c >= MAX_CELL_WINS) {
                        fprintf(stderr, "VCF cell window overflow\n");
                        exit(1);
                    }
                    vcf_cell_wins[idx][c] = w;
                    vcf_cell_win_count[idx] = c + 1;
                }
            }
        }
    }
}

static void vcf_place(int idx, int val) {
    vcf_board[idx] = val;
    int c = vcf_cell_win_count[idx];
    for (int j = 0; j < c; j++) {
        int w = vcf_cell_wins[idx][j];
        if (val == 1) vcf_cnt1[w]++;
        else vcf_cnt2[w]++;
    }
}

static void vcf_unplace(int idx) {
    int val = vcf_board[idx];
    int c = vcf_cell_win_count[idx];
    for (int j = 0; j < c; j++) {
        int w = vcf_cell_wins[idx][j];
        if (val == 1) vcf_cnt1[w]--;
        else vcf_cnt2[w]--;
    }
    vcf_board[idx] = 0;
}

static int vcf_collect_win_points(int who, int* pts) {
    int n = 0;
    unsigned char seen[MAX_CELLS];
    memset(seen, 0, (size_t)(vcf_nx * vcf_ny));
    for (int w = 0; w < vcf_win_count; w++) {
        if (who == 1) {
            if (vcf_cnt1[w] != 4 || vcf_cnt2[w] != 0) continue;
        } else {
            if (vcf_cnt2[w] != 4 || vcf_cnt1[w] != 0) continue;
        }
        for (int k = 0; k < 5; k++) {
            int idx = vcf_win_cells[w][k];
            if (vcf_board[idx] == 0) {
                if (!seen[idx]) {
                    seen[idx] = 1;
                    pts[n++] = idx;
                }
                break;
            }
        }
    }
    return n;
}

static int vcf_has_five(int who) {
    for (int w = 0; w < vcf_win_count; w++) {
        if (who == 1) {
            if (vcf_cnt1[w] >= 5) return 1;
        } else {
            if (vcf_cnt2[w] >= 5) return 1;
        }
    }
    return 0;
}

static int vcf_collect_four_moves(int* moves) {
    int n = 0;
    unsigned char seen[MAX_CELLS];
    memset(seen, 0, (size_t)(vcf_nx * vcf_ny));
    for (int w = 0; w < vcf_win_count; w++) {
        if (vcf_cnt1[w] != 3 || vcf_cnt2[w] != 0) continue;
        for (int k = 0; k < 5; k++) {
            int idx = vcf_win_cells[w][k];
            if (vcf_board[idx] == 0 && !seen[idx]) {
                seen[idx] = 1;
                moves[n++] = idx;
            }
        }
    }
    return n;
}

/* returns 1 win, -1 lose, 0 unknown/aborted */
static int vcf_search(int* win_idx) {
    vcf_nodes++;
    if (vcf_nodes > vcf_node_limit) {
        vcf_aborted = 1;
        return 0;
    }

    int pts[MAX_CELLS];
    int np = vcf_collect_win_points(1, pts);
    if (np > 0) {
        if (win_idx) *win_idx = pts[0];
        return 1;
    }

    int dpts[MAX_CELLS];
    int nd = vcf_collect_win_points(2, dpts);
    if (nd >= 2) return -1;

    if (nd == 1) {
        /* 必须堵对手唯一的冲四点；若这手不能形成自己的冲四则 VCF 失败 */
        int d = dpts[0];
        vcf_place(d, 1);
        int res = -1;
        if (vcf_has_five(1)) {
            if (win_idx) *win_idx = d;
            res = 1;
        } else {
            int apts[MAX_CELLS];
            int nap = vcf_collect_win_points(1, apts);
            if (nap >= 2) {
                if (win_idx) *win_idx = d;
                res = 1;
            } else if (nap == 1) {
                int w = apts[0];
                vcf_place(w, 2);
                int sub = vcf_search(NULL);
                vcf_unplace(w);
                if (sub == 1) {
                    if (win_idx) *win_idx = d;
                    res = 1;
                } else {
                    res = sub;
                }
            }
        }
        vcf_unplace(d);
        return res;
    }

    /* 对手没有立即取胜点：尝试所有能形成冲四的落点 */
    int cands[MAX_CELLS];
    int nc = vcf_collect_four_moves(cands);
    if (nc == 0) return -1;

    int any_unknown = 0;
    for (int i = 0; i < nc; i++) {
        int c = cands[i];
        vcf_place(c, 1);
        int res = -1;
        if (vcf_has_five(1)) {
            if (win_idx) *win_idx = c;
            res = 1;
        } else {
            int apts[MAX_CELLS];
            int nap = vcf_collect_win_points(1, apts);
            if (nap >= 2) {
                if (win_idx) *win_idx = c;
                res = 1;
            } else if (nap == 1) {
                int w = apts[0];
                vcf_place(w, 2);
                int sub = vcf_search(NULL);
                vcf_unplace(w);
                if (sub == 1) {
                    if (win_idx) *win_idx = c;
                    res = 1;
                } else {
                    res = sub;
                }
            }
        }
        vcf_unplace(c);
        if (res == 1) return 1;
        if (res == 0) any_unknown = 1;
    }
    return any_unknown ? 0 : -1;
}

/* attacker = 1 (own) or 2 (opp); return 1 win, 2 cannot VCF, 3 unknown */
static int vcf_solve(int attacker, int* win_x, int* win_y) {
    if (vcf_win_count == 0) return 2;
    vcf_nodes = 0;
    vcf_aborted = 0;
    memset(vcf_cnt1, 0, sizeof(int) * (size_t)vcf_win_count);
    memset(vcf_cnt2, 0, sizeof(int) * (size_t)vcf_win_count);
    memset(vcf_board, 0, sizeof(int) * (size_t)(vcf_nx * vcf_ny));

    for (int y = 0; y < g_ny; y++) {
        for (int x = 0; x < g_nx; x++) {
            int c = g_board[y][x];
            if (c == 0) continue;
            int v = (c == attacker) ? 1 : 2;
            vcf_board[y * vcf_nx + x] = v;
        }
    }
    for (int w = 0; w < vcf_win_count; w++) {
        for (int k = 0; k < 5; k++) {
            int v = vcf_board[vcf_win_cells[w][k]];
            if (v == 1) vcf_cnt1[w]++;
            else if (v == 2) vcf_cnt2[w]++;
        }
    }

    int idx = -1;
    int res = vcf_search(&idx);
    if (res == 1) {
        *win_x = idx % vcf_nx;
        *win_y = idx / vcf_nx;
        return 1;
    }
    if (res == 0 || vcf_aborted) return 3;
    return 2;
}

/* ====================================================================== */
/* Tactical pre-check (freestyle)                                         */
/* ====================================================================== */

static int makes_five(int pla, int x, int y) {
    static const int dirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
    for (int d = 0; d < 4; d++) {
        int dx = dirs[d][0], dy = dirs[d][1];
        int cnt = 1;
        int cx = x + dx, cy = y + dy;
        while (cx >= 0 && cx < g_nx && cy >= 0 && cy < g_ny && g_board[cy][cx] == pla) {
            cnt++;
            cx += dx;
            cy += dy;
        }
        cx = x - dx;
        cy = y - dy;
        while (cx >= 0 && cx < g_nx && cy >= 0 && cy < g_ny && g_board[cy][cx] == pla) {
            cnt++;
            cx -= dx;
            cy -= dy;
        }
        if (cnt >= 5) return 1;
    }
    return 0;
}

static int makes_open_four(int pla, int x, int y) {
    static const int dirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
    for (int d = 0; d < 4; d++) {
        int dx = dirs[d][0], dy = dirs[d][1];
        int cnt = 1;
        int cx = x + dx, cy = y + dy;
        while (cx >= 0 && cx < g_nx && cy >= 0 && cy < g_ny && g_board[cy][cx] == pla) {
            cnt++;
            cx += dx;
            cy += dy;
        }
        int end1x = cx, end1y = cy;
        cx = x - dx;
        cy = y - dy;
        while (cx >= 0 && cx < g_nx && cy >= 0 && cy < g_ny && g_board[cy][cx] == pla) {
            cnt++;
            cx -= dx;
            cy -= dy;
        }
        int end2x = cx, end2y = cy;
        if (cnt == 4 &&
            end1x >= 0 && end1x < g_nx && end1y >= 0 && end1y < g_ny && g_board[end1y][end1x] == 0 &&
            end2x >= 0 && end2x < g_nx && end2y >= 0 && end2y < g_ny && g_board[end2y][end2x] == 0) {
            return 1;
        }
    }
    return 0;
}

/*
 * 对应原程序 GameLogic::ResultsBeforeNN::init + nneval 的合法点限制。
 * flags[0] = hasHistory(稍后填), flags[1..6] = g7..g12
 * 返回 only_x/only_y (>=0 时表示原引擎会把 policy 限制到该点)
 */
static void scan_before_nn(int* only_x, int* only_y, int* flags) {
    *only_x = -1;
    *only_y = -1;
    for (int i = 0; i < 7; i++) flags[i] = 0;
    if (vcf_win_count == 0) {
        flags[2] = 1; /* g8: cannot vcf */
        flags[5] = 1; /* g11: opp cannot vcf */
        return;
    }

    int opp_has_four = 0;
    int block_x = -1, block_y = -1;
    int has_life_four = 0;
    int life_x = -1, life_y = -1;

    for (int x = 0; x < g_nx; x++) {
        for (int y = 0; y < g_ny; y++) {
            if (g_board[y][x] != 0) continue;
            if (makes_five(1, x, y)) {
                *only_x = x;
                *only_y = y;
                flags[1] = 1; /* g7 */
                return;
            }
            if (makes_five(2, x, y)) {
                opp_has_four = 1;
                block_x = x;
                block_y = y;
            } else if (makes_open_four(1, x, y)) {
                has_life_four = 1;
                life_x = x;
                life_y = y;
            }
        }
    }
    if (opp_has_four) {
        *only_x = block_x;
        *only_y = block_y;
        return;
    }
    if (has_life_four) {
        *only_x = life_x;
        *only_y = life_y;
        flags[1] = 1;
        return;
    }

    int owx = -1, owy = -1;
    int oppres = vcf_solve(2, &owx, &owy);
    int mwx = -1, mwy = -1;
    int myres = vcf_solve(1, &mwx, &mwy);

    if (myres == 1) {
        flags[1] = 1;
        *only_x = mwx;
        *only_y = mwy;
    } else if (myres == 2) flags[2] = 1;
    else flags[3] = 1;

    if (oppres == 1) flags[4] = 1;
    else if (oppres == 2) flags[5] = 1;
    else flags[6] = 1;
}

/* ====================================================================== */
/* Neural net evaluation and move choice                                  */
/* ====================================================================== */

static void fill_features(int only_x, int only_y, const int* flags,
                          float* spatial, float* global) {
    memset(spatial, 0, sizeof(float) * IN_CHAN * N_POS);
    memset(global, 0, sizeof(float) * IN_GLOBAL);

    for (int y = 0; y < g_ny; y++) {
        for (int x = 0; x < g_nx; x++) {
            int idx = (y + g_off_y) * BS + (x + g_off_x);
            spatial[0 * N_POS + idx] = 1.0f; /* onBoard */
            if (g_board[y][x] == 1) spatial[1 * N_POS + idx] = 1.0f; /* own */
            else if (g_board[y][x] == 2) spatial[2 * N_POS + idx] = 1.0f; /* opp */
        }
    }

    if (only_x >= 0 && only_y >= 0 && only_x < g_nx && only_y < g_ny) {
        spatial[3 * N_POS + (only_y + g_off_y) * BS + (only_x + g_off_x)] = 1.0f; /* 原 ch5: VCF/唯一胜点 */
    }

    if (g_last_opp_x >= 0 && g_last_opp_y >= 0) {
        global[0] = 1.0f; /* 原 g1: hasHistory */
        spatial[4 * N_POS + (g_last_opp_y + g_off_y) * BS + (g_last_opp_x + g_off_x)] = 1.0f; /* 原 ch6: 上一步 */
    }

    /* 原 g7..g12 对应精简 global[1..6] */
    for (int i = 1; i <= 6; i++) global[i] = (float)flags[i];
}

static int choose_move(int* ox, int* oy) {
    int only_x, only_y;
    int flags[7];
    scan_before_nn(&only_x, &only_y, flags);

    /* 原引擎在有唯一胜点/必堵点时会把 policy 限制到该点 */
    if (only_x >= 0 && only_y >= 0 && only_x < g_nx && only_y < g_ny &&
        g_board[only_y][only_x] == 0) {
        *ox = only_x;
        *oy = only_y;
        return 1;
    }

    float spatial[IN_CHAN * N_POS];
    float global[IN_GLOBAL];
    fill_features(only_x, only_y, flags, spatial, global);

    float policy[POLICY_OUT * 401];
    float value[3];
    float misc[1];
    float more[1];
    forward(g_weights, spatial, global, policy, value, misc, more);

    float best = -1e30f;
    int bx = -1, by = -1;
    for (int y = 0; y < g_ny; y++) {
        for (int x = 0; x < g_nx; x++) {
            if (g_board[y][x] != 0) continue;
            float v = policy[(y + g_off_y) * BS + (x + g_off_x)];
            if (v > best) {
                best = v;
                bx = x;
                by = y;
            }
        }
    }
    if (bx < 0) {
        /* 棋盘已满：随便选一个非法坐标兜底 */
        *ox = 0;
        *oy = 0;
        return 0;
    }
    *ox = bx;
    *oy = by;
    return 1;
}

static void commit_own_move(int x, int y) {
    if (x >= 0 && x < g_nx && y >= 0 && y < g_ny && g_board[y][x] == 0) {
        g_board[y][x] = 1;
        push_history(x, y, 1);
    }
}

/* ====================================================================== */
/* Weight loading: embedded overlay or external packed blob               */
/* ====================================================================== */

static char g_exe_dir[1024] = ".";

static void init_exe_dir(const char* argv0) {
#ifdef _WIN32
    char path[1024];
    DWORD n = GetModuleFileNameA(NULL, path, sizeof(path));
    if (n > 0 && n < sizeof(path)) {
        char* slash = strrchr(path, '\\');
        if (!slash) slash = strrchr(path, '/');
        if (slash) {
            *slash = 0;
            strncpy(g_exe_dir, path, sizeof(g_exe_dir) - 1);
            g_exe_dir[sizeof(g_exe_dir) - 1] = 0;
        }
    }
#else
    if (argv0) {
        char path[1024];
        strncpy(path, argv0, sizeof(path) - 1);
        path[sizeof(path) - 1] = 0;
        char* slash = strrchr(path, '/');
        if (slash) {
            *slash = 0;
            strncpy(g_exe_dir, path, sizeof(g_exe_dir) - 1);
            g_exe_dir[sizeof(g_exe_dir) - 1] = 0;
        }
    }
#endif
}

static float* try_load_overlay(const char* exe_path) {
    FILE* f = fopen(exe_path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long fsize = ftell(f);
    if (fsize <= 16) { fclose(f); return NULL; }
    if (fseek(f, fsize - 16, SEEK_SET) != 0) { fclose(f); return NULL; }
    unsigned char footer[16];
    if (fread(footer, 1, 16, f) != 16) { fclose(f); return NULL; }
    if (memcmp(footer + 8, "KG20WTP1", 8) != 0) { fclose(f); return NULL; }
    unsigned long long sz = 0;
    for (int i = 0; i < 8; i++) sz |= ((unsigned long long)footer[i]) << (8 * i);
    const unsigned long long need = (unsigned long long)MODEL_WEIGHT_FLOATS * sizeof(float);
    if (sz != need || (long)(sz + 16) > fsize) { fclose(f); return NULL; }
    long offset = fsize - 16 - (long)sz;
    if (fseek(f, offset, SEEK_SET) != 0) { fclose(f); return NULL; }
    float* data = (float*)malloc((size_t)sz);
    if (!data) { fclose(f); return NULL; }
    if (fread(data, 1, (size_t)sz, f) != (size_t)sz) {
        free(data);
        fclose(f);
        return NULL;
    }
    fclose(f);
    return data;
}

static float* try_load_external(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz != (long)(MODEL_WEIGHT_FLOATS * sizeof(float))) { fclose(f); return NULL; }
    float* data = (float*)malloc((size_t)sz);
    if (!data) { fclose(f); return NULL; }
    if (fread(data, 1, (size_t)sz, f) != (size_t)sz) {
        free(data);
        fclose(f);
        return NULL;
    }
    fclose(f);
    return data;
}

static void load_model_weights(const char* argv0) {
    init_exe_dir(argv0);
    float* blob = NULL;

#ifdef _WIN32
    char exe_path[1024];
    if (GetModuleFileNameA(NULL, exe_path, sizeof(exe_path)) > 0) {
        blob = try_load_overlay(exe_path);
    }
#else
    if (argv0) blob = try_load_overlay(argv0);
#endif
    if (!blob) {
        char path[1200];
        sprintf(path, "%s/weights_20x_packed.bin", g_exe_dir);
        blob = try_load_external(path);
        if (!blob) {
            blob = try_load_external("weights_20x_packed.bin");
        }
    }
    if (!blob) {
        fprintf(stderr, "Could not find embedded weights or weights_20x_packed.bin\n");
        exit(1);
    }
    g_weights = (ModelWeights*)malloc(sizeof(ModelWeights));
    if (!g_weights) {
        fprintf(stderr, "malloc failed for ModelWeights\n");
        exit(1);
    }
    load_weights_from_mem(g_weights, blob, MODEL_WEIGHT_FLOATS);
    free(blob);
}

/* ====================================================================== */
/* Gomocup / Piskvork protocol                                            */
/* ====================================================================== */

static int read_line(char* buf, int n) {
    if (!fgets(buf, n, stdin)) return 0;
    size_t l = strlen(buf);
    while (l > 0 && (buf[l - 1] == '\n' || buf[l - 1] == '\r')) buf[--l] = 0;
    return 1;
}

static char* trim_ws(char* s) {
    while (*s && isspace((unsigned char)*s)) s++;
    size_t l = strlen(s);
    while (l > 0 && isspace((unsigned char)s[l - 1])) s[--l] = 0;
    return s;
}

static void replace_seps(char* s) {
    for (; *s; s++) {
        if (*s == ',' || *s == ':') *s = ' ';
    }
}

static void send_move(int x, int y) {
    printf("%d,%d\n", x, y);
    fflush(stdout);
}

static void reply_ok(void) {
    printf("OK\n");
    fflush(stdout);
}

static void reply_error(const char* msg) {
    printf("ERROR %s\n", msg);
    fflush(stdout);
}

static int generate_and_play(void) {
    int x, y;
    int ok = choose_move(&x, &y);
    if (ok) {
        commit_own_move(x, y);
        send_move(x, y);
    } else {
        send_move(x, y);
    }
    return 1;
}

static int handle_start(const char* args, int rectangular) {
    int w = 0, h = 0;
    char tmp[128];
    strncpy(tmp, args, sizeof(tmp) - 1);
    tmp[sizeof(tmp) - 1] = 0;
    replace_seps(tmp);
    int n = sscanf(tmp, "%d %d", &w, &h);
    if (n <= 0) return 0;
    if (n == 1) h = w;
    if (rectangular && n < 2) return 0;
    if (w < 2 || h < 2 || w > MAX_BOARD || h > MAX_BOARD) return 0;
    g_nx = w;
    g_ny = h;
    g_off_x = (BS - w) / 2;
    g_off_y = (BS - h) / 2;
    reset_position();
    build_vcf_windows(g_nx, g_ny);
    return 1;
}

static void handle_board(void) {
    reset_position();
    char line[1024];
    int last_x = -1, last_y = -1, last_c = 0;
    while (read_line(line, sizeof(line))) {
        char* s = trim_ws(line);
        if (s[0] == 0) continue;
        if (strcmp(s, "DONE") == 0) break;
        replace_seps(s);
        int x, y, c;
        if (sscanf(s, "%d %d %d", &x, &y, &c) == 3) {
            if (x >= 0 && x < g_nx && y >= 0 && y < g_ny) {
                if (c == 1 || c == 2) {
                    g_board[y][x] = c;
                    push_history(x, y, c);
                    last_x = x; last_y = y; last_c = c;
                }
                /* c == 3: continuous game / forbidden marking, ignore */
            }
        }
    }
    (void)last_x; (void)last_y; (void)last_c;
    recompute_last_opp();
}

static void handle_takeback(int x, int y) {
    for (int i = g_hn - 1; i >= 0; i--) {
        if (g_hx[i] == x && g_hy[i] == y) {
            int c = g_hc[i];
            if (x >= 0 && x < g_nx && y >= 0 && y < g_ny && g_board[y][x] == c)
                g_board[y][x] = 0;
            for (int j = i; j < g_hn - 1; j++) {
                g_hx[j] = g_hx[j + 1];
                g_hy[j] = g_hy[j + 1];
                g_hc[j] = g_hc[j + 1];
            }
            g_hn--;
            recompute_last_opp();
            reply_ok();
            return;
        }
    }
    reply_error("stone not found");
}

int main(int argc, char** argv) {
    (void)argc;
    load_model_weights(argc > 0 ? argv[0] : NULL);
    build_vcf_windows(g_nx, g_ny);
    reset_position();

    char line[2048];
    while (read_line(line, sizeof(line))) {
        char* s = trim_ws(line);
        if (s[0] == 0) continue;

        /* 提取命令名并转大写 */
        char cmd[64];
        int ci = 0;
        char* p = s;
        while (*p && !isspace((unsigned char)*p) && ci < (int)sizeof(cmd) - 1) {
            cmd[ci++] = (char)toupper((unsigned char)*p);
            p++;
        }
        cmd[ci] = 0;
        while (*p && isspace((unsigned char)*p)) p++;
        char* args = p;

        if (strcmp(cmd, "END") == 0) {
            break;
        } else if (strcmp(cmd, "INFO") == 0) {
            /* 忽略 INFO；单次前向很快，不需要按时间裁剪 */
            continue;
        } else if (strcmp(cmd, "START") == 0) {
            if (handle_start(args, 0)) reply_ok();
            else reply_error("unsupported board size");
        } else if (strcmp(cmd, "RECTSTART") == 0) {
            if (handle_start(args, 1)) reply_ok();
            else reply_error("unsupported board size");
        } else if (strcmp(cmd, "RESTART") == 0) {
            reset_position();
            reply_ok();
        } else if (strcmp(cmd, "BEGIN") == 0) {
            generate_and_play();
        } else if (strcmp(cmd, "TURN") == 0) {
            char tmp[128];
            strncpy(tmp, args, sizeof(tmp) - 1);
            tmp[sizeof(tmp) - 1] = 0;
            replace_seps(tmp);
            int x, y;
            if (sscanf(tmp, "%d %d", &x, &y) != 2 ||
                x < 0 || x >= g_nx || y < 0 || y >= g_ny || g_board[y][x] != 0) {
                reply_error("illegal move");
            } else {
                g_board[y][x] = 2;
                push_history(x, y, 2);
                g_last_opp_x = x;
                g_last_opp_y = y;
                generate_and_play();
            }
        } else if (strcmp(cmd, "BOARD") == 0) {
            handle_board();
            generate_and_play();
        } else if (strcmp(cmd, "TAKEBACK") == 0) {
            char tmp[128];
            strncpy(tmp, args, sizeof(tmp) - 1);
            tmp[sizeof(tmp) - 1] = 0;
            replace_seps(tmp);
            int x, y;
            if (sscanf(tmp, "%d %d", &x, &y) == 2) handle_takeback(x, y);
            else reply_error("bad coordinates");
        } else if (strcmp(cmd, "PLAY") == 0) {
            char tmp[128];
            strncpy(tmp, args, sizeof(tmp) - 1);
            tmp[sizeof(tmp) - 1] = 0;
            replace_seps(tmp);
            int x, y;
            if (sscanf(tmp, "%d %d", &x, &y) == 2 &&
                x >= 0 && x < g_nx && y >= 0 && y < g_ny && g_board[y][x] == 0) {
                g_board[y][x] = 1;
                push_history(x, y, 1);
                send_move(x, y);
            } else {
                reply_error("illegal move");
            }
        } else if (strcmp(cmd, "ABOUT") == 0) {
            printf("name=\"pbrain-katagomoku-freestyle20\", version=\"1.0\", "
                   "author=\"stripped KataGomo20x\", country=\"China\"\n");
            fflush(stdout);
        } else {
            printf("UNKNOWN\n");
            fflush(stdout);
        }
    }

    if (g_weights) free(g_weights);
    return 0;
}
