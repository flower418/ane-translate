// 本地翻译引擎：7B 在神经引擎(ANE)上验证，1.8B 在 GPU 上打草稿，两边异步，按文字对齐
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <arm_neon.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <cmath>
#include "llama.h"
#include "httplib.h"
#include "nlohmann/json.hpp"
using json = nlohmann::json; using std::string; using std::vector; typedef __fp16 f16;
#ifndef NC
#define NC 32
#endif
static const int N = NC, C = 1024, D = 4096, V = 128167, MAXS = 16, EOS = 127960, AHEAD = 16, IDLE_ = 600;
static string DIR; static bool VERB; static int IDLE = getenv("IDLE") ? atoi(getenv("IDLE")) : IDLE_; static int RB = getenv("RB") ? atoi(getenv("RB")) : 15; static double RF = getenv("RF") ? atof(getenv("RF")) : 0.25;
static double now() { return llama_time_us() / 1e6; }

struct Arr { CVPixelBufferRef pb; MLMultiArray * a; size_t bpr;
    void init(int d1, int d2, int d3) {
        NSDictionary * at = @{(id) kCVPixelBufferIOSurfacePropertiesKey: @{}};
        if (CVPixelBufferCreate(nil, d3, d1 * d2, kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef) at, &pb)) abort();
        a = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:@[@1, @(d1), @(d2), @(d3)]]; bpr = CVPixelBufferGetBytesPerRow(pb);
        lock(); memset(CVPixelBufferGetBaseAddress(pb), 0, bpr * d1 * d2); unlock(); }
    void lock() { CVPixelBufferLockBaseAddress(pb, 0); } void unlock() { CVPixelBufferUnlockBaseAddress(pb, 0); }
    f16 * row(size_t r) { return (f16 *) ((char *) CVPixelBufferGetBaseAddress(pb) + r * bpr); } };

struct Ane {
    MLModel * m[8], * head; Arr x[9], c, s, mask, kv[8][8], nk[8][8], lg[8]; MLDictionaryFeatureProvider * in[8], * hin; MLPredictionOptions * op[8], * hop; const f16 * emb; NSData * ed;
    MLModel * load(NSString * n) { MLModelConfiguration * g = [MLModelConfiguration new]; g.computeUnits = MLComputeUnitsCPUAndNeuralEngine; NSError * e = nil;
        MLModel * r = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithFormat:@"%s/ane/%@_%d_1024.mlmodelc", DIR.c_str(), n, N]] configuration:g error:&e]; if (!r) { NSLog(@"%@", e); exit(1); } return r; }
    void init() { @autoreleasepool {
        ed = [NSData dataWithContentsOfFile:[NSString stringWithFormat:@"%s/ane/embed.f16", DIR.c_str()] options:NSDataReadingMappedAlways error:nil]; emb = (const f16 *) ed.bytes;
        for (auto & a : x) a.init(D, 1, N); c.init(1, N, 64); s.init(1, N, 64); mask.init(1, N, C + N);
        for (int j = 0; j < 8; j++) { NSMutableDictionary * i = [@{@"x": x[j].a, @"c": c.a, @"s": s.a, @"m": mask.a} mutableCopy], * o = [@{@"y": x[j + 1].a} mutableCopy];
            for (int q = 0; q < 8; q++) { kv[j][q].init(8, C, 128); nk[j][q].init(8, N, 128); i[[NSString stringWithFormat:@"kv%d", q]] = kv[j][q].a; o[[NSString stringWithFormat:@"nkv%d", q]] = nk[j][q].a; }
            in[j] = [[MLDictionaryFeatureProvider alloc] initWithDictionary:i error:nil]; op[j] = [MLPredictionOptions new]; op[j].outputBackings = o; }
        NSMutableDictionary * o = [NSMutableDictionary new]; for (int q = 0; q < 8; q++) { lg[q].init(16024, 1, N); o[[NSString stringWithFormat:@"l%d", q]] = lg[q].a; }
        hin = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x[8].a} error:nil]; hop = [MLPredictionOptions new]; hop.outputBackings = o; loadm(); } }
    void loadm() { @autoreleasepool { for (int j = 0; j < 8; j++) m[j] = load([NSString stringWithFormat:@"%d", j]); head = load(@"head"); } }
    void unload() { for (auto & a : m) a = nil; head = nil; }
    void run(MLModel * k, id<MLFeatureProvider> i, MLPredictionOptions * o) { NSError * e = nil; if (![k predictionFromFeatures:i options:o error:&e]) { NSLog(@"%@", e); exit(1); } }
};
struct Col { int tok, pos, cell; const vector<int> * past; int s, k; };   // k: 段内序号

struct Vocab { const llama_vocab * v;
    vector<int> tok(const string & t, bool sp = false) const { vector<int> r(t.size() + 8); int n = llama_tokenize(v, t.data(), t.size(), r.data(), r.size(), false, sp); r.resize(std::max(n, 0)); return r; }
    string piece(int t) const { char b[256]; int n = llama_token_to_piece(v, t, b, 256, 0, false); return string(b, std::max(n, 0)); } };
static size_t whole(const string & s, size_t from = 0) { size_t n = s.size(), i = n; int k = 0;   // 去掉结尾不完整的 UTF-8
    while (i > from && k < 4) { unsigned char c = s[i - 1]; i--; k++; if ((c & 0xC0) == 0x80) continue; int L = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2; return L <= k ? n : i; } return n; }

struct Stream { vector<int> toks, cells, p18, dt; vector<string> dp; size_t np = 0, dkv = 0; int prompt = 0, reserve = 0, slot = -1; bool deos = false, done = false, cancel = false; string txt; size_t sent = 0; std::mt19937 rng{1}; double t0 = now(); };
typedef std::shared_ptr<Stream> SP;
static std::mutex mu; static std::condition_variable cvV, cvD, cvO; static vector<SP> act; static std::deque<SP> wait_; static vector<int> freec; static int resv = 0; static bool awake = true; static double last = 0; static bool slots[MAXS];
static Ane ane; static Vocab v7, v18; static llama_model * dm; static llama_context * dc; static vector<int> pre7, pre18, prec; static std::mutex gpu; static string PRE = "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n";
static std::atomic<long> st_r{0}, st_t{0}, st_c{0}; static double st_v = 0;

static bool starts(const string & a, const string & b) { return a.size() >= b.size() && !memcmp(a.data(), b.data(), b.size()); }
static string joined(const Stream & s) { string r; for (auto & p : s.dp) r += p; return r; }

static void forward(vector<Col> & B, bool need) { @autoreleasepool {
    static bool tab = false; static double inv[64]; if (!tab) { double b = 10000.0 * pow(1000.0, 128.0 / 126); for (int i = 0; i < 64; i++) inv[i] = pow(b, -i / 64.0); tab = true; }
    double T0 = now(); ane.x[0].lock(); ane.c.lock(); ane.s.lock(); ane.mask.lock();
    for (int d = 0; d < D; d++) { f16 * r = ane.x[0].row(d); for (size_t j = 0; j < B.size(); j++) r[j] = ane.emb[(size_t) B[j].tok * D + d]; }
    for (int j = 0; j < N; j++) { f16 * m = ane.mask.row(j); for (int i = 0; i < C + N; i++) m[i] = -1e4f; m[C + j] = 0; if (j >= (int) B.size()) continue;
        for (int i = 0; i < 64; i++) { double a = fmod(B[j].pos * inv[i], 2 * M_PI); ane.c.row(j)[i] = cos(a); ane.s.row(j)[i] = sin(a); }
        for (int q : *B[j].past) m[q] = 0; for (int i = 0; i < j; i++) if (B[i].s == B[j].s) m[C + i] = 0; }
    ane.x[0].unlock(); ane.c.unlock(); ane.s.unlock(); ane.mask.unlock();
    double T1 = now(); for (int j = 0; j < 8; j++) ane.run(ane.m[j], ane.in[j], ane.op[j]); double T2 = now();
    if (need) ane.run(ane.head, ane.hin, ane.hop); if (VERB) fprintf(stderr, "  准备%.1f 层%.1f 头%.1f", (T1 - T0) * 1e3, (T2 - T1) * 1e3, (now() - T2) * 1e3); } }
static void keep(const vector<std::pair<int, int>> & w) {   // (列, 缓存格)
    for (int j = 0; j < 8; j++) for (int q = 0; q < 8; q++) { auto & a = ane.kv[j][q], & b = ane.nk[j][q]; a.lock(); b.lock(); for (int h = 0; h < 8; h++) for (auto & p : w) memcpy(a.row(h * C + p.second), b.row(h * N + p.first), 256); a.unlock(); b.unlock(); } }
static vector<vector<std::pair<int, float>>> cands(int nc) {   // 每列只留接近最大值的候选；8 段输出并行扫
    typedef vector<vector<std::pair<int, float>>> R; vector<R> part(8); f16 (*mx)[N] = new f16[8][N]; int w = (nc + 7) / 8 * 8; f16 * th = new f16[N]; R * pp = part.data();
    dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t q) { for (int j = 0; j < N; j++) mx[q][j] = -1e4f; ane.lg[q].lock(); int e = std::min(16024, V - (int) q * 16024); for (int i = 0; i < e; i++) { f16 * p = ane.lg[q].row(i); for (int j = 0; j < w; j += 8) vst1q_f16(mx[q] + j, vmaxq_f16(vld1q_f16(mx[q] + j), vld1q_f16(p + j))); } });
    for (int j = 0; j < N; j++) { f16 m = mx[0][j]; for (int q = 1; q < 8; q++) m = std::max(m, mx[q][j]); th[j] = m - 8 - 0.05f * fabsf((float) m); }
    dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t q) { pp[q].resize(N); int e = std::min(16024, V - (int) q * 16024); for (int j = 0; j < w; j += 8) { bool any = false; for (int k = j; k < j + 8; k++) any |= mx[q][k] >= th[k]; if (!any) continue; for (int i = 0; i < e; i++) { f16 * p = ane.lg[q].row(i); if (vmaxvq_u16(vcgeq_f16(vld1q_f16(p + j), vld1q_f16(th + j)))) for (int k = j; k < j + 8; k++) if (p[k] >= th[k]) pp[q][k].push_back({(int) q * 16024 + i, p[k]}); } } ane.lg[q].unlock(); });
    R r(N); for (int j = 0; j < nc; j++) for (int q = 0; q < 8; q++) r[j].insert(r[j].end(), pp[q][j].begin(), pp[q][j].end()); delete[] mx; delete[] th; return r; }
static int sample(Stream & s, vector<std::pair<int, float>> & c) {   // 与原服务同参数：重复惩罚 1.05/64, top_k 20, top_p 0.6, 温度 0.7
    size_t b = s.toks.size() > 64 ? s.toks.size() - 64 : 0; for (auto & p : c) if (std::find(s.toks.begin() + b, s.toks.end(), p.first) != s.toks.end()) p.second = p.second > 0 ? p.second / 1.05f : p.second * 1.05f;
    std::sort(c.begin(), c.end(), [](auto & a, auto & b) { return a.second > b.second; }); if (c.size() > 20) c.resize(20);
    double z = 0; vector<double> e, w; for (auto & p : c) { e.push_back(exp(p.second - c[0].second)); z += e.back(); }
    double u = 0; for (auto & a : e) { w.push_back(pow(a, 1 / 0.7)); u += a / z; if (u >= 0.6) break; }
    double t = 0; for (double a : w) t += a; double r = std::uniform_real_distribution<double>(0, t)(s.rng); for (size_t i = 0; i < w.size(); i++) if ((r -= w[i]) <= 0) return c[i].first; return c[0].first; }

static void finish(SP s) { s->done = true; for (size_t i = 0; i < s->cells.size(); i++) if (std::find(prec.begin(), prec.end(), s->cells[i]) == prec.end()) freec.push_back(s->cells[i]); s->cells.clear(); resv -= s->reserve; slots[s->slot] = false; act.erase(std::find(act.begin(), act.end(), s)); cvO.notify_all(); }
static void admit() { for (size_t i = wait_.size(); i--;) if (wait_[i]->cancel) { wait_[i]->done = true; wait_.erase(wait_.begin() + i); } while (!wait_.empty() && act.size() < MAXS && (act.empty() || resv + wait_.front()->reserve <= C - (int) prec.size())) { SP s = wait_.front(); wait_.pop_front(); int k = 0; while (slots[k]) k++; slots[k] = true; s->slot = k; resv += s->reserve; act.push_back(s);
        if (s->toks.size() > pre7.size() && std::equal(pre7.begin(), pre7.end(), s->toks.begin())) { s->cells = prec; s->np = pre7.size(); } } }

static void verifier() {
    for (;;) {
        vector<Col> B; vector<SP> who; vector<vector<int>> dr; vector<vector<int>> past;
        { std::unique_lock<std::mutex> l(mu); double w0 = now();
            for (;;) { for (size_t i = act.size(); i--;) if (act[i]->cancel) finish(act[i]); admit();
                if (act.empty()) { cvV.wait(l); w0 = now(); continue; }
                if (!awake) { ane.loadm(); awake = true; }
                int ready = 0; for (auto & s : act) { string j = joined(*s); int a = starts(j, s->txt) ? (int) (j.size() - s->txt.size()) : 0; ready += s->toks.size() - s->np > 1 || s->deos || a >= RB; }
                if (ready >= RF * act.size() || now() - w0 > 0.12) break; cvV.wait_for(l, std::chrono::milliseconds(4)); }
            last = now(); who = act; dr.resize(who.size()); int left = N;
            for (size_t i = 0; i < who.size(); i++) { Stream & s = *who[i]; if (s.toks.size() - s.np != 1) continue; string j = joined(s); left--;
                if (starts(j, s.txt)) { string a = j.substr(s.txt.size()); size_t n = whole(a); dr[i] = v7.tok(a.substr(0, n)); if (s.deos && n == a.size()) dr[i].push_back(EOS); if (dr[i].size() > 10) dr[i].resize(10); } }
            int pr = 0; for (auto & s : who) if (s->toks.size() - s->np > 1) pr += s->toks.size() - s->np; int res = std::min(pr, N / 2);
            for (;;) { int t = 0, b = 0; for (size_t i = 0; i < dr.size(); i++) { t += dr[i].size(); if (dr[i].size() > dr[b].size()) b = i; } if (t <= left - res || dr[b].empty()) break; dr[b].pop_back(); }
            past.resize(who.size()); for (size_t i = 0; i < who.size(); i++) past[i] = who[i]->cells;
            for (int pass = 0; pass < 2; pass++) for (size_t i = 0; i < who.size(); i++) { Stream & s = *who[i]; size_t n = s.toks.size() - s.np; if ((n > 1) != pass) continue;
                    vector<int> t(s.toks.begin() + s.np, s.toks.end()); t.insert(t.end(), dr[i].begin(), dr[i].end());
                    for (size_t k = 0; k < t.size() && (int) B.size() < N && !freec.empty(); k++) { int c = freec.back(); freec.pop_back(); B.push_back({t[k], (int) (s.np + k), c, &past[i], (int) i, (int) k}); } } }
        if (B.empty()) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
        bool need = false; for (auto & b : B) need |= who[b.s]->np + b.k + 1 >= who[b.s]->toks.size();
        double t0 = now(); forward(B, need); vector<vector<std::pair<int, float>>> cs; double T3 = now(); if (need) cs = cands(B.size()); double T4 = now();
        std::lock_guard<std::mutex> l(mu); vector<std::pair<int, int>> w; vector<bool> stop(who.size()); vector<size_t> base; for (auto & s : who) base.push_back(s->toks.size());
        for (size_t j = 0; j < B.size(); j++) { Col & b = B[j]; Stream & s = *who[b.s]; if (stop[b.s]) { freec.push_back(b.cell); continue; }
            w.push_back({(int) j, b.cell}); s.cells.push_back(b.cell); s.np++; if (s.np < base[b.s]) continue;
            int t = sample(s, cs[j]); st_t++; int gen = (int) s.toks.size() - s.prompt; if (t == EOS || gen > 3 * s.prompt + 200 || s.toks.size() + 1 >= (size_t) C - prec.size()) { stop[b.s] = true; s.done = true; continue; }
            s.toks.push_back(t); s.txt += v7.piece(t); size_t di = s.np - base[b.s]; if (!(j + 1 < B.size() && B[j + 1].s == b.s && di < dr[b.s].size() && dr[b.s][di] == t)) stop[b.s] = true; }
        double T5 = now(); keep(w); if (VERB) fprintf(stderr, " 选词%.1f 等锁采样%.1f 存KV%.1f ", (T4 - T3) * 1e3, (T5 - T4) * 1e3, (now() - T5) * 1e3); for (auto & s : who) if (s->done) finish(s); st_r++; st_c += B.size(); st_v += now() - t0; cvO.notify_all(); cvD.notify_all();
        if (VERB) fprintf(stderr, "步 %.0fms 路%zu 列%zu 确认%zu\n", (now() - t0) * 1e3, who.size(), B.size(), w.size());
    } }

static void drafter() { llama_batch b = llama_batch_init(1024, 0, 1); auto mem = llama_get_memory(dc); auto add = [&](int t, int p, int q, bool l) { int i = b.n_tokens++; b.token[i] = t; b.pos[i] = p; b.n_seq_id[i] = 1; b.seq_id[i][0] = q; b.logits[i] = l; };
    int nv = llama_vocab_n_tokens(v18.v); b.n_tokens = 0; for (size_t i = 0; i < pre18.size(); i++) add(pre18[i], i, MAXS, false); llama_decode(dc, b); vector<SP> own(MAXS);
    for (;;) { vector<std::pair<SP, int>> g; b.n_tokens = 0;
        { std::unique_lock<std::mutex> l(mu);
            for (;;) { for (auto & s : act) { if (s->done) continue; if (own[s->slot] != s) { own[s->slot] = s; llama_memory_seq_rm(mem, s->slot, -1, -1); s->dkv = 0; if (starts(string((char *) s->p18.data(), s->p18.size() * 4), string((char *) pre18.data(), pre18.size() * 4))) { llama_memory_seq_cp(mem, MAXS, s->slot, -1, -1); s->dkv = pre18.size(); } }
                    string j = joined(*s); if (!starts(j, s->txt)) { size_t k = 0, n = 0; while (k < s->dp.size() && starts(s->txt.substr(n), s->dp[k])) n += s->dp[k++].size(); s->dt.resize(k); s->dp.resize(k); for (int t : v18.tok(s->txt.substr(n))) { s->dt.push_back(t); s->dp.push_back(v18.piece(t)); } s->deos = false; j = joined(*s); }
                    size_t n = 0, k = 0; while (k < s->dp.size() && n < s->txt.size()) n += s->dp[k++].size(); if (s->deos || s->dp.size() - k >= AHEAD) continue;
                    size_t T = s->p18.size() + s->dt.size(); s->dkv = std::min(s->dkv, T - 1); if (b.n_tokens + T - s->dkv > 1024) continue; llama_memory_seq_rm(mem, s->slot, s->dkv, -1);
                    for (size_t i = s->dkv; i < T; i++) add(i < s->p18.size() ? s->p18[i] : s->dt[i - s->p18.size()], i, s->slot, i + 1 == T); s->dkv = T; g.push_back({s, b.n_tokens - 1}); }
                if (!g.empty()) break; cvD.wait(l); } }
        if (llama_decode(dc, b)) { fprintf(stderr, "draft decode failed\n"); exit(1); } vector<int> r; for (auto & p : g) { float * z = llama_get_logits_ith(dc, p.second); r.push_back((int) (std::max_element(z, z + nv) - z)); }
        { std::lock_guard<std::mutex> l(mu); for (size_t i = 0; i < g.size(); i++) { Stream & s = *g[i].first; if (llama_vocab_is_eog(v18.v, r[i])) s.deos = true; else { s.dt.push_back(r[i]); s.dp.push_back(v18.piece(r[i])); } } } cvV.notify_all(); } }

int main(int ac, char ** av) { DIR = av[1]; int port = atoi(av[2]); VERB = getenv("VERB"); setvbuf(stderr, 0, _IOLBF, 0); llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, 0); llama_backend_init(); double t0 = now();
    auto mp = llama_model_default_params(); mp.vocab_only = true; v7.v = llama_model_get_vocab(llama_model_load_from_file((DIR + "/ane/vocab.gguf").c_str(), mp));
    mp = llama_model_default_params(); mp.n_gpu_layers = 99; dm = llama_model_load_from_file((DIR + "/ane/draft.gguf").c_str(), mp); v18.v = llama_model_get_vocab(dm); auto cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = 1024; cp.n_ubatch = 512; cp.n_seq_max = MAXS + 1; cp.kv_unified = true; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; dc = llama_init_from_model(dm, cp);
    pre7 = v7.tok("<|startoftext|>", true); for (int t : v7.tok(PRE)) pre7.push_back(t); pre18 = v18.tok("<｜hy_begin▁of▁sentence｜><｜hy_User｜>", true); for (int t : v18.tok(PRE)) pre18.push_back(t);
    ane.init(); for (int i = C - 1; i >= 0; i--) freec.push_back(i); { vector<Col> B; vector<int> none; vector<std::pair<int, int>> w; for (size_t i = 0; i < pre7.size(); i++) { int c = freec.back(); freec.pop_back(); prec.push_back(c); B.push_back({pre7[i], (int) i, c, &none, 0, (int) i}); w.push_back({(int) i, c}); } forward(B, false); keep(w); }
    fprintf(stderr, "就绪 %.1fs\n", now() - t0); last = now(); std::thread(verifier).detach(); std::thread(drafter).detach();
    httplib::Server sv; sv.new_task_queue = [] { return new httplib::ThreadPool(40); };
    sv.Get("/health", [](const httplib::Request &, httplib::Response & r) { r.set_content("{\"status\":\"ok\"}", "application/json"); });
    sv.Get("/stats", [](const httplib::Request &, httplib::Response & r) { std::lock_guard<std::mutex> l(mu); r.set_content(json{{"rounds", st_r.load()}, {"tokens", st_t.load()}, {"cols", st_c.load()}, {"verify_s", st_v}, {"active", act.size()}, {"queued", wait_.size()}, {"free_cells", freec.size()}, {"awake", awake}}.dump(), "application/json"); });
    sv.Post("/v1/chat/completions", [](const httplib::Request & q, httplib::Response & r) { json d = json::parse(q.body, nullptr, false); if (d.is_discarded() || !d.contains("messages")) { r.status = 400; return; } string p = d["messages"].back().value("content", ""); bool str = d.value("stream", false);
        // 指令头 + 正文；正文过长时按标点或空格切成几段，依次输出
        size_t h = p.find(PRE); string head = h == string::npos ? "" : p.substr(0, h + PRE.size()), body = p.substr(head.size()); vector<string> parts;
        while (body.size() > 1200) { size_t c = 0; for (const char * d : {". ", "; ", ", ", "。", "，", " "}) { size_t f = body.rfind(d, 1200); if (f != string::npos && f > 300) { c = f + strlen(d); break; } } if (!c) c = whole(body.substr(0, 1200)); parts.push_back(body.substr(0, c)); body = body.substr(c); } parts.push_back(body);
        auto all = std::make_shared<vector<SP>>(); for (auto & x : parts) { SP s = std::make_shared<Stream>(); s->toks = v7.tok("<|startoftext|>", true); s->p18 = v18.tok("<｜hy_begin▁of▁sentence｜><｜hy_User｜>", true); for (auto & y : {head, x}) { for (int t : v7.tok(y)) s->toks.push_back(t); for (int t : v18.tok(y)) s->p18.push_back(t); }
            for (int t : v7.tok("<|extra_0|>", true)) s->toks.push_back(t); for (int t : v18.tok("<｜hy_Assistant｜>", true)) s->p18.push_back(t); s->prompt = s->toks.size(); if (s->prompt > 640) { r.status = 400; r.set_content("{\"error\":{\"message\":\"文本无法切分\"}}", "application/json"); return; } s->reserve = std::min(C - 64, s->prompt * 2 + 40); all->push_back(s); }
        { std::lock_guard<std::mutex> l(mu); for (auto & s : *all) wait_.push_back(s); admit(); } cvV.notify_all(); cvD.notify_all();
        auto idx = std::make_shared<size_t>(0); auto next = [all, idx](string & o) { SP s = (*all)[*idx]; std::unique_lock<std::mutex> l(mu); cvO.wait(l, [&] { return s->done || whole(s->txt, s->sent) > s->sent; }); size_t n = s->done ? s->txt.size() : whole(s->txt, s->sent); o = s->txt.substr(s->sent, n - s->sent); s->sent = n; return !(s->done && ++*idx == all->size()); };
        auto drop = [all] { { std::lock_guard<std::mutex> l(mu); for (auto & s : *all) s->cancel = true; } cvV.notify_all(); };
        if (!str) { string t, o; while (next(o)) t += o; t += o; r.set_content(json{{"choices", {{{"message", {{"role", "assistant"}, {"content", t}}}}}}}.dump(-1, ' ', false, json::error_handler_t::replace), "application/json"); return; }
        r.set_chunked_content_provider("text/event-stream", [next](size_t, httplib::DataSink & k) { string o; bool more = next(o); if (!o.empty()) { string e = "data: " + json{{"choices", {{{"delta", {{"content", o}}}}}}}.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n"; if (!k.write(e.data(), e.size())) return false; } if (!more) { k.write("data: [DONE]\n\n", 14); k.done(); } return true; }, [drop](bool ok) { if (!ok) drop(); }); });
    std::thread([] { for (;;) { sleep(10); std::lock_guard<std::mutex> l(mu); if (awake && act.empty() && now() - last > IDLE) { ane.unload(); awake = false; } } }).detach();
    sv.listen("127.0.0.1", port); }
