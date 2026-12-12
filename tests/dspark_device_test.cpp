/* DSpark device/CPU differential. The single-plugin driver takes libr4d.so.
 * CMake also registers a CDNA2 TP2 test for the generic Markov rows and Qwen4's
 * sharded draft projection, candidate merge and hidden-conditioned selection. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"
#include <algorithm>
#ifdef RAD_TEST_CDNA2_DRAFT
#include "rad_sample.h"
#include <barrier>
#include <thread>
#endif
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

using rad_devtest::Device;
using rad_devtest::hipcheck;
using Fn = int (*)(const RadArgs*, RadStream);
static void check(bool b, const char* s) { if (!b) { std::fprintf(stderr, "FAIL %s\n", s); std::exit(1); } }
static uint16_t bf(float f) { uint32_t x; std::memcpy(&x, &f, 4); x += 0x7fff + ((x >> 16) & 1); return x >> 16; }
static float fb(uint16_t b) { uint32_t x = (uint32_t)b << 16; float f; std::memcpy(&f, &x, 4); return f; }
static RadTensor t(void* p, uint32_t dt, std::initializer_list<int64_t> sh) {
    return rad_devtest::tens(p, dt, sh);
}
static RadParam pi(const char* k, long long v) { return rad_devtest::pint(k, v); }
static RadParam ps(const char* k, const char* v) { return rad_devtest::pstr(k, v); }
static Fn symbol(const KernelPlugin& plug, const char* name) {
    auto f = plug.sym<Fn>(name);
    check(f != nullptr, name);
    return f;
}

static void markov(Fn fn, int R, bool f32) {
    constexpr int M=2, S=2, V=130, T=3, LP=137, SP=5, TP=7, OP=4;
    std::vector<uint16_t> l(M*S*LP,bf(0)), p(V*R,bf(0)), u(V*R,bf(0));
    for (int m=0;m<M;++m) for(int v=0;v<16;++v) l[(m*S)*LP+v]=bf(100-v);
    p[1*R]=bf(1); u[127*R]=bf(200); u[129*R]=bf(200);
    p[127*R+1]=bf(1); u[100*R+1]=bf(100);
    p[2*R+2]=bf(1); u[80*R+2]=bf(200);
    p[80*R+3]=bf(1); u[101*R+3]=bf(90);
    std::vector<int> anchor{1,-1,2,-1}, ti(M*TP,-777), out(M*OP,-777);
    std::vector<float> ts(M*SP,-777.f);
    std::vector<float> lf(l.size()); for(size_t i=0;i<l.size();++i) lf[i]=fb(l[i]);
    Device<uint16_t> dl(l), dp(p), du(u); Device<int> da(anchor), di(ti), dout(out);
    Device<float> ds(ts), dlf(lf);
    RadTensor a[]={t(f32 ? (void*)dlf.p : (void*)dl.p,f32 ? RAD_F32 : RAD_BF16,{M*S,V}),t(da.p,RAD_I32,{M,2}),t(dp.p,RAD_BF16,{V,R}),t(du.p,RAD_BF16,{V,R}),t(ds.p,RAD_F32,{M,T}),t(di.p,RAD_I32,{M,T}),t(dout.p,RAD_I32,{M,S})};
    a[0].stride[0]=LP; a[4].stride[0]=SP; a[5].stride[0]=TP; a[6].stride[0]=OP;
    RadParam par[]={pi("M",M),pi("steps",S),pi("rank",R),pi("n_vocab",V),pi("anchor_stride",2),ps("dtype","bf16")};
    RadArgs args{}; args.t=a; args.n_t=7; args.p=par; args.n_p=6;
    check(fn(&args,nullptr)==RAD_OK,"markov launch"); hipcheck(hipDeviceSynchronize());
    auto go=dout.get(); auto gs=ds.get(); auto gi=di.get();
    // Independent scalar oracle. Values are deliberately exactly representable so reduction order
    // cannot explain a discrepancy. Sequential conditioning and tile winners are both checked.
    for(int m=0;m<M;++m) { int prev=anchor[m*2];
        for(int s=0;s<S;++s) { float best=-INFINITY; int winner=0;
            for(int v=0;v<V;++v) { float score=fb(l[(m*S+s)*LP+v]);
                for(int r=0;r<R;++r) score+=fb(p[prev*R+r])*fb(u[v*R+r]);
                if(score>best) { best=score; winner=v; }
            }
            check(go[m*OP+s]==winner,"markov CPU winner"); prev=winner;
        }
        for(int tile=0;tile<T;++tile) { float best=-INFINITY; int win=tile*64; int prev_final=go[m*OP];
            for(int v=tile*64;v<std::min(V,(tile+1)*64);++v) { float score=fb(l[(m*S+1)*LP+v]);
                for(int r=0;r<R;++r) score+=fb(p[prev_final*R+r])*fb(u[v*R+r]);
                if(score>best) {best=score; win=v;}
            }
            check(gs[m*SP+tile]==best && gi[m*TP+tile]==win,"markov pitched tile oracle");
        }
        for(int i=T;i<SP;++i) check(gs[m*SP+i]==-777.f,"score row padding guard");
        for(int i=T;i<TP;++i) check(gi[m*TP+i]==-777,"token row padding guard");
        for(int i=S;i<OP;++i) check(go[m*OP+i]==-777,"output padding guard");
    }
    check(go[0]==127 && go[1]==100 && go[OP]==80 && go[OP+1]==101,"top16/tie/sequential controls");
    a[4].stride[1]=2; check(fn(&args,nullptr)!=RAD_OK,"reject non-unit scratch inner stride"); a[4].stride[1]=1;
    a[5].stride[0]=T-1; check(fn(&args,nullptr)!=RAD_OK,"reject overlapping scratch rows");
    a[5].stride[0]=LLONG_MAX; check(fn(&args,nullptr)!=RAD_OK,"reject overflowing scratch span");
    std::printf("markov logits=%s rank=%d padded scores=%d tokens=%d: PASS\n",f32?"f32":"bf16",R,SP,TP);
}

// A controlled precision counterexample, not a measurement of real checkpoint logits.
static void near_tie(Fn fn, Fn fn_f32) {
    constexpr int R=32, V=2;
    std::vector<uint16_t> l{bf(1.001f),bf(1.002f)}, w(V*R,bf(0));
    std::vector<int> anchor{0}, token{-1}, tile{-1}; std::vector<float> score{-1};
    check(l[0]==l[1],"near tie quantizes identically");
    Device<uint16_t> dl(l), dw(w); Device<int> da(anchor), dt(tile), dout(token); Device<float> ds(score);
    RadTensor a[]={t(dl.p,RAD_BF16,{1,V}),t(da.p,RAD_I32,{1}),t(dw.p,RAD_BF16,{V,R}),t(dw.p,RAD_BF16,{V,R}),t(ds.p,RAD_F32,{1,1}),t(dt.p,RAD_I32,{1,1}),t(dout.p,RAD_I32,{1,1})};
    RadParam par[]={pi("steps",1),pi("rank",R),pi("n_vocab",V),pi("anchor_stride",1)};
    RadArgs args{}; args.t=a; args.n_t=7; args.p=par; args.n_p=4;
    check(fn(&args,nullptr)==RAD_OK,"near tie launch"); hipcheck(hipDeviceSynchronize());
    check(dout.get()[0]==0 && 1.002f>1.001f,"BF16/F32 near tie divergence");
    std::vector<float> full{1.001f,1.002f}; Device<float> df(full);
    a[0]=t(df.p,RAD_F32,{1,V});
    check(fn(&args,nullptr)!=RAD_OK,"BF16 op refuses F32 logits");
    check(fn_f32(&args,nullptr)==RAD_OK,"F32 near tie launch"); hipcheck(hipDeviceSynchronize());
    check(dout.get()[0]==1,"F32 near tie retains winner");
    a[0]=t(dl.p,RAD_BF16,{1,V});
    check(fn_f32(&args,nullptr)!=RAD_OK,"F32 op refuses BF16 logits");
    std::puts("near tie: F32 argmax=1, BF16 input argmax=0: PASS (synthetic)");
}

// Real device head -> F32 Markov chain, with an exactly representable BF16-input near tie.
static void head_chain(Fn head, Fn walk) {
    constexpr int K=8, V=2, R=32;
    std::vector<uint16_t> x(K,bf(0)), w(V*K,bf(0)), cb(V*R,bf(0));
    x[0]=bf(1); x[1]=bf(0.001953125f); w[0]=bf(1); w[K]=bf(1); w[K+1]=bf(1);
    std::vector<float> logits(V,-1), scores(1,-1);
    std::vector<int> anchor{0}, tile{-1}, out{-1};
    Device<uint16_t> dx(x), dw(w), dc(cb); Device<float> dl(logits), ds(scores);
    Device<int> da(anchor), dt(tile), dout(out);
    RadTensor h[]={t(dx.p,RAD_BF16,{1,K}),t(dw.p,RAD_BF16,{V,K}),t(dl.p,RAD_F32,{1,V})};
    RadParam hp[]={pi("M",1),pi("n_vocab",V),pi("n_embd",K),ps("dtype","bf16")};
    RadArgs ha{}; ha.t=h; ha.n_t=3; ha.p=hp; ha.n_p=4;
    check(head(&ha,nullptr)==RAD_OK,"F32 logits head launch"); hipcheck(hipDeviceSynchronize());
    auto got=dl.get(); check(got[0]==1.f && got[1]==1.001953125f,"F32 logits head CPU dot oracle");
    check(bf(got[0])==bf(got[1]),"head-chain BF16 negative control");
    RadTensor a[]={t(dl.p,RAD_F32,{1,V}),t(da.p,RAD_I32,{1}),t(dc.p,RAD_BF16,{V,R}),t(dc.p,RAD_BF16,{V,R}),t(ds.p,RAD_F32,{1,1}),t(dt.p,RAD_I32,{1,1}),t(dout.p,RAD_I32,{1,1})};
    RadParam par[]={pi("M",1),pi("steps",1),pi("rank",R),pi("n_vocab",V),ps("dtype","bf16")};
    RadArgs args{}; args.t=a; args.n_t=7; args.p=par; args.n_p=5;
    check(walk(&args,nullptr)==RAD_OK,"head-chain walk launch"); hipcheck(hipDeviceSynchronize());
    check(dout.get()[0]==1,"F32 head-chain winner");
    std::puts("F32 head -> Markov near tie and BF16 negative control: PASS");
}

static void attention(Fn shared, Fn ordinary, int G, int ctx0, int ctx1, int causal) {
    constexpr int M=2, Q=7, H=256, BS=16, W=513;
    const int ctx[M]={ctx0,ctx1}, blocks=(std::max(ctx0,ctx1)+15)/16, nblocks=M*blocks;
    std::vector<uint16_t> q(M*Q*G*H,bf(0)), kv((size_t)nblocks*BS*2*H,bf(0)), out(M*Q*G*H,bf(0));
    std::vector<int> bt(M*blocks), su{ctx0,ctx1}, cu{0,Q,2*Q};
    // Reverse physical pages: the oracle must consult block_table rather than logical positions.
    for(int s=0;s<M;++s) for(int b=0;b<blocks;++b) bt[s*blocks+b]=nblocks-1-(s*blocks+b);
    for(int s=0;s<M;++s) for(int j=0;j<ctx[s];++j) {
        size_t base=((size_t)bt[s*blocks+j/BS]*BS+j%BS)*2*H;
        kv[base]=bf((j%5-2)*0.25f);
        float v=(j%7-3)*0.25f;
        int anchor=ctx[s]-Q;
        if(j==anchor-W) v=512;
        if(j==anchor-W+1) v=64;
        if(j==ctx[s]-1) v=256;
        kv[base+H]=bf(v);
    }
    for(int row=0;row<M*Q;++row) for(int h=0;h<G;++h) q[((row*G+h)*H)]=bf(h%2 ? -1.f : 1.f);
    Device<uint16_t> dq(q), dk(kv), dout(out); Device<int> db(bt), ds(su), dc(cu);
    RadTensor a[]={t(dq.p,RAD_BF16,{M*Q,G,H}),t(dk.p,RAD_BF16,{nblocks,1,BS,2*H}),
        t(db.p,RAD_I32,{M,blocks}),t(ds.p,RAD_I32,{M}),RadTensor{},RadTensor{},
        t(dc.p,RAD_I32,{M+1}),t(dout.p,RAD_BF16,{M*Q,G,H})};
    RadParam par[]={pi("q_len",Q),pi("head_dim",H),pi("gqa",G),pi("block_size",BS),
        pi("causal",causal),pi("window",W),pi("n_head",G),pi("max_seqs",M),
        ps("q_dtype","bf16"),ps("kv_dtype","bf16")};
    RadArgs args{}; args.t=a; args.n_t=8; args.p=par; args.n_p=10;
    check(shared(&args,nullptr)==RAD_OK,"shared anchor attention launch"); hipcheck(hipDeviceSynchronize());
    auto got=dout.get(); std::vector<double> expected(M*Q*G);
    for(int s=0;s<M;++s) for(int row=0;row<Q;++row) for(int h=0;h<G;++h) {
        int anchor=ctx[s]-Q, lo=std::max(0,anchor-W+1), hi=causal?anchor+1:ctx[s];
        double sum=0, acc=0;
        for(int j=lo;j<hi;++j) {
            size_t base=((size_t)bt[s*blocks+j/BS]*BS+j%BS)*2*H;
            double weight=std::exp((h%2?-1.:1.)*fb(kv[base])/16.0);
            sum+=weight; acc+=weight*fb(kv[base+H]);
        }
        double want=acc/sum; size_t i=(s*Q+row)*G+h;
        expected[i]=want;
        check(std::abs(fb(got[i*H])-want)<0.012,"attention scalar oracle");
        check(fb(got[i*H+1])==0,"attention zero channel");
    }
    // The ordinary per-query window must fail this fixture; this guards against a vacuous test.
    check(ordinary(&args,nullptr)==RAD_OK,"ordinary attention negative control launch");
    hipcheck(hipDeviceSynchronize()); auto wrong=dout.get(); bool distinguished=false;
    for(size_t i=0;i<expected.size();++i)
        if(std::abs(fb(wrong[i*H])-expected[i])>0.03) distinguished=true;
    check(distinguished,"attention per-row window negative control");
    std::printf("attention gqa=%d ctx=%d,%d causal=%d shared oracle and negative control: PASS\n",G,ctx0,ctx1,causal);
}

// Real checkpoint head slice, but synthetic BF16 activations and zero Markov weights. This tests
// head arithmetic, not full-graph/reference equivalence or real hidden-state acceptance.
static void checkpoint_head(Fn head, Fn walk, const char* weights_path) {
    constexpr int M=16, V=1025, K=2560, R=32, T=(V+63)/64;
    std::vector<uint16_t> w((size_t)V*K), x((size_t)M*K), cb((size_t)V*R,bf(0));
    std::ifstream f(weights_path,std::ios::binary); check((bool)f,"open checkpoint head slice");
    f.read(reinterpret_cast<char*>(w.data()),w.size()*sizeof(uint16_t));
    check((size_t)f.gcount()==w.size()*sizeof(uint16_t) && f.peek()==EOF,"exact head slice size");
    uint32_t rng=123456789; for(auto& v:x) { rng=rng*1664525u+1013904223u; v=bf(((int)(rng>>24)-128)/128.f); }
    std::vector<float> logits((size_t)M*V,0), scores((size_t)M*T,0);
    std::vector<int> anchor(M,0), tile((size_t)M*T,-1), out(M,-1);
    Device<uint16_t> dx(x), dw(w), dc(cb); Device<float> dl(logits), ds(scores);
    Device<int> da(anchor), dt(tile), dout(out);
    RadTensor h[]={t(dx.p,RAD_BF16,{M,K}),t(dw.p,RAD_BF16,{V,K}),t(dl.p,RAD_F32,{M,V})};
    RadParam hp[]={pi("M",M),pi("n_vocab",V),pi("n_embd",K),ps("dtype","bf16")};
    RadArgs ha{}; ha.t=h; ha.n_t=3; ha.p=hp; ha.n_p=4;
    check(head(&ha,nullptr)==RAD_OK,"checkpoint head launch"); hipcheck(hipDeviceSynchronize());
    auto got=dl.get(); double maxerr=0, se=0, sr=0, minmargin=INFINITY; int changed=0,ties=0;
    std::vector<int> refwin(M);
    for(int m=0;m<M;++m) { double best=-INFINITY, second=-INFINITY; int winner=0;
        for(int v=0;v<V;++v) { double ref=0; for(int k=0;k<K;++k) ref+=(double)fb(x[m*K+k])*fb(w[(size_t)v*K+k]);
            double err=std::abs(got[(size_t)m*V+v]-ref); maxerr=std::max(maxerr,err); se+=err*err; sr+=ref*ref;
            check(std::isfinite(got[(size_t)m*V+v]),"finite checkpoint head logits");
            if(ref>best) {second=best;best=ref;winner=v;} else if(ref>second) second=ref;
        }
        refwin[m]=winner; minmargin=std::min(minmargin,best-second);
        int gw=0,bw=0,nmax=0; float gmax=-INFINITY, bmax=-INFINITY;
        for(int v=0;v<V;++v) {float y=got[(size_t)m*V+v], by=fb(bf(y));
            if(y>gmax) {gmax=y;gw=v;} if(by>bmax) {bmax=by;bw=v;nmax=1;} else if(by==bmax) ++nmax;
        }
        if(gw!=bw) ++changed; if(nmax>1) ++ties;
        check(gw==winner,"checkpoint head F32 top1 versus FP64 oracle");
    }
    RadTensor a[]={t(dl.p,RAD_F32,{M,V}),t(da.p,RAD_I32,{M}),t(dc.p,RAD_BF16,{V,R}),t(dc.p,RAD_BF16,{V,R}),t(ds.p,RAD_F32,{M,T}),t(dt.p,RAD_I32,{M,T}),t(dout.p,RAD_I32,{M,1})};
    RadParam p[]={pi("M",M),pi("steps",1),pi("rank",R),pi("n_vocab",V),ps("dtype","bf16")};
    RadArgs args{};args.t=a;args.n_t=7;args.p=p;args.n_p=5;
    check(walk(&args,nullptr)==RAD_OK,"checkpoint head walk"); hipcheck(hipDeviceSynchronize());
    auto picks=dout.get(); for(int m=0;m<M;++m) check(picks[m]==refwin[m],"checkpoint F32 chain top1");
    std::printf("real head slice V=%d K=%d synthetic rows=%d: max_abs=%.9g rel_l2=%.9g min_top_margin=%.9g F32_vs_FP64_top1_mismatch=0 BF16_rounded_top1_changed=%d BF16_top_ties=%d\n",V,K,M,maxerr,std::sqrt(se/sr),minmargin,changed,ties);
}

#ifdef RAD_TEST_CDNA2_DRAFT
namespace {

// Qwen4-35B-A3B geometry. The model uses the hidden-conditioned selector over
// merged candidates. markov() separately checks a synthetic full-vocabulary walk.
constexpr int kVocab = 248320, kShard = kVocab / 2, kHidden = 2048;
constexpr int kDim = 256, kTop = 16, kMaxRows = 64 * 3;

struct DraftRows {
    const RadKernelInfo &head, &top, &gather, &merge, &select, &reference;
};

int token(int shard, int j) {
    return shard == 0 ? j + 1 : kVocab - 1 - j;
}

void draft_rank(int rank, DraftRows k, std::barrier<>& gate) {
    hipcheck(hipSetDevice(rank));
    hipStream_t stream = nullptr;
    hipcheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    // A sparse head gives exact F32 scores on both devices. Only the first
    // two channels contribute. Shard order alternates, including exact ties.
    std::vector<uint16_t> weights(size_t(kShard) * kHidden);
    for (int j = 0; j < kTop; ++j) {
        const int id = token(rank, j) - rank * kShard;
        weights[id * kHidden] = bf(32 - j);
        weights[id * kHidden + 1] = bf(rank ? -0.25f : 0.25f);
    }
    Device<uint16_t> w(weights);
    std::vector<uint16_t>().swap(weights);
    std::vector<uint16_t> pred(kVocab * kDim), succ(kVocab * kDim);
    for (int s = 0; s < 2; ++s) {
        const float sign = s ? -1.f : 1.f;
        for (int j : {0, 7})
            std::fill_n(&pred[token(s, j) * kDim], kDim, bf(sign));
        std::fill_n(&succ[token(s, 7) * kDim], kDim, bf(sign / 32));
        // The strongest edge is outside the global top 16. It must never win.
        std::fill_n(&succ[token(s, 15) * kDim], kDim, bf(sign));
    }
    Device<uint16_t> dp(pred), ds(succ);
    const RadParam gp[] = {pi("world_size", 2), pi("numel", kMaxRows * kTop * 2),
                           ps("dtype", "f32"), pi("row", kTop * 2)};
    void* instance = nullptr;
    check(k.gather.init && k.gather.fini &&
          k.gather.init(gp, std::size(gp), rank, 2, &instance) == RAD_OK, "TP2 gather init");

    for (const auto& [batch, steps] : {std::pair{1, 1}, {1, 3}, {4, 3}, {8, 3}, {16, 1},
                                      {16, 2}, {16, 3}, {16, 7}, {32, 3}, {64, 3}}) {
        const int rows = batch * steps, block = steps + 1;
        check(rows <= kMaxRows, "TP2 gather capacity");
        std::vector<int> anchor(batch * block, -1), cand(rows * kTop), expected(rows);
        std::vector<float> unary(rows * kTop);
        std::vector<uint16_t> hidden(rows * kHidden), hp(rows * kDim);
        for (int b = 0; b < batch; ++b) anchor[b * block] = token(b % 2, 0);
        for (int r = 0; r < rows; ++r) {
            const int x = r % 3 - 1;
            hidden[r * kHidden] = bf(1);
            hidden[r * kHidden + 1] = bf(x);
            std::fill_n(&hp[r * kDim], kDim, bf(r % 2 ? 2.f : -2.f));
            for (int i = 0; i < kTop; ++i) {
                const int shard = (i % 2) ^ (x < 0);
                cand[r * kTop + i] = token(shard, i / 2);
                unary[r * kTop + i] = 32 - i / 2 + x * (shard ? -0.25f : 0.25f);
            }
        }
        const RadParam sel[] = {pi("M", batch), pi("steps", steps), pi("top_k", kTop),
                                pi("rank", kDim), pi("n_vocab", kVocab), pi("anchor_stride", block)};
        auto select = [&](Fn launch, int* ids, float* values, uint16_t* h, int* anchors,
                          uint16_t* p, uint16_t* u, int* out, RadStream queue) {
            const RadTensor ts[] = {
                t(ids, RAD_I32, {rows, kTop}), t(values, RAD_F32, {rows, kTop}),
                t(h, RAD_BF16, {rows, kDim}), t(anchors, RAD_I32, {batch * block}),
                t(p, RAD_BF16, {kVocab, kDim}), t(u, RAD_BF16, {kVocab, kDim}),
                t(out, RAD_I32, {batch, steps})};
            RadArgs a{};
            a.t = ts; a.n_t = std::size(ts); a.p = sel; a.n_p = std::size(sel);
            a.rank = rank; a.world_size = 2;
            check(launch(&a, queue) == RAD_OK, "dflash_select launch");
        };
        select(k.reference.launch, cand.data(), unary.data(), hp.data(), anchor.data(),
               pred.data(), succ.data(), expected.data(), nullptr);
        // The sign of hp determines whether the edge stays on its predecessor's
        // shard or crosses to the other one. A walk ignoring hp fails on row 0.
        for (int b = 0; b < batch; ++b) {
            int s = b % 2;
            for (int l = 0; l < steps; ++l) {
                int r = b * steps + l;
                if (r % 2 == 0) s ^= 1;
                check(expected[r] == token(s, 7), "hidden-conditioned CPU oracle");
            }
        }

        Device<uint16_t> dx(hidden), dh(hp);
        Device<int> da(anchor), di(std::vector<int>(rows * kTop, -1)), dout(std::vector<int>(rows, -1));
        Device<float> dl(std::vector<float>(rows * kShard, -1)), dv(std::vector<float>(rows * kTop, -1)),
                      pair(std::vector<float>(rows * kTop * 2, -1)),
                      all(std::vector<float>(rows * kTop * 4, -1));
        const RadTensor logits = t(dl.p, RAD_F32, {rows, kShard});
        const RadTensor ids = t(di.p, RAD_I32, {rows, kTop});
        const RadTensor scores = t(dv.p, RAD_F32, {rows, kTop});
        const RadTensor local = t(pair.p, RAD_F32, {rows, kTop, 2});
        const RadTensor global = t(all.p, RAD_F32, {rows, 2 * kTop, 2});
        const RadTensor tt[] = {logits, ids, scores, local};
        const RadParam tp[] = {pi("M", rows), pi("N", kShard), pi("R", kTop),
                               pi("vocab_off", rank * kShard), ps("dtype", "f32")};
        RadArgs a{};
        a.rank = rank; a.world_size = 2;
        a.t = tt; a.n_t = std::size(tt); a.p = tp; a.n_p = std::size(tp);
        a.scratch_bytes = k.top.scratch ? k.top.scratch(&a) : 0;
        check(a.scratch_bytes >= 0, "row_topk scratch size");
        Device<uint8_t> scratch(std::vector<uint8_t>(a.scratch_bytes));
        a.scratch = scratch.p;
        // Finish all synchronous allocations before either rank issues a peer wait.
        gate.arrive_and_wait();
        check(rad_devtest::launch(k.head.launch,
            {t(dx.p, RAD_BF16, {rows, kHidden}), t(w.p, RAD_BF16, {kShard, kHidden}), logits},
            {pi("M", rows), pi("n_vocab", kShard), pi("n_embd", kHidden), ps("dtype", "bf16")},
            stream) == RAD_OK, "TP2 draft logits");
        check(k.top.launch(&a, stream) == RAD_OK, "TP2 local row_topk");
        const RadTensor gt[] = {local, global};
        RadArgs g{};
        g.rank = rank; g.world_size = 2; g.instance = instance;
        g.t = gt; g.n_t = std::size(gt); g.p = gp; g.n_p = std::size(gp);
        check(k.gather.launch(&g, stream) == RAD_OK, "TP2 peer gather");
        check(rad_devtest::launch(k.merge.launch, {global, ids, scores},
            {pi("M", rows), pi("R", kTop), pi("world_size", 2), ps("dtype", "bf16")},
            stream) == RAD_OK, "TP2 row_topk_merge");
        select(k.select.launch, di.p, dv.p, dh.p, da.p, dp.p, ds.p, dout.p, stream);
        hipcheck(hipStreamSynchronize(stream));
        gate.arrive_and_wait();
        check(di.get() == cand, "TP2 global top-16 token IDs");
        check(dv.get() == unary, "TP2 global top-16 F32 scores");
        check(dout.get() == expected, "TP2 DFlash2 selection vs libref");
        if (!rank) std::printf("TP2 DFlash2 B%d T%d merged top-16 and hp selection: PASS\n", batch, block);
    }
    gate.arrive_and_wait();
    k.gather.fini(instance);
    hipcheck(hipStreamDestroy(stream));
}

// Compare with a stable full sort across the stage-two capacity boundaries.
// Include incomplete chunks, ties spanning chunks, and more winners than columns.
void topk_sizes(const RadKernelInfo& top) {
    constexpr int m = 2, off = 513;
    for (int n : {7, 1025, 4099}) {
        std::vector<float> x(m * n);
        for (int j = 0; j < n; ++j) {
            x[j] = (j & 1) ? 0.f : -0.f;
            x[n + j] = (float)((j * 41) % 101);
        }
        Device<float> dx(x);
        for (int r : {1, 3, 4, 5, 8, 9, 16, 17, 32}) {
            Device<int> di(std::vector<int>(m * r, -2));
            Device<float> dv(std::vector<float>(m * r, 42.f));
            const RadTensor tt[] = {t(dx.p, RAD_F32, {m, n}), t(di.p, RAD_I32, {m, r}),
                                    t(dv.p, RAD_F32, {m, r})};
            const RadParam tp[] = {pi("M", m), pi("N", n), pi("R", r), pi("vocab_off", off)};
            RadArgs a{};
            a.t = tt; a.n_t = std::size(tt); a.p = tp; a.n_p = std::size(tp);
            a.scratch_bytes = top.scratch(&a);
            check(a.scratch_bytes > 0, "candidate scratch");
            Device<uint8_t> scratch(std::vector<uint8_t>(a.scratch_bytes));
            a.scratch = scratch.p;
            check(top.launch(&a, nullptr) == RAD_OK, "candidate launch");
            const auto ids = di.get();
            const auto scores = dv.get();
            for (int i = 0; i < m; ++i) {
                std::vector<int> order(n);
                for (int j = 0; j < n; ++j) order[j] = j;
                std::stable_sort(order.begin(), order.end(),
                    [&](int u, int v) { return x[i*n+u] > x[i*n+v]; });
                for (int j = 0; j < r; ++j) {
                    const float want = j < n ? x[i*n + order[j]] : -INFINITY;
                    check(ids[i*r+j] == (j < n ? order[j] + off : -1), "candidate id");
                    check(!std::memcmp(&scores[i*r+j], &want, sizeof(float)), "candidate score");
                }
            }
        }
    }
}

// The two shards present opposite signs of zero. Compare by value, then by
// global ID, preserving the winning float bits even when the ID uses bit 30.
void merge_zeros(Fn launch) {
    for (int r : {1, 4, 8, 15, 16, 17, 31, 32}) {
        std::vector<float> pairs(4 * r);
        for (int i = 0; i < 2 * r; ++i) {
            const int id = INT_MAX - 2 * r + 1 + ((i + r) % (2 * r));
            std::memcpy(&pairs[2*i], &id, sizeof(id));
            pairs[2*i+1] = i < r ? 0.f : -0.f;
        }
        Device<float> g(pairs), v(std::vector<float>(r, 1.f));
        Device<int> ids(std::vector<int>(r, -1));
        check(rad_devtest::launch(launch, {t(g.p, RAD_F32, {1, 2, r, 2}),
              t(ids.p, RAD_I32, {1, r}), t(v.p, RAD_F32, {1, r})},
              {pi("M", 1), pi("R", r), pi("world_size", 2)}, nullptr) == RAD_OK,
              "TP2 merge signed zeros");
        const auto got = ids.get();
        const auto scores = v.get();
        for (int i = 0; i < r; ++i) {
            check(got[i] == INT_MAX - 2 * r + 1 + i, "signed zero tie by ID");
            check(scores[i] == 0.f && std::signbit(scores[i]), "preserve signed zero");
        }
    }
}

// Simulate gathered TP2 rows, including empty shards and an all-padding row.
// The sampler also sends top_k > 1 and already-greedy rows through the same grid.
void sample_merge(Fn launch) {
    constexpr int M = 5, words = sizeof(RadSampleParams) / sizeof(int32_t);
    std::vector<RadSampleParams> params(M);
    for (auto& p : params) p.top_k = 1;
    params[3].top_k = 2;
    params[4].flags = RAD_SP_GREEDY;
    Device<RadSampleParams> dp(params);
    for (int c : {1, 2, 17, 1023, 1024}) {
        const int n = 2 * c;
        std::vector<int32_t> pairs(M * n * 2, -1);
        auto add = [&](int row, int slot, int id, float score) {
            const int j = 2 * (row * n + slot);
            pairs[j] = id;
            std::memcpy(&pairs[j + 1], &score, sizeof(score));
        };
        add(0, 0, 17, 0.5f);
        add(0, c, 3, 0.5f);
        add(1, c, 9, -INFINITY);
        add(3, 0, 7, 0.25f);
        add(3, c, 12, 1.0f);
        add(4, 0, 6, 1.0f);
        Device<int32_t> dg(pairs), di(std::vector<int32_t>(M * c, -2));
        Device<float> dv(std::vector<float>(M * c, 9.f));
        check(rad_devtest::launch(launch,
            {t(dg.p, RAD_I32, {M, 2 * n}), t(dp.p, RAD_I32, {M, words}),
             t(di.p, RAD_I32, {M, c}), t(dv.p, RAD_F32, {M, c})},
            {pi("M", M), pi("n_cand", c)}, nullptr) == RAD_OK, "sample merge launch");
        const auto ids = di.get();
        const auto values = dv.get();
        for (int i = 0; i < M * c; ++i) {
            const int id = i == 0 ? 3 : i == c ? 9 : i == 3*c ? 12 : c > 1 && i == 3*c+1 ? 7 : -1;
            const float value = id == 3 ? 0.5f : id == 12 ? 1.f : id == 7 ? 0.25f : -INFINITY;
            check(ids[i] == id && values[i] == value, "sample merge candidate or padding");
        }
    }
}

int cdna2_tp2(char** argv) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count != 2) return 77;
    for (int rank = 0; rank < 2; ++rank) {
        hipDeviceProp_t prop{};
        hipcheck(hipGetDeviceProperties(&prop, rank));
        if (std::strncmp(prop.gcnArchName, "gfx90a", 6) != 0) return 77;
        int peer = 0;
        hipcheck(hipDeviceCanAccessPeer(&peer, rank, 1 - rank));
        if (!peer) return 77;
    }
    KernelPlugin cdna, gen, ref;
    cdna.open_or_throw(argv[2], false);
    gen.open_or_throw(argv[3], false);
    ref.open_or_throw(argv[4], false);
    Fn walk = gen.row_or_throw("dflash_markov_greedy_bf16", "dflash_markov_greedy", true)->launch;
    Fn walk_f32 = gen.row_or_throw("dflash_markov_greedy_f32", "dflash_markov_greedy_f32", true)->launch;
    for (int rank = 0; rank < 2; ++rank) {
        hipcheck(hipSetDevice(rank));
        std::printf("GCD %d synthetic full-vocabulary Markov differential\n", rank);
        for (int r : {32, 64, 128, 256, 512}) {
            markov(walk, r, false);
            markov(walk_f32, r, true);
        }
        near_tie(walk, walk_f32);
        topk_sizes(*gen.row_or_throw("rowtopk_f32", "row_topk", true));
        merge_zeros(gen.row_or_throw("rowtopk_merge", "row_topk_merge", true)->launch);
        sample_merge(gen.row_or_throw("sample_merge_topk_f32", "sample_merge_topk", true)->launch);
    }

    DraftRows rows{*cdna.row_or_throw("logits_gemm_bf16", "logits_gemm", true),
                   *gen.row_or_throw("rowtopk_f32", "row_topk", true),
                   *cdna.row_or_throw("cdna_all_gather_u32", "all_gather", true),
                   *gen.row_or_throw("rowtopk_merge", "row_topk_merge", true),
                   *gen.row_or_throw("dflash_select_bf16", "dflash_select", true),
                   *ref.row_or_throw("ref_dflash_select", "dflash_select")};
    std::barrier gate(2);
    std::thread other(draft_rank, 1, rows, std::ref(gate));
    draft_rank(0, rows, gate);
    other.join();
    return 0;
}
} // namespace
#endif

int main(int argc,char** argv) {
#ifdef RAD_TEST_CDNA2_DRAFT
    if (argc == 5 && !std::strcmp(argv[1], "--cdna2-tp2")) return cdna2_tp2(argv);
#endif
    check(argc==2 || (argc==4 && !std::strcmp(argv[2],"--head-weights")),"usage: dspark_device_test libr4d.so [--head-weights file]");
    int n_devices = 0;
    if (hipGetDeviceCount(&n_devices) != hipSuccess || n_devices == 0) return 77;
    KernelPlugin plug;
    if (!plug.open_raw(argv[1])) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    Fn fn=symbol(plug,"r4d_rad_dflash_markov_greedy");
    Fn fn_f32=symbol(plug,"r4d_rad_dflash_markov_greedy_f32");
    if(argc==4) { checkpoint_head(symbol(plug,"r4d_rad_logits_gemm"),fn_f32,argv[3]); return 0; }
    for(int r:{32,64,128,512}) { markov(fn,r,false); markov(fn_f32,r,true); }
    near_tie(fn,fn_f32);
    head_chain(symbol(plug,"r4d_rad_logits_gemm"),fn_f32);
    for(int g:{1,2}) {
        const char* shared=g==1?"r4d_rad_attn_anchor_window_h256_gqa1_bf16kv":"r4d_rad_attn_anchor_window_h256_gqa2_bf16kv";
        const char* ordinary=g==1?"r4d_rad_attn_window_h256_gqa1_bf16":"r4d_rad_attn_window_h256_gqa2_bf16";
        for(int causal:{0,1}) {
            attention(symbol(plug,shared),symbol(plug,ordinary),g,520,1049,causal);
            attention(symbol(plug,shared),symbol(plug,ordinary),g,521,1050,causal);
        }
    }
    std::puts("DSpark device differential: PASS");
}
