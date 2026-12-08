#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <model.gguf> <bin_dir> <in.bin> <out.bin> [ctx_size]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * bin_dir    = argv[2];
    const char * in_path    = argv[3];
    const char * out_path   = argv[4];
    uint32_t ctx_size       = (argc >= 6) ? static_cast<uint32_t>(std::stoi(argv[5])) : 10240u;

    FILE * fin = std::fopen(in_path, "rb");
    if (!fin) {
        fprintf(stderr, "Failed to open input binary %s\n", in_path);
        return 1;
    }
    int32_t n_docs = 0;
    if (std::fread(&n_docs, sizeof(int32_t), 1, fin) != 1 || n_docs <= 0) {
        fprintf(stderr, "Invalid n_docs\n");
        std::fclose(fin);
        return 1;
    }
    struct DocInput {
        int32_t L;
        std::vector<int32_t> ids;
        std::vector<int32_t> anc_idx;
        std::vector<float>   anc_logp;
    };
    std::vector<DocInput> docs(n_docs);
    for (int32_t di = 0; di < n_docs; ++di) {
        int32_t L = 0;
        if (std::fread(&L, sizeof(int32_t), 1, fin) != 1 || L < 2) {
            fprintf(stderr, "Invalid doc len at %d\n", di);
            std::fclose(fin);
            return 1;
        }
        docs[di].L = L;
        docs[di].ids.resize(L);
        docs[di].anc_idx.resize(static_cast<size_t>(L - 1) * 64);
        docs[di].anc_logp.resize(static_cast<size_t>(L - 1) * 64);
        if (std::fread(docs[di].ids.data(), sizeof(int32_t), L, fin) != static_cast<size_t>(L) ||
            std::fread(docs[di].anc_idx.data(), sizeof(int32_t), docs[di].anc_idx.size(), fin) != docs[di].anc_idx.size() ||
            std::fread(docs[di].anc_logp.data(), sizeof(float), docs[di].anc_logp.size(), fin) != docs[di].anc_logp.size()) {
            fprintf(stderr, "Truncated input binary at doc %d\n", di);
            std::fclose(fin);
            return 1;
        }
    }
    std::fclose(fin);

    ggml_backend_load_all_from_path(bin_dir);
    llama_backend_init();

    const int32_t CHUNK = 512;
    const int ngl_candidates[] = {999, 24, 16, 8, 0};
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;

    for (int ngl : ngl_candidates) {
        fprintf(stderr, "[gguf_kld_runner] Trying n_gpu_layers=%d (ctx=%u)...\n", ngl, ctx_size);
        fflush(stderr);
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = ngl;
        model = llama_model_load_from_file(model_path, mparams);
        if (!model) {
            continue;
        }
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx                 = ctx_size;
        cparams.n_batch               = CHUNK;
        cparams.n_ubatch              = CHUNK;
        cparams.n_outputs_max         = CHUNK;
        cparams.n_outputs_max_per_seq = CHUNK;
        cparams.no_perf               = true;
        ctx = llama_init_from_model(model, cparams);
        if (ctx) {
            fprintf(stderr, "[gguf_kld_runner] Loaded cleanly with n_gpu_layers=%d\n", ngl);
            fflush(stderr);
            break;
        }
        llama_model_free(model);
        model = nullptr;
    }

    if (!model || !ctx) {
        fprintf(stderr, "[gguf_kld_runner] Failed to initialize model+context for all ngl candidates\n");
        return 2;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    fprintf(stderr, "[gguf_kld_runner] n_vocab=%d, scoring %d docs...\n", n_vocab, n_docs);
    fflush(stderr);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    FILE * fout = std::fopen(out_path, "wb");
    if (!fout) {
        fprintf(stderr, "Failed to open output binary %s\n", out_path);
        return 1;
    }

    for (int32_t di = 0; di < n_docs; ++di) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto & d = docs[di];
        const int32_t L = d.L;
        double doc_kld_sum = 0.0;
        int32_t doc_scored = 0;

        for (int32_t t0 = 0; t0 < L - 1; t0 += CHUNK) {
            const int32_t t1 = std::min(t0 + CHUNK, L);
            const int32_t n  = t1 - t0;
            llama_batch_ext_clear(batch);
            for (int32_t i = 0; i < n; ++i) {
                const int32_t idx = llama_batch_ext_add_token(batch, 0, d.ids[t0 + i]);
                const llama_pos pos = t0 + i;
                llama_batch_ext_set_pos(batch, idx, &pos);
                if (t0 + i < L - 1) {
                    llama_batch_ext_set_output_logits(batch, idx, true);
                }
            }
            const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) {
                fprintf(stderr, "llama_process failed (rc=%d) at doc %d t0=%d\n", rc, di, t0);
                std::fclose(fout);
                llama_batch_ext_free(batch);
                llama_free(ctx);
                llama_model_free(model);
                return 3;
            }

            for (int32_t i = 0; i < n; ++i) {
                const int32_t gt = t0 + i;
                if (gt >= L - 1) continue;
                const float * logits = llama_get_logits_ith(ctx, i);
                if (!logits) {
                    fprintf(stderr, "Null logits at doc %d gt=%d (i=%d)\n", di, gt, i);
                    return 4;
                }

                float max_l = -1e30f;
                int32_t q_top1 = 0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    const float val = logits[v];
                    if (val > max_l) {
                        max_l = val;
                        q_top1 = v;
                    }
                }
                double sum_exp = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    sum_exp += std::exp(static_cast<double>(logits[v] - max_l));
                }
                const double lse = static_cast<double>(max_l) + std::log(std::max(sum_exp, 1e-30));

                const int32_t * a_idx = &d.anc_idx[static_cast<size_t>(gt) * 64];
                const float   * a_lp  = &d.anc_logp[static_cast<size_t>(gt) * 64];
                double p_sum = 0.0;
                double p_a[64];
                for (int k = 0; k < 64; ++k) {
                    p_a[k] = std::exp(static_cast<double>(a_lp[k]));
                    p_sum += p_a[k];
                }
                p_sum = std::max(p_sum, 1e-12);

                double kld = 0.0;
                for (int k = 0; k < 64; ++k) {
                    const double pa = p_a[k] / p_sum;
                    const int32_t aid = a_idx[k];
                    const double qlp = (aid >= 0 && aid < n_vocab)
                        ? (static_cast<double>(logits[aid]) - lse)
                        : -30.0;
                    kld += pa * (std::log(std::max(pa, 1e-12)) - qlp);
                }
                if (kld < 0.0) kld = 0.0;

                const float kld_f = static_cast<float>(kld);
                const float flip_f = (q_top1 != a_idx[0]) ? 1.0f : 0.0f;
                std::fwrite(&kld_f, sizeof(float), 1, fout);
                std::fwrite(&flip_f, sizeof(float), 1, fout);
                doc_kld_sum += kld;
                doc_scored += 1;
            }
        }
        fprintf(stderr, "[doc %02d] L=%d scored=%d mean_KLD=%.4f\n", di, L, doc_scored, doc_kld_sum / std::max(doc_scored, 1));
        fflush(stderr);
    }

    std::fclose(fout);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
