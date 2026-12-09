// JNI bridge between the Kotlin app and llama.cpp (llama + mtmd).
//
// All functions must be called from the same single thread (the Kotlin side
// uses a dedicated single-thread dispatcher). There is one global session.

#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#define TAG "GemmaChatNative"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

constexpr int N_BATCH = 512;  // must be >= image tokens (Gemma 3 = 256)

llama_model   * g_model   = nullptr;
llama_context * g_ctx     = nullptr;
mtmd_context  * g_mtmd    = nullptr;
llama_sampler * g_sampler = nullptr;
const llama_vocab * g_vocab = nullptr;

llama_pos   g_n_past = 0;
int         g_n_ctx  = 0;
llama_token g_pending_token = LLAMA_TOKEN_NULL;  // sampled, not yet decoded
std::string g_utf8_buffer;                         // partial UTF-8 bytes

// Stats of the last prefill (prompt processing).
double g_stat_image_ms   = 0.0;
double g_stat_prefill_ms = 0.0;
int    g_stat_prompt_tokens = 0;

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

void log_callback(ggml_log_level level, const char * text, void *) {
    int prio = ANDROID_LOG_DEFAULT;
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: prio = ANDROID_LOG_ERROR; break;
        case GGML_LOG_LEVEL_WARN:  prio = ANDROID_LOG_WARN;  break;
        case GGML_LOG_LEVEL_INFO:  prio = ANDROID_LOG_INFO;  break;
        default:                   prio = ANDROID_LOG_DEBUG; break;
    }
    __android_log_print(prio, "llama.cpp", "%s", text);
}

std::string jstr(JNIEnv * env, jstring s) {
    if (!s) return {};
    const char * c = env->GetStringUTFChars(s, nullptr);
    std::string out(c);
    env->ReleaseStringUTFChars(s, c);
    return out;
}

// Length of the longest prefix of `s` made of complete UTF-8 sequences.
size_t valid_utf8_prefix(const std::string & s) {
    size_t i = 0, last_ok = 0;
    while (i < s.size()) {
        auto c = static_cast<unsigned char>(s[i]);
        size_t len = (c < 0x80) ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        if (i + len > s.size()) break;
        i += len;
        last_ok = i;
    }
    return last_ok;
}

jbyteArray to_jbytes(JNIEnv * env, const std::string & s) {
    jbyteArray arr = env->NewByteArray(static_cast<jsize>(s.size()));
    env->SetByteArrayRegion(arr, 0, static_cast<jsize>(s.size()),
                            reinterpret_cast<const jbyte *>(s.data()));
    return arr;
}

void free_all() {
    if (g_sampler) { llama_sampler_free(g_sampler); g_sampler = nullptr; }
    if (g_mtmd)    { mtmd_free(g_mtmd);             g_mtmd    = nullptr; }
    if (g_ctx)     { llama_free(g_ctx);             g_ctx     = nullptr; }
    if (g_model)   { llama_model_free(g_model);     g_model   = nullptr; }
    g_vocab = nullptr;
    g_n_past = 0;
    g_pending_token = LLAMA_TOKEN_NULL;
    g_utf8_buffer.clear();
}

void make_sampler(float temp, int top_k, float top_p) {
    if (g_sampler) llama_sampler_free(g_sampler);
    g_sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(g_sampler, llama_sampler_init_top_k(top_k));
    llama_sampler_chain_add(g_sampler, llama_sampler_init_top_p(top_p, 1));
    llama_sampler_chain_add(g_sampler, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(g_sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
}

}  // namespace

#define JNI_FN(name) Java_com_example_smartglassesproject_llm_LlamaNative_##name

extern "C" JNIEXPORT void JNICALL
JNI_FN(nativeInit)(JNIEnv * env, jobject, jstring native_lib_dir) {
    llama_log_set(log_callback, nullptr);
    mtmd_helper_log_set(log_callback, nullptr);
    // Loads the best CPU backend variant (dotprod / i8mm / sve ...) for this phone.
    std::string dir = jstr(env, native_lib_dir);
    ggml_backend_load_all_from_path(dir.c_str());
    llama_backend_init();
    LOGI("backend initialised from %s", dir.c_str());
}

// Returns null on success, or an error message.
extern "C" JNIEXPORT jstring JNICALL
JNI_FN(nativeLoad)(JNIEnv * env, jobject, jstring model_path, jstring mmproj_path,
                   jint n_ctx, jint n_threads) {
    free_all();
    const std::string model_p  = jstr(env, model_path);
    const std::string mmproj_p = jstr(env, mmproj_path);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    g_model = llama_model_load_from_file(model_p.c_str(), mparams);
    if (!g_model) return env->NewStringUTF("Failed to load the text model (.gguf)");
    g_vocab = llama_model_get_vocab(g_model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx;
    cparams.n_batch         = N_BATCH;
    cparams.n_ubatch        = N_BATCH;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) { free_all(); return env->NewStringUTF("Failed to create llama context"); }
    g_n_ctx = static_cast<int>(llama_n_ctx(g_ctx));

    if (!mmproj_p.empty()) {
        mtmd_context_params mtparams = mtmd_context_params_default();
        mtparams.use_gpu   = false;
        mtparams.n_threads = n_threads;
        mtparams.print_timings = false;
        mtparams.warmup = false;
        g_mtmd = mtmd_init_from_file(mmproj_p.c_str(), g_model, mtparams);
        if (!g_mtmd) { free_all(); return env->NewStringUTF("Failed to load the vision projector (mmproj .gguf)"); }
        if (!mtmd_support_vision(g_mtmd)) {
            free_all();
            return env->NewStringUTF("The mmproj file does not contain a vision encoder");
        }
    }

    make_sampler(1.0f, 64, 0.95f);  // Gemma 3 recommended sampling
    LOGI("model loaded, n_ctx=%d threads=%d vision=%d", g_n_ctx, n_threads, g_mtmd != nullptr);
    return nullptr;
}

extern "C" JNIEXPORT jboolean JNICALL
JNI_FN(nativeHasVision)(JNIEnv *, jobject) {
    return g_mtmd != nullptr;
}

extern "C" JNIEXPORT void JNICALL
JNI_FN(nativeSetSampling)(JNIEnv *, jobject, jfloat temp, jint top_k, jfloat top_p) {
    make_sampler(temp, top_k, top_p);
}

// Clears the conversation (KV cache).
extern "C" JNIEXPORT void JNICALL
JNI_FN(nativeReset)(JNIEnv *, jobject) {
    if (g_ctx) llama_memory_clear(llama_get_memory(g_ctx), true);
    if (g_sampler) llama_sampler_reset(g_sampler);
    g_n_past = 0;
    g_pending_token = LLAMA_TOKEN_NULL;
    g_utf8_buffer.clear();
}

// Processes one user turn (text + optional RGB image) and prepares generation.
// Returns null on success, or an error message.
extern "C" JNIEXPORT jstring JNICALL
JNI_FN(nativeStartTurn)(JNIEnv * env, jobject, jstring user_text, jbyteArray rgb,
                        jint width, jint height) {
    if (!g_ctx) return env->NewStringUTF("Model not loaded");
    const bool has_image = rgb != nullptr;
    if (has_image && !g_mtmd) return env->NewStringUTF("Image input needs the mmproj file loaded");

    g_pending_token = LLAMA_TOKEN_NULL;
    g_utf8_buffer.clear();
    g_stat_image_ms = 0.0;
    g_stat_prefill_ms = 0.0;
    g_stat_prompt_tokens = 0;

    // Gemma 3 chat format. The previous model turn ended on <end_of_turn>,
    // which was sampled but never decoded, so close it here.
    std::string prompt;
    if (g_n_past > 0) prompt += "<end_of_turn>\n";
    prompt += "<start_of_turn>user\n";
    if (has_image) {
        prompt += g_mtmd ? mtmd_default_marker() : "";
        prompt += "\n";
    }
    prompt += jstr(env, user_text);
    prompt += "<end_of_turn>\n<start_of_turn>model\n";

    const double t0 = now_ms();

    if (g_mtmd) {
        mtmd::bitmap_ptr bitmap;
        if (has_image) {
            jsize n = env->GetArrayLength(rgb);
            if (n != width * height * 3) return env->NewStringUTF("Bad image buffer size");
            std::vector<unsigned char> buf(n);
            env->GetByteArrayRegion(rgb, 0, n, reinterpret_cast<jbyte *>(buf.data()));
            bitmap.reset(mtmd_bitmap_init(width, height, buf.data()));
        }

        mtmd_input_text text{prompt.c_str(), prompt.size(), /*add_special=*/g_n_past == 0, /*parse_special=*/true};
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        const mtmd_bitmap * bitmaps[1] = {bitmap.get()};
        int32_t rc = mtmd_tokenize(g_mtmd, chunks.get(), &text, bitmaps, has_image ? 1 : 0);
        if (rc != 0) return env->NewStringUTF("Failed to tokenize prompt / image");

        const size_t n_tokens = mtmd_helper_get_n_tokens(chunks.get());
        if (g_n_past + (llama_pos) n_tokens + 8 >= g_n_ctx) {
            return env->NewStringUTF("Context window is full - start a new chat");
        }
        g_stat_prompt_tokens = static_cast<int>(n_tokens);

        const size_t n_chunks = mtmd_input_chunks_size(chunks.get());
        for (size_t i = 0; i < n_chunks; i++) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.get(), i);
            const bool is_image = mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_TEXT;
            const double tc = now_ms();
            llama_pos new_n_past = g_n_past;
            rc = mtmd_helper_eval_chunk_single(g_mtmd, g_ctx, chunk, g_n_past, 0, N_BATCH,
                                               /*logits_last=*/i == n_chunks - 1, &new_n_past);
            if (rc != 0) return env->NewStringUTF("Failed to evaluate prompt");
            g_n_past = new_n_past;
            if (is_image) g_stat_image_ms += now_ms() - tc;
        }
    } else {
        // Text-only path (no mmproj loaded).
        const bool add_bos = g_n_past == 0;
        int n = -llama_tokenize(g_vocab, prompt.c_str(), (int) prompt.size(), nullptr, 0, add_bos, true);
        std::vector<llama_token> toks(n);
        llama_tokenize(g_vocab, prompt.c_str(), (int) prompt.size(), toks.data(), n, add_bos, true);
        if (g_n_past + n + 8 >= g_n_ctx) return env->NewStringUTF("Context window is full - start a new chat");
        g_stat_prompt_tokens = n;
        for (int i = 0; i < n; i += N_BATCH) {
            int cnt = std::min(N_BATCH, n - i);
            if (llama_decode(g_ctx, llama_batch_get_one(toks.data() + i, cnt)) != 0) {
                return env->NewStringUTF("Failed to evaluate prompt");
            }
        }
        g_n_past += n;
    }

    g_stat_prefill_ms = now_ms() - t0;
    LOGI("prefill: %d tokens in %.0f ms (image %.0f ms), n_past=%d",
         g_stat_prompt_tokens, g_stat_prefill_ms, g_stat_image_ms, g_n_past);
    return nullptr;
}

// Generates the next token. Returns its UTF-8 bytes (may be empty while a
// multi-byte character is incomplete), or null when generation is finished.
extern "C" JNIEXPORT jbyteArray JNICALL
JNI_FN(nativeNextToken)(JNIEnv * env, jobject) {
    if (!g_ctx) return nullptr;

    // Feed the previously sampled token so the logits are for the next one.
    if (g_pending_token != LLAMA_TOKEN_NULL) {
        if (g_n_past + 1 >= g_n_ctx) { LOGI("context full"); return nullptr; }
        llama_token t = g_pending_token;
        g_pending_token = LLAMA_TOKEN_NULL;
        if (llama_decode(g_ctx, llama_batch_get_one(&t, 1)) != 0) {
            LOGE("decode failed");
            return nullptr;
        }
        g_n_past++;
    }

    const llama_token tok = llama_sampler_sample(g_sampler, g_ctx, -1);
    if (llama_vocab_is_eog(g_vocab, tok)) {
        // Flush whatever bytes are left.
        if (!g_utf8_buffer.empty()) {
            std::string rest;
            rest.swap(g_utf8_buffer);
            return to_jbytes(env, rest);
        }
        return nullptr;
    }
    g_pending_token = tok;

    char buf[256];
    int n = llama_token_to_piece(g_vocab, tok, buf, sizeof(buf), 0, false);
    if (n > 0) g_utf8_buffer.append(buf, n);

    const size_t ok = valid_utf8_prefix(g_utf8_buffer);
    std::string out = g_utf8_buffer.substr(0, ok);
    g_utf8_buffer.erase(0, ok);
    return to_jbytes(env, out);
}

// [imageEncodeMs, prefillMs, promptTokens, nPast, nCtx]
extern "C" JNIEXPORT jdoubleArray JNICALL
JNI_FN(nativeStats)(JNIEnv * env, jobject) {
    double v[5] = {g_stat_image_ms, g_stat_prefill_ms, (double) g_stat_prompt_tokens,
                   (double) g_n_past, (double) g_n_ctx};
    jdoubleArray arr = env->NewDoubleArray(5);
    env->SetDoubleArrayRegion(arr, 0, 5, v);
    return arr;
}

extern "C" JNIEXPORT void JNICALL
JNI_FN(nativeUnload)(JNIEnv *, jobject) {
    free_all();
}
