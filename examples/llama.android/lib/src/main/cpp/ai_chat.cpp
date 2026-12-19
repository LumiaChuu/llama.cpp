#include <android/log.h>
#include <jni.h>
#include <iomanip>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <string>
#include <unistd.h>
#include <sampling.h>

#include "logging.h"
#include "chat.h"
#include "common.h"
#include "llama.h"

template<class T>
static std::string join(const std::vector<T> &values, const std::string &delim) {
    std::ostringstream str;
    for (size_t i = 0; i < values.size(); i++) {
        str << values[i];
        if (i < values.size() - 1) { str << delim; }
    }
    return str.str();
}

/**
 * LLama resources: context, model, batch and sampler
 */
constexpr int   N_THREADS_MIN           = 2;
constexpr int   N_THREADS_MAX           = 4;
constexpr int   N_THREADS_HEADROOM      = 2;

// Android phones are memory constrained. Keep the default context at 4096
// and use smaller logical batches so compute buffers stay bounded.
constexpr int   DEFAULT_CONTEXT_SIZE    = 4096;
constexpr int   OVERFLOW_HEADROOM       = 4;
constexpr int   BATCH_SIZE              = 256;
constexpr float DEFAULT_SAMPLER_TEMP    = 0.3f;

static llama_model                      * g_model;
static llama_context                    * g_context;
static common_batch                       g_batch;
static common_chat_templates_ptr          g_chat_templates;
static common_sampler                   * g_sampler;
static std::atomic<bool>                  g_cancel_requested{false};

static bool abort_generation_callback(void * /*data*/) {
    return g_cancel_requested.load(std::memory_order_relaxed);
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_init(JNIEnv *env, jobject /*unused*/, jstring nativeLibDir) {
    // Set llama log handler to Android
    llama_log_set(aichat_android_log_callback, nullptr);

    // Loading all CPU backend variants
    const auto *path_to_backend = env->GetStringUTFChars(nativeLibDir, 0);
    LOGi("Loading backends from %s", path_to_backend);
    ggml_backend_load_all_from_path(path_to_backend);
    env->ReleaseStringUTFChars(nativeLibDir, path_to_backend);

    // Initialize backends
    llama_backend_init();
    LOGi("Backend initiated; Log handler set.");
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_load(JNIEnv *env, jobject, jstring jmodel_path) {
    llama_model_params model_params = llama_model_default_params();
    // Extra CPU buffers (KleidiAI / tensor repack) copy gigabytes of weights
    // into anonymous memory and make model loading OOM on 8 GB phones. Mmap
    // the GGUF directly instead and let the runtime pack paid per op.
    model_params.use_extra_bufts = false;

    const auto *model_path = env->GetStringUTFChars(jmodel_path, 0);
    LOGd("%s: Loading model from: \n%s\n", __func__, model_path);

    auto *model = llama_model_load_from_file(model_path, model_params);
    env->ReleaseStringUTFChars(jmodel_path, model_path);
    if (!model) {
        return 1;
    }
    g_model = model;
    return 0;
}

static llama_context *init_context(llama_model *model, const int n_ctx = DEFAULT_CONTEXT_SIZE) {
    if (!model) {
        LOGe("%s: model cannot be null", __func__);
        return nullptr;
    }

    // Multi-threading setup
    const int n_threads = std::max(N_THREADS_MIN, std::min(N_THREADS_MAX,
                                                     (int) sysconf(_SC_NPROCESSORS_ONLN) -
                                                     N_THREADS_HEADROOM));
    LOGi("%s: Using %d threads", __func__, n_threads);

    // Context parameters setup
    llama_context_params ctx_params = llama_context_default_params();
    const int trained_context_size = llama_model_n_ctx_train(model);
    if (n_ctx > trained_context_size) {
        LOGw("%s: Model was trained with only %d context size! Enforcing %d context size...",
             __func__, trained_context_size, n_ctx);
    }
    ctx_params.n_ctx = n_ctx;
    ctx_params.n_batch = BATCH_SIZE;
    ctx_params.n_ubatch = BATCH_SIZE;
    // Q8_0 KV cache roughly halves context memory on mobile with negligible
    // quality impact for companion chat, leaving headroom for the model mmap.
    ctx_params.type_k = GGML_TYPE_Q8_0;
    ctx_params.type_v = GGML_TYPE_Q8_0;
    ctx_params.n_threads = n_threads;
    ctx_params.n_threads_batch = n_threads;
    auto *context = llama_init_from_model(g_model, ctx_params);
    if (context == nullptr) {
        LOGe("%s: llama_init_from_model() returned null)", __func__);
    }
    return context;
}

static common_sampler *new_sampler(float temp) {
    common_params_sampling sparams;
    sparams.temp = temp;
    return common_sampler_init(g_model, sparams);
}

static int reset_sampler() {
    if (g_sampler) {
        common_sampler_free(g_sampler);
        g_sampler = nullptr;
    }
    g_sampler = new_sampler(DEFAULT_SAMPLER_TEMP);
    return g_sampler ? 0 : 1;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_prepare(JNIEnv * /*env*/, jobject /*unused*/) {
    auto *context = init_context(g_model);
    if (!context) { return 1; }
    g_context = context;
    g_cancel_requested.store(false, std::memory_order_relaxed);
    llama_set_abort_callback(g_context, abort_generation_callback, nullptr);
    g_batch = common_batch(context);
    g_chat_templates = common_chat_templates_init(g_model, "");
    if (reset_sampler() != 0) {
        LOGe("%s: Failed to create sampler", __func__);
        return 2;
    }
    return 0;
}

static std::string get_backend() {
    std::vector<std::string> backends;
    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        auto *reg = ggml_backend_reg_get(i);
        std::string name = ggml_backend_reg_name(reg);
        if (name != "CPU") {
            backends.push_back(ggml_backend_reg_name(reg));
        }
    }
    return backends.empty() ? "CPU" : join(backends, ",");
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_systemInfo(JNIEnv *env, jobject /*unused*/) {
    return env->NewStringUTF(llama_print_system_info());
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_benchModel(JNIEnv *env, jobject /*unused*/, jint pp, jint tg,
                                                      jint pl, jint nr) {
    auto *context = init_context(g_model, pp);
    if (!context) {
        const auto *const err_msg = "Fail to init_context! Bench aborted.";
        LOGe(err_msg);
        return env->NewStringUTF(err_msg);
    }

    auto pp_avg = 0.0;
    auto tg_avg = 0.0;
    auto pp_std = 0.0;
    auto tg_std = 0.0;

    const uint32_t n_ctx = llama_n_ctx(context);
    LOGi("n_ctx = %d", n_ctx);

    int i, j;
    int nri;
    for (nri = 0; nri < nr; nri++) {
        LOGi("Benchmark prompt processing (pp = %d)", pp);

        common_batch batch(context);

        const int n_tokens = pp;
        for (i = 0; i < n_tokens; i++) {
            batch.add(0, i, 0, false);
        }

        batch.set_output(batch.size() - 1, true);
        llama_memory_clear(llama_get_memory(context), false);

        const auto t_pp_start = ggml_time_us();
        if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOGe("llama_decode() failed during prompt processing");
        }
        const auto t_pp_end = ggml_time_us();

        // bench text generation

        LOGi("Benchmark text generation (tg = %d)", tg);

        llama_memory_clear(llama_get_memory(context), false);
        const auto t_tg_start = ggml_time_us();
        for (i = 0; i < tg; i++) {
            batch.clear();
            for (j = 0; j < pl; j++) {
                batch.add(0, i, j, true);
            }

            if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOGe("llama_decode() failed during text generation");
            }
        }
        const auto t_tg_end = ggml_time_us();

        llama_memory_clear(llama_get_memory(context), false);

        const auto t_pp = double(t_pp_end - t_pp_start) / 1000000.0;
        const auto t_tg = double(t_tg_end - t_tg_start) / 1000000.0;

        const auto speed_pp = double(pp) / t_pp;
        const auto speed_tg = double(pl * tg) / t_tg;

        pp_avg += speed_pp;
        tg_avg += speed_tg;

        pp_std += speed_pp * speed_pp;
        tg_std += speed_tg * speed_tg;

        LOGi("pp %f t/s, tg %f t/s", speed_pp, speed_tg);
    }

    llama_free(context);

    pp_avg /= double(nr);
    tg_avg /= double(nr);

    if (nr > 1) {
        pp_std = sqrt(pp_std / double(nr - 1) - pp_avg * pp_avg * double(nr) / double(nr - 1));
        tg_std = sqrt(tg_std / double(nr - 1) - tg_avg * tg_avg * double(nr) / double(nr - 1));
    } else {
        pp_std = 0;
        tg_std = 0;
    }

    char model_desc[128];
    llama_model_desc(g_model, model_desc, sizeof(model_desc));

    const auto model_size = double(llama_model_size(g_model)) / 1024.0 / 1024.0 / 1024.0;
    const auto model_n_params = double(llama_model_n_params(g_model)) / 1e9;

    const auto backend = get_backend();
    std::stringstream result;
    result << std::setprecision(3);
    result << "| model | size | params | backend | test | t/s |\n";
    result << "| --- | --- | --- | --- | --- | --- |\n";
    result << "| " << model_desc << " | " << model_size << "GiB | " << model_n_params << "B | "
           << backend << " | pp " << pp << " | " << pp_avg << " ± " << pp_std << " |\n";
    result << "| " << model_desc << " | " << model_size << "GiB | " << model_n_params << "B | "
           << backend << " | tg " << tg << " | " << tg_avg << " ± " << tg_std << " |\n";
    return env->NewStringUTF(result.str().c_str());
}


/**
 * Completion loop's long-term states:
 * - chat management
 * - position tracking
 */
constexpr const char *ROLE_SYSTEM       = "system";
constexpr const char *ROLE_USER         = "user";
constexpr const char *ROLE_ASSISTANT    = "assistant";
constexpr size_t       MAX_CHAT_MESSAGES = 24;

static std::vector<common_chat_msg> chat_msgs;
static llama_pos system_prompt_position = 0;
static llama_pos current_position = 0;
static int remaining_generation_tokens = 0;
static std::string cached_token_chars;
static std::ostringstream assistant_ss;

static void reset_short_term_states() {
    remaining_generation_tokens = 0;
    cached_token_chars.clear();
    assistant_ss.str("");
    assistant_ss.clear();
}

static void reset_long_term_states(const bool clear_kv_cache = true) {
    chat_msgs.clear();
    system_prompt_position = 0;
    current_position = 0;

    if (clear_kv_cache && g_context) {
        llama_memory_clear(llama_get_memory(g_context), false);
    }
}

static void trim_chat_history() {
    if (chat_msgs.size() <= MAX_CHAT_MESSAGES) return;

    size_t system_count = 0;
    while (system_count < chat_msgs.size() && chat_msgs[system_count].role == ROLE_SYSTEM) {
        system_count++;
    }
    const size_t max_non_system = MAX_CHAT_MESSAGES > system_count
        ? MAX_CHAT_MESSAGES - system_count
        : 0;
    const size_t non_system = chat_msgs.size() - system_count;
    if (non_system <= max_non_system) return;
    const size_t drop = non_system - max_non_system;
    chat_msgs.erase(chat_msgs.begin() + (std::ptrdiff_t) system_count,
                    chat_msgs.begin() + (std::ptrdiff_t) (system_count + drop));
}

/**
 * Discards the older half of tokens after the preserved system prompt and
 * moves the remaining KV entries + global position together. Called only
 * between decoded batches so callers never submit stale positions.
 */
static bool shift_context() {
    if (!g_context) return false;
    const int n_available = (int) (current_position - system_prompt_position);
    if (n_available <= 0) return false;

    const int n_discard = std::max(1, n_available / 2);
    auto * memory = llama_get_memory(g_context);
    llama_memory_seq_rm(memory, 0, system_prompt_position, system_prompt_position + n_discard);
    llama_memory_seq_add(memory, 0, system_prompt_position + n_discard, current_position, -n_discard);
    current_position -= n_discard;
    LOGi("%s: discarded %d tokens, current position %d", __func__, n_discard, (int) current_position);
    return true;
}

static std::string chat_add_and_format(const std::string &role, const std::string &content) {
    common_chat_msg new_msg;
    new_msg.role = role;
    new_msg.content = content;
    auto formatted = common_chat_format_single(
            g_chat_templates.get(), chat_msgs, new_msg, role == ROLE_USER, /* use_jinja */ false);
    chat_msgs.push_back(new_msg);
    trim_chat_history();
    LOGd("%s: formatted %s message (%zu chars)", __func__, role.c_str(), formatted.size());
    return formatted;
}

static void chat_add_assistant_without_formatting(const std::string &content) {
    common_chat_msg new_msg;
    new_msg.role = ROLE_ASSISTANT;
    new_msg.content = content;
    chat_msgs.push_back(new_msg);
    trim_chat_history();
    LOGd("%s: recorded assistant message (%zu chars)", __func__, content.size());
}

/**
 * Decodes tokens in bounded batches using the shared context position. The
 * position is the single source of truth: after a context shift, remaining
 * tokens are placed at the shifted position instead of a stale start_pos.
 * Returns 0 on success, 1 on decode error, 3 when cancelled.
 */
static int decode_tokens_in_batches(
        llama_context *context,
        common_batch &batch,
        const llama_tokens &tokens,
        const bool compute_last_logit = false) {
    if (tokens.empty()) return 0;
    const int max_pos = DEFAULT_CONTEXT_SIZE - OVERFLOW_HEADROOM;
    const int total = (int) tokens.size();
    int i = 0;
    while (i < total) {
        if (g_cancel_requested.load(std::memory_order_relaxed)) {
            LOGi("%s: generation cancelled", __func__);
            return 3;
        }
        if (current_position >= max_pos) {
            if (!shift_context()) {
                LOGe("%s: context is full and cannot be shifted", __func__);
                return 1;
            }
        }
        int capacity = max_pos - (int) current_position;
        if (capacity <= 0) {
            if (!shift_context()) {
                LOGe("%s: context capacity exhausted", __func__);
                return 1;
            }
            capacity = max_pos - (int) current_position;
            if (capacity <= 0) return 1;
        }

        const int cur_batch_size = std::min({BATCH_SIZE, total - i, capacity});
        batch.clear();
        for (int j = 0; j < cur_batch_size; j++) {
            const llama_token token_id = tokens[i + j];
            const llama_pos position = current_position + j;
            const bool want_logit = compute_last_logit && (i + j == total - 1);
            batch.add(token_id, position, 0, want_logit);
        }

        const int decode_result = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (decode_result != 0) {
            if (g_cancel_requested.load(std::memory_order_relaxed)) {
                LOGi("%s: decode aborted by cancellation", __func__);
                return 3;
            }
            LOGe("%s: llama_decode failed w/ %d", __func__, decode_result);
            return 1;
        }
        current_position += cur_batch_size;
        i += cur_batch_size;
    }
    return 0;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_processSystemPrompt(
        JNIEnv *env,
        jobject /*unused*/,
        jstring jsystem_prompt
) {
    g_cancel_requested.store(false, std::memory_order_relaxed);
    reset_long_term_states();
    reset_short_term_states();
    if (reset_sampler() != 0) {
        LOGe("%s: Failed to reset sampler", __func__);
        return 4;
    }

    const auto *system_prompt = env->GetStringUTFChars(jsystem_prompt, nullptr);
    if (!system_prompt) return 1;
    std::string formatted_system_prompt(system_prompt);
    env->ReleaseStringUTFChars(jsystem_prompt, system_prompt);

    const bool has_chat_template = common_chat_templates_was_explicit(g_chat_templates.get());
    if (has_chat_template) {
        formatted_system_prompt = chat_add_and_format(ROLE_SYSTEM, formatted_system_prompt);
    }

    auto system_tokens = common_tokenize(g_context, formatted_system_prompt,
                                         has_chat_template, has_chat_template);
    LOGd("%s: tokenized %d system tokens", __func__, (int) system_tokens.size());

    const int max_batch_size = DEFAULT_CONTEXT_SIZE - OVERFLOW_HEADROOM;
    if ((int) system_tokens.size() > max_batch_size) {
        LOGe("%s: System prompt too long for context! %d tokens, max: %d",
             __func__, (int) system_tokens.size(), max_batch_size);
        return 1;
    }

    const int result = decode_tokens_in_batches(g_context, g_batch, system_tokens, false);
    if (result == 3) return 3;
    if (result != 0) {
        LOGe("%s: Failed to decode system prompt", __func__);
        return 2;
    }

    system_prompt_position = current_position;
    return 0;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_processUserPrompt(
        JNIEnv *env,
        jobject /*unused*/,
        jstring juser_prompt,
        jint n_predict
) {
    g_cancel_requested.store(false, std::memory_order_relaxed);
    reset_short_term_states();

    const auto *user_prompt = env->GetStringUTFChars(juser_prompt, nullptr);
    if (!user_prompt) return 1;
    std::string formatted_user_prompt(user_prompt);
    env->ReleaseStringUTFChars(juser_prompt, user_prompt);

    const bool has_chat_template = common_chat_templates_was_explicit(g_chat_templates.get());
    if (has_chat_template) {
        formatted_user_prompt = chat_add_and_format(ROLE_USER, formatted_user_prompt);
    }

    auto user_tokens = common_tokenize(g_context, formatted_user_prompt,
                                       has_chat_template, has_chat_template);
    const int max_batch_size = DEFAULT_CONTEXT_SIZE - OVERFLOW_HEADROOM;
    if ((int) user_tokens.size() > max_batch_size) {
        const int skipped_tokens = (int) user_tokens.size() - max_batch_size;
        user_tokens.erase(user_tokens.begin(), user_tokens.begin() + skipped_tokens);
        LOGw("%s: User prompt too long! Kept the newest %d tokens, skipped %d oldest tokens",
             __func__, max_batch_size, skipped_tokens);
    }
    LOGd("%s: tokenized %d user tokens", __func__, (int) user_tokens.size());

    const int result = decode_tokens_in_batches(g_context, g_batch, user_tokens, true);
    if (result == 3) return 3;
    if (result != 0) {
        LOGe("%s: Failed to decode user prompt", __func__);
        return 2;
    }

    remaining_generation_tokens = std::max(0, (int) n_predict);
    return 0;
}

static bool is_valid_utf8(const char *string) {
    if (!string) { return true; }

    const auto *bytes = (const unsigned char *) string;
    int num;

    while (*bytes != 0x00) {
        if ((*bytes & 0x80) == 0x00) {
            // U+0000 to U+007F
            num = 1;
        } else if ((*bytes & 0xE0) == 0xC0) {
            // U+0080 to U+07FF
            num = 2;
        } else if ((*bytes & 0xF0) == 0xE0) {
            // U+0800 to U+FFFF
            num = 3;
        } else if ((*bytes & 0xF8) == 0xF0) {
            // U+10000 to U+10FFFF
            num = 4;
        } else {
            return false;
        }

        bytes += 1;
        for (int i = 1; i < num; ++i) {
            if ((*bytes & 0xC0) != 0x80) {
                return false;
            }
            bytes += 1;
        }
    }
    return true;
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_generateNextToken(
        JNIEnv *env,
        jobject /*unused*/
) {
    if (remaining_generation_tokens <= 0) {
        LOGi("%s: stopped after reaching predict token budget", __func__);
        return nullptr;
    }
    if (g_cancel_requested.load(std::memory_order_relaxed)) {
        LOGi("%s: stopped by cancellation", __func__);
        return nullptr;
    }

    const int max_pos = DEFAULT_CONTEXT_SIZE - OVERFLOW_HEADROOM;
    if (current_position >= max_pos) {
        if (!shift_context()) {
            LOGw("%s: cannot shift context; stopping generation", __func__);
            return nullptr;
        }
    }

    const auto new_token_id = common_sampler_sample(g_sampler, g_context, -1);
    common_sampler_accept(g_sampler, new_token_id, true);

    g_batch.clear();
    g_batch.add(new_token_id, current_position, 0, true);
    if (llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch.get()) != 0) {
        LOGe("%s: llama_decode failed for generated token", __func__);
        return nullptr;
    }

    current_position++;
    remaining_generation_tokens--;

    if (llama_vocab_is_eog(llama_model_get_vocab(g_model), new_token_id)) {
        LOGd("%s: EOG reached", __func__);
        chat_add_assistant_without_formatting(assistant_ss.str());
        return nullptr;
    }

    auto new_token_chars = common_token_to_piece(g_context, new_token_id);
    cached_token_chars += new_token_chars;

    jstring result = nullptr;
    if (is_valid_utf8(cached_token_chars.c_str())) {
        result = env->NewStringUTF(cached_token_chars.c_str());
        assistant_ss << cached_token_chars;
        cached_token_chars.clear();
    } else {
        // Hold an incomplete UTF-8 sequence until the next token completes it.
        result = env->NewStringUTF("");
    }
    return result;
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_nativeCancelGeneration(JNIEnv * /*unused*/, jobject /*unused*/) {
    g_cancel_requested.store(true, std::memory_order_relaxed);
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_nativeResetConversation(JNIEnv * /*unused*/, jobject /*unused*/) {
    if (!g_context) return 1;
    g_cancel_requested.store(false, std::memory_order_relaxed);

    // Keep the system prompt KV cache and forget all conversation tokens.
    const llama_pos keep = std::max<llama_pos>(0, system_prompt_position);
    llama_memory_seq_rm(llama_get_memory(g_context), 0, keep, -1);
    current_position = keep;
    chat_msgs.erase(
        std::remove_if(chat_msgs.begin(), chat_msgs.end(), [](const common_chat_msg & msg) {
            return msg.role != ROLE_SYSTEM;
        }),
        chat_msgs.end());
    reset_short_term_states();
    return reset_sampler() == 0 ? 0 : 2;
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_unload(JNIEnv * /*unused*/, jobject /*unused*/) {
    g_cancel_requested.store(true, std::memory_order_relaxed);
    if (g_context) {
        reset_long_term_states();
    } else {
        chat_msgs.clear();
        system_prompt_position = 0;
        current_position = 0;
    }
    reset_short_term_states();

    if (g_sampler) {
        common_sampler_free(g_sampler);
        g_sampler = nullptr;
    }
    g_chat_templates.reset();
    g_batch = common_batch();
    if (g_context) {
        llama_free(g_context);
        g_context = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_cancel_requested.store(false, std::memory_order_relaxed);
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_shutdown(JNIEnv *, jobject /*unused*/) {
    llama_backend_free();
}
