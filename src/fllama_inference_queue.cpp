#include "fllama_inference_queue.h"
#include "fllama_backends.h"
#include "fllama_internal.h"
#include "server-context.h"
#include "server-common.h"

#include "llama.cpp/common/common.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <optional>

int ServerManager::MODEL_INACTIVITY_TIMEOUT_SEC = 120;
int ServerManager::CLEANUP_INTERVAL_SEC = 30;

// ---------------------------------------------------------------------------
// loop_log_router
// ---------------------------------------------------------------------------
loop_log_router::subscription::subscription(loop_log_router &router,
                                            fllama_log_callback logger)
    : router_(router), logger_(logger) {
  if (!logger_) return;
  std::lock_guard<std::mutex> lk(router_.mutex_);
  router_.loggers_.push_back(logger_);
}

loop_log_router::subscription::~subscription() {
  if (!logger_) return;
  std::lock_guard<std::mutex> lk(router_.mutex_);
  auto &loggers = router_.loggers_;
  const auto it = std::find(loggers.begin(), loggers.end(), logger_);
  if (it != loggers.end()) loggers.erase(it);
}

void loop_log_router::add(int level, const char *text) {
  if (!text) return;
  std::lock_guard<std::mutex> lk(mutex_);
  if (level != GGML_LOG_LEVEL_CONT) level_ = level;
  // Not INFO: llama.cpp can log it for each batch.
  if (level_ != GGML_LOG_LEVEL_WARN && level_ != GGML_LOG_LEVEL_ERROR) return;
  line_ += text;
  for (size_t end; (end = line_.find('\n')) != std::string::npos;) {
    const std::string line = line_.substr(0, end);
    line_.erase(0, end + 1);
    if (line.empty()) continue;
    for (auto logger : loggers_) {
      logger(fllama_dart_string("[llama.cpp] " + line));
    }
  }
}

// ---------------------------------------------------------------------------
// ServerResources
// ---------------------------------------------------------------------------
ServerResources::~ServerResources() {
  shutting_down.store(true);
  if (srv_ctx) srv_ctx->terminate();
  if (loop_thread.joinable()) loop_thread.join();
}

// ---------------------------------------------------------------------------
// ServerManager
// ---------------------------------------------------------------------------
ServerManager::ServerManager() {
  cleanup_thread = std::thread(&ServerManager::cleanup_loop, this);
}

ServerManager::~ServerManager() {
  done.store(true, std::memory_order_release);
  cleanup_cond.notify_all();
  if (cleanup_thread.joinable()) cleanup_thread.join();

  // Join any remaining request threads.
  {
    std::lock_guard<std::mutex> lk(threads_lock);
    for (auto &[id, t] : request_threads)
      if (t.joinable()) t.join();
    request_threads.clear();
    for (auto &t : finished_threads)
      if (t.joinable()) t.join();
    finished_threads.clear();
  }

  // Destroy servers (destructors terminate + join loop threads).
  {
    std::unique_lock<std::shared_mutex> lk(servers_lock);
    servers.clear();
  }
}

// ---------------------------------------------------------------------------
static std::vector<int> spec_types(const common_params &params) {
  return {params.speculative.types.begin(), params.speculative.types.end()};
}

static bool params_match(const ServerResources &r,
                         const common_params &params) {
  return r.n_ctx        == params.n_ctx &&
         r.n_gpu_layers == params.n_gpu_layers &&
         r.n_threads       == params.cpuparams.n_threads &&
         r.n_threads_batch == params.cpuparams_batch.n_threads &&
         r.mmproj_path  == params.mmproj.path &&
         r.draft_path   == params.speculative.draft.mparams.path &&
         r.draft_n_max  == params.speculative.draft.n_max &&
         r.draft_p_min  == params.speculative.draft.p_min &&
         r.draft_types  == spec_types(params) &&
         r.devices      == params.devices;
}

// A context that a new request may use.
static bool reusable(const ServerResources &r, const common_params &params) {
  return !r.shutting_down.load() && !r.retiring.load() &&
         params_match(r, params);
}

ServerResources *
ServerManager::get_or_create(const std::string &model_path,
                             const common_params &params,
                             fllama_log_callback logger,
                             const std::function<bool()> &should_stop,
                             const status_callback &on_status) {
  bool reported_waiting = false;
  auto report_waiting = [&] {
    if (on_status && !reported_waiting) on_status("waiting", -1.0f);
    reported_waiting = true;
  };
  // Every load and every insert into [servers] holds model_load_mutex. So a
  // request that holds it and finds no context can load one: no other
  // request can insert one meanwhile.
  while (true) {
    // 1. Use a matching context, wait for a busy one, or remove an idle one.
    std::unique_ptr<ServerResources> old;
    {
      std::unique_lock<std::shared_mutex> lk(servers_lock);
      auto it = servers.find(model_path);
      if (it != servers.end()) {
        if (reusable(*it->second, params)) {
          auto *r = it->second.get();
          r->last_used = std::chrono::steady_clock::now();
          r->active_users.fetch_add(1);
          return r;
        }
        if (it->second->active_users.load() > 0) {
          // Other params, such as a new context size, or an unhealthy
          // context (Metal can leave a backend poisoned after a command
          // buffer OOM; llama.cpp needs a new backend to recover). Wait for
          // its requests to finish. A retiring context gets no new request,
          // so requests that come meanwhile cannot keep it busy.
          auto *busy = it->second.get();
          if (!busy->shutting_down.load()) busy->retiring.store(true);
          busy->retire_waiters++;
          std::cout << "[ServerManager] Waiting for running requests before "
                       "reloading: " << model_path << "\n";
          report_waiting();
          while (true) {
            auto cur = servers.find(model_path);
            // Another context there means [busy] is freed.
            const bool listed =
                cur != servers.end() && cur->second.get() == busy;
            if ((should_stop && should_stop()) || done.load()) {
              // No reload for this request. If no request still waits, the
              // context keeps its requests and gets new ones.
              if (listed && --busy->retire_waiters == 0 &&
                  !busy->shutting_down.load()) {
                busy->retiring.store(false);
              }
              return nullptr;
            }
            if (!listed) break;
            if (busy->active_users.load() == 0) {
              busy->retire_waiters--;
              break;
            }
            // Timed, so should_stop() is checked while a request runs.
            servers_idle.wait_for(lk, std::chrono::milliseconds(100));
          }
          continue; // The context may be gone, idle, or a match.
        }
        std::cout << "[ServerManager] "
                  << (it->second->shutting_down.load()
                          ? "Discarding unhealthy context: "
                          : "Params changed, recreating: ")
                  << model_path << "\n";
        // Move out, so the destructor runs outside the lock.
        old = std::move(it->second);
        servers.erase(it);
      }
    }
    old.reset(); // terminate + join

    // 2. Load. ggml Metal initialisation uses global state that is not safe
    // for concurrent model loads (the crash that overwrites the return
    // address with ASCII " using d" from a Metal log).
    const auto stopped = [&] {
      return (should_stop && should_stop()) || done.load();
    };
    std::unique_lock<std::timed_mutex> load_lk(model_load_mutex,
                                               std::try_to_lock);
    std::optional<float> reported_value;
    for (bool is_first = true; !load_lk.owns_lock(); is_first = false) {
      if (stopped()) return nullptr;
      std::optional<float> shared_value;
      {
        std::lock_guard<std::mutex> lk(loading_lock);
        if (loading && loading->model_path == model_path &&
            params_match(*loading, params)) {
          shared_value = loading_value;
        }
      }
      if (shared_value) {
        // This request will use the context that loads now.
        if (on_status && shared_value != reported_value) {
          on_status("loading", *shared_value);
        }
        reported_value = shared_value;
      } else if (!is_first) {
        // Not on the first pass: the other request may not have set [loading].
        report_waiting();
      }
      load_lk.try_lock_for(std::chrono::milliseconds(is_first ? 10 : 100));
    }
    if (stopped()) return nullptr;
    // llama.cpp reads the ggml backend list during the load. A GPU pack load
    // must not change it then (ADR 004, I9). Held until the server is
    // listed, so evict_all_idle() sees it.
    auto registry_lk = fllama_backends_registry_read_lock();
    {
      std::shared_lock<std::shared_mutex> lk(servers_lock);
      if (servers.count(model_path)) {
        // Another request loaded this model while this one waited. Use it,
        // or wait for it, from the top.
        continue;
      }
    }

    auto res = std::make_unique<ServerResources>();
    res->model_path = model_path;
    res->n_ctx        = params.n_ctx;
    res->n_gpu_layers = params.n_gpu_layers;
    res->n_threads       = params.cpuparams.n_threads;
    res->n_threads_batch = params.cpuparams_batch.n_threads;
    res->mmproj_path  = params.mmproj.path;
    res->draft_path   = params.speculative.draft.mparams.path;
    res->draft_n_max  = params.speculative.draft.n_max;
    res->draft_p_min  = params.speculative.draft.p_min;
    res->draft_types  = spec_types(params);
    res->devices      = params.devices;
    res->params = std::make_unique<common_params>(params);
    res->srv_ctx = std::make_unique<server_context>();
    res->routes =
        std::make_unique<server_routes>(*res->params, *res->srv_ctx);

    struct LoadingScope {
      ServerManager &m;
      LoadingScope(ServerManager &m, const ServerResources *res) : m(m) {
        std::lock_guard<std::mutex> lk(m.loading_lock);
        m.loading = res;
        m.loading_value = -1.0f;
      }
      ~LoadingScope() {
        std::lock_guard<std::mutex> lk(m.loading_lock);
        m.loading = nullptr;
      }
    } loading_scope(*this, res.get()); // After res: it ends first.

    res->srv_ctx->set_state_callback(
        [this, &on_status](server_state state, json payload) {
          if (state != SERVER_STATE_LOADING) return;
          // A drafter and an image projector load after the model, each
          // from 0. Their share of the load is not known.
          const bool is_model = payload.value("current", "") == "text_model";
          const float value = is_model ? payload.value("value", 0.0f) : -1.0f;
          {
            std::lock_guard<std::mutex> lk(loading_lock);
            loading_value = value;
          }
          if (on_status) on_status("loading", value);
        });
    res->srv_ctx->set_load_cancel_callback(stopped);
    if (!res->srv_ctx->load_model(*res->params)) {
      std::cerr << "[ServerManager] load_model "
                << (stopped() ? "cancelled: " : "failed: ") << model_path
                << "\n";
      return nullptr;
    }
    // The context outlives this request, and these callbacks do not.
    res->srv_ctx->set_state_callback({});
    res->srv_ctx->set_load_cancel_callback({});

    // As fllama's chat requests: the GGUF's recommended sampling.
    res->params->sampling =
        fllama_model_sampling(llama_get_model(res->srv_ctx->get_llama_context()));
    res->routes->update_meta(*res->srv_ctx);
    res->meta = std::make_unique<server_context_meta>(res->srv_ctx->get_meta());
    auto *ctx_ptr = res->srv_ctx.get();
    auto *loop_logs = &res->loop_logs;
    res->loop_thread = std::thread([ctx_ptr, loop_logs] {
      fllama_thread_log_scope scope(
          [loop_logs](enum ggml_log_level level, const char *text) {
            loop_logs->add(level, text);
            return false; // Also to stderr.
          });
      ctx_ptr->start_loop();
    });
    res->last_used    = std::chrono::steady_clock::now();
    res->active_users.store(1);

    std::unique_lock<std::shared_mutex> lk(servers_lock);
    auto *r = res.get();
    servers.emplace(model_path, std::move(res));
    std::cout << "[ServerManager] Created server_context: " << model_path
              << "\n";
    return r;
  }
}

void ServerManager::release(const std::string &model_path) {
  std::unique_ptr<ServerResources> to_free;
  {
    std::unique_lock<std::shared_mutex> lk(servers_lock);
    auto it = servers.find(model_path);
    if (it == servers.end()) {
      return;
    }

    const int previous_users = it->second->active_users.fetch_sub(1);
    if (previous_users <= 0) {
      it->second->active_users.store(0);
      return;
    }
    if (previous_users == 1) servers_idle.notify_all();

    it->second->last_used = std::chrono::steady_clock::now();
    if (previous_users == 1 && it->second->shutting_down.load()) {
      std::cout << "[ServerManager] Destroying unhealthy context: "
                << model_path << "\n";
      to_free = std::move(it->second);
      servers.erase(it);
    }
  }
  // Destructor runs outside the lock.
}

void ServerManager::mark_unhealthy(const std::string &model_path) {
  std::unique_ptr<ServerResources> to_free;
  {
    std::unique_lock<std::shared_mutex> lk(servers_lock);
    auto it = servers.find(model_path);
    if (it == servers.end()) {
      return;
    }

    it->second->shutting_down.store(true);
    it->second->last_used = std::chrono::steady_clock::now();
    if (it->second->active_users.load() == 0) {
      std::cout << "[ServerManager] Destroying unhealthy idle context: "
                << model_path << "\n";
      to_free = std::move(it->second);
      servers.erase(it);
    }
  }
  // Destructor runs outside the lock.
}

// ---------------------------------------------------------------------------
// Cancellation
// ---------------------------------------------------------------------------
bool ServerManager::evict_all_idle() {
  std::vector<std::unique_ptr<ServerResources>> old;
  {
    std::unique_lock<std::shared_mutex> lk(servers_lock);
    for (const auto &entry : servers) {
      if (entry.second->active_users.load() > 0) {
        return false;
      }
    }
    for (auto &entry : servers) {
      old.push_back(std::move(entry.second));
    }
    servers.clear();
  }
  if (!old.empty()) {
    std::cout << "[ServerManager] Unloaded " << old.size()
              << " idle model(s) to change backends\n";
  }
  old.clear(); // terminate + join, outside the lock
  return true;
}

void ServerManager::cancel(int rid) {
  std::lock_guard<std::mutex> lk(cancel_lock);
  cancelled.insert(rid);
}

bool ServerManager::is_cancelled(int rid) {
  std::lock_guard<std::mutex> lk(cancel_lock);
  return cancelled.count(rid);
}

void ServerManager::clear_cancel(int rid) {
  std::lock_guard<std::mutex> lk(cancel_lock);
  cancelled.erase(rid);
}

// ---------------------------------------------------------------------------
// Request thread tracking
// ---------------------------------------------------------------------------
void ServerManager::start_request_thread(std::function<void()> body) {
  std::lock_guard<std::mutex> lk(threads_lock);
  // Join any previously finished threads first.
  for (auto &ft : finished_threads)
    if (ft.joinable()) ft.join();
  finished_threads.clear();
  // The thread's unregister_request_thread() waits for threads_lock, so it
  // runs after the emplace.
  std::thread t(std::move(body));
  const auto id = t.get_id();
  request_threads.emplace(id, std::move(t));
}

void ServerManager::unregister_request_thread() {
  std::lock_guard<std::mutex> lk(threads_lock);
  auto it = request_threads.find(std::this_thread::get_id());
  if (it != request_threads.end()) {
    // Can't join here (we're ON that thread). Move to finished list.
    finished_threads.push_back(std::move(it->second));
    request_threads.erase(it);
  }
}

// ---------------------------------------------------------------------------
// Cleanup
// ---------------------------------------------------------------------------
void ServerManager::cleanup_loop() {
  while (!done.load(std::memory_order_acquire)) {
    std::vector<std::unique_ptr<ServerResources>> to_free;
    {
      std::unique_lock<std::shared_mutex> lk(servers_lock);
      cleanup_cond.wait_for(lk,
                            std::chrono::seconds(CLEANUP_INTERVAL_SEC),
                            [this] { return done.load(); });
      if (done.load()) break;

      auto now = std::chrono::steady_clock::now();
      std::vector<std::string> expired;
      for (auto &[path, r] : servers) {
        auto sec = std::chrono::duration_cast<std::chrono::seconds>(
                       now - r->last_used).count();
        if ((r->shutting_down.load() ||
             sec >= MODEL_INACTIVITY_TIMEOUT_SEC) &&
            r->active_users.load() == 0) {
          expired.push_back(path);
        }
      }
      for (auto &p : expired) {
        std::cout << "[ServerManager] Evicting: " << p << "\n";
        to_free.push_back(std::move(servers[p]));
        servers.erase(p);
      }
    }
    // Destructors run outside the lock.
  }
}
