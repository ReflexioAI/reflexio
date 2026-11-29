# Configuration cache ownership

`get_reflexio()` and `get_cached_request_context()` share construction,
invalidation fencing and organization/storage-directory isolation. Existing
borrowers retain their objects when an entry is evicted; eviction does not close
clients that another request may still use.

Cross-request reuse requires a revision captured before configuration loading
and a successful equal current revision. A failed hit probe triggers a fresh
load. If that load fails, its error propagates rather than returning old policy.
An adapter whose `get_version()` returns `None` still works, but each caller loads
current configuration without caching it. Implement revision probing to obtain
safe reuse. Failed construction-time probes likewise remain uncached.

Instances turn over after an hour and capture model and prompt defaults that
have no organization revision. Cross-request reuse still requires a matching
version. Cached contexts share immutable prompt assets and account for the
estimated bytes of their retained configurations, including the current
project overlay. Each admission or weight update uses observed spare host
and cgroup memory as its retention budget. File-backed SQLite also reserves
descriptor headroom based on the process soft limit and live descriptor use.
A database opened in WAL mode can retain the main, WAL and shared-memory
files. Under descriptor pressure, the process collects unreachable SQLite
connections before a cold open and after eviction. Eviction releases the cache's reference and preserves active borrowers. Diagnostics report entry count,
retained bytes and the turnover bound. Remove the retired
`REFLEXIO_CACHE_MAX_SIZE` variable from startup configuration.

Regression coverage includes failed/unsupported probes, failed refresh and
recovery, real file-backed configuration through the HTTP route, concurrent
construction/invalidation, search deadlines and bounded capacity. No paid model
or remote database is needed for this cache contract.
