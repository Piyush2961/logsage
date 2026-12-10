"""Generate realistic synthetic CI failure logs into ``data/sample_logs/``.

Each scenario is a known failure with a known category, root cause and fix. The generator
wraps the failure in realistic noise (ANSI colours, timestamps, pip/docker progress bars,
hundreds of passing tests, repeated warnings) so the cleaner/extractor in phase 2 has
something real to chew on. Output is deterministic (fixed seed).

``manifest.jsonl`` records the ground truth for each generated file. It is *synthetic*
ground truth: the hand-labelled eval set (``data/eval/labeled.jsonl``) should come from
real failures you trigger yourself (see the project brief, section 7).

Usage: ``uv run python scripts/generate_sample_logs.py [--out data/sample_logs]``
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

SEED = 2961
RED, GREEN, YELLOW, CYAN, BOLD, RESET = (
    "\x1b[31m",
    "\x1b[32m",
    "\x1b[33m",
    "\x1b[36m",
    "\x1b[1m",
    "\x1b[0m",
)


@dataclass(frozen=True)
class Scenario:
    name: str
    source: str  # jenkins | github | orchestrix
    category: str
    root_cause: str
    fix: str
    key_line: str  # the main error message; must appear verbatim within a log line
    block: str  # the failure block (multi-line); must contain key_line
    exit_code: int = 1
    large: bool = False  # pad to ~10k lines to exercise extraction


# --------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------

PY_TB = "Traceback (most recent call last):"

SCENARIOS: list[Scenario] = [
    # ---------------- infrastructure ----------------
    Scenario(
        "redis_connection_refused",
        "orchestrix",
        "infrastructure",
        "Redis container on the CI host was not running, so the worker could not connect.",
        "Restart the redis service on the runner; add a readiness check before the test stage.",
        "redis.exceptions.ConnectionError: Error 111 connecting to redis:6379. Connection refused.",
        f"""{PY_TB}
  File "/opt/orchestrix/.venv/lib/python3.12/site-packages/redis/connection.py", line 357, in connect
    sock = self.retry.call_with_retry(
  File "/opt/orchestrix/.venv/lib/python3.12/site-packages/redis/connection.py", line 699, in _connect
    raise err
ConnectionRefusedError: [Errno 111] Connection refused

During handling of the above exception, another exception occurred:

{PY_TB}
  File "/opt/orchestrix/src/orchestrix/worker/consumer.py", line 88, in run
    batch = await self.queue.read_group(self.group, self.name, count=10)
  File "/opt/orchestrix/src/orchestrix/queue/redis_streams.py", line 54, in read_group
    return await self._redis.xreadgroup(group, consumer, {{self.stream: ">"}}, count=count)
redis.exceptions.ConnectionError: Error 111 connecting to redis:6379. Connection refused.""",
        large=True,
    ),
    Scenario(
        "disk_full_docker_build",
        "jenkins",
        "infrastructure",
        "Jenkins agent ran out of disk space while building the Docker image.",
        "Run `docker system prune -af` on the agent and add a disk-usage cleanup job.",
        "failed to copy files: copy file range failed: no space left on device",
        """#14 [builder 6/9] COPY . /app
#14 ERROR: failed to copy files: copy file range failed: no space left on device
------
 > [builder 6/9] COPY . /app:
------
Dockerfile:18
--------------------
  16 |     RUN pip install --no-cache-dir -r requirements.txt
  17 |
  18 | >>> COPY . /app
  19 |     RUN python -m compileall /app
--------------------
ERROR: failed to solve: failed to copy files: copy file range failed: no space left on device
failed to copy files: copy file range failed: no space left on device""",
    ),
    Scenario(
        "dns_resolution_pypi",
        "github",
        "infrastructure",
        "The runner could not resolve pypi.org (transient DNS outage on the runner network).",
        "Re-run the job; if it persists, configure a pip mirror or retry with backoff.",
        "ERROR: Could not find a version that satisfies the requirement httpx>=0.27 (from versions: none)",
        """WARNING: Retrying (Retry(total=4, connect=None, read=None, redirect=None, status=None)) after connection broken by 'NewConnectionError('<pip._vendor.urllib3.connection.HTTPSConnection object at 0x7f3a2c1b9d50>: Failed to establish a new connection: [Errno -3] Temporary failure in name resolution')': /simple/httpx/
WARNING: Retrying (Retry(total=3, connect=None, read=None, redirect=None, status=None)) after connection broken by 'NewConnectionError('<pip._vendor.urllib3.connection.HTTPSConnection object at 0x7f3a2c1ba110>: Failed to establish a new connection: [Errno -3] Temporary failure in name resolution')': /simple/httpx/
ERROR: Could not find a version that satisfies the requirement httpx>=0.27 (from versions: none)
ERROR: No matching distribution found for httpx>=0.27""",
    ),
    Scenario(
        "oom_killed_worker",
        "jenkins",
        "infrastructure",
        "The test process was killed by the kernel OOM killer on a 4 GB agent.",
        "Move the job to a larger agent label or reduce pytest-xdist workers (-n 2).",
        "make: *** [Makefile:41: test] Killed",
        """[gw3] node down: Not properly terminated
replacing crashed worker gw3
[gw1] node down: Not properly terminated
replacing crashed worker gw1
Killed
make: *** [Makefile:41: test] Killed
dmesg: Out of memory: Killed process 48211 (python) total-vm:5123400kB, anon-rss:3801224kB""",
        exit_code=137,
        large=True,
    ),
    Scenario(
        "docker_pull_rate_limit",
        "github",
        "infrastructure",
        "Docker Hub anonymous pull rate limit was hit on the shared runner IP.",
        "Authenticate to Docker Hub in the workflow or pull from the GHCR mirror.",
        "Error response from daemon: toomanyrequests: You have reached your pull rate limit.",
        """Unable to find image 'mongo:7.0' locally
docker: Error response from daemon: toomanyrequests: You have reached your pull rate limit. You may increase the limit by authenticating and upgrading: https://www.docker.com/increase-rate-limit.
See 'docker run --help'.
Error response from daemon: toomanyrequests: You have reached your pull rate limit.""",
        exit_code=125,
    ),
    Scenario(
        "mongo_server_selection_timeout",
        "orchestrix",
        "infrastructure",
        "MongoDB service was unreachable from the worker (container not started).",
        "Start the mongo service in docker-compose and wait for its healthcheck before running.",
        "pymongo.errors.ServerSelectionTimeoutError: mongo:27017: [Errno 111] Connection refused, Timeout: 30s",
        f"""{PY_TB}
  File "/opt/orchestrix/src/orchestrix/storage/mongo.py", line 41, in save_result
    await self._col.insert_one(doc)
  File "/opt/orchestrix/.venv/lib/python3.12/site-packages/motor/core.py", line 1120, in insert_one
    return await self._run(...)
  File "/opt/orchestrix/.venv/lib/python3.12/site-packages/pymongo/topology.py", line 259, in _select_servers_loop
    raise ServerSelectionTimeoutError(
pymongo.errors.ServerSelectionTimeoutError: mongo:27017: [Errno 111] Connection refused, Timeout: 30s, Topology Description: <TopologyDescription id: 6650f1c2a8e4, topology_type: Unknown, servers: [<ServerDescription ('mongo', 27017) server_type: Unknown, rtt: None, error=AutoReconnect('mongo:27017: [Errno 111] Connection refused')>]>""",
    ),
    Scenario(
        "jenkins_agent_disconnected",
        "jenkins",
        "infrastructure",
        "The Jenkins agent lost its connection to the controller mid-build.",
        "Check agent health/network; re-run on a different agent.",
        'hudson.remoting.ChannelClosedException: Channel "hudson.remoting.Channel@5b1e3a:agent-linux-07": Remote call on agent-linux-07 failed. The channel is closing down or has closed down',
        """FATAL: command execution failed
hudson.remoting.ChannelClosedException: Channel "hudson.remoting.Channel@5b1e3a:agent-linux-07": Remote call on agent-linux-07 failed. The channel is closing down or has closed down
\tat hudson.remoting.Channel.call(Channel.java:1009)
\tat hudson.Launcher$RemoteLauncher.launch(Launcher.java:1121)
\tat hudson.Launcher$ProcStarter.join(Launcher.java:526)
\tat hudson.tasks.CommandInterpreter.perform(CommandInterpreter.java:131)
Caused by: java.nio.channels.ClosedChannelException
\tat org.jenkinsci.remoting.protocol.NetworkLayer.onRecvClosed(NetworkLayer.java:155)
Build step 'Execute shell' marked build as failure""",
    ),
    Scenario(
        "git_clone_timeout",
        "jenkins",
        "infrastructure",
        "Git fetch from GitHub timed out (network slowness on the agent).",
        "Re-run; enable shallow clone and increase the checkout timeout.",
        "ERROR: Timeout after 10 minutes",
        """ > git fetch --tags --force --progress -- https://github.com/acme/orchestrix.git +refs/heads/*:refs/remotes/origin/* # timeout=10
ERROR: Timeout after 10 minutes
ERROR: Error fetching remote repo 'origin'
hudson.plugins.git.GitException: Failed to fetch from https://github.com/acme/orchestrix.git
\tat hudson.plugins.git.GitSCM.fetchFrom(GitSCM.java:1003)
\tat hudson.plugins.git.GitSCM.retrieveChanges(GitSCM.java:1245)
Caused by: hudson.plugins.git.GitException: Command "git fetch --tags --force --progress" returned status code 143:
stderr: error: RPC failed; curl 56 GnuTLS recv error (-9): A TLS packet with unexpected length was received.""",
    ),
    # ---------------- flaky_test ----------------
    Scenario(
        "selenium_element_timeout",
        "jenkins",
        "flaky_test",
        "UI test waits 5s for the dashboard to render; it intermittently takes longer under load.",
        "Use an explicit wait on the element's visibility with a 20s timeout instead of a fixed wait.",
        "selenium.common.exceptions.TimeoutException: Message: Element <div id='run-table'> not visible after 5s",
        f"""tests/ui/test_dashboard.py::test_run_table_renders FAILED
{PY_TB}
  File "/workspace/tests/ui/test_dashboard.py", line 33, in test_run_table_renders
    WebDriverWait(driver, 5).until(EC.visibility_of_element_located((By.ID, "run-table")))
  File "/workspace/.venv/lib/python3.12/site-packages/selenium/webdriver/support/wait.py", line 105, in until
    raise TimeoutException(message, screen, stacktrace)
selenium.common.exceptions.TimeoutException: Message: Element <div id='run-table'> not visible after 5s
RERUN tests/ui/test_dashboard.py::test_run_table_renders
tests/ui/test_dashboard.py::test_run_table_renders PASSED [rerun 1]""",
    ),
    Scenario(
        "race_condition_counter",
        "github",
        "flaky_test",
        "Test asserts on a counter updated by a background task without waiting for it to finish.",
        "Await the task (or poll with a timeout) before asserting; avoid sleep-based synchronisation.",
        "AssertionError: assert 9 == 10",
        """____________________________ test_parallel_task_count ____________________________

    async def test_parallel_task_count(scheduler):
        for i in range(10):
            scheduler.submit(noop_task(i))
        await asyncio.sleep(0.05)
>       assert scheduler.completed == 10
E       AssertionError: assert 9 == 10
E        +  where 9 = <Scheduler running=1 completed=9>.completed

tests/unit/test_scheduler.py:57: AssertionError
FAILED tests/unit/test_scheduler.py::test_parallel_task_count - AssertionError: assert 9 == 10""",
    ),
    Scenario(
        "port_already_in_use",
        "orchestrix",
        "flaky_test",
        "Two parallel test workers tried to start the stub server on the same fixed port.",
        "Bind the stub server to port 0 and read the assigned port from the socket.",
        "OSError: [Errno 98] error while attempting to bind on address ('127.0.0.1', 8081): address already in use",
        f"""ERROR at setup of test_controller_health
{PY_TB}
  File "/opt/orchestrix/tests/conftest.py", line 72, in stub_server
    await site.start()
  File "/opt/orchestrix/.venv/lib/python3.12/site-packages/aiohttp/web_runner.py", line 121, in start
    self._server = await loop.create_server(
OSError: [Errno 98] error while attempting to bind on address ('127.0.0.1', 8081): address already in use""",
    ),
    Scenario(
        "http_read_timeout_external",
        "github",
        "flaky_test",
        "Integration test calls a third-party sandbox API that intermittently responds slowly.",
        "Mock the external API in CI or mark the test @flaky with retries and a longer timeout.",
        "httpx.ReadTimeout: timed out",
        f"""FAILED tests/integration/test_webhooks.py::test_github_webhook_roundtrip
{PY_TB}
  File "/home/runner/work/orchestrix/tests/integration/test_webhooks.py", line 48, in test_github_webhook_roundtrip
    resp = await client.post(SANDBOX_URL, json=payload, timeout=3.0)
  File "/home/runner/work/orchestrix/.venv/lib/python3.12/site-packages/httpx/_client.py", line 1859, in post
    return await self.request(
  File "/home/runner/work/orchestrix/.venv/lib/python3.12/site-packages/httpx/_transports/default.py", line 86, in map_httpcore_exceptions
    raise mapped_exc(message) from exc
httpx.ReadTimeout: timed out""",
    ),
    Scenario(
        "test_order_dependency",
        "jenkins",
        "flaky_test",
        "Test depends on global state left behind by another test; fails when pytest-randomly reorders.",
        "Reset the plugin registry in a fixture so the test is independent of order.",
        "KeyError: 'shell'",
        f"""Using --randomly-seed=3810294
tests/unit/test_plugins.py::test_registry_lookup FAILED
{PY_TB}
  File "/workspace/tests/unit/test_plugins.py", line 22, in test_registry_lookup
    plugin = REGISTRY["shell"]
KeyError: 'shell'
tests/unit/test_plugins.py::test_registry_lookup PASSED (with --randomly-seed=1)""",
    ),
    Scenario(
        "timing_assertion_benchmark",
        "orchestrix",
        "flaky_test",
        "Wall-clock assertion on a shared, noisy CI runner; passes on re-run.",
        "Assert on relative speed or CPU time, or move the check to a dedicated benchmark runner.",
        "AssertionError: elapsed 1.27s exceeds limit 1.0s",
        """    def test_dispatch_is_fast(dispatcher):
        start = time.perf_counter()
        dispatcher.dispatch_many(1000)
        elapsed = time.perf_counter() - start
>       assert elapsed < 1.0, f"elapsed {elapsed:.2f}s exceeds limit 1.0s"
E       AssertionError: elapsed 1.27s exceeds limit 1.0s

tests/unit/test_dispatch.py:91: AssertionError
[orchestrix] task test_dispatch_is_fast attempt=2 status=PASSED""",
    ),
    Scenario(
        "websocket_connection_reset",
        "github",
        "flaky_test",
        "WebSocket test server closes the connection before the client finishes the handshake on slow runners.",
        "Wait for the server's ready event before connecting; add a small retry on the handshake.",
        "websockets.exceptions.ConnectionClosedError: no close frame received or sent",
        f"""FAILED tests/integration/test_live_updates.py::test_progress_stream
{PY_TB}
  File "/home/runner/work/orchestrix/tests/integration/test_live_updates.py", line 30, in test_progress_stream
    msg = await ws.recv()
  File "/home/runner/work/orchestrix/.venv/lib/python3.12/site-packages/websockets/legacy/protocol.py", line 568, in recv
    await self.ensure_open()
websockets.exceptions.ConnectionClosedError: no close frame received or sent""",
    ),
    # ---------------- test_bug ----------------
    Scenario(
        "wrong_expected_value",
        "github",
        "test_bug",
        "Test expects the old default retry count (3); the default was deliberately changed to 5.",
        "Update the test's expected value to 5 (or read it from Settings).",
        "AssertionError: assert 5 == 3",
        """____________________________ test_default_retries ____________________________

    def test_default_retries():
        s = Settings()
>       assert s.max_retries == 3
E       AssertionError: assert 5 == 3
E        +  where 5 = Settings(max_retries=5, ...).max_retries

tests/unit/test_config.py:14: AssertionError
FAILED tests/unit/test_config.py::test_default_retries - AssertionError: assert 5 == 3""",
    ),
    Scenario(
        "missing_fixture",
        "jenkins",
        "test_bug",
        "Test requests a fixture that was renamed from `mongo_client` to `mongo` in conftest.",
        "Rename the fixture argument in the test to `mongo`.",
        "fixture 'mongo_client' not found",
        """ERROR at setup of test_save_result
file /workspace/tests/integration/test_storage.py, line 18
  async def test_save_result(mongo_client, sample_result):
E       fixture 'mongo_client' not found
>       available fixtures: anyio_backend, cache, capfd, capsys, mongo, monkeypatch, pytestconfig, record_property, sample_result, tmp_path
>       use 'pytest --fixtures [testpath]' for help on them.

/workspace/tests/integration/test_storage.py:18""",
    ),
    Scenario(
        "test_import_error",
        "github",
        "test_bug",
        "Test imports a helper from a module path that was moved during a refactor.",
        "Update the import to `from orchestrix.queue.redis_streams import StreamQueue`.",
        "ModuleNotFoundError: No module named 'orchestrix.queue.streams'",
        """==================================== ERRORS ====================================
_______________ ERROR collecting tests/unit/test_queue.py ________________
ImportError while importing test module '/home/runner/work/orchestrix/tests/unit/test_queue.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/usr/lib/python3.12/importlib/__init__.py:90: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/unit/test_queue.py:5: in <module>
    from orchestrix.queue.streams import StreamQueue
E   ModuleNotFoundError: No module named 'orchestrix.queue.streams'
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!""",
        exit_code=2,
    ),
    Scenario(
        "mock_wrong_target",
        "orchestrix",
        "test_bug",
        "Test patches `requests.get` but the code under test now uses `httpx.AsyncClient`, so the real call is made.",
        "Patch `orchestrix.notify.httpx.AsyncClient.post` (or use respx) instead of requests.get.",
        "httpx.ConnectError: [Errno -2] Name or service not known",
        f"""tests/unit/test_notify.py::test_slack_notification FAILED
{PY_TB}
  File "/opt/orchestrix/tests/unit/test_notify.py", line 27, in test_slack_notification
    with patch("requests.get") as m:
  File "/opt/orchestrix/src/orchestrix/notify.py", line 40, in send_slack
    await client.post(self.webhook_url, json=body)
httpx.ConnectError: [Errno -2] Name or service not known""",
    ),
    Scenario(
        "snapshot_outdated",
        "jenkins",
        "test_bug",
        "Snapshot file is stale after an intentional change to the HTML report layout.",
        "Regenerate the snapshot with `pytest --snapshot-update` and review the diff.",
        "AssertionError: assert [+ received] == [- snapshot]",
        """FAILED tests/unit/test_report.py::test_html_report_snapshot - AssertionError: assert [+ received] == [- snapshot]
  - <th>Duration</th>
  + <th>Duration (s)</th>
  ...
--------------------------- snapshot report summary ----------------------------
1 snapshot failed. 41 snapshots passed.
Re-run pytest with --snapshot-update to delete unused snapshots.""",
    ),
    Scenario(
        "test_hardcoded_path",
        "github",
        "test_bug",
        "Test hard-codes a Windows-style path, so it fails on the Linux runner.",
        "Build the path with pathlib / tmp_path instead of a literal 'C:\\\\temp' string.",
        "FileNotFoundError: [Errno 2] No such file or directory: 'C:\\\\temp\\\\orx\\\\report.json'",
        f"""FAILED tests/unit/test_reporting.py::test_writes_json_report
{PY_TB}
  File "/home/runner/work/orchestrix/tests/unit/test_reporting.py", line 19, in test_writes_json_report
    with open("C:\\\\temp\\\\orx\\\\report.json") as fh:
FileNotFoundError: [Errno 2] No such file or directory: 'C:\\\\temp\\\\orx\\\\report.json'""",
    ),
    Scenario(
        "async_test_not_awaited",
        "orchestrix",
        "test_bug",
        "Async test function is missing the asyncio marker/mode, so the coroutine is never awaited.",
        'Set `asyncio_mode = "auto"` in pytest config or add @pytest.mark.asyncio.',
        "RuntimeWarning: coroutine 'test_enqueue_roundtrip' was never awaited",
        """tests/unit/test_queue.py::test_enqueue_roundtrip
  /opt/orchestrix/.venv/lib/python3.12/site-packages/_pytest/python.py:183: PytestUnhandledCoroutineWarning: async def functions are not natively supported and have been skipped.
RuntimeWarning: coroutine 'test_enqueue_roundtrip' was never awaited
E   pytest.PytestUnraisableExceptionWarning: Exception ignored in: <coroutine object test_enqueue_roundtrip at 0x7f9d1c2e3a40>
FAILED tests/unit/test_queue.py::test_enqueue_roundtrip - pytest.PytestUnraisableExceptionWarning""",
    ),
    # ---------------- product_regression ----------------
    Scenario(
        "keyerror_result_payload",
        "orchestrix",
        "product_regression",
        "Commit renamed the result field `duration` to `duration_s` but the reporter still reads `duration`.",
        "Update reporting/html.py to read `duration_s` (and add a test covering the reporter).",
        "KeyError: 'duration'",
        f"""{PY_TB}
  File "/opt/orchestrix/src/orchestrix/controller/aggregate.py", line 64, in finalize_run
    report = self.reporter.render(results)
  File "/opt/orchestrix/src/orchestrix/reporting/html.py", line 37, in render
    total = sum(r["duration"] for r in results)
  File "/opt/orchestrix/src/orchestrix/reporting/html.py", line 37, in <genexpr>
    total = sum(r["duration"] for r in results)
KeyError: 'duration'""",
        large=True,
    ),
    Scenario(
        "java_null_pointer",
        "jenkins",
        "product_regression",
        "ConfigLoader returns null when the optional `timeouts` section is missing; new code dereferences it.",
        "Default to an empty TimeoutConfig when the section is absent.",
        'java.lang.NullPointerException: Cannot invoke "com.acme.runner.TimeoutConfig.getSeconds()" because the return value of "com.acme.runner.Config.getTimeouts()" is null',
        """[ERROR] Tests run: 48, Failures: 0, Errors: 1, Skipped: 0, Time elapsed: 3.21 s <<< FAILURE! - in com.acme.runner.JobRunnerTest
[ERROR] runsJobWithDefaultConfig(com.acme.runner.JobRunnerTest)  Time elapsed: 0.04 s  <<< ERROR!
java.lang.NullPointerException: Cannot invoke "com.acme.runner.TimeoutConfig.getSeconds()" because the return value of "com.acme.runner.Config.getTimeouts()" is null
\tat com.acme.runner.JobRunner.run(JobRunner.java:57)
\tat com.acme.runner.JobRunnerTest.runsJobWithDefaultConfig(JobRunnerTest.java:31)
[ERROR] Failed to execute goal org.apache.maven.plugins:maven-surefire-plugin:3.2.5:test (default-test) on project runner: There are test failures.""",
    ),
    Scenario(
        "onnx_shape_mismatch",
        "orchestrix",
        "product_regression",
        "Preprocessing change outputs 256x256 images but the exported model expects 224x224.",
        "Restore the 224 resize in preprocess.py or re-export the model with the new input shape.",
        "onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: input for the following indices index: 2 Got: 256 Expected: 224",
        f"""[benchmark] model=resnet50-v2.onnx provider=CPUExecutionProvider batch=8
{PY_TB}
  File "/opt/orchestrix/plugins/onnx_bench/bench.py", line 52, in run_once
    outputs = self.session.run(None, {{"input": batch}})
  File "/opt/orchestrix/.venv/lib/python3.12/site-packages/onnxruntime/capi/onnxruntime_inference_collection.py", line 220, in run
    return self._sess.run(output_names, input_feed, run_options)
onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: input for the following indices index: 2 Got: 256 Expected: 224""",
    ),
    Scenario(
        "benchmark_latency_regression",
        "orchestrix",
        "product_regression",
        "New tokenizer path runs per-sample instead of batched, raising p95 latency 2.4x.",
        "Restore batched tokenisation in embed(); add a perf guard in CI.",
        "PerfRegressionError: p95 latency 41.8 ms exceeds baseline 17.2 ms by 143% (threshold 20%)",
        """[benchmark] embedder=minilm-onnx batch=32 iters=200
[benchmark] p50=29.4ms p95=41.8ms p99=47.0ms throughput=1088/s
[benchmark] baseline (main@a41c9e2): p50=12.1ms p95=17.2ms p99=19.9ms
PerfRegressionError: p95 latency 41.8 ms exceeds baseline 17.2 ms by 143% (threshold 20%)""",
    ),
    Scenario(
        "type_error_api_change",
        "github",
        "product_regression",
        "Function signature changed (`timeout` became keyword-only) but a caller still passes it positionally.",
        "Update dispatcher.py to call `submit(task, timeout=30)`.",
        "TypeError: Queue.submit() takes 2 positional arguments but 3 were given",
        f"""FAILED tests/integration/test_end_to_end.py::test_run_suite
{PY_TB}
  File "/home/runner/work/orchestrix/src/orchestrix/controller/dispatcher.py", line 73, in dispatch
    self.queue.submit(task, 30)
TypeError: Queue.submit() takes 2 positional arguments but 3 were given""",
    ),
    Scenario(
        "migration_column_missing",
        "jenkins",
        "product_regression",
        "Code reads a new `retries` column but the Alembic migration adding it was not committed.",
        "Add the missing Alembic migration for runs.retries.",
        "sqlalchemy.exc.OperationalError: (sqlite3.OperationalError) no such column: runs.retries",
        f"""{PY_TB}
  File "/workspace/src/orchestrix/storage/sql.py", line 88, in list_runs
    rows = (await session.execute(select(Run).order_by(Run.created_at.desc()))).scalars().all()
  File "/workspace/.venv/lib/python3.12/site-packages/sqlalchemy/engine/default.py", line 924, in do_execute
    cursor.execute(statement, parameters)
sqlalchemy.exc.OperationalError: (sqlite3.OperationalError) no such column: runs.retries
[SQL: SELECT runs.id, runs.status, runs.retries, runs.created_at FROM runs ORDER BY runs.created_at DESC]""",
    ),
    Scenario(
        "json_serialization_datetime",
        "github",
        "product_regression",
        "New `finished_at` datetime field is passed to json.dumps without a serializer.",
        "Use `model.model_dump_json()` or pass `default=str` to json.dumps.",
        "TypeError: Object of type datetime is not JSON serializable",
        f"""{PY_TB}
  File "/home/runner/work/orchestrix/src/orchestrix/reporting/json_report.py", line 21, in write
    fh.write(json.dumps(payload, indent=2))
  File "/usr/lib/python3.12/json/encoder.py", line 180, in default
    raise TypeError(f'Object of type {{o.__class__.__name__}} '
TypeError: Object of type datetime is not JSON serializable""",
    ),
    Scenario(
        "accuracy_regression",
        "orchestrix",
        "product_regression",
        "Quantised model build used the wrong calibration set; top-1 accuracy dropped 6 points.",
        "Rebuild INT8 model with the correct calibration dataset; gate releases on accuracy delta.",
        "AccuracyGateError: top1=0.702 below required 0.75 (baseline 0.761)",
        """[eval] model=resnet50-int8.onnx dataset=imagenet-val-5k
[eval] top1=0.702 top5=0.893 (baseline top1=0.761 top5=0.929)
AccuracyGateError: top1=0.702 below required 0.75 (baseline 0.761)""",
    ),
    # ---------------- unknown ----------------
    Scenario(
        "segfault_no_context",
        "jenkins",
        "unknown",
        "Native extension crashed with SIGSEGV; no stack trace was captured.",
        "Re-run with `PYTHONFAULTHANDLER=1` to capture a native traceback.",
        "Fatal Python error: Segmentation fault",
        """Fatal Python error: Segmentation fault

Current thread 0x00007f2b9c3fe740 (most recent call first):
  <no Python frame>
Segmentation fault (core dumped)""",
        exit_code=139,
    ),
    Scenario(
        "exit_code_no_output",
        "github",
        "unknown",
        "Step exited non-zero with no diagnostic output.",
        "Enable verbose logging (`set -x`, `pytest -vv`) and re-run to gather evidence.",
        "##[error]Process completed with exit code 3.",
        """##[error]Process completed with exit code 3.""",
        exit_code=3,
    ),
]


# --------------------------------------------------------------------------------------
# Noise generators
# --------------------------------------------------------------------------------------

PACKAGES = [
    "pydantic==2.9.2",
    "httpx==0.27.2",
    "redis==5.0.8",
    "motor==3.6.0",
    "fastapi==0.115.0",
    "uvicorn==0.30.6",
    "typer==0.12.5",
    "rich==13.8.1",
    "pytest==8.3.3",
    "onnxruntime==1.19.2",
    "numpy==2.1.1",
    "sqlalchemy==2.0.35",
]
TEST_MODULES = [
    "test_models",
    "test_config",
    "test_queue",
    "test_scheduler",
    "test_plugins",
    "test_reporting",
    "test_storage",
    "test_dispatch",
    "test_retry",
    "test_cli",
    "test_worker",
    "test_controller",
]


class LogBuilder:
    def __init__(self, rng: random.Random, source: str, start: datetime) -> None:
        self.rng = rng
        self.source = source
        self.t = start
        self.lines: list[str] = []

    def _ts(self) -> str:
        self.t += timedelta(milliseconds=self.rng.randint(1, 900))
        if self.source == "github":
            return self.t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "0000Z "
        if self.source == "jenkins":
            return self.t.strftime("[%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z] "
        return self.t.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3] + " INFO  worker-2 | "

    def add(self, text: str) -> None:
        for line in text.splitlines() or [""]:
            self.lines.append(self._ts() + line)

    def progress_bar(self, label: str) -> None:
        # Carriage-return progress output, as it appears when a TTY bar is captured raw.
        steps = [f"\r{label} {p:3d}%|{'█' * (p // 10):<10}| {p}/100" for p in range(0, 101, 10)]
        self.lines.append(self._ts() + "".join(steps))

    def pip_install(self) -> None:
        self.add(f"{CYAN}$ pip install -r requirements.txt{RESET}")
        for pkg in self.rng.sample(PACKAGES, k=8):
            name = pkg.split("==")[0]
            self.add(f"Collecting {pkg}")
            self.progress_bar(f"  Downloading {name}")
        self.add(f"{GREEN}Successfully installed {' '.join(PACKAGES)}{RESET}")

    def passing_tests(self, n: int) -> None:
        for i in range(n):
            mod = self.rng.choice(TEST_MODULES)
            pct = min(99, int(i / max(n, 1) * 100))
            self.add(f"tests/unit/{mod}.py::test_case_{i:04d} {GREEN}PASSED{RESET} [{pct:3d}%]")
            if self.rng.random() < 0.02:
                self.add(
                    f"{YELLOW}DeprecationWarning: datetime.datetime.utcnow() is deprecated{RESET}"
                )

    def repeated_warning(self, count: int) -> None:
        msg = f"{YELLOW}WARNING: connection pool is full, discarding connection: localhost{RESET}"
        for _ in range(count):
            self.add(msg)


def header(b: LogBuilder, run_id: str) -> None:
    if b.source == "jenkins":
        b.add(f"Started by timer\nRunning as SYSTEM\nBuilding on agent-linux-07 ({run_id})")
        b.add("Running in /var/jenkins/workspace/orchestrix-nightly")
        b.add(" > git rev-parse --resolve-git-dir /var/jenkins/workspace/orchestrix-nightly/.git")
        b.add(
            "Checking out Revision 9f2c1e7a4b3d5e6f708192a3b4c5d6e7f8091a2b (refs/remotes/origin/main)"
        )
        b.add("[Pipeline] stage\n[Pipeline] { (Test)\n[Pipeline] sh")
    elif b.source == "github":
        b.add("##[group]Run actions/checkout@v4\nSyncing repository: acme/orchestrix\n##[endgroup]")
        b.add(
            "##[group]Run actions/setup-python@v5\nSuccessfully set up CPython (3.12.6)\n##[endgroup]"
        )
        b.add(f"##[group]Run pytest -q  # run {run_id}")
    else:
        b.add(f"task_id={run_id} plugin=pytest_suite queue=orx:tasks:default attempt=1")
        b.add("worker-2 claimed task from consumer group orx-workers")


def footer(b: LogBuilder, sc: Scenario) -> None:
    if b.source == "jenkins":
        b.add(f"{RED}ERROR: script returned exit code {sc.exit_code}{RESET}")
        b.add("[Pipeline] }\n[Pipeline] // stage\n[Pipeline] End of Pipeline\nFinished: FAILURE")
    elif b.source == "github":
        if not sc.block.startswith("##[error]"):
            b.add(f"##[error]Process completed with exit code {sc.exit_code}.")
        b.add("##[endgroup]")
    else:
        b.add(f"task finished status=FAILED exit_code={sc.exit_code}")


def build_log(sc: Scenario, idx: int, rng: random.Random) -> tuple[str, str]:
    run_id = {
        "jenkins": f"orchestrix-nightly#{1200 + idx}",
        "github": f"{9_000_000_000 + idx * 7919}",
        "orchestrix": f"orx-{rng.getrandbits(48):012x}",
    }[sc.source]
    start = datetime(2026, 11, 1, 2, 0, tzinfo=UTC) + timedelta(hours=idx * 7)
    b = LogBuilder(rng, sc.source, start)
    header(b, run_id)
    b.pip_install()
    n_tests = rng.randint(9000, 10500) if sc.large else rng.randint(40, 400)
    before = rng.randint(n_tests // 3, n_tests)
    b.passing_tests(before)
    if sc.large:
        b.repeated_warning(rng.randint(150, 400))
    # The failure block keeps its own formatting; colour the key line red like real tools do.
    for line in sc.block.splitlines():
        b.add(f"{RED}{line}{RESET}" if sc.key_line in line and rng.random() < 0.5 else line)
    b.passing_tests(n_tests - before)
    footer(b, sc)
    text = "\n".join(b.lines) + "\n"
    return run_id, text


def validate(sc: Scenario) -> None:
    # The key line is the error message; tools like pytest may prefix it (e.g. "E   ").
    if not any(sc.key_line in line for line in sc.block.splitlines()):
        raise ValueError(f"{sc.name}: key_line does not appear in block")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/sample_logs"))
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    manifest: list[dict[str, object]] = []
    for idx, sc in enumerate(SCENARIOS, start=1):
        validate(sc)
        run_id, text = build_log(sc, idx, rng)
        fname = f"{idx:02d}_{sc.source}_{sc.name}.log"
        (out / fname).write_text(text, encoding="utf-8", newline="\n")
        manifest.append(
            {
                "file": fname,
                "source": sc.source,
                "run_id": run_id,
                "category": sc.category,
                "root_cause": sc.root_cause,
                "fix": sc.fix,
                "key_line": sc.key_line,
                "exit_code": sc.exit_code,
                "lines": text.count("\n"),
            }
        )
    with (out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in manifest:
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(manifest)} logs to {out}")


if __name__ == "__main__":
    main()
