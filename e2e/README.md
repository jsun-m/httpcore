# Pool-cancellation end-to-end verifier

Not part of the test suite: these tests use real sockets against a local HTTP/1.1
server and take about 10 s. They are the verifier used to compare fixes for #1093.

```sh
pip install pytest anyio httpx /path/to/httpcore-under-test
cd e2e && python -m pytest -q test_pool_cancellation.py
# httpcore2 / httpx2:  HC_IMPL=httpcore2 python -m pytest -q test_pool_cancellation.py
```

After each scenario, every test checks that no pool connection is stuck (not idle and not
closed), that the server holds no more open sockets than the pool has idle connections,
and that a request with a 1 s pool timeout still succeeds.
