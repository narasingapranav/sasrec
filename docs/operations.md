# Operations API

The review dashboard still uses its previous saved reports. The new routes are separate.

## Local setup

Run from the repository root with the existing Python environment, RetailRocket events and generated product catalog. In one terminal start a dedicated Redis server bound to localhost. On the development PC the portable test build can be run with this PowerShell command.

    & '.\.reviewtmp\redis812\Redis-8.12.2-Windows-x64-msys2\redis-server.exe' --bind 127.0.0.1 --port 6379 --save '""' --appendonly no --maxmemory 128mb --maxmemory-policy allkeys-lru

Alternatively use a dedicated Redis instance and set REDIS_URL before starting FastAPI. Keep the instance private and separate from durable data.

In another PowerShell terminal run the following commands.

    .\.venv\Scripts\python.exe -m forecasting.operations
    $env:OPERATIONS_KEY = [guid]::NewGuid().ToString("N")
    .\.venv\Scripts\python.exe backend/app.py

For a local test, in that same terminal before launching the server copy the key with Set-Clipboard -Value $env:OPERATIONS_KEY and use it as X-Operations-Key in http://127.0.0.1:8000/docs. Keep this key private. Staff routes default to disabled. This is a development guard, with user authentication and role enforcement still pending.

## Try the workflow

1. GET /api/operations/forecast returns the historical cutoff, holdout errors and highest forecast view counts.
2. POST /api/operations/preload warms 1,000 catalog entries by default. Repeat before the 900-second TTL expires to keep them warm. Scheduling is pending.
3. GET /api/operations/products/187946 returns catalog details, cache status and separately read stock. A miss fills Redis. An outage falls back to the in-memory catalog. Redis speed benefits have not been measured.
4. POST /api/operations/inventory/4067 with {"reference":"receipt-4067-1","delta":10} records ten units. A negative delta deducts units. Use a distinct reference per movement, reusing it only for identical retries. This writes persistent local data to data/stock.sqlite3.
5. GET /api/operations/inventory/4067 shows balance and reorder advice. Unknown stock remains null until entered. Advice requires positive forecast transactions and assumes one unit per transaction row, seven days of lead time, z of 1.645 and minimum order of 20. It never places orders.

## Forecast scope

Exact duplicate rows are dropped. Days use UTC+05:30 and the final partial date is excluded. The seven-day validation period was 11–17 September 2015. Only products active for the given signal in the preceding 30 days enter its error calculation. Errors are mean absolute differences in seven-day counts per product, including days with no activity.

| Signal | Products | EMA | Previous week | 30-day mean × 7 |
|---|---:|---:|---:|---:|
| Transaction rows | 3,280 | 0.370 | 0.330 | 0.356 |
| Views | 113,366 | 1.048 | 0.988 | 0.944 |

The lowest-error method per signal was selected on this one window and reapplied through 17 September. This is model selection, with independent rolling evaluation pending. No current orders feed the historical forecast. Products with no data for a signal may omit the corresponding field. Stock movements never alter the historical data.

Run regression tests with python -m unittest discover -s tests -p test_operations.py.
