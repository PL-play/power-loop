# Storage backends

SDK 12.0.0 · schema 17 · protocol 43 · descriptor schema 2.

[Runtime contract](../../runtime-12.md) · [API](../api/index.md)

Open the store explicitly with open_store or SessionStore.open, then pass it to Runtime. SQLite is the default local backend. PostgreSQL and MySQL require their driver extras. Isolate tests by _test database and dedicated table_prefix.

SchemaPolicy.AUTO_CREATE creates a fresh current store; VERIFY checks an existing current store without migration. SDK 12 uses schema 17, protocol 43 and descriptor schema 2. Old stores are rejected. There is no runtime conversion or compatible fallback. StoreSchemaError exposes provisioning DDL when manual provisioning is needed.

Database transactions own session sequence allocation and atomic blackboard updates. StoreBlackboard is the public database-backed implementation, including atomic first-row creation. A memory lock around a read followed by write is insufficient across processes. Host applications can plug in API-backed blackboards and timers if business state lives in external services.

Retention is explicit and covers compacted history, usage and terminal timers. Current timer drivers use indexed due batches and conditional claims. Shared execution additionally needs shared coordination/transport; a server database does not remove that requirement. Runtime shutdown closes its owned store; independently owned readers should have separate connections.

## Runnable examples

Run from the SDK checkout with its installed environment. These complete programs include resource cleanup; numbered examples share examples/_runtime.py. Host-dependent examples state their required services. For a standalone composition without that helper, use runtime_single_process.py.

| Example | Behavior |
|---|---|
| [11_cross_process_resume.py](../../../examples/11_cross_process_resume.py) | Current-store reopening |
| [29_shared_blackboard.py](../../../examples/29_shared_blackboard.py) | Atomic blackboard |
| [34_durability_lifecycle.py](../../../examples/34_durability_lifecycle.py) | Lifecycle |
| [39_pluggable_backends_and_resume.py](../../../examples/39_pluggable_backends_and_resume.py) | Backend selection |

```bash
.venv/bin/python examples/11_cross_process_resume.py
```
