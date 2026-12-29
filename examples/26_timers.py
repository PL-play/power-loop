"""26 · Default Runtime-owned timers; no Redis or model credentials required."""
import asyncio

from timers_durable import main

if __name__ == '__main__':
    asyncio.run(main())
