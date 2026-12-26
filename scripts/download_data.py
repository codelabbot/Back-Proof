"""Data download entrypoint for BackProof (official YouTube Data API v3 only).

No scraping is performed. Requires:
- data/seed_channels.csv (channel_id and optional price_band columns)
- YOUTUBE_API_KEY stored in .env or environment (never hardcoded)

Raw API responses are cached under data/raw/ (git-ignored) and purged/refreshed
within 30 days.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.collect import main as collect_main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(collect_main(sys.argv[1:]))
