"""Entry point: python -m vienna_daily.publish --plan PLAN [--confirm PUBLISH]."""

from vienna_daily.publish.cli import main

raise SystemExit(main())
