"""Single source of truth for the strategy version.

The version used to live only in the runtime state/strategy.yaml, which each
instance's reflection loop auto-bumped independently — so local, Railway, and the
dashboard drifted apart. Now the DESIGN version is a code constant that ships with
the deploy, so it's identical everywhere (dashboard header, /api/state, strategy
modal, Telegram). Bump this ONE line when the strategy design changes; reflection
param-tuning increments a separate `revision` counter, not this.
"""

STRATEGY_VERSION = "27"
