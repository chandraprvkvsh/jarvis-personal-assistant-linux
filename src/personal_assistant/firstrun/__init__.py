"""First-run setup: `pa setup` (guided, keyboard once) and `pa setup --check` (non-interactive readiness).

Nothing here is a tool and nothing the model or the router can reach imports it. The wizard asks the user, shows what it
will do before it does it, never prints or logs a secret, and never grants health or relationship context without the user
typing the model host name (no flag can do that).
"""
