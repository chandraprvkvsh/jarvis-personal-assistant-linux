"""Plug-ins: independent local products that attach to the Jarvis Console through one narrow interface.

A plug-in is a local process with a manifest (`plugin.toml`). It is disabled by default; the user
reads every tool description (`pa plugins show`), pins them (`pa plugins trust`) and enables it (`pa plugins enable`).
Nothing the model, the voice path or a WebSocket can reach changes that state.
"""
