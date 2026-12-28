"""`pa switchover plan|apply|status|restore`: leave exactly ONE Jarvis on this machine.

Dry run by default. `apply` needs --apply and a typed phrase, touches only what is on the allow-lists in model.py,
moves files instead of deleting them, and writes a manifest plus a restore.sh that puts everything back.
"""
