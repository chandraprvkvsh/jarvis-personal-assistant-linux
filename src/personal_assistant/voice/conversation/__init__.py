"""Two-way voice conversation: follow-up window, local interruption commands, acknowledgement pool, spoken-style
rewriting, prosody, proactive etiquette and conversation state events.
Everything here is deterministic and model-free. The follow-up window never confirms anything by itself: approvals keep
their strict spoken form (agent/voice_approval.py) and health approvals stay physical-only.
"""
