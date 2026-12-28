"""Native voice daemon (`pa voice`): a thin /ws/voice client with a local VAD gate.

Everything that touches hardware or the network is injectable, so the logic is tested with fake devices.
"""
