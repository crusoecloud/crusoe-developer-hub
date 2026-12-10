"""The client surface: the `crusoe/` directory of shipped recipes — every key in them is one
the driver reads. A real subpackage, not a PEP 420 namespace, so `importlib.resources.files`
resolves it identically from a source tree and from a wheel.
"""
