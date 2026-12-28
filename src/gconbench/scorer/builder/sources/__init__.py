"""Sources: one module per dataset, each registering a class with ``register_source``.

A source class takes its split in the constructor and implements the ``Source``
protocol of ``builder/core.py``: ``items()``, ``scene_of(item)``, ``load(item) -> Base``.
It leaves out scenes on the shared exclusion list itself; ``build_example`` refuses
them again.
"""
