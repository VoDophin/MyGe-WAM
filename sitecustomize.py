"""Give every rank its own Triton cache directory.

DeepSpeed's Triton matmul autotune cache defaults to ``$HOME/.triton``. On
this cluster that is a *network* filesystem, and eight ranks importing
DeepSpeed at the same time race on the cache file: ``AutotuneCacheManager.load``
does ``os.path.exists()`` and then ``open()``, and on a network mount the
metadata cache can say "yes" while the open says "no". The loser dies with::

    FileNotFoundError: ... matmul_ext.py", line 119, in load
        loaded_dict = pickle.load(handle)

That happens inside DeepSpeed's ``atexit`` hook, i.e. *after* the training
finished — so the run looks failed even though every step completed.

Pointing each rank at its own directory on a **local** filesystem removes both
the metadata-cache inconsistency and the shared-file race. ``sitecustomize`` is
imported by the interpreter at startup, before any DeepSpeed import, which is
exactly the window we need — and it leaves the upstream tree untouched.

Set ``TRITON_CACHE_ROOT`` to enable it; without it this module does nothing.
"""

import os

_root = os.environ.get("TRITON_CACHE_ROOT")
if _root:
    _rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    _path = os.path.join(_root, f"rank{_rank}")
    try:
        os.makedirs(_path, exist_ok=True)
    except OSError:
        pass
    else:
        os.environ["TRITON_CACHE_DIR"] = _path
