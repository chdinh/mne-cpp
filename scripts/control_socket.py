# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Open the endpoint in an MNE-CPP control instance file."""

import socket
from pathlib import Path


def connect_control(instance, timeout=None):
    """Connect to the advertised transport. The caller still sends control.hello."""
    host = instance["host"]
    port = instance["port"]
    if not host.startswith("unix:"):
        return socket.create_connection((host, port), timeout=timeout)
    path = host[5:]
    if port != 0 or not Path(path).is_absolute() or "\0" in path:
        raise ValueError("Invalid local control socket address in the instance file")
    if not hasattr(socket, "AF_UNIX"):
        raise OSError("This Python does not support AF_UNIX. Unset MNE_CPP_CONTROL_TRANSPORT and restart the application.")
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        connection.settimeout(timeout)
        connection.connect(path)
        return connection
    except BaseException:
        connection.close()
        raise
