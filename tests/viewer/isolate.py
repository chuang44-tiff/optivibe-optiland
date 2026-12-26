"""Keep the tests and probes out of the real user's Optiland settings.

``optiland_gui`` stores layouts, preferences and the last workspace in
``QSettings("OptilandProject", "OptilandGUI")``. That constructor always uses
the native format (on Windows: the registry), which neither
``QSettings.setDefaultFormat`` nor ``QSettings.setPath`` can redirect. So
:func:`isolate_settings` puts an INI-file subclass in ``PySide6.QtCore``
before ``optiland_gui`` imports the name, and turns on Qt's test mode for the
folders ``QStandardPaths`` hands out (recovery files, thumbnails). The console
of a window is an IPython shell, which keeps its history under ``IPYTHONDIR``:
each test process gets a folder of its own for that too.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile


def isolate_settings() -> str:
    """Redirect every later ``QSettings(organization, application)``.

    It also sets ``IPYTHONDIR`` to a folder inside its own, whatever the
    variable held: a child process, such as an xdist worker, does not share
    the folder it inherits.

    Call it before the first ``optiland_gui`` import. Calling it again does
    nothing.

    Returns:
        The temporary directory the INI files go to.
    """
    from PySide6 import QtCore

    native = QtCore.QSettings
    done = getattr(native, "isolated_dir", None)
    if done is not None:
        return done
    folder = tempfile.mkdtemp(prefix="optivibe-qsettings-")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    os.environ["IPYTHONDIR"] = os.path.join(folder, "ipython")
    native.setPath(native.Format.IniFormat, native.Scope.UserScope, folder)

    class IniSettings(native):
        """``QSettings(organization, application)`` kept in an INI file."""

        isolated_dir = folder

        def __init__(self, organization, application="", parent=None):
            super().__init__(
                native.Format.IniFormat,
                native.Scope.UserScope,
                organization,
                application,
                parent,
            )

    QtCore.QSettings = IniSettings
    QtCore.QStandardPaths.setTestModeEnabled(True)
    return folder
