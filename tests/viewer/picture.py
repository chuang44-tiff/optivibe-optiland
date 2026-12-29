"""What a widget paints, as a picture with one pixel per widget coordinate."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage, QRegion
from PySide6.QtWidgets import QWidget


def picture(widget: QWidget) -> QImage:
    """Paint ``widget`` at a scale of 1, whatever the scale of its screen.

    ``widget.grab()`` has the screen's scale: on a Retina screen two pixels per
    coordinate, so ``pixelColor(x, y)`` would read another place.
    """
    image = QImage(widget.size(), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    flags = QWidget.RenderFlag
    widget.render(
        image,
        QPoint(),
        QRegion(),
        flags.DrawWindowBackground | flags.DrawChildren | flags.IgnoreMask,
    )
    return image
