from __future__ import annotations

from typing import TYPE_CHECKING

from napari._qt.layer_controls.qt_layer_controls_base import QtLayerControls

if TYPE_CHECKING:
    from napari.layers._graph._graph import _Graph


class _QtGraphControls(QtLayerControls):
    layer: _Graph

    def __init__(self, layer: _Graph) -> None:
        super().__init__(layer)
        self.transform_button.hide()
