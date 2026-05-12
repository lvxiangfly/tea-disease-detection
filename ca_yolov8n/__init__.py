"""CA-YOLOv8n: a Spatial-Aware lightweight tea-disease detector.

This package exposes the Coordinate-Attention module used to compose the
``CA_yolov8n.yaml`` model definition. Register the symbols with Ultralytics
before loading a checkpoint so that the pickled state-dict can resolve them:

    >>> import __main__
    >>> from ca_yolov8n import CoordAtt, h_swish
    >>> __main__.CoordAtt = CoordAtt
    >>> __main__.h_swish = h_swish
"""

from .coord_attention import CoordAtt, h_swish

__all__ = ["CoordAtt", "h_swish"]
__version__ = "1.0.0"
