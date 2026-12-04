from .histogram import Histogram
from .histogramdd import HistogramDD
from .graph import Graph
try:
    from .root import rootify, getcanvas
except ImportError:
    pass
