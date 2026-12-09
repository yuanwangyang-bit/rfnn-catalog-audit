"""Core data structures: SpectrumObject, RFNode, and node-interface schema."""

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject

__all__ = ["NodeSpec", "ParamSpec", "PortSpec", "RFNode", "SpectrumObject"]
