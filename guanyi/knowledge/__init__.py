# -*- coding: utf-8 -*-
"""切分并检索静态游戏资料。玩家操作和局面快照独立存储。"""

from .retriever import Retriever, search, tokenize
from .splitter import Chunk, load_chunks, stats

__all__ = ["Chunk", "load_chunks", "stats", "Retriever", "search", "tokenize"]
