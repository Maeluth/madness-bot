from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
from PIL import Image

import numpy as np

from utils.image_utils import load_image, save_image, composite_with_mask, random_mask
from utils.seed_utils import set_seed


@dataclass
class EditNode:
    id: str
    parent_id: Optional[str]
    children: list[str] = field(default_factory=list)
    image: Optional[Image.Image] = None
    image_path: Optional[str] = None
    strategy: str = ""
    strength: float = 0.3
    seed: int = 0
    prompt: str = ""
    score: float = 0.0
    depth: int = 0


class Timeline:
    def __init__(self, root_image: Image.Image):
        self.nodes: dict[str, EditNode] = {}
        self._root_id = uuid.uuid4().hex[:8]
        root = EditNode(
            id=self._root_id,
            parent_id=None,
            image=root_image.copy(),
            strategy="initial",
            depth=0,
        )
        self.nodes[self._root_id] = root
        self._current_id = self._root_id
        self._output_dir = Path("output")
        self._output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> EditNode:
        return self.nodes[self._root_id]

    @property
    def current(self) -> EditNode:
        return self.nodes[self._current_id]

    @property
    def current_image(self) -> Image.Image:
        img = self.current.image
        if img is None:
            raise ValueError("Current node has no image")
        return img

    def add_node(
        self,
        parent_id: Optional[str] = None,
        strategy: str = "",
        strength: float = 0.3,
        seed: Optional[int] = None,
        prompt: str = "",
    ) -> EditNode:
        if parent_id is None:
            parent_id = self._current_id

        parent = self.nodes[parent_id]
        node_id = uuid.uuid4().hex[:8]
        node = EditNode(
            id=node_id,
            parent_id=parent_id,
            strategy=strategy,
            strength=strength,
            seed=seed if seed is not None else random.randint(0, 2**31 - 1),
            prompt=prompt,
            depth=parent.depth + 1,
        )
        self.nodes[node_id] = node
        parent.children.append(node_id)
        self._current_id = node_id
        return node

    def set_node_image(self, node_id: str, image: Image.Image, score: float = 0.0):
        node = self.nodes[node_id]
        node.image = image.copy()
        node.score = score

    def set_node_image_from_path(self, node_id: str, path: str, score: float = 0.0):
        node = self.nodes[node_id]
        node.image_path = path
        node.score = score

    def goto(self, node_id: str):
        if node_id in self.nodes:
            self._current_id = node_id
            return True
        return False

    def get_lineage(self, node_id: Optional[str] = None) -> list[EditNode]:
        if node_id is None:
            node_id = self._current_id
        lineage = []
        cur = node_id
        while cur is not None:
            node = self.nodes.get(cur)
            if node is None:
                break
            lineage.append(node)
            cur = node.parent_id
        lineage.reverse()
        return lineage

    def get_all_branches(self) -> list[list[EditNode]]:
        branches = []

        def dfs(node_id: str, path: list[EditNode]):
            node = self.nodes[node_id]
            path.append(node)
            if not node.children:
                branches.append(list(path))
            else:
                for child in node.children:
                    dfs(child, path)
            path.pop()

        dfs(self._root_id, [])
        return branches

    def save_current_snapshot(self, node: EditNode) -> str:
        name = f"node_{node.id}_{node.strategy}_s{node.seed}.png"
        path = str(self._output_dir / name)
        if node.image is not None:
            save_image(node.image, path)
        return path

    def get_branch_nodes(self) -> list[EditNode]:
        nodes = []
        cur = self._current_id
        while cur is not None:
            node = self.nodes.get(cur)
            if node is None:
                break
            nodes.append(node)
            cur = node.parent_id
        nodes.reverse()
        return nodes
