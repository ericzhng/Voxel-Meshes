r"""Module: voxelmesh.geometry.model

Description: Tagged triangle surfaces.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Solid:
    """One body of a model that has several.

    Attributes:
        name: Name from the file, else ``solid_<number>``.
        triangles: Vertex indices ``(F, 3)`` into the surface that holds the solid; they close
            the body and are counter-clockwise seen from outside it.
        face_tag: CAD face or group id ``(F,)``.
        exact_volume: Volume (m^3) from the CAD kernel, when known.
    """

    name: str
    triangles: NDArray[np.int64]
    face_tag: NDArray[np.int64]
    exact_volume: float | None = None


@dataclass(frozen=True)
class TriSurface:
    """Triangle surface with one integer tag per triangle.

    Attributes:
        vertices: Coordinates ``(V, 3)`` (m).
        triangles: Vertex indices ``(F, 3)``, counter-clockwise seen from outside.
        face_tag: CAD face or group id ``(F,)``.
        tag_names: Optional name per tag.
        exact_volume: Volume (m^3) from the CAD kernel, when known.
        solids: The separate bodies of a model with several, else empty. ``triangles`` is then
            what bounds the model: faces between two bodies are only in ``solids``.
    """

    vertices: NDArray[np.float64]
    triangles: NDArray[np.int64]
    face_tag: NDArray[np.int64]
    tag_names: dict[int, str] = field(default_factory=dict)
    exact_volume: float | None = None
    solids: tuple[Solid, ...] = ()

    @classmethod
    def create(
        cls,
        vertices: NDArray[np.float64],
        triangles: NDArray[np.int64],
        face_tag: NDArray[np.int64] | None = None,
        tag_names: dict[int, str] | None = None,
        exact_volume: float | None = None,
        merge_tolerance: float = 1e-9,
        solids: Sequence[Solid] = (),
    ) -> "TriSurface":
        """Check the arrays, merge coincident vertices and drop degenerate triangles.

        Args:
            vertices: Coordinates ``(V, 3)`` (m).
            triangles: Vertex indices ``(F, 3)``.
            face_tag: Tags ``(F,)``; zeros if omitted.
            tag_names: Optional name per tag.
            exact_volume: CAD volume (m^3).
            merge_tolerance: Vertex merge distance relative to the bounding-box diagonal.
            solids: Bodies of the model, indexing ``vertices``.

        Returns:
            The cleaned surface.

        Raises:
            ValueError: On bad shapes, indices or non-finite coordinates, or if nothing is left.
        """
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(triangles, dtype=np.int64)
        if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or len(f) == 0:
            raise ValueError("need vertices (V, 3) and at least one triangle (F, 3)")
        if not np.all(np.isfinite(v)):
            raise ValueError("vertex coordinates must be finite")
        if np.min(f) < 0 or np.max(f) >= len(v):
            raise ValueError("triangle index out of range")
        tag = np.zeros(len(f), np.int64) if face_tag is None else np.asarray(face_tag, np.int64)
        if tag.shape != (len(f),):
            raise ValueError("face_tag must have shape (F,)")
        diagonal = float(np.linalg.norm(np.ptp(v, axis=0)))
        # A tiny positive step keeps the integer keys in range.
        step = max(diagonal * merge_tolerance, diagonal * 1e-15, 1e-300)
        key = np.round((v - v.min(axis=0)) / step).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        merged = inverse.reshape(-1)
        groups = [(f, tag)] + [(s.triangles, s.face_tag) for s in solids]
        cleaned = []
        for triangles_, tags_ in groups:
            g = merged[triangles_]
            keep = (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 2] != g[:, 0])
            if not keep.any():
                raise ValueError("all triangles are degenerate")
            cleaned.append((g[keep], tags_[keep]))
        used = np.unique(np.concatenate([g.ravel() for g, _ in cleaned]))
        row = np.zeros(len(first), np.int64)
        row[used] = np.arange(len(used))
        (outer, tag), *rest = [(row[g], t) for g, t in cleaned]
        return cls(
            v[first][used],
            outer,
            tag,
            dict(tag_names or {}),
            exact_volume,
            tuple(
                replace(s, triangles=g, face_tag=t) for s, (g, t) in zip(solids, rest, strict=True)
            ),
        )

    def solid_surface(self, index: int) -> "TriSurface":
        """One body of the model as a surface of its own.

        Args:
            index: Position in ``solids``.

        Returns:
            The closed surface with only the vertices it uses.
        """
        solid = self.solids[index]
        used, triangles = np.unique(solid.triangles, return_inverse=True)
        return TriSurface(
            self.vertices[used],
            triangles.reshape(-1, 3).astype(np.int64),
            solid.face_tag,
            self.tag_names,
            solid.exact_volume,
        )

    def all_triangles(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Triangles and tags of the boundary and of the faces between bodies."""
        if not self.solids:
            return self.triangles, self.face_tag
        return (
            np.concatenate([s.triangles for s in self.solids]),
            np.concatenate([s.face_tag for s in self.solids]),
        )

    @property
    def corners(self) -> NDArray[np.float64]:
        """Triangle corner coordinates ``(F, 3, 3)``."""
        return self.vertices[self.triangles]

    def area_vectors(self) -> NDArray[np.float64]:
        """Outward area vectors ``(F, 3)``; the norm is the triangle area (m^2)."""
        c = self.corners
        return np.asarray(0.5 * np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), dtype=np.float64)

    def volume(self) -> float:
        """Signed enclosed volume (m^3); positive for outward-oriented closed surfaces."""
        c = self.corners - self.vertices.mean(axis=0)
        return float(np.einsum("ij,ij->", c[:, 0], np.cross(c[:, 1], c[:, 2])) / 6.0)

    def bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the axis-aligned ``(minimum, maximum)`` corners."""
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def tag_points(self, tag: int) -> NDArray[np.float64]:
        """Corner coordinates of the triangles with one tag ``(n, 3)``."""
        triangles, tags = self.all_triangles()
        return np.asarray(self.vertices[triangles[tags == tag]].reshape(-1, 3))

    def scaled(self, factors: NDArray[np.float64]) -> "TriSurface":
        """Return the surface stretched along the global axes about the origin.

        Args:
            factors: Positive scale factors ``(3,)`` along global x, y and z.

        Returns:
            A new surface with the same connectivity and tags.
        """
        factors = np.asarray(factors, dtype=np.float64)
        by = float(np.prod(factors))
        volume = None if self.exact_volume is None else self.exact_volume * by
        solids = tuple(
            s if s.exact_volume is None else replace(s, exact_volume=s.exact_volume * by)
            for s in self.solids
        )
        return replace(self, vertices=self.vertices * factors, exact_volume=volume, solids=solids)

    def with_vertices(self, vertices: NDArray[np.float64]) -> "TriSurface":
        """Return the same connectivity with new vertex coordinates, e.g. in another frame."""
        return replace(self, vertices=vertices)
