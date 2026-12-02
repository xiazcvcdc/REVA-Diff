from __future__ import annotations

from typing import Any, Dict, List, Tuple, Type

import numpy as np
import numpy.typing as npt
import shapely.vectorized
from shapely.strtree import STRtree
from shapely.geometry import Point

from nuplan.common.maps.abstract_map import AbstractMap, MapObject
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.planning.simulation.occupancy_map.abstract_occupancy_map import Geometry


class PDMOccupancyMap:

    def __init__(
        self,
        tokens: List[str],
        geometries: npt.NDArray[np.object_],
        node_capacity: int = 10,
    ):

        assert len(tokens) == len(
            geometries
        ), f"PDMOccupancyMap: Tokens/Geometries ({len(tokens)}/{len(geometries)}) have unequal length!"

        self._tokens = tokens
        self._geometries = geometries
        self._node_capacity = node_capacity

        self._token_to_idx: Dict[str, int] = {
            token: idx for idx, token in enumerate(tokens)
        }
        self._str_tree = STRtree(self._geometries, node_capacity)

    def __reduce__(self) -> Tuple[Type[PDMOccupancyMap], Tuple[Any, ...]]:

        return self.__class__, (self._tokens, self._geometries, self._node_capacity)

    def __getitem__(self, token) -> Geometry:

        return self._geometries[self._token_to_idx[token]]

    def __len__(self) -> int:

        return len(self._tokens)

    @property
    def tokens(self) -> List[str]:

        return self._tokens

    @property
    def token_to_idx(self) -> Dict[str, int]:

        return self._token_to_idx

    def intersects(self, geometry: Geometry) -> List[str]:

        indices = self.query(geometry, predicate="intersects")
        return [self._tokens[idx] for idx in indices]

    def query(self, geometry: Geometry, predicate=None):

        return self._str_tree.query(geometry, predicate=predicate)


class PDMDrivableMap(PDMOccupancyMap):
    def __init__(
        self,
        tokens: List[str],
        map_types: List[SemanticMapLayer],
        geometries: npt.NDArray[np.object_],
        node_capacity: int = 10,
    ):
        assert (
            len(tokens) == len(geometries) == len(map_types)
        ), f"PDMDrivableMap: Tokens/Geometries/Types ({len(tokens)}/{len(geometries)}/{len(map_types)}) have unequal length!"

        super().__init__(
            tokens=tokens, geometries=geometries, node_capacity=node_capacity
        )

        self._map_types = map_types

    def __reduce__(self) -> Tuple[Type[PDMDrivableMap], Tuple[Any, ...]]:

        return self.__class__, (
            self._tokens,
            self._map_types,
            self._geometries,
            self._node_capacity,
        )

    @property
    def map_types(self) -> List[SemanticMapLayer]:

        return self._map_types

    @classmethod
    def from_simulation(
        cls, map_api: AbstractMap, ego_state: EgoState, map_radius: float = 50
    ) -> PDMDrivableMap:
        """ """

        roadblock_layers = [
            SemanticMapLayer.ROADBLOCK,
            SemanticMapLayer.ROADBLOCK_CONNECTOR,
        ]

        drivable_map_layers = [
            SemanticMapLayer.INTERSECTION,
            SemanticMapLayer.CARPARK_AREA,
        ]

        position: Point2D = ego_state.center.point
        drivable_area = map_api.get_proximal_map_objects(
            position, map_radius, roadblock_layers + drivable_map_layers
        )

        polygons: List[Geometry] = []
        polygon_tokens: List[str] = []
        polygon_types: List[SemanticMapLayer] = []

        def extract_map_layer(
            map_objects: List[MapObject],
        ) -> Tuple[List[Geometry], List[str]]:
            polygons_: List[Geometry] = []
            polygon_tokens_: List[str] = []

            for map_object in map_objects:
                polygons_.append(map_object.polygon)
                polygon_tokens_.append(map_object.id)

            return polygons_, polygon_tokens_

        polygons_, polygon_tokens_ = extract_map_layer(
            drivable_area[SemanticMapLayer.ROADBLOCK]
        )
        polygons.extend(polygons_)
        polygon_tokens.extend(polygon_tokens_)
        polygon_types.extend(len(polygons_) * [SemanticMapLayer.ROADBLOCK])

        for map_layer in roadblock_layers:
            for roadblock in drivable_area[map_layer]:

                polygons_, polygon_tokens_ = extract_map_layer(roadblock.interior_edges)
                polygons.extend(polygons_)
                polygon_tokens.extend(polygon_tokens_)

                if map_layer == SemanticMapLayer.ROADBLOCK:
                    polygon_types.extend(len(polygons_) * [SemanticMapLayer.LANE])
                else:
                    polygon_types.extend(
                        len(polygons_) * [SemanticMapLayer.LANE_CONNECTOR]
                    )

        for map_layer in drivable_map_layers:
            polygons_, polygon_tokens_ = extract_map_layer(drivable_area[map_layer])
            polygons.extend(polygons_)
            polygon_tokens.extend(polygon_tokens_)
            polygon_types.extend(len(polygons_) * [map_layer])

        return PDMDrivableMap(polygon_tokens, polygon_types, polygons)

    def get_indices_of_map_type(self, map_types: List[SemanticMapLayer]) -> List[int]:

        indices_of_type = [
            idx
            for idx, map_type_ in enumerate(self._map_types)
            if map_type_ in map_types
        ]
        return indices_of_type

    def points_in_polygons(
        self, points: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.bool_]:

        assert (
            points.shape[-1] == 2
        ), "Points array must have shape (...,2) for x, y coordinates!"

        input_shape = points.shape[:-1]
        flattened_points = points.reshape(-1, 2)

        output = np.zeros((len(self._geometries), len(flattened_points)), dtype=bool)
        for i, polygon in enumerate(self._geometries):
            output[i] = shapely.vectorized.contains(
                polygon, flattened_points[:, 0], flattened_points[:, 1]
            )

        output_shape = (len(self._geometries),) + input_shape
        return output.reshape(output_shape)

    def is_in_layer(self, point: Point2D, layer: SemanticMapLayer) -> bool:

        polygons_indices = self._str_tree.query(
            Point(point.x, point.y), predicate="within"
        )
        polygons_types = [
            self._map_types[polygon_idx] for polygon_idx in polygons_indices
        ]
        return layer in polygons_types
