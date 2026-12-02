from collections import deque
from typing import Dict, List, Optional, Tuple, Union
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.abstract_map_objects import RoadBlockGraphEdgeMapObject


class BreadthFirstSearchRoadBlock:

    def __init__(
        self,
        start_roadblock_id: int,
        map_api: Optional[AbstractMap],
        forward_search: str = True,
    ):
        self._map_api: Optional[AbstractMap] = map_api
        self._queue = deque([self.id_to_roadblock(start_roadblock_id), None])
        self._parent: Dict[str, Optional[RoadBlockGraphEdgeMapObject]] = dict()
        self._forward_search = forward_search
        self._target_roadblock_ids: List[str] = None

    def search(
        self, target_roadblock_id: Union[str, List[str]], max_depth: int
    ) -> Tuple[List[RoadBlockGraphEdgeMapObject], bool]:
        if isinstance(target_roadblock_id, str):
            target_roadblock_id = [target_roadblock_id]
        self._target_roadblock_ids = target_roadblock_id
        start_edge = self._queue[0]
        path_found: bool = False
        end_edge: RoadBlockGraphEdgeMapObject = start_edge
        end_depth: int = 1
        depth: int = 1
        self._parent[start_edge.id + f"_{depth}"] = None
        while self._queue:
            current_edge = self._queue.popleft()
            if self._check_end_condition(depth, max_depth):
                break
            if current_edge is None:
                depth += 1
                self._queue.append(None)
                if self._queue[0] is None:
                    break
                continue
            if self._check_goal_condition(current_edge, depth, max_depth):
                end_edge = current_edge
                end_depth = depth
                path_found = True
                break
            neighbors = (
                current_edge.outgoing_edges
                if self._forward_search
                else current_edge.incoming_edges
            )
            for next_edge in neighbors:
                self._queue.append(next_edge)
                self._parent[next_edge.id + f"_{depth + 1}"] = current_edge
                end_edge = next_edge
                end_depth = depth + 1
        return (self._construct_path(end_edge, end_depth), path_found)

    def id_to_roadblock(self, id: str) -> RoadBlockGraphEdgeMapObject:
        block = self._map_api._get_roadblock(id)
        block = block or self._map_api._get_roadblock_connector(id)
        return block

    @staticmethod
    def _check_end_condition(depth: int, max_depth: int) -> bool:
        return depth > max_depth

    def _check_goal_condition(
        self, current_edge: RoadBlockGraphEdgeMapObject, depth: int, max_depth: int
    ) -> bool:
        return current_edge.id in self._target_roadblock_ids and depth <= max_depth

    def _construct_path(
        self, end_edge: RoadBlockGraphEdgeMapObject, depth: int
    ) -> List[RoadBlockGraphEdgeMapObject]:
        path = [end_edge]
        path_id = [end_edge.id]
        while self._parent[end_edge.id + f"_{depth}"] is not None:
            path.append(self._parent[end_edge.id + f"_{depth}"])
            path_id.append(path[-1].id)
            end_edge = self._parent[end_edge.id + f"_{depth}"]
            depth -= 1
        if self._forward_search:
            path.reverse()
            path_id.reverse()
        return (path, path_id)
