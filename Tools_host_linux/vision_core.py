"""PC-only preview of the first stages of a track-vision pipeline.

The car's C++ implementation remains the source of truth.  This module only
helps inspect saved frames and the HTTP image stream while tuning parameters.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class VisionParams:
    threshold: int = 120
    auto_threshold: bool = False
    bottom_skip: int = 4
    min_width: int = 12
    max_shift: int = 35
    lookahead: int = 55
    show_left: bool = True
    show_right: bool = True
    show_center: bool = True


@dataclass
class VisionResult:
    source: np.ndarray
    gray: np.ndarray
    binary: np.ndarray
    overlay: np.ndarray
    threshold: int
    rows_found: int
    deviation_px: float | None
    target_row: int
    left_points: list[tuple[int, int]]
    right_points: list[tuple[int, int]]
    center_points: list[tuple[int, int]]


def otsu_threshold(gray: np.ndarray) -> int:
    """Compute Otsu's threshold explicitly for the host preview."""
    histogram = np.bincount(gray.ravel(), minlength=256)
    total = gray.size
    weighted_sum = int(np.dot(np.arange(256, dtype=np.int64), histogram))
    background_count = 0
    background_sum = 0
    best_variance = -1.0
    best_threshold = 0

    for value in range(256):
        count = int(histogram[value])
        background_count += count
        background_sum += value * count
        foreground_count = total - background_count
        if background_count == 0 or foreground_count == 0:
            continue
        background_mean = background_sum / background_count
        foreground_mean = (weighted_sum - background_sum) / foreground_count
        variance = background_count * foreground_count * (
            background_mean - foreground_mean
        ) ** 2
        if variance > best_variance:
            best_variance = variance
            best_threshold = value

    return best_threshold


def white_runs(row: np.ndarray, min_width: int) -> list[tuple[int, int]]:
    """Return inclusive [left, right] intervals of sufficiently wide white runs."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for x, pixel in enumerate(row):
        if pixel and start is None:
            start = x
        if start is not None and (not pixel or x == len(row) - 1):
            end = x if pixel else x - 1
            if end - start + 1 >= min_width:
                runs.append((start, end))
            start = None
    return runs


def trace_white_road(
    binary: np.ndarray, bottom_skip: int, min_width: int, max_shift: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Trace one contiguous white road region upward from the bottom."""
    height, width = binary.shape
    padded = np.pad(binary != 0, ((0, 0), (1, 1)), constant_values=False)
    transitions = np.diff(padded.astype(np.int8), axis=1)
    start_row = max(0, height - 1 - bottom_skip)
    left_points: list[tuple[int, int]] = []
    right_points: list[tuple[int, int]] = []
    center_points: list[tuple[int, int]] = []
    previous_center: float | None = None

    for y in range(start_row, -1, -1):
        starts = np.flatnonzero(transitions[y] == 1)
        ends = np.flatnonzero(transitions[y] == -1) - 1
        wide = ends - starts + 1 >= min_width
        if not np.any(wide):
            break
        runs = list(zip(starts[wide], ends[wide]))
        if previous_center is None:
            left, right = max(
                runs,
                key=lambda run: (run[1] - run[0] + 1, -abs((run[0] + run[1]) / 2 - width / 2)),
            )
        else:
            left, right = min(
                runs,
                key=lambda run: abs((run[0] + run[1]) / 2 - previous_center),
            )
            if abs((left + right) / 2 - previous_center) > max_shift:
                break
        left, right = int(left), int(right)
        center = (left + right) // 2
        left_points.append((left, y))
        right_points.append((right, y))
        center_points.append((center, y))
        previous_center = (left + right) / 2

    return left_points, right_points, center_points


def warp_birdseye(frame: np.ndarray, corners: list[tuple[int, int]]) -> np.ndarray:
    """Warp four source corners, ordered top-left, top-right, bottom-right, bottom-left."""
    if len(corners) != 4:
        raise ValueError("俯视图需要四个角点")
    height, width = frame.shape[:2]
    source = np.asarray(corners, dtype=np.float32)
    if abs(cv2.contourArea(source)) < 100:
        raise ValueError("四个角点围成的区域太小")
    destination = np.asarray(
        [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(frame, matrix, (width, height))


def analyze(
    frame_bgr: np.ndarray,
    params: VisionParams,
    corners: list[tuple[int, int]] | None = None,
) -> VisionResult:
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("没有可处理的图像")
    source = warp_birdseye(frame_bgr, corners) if corners else frame_bgr.copy()
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    threshold = otsu_threshold(gray) if params.auto_threshold else params.threshold
    binary = np.where(gray > threshold, 255, 0).astype(np.uint8)
    left, right, center = trace_white_road(
        binary, params.bottom_skip, params.min_width, params.max_shift
    )
    overlay = source.copy()
    height, width = binary.shape
    start_row = max(0, height - 1 - params.bottom_skip)
    target_row = max(0, start_row - params.lookahead)
    deviation: float | None = None
    cv2.line(overlay, (0, target_row), (width - 1, target_row), (0, 0, 255), 1)

    def draw_line(points: list[tuple[int, int]], color: tuple[int, int, int]) -> None:
        if len(points) >= 2:
            cv2.polylines(overlay, [np.asarray(points, dtype=np.int32)], False, color, 2)
        elif points:
            cv2.circle(overlay, points[0], 2, color, -1)

    if params.show_left:
        draw_line(left, (40, 90, 255))
    if params.show_right:
        draw_line(right, (40, 210, 255))
    if params.show_center:
        draw_line(center, (80, 255, 80))
    cv2.line(overlay, (width // 2, 0), (width // 2, height - 1), (255, 140, 50), 1)

    for point in center:
        if point[1] == target_row:
            deviation = point[0] - width / 2
            cv2.circle(overlay, point, 4, (255, 0, 255), -1)
            break

    return VisionResult(
        source, gray, binary, overlay, threshold, len(center), deviation,
        target_row, left, right, center,
    )
