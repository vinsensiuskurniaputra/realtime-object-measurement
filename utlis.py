import math

import cv2
import numpy as np


def prepareDetectionImage(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    normalized = cv2.cvtColor(
        cv2.merge((l_channel, a_channel, b_channel)),
        cv2.COLOR_LAB2BGR,
    )

    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    mean_brightness = gray.mean()
    if mean_brightness > 185:
        scale = 185.0 / mean_brightness
        normalized = cv2.convertScaleAbs(normalized, alpha=scale, beta=0)

    return normalized


def getContours(
    img,
    cThr=[100, 100],
    showCanny=False,
    minArea=1000,
    filter=0,
    draw=False,
    retrievalMode=cv2.RETR_EXTERNAL,
    skipBorderContours=False,
    borderMargin=5,
):
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (5, 5), 1)
    imgCanny = cv2.Canny(imgBlur, cThr[0], cThr[1])
    kernel = np.ones((5, 5), np.uint8)
    imgDial = cv2.dilate(imgCanny, kernel, iterations=3)
    imgThre = cv2.erode(imgDial, kernel, iterations=2)
    if showCanny:
        cv2.imshow('Canny', imgThre)

    contours, hiearchy = cv2.findContours(imgThre, retrievalMode, cv2.CHAIN_APPROX_SIMPLE)
    finalCountours = []
    imgH, imgW = img.shape[:2]

    for i in contours:
        area = cv2.contourArea(i)
        if area > minArea:
            peri = cv2.arcLength(i, True)
            approx = cv2.approxPolyDP(i, 0.02 * peri, True)
            bbox = cv2.boundingRect(approx)
            x, y, w, h = bbox

            if skipBorderContours:
                touchesBorder = (
                    x <= borderMargin
                    or y <= borderMargin
                    or x + w >= imgW - borderMargin
                    or y + h >= imgH - borderMargin
                )
                if touchesBorder:
                    continue

            if filter > 0:
                if len(approx) == filter:
                    finalCountours.append([len(approx), area, approx, bbox, i])
            else:
                finalCountours.append([len(approx), area, approx, bbox, i])

    finalCountours = sorted(finalCountours, key=lambda x: x[1], reverse=True)
    if draw:
        for con in finalCountours:
            cv2.drawContours(img, con[4], -1, (0, 0, 255), 3)
    return img, finalCountours


def _order_points_clockwise(points):
    points = np.array(points, dtype=np.float32).reshape(-1, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]

    start = np.argmin(ordered.sum(axis=1))
    ordered = np.roll(ordered, -start, axis=0)
    return ordered


def _quadFromPoints(points):
    points = np.array(points, dtype=np.float32).reshape(-1, 2)
    if len(points) < 4:
        return None

    ordered = _order_points_clockwise(points)
    if len(np.unique(np.round(ordered, 2), axis=0)) < 4:
        return None

    return ordered.reshape(-1, 1, 2)


def _boxFromContour(contour):
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    return _quadFromPoints(box)


def _quadAspectRatio(quad):
    width, height = getQuadSize(quad)
    if min(width, height) == 0:
        return 999
    return max(width, height) / min(width, height)


def getQuadSize(quad):
    points = reorder(quad).reshape(4, 2)
    widthA = findDis(points[0], points[1])
    widthB = findDis(points[2], points[3])
    heightA = findDis(points[0], points[2])
    heightB = findDis(points[1], points[3])

    width = (widthA + widthB) / 2
    height = (heightA + heightB) / 2
    return width, height


def _scorePageCandidate(imgShape, quad, area):
    a4Ratio = 297 / 210
    imgArea = imgShape[0] * imgShape[1]
    areaScore = area / imgArea
    ratioScore = abs(_quadAspectRatio(quad) - a4Ratio)
    return ratioScore - (0.5 * areaScore)


def detectPaperContour(img, minArea=50000):
    working = prepareDetectionImage(img)
    candidates = []

    _, edgeContours = getContours(
        working,
        minArea=minArea,
        filter=0,
        retrievalMode=cv2.RETR_LIST,
        skipBorderContours=True,
    )
    for contour in edgeContours:
        contourArea = contour[1]
        approx = contour[2]
        if len(approx) == 4:
            candidates.append((reorder(approx.astype(np.float32)), contourArea))

        box = _boxFromContour(contour[4])
        if box is not None:
            candidates.append((box, contourArea))

    hsv = cv2.cvtColor(working, cv2.COLOR_BGR2HSV)
    whiteMask = cv2.inRange(hsv, (0, 0, 150), (180, 110, 255))
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    _, otsuMask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptiveMask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        51,
        2,
    )
    whiteMask = cv2.bitwise_or(whiteMask, otsuMask)
    whiteMask = cv2.bitwise_or(whiteMask, adaptiveMask)
    kernel = np.ones((7, 7), np.uint8)
    whiteMask = cv2.morphologyEx(whiteMask, cv2.MORPH_CLOSE, kernel, iterations=2)
    maskContours, _ = cv2.findContours(whiteMask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    imgH, imgW = working.shape[:2]
    for contour in maskContours:
        area = cv2.contourArea(contour)
        if area < minArea:
            continue

        perimeter = cv2.arcLength(contour, True)
        for epsilonFactor in (0.02, 0.03, 0.05, 0.08):
            approx = cv2.approxPolyDP(contour, epsilonFactor * perimeter, True)
            quad = None
            if len(approx) == 4:
                quad = reorder(approx.astype(np.float32))
            elif len(approx) > 4:
                quad = _quadFromPoints(approx)

            if quad is None:
                continue

            x, y, w, h = cv2.boundingRect(np.int32(quad))
            touchesBorder = x <= 5 or y <= 5 or x + w >= imgW - 5 or y + h >= imgH - 5
            if touchesBorder:
                continue

            candidates.append((quad, area))
            break

        box = _boxFromContour(contour)
        if box is not None:
            x, y, w, h = cv2.boundingRect(np.int32(box))
            touchesBorder = x <= 5 or y <= 5 or x + w >= imgW - 5 or y + h >= imgH - 5
            if not touchesBorder:
                candidates.append((box, area))

    if not candidates:
        return None

    bestQuad = None
    bestScore = None

    for quad, area in candidates:
        score = _scorePageCandidate(working.shape, quad, area)
        if bestScore is None or score < bestScore:
            bestScore = score
            bestQuad = quad

    return bestQuad


def reorder(myPoints):
    myPoints = np.array(myPoints, dtype=np.float32).reshape((4, 2))
    add = myPoints.sum(1)
    diff = np.diff(myPoints, axis=1).reshape(-1)

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = myPoints[np.argmin(add)]
    ordered[3] = myPoints[np.argmax(add)]
    ordered[1] = myPoints[np.argmin(diff)]
    ordered[2] = myPoints[np.argmax(diff)]
    return ordered.reshape((4, 1, 2))


def warpImg(img, points, w, h, pad=20):
    points = reorder(points)
    pts1 = np.float32(points.reshape(4, 2))
    pts2 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    imgWarp = cv2.warpPerspective(img, matrix, (w, h))
    imgWarp = imgWarp[pad:imgWarp.shape[0] - pad, pad:imgWarp.shape[1] - pad]
    return imgWarp


def findDis(pts1, pts2):
    pts1 = np.array(pts1, dtype=np.float32)
    pts2 = np.array(pts2, dtype=np.float32)
    return float(np.linalg.norm(pts2 - pts1))


def _angle_between(v1, v2):
    v1 = np.array(v1, dtype=np.float32)
    v2 = np.array(v2, dtype=np.float32)
    denominator = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denominator == 0:
        return 0.0

    cosine = np.clip(np.dot(v1, v2) / denominator, -1.0, 1.0)
    return math.degrees(math.acos(cosine))


def _direction_angle(point1, point2):
    delta = np.array(point2, dtype=np.float32) - np.array(point1, dtype=np.float32)
    angle = math.degrees(math.atan2(delta[1], delta[0]))
    return (angle + 180.0) % 180.0


def _parallel_difference(angle_a, angle_b):
    diff = abs(angle_a - angle_b)
    return min(diff, 180.0 - diff)


def _segment_annotation(point1, point2, label):
    point1 = np.array(point1, dtype=np.float32)
    point2 = np.array(point2, dtype=np.float32)
    midpoint = (point1 + point2) / 2.0
    vector = point2 - point1
    length = np.linalg.norm(vector)

    if length == 0:
        offset = np.array([0.0, -18.0], dtype=np.float32)
    else:
        normal = np.array([-vector[1], vector[0]], dtype=np.float32) / length
        offset = normal * 18.0

    text_point = tuple(np.int32(midpoint + offset))
    return {
        'p1': tuple(np.int32(point1)),
        'p2': tuple(np.int32(point2)),
        'label': label,
        'text_point': text_point,
    }


def _label_anchor(points):
    points = np.array(points, dtype=np.float32).reshape(-1, 2)
    x, y, w, h = cv2.boundingRect(np.int32(points))
    label_y = max(y - 30, 25)
    return (x, label_y), (x, label_y + 22)


def _shape_from_quad(points):
    points = _order_points_clockwise(points)
    edge_vectors = [
        points[(index + 1) % 4] - points[index]
        for index in range(4)
    ]
    angles = [
        _angle_between(edge_vectors[index - 1], edge_vectors[index])
        for index in range(4)
    ]
    directions = [
        _direction_angle(points[index], points[(index + 1) % 4])
        for index in range(4)
    ]
    opposite_parallel = (
        _parallel_difference(directions[0], directions[2]) < 12
        and _parallel_difference(directions[1], directions[3]) < 12
    )
    right_angles = all(abs(angle - 90.0) < 10.0 for angle in angles)

    if right_angles:
        return 'Rectangle'
    if opposite_parallel:
        return 'Parallelogram'
    return 'Quadrilateral'


def _polygon_measurements(points, pixels_per_cm, max_segments=None):
    ordered = _order_points_clockwise(points)
    side_lengths = []
    segments = []

    for index in range(len(ordered)):
        point1 = ordered[index]
        point2 = ordered[(index + 1) % len(ordered)]
        side_lengths.append(findDis(point1, point2) / pixels_per_cm)

    candidate_indices = list(range(len(side_lengths)))
    if max_segments is not None and len(candidate_indices) > max_segments:
        candidate_indices = sorted(
            candidate_indices,
            key=lambda idx: side_lengths[idx],
            reverse=True,
        )[:max_segments]
        candidate_indices.sort()

    for index in candidate_indices:
        point1 = ordered[index]
        point2 = ordered[(index + 1) % len(ordered)]
        segments.append(
            _segment_annotation(
                point1,
                point2,
                '{:.2f}cm'.format(side_lengths[index]),
            )
        )

    return side_lengths, segments


def _adjacent_quad_measurements(points, pixels_per_cm):
    ordered = _order_points_clockwise(points)
    side_lengths = [
        findDis(ordered[index], ordered[(index + 1) % 4]) / pixels_per_cm
        for index in range(4)
    ]

    start_index = int(np.argmax(side_lengths))
    next_index = (start_index + 1) % 4
    previous_index = (start_index - 1) % 4

    if abs(side_lengths[next_index] - side_lengths[previous_index]) <= 0.15:
        side_index = next_index
    elif side_lengths[next_index] < side_lengths[previous_index]:
        side_index = next_index
    else:
        side_index = previous_index

    segments = [
        _segment_annotation(
            ordered[start_index],
            ordered[(start_index + 1) % 4],
            '{:.2f}cm'.format(side_lengths[start_index]),
        ),
        _segment_annotation(
            ordered[side_index],
            ordered[(side_index + 1) % 4],
            '{:.2f}cm'.format(side_lengths[side_index]),
        ),
    ]

    return side_lengths, segments


def _createObjectMask(img):
    working = prepareDetectionImage(img)
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, np.ones((25, 25), np.uint8))
    _, mask = cv2.threshold(blackhat, 18, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    return mask


def _refineContourWithMask(contour, objectMask):
    contourMask = np.zeros(objectMask.shape, dtype=np.uint8)
    cv2.drawContours(contourMask, [contour], -1, 255, thickness=cv2.FILLED)
    refinedMask = cv2.bitwise_and(objectMask, contourMask)
    refinedContours, _ = cv2.findContours(
        refinedMask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not refinedContours:
        return contour

    refinedContour = max(refinedContours, key=cv2.contourArea)
    if cv2.contourArea(refinedContour) <= 0:
        return contour

    return refinedContour


def classifyMeasuredObject(contour, pixels_per_cm):
    hull = cv2.convexHull(contour)
    contour_area = cv2.contourArea(hull)
    if contour_area <= 0:
        return None

    perimeter = cv2.arcLength(hull, True)
    epsilon = 0.015 * perimeter
    approx = cv2.approxPolyDP(hull, epsilon, True)
    if len(approx) < 3:
        epsilon = 0.03 * perimeter
        approx = cv2.approxPolyDP(hull, epsilon, True)
        if len(approx) < 3:
            return None

    circularity = (4.0 * math.pi * contour_area) / (perimeter * perimeter) if perimeter else 0.0
    approx_points = approx.reshape(-1, 2)
    area_cm2 = contour_area / (pixels_per_cm * pixels_per_cm)

    shape_name = 'Object'
    measurement_segments = []
    draw_outline = hull

    if circularity > 0.84 and len(approx_points) >= 5:
        shape_name = 'Circle'
        (center_x, center_y), radius = cv2.minEnclosingCircle(hull)
        diameter_cm = (2.0 * radius) / pixels_per_cm
        point1 = (center_x - radius, center_y)
        point2 = (center_x + radius, center_y)
        measurement_segments = [
            _segment_annotation(
                point1,
                point2,
                'D={:.2f}cm'.format(diameter_cm),
            )
        ]
        draw_outline = cv2.ellipse2Poly(
            (int(center_x), int(center_y)),
            (max(int(radius), 1), max(int(radius), 1)),
            0,
            0,
            360,
            10,
        ).reshape(-1, 1, 2)
    elif len(approx_points) == 3:
        shape_name = 'Triangle'
        _, measurement_segments = _polygon_measurements(approx_points, pixels_per_cm)
        draw_outline = np.int32(_order_points_clockwise(approx_points)).reshape(-1, 1, 2)
    elif len(approx_points) == 4:
        shape_name = _shape_from_quad(approx_points)
        if shape_name == 'Rectangle':
            rect = cv2.minAreaRect(hull)
            box = np.int32(_order_points_clockwise(cv2.boxPoints(rect)))
            width_cm = max(rect[1]) / pixels_per_cm
            height_cm = min(rect[1]) / pixels_per_cm
            measurement_segments = [
                _segment_annotation(box[0], box[1], '{:.2f}cm'.format(width_cm)),
                _segment_annotation(box[1], box[2], '{:.2f}cm'.format(height_cm)),
            ]
            draw_outline = box.reshape(-1, 1, 2)
        else:
            ordered = np.int32(_order_points_clockwise(approx_points))
            _, measurement_segments = _adjacent_quad_measurements(
                ordered,
                pixels_per_cm,
            )
            draw_outline = ordered.reshape(-1, 1, 2)
    else:
        rect = cv2.minAreaRect(hull)
        box = np.int32(_order_points_clockwise(cv2.boxPoints(rect)))
        width_cm = max(rect[1]) / pixels_per_cm
        height_cm = min(rect[1]) / pixels_per_cm
        measurement_segments = [
            _segment_annotation(box[0], box[1], '{:.2f}cm'.format(width_cm)),
            _segment_annotation(box[1], box[2], '{:.2f}cm'.format(height_cm)),
        ]
        draw_outline = box.reshape(-1, 1, 2)

    shape_point, area_point = _label_anchor(draw_outline)
    return {
        'shape': shape_name,
        'area_cm2': area_cm2,
        'outline': np.int32(draw_outline),
        'measurement_segments': measurement_segments,
        'shape_point': shape_point,
        'area_point': area_point,
    }


def detectMeasuredObjects(img, pixels_per_cm, minAreaCm2=1.0):
    min_area_pixels = max(int(minAreaCm2 * pixels_per_cm * pixels_per_cm), 1200)
    working = prepareDetectionImage(img)
    objectMask = _createObjectMask(img)
    _, contours = getContours(
        working,
        minArea=min_area_pixels,
        filter=0,
        cThr=[40, 110],
        draw=False,
        retrievalMode=cv2.RETR_EXTERNAL,
        skipBorderContours=True,
        borderMargin=8,
    )

    measured_objects = []
    for contour in contours:
        refinedContour = _refineContourWithMask(contour[4], objectMask)
        measurement = classifyMeasuredObject(refinedContour, pixels_per_cm)
        if measurement is not None:
            measured_objects.append(measurement)

    return measured_objects


def drawMeasuredObject(img, measurement):
    cv2.polylines(img, [measurement['outline']], True, (0, 255, 0), 2)

    for segment in measurement['measurement_segments']:
        cv2.arrowedLine(
            img,
            segment['p1'],
            segment['p2'],
            (255, 0, 255),
            2,
            8,
            0,
            0.04,
        )
        cv2.putText(
            img,
            segment['label'],
            segment['text_point'],
            cv2.FONT_HERSHEY_COMPLEX_SMALL,
            1.0,
            (255, 0, 255),
            2,
        )

    cv2.putText(
        img,
        measurement['shape'],
        measurement['shape_point'],
        cv2.FONT_HERSHEY_COMPLEX_SMALL,
        1.1,
        (0, 180, 255),
        2,
    )
    cv2.putText(
        img,
        'A={:.2f}cm^2'.format(measurement['area_cm2']),
        measurement['area_point'],
        cv2.FONT_HERSHEY_COMPLEX_SMALL,
        1.0,
        (0, 180, 255),
        2,
    )

    return img
