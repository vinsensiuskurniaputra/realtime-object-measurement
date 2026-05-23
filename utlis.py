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


def _quadFromPoints(points):
    points = np.array(points, dtype=np.int32).reshape(-1, 2)
    add = points.sum(1)
    diff = np.diff(points, axis=1).reshape(-1)

    quad = np.array(
        [
            points[np.argmin(add)],
            points[np.argmin(diff)],
            points[np.argmax(diff)],
            points[np.argmax(add)],
        ],
        dtype=np.int32,
    )

    if len(np.unique(quad, axis=0)) != 4:
        return None

    return quad.reshape(4, 1, 2)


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
    return ratioScore - (0.35 * areaScore)


def detectPaperContour(img, minArea=50000):
    working = prepareDetectionImage(img)
    candidates = []

    _, edgeContours = getContours(
        working,
        minArea=minArea,
        filter=4,
        retrievalMode=cv2.RETR_LIST,
        skipBorderContours=True,
    )
    for contour in edgeContours:
        candidates.append((contour[2], contour[1]))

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

        peri = cv2.arcLength(contour, True)
        for epsilonFactor in (0.03, 0.05, 0.08):
            approx = cv2.approxPolyDP(contour, epsilonFactor * peri, True)
            if len(approx) < 4:
                continue

            quad = _quadFromPoints(approx)
            if quad is None:
                continue

            x, y, w, h = cv2.boundingRect(quad)
            touchesBorder = x <= 5 or y <= 5 or x + w >= imgW - 5 or y + h >= imgH - 5
            if touchesBorder:
                continue

            candidates.append((quad, area))
            break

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
    #print(myPoints.shape)
    myPointsNew = np.zeros_like(myPoints)
    myPoints = myPoints.reshape((4,2))
    add = myPoints.sum(1)
    myPointsNew[0] = myPoints[np.argmin(add)]
    myPointsNew[3] = myPoints[np.argmax(add)]
    diff = np.diff(myPoints,axis=1)
    myPointsNew[1]= myPoints[np.argmin(diff)]
    myPointsNew[2] = myPoints[np.argmax(diff)]
    return myPointsNew

def warpImg (img,points,w,h,pad=20):
    # print(points)
    points =reorder(points)
    pts1 = np.float32(points)
    pts2 = np.float32([[0,0],[w,0],[0,h],[w,h]])
    matrix = cv2.getPerspectiveTransform(pts1,pts2)
    imgWarp = cv2.warpPerspective(img,matrix,(w,h))
    imgWarp = imgWarp[pad:imgWarp.shape[0]-pad,pad:imgWarp.shape[1]-pad]
    return imgWarp

def findDis(pts1,pts2):
    return ((pts2[0]-pts1[0])**2 + (pts2[1]-pts1[1])**2)**0.5
