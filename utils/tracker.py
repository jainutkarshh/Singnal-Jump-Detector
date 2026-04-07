class VehicleTracker:
    """
    Thin wrapper around YOLO's built-in tracker output.
    Extracts (track_id, bbox) pairs from a results object.
    """

    def __init__(self):
        pass

    def update(self, results):
        """
        Parameters
        ----------
        results : ultralytics Results object (single frame, track mode)

        Returns
        -------
        list of (tid: int, bbox: [x1, y1, x2, y2])
        """
        output = []

        if results.boxes.id is None:
            return output

        boxes = results.boxes.xyxy.cpu().numpy()
        ids   = results.boxes.id.cpu().numpy().astype(int)

        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]
            tid = int(ids[i])
            output.append((tid, [x1, y1, x2, y2]))

        return output