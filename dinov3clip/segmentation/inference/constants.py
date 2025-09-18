CITYSCAPES_19 = [
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
    "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"
]

PALETTE_CS = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153),
    (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32)
]

TEMPLATES = [
    "a photo of a {}", "a photo of the {}", "{}", "a small {}", "a large {}",
    "a clean {}", "a close-up of a {}", "a street scene with {}"
]

PASCAL_VOC_21 = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor"
]

CAMVID_11 = [
    "sky", "building", "pole", "road", "pavement", "tree", "signsymbol", "fence",
    "car", "pedestrian", "bicyclist"
]

ALIASES_FOR_TEXT = {
    "aeroplane": "airplane",
    "motorbike": "motorcycle", 
    "tvmonitor": "television",
    "diningtable": "dining table",
    "pottedplant": "potted plant",
    "pedestrian": "person",
    "bicyclist": "bicycle",
    "pavement": "sidewalk",
}

DEFAULT_DISTRACTOR_POOL = [
    "background","ground","sky","road","building","tree","water","wall","fence",
    "bridge","tower","person","car","truck","bus","bicycle","motorcycle","boat",
    "animal","dog","cat","bird","grass","snow","rock","sand"
]
